from typing import Any

import evaluate
import torch
import torch.nn as nn
import torch.optim as optim
from pandas import DataFrame, Series
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torchmetrics.functional.text import edit_distance
from torchmetrics.text import BLEUScore, CHRFScore, SacreBLEUScore
from transformers import (
    AutoFeatureExtractor,
    AutoModelForMultimodalLM,
    AutoProcessor,
    VideoMAEImageProcessor,
    VideoMAEModel,
    Wav2Vec2BertModel,
)


class System:
    def __init__(
        self,
        asr_model: str = "facebook/w2v-bert-2.0",
        sign_lang_model: str = "MCG-NJU/videomae-base",
        llm_backbone_model_name: str = "Qwen/Qwen3.5-9B",
    ) -> None:
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        # 1. Central multimodal LLM backbone
        self.llm_processor = AutoProcessor.from_pretrained(llm_backbone_model_name)
        self.llm_model = AutoModelForMultimodalLM.from_pretrained(
            llm_backbone_model_name,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device != "cuda":
            self.llm_model.to(self.device)
        model_dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        # 2. Speech encoder (match backbone dtype to cut VRAM in half)
        self.asr_feature_extractor = AutoFeatureExtractor.from_pretrained(asr_model)
        self.asr_model = Wav2Vec2BertModel.from_pretrained(
            asr_model,
            dtype=model_dtype,
        ).to(self.device)

        try:
            self.processor = AutoProcessor.from_pretrained(asr_model)
        except (TypeError, ValueError, OSError):
            self.processor = None

        # 3. Continuous video encoder
        self.sign_image_processor = VideoMAEImageProcessor.from_pretrained(sign_lang_model)
        self.sign_video_model = VideoMAEModel.from_pretrained(
            sign_lang_model,
            dtype=model_dtype,
        ).to(self.device)

        # Gradient checkpointing on LLM backbone to reduce activation memory
        if hasattr(self.llm_model, "gradient_checkpointing_enable"):
            self.llm_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(self.llm_model.config, "use_cache"):
                self.llm_model.config.use_cache = False

        # 4. Trainable projectors into Qwen3.6-27B's hidden space
        text_cfg = getattr(self.llm_model.config, "text_config", self.llm_model.config)
        self.llm_hidden_dim = text_cfg.hidden_size
        self.asr_hidden_dim = self.asr_model.config.hidden_size
        self.vid_hidden_dim = self.sign_video_model.config.hidden_size

        self.audio_projector = nn.Sequential(
            nn.Linear(self.asr_hidden_dim, self.llm_hidden_dim),
            nn.GELU(),
            nn.Linear(self.llm_hidden_dim, self.llm_hidden_dim),
        ).to(self.device)

        self.sign_projector = nn.Sequential(
            nn.Linear(self.vid_hidden_dim, self.llm_hidden_dim),
            nn.GELU(),
            nn.Linear(self.llm_hidden_dim, self.llm_hidden_dim),
        ).to(self.device)

        # 5. Custom Text-to-Pose module (to be trained/fine-tuned on target sign languages)
        self.text_to_pose_model: nn.Module | None = None

    def _build_attention_mask(
        self,
        prefix_embeds: torch.Tensor,
        audio_embeds: torch.Tensor,
        sign_embeds: torch.Tensor,
        target_embeds: torch.Tensor,
        label_mask: torch.Tensor,
        prefix_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        sign_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Builds a [B, L_total] attention mask (1 = attend, 0 = ignore) matching:
        concat([prefix_embeds, audio_embeds, sign_embeds, target_embeds], dim=1).
        """
        batch_size = prefix_embeds.shape[0]
        dtype = label_mask.dtype
        device = label_mask.device

        if prefix_mask is None:
            prefix_mask = torch.ones(
                (batch_size, prefix_embeds.shape[1]), dtype=dtype, device=device
            )
        if audio_mask is None:
            audio_mask = torch.ones(
                (batch_size, audio_embeds.shape[1]), dtype=dtype, device=device
            )
        if sign_mask is None:
            sign_mask = torch.ones(
                (batch_size, sign_embeds.shape[1]), dtype=dtype, device=device
            )

        target_mask = label_mask.to(dtype=dtype, device=device)

        return torch.cat(
            [
                prefix_mask.to(dtype=dtype, device=device),
                audio_mask.to(dtype=dtype, device=device),
                sign_mask.to(dtype=dtype, device=device),
                target_mask,
            ],
            dim=1,
        )

    def _multimodal_sequence(
        self,
        prefix_embeds: torch.Tensor,      # [B, L_pre, D_llm]
        audio_embeds: torch.Tensor,       # [B, L_aud, D_llm]
        sign_embeds: torch.Tensor,        # [B, L_sgn, D_llm]
        target_embeds: torch.Tensor,      # [B, L_tgt, D_llm]
        target_ids: torch.Tensor,         # [B, L_tgt]
        label_mask: torch.Tensor,         # [B, L_tgt] (1 for supervised target tokens, 0 otherwise)
        prefix_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        sign_mask: torch.Tensor | None = None,
        ignore_idx: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_embeds = torch.cat(
            [prefix_embeds, audio_embeds, sign_embeds, target_embeds],
            dim=1,
        )

        batch_size = prefix_embeds.shape[0]
        non_target_len = (
            prefix_embeds.shape[1] + audio_embeds.shape[1] + sign_embeds.shape[1]
        )

        non_target_labels = torch.full(
            size=(batch_size, non_target_len),
            fill_value=ignore_idx,
            dtype=torch.long,
            device=input_embeds.device,
        )

        supervised_target_labels = torch.where(
            label_mask.to(device=input_embeds.device) == 1,
            target_ids.to(dtype=torch.long, device=input_embeds.device),
            ignore_idx,
        )

        labels = torch.cat(
            [non_target_labels, supervised_target_labels],
            dim=1,
        )

        attn_mask = self._build_attention_mask(
            prefix_embeds=prefix_embeds,
            audio_embeds=audio_embeds,
            sign_embeds=sign_embeds,
            target_embeds=target_embeds,
            label_mask=label_mask,
            prefix_mask=prefix_mask,
            audio_mask=audio_mask,
            sign_mask=sign_mask,
        )

        return input_embeds, attn_mask, labels

    @staticmethod
    def _pool_mean_time(feat: torch.Tensor, stride: int) -> torch.Tensor:
        # feat: [B, T, D]
        if stride <= 1:
            return feat
        batch_size, seq_len, hidden_size = feat.shape
        trimmed_len = (seq_len // stride) * stride
        if trimmed_len == 0:
            return feat.mean(dim=1, keepdim=True)
        trimmed = feat[:, :trimmed_len, :]
        return trimmed.view(batch_size, trimmed_len // stride, stride, hidden_size).mean(dim=2)

    @staticmethod
    def _pool_mask_time(
        mask: torch.Tensor | None, stride: int, target_len: int
    ) -> torch.Tensor | None:
        if mask is None:
            return None
        if stride <= 1:
            return mask[:, :target_len]
        batch_size, seq_len = mask.shape
        trimmed_len = (seq_len // stride) * stride
        if trimmed_len == 0:
            return mask.max(dim=1, keepdim=True).values[:, :target_len]
        trimmed = mask[:, :trimmed_len]
        pooled = trimmed.view(batch_size, trimmed_len // stride, stride).max(dim=2).values
        return pooled[:, :target_len]

    def _collect_end_to_end_params(
        self,
        unfreeze_top_asr: bool = False,
        unfreeze_top_sign: bool = False,
        train_llm_backbone: bool = False,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        backbone_params: list[nn.Parameter] = []
        head_params: list[nn.Parameter] = []

        for param in self.asr_model.parameters():
            param.requires_grad = bool(unfreeze_top_asr)
            if param.requires_grad:
                backbone_params.append(param)

        for param in self.sign_video_model.parameters():
            param.requires_grad = bool(unfreeze_top_sign)
            if param.requires_grad:
                backbone_params.append(param)

        for param in self.llm_model.parameters():
            param.requires_grad = bool(train_llm_backbone)
            if param.requires_grad:
                backbone_params.append(param)

        for param in self.audio_projector.parameters():
            param.requires_grad = True
            head_params.append(param)

        for param in self.sign_projector.parameters():
            param.requires_grad = True
            head_params.append(param)

        if self.text_to_pose_model is not None:
            for param in self.text_to_pose_model.parameters():
                param.requires_grad = True
                head_params.append(param)

        return backbone_params, head_params

    def train(
        self,
        data: DataLoader | dict[str, DataLoader],
        batch_size: int = 32,
        optimizer: Optimizer | None = None,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        unfreeze_top_asr: bool = False,
        unfreeze_top_sign: bool = False,
        train_llm_backbone: bool = False,
        grad_accum_steps: int = 1,
        audio_pool_stride: int = 4,
        sign_pool_stride: int = 2,
        vel_loss_weight: float = 0.5,
        grad_clip_norm: float = 1.0,
        epochs: int = 1,
        ignore_idx: int = -100,
        eval_loaders: dict[str, DataLoader] | None = None,
        eval_max_batches: int | None = 200,
        eval_save_path: str | None = None,
        eval_every_epoch: bool = False,
    ) -> list[float]:
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

        backbone_params, head_params = self._collect_end_to_end_params(
            unfreeze_top_asr=unfreeze_top_asr,
            unfreeze_top_sign=unfreeze_top_sign,
            train_llm_backbone=train_llm_backbone,
        )
        trainable_params = backbone_params + head_params

        if optimizer is None:
            param_groups = []
            if backbone_params:
                param_groups.append(
                    {"params": backbone_params, "lr": lr * 0.1, "weight_decay": weight_decay}
                )
            if head_params:
                param_groups.append(
                    {"params": head_params, "lr": lr, "weight_decay": weight_decay}
                )
            opt: Optimizer = optim.AdamW(param_groups)
        else:
            opt = optimizer

        if isinstance(data, dict):
            split_loaders = data
        elif isinstance(data, DataLoader):
            split_loaders = {"default": data}
        else:
            raise ValueError(f"Unsupported training data type: {type(data)}")

        use_autocast = self.device if self.device == "cuda" else "cpu"
        step_losses: list[float] = []

        for epoch in range(epochs):
            self.set_training_mode(True)

            for split_name, loader in split_loaders.items():
                opt.zero_grad()
                accum_counter = 0
                pending_step = False

                for batch in loader:
                    with torch.autocast(
                        device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast
                    ):
                        if split_name.lower() == "asr" and batch.get("has_valid_audio") is False:
                            continue
                        if split_name.lower() == "sign language" and (
                            batch.get("has_valid_video") is False or batch.get("pixel_values_videos") is None
                        ):
                            continue

                        if split_name == "default":
                            # Fallback if a single unlabelled DataLoader was passed directly
                            prefix_ids = batch["prefix_ids"].to(self.device)
                            target_ids = batch["target_ids"].to(self.device)
                            label_mask = batch["label_mask"].to(self.device)
                            prefix_mask = (
                                batch["prefix_mask"].to(self.device)
                                if batch.get("prefix_mask") is not None
                                else None
                            )
                            embed_layer = self.llm_model.get_input_embeddings()
                            with torch.no_grad():
                                prefix_embeds = (
                                    batch["prefix_embeds"].to(self.device)
                                    if batch.get("prefix_embeds") is not None
                                    else embed_layer(prefix_ids.to(embed_layer.weight.device)).to(self.device)
                                )
                                target_embeds = (
                                    batch["target_embeds"].to(self.device)
                                    if batch.get("target_embeds") is not None
                                    else embed_layer(target_ids.to(embed_layer.weight.device)).to(self.device)
                                )

                            audio_in = batch.get("audio_input_features")
                            if audio_in is not None:
                                audio_embeds, audio_mask = self.encode_asr_model(
                                    batch, audio_pool_stride
                                )
                            else:
                                audio_embeds = torch.zeros(
                                    (prefix_embeds.shape[0], 0, self.llm_hidden_dim),
                                    dtype=prefix_embeds.dtype,
                                    device=self.device,
                                )
                                audio_mask = None

                            vid_in = batch.get("pixel_values_videos")
                            if vid_in is not None:
                                sign_embeds, sign_mask = self.encode_for_sign_model(
                                    batch, prefix_embeds.shape[0], sign_pool_stride
                                )
                            else:
                                sign_embeds = torch.zeros(
                                    (prefix_embeds.shape[0], 0, self.llm_hidden_dim),
                                    dtype=prefix_embeds.dtype,
                                    device=self.device,
                                )
                                sign_mask = None

                            input_embeds, attn_mask, labels = self._multimodal_sequence(
                                prefix_embeds=prefix_embeds,
                                audio_embeds=audio_embeds,
                                sign_embeds=sign_embeds,
                                target_embeds=target_embeds,
                                target_ids=target_ids,
                                label_mask=label_mask,
                                prefix_mask=prefix_mask,
                                audio_mask=audio_mask,
                                sign_mask=sign_mask,
                                ignore_idx=ignore_idx,
                            )
                            llm_outputs = self.llm_model(
                                inputs_embeds=input_embeds,
                                attention_mask=attn_mask,
                                labels=labels,
                            )
                            loss = llm_outputs.loss
                        else:
                            loss, _, _ = self.route_dataset_batch(
                                dataset_key=split_name,
                                batch=batch,
                                batch_size=batch_size,
                                audio_pool_stride=audio_pool_stride,
                                sign_pool_stride=sign_pool_stride,
                                vel_weight=vel_loss_weight,
                                ignore_idx=ignore_idx,
                            )

                    raw_loss_val = float(loss.item())
                    step_losses.append(raw_loss_val)

                    scaled_loss = loss / grad_accum_steps
                    scaled_loss.backward()
                    accum_counter += 1
                    pending_step = True

                    if accum_counter % grad_accum_steps == 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
                        opt.step()
                        opt.zero_grad()
                        pending_step = False

                if pending_step:
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
                    opt.step()
                    opt.zero_grad()

            if eval_loaders is not None and eval_every_epoch:
                epoch_path = (
                    f"{eval_save_path}.epoch_{epoch + 1}.json"
                    if eval_save_path is not None
                    else None
                )
                self.run_eval(
                    eval_loaders=eval_loaders,
                    max_batches_per_split=eval_max_batches,
                    save_path=epoch_path,
                )

        if eval_loaders is not None and not eval_every_epoch:
            self.run_eval(
                eval_loaders=eval_loaders,
                max_batches_per_split=eval_max_batches,
                save_path=eval_save_path,
            )

        return step_losses

    @staticmethod
    def assert_matches_route(batch, expected_route):
        if isinstance(batch, (DataFrame, Series)):
            col = "split type" if "split type" in batch else "split_type"
            batch_routes = list(batch[col].unique())
        elif isinstance(batch, list) and all(isinstance(item, dict) for item in batch):
            batch_routes = list(
                dict.fromkeys(
                    row.get("split_type") or row.get("split type")
                    for row in batch
                    if ("split_type" in row or "split type" in row)
                )
            )
        elif isinstance(batch, dict):
            routes_val = batch.get("split_type") or batch.get("split type")
            if isinstance(routes_val, list):
                batch_routes = list(dict.fromkeys(routes_val))
            elif isinstance(routes_val, str):
                batch_routes = [routes_val]
            elif all(isinstance(v, list) for v in batch.values()) and "split type" in batch:
                batch_routes = list(dict.fromkeys(batch["split type"]))
            else:
                raise ValueError(f"batch of {type(batch)} type with unsupported/missing route metadata")
        else:
            raise ValueError(f"batch of {type(batch)} type")

        if len(batch_routes) != 1 or batch_routes[0] != expected_route:
            raise ValueError(f"Route mismatch: expected {expected_route}, got {str(batch_routes)}")

        route_lower = expected_route.lower()
        if route_lower == "asr":
            if batch.get("audio_input_features") is None:
                raise ValueError("ASR route requires audio_input_features")
        elif route_lower == "sign language":
            if batch.get("pixel_values_videos") is None and batch.get("pose_input") is None:
                raise ValueError("Sign route requires pixel_values_videos or pose_input")
        elif route_lower == "parallel":
            has_prefix = batch.get("prefix_ids") is not None or batch.get("prefix_embeds") is not None
            has_target = batch.get("target_ids") is not None or batch.get("target_embeds") is not None
            if not has_prefix or not has_target:
                raise ValueError("Parallel route requires prefix and target ids/embeds")
        else:
            raise ValueError(f"Unknown route: {expected_route}")

    def encode_asr_model(
        self,
        batch,
        audio_pool_stride
    ):
        audio_in = batch["audio_input_features"].to(self.device)
        audio_mask_in = batch["audio_attention_mask"].to(self.device) if batch.get("audio_attention_mask") is not None else None

        asr_out = self.asr_model(input_features=audio_in, attention_mask=audio_mask_in)

        audio_pooled = self._pool_mean_time(asr_out.last_hidden_state, audio_pool_stride)

        audio_embeds = self.audio_projector(audio_pooled)
        audio_mask = self._pool_mask_time(
            audio_mask_in,
            audio_pool_stride,
            audio_embeds.shape[1],
        )
        return audio_embeds, audio_mask

    def encode_for_sign_model(
        self,
        batch,
        batch_size,
        sign_pool_stride,
    ):
        vid_in = batch["pixel_values_videos"].to(self.device)
        vid_out = self.sign_video_model(pixel_values=vid_in)

        sign_pooled = self._pool_mean_time(vid_out.last_hidden_state, sign_pool_stride)
        sign_embeds = self.sign_projector(sign_pooled)

        actual_bs = sign_embeds.shape[0] if batch_size is None else batch_size
        sample_mask = batch.get("video_sample_mask")
        if sample_mask is not None:
            sample_mask = sample_mask.to(device=self.device, dtype=torch.long).view(actual_bs, 1)
            sign_mask = sample_mask.expand(actual_bs, sign_embeds.shape[1])
        else:
            sign_mask = torch.ones(
                (actual_bs, sign_embeds.shape[1]), device=self.device, dtype=torch.long
            )

        return sign_embeds, sign_mask

    def route_dataset_batch(
        self,
        dataset_key,
        batch,
        batch_size=None,
        audio_pool_stride=4,
        sign_pool_stride=2,
        vel_weight=0.5,
        ignore_idx=-100,
    ):
        self.assert_matches_route(batch, dataset_key)

        embed_layer = self.llm_model.get_input_embeddings()
        embed_device = embed_layer.weight.device

        prefix_ids = batch["prefix_ids"].to(embed_device)
        target_ids = batch["target_ids"].to(embed_device)

        with torch.no_grad():
            prefix_embeds = (
                batch["prefix_embeds"].to(self.device)
                if batch.get("prefix_embeds") is not None
                else embed_layer(prefix_ids).to(self.device)
            )
            target_embeds = (
                batch["target_embeds"].to(self.device)
                if batch.get("target_embeds") is not None
                else embed_layer(target_ids).to(self.device)
            )

        prefix_mask = (
            batch["prefix_mask"].to(self.device)
            if batch.get("prefix_mask") is not None
            else None
        )
        label_mask = batch["label_mask"].to(self.device)
        target_ids_dev = target_ids.to(self.device)
        actual_batch_size = prefix_ids.shape[0] if batch_size is None else prefix_ids.shape[0]

        empty_audio = torch.zeros(
            (actual_batch_size, 0, self.llm_hidden_dim),
            dtype=prefix_embeds.dtype,
            device=self.device,
        )
        empty_sign = torch.zeros(
            (actual_batch_size, 0, self.llm_hidden_dim),
            dtype=prefix_embeds.dtype,
            device=self.device,
        )

        route_lower = dataset_key.lower()
        if route_lower == "asr":
            audio_embeds, audio_mask = self.encode_asr_model(batch, audio_pool_stride)
            sign_embeds, sign_mask = empty_sign, None
        elif route_lower == "sign language":
            if batch.get("pixel_values_videos") is None and batch.get("pose_input") is None:
                raise ValueError("Sign route requires pixel_values_videos or pose_input")
            audio_embeds, audio_mask = empty_audio, None
            if batch.get("pixel_values_videos") is not None:
                sign_embeds, sign_mask = self.encode_for_sign_model(
                    batch, batch_size, sign_pool_stride
                )
            else:
                sign_embeds, sign_mask = empty_sign, None
        elif route_lower == "parallel":
            audio_embeds, audio_mask = empty_audio, None
            sign_embeds, sign_mask = empty_sign, None
        else:
            raise ValueError(f"Unknown dataset_key: {dataset_key}")

        input_embeds, attn_mask, labels = self._multimodal_sequence(
            prefix_embeds=prefix_embeds,
            audio_embeds=audio_embeds,
            sign_embeds=sign_embeds,
            target_embeds=target_embeds,
            target_ids=target_ids_dev,
            label_mask=label_mask,
            prefix_mask=prefix_mask,
            audio_mask=audio_mask,
            sign_mask=sign_mask,
            ignore_idx=ignore_idx,
        )

        llm_out = self.llm_model(
            inputs_embeds=input_embeds,
            attention_mask=attn_mask,
            labels=labels,
        )
        total_loss = llm_out.loss

        target_pose = batch.get("target_pose")
        pose_input = batch.get("pose_input")
        if (
            route_lower == "sign language"
            and self.text_to_pose_model is not None
            and target_pose is not None
            and pose_input is not None
        ):
            pose_in = pose_input.to(self.device)
            pose_tgt = target_pose.to(self.device)
            pred_pose = self.text_to_pose_model(pose_in)
            pose_loss = nn.functional.mse_loss(pred_pose, pose_tgt)
            vel_loss = nn.functional.mse_loss(
                pred_pose[:, 1:, :] - pred_pose[:, :-1, :],
                pose_tgt[:, 1:, :] - pose_tgt[:, :-1, :],
            )
            total_loss = total_loss + pose_loss + vel_weight * vel_loss

        return total_loss, llm_out, labels

    def set_training_mode(self, is_train: bool) -> None:
        self.llm_model.train(is_train)
        self.asr_model.train(is_train)
        self.sign_video_model.train(is_train)
        self.audio_projector.train(is_train)
        self.sign_projector.train(is_train)
        if self.text_to_pose_model is not None:
            self.text_to_pose_model.train(is_train)

    @staticmethod
    def _compute_text_metrics(
        hypotheses: list[str],
        references: list[str],
        split_name: str,
    ) -> dict[str, Any]:
        if len(hypotheses) == 0:
            return {
                "samples": 0,
                "chrf++": 0.0,
                "bleu": 0.0,
                "norm_edit_sim": 0.0,
            }

        refs_nested = [[r] for r in references]

        chrfpp = CHRFScore(n_word_order=2)
        chrfpp_score = float(chrfpp(hypotheses, refs_nested).item())

        bleu = BLEUScore(n_gram=4, smooth=False)
        bleu_score = float(bleu(hypotheses, refs_nested).item())

        edit_sims: list[float] = []
        for hyp, ref in zip(hypotheses, references):
            dist = float(edit_distance([list(hyp)], [list(ref)]).item())
            denom = max(len(hyp), len(ref), 1)
            edit_sims.append(1.0 - (dist / denom))

        metrics: dict[str, Any] = {
            "samples": len(hypotheses),
            "chrf++": chrfpp_score,
            "bleu": bleu_score,
            "norm_edit_sim": sum(edit_sims) / max(len(edit_sims), 1),
        }

        if split_name.lower() == "asr":
            wer_metric = evaluate.load("wer")
            cer_metric = evaluate.load("cer")
            metrics["wer"] = float(
                wer_metric.compute(predictions=hypotheses, references=references)
            )
            metrics["cer"] = float(
                cer_metric.compute(predictions=hypotheses, references=references)
            )

        return metrics

    def generate_for_batch(
        self,
        batch: dict[str, Any],
        split_name: str,
        max_new_tokens: int = 128,
        audio_pool_stride: int = 4,
        sign_pool_stride: int = 2,
    ) -> tuple[list[str], list[str]]:
        embed_layer = self.llm_model.get_input_embeddings()
        embed_device = embed_layer.weight.device

        prefix_ids = batch["prefix_ids"].to(embed_device)
        actual_batch_size = prefix_ids.shape[0]

        with torch.no_grad():
            prefix_embeds = (
                batch["prefix_embeds"].to(self.device)
                if batch.get("prefix_embeds") is not None
                else embed_layer(prefix_ids).to(self.device)
            )

        if batch.get("prefix_mask") is not None:
            prefix_mask = batch["prefix_mask"].to(
                device=self.device, dtype=torch.long
            )
        else:
            prefix_mask = torch.ones(
                (actual_batch_size, prefix_embeds.shape[1]),
                device=self.device,
                dtype=torch.long,
            )

        route_lower = split_name.lower()
        if route_lower == "asr" and batch.get("audio_input_features") is not None:
            audio_embeds, audio_mask = self.encode_asr_model(batch, audio_pool_stride)
            if audio_mask is None:
                audio_mask = torch.ones(
                    (actual_batch_size, audio_embeds.shape[1]),
                    device=self.device,
                    dtype=torch.long,
                )
            else:
                audio_mask = audio_mask.to(device=self.device, dtype=torch.long)
        else:
            audio_embeds = torch.zeros(
                (actual_batch_size, 0, self.llm_hidden_dim),
                dtype=prefix_embeds.dtype,
                device=self.device,
            )
            audio_mask = torch.zeros(
                (actual_batch_size, 0),
                dtype=torch.long,
                device=self.device,
            )

        if route_lower == "sign language" and batch.get("pixel_values_videos") is not None:
            sign_embeds, sign_mask = self.encode_for_sign_model(
                batch, actual_batch_size, sign_pool_stride
            )
            if sign_mask is None:
                sign_mask = torch.ones(
                    (actual_batch_size, sign_embeds.shape[1]),
                    device=self.device,
                    dtype=torch.long,
                )
            else:
                sign_mask = sign_mask.to(device=self.device, dtype=torch.long)
        else:
            sign_embeds = torch.zeros(
                (actual_batch_size, 0, self.llm_hidden_dim),
                dtype=prefix_embeds.dtype,
                device=self.device,
            )
            sign_mask = torch.zeros(
                (actual_batch_size, 0),
                dtype=torch.long,
                device=self.device,
            )

        prompt_embeds = torch.cat(
            [prefix_embeds, audio_embeds, sign_embeds], dim=1
        )
        prompt_mask = torch.cat(
            [prefix_mask, audio_mask, sign_mask], dim=1
        )
        prompt_len = prompt_embeds.shape[1]

        tokenizer = getattr(self.llm_processor, "tokenizer", self.llm_processor)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        eos_id = tokenizer.eos_token_id

        prev_use_cache = getattr(self.llm_model.config, "use_cache", None)
        if prev_use_cache is not None:
            self.llm_model.config.use_cache = True

        try:
            with torch.no_grad():
                gen_ids = self.llm_model.generate(
                    inputs_embeds=prompt_embeds,
                    attention_mask=prompt_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
        finally:
            if prev_use_cache is not None:
                self.llm_model.config.use_cache = prev_use_cache

        if gen_ids.ndim == 2 and gen_ids.shape[1] >= prompt_len and gen_ids.shape[1] > max_new_tokens:
            new_ids = gen_ids[:, prompt_len:]
        else:
            new_ids = gen_ids

        hyps = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        refs = tokenizer.batch_decode(batch["target_ids"], skip_special_tokens=True)
        return [h.strip() for h in hyps], [r.strip() for r in refs]

    @staticmethod
    def _aggregate_global_eval(
        metrics_by_split: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        #nll is Negative Log-Likelihood which measures the total "surprise" or joint probability of an entire sequence of tokens
        global_nll_sum = 0.0
        global_tokens = 0
        global_loss_sum = 0.0
        global_batches = 0
        global_pose_loss_sum = 0.0
        global_pose_batches = 0
        split_nlls: list[float] = []

        for split_name, stats in metrics_by_split.items():
            if split_name == "overall":
                continue
            batches = int(stats.get("batches", 0))
            valid_tokens = int(stats.get("valid_tokens", 0))
            nll_sum = float(stats.get("nll_sum", 0.0))
            avg_loss = float(stats.get("avg_loss", 0.0))
            token_nll = float(stats.get("token_nll", 0.0))

            global_nll_sum += nll_sum
            global_tokens += valid_tokens
            global_loss_sum += avg_loss * batches
            global_batches += batches
            if batches > 0:
                split_nlls.append(token_nll)

            pose_batches = int(stats.get("pose_batches", 0))
            if pose_batches > 0:
                global_pose_loss_sum += float(stats.get("pose_loss_sum", 0.0))
                global_pose_batches += pose_batches

        micro_nll = global_nll_sum / max(global_tokens, 1)
        micro_ppl = float(torch.exp(torch.tensor(min(micro_nll, 20.0))).item())
        macro_nll = sum(split_nlls) / max(len(split_nlls), 1)
        macro_ppl = float(torch.exp(torch.tensor(min(macro_nll, 20.0))).item())

        summary: dict[str, Any] = {
            "splits_evaluated": len(split_nlls),
            "batches": global_batches,
            "total_valid_tokens": global_tokens,
            "avg_loss": global_loss_sum / max(global_batches, 1),
            "micro_token_nll": micro_nll,
            "micro_perplexity": micro_ppl,
            "macro_token_nll": macro_nll,
            "macro_perplexity": macro_ppl,
        }
        if global_pose_batches > 0:
            summary["mean_pose_loss"] = global_pose_loss_sum / global_pose_batches
        return summary

    def evaluate_split(
            self,
            eval_loader: DataLoader,
            split_name: str,
            max_batches: int | None = None,
            max_gen_batches: int | None = 50,
            max_new_tokens: int = 128,
            ignore_idx: int = -100,
            audio_pool_stride: int = 4,
            sign_pool_stride: int = 2,
        ) -> dict[str, Any]:
            total_loss = 0.0
            total_nll_sum = 0.0
            total_valid_tokens = 0
            pose_loss_sum = 0.0
            pose_batches = 0
            batch_count = 0
            use_autocast = self.device == "cuda"

            with torch.no_grad():
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast
                ):
                    for batch in eval_loader:
                        if max_batches is not None and batch_count >= max_batches:
                            break
                        if split_name.lower() == "asr" and batch.get("has_valid_audio") is False:
                            continue
                        if split_name.lower() == "sign language" and (
                            batch.get("has_valid_video") is False
                            or batch.get("pixel_values_videos") is None
                        ):
                            continue

                        loss, outputs, labels = self.route_dataset_batch(
                            dataset_key=split_name,
                            batch=batch,
                            ignore_idx=ignore_idx,
                        )

                        valid_tokens = int((labels != ignore_idx).sum().item())
                        loss_val = float(loss.item())
                        nll_val = float(outputs.loss.item())

                        total_loss += loss_val
                        if valid_tokens > 0:
                            total_nll_sum += nll_val * valid_tokens
                            total_valid_tokens += valid_tokens

                        if (
                            split_name.lower() == "sign language"
                            and self.text_to_pose_model is not None
                            and batch.get("target_pose") is not None
                            and batch.get("pose_input") is not None
                        ):
                            pose_loss_sum += max(loss_val - nll_val, 0.0)
                            pose_batches += 1

                        batch_count += 1

            avg_batch_loss = total_loss / max(batch_count, 1)
            avg_token_nll = total_nll_sum / max(total_valid_tokens, 1)
            perplexity = float(torch.exp(torch.tensor(min(avg_token_nll, 20.0))).item())

            effective_gen_cap = max_gen_batches
            if max_batches is not None and effective_gen_cap is not None:
                effective_gen_cap = min(max_batches, effective_gen_cap)

            all_hyps: list[str] = []
            all_refs: list[str] = []
            gen_batches = 0

            with torch.no_grad():
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast
                ):
                    for batch in eval_loader:
                        if effective_gen_cap is not None and gen_batches >= effective_gen_cap:
                            break
                        if split_name.lower() == "asr" and batch.get("has_valid_audio") is False:
                            continue
                        if split_name.lower() == "sign language" and (
                            batch.get("has_valid_video") is False
                            or batch.get("pixel_values_videos") is None
                        ):
                            continue

                        hyps, refs = self.generate_for_batch(
                            batch=batch,
                            split_name=split_name,
                            max_new_tokens=max_new_tokens,
                            audio_pool_stride=audio_pool_stride,
                            sign_pool_stride=sign_pool_stride,
                        )
                        all_hyps.extend(hyps)
                        all_refs.extend(refs)
                        gen_batches += 1

            text_metrics = self._compute_text_metrics(all_hyps, all_refs, split_name)

            result: dict[str, Any] = {
                "split": split_name,
                "batches": batch_count,
                "gen_batches": gen_batches,
                "valid_tokens": total_valid_tokens,
                "nll_sum": total_nll_sum,
                "avg_loss": avg_batch_loss,
                "token_nll": avg_token_nll,
                "perplexity": perplexity,
                "pose_loss_sum": pose_loss_sum,
                "pose_batches": pose_batches,
                "hypotheses": all_hyps,
                "references": all_refs,
            }
            result.update(text_metrics)
            return result

    def run_eval(
        self,
        eval_loaders: dict[str, DataLoader],
        max_batches_per_split: int | None = 200,
        max_gen_batches_per_split: int | None = 50,
        max_new_tokens: int = 128,
        save_path: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        prev_training = self.llm_model.training
        self.set_training_mode(False)

        metrics_by_split: dict[str, dict[str, Any]] = {}
        corpus_hyps: list[str] = []
        corpus_refs: list[str] = []

        try:
            for split_name, eval_loader in eval_loaders.items():
                split_metrics = self.evaluate_split(
                    eval_loader=eval_loader,
                    split_name=split_name,
                    max_batches=max_batches_per_split,
                    max_gen_batches=max_gen_batches_per_split,
                    max_new_tokens=max_new_tokens,
                )
                metrics_by_split[split_name] = split_metrics
                corpus_hyps.extend(split_metrics.get("hypotheses", []))
                corpus_refs.extend(split_metrics.get("references", []))
                print(
                    f"[eval:{split_name}] nll={split_metrics['token_nll']:.4f} "
                    f"ppl={split_metrics['perplexity']:.2f} "
                    f"chrF++={split_metrics['chrf++']:.4f} "
                    f"BLEU={split_metrics['bleu']:.4f}"
                )
        finally:
            if prev_training:
                self.set_training_mode(True)

        overall = self._aggregate_global_eval(metrics_by_split)
        corpus_refs_nested = [[r] for r in corpus_refs]
        overall["corpus_chrfpp"] = (
            float(CHRFScore(n_word_order=2)(corpus_hyps, corpus_refs_nested).item())
            if corpus_hyps
            else 0.0
        )
        overall["corpus_bleu"] = (
            float(BLEUScore(n_gram=4, smooth=False)(corpus_hyps, corpus_refs_nested).item())
            if corpus_hyps
            else 0.0
        )
        metrics_by_split["overall"] = overall

        if save_path is not None:
            import json

            serializable = {
                k: {kk: vv for kk, vv in v.items() if kk not in ("hypotheses", "references")}
                for k, v in metrics_by_split.items()
            }
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(serializable, f, indent=2)

        return metrics_by_split
