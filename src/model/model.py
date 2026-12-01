from types import ModuleType

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import Optimizer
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
        llm_backbone_model_name: str = "Qwen/Qwen3.6-27B",
    ) -> None:
        self.device: str = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

        # 1. Central multimodal LLM backbone
        self.llm_processor = AutoProcessor.from_pretrained(llm_backbone_model_name)
        self.llm_model = AutoModelForMultimodalLM.from_pretrained(
            llm_backbone_model_name,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device != "cuda":
            self.llm_model.to(self.device)

        # 2. Speech encoder (w2v-bert-2.0 outputs frame-level hidden states)
        self.asr_feature_extractor = AutoFeatureExtractor.from_pretrained(asr_model)
        self.asr_model = Wav2Vec2BertModel.from_pretrained(asr_model).to(self.device)
        self.processor = AutoProcessor.from_pretrained(asr_model)

        # 3. Continuous video encoder (use VideoMAEModel for features, not PreTraining)
        self.sign_image_processor = VideoMAEImageProcessor.from_pretrained(sign_lang_model)
        self.sign_video_model = VideoMAEModel.from_pretrained(sign_lang_model).to(self.device)

        # 4. Trainable projectors into Qwen3.6-27B's hidden space (5120)
        self.llm_hidden_dim = self.llm_model.config.text_config.hidden_size
        self.asr_hidden_dim = self.asr_model.config.hidden_size
        self.vid_hidden_dim = self.sign_video_model.config.hidden_size

        self.audio_projector = nn.Sequential(
            nn.Linear(asr_hidden_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
        ).to(self.device)

        self.sign_projector = nn.Sequential(
            nn.Linear(vid_hidden_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
        ).to(self.device)

        # 5. Custom Text-to-Pose module (to be trained/fine-tuned on target sign languages)
        self.text_to_pose_model = None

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

        # Note: if label_mask is 0 only for *unsupervised* target tokens that should still
        # be attended to as context (rather than padding), pass a separate target_valid_mask.
        target_mask = label_mask.to(dtype=dtype, device=device)

        return torch.cat([prefix_mask, audio_mask, sign_mask, target_mask], dim=1)

    def _multimodal_sequence(
        self,
        prefix_embeds,      # [B, L_pre, D_llm]
        audio_embeds,       # [B, L_aud, D_llm] (or empty if audio absent)
        sign_embeds,        # [B, L_sgn, D_llm] (or empty if video absent)
        target_embeds,      # [B, L_tgt, D_llm]
        target_ids,         # [B, L_tgt]
        label_mask, # [B, L_tgt] (1 for supervised target tokens, 0 for padding)
        ignore_idx = -100
    ):
        input_embeds = torch.concat(
            [prefix_embeds, audio_embeds, sign_embeds, target_embeds],
            dim=1
        )

        pre_len = prefix_embeds.shape[1]
        aud_len = audio_embeds.shape[1]
        sgn_len = sign_embeds.shape[1]
        target_len = target_ids.shape[1]

        non_target_lables = torch.full(
            size=(prefix_embeds.shape[0], pre_len + aud_len + sgn_len),
            fill_value=ignore_idx,
            dtype=torch.long,
            device=prefix_embeds.device
        )

        supervised_target_labels = torch.where(label_mask == 1, target_ids, ignore_idx)
        labels = torch.concat(
            [non_target_lables, supervised_target_labels, target_embeds, label_mask]
        )

        atten_mask = self._build_attention_mask(
            prefix_embeds,
            audio_embeds,
            sign_embeds,
            target_embeds,
            label_mask
        )

        return input_embeds, atten_mask, labels

    def train(
        self,
        data,
        batch_size:int=32,
        optimizer: type[Optimizer]|None = None,
        lr=1e-3,
        weight_decay:float=0.01,
        unfreeze_top_asr:bool = False,
        unfreeze_top_sign:bool = False,
        audio_pool_stride:int = 4,
        sign_pool_stride:int = 2,
        vel_loss_weight:float = 0.5,
        grad_clip_norm:float = 1.0
    ):
        if optimizer is None:
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        hidden_dim = self.llm_hidden_dim

        for attr in ("blank_token_id", "pad_token_id", "bos_token_id", "eos_token_id"):
            token_id = getattr(self.processor.tokenizer, attr, None)
            if token_id is not None:
                ctc_blanc_id = int(token_id)

        self.llm_model.train()
        self.asr_model.train()
        self.sign_video_model.train()

        optimizer.zero_grad()
