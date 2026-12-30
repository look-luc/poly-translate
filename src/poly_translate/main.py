import io
import os
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from torchcodec.decoders._video_decoder import VideoDecoder

from src.data.data import build_all_splits, decode_audio_bytes_ffmpeg, get_data
from src.model.model import System


def _decode_bytes_to_wav_sr(raw_bytes: bytes, target_sr: int) -> tuple[np.ndarray, int] | None:
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        return np.asarray(wav, dtype=np.float32), int(sr)
    except Exception:
        decoded = decode_audio_bytes_ffmpeg(raw_bytes, target_sr=target_sr)
        if decoded is None:
            return None
        wav, sr = decoded
        return np.asarray(wav, dtype=np.float32), int(sr)


def _load_audio_16k(
    media_ref,
    media_bytes: bytes | bytearray | None = None,
    target_sr: int = 16000,
) -> np.ndarray | None:
    try:
        wav: np.ndarray | None = None
        sr: int = target_sr

        if media_bytes:
            res = _decode_bytes_to_wav_sr(bytes(media_bytes), target_sr=target_sr)
            if res is None:
                return None
            wav, sr = res
        elif not media_ref:
            return None
        elif isinstance(media_ref, dict):
            if media_ref.get("array") is not None:
                wav = np.asarray(media_ref["array"], dtype=np.float32)
                sr = int(media_ref.get("sampling_rate", target_sr))
            elif media_ref.get("bytes") is not None:
                res = _decode_bytes_to_wav_sr(bytes(media_ref["bytes"]), target_sr=target_sr)
                if res is None:
                    return None
                wav, sr = res
            elif media_ref.get("path") and os.path.exists(media_ref["path"]):
                wav_raw, sr_raw = sf.read(media_ref["path"], dtype="float32")
                wav, sr = np.asarray(wav_raw, dtype=np.float32), int(sr_raw)
            else:
                return None
        elif isinstance(media_ref, (bytes, bytearray)):
            res = _decode_bytes_to_wav_sr(bytes(media_ref), target_sr=target_sr)
            if res is None:
                return None
            wav, sr = res
        elif isinstance(media_ref, str):
            if media_ref.startswith(("http://", "https://", "{")) or not os.path.exists(media_ref):
                return None
            wav_raw, sr_raw = sf.read(media_ref, dtype="float32")
            wav, sr = np.asarray(wav_raw, dtype=np.float32), int(sr_raw)
        else:
            return None

        if wav is None or wav.size == 0:
            return None
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != target_sr:
            new_len = int(round(len(wav) * target_sr / sr))
            if new_len <= 0:
                return None
            x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            wav = np.interp(x_new, x_old, wav).astype(np.float32)
        return wav.astype(np.float32)
    except Exception as exc:
        print(f"Warning: failed to decode ASR audio ref ({media_ref!r}): {exc}")
        return None

def decode_sample_vid(
    media_ref: Any,
    media_bytes: bytes | bytearray | None = None,
    target_frames: int = 16,
    device: str = "cpu",
) -> torch.Tensor | None:
    decoder: VideoDecoder | None = None
    raw_frames: torch.Tensor | None = None

    try:
        if media_bytes:
            decoder = VideoDecoder(bytes(media_bytes), device=device)
        elif isinstance(media_ref, dict):
            if media_ref.get("array") is not None:
                raw_frames = torch.as_tensor(media_ref["array"])
            elif media_ref.get("bytes") is not None:
                decoder = VideoDecoder(bytes(media_ref["bytes"]), device=device)
            elif media_ref.get("path") and os.path.exists(media_ref["path"]):
                decoder = VideoDecoder(media_ref["path"], device=device)
        elif isinstance(media_ref, (bytes, bytearray)):
            decoder = VideoDecoder(bytes(media_ref), device=device)
        elif isinstance(media_ref, str) and os.path.exists(media_ref):
            decoder = VideoDecoder(media_ref, device=device)

        if decoder is not None:
            num_frames = decoder.metadata.num_frames
            if not num_frames:
                return None
            indices = (
                torch.linspace(0, num_frames - 1, steps=target_frames)
                .round()
                .long()
                .tolist()
            )
            return decoder.get_frames_at(indices).data

        if raw_frames is not None:
            if raw_frames.numel() == 0:
                return None
            indices = torch.linspace(0, len(raw_frames) - 1, steps=target_frames).round().long()
            return raw_frames[indices]
    except Exception as exc:
        print(f"Warning: failed to decode sign video ref ({media_ref!r}): {exc}")
        return None

    return None


def pad_and_mask(
    sequences: list[list[int] | torch.Tensor],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = [torch.as_tensor(seq, dtype=torch.long) for seq in sequences]
    padded = pad_sequence(tensors, batch_first=True, padding_value=pad_token_id)

    lengths = torch.tensor([t.numel() for t in tensors], dtype=torch.long)
    mask = (torch.arange(padded.size(1)).unsqueeze(0) < lengths.unsqueeze(1)).long()

    return padded, mask

def make_collate_fn(
    system: System,
    max_length: int = 512,
    ignore_idx: int = -100,
    max_audio_seconds: float = 20.0,
):
    tokenizer = getattr(system.llm_processor, "tokenizer", system.llm_processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    embed_layer = system.llm_model.get_input_embeddings()
    embed_device = embed_layer.weight.device
    target_sr = int(getattr(system.asr_feature_extractor, "sampling_rate", 16000))
    num_frames = int(getattr(system.sign_video_model.config, "num_frames", 16))
    half_max_len = max(1, max_length // 2)

    def _encode_text_ids(prompt: str, target: str) -> tuple[list[int], list[int]]:
        p_ids = tokenizer(
            prompt, truncation=True, max_length=half_max_len, add_special_tokens=True
        )["input_ids"]
        t_ids = tokenizer(
            target, truncation=True, max_length=half_max_len, add_special_tokens=False
        )["input_ids"]
        if not t_ids:
            t_ids = [int(tokenizer.eos_token_id)]
        return list(p_ids), list(t_ids)

    def collate_sign_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        prefix_id_list: list[list[int]] = []
        target_id_list: list[list[int]] = []
        clips: list[torch.Tensor] = []
        valid_idx: list[int] = []

        for idx, item in enumerate(batch):
            prompt = f"[{item['source']} | {item['language']}] "
            p_ids, t_ids = _encode_text_ids(prompt, item["text"])
            prefix_id_list.append(p_ids)
            target_id_list.append(t_ids)

            frames = decode_sample_vid(
                item.get("media_ref"),
                media_bytes=item.get("media_bytes"),
                target_frames=num_frames,
            )
            if frames is not None and frames.numel() > 0:
                clips.append(frames)
                valid_idx.append(idx)

        padded_prefix, prefix_mask = pad_and_mask(prefix_id_list, tokenizer.pad_token_id)
        padded_target, label_mask = pad_and_mask(target_id_list, tokenizer.pad_token_id)

        with torch.no_grad():
            prefix_embeds = embed_layer(padded_prefix.to(embed_device)).detach().cpu()
            target_embeds = embed_layer(padded_target.to(embed_device)).detach().cpu()

        has_valid_video = bool(valid_idx)
        full_pixels: torch.Tensor | None = None
        video_sample_mask = torch.zeros(len(batch), dtype=torch.long)

        if has_valid_video:
            proc = system.sign_image_processor(clips, return_tensors="pt")
            pixels = proc.get("pixel_values_videos") or proc.get("pixel_values")
            if pixels is not None:
                full_pixels = torch.zeros(
                    (len(batch), *pixels.shape[1:]),
                    dtype=pixels.dtype,
                )
                for row_i, batch_i in enumerate(valid_idx):
                    full_pixels[batch_i] = pixels[row_i].cpu()
                    video_sample_mask[batch_i] = 1
            else:
                has_valid_video = False

        return {
            "split_type": ["sign language" for _ in batch],
            "has_valid_video": has_valid_video,
            "pixel_values_videos": full_pixels,
            "video_sample_mask": video_sample_mask,
            "prefix_ids": padded_prefix,
            "prefix_embeds": prefix_embeds,
            "prefix_mask": prefix_mask,
            "target_ids": padded_target,
            "target_embeds": target_embeds,
            "label_mask": label_mask,
        }

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        if batch and all(item.get("split_type") == "sign language" for item in batch):
            return collate_sign_fn(batch)

        prefix_id_list: list[torch.Tensor] = []
        target_id_list: list[torch.Tensor] = []
        split_types: list[str] = []

        asr_wavs: list[np.ndarray] = []
        asr_indices: list[int] = []

        for idx, item in enumerate(batch):
            split_type = item.get("split_type", "")
            split_types.append(split_type)

            prompt = f"[{item['source']} | {item['language']}] "
            p_ids, t_ids = _encode_text_ids(prompt, item["text"])

            prefix_id_list.append(torch.tensor(p_ids, dtype=torch.long))
            target_id_list.append(torch.tensor(t_ids, dtype=torch.long))

            if split_type == "asr":
                wav = _load_audio_16k(
                    item.get("media_ref"),
                    media_bytes=item.get("media_bytes"),
                    target_sr=target_sr,
                )
                max_audio_samples = int(max_audio_seconds * target_sr)
                if wav is not None and wav.size > 0:
                    if max_audio_samples > 0 and wav.shape[0] > max_audio_samples:
                        wav = wav[:max_audio_samples]
                    asr_wavs.append(wav)
                    asr_indices.append(idx)

        padded_prefix = pad_sequence(
            prefix_id_list, batch_first=True, padding_value=tokenizer.pad_token_id
        )
        prefix_mask = (padded_prefix != tokenizer.pad_token_id).long()

        padded_target = pad_sequence(
            target_id_list, batch_first=True, padding_value=tokenizer.pad_token_id
        )
        label_mask = (padded_target != tokenizer.pad_token_id).long()

        with torch.no_grad():
            prefix_embeds = embed_layer(padded_prefix.to(embed_device)).detach().cpu()
            target_embeds = embed_layer(padded_target.to(embed_device)).detach().cpu()

        out: dict[str, Any] = {
            "split_type": split_types,
            "prefix_ids": padded_prefix,
            "prefix_embeds": prefix_embeds,
            "prefix_mask": prefix_mask,
            "target_embeds": target_embeds,
            "target_ids": padded_target,
            "label_mask": label_mask,
        }

        out["has_valid_audio"] = bool(asr_wavs)
        if asr_wavs:
            feats = system.asr_feature_extractor(
                asr_wavs,
                sampling_rate=target_sr,
                return_tensors="pt",
                padding=True,
                return_attention_mask=True,
            )
            feat_tensor = feats["input_features"]
            full_feats = torch.zeros(
                (len(batch), *feat_tensor.shape[1:]),
                dtype=feat_tensor.dtype,
            )
            for row_i, batch_i in enumerate(asr_indices):
                full_feats[batch_i] = feat_tensor[row_i]
            out["audio_input_features"] = full_feats

            if "attention_mask" in feats:
                mask_tensor = feats["attention_mask"]
                full_mask = torch.zeros(
                    (len(batch), *mask_tensor.shape[1:]),
                    dtype=mask_tensor.dtype,
                )
                for row_i, batch_i in enumerate(asr_indices):
                    full_mask[batch_i] = mask_tensor[row_i]
                out["audio_attention_mask"] = full_mask

        return out

    return collate_fn


def main(
    train: bool,
    eval_after: bool,
    batch_size: int = 4,
    grad_accum_steps: int = 8,
    epochs: int = 1,
    lr: float = 3e-4,
    max_batches_per_split: int | None = 200,
    max_gen_batches_per_split: int | None = 50,
    max_new_tokens: int = 128,
    eval_ratio_size: float = 0.2,
    num_workers: int = 0,
) -> None:
    banner = (
        "=== Run Config ===\n"
        f"  train                 : {train}\n"
        f"  eval                  : {eval_after}\n"
        f"  batch_size            : {batch_size}\n"
        f"  grad_accum_steps      : {grad_accum_steps}\n"
        f"  epochs                : {epochs}\n"
        f"  lr                    : {lr}\n"
        f"  max_batches_per_split : {max_batches_per_split}\n"
        f"  max_gen_batches       : {max_gen_batches_per_split}\n"
        f"  max_new_tokens        : {max_new_tokens}\n"
        f"  eval_ratio_size       : {eval_ratio_size}\n"
        f"  num_workers           : {num_workers}\n"
        "=================="
    )
    print(banner)
    raw_data = get_data(streaming=True)
    train_splits, eval_splits = build_all_splits(
        raw_data, eval_ratio_size=eval_ratio_size, seed=42
    )

    system = System()
    collate_fn = make_collate_fn(system)

    train_loaders = {
        split_name: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
        for split_name, ds in train_splits.items()
    }
    eval_loaders = {
        split_name: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
        for split_name, ds in eval_splits.items()
    }

    output_dir = os.environ.get(
        "PERSISTENT_OUTPUT_DIR", os.environ.get("LOCAL_OUTPUT_DIR", "./outputs")
    )
    os.makedirs(output_dir, exist_ok=True)

    if train:
        system.train(
            data=train_loaders,
            batch_size=batch_size,
            lr=lr,
            unfreeze_top_asr=True,
            unfreeze_top_sign=True,
            grad_accum_steps=grad_accum_steps,
            epochs=epochs,
            eval_loaders=None,
            eval_max_batches=max_batches_per_split,
            eval_save_path=os.path.join(output_dir, "epoch_eval_metrics.json"),
            eval_every_epoch=True,
        )

    if eval_after:
        metrics = system.run_eval(
            eval_loaders=eval_loaders,
            max_batches_per_split=max_batches_per_split,
            max_gen_batches_per_split=max_gen_batches_per_split,
            max_new_tokens=max_new_tokens,
            save_path=os.path.join(output_dir, "final_eval_metrics.json"),
        )
        print("Eval metrics:", metrics)
