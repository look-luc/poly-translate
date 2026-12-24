import os
import subprocess
import tempfile
from typing import Any, Optional

from datasets import (
    Audio,
    Features,
    IterableDataset,
    Value,
    concatenate_datasets,
    get_dataset_config_names,
    load_dataset,
)
from dotenv import load_dotenv

from src.data.fleurs import high_resource_data
from src.data.sign_lang_data import build_sign_language_pool
from src.data.waxal_codes import WAXAL_LANG_CODE

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

load_dotenv()
hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")

REPO_ID = "SignerX/SignVerse-2M"
DOWNLOAD_DIR = "./SignVerse-2M"
HF_TOKEN = None

NORMALIZED_FEATURES = Features(
    {
        "split_type": Value("string"),
        "source": Value("string"),
        "language": Value("string"),
        "prompt_text": Value("string"),
        "text": Value("string"),
        "media_ref": Value("string"),
        "media_bytes": Value("binary"),
    }
)


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, dict):
        path_val = val.get("path")
        if path_val:
            return str(path_val).strip()
        return ""
    return str(val).strip()


def _extract_media_ref_and_bytes(val: Any) -> tuple[str, bytes]:
    if val is None:
        return "", b""
    if isinstance(val, dict):
        path_val = val.get("path")
        media_ref = str(path_val).strip() if path_val else ""
        raw_bytes = val.get("bytes")
        if isinstance(raw_bytes, (bytes, bytearray)):
            return media_ref, bytes(raw_bytes)
        return media_ref, b""
    if isinstance(val, (bytes, bytearray)):
        return "", bytes(val)
    return str(val).strip(), b""


def _normalize_to_split_schema(
    ds: IterableDataset,
    split_type: str,
    source_name: str,
    language_fn,
    text_fn,
    prompt_text_fn=None,
    media_ref_fn=None,
) -> IterableDataset:
    """Normalize a streaming dataset into NORMALIZED_FEATURES without decoding audio/video."""
    col_names = ds.column_names or []
    cols_to_remove = [c for c in col_names if c not in NORMALIZED_FEATURES]

    def _map_row(ex: dict[str, Any]) -> dict[str, Any]:
        raw_media = media_ref_fn(ex) if media_ref_fn is not None else ""
        media_ref, media_bytes = _extract_media_ref_and_bytes(raw_media)
        return {
            "split_type": split_type,
            "source": source_name,
            "language": _clean_str(language_fn(ex)),
            "prompt_text": _clean_str(prompt_text_fn(ex)) if prompt_text_fn is not None else "",
            "text": _clean_str(text_fn(ex)),
            "media_ref": media_ref,
            "media_bytes": media_bytes,
        }

    return ds.map(
        _map_row,
        remove_columns=cols_to_remove,
        features=NORMALIZED_FEATURES,
    ).filter(lambda ex: len(ex["text"]) > 0)


def load_waxal_lang(
    waxal_lang: str,
    waxal_code: str,
    streaming: bool = True,
) -> Optional[IterableDataset]:
    """Load a single Waxal ASR language subset without torchcodec audio decoding."""
    config_name = f"{waxal_code}_asr"
    try:
        ds = load_dataset(
            "google/WaxalNLP",
            config_name,
            split="train",
            streaming=streaming,
            token=hf_token,
        )
        if hasattr(ds, "features") and ds.features and "audio" in ds.features:
            ds = ds.cast_column("audio", Audio(decode=False))
        return _normalize_to_split_schema(
            ds,
            split_type="asr",
            source_name="waxal_asr",
            language_fn=lambda ex: ex.get("language") or waxal_code,
            text_fn=lambda ex: ex.get("transcription"),
            media_ref_fn=lambda ex: ex.get("audio"),
        )
    except Exception as primary_exc:
        parquet_glob = f"hf://datasets/google/WaxalNLP/data/ASR/{waxal_code}/*.parquet"
        try:
            ds_pq = load_dataset(
                "parquet",
                data_files=parquet_glob,
                split="train",
                streaming=streaming,
                token=hf_token,
            )
            if hasattr(ds_pq, "features") and ds_pq.features and "audio" in ds_pq.features:
                ds_pq = ds_pq.cast_column("audio", Audio(decode=False))
            return _normalize_to_split_schema(
                ds_pq,
                split_type="asr",
                source_name="waxal_asr_parquet",
                language_fn=lambda ex: ex.get("language") or waxal_code,
                text_fn=lambda ex: ex.get("transcription"),
                media_ref_fn=lambda ex: ex.get("audio"),
            )
        except Exception as pq_exc:
            print(
                f"Warning: skipping Waxal {waxal_lang} ({config_name}) | "
                f"primary error: {primary_exc} | fallback error: {pq_exc}"
            )
            return None


def _build_asr_stream() -> IterableDataset:
    print("Grabbing FLEURS data...")
    all_langs = [c for c in get_dataset_config_names("google/fleurs") if c != "all"]
    low_med_langs = [lang for lang in all_langs if lang not in high_resource_data]

    fleurs_list: list[IterableDataset] = []
    for lang in low_med_langs:
        ds_f = load_dataset("google/fleurs", lang, split="train", streaming=True, token=hf_token)
        if hasattr(ds_f, "features") and ds_f.features and "audio" in ds_f.features:
            ds_f = ds_f.cast_column("audio", Audio(decode=False))
        fleurs_list.append(
            _normalize_to_split_schema(
                ds_f,
                split_type="asr",
                source_name="fleurs",
                language_fn=lambda ex, l=lang: ex.get("language") or l,
                text_fn=lambda ex: ex.get("transcription") or ex.get("raw_transcription"),
                media_ref_fn=lambda ex: ex.get("audio"),
            )
        )

    print("Grabbing Hypa-Speech-10k data...")
    hypa_ds = load_dataset("hypaai/Hypa-Speech-10k", split="train", streaming=True, token=hf_token)
    if hasattr(hypa_ds, "features") and hypa_ds.features and "audio" in hypa_ds.features:
        hypa_ds = hypa_ds.cast_column("audio", Audio(decode=False))
    high_resource = {"english", "french", "spanish", "arabic"}
    either_low_med_raw = hypa_ds.filter(
        lambda x: _clean_str(x.get("src_lang")).lower() not in high_resource
        or _clean_str(x.get("tgt_lang")).lower() not in high_resource
    )
    either_low_med = _normalize_to_split_schema(
        either_low_med_raw,
        split_type="asr",
        source_name="hypa_speech_10k",
        language_fn=lambda ex: f"{ex.get('src_lang', '')}->{ex.get('tgt_lang', '')}",
        text_fn=lambda ex: (
            ex.get("text")
            or ex.get("transcription")
            or ex.get("tgt_text")
            or ex.get("src_text")
        ),
        media_ref_fn=lambda ex: ex.get("audio"),
    )

    print("Grabbing Google Waxal data...")
    waxal_subsets: list[IterableDataset] = []
    for waxal_lang, waxal_code in WAXAL_LANG_CODE.items():
        print(f"Getting {waxal_lang} ({waxal_code}_asr) data...")
        lang_ds = load_waxal_lang(waxal_lang, waxal_code, streaming=True)
        if lang_ds is not None:
            waxal_subsets.append(lang_ds)

    if not waxal_subsets:
        raise RuntimeError("No Google Waxal ASR subsets could be loaded.")

    ds_participant = load_dataset(
        "lookitsluc1/participant_data", split="train", streaming=True, token=hf_token
    )
    if not isinstance(ds_participant, IterableDataset):
        ds_participant = ds_participant.to_iterable_dataset()
    if hasattr(ds_participant, "features") and ds_participant.features and "audio" in ds_participant.features:
        ds_participant = ds_participant.cast_column("audio", Audio(decode=False))
    participant_norm = _normalize_to_split_schema(
        ds_participant,
        split_type="asr",
        source_name="lookitsluc1/participant_data",
        language_fn=lambda ex: ex.get("language") or ex.get("lang") or "",
        text_fn=lambda ex: ex.get("text") or ex.get("transcription") or "",
        media_ref_fn=lambda ex: ex.get("audio") or ex.get("path") or "",
    )

    ds_flores = load_dataset(
        "openlanguagedata/flores_plus", "default", split="dev", streaming=True, token=hf_token
    )
    if not isinstance(ds_flores, IterableDataset):
        ds_flores = ds_flores.to_iterable_dataset()
    flores_norm = _normalize_to_split_schema(
        ds_flores,
        split_type="asr",
        source_name="openlanguagedata/flores_plus",
        language_fn=lambda ex: ex.get("iso_639_3") or ex.get("language") or "",
        text_fn=lambda ex: ex.get("text") or "",
    )

    return concatenate_datasets(
        fleurs_list
        + [either_low_med]
        + waxal_subsets
        + [participant_norm, flores_norm]
    )


def _build_sign_stream(sign_pool_raw: int = 0) -> IterableDataset:
    print("Grabbing SignVerse-2M data...")
    sign_raw = load_dataset(REPO_ID, split="train", streaming=True, token=hf_token)
    sign_ds = _normalize_to_split_schema(
        sign_raw,
        split_type="sign language",
        source_name=REPO_ID,
        language_fn=lambda ex: ex.get("language") or ex.get("lang") or "",
        text_fn=lambda ex: ex.get("text") or ex.get("caption") or ex.get("subtitle"),
        media_ref_fn=lambda ex: ex.get("video") or ex.get("path") or ex.get("file") or "",
    )

    if sign_pool_raw == 1:
        pool_raw = build_sign_language_pool(include_quarantined=False)
        pool_ds = _normalize_to_split_schema(
            pool_raw,
            split_type="sign language",
            source_name="sign_pool",
            language_fn=lambda ex: (
                ex.get("sign_language")
                or ex.get("language")
                or ex.get("caption_language")
                or ""
            ),
            text_fn=lambda ex: ex.get("text") or "",
            media_ref_fn=lambda ex: ex.get("media_ref") or "",
        )
        return concatenate_datasets([sign_ds, pool_ds])
    return sign_ds


def _extract_parallel_pair(row: dict[str, Any], cfg_fallback: str = "") -> tuple[str, str, str, str]:
    src_lang = _clean_str(row.get("src_lang"))
    tgt_lang = _clean_str(row.get("tgt_lang"))
    src_text = _clean_str(row.get("src_text"))
    tgt_text = _clean_str(row.get("tgt_text"))

    if (not src_text or not tgt_text) and isinstance(row.get("translation"), dict):
        trans = row["translation"]
        langs = list(trans.keys())
        if len(langs) >= 2:
            src_lang = src_lang or langs[0]
            tgt_lang = tgt_lang or langs[1]
            src_text = src_text or _clean_str(trans.get(langs[0]))
            tgt_text = tgt_text or _clean_str(trans.get(langs[1]))

    if (not src_lang or not tgt_lang) and "-" in cfg_fallback:
        parts = cfg_fallback.split("-", 1)
        src_lang = src_lang or parts[0]
        tgt_lang = tgt_lang or parts[1]

    return src_lang, tgt_lang, src_text, tgt_text


def _build_parallel_stream() -> IterableDataset:
    smol_configs = get_dataset_config_names("google/smol")
    print(f"Found {len(smol_configs)} google/smol subsets.")

    smol_streams: list[IterableDataset] = []
    for config in smol_configs:
        print(f"Loading smol config {config}...")
        try:
            ds_s = load_dataset("google/smol", name=config, split="train", streaming=True, token=hf_token)
        except Exception as exc:
            print(f"Warning: skipping smol config {config} -> {exc}")
            continue

        if not isinstance(ds_s, IterableDataset):
            ds_s = ds_s.to_iterable_dataset()

        smol_streams.append(
            _normalize_to_split_schema(
                ds_s,
                split_type="parallel",
                source_name=f"google/smol:{config}",
                language_fn=lambda ex, cfg=config: (
                    f"{_extract_parallel_pair(ex, cfg)[0]}->{_extract_parallel_pair(ex, cfg)[1]}"
                ),
                prompt_text_fn=lambda ex, cfg=config: _extract_parallel_pair(ex, cfg)[2],
                text_fn=lambda ex, cfg=config: _extract_parallel_pair(ex, cfg)[3],
            ).filter(lambda ex: len(ex["prompt_text"]) > 0 and len(ex["text"]) > 0)
        )

    opus_configs = get_dataset_config_names("Helsinki-NLP/opus-100")
    opus_streams: list[IterableDataset] = []
    for cfg in opus_configs:
        try:
            ds_o = load_dataset("Helsinki-NLP/opus-100", cfg, split="train", streaming=True, token=hf_token)
        except Exception:
            continue

        if not isinstance(ds_o, IterableDataset):
            ds_o = ds_o.to_iterable_dataset()

        opus_streams.append(
            _normalize_to_split_schema(
                ds_o,
                split_type="parallel",
                source_name=f"opus-100:{cfg}",
                language_fn=lambda ex, c=cfg: (
                    f"{_extract_parallel_pair(ex, c)[0]}->{_extract_parallel_pair(ex, c)[1]}"
                ),
                prompt_text_fn=lambda ex, c=cfg: _extract_parallel_pair(ex, c)[2],
                text_fn=lambda ex, c=cfg: _extract_parallel_pair(ex, c)[3],
            ).filter(lambda ex: len(ex["prompt_text"]) > 0 and len(ex["text"]) > 0)
        )

    all_parallel = smol_streams + opus_streams
    if not all_parallel:
        raise RuntimeError("No parallel datasets could be loaded.")

    return concatenate_datasets(all_parallel)


def decode_audio_bytes_ffmpeg(audio_bytes: bytes, target_sr: int = 16000) -> Optional[tuple[Any, int]]:
    """Optional fallback for Opus/OGG/MP4 bytes that soundfile cannot read directly."""
    import numpy as np

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            tmp.name,
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return None
        wav = np.frombuffer(proc.stdout, dtype=np.float32)
        return wav, target_sr


def get_data(streaming: bool = True) -> dict[str, IterableDataset]:
    if not streaming:
        raise ValueError(
            "This pipeline is configured for streaming=True to avoid materializing "
            "multi-hundred-GB / TB corpora in memory."
        )

    return {
        "asr": _build_asr_stream(),
        "sign language": _build_sign_stream(),
        "parallel": _build_parallel_stream(),
    }


def make_splits(
    raw_stream: IterableDataset,
    eval_ratio_size: float = 0.2,
    shuffle_buffer: int = 10000,
    seed: int = 42,
):
    shuffled = raw_stream.shuffle(buffer_size=shuffle_buffer, seed=seed)
    eval_threshold = int(eval_ratio_size * 100)

    eval_stream = shuffled.filter(
        lambda example, idx: (idx % 100) < eval_threshold,
        with_indices=True,
    )
    train_stream = shuffled.filter(
        lambda example, idx: (idx % 100) >= eval_threshold,
        with_indices=True,
    )
    return eval_stream, train_stream


def build_all_splits(
    data: dict[str, IterableDataset],
    eval_ratio_size: float = 0.2,
    seed: int = 42,
):
    train_split, eval_split = {}, {}
    for name, raw_stream in data.items():
        eval_ds, train_ds = make_splits(
            raw_stream=raw_stream,
            eval_ratio_size=eval_ratio_size,
            seed=seed,
        )
        train_split[name] = train_ds
        eval_split[name] = eval_ds
    return train_split, eval_split
