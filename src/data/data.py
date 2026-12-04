import os
from typing import Optional

from datasets import (
    Audio,
    Features,
    IterableDataset,
    Value,
    concatenate_datasets,
    get_dataset_config_names,
    load_dataset,
)
from sign_lang_data import build_sign_language_pool
from waxal_codes import WAXAL_LANG_CODE

from data.fleurs import high_resource_data

# 1. Enable fast downloads for large files
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

REPO_ID = "SignerX/SignVerse-2M"
DOWNLOAD_DIR = "./SignVerse-2M"
HF_TOKEN = None

UNIFIED_FEATURES = Features(
    {
        "source": Value("string"),
        "language": Value("string"),
        "text": Value("string"),
    }
)


def _to_unified_iterable(
    ds: IterableDataset,
    source_name: str,
    language_fn,
    text_fn,
) -> IterableDataset:
    """Project a streaming dataset into UNIFIED_FEATURES while dropping invalid rows."""
    cols_to_remove = [c for c in ds.column_names if c not in UNIFIED_FEATURES]
    return (
        ds.map(
            lambda ex: {
                "source": source_name,
                "language": str(language_fn(ex) or ""),
                "text": str(text_fn(ex) or ""),
            },
            remove_columns=cols_to_remove,
            features=UNIFIED_FEATURES,
        )
        .filter(lambda ex: len(ex["text"].strip()) > 0)
    )


def load_waxal_lang(
    waxal_lang: str,
    waxal_code: str,
    streaming: bool = True,
) -> Optional[IterableDataset]:
    """Load a single Waxal ASR language subset normalized to UNIFIED_FEATURES."""
    config_name = f"{waxal_code}_asr"
    try:
        ds = load_dataset(
            "google/WaxalNLP",
            config_name,
            split="train",
            streaming=streaming,
        )
        if "audio" in ds.features:
            ds = ds.cast_column("audio", Audio(decode=False))
        return _to_unified_iterable(
            ds,
            source_name="waxal_asr",
            language_fn=lambda ex: ex.get("language") or waxal_code,
            text_fn=lambda ex: ex.get("transcription"),
        )
    except Exception as primary_exc:
        parquet_glob = f"hf://datasets/google/WaxalNLP/data/ASR/{waxal_code}/*.parquet"
        try:
            ds_pq = load_dataset(
                "parquet",
                data_files=parquet_glob,
                split="train",
                streaming=streaming,
            )
            return _to_unified_iterable(
                ds_pq,
                source_name="waxal_asr_parquet",
                language_fn=lambda ex: ex.get("language") or waxal_code,
                text_fn=lambda ex: ex.get("transcription"),
            )
        except Exception as pq_exc:
            print(
                f"Warning: skipping Waxal {waxal_lang} ({config_name}) | "
                f"primary error: {primary_exc} | fallback error: {pq_exc}"
            )
            return None


def get_data(streaming: bool = True) -> dict[str, IterableDataset]:
    if not streaming:
        raise ValueError(
            "This pipeline is configured for streaming=True to avoid materializing "
            "multi-hundred-GB / TB corpora in memory."
        )

    print("Grabbing FLEURS data...")
    all_langs = [c for c in get_dataset_config_names("google/fleurs") if c != "all"]
    low_med_langs = [lang for lang in all_langs if lang not in high_resource_data]

    fleurs_list: list[IterableDataset] = []
    for lang in low_med_langs:
        ds_f = load_dataset("google/fleurs", lang, split="train", streaming=True)
        if "audio" in ds_f.features:
            ds_f = ds_f.cast_column("audio", Audio(decode=False))
        fleurs_list.append(
            _to_unified_iterable(
                ds_f,
                source_name="fleurs",
                language_fn=lambda ex, l=lang: ex.get("language") or l,
                text_fn=lambda ex: ex.get("transcription") or ex.get("raw_transcription"),
            )
        )

    print("Grabbing Hypa-Speech-10k data...")
    hypa_ds = load_dataset("hypaai/Hypa-Speech-10k", split="train", streaming=True)
    high_resource = {"english", "french", "spanish", "arabic"}
    either_low_med_raw = hypa_ds.filter(
        lambda x: str(x.get("src_lang", "")).lower() not in high_resource
        or str(x.get("tgt_lang", "")).lower() not in high_resource
    )
    either_low_med = _to_unified_iterable(
        either_low_med_raw,
        source_name="hypa_speech_10k",
        language_fn=lambda ex: f"{ex.get('src_lang', '')}->{ex.get('tgt_lang', '')}",
        text_fn=lambda ex: ex.get("text")
        or ex.get("transcription")
        or ex.get("tgt_text")
        or ex.get("src_text"),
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

    print("Grabbing SignVerse-2M data...")
    sign_raw = load_dataset(
        REPO_ID,
        split="train",
        streaming=True,
    )
    sign_ds = _to_unified_iterable(
        sign_raw,
        source_name="signverse_2m",
        language_fn=lambda ex: ex.get("language") or ex.get("lang") or "",
        text_fn=lambda ex: ex.get("text") or ex.get("caption") or ex.get("subtitle"),
    )

    combined_fleurs = concatenate_datasets(fleurs_list)
    combined_waxal = concatenate_datasets(waxal_subsets)

    ds_participant = load_dataset("lookitsluc1/participant_data",split="train")

    ds_flores = load_dataset("openlanguagedata/flores_plus", "default", split="train")

    all_configs = get_dataset_config_names("google/smol")
    print(f"Found {len(all_configs)} subsets.")

    all_datasets = []
    for config in all_configs:
        print(f"Loading {config}...")
        all_datasets.append(load_dataset("google/smol", name=config))
    ds_smol = concatenate_datasets(all_datasets)

    configs = get_dataset_config_names("Helsinki-NLP/opus-100")

    normalized_splits = []
    for cfg in configs:
        # Some configs in opus-100 only have test/validation splits (e.g., zero-shot pairs like fr-nl)
        try:
            ds = load_dataset("Helsinki-NLP/opus-100", cfg, split="train")
        except ValueError:
            continue

        src, tgt = cfg.split("-")
        ds = ds.map(
            lambda row: {
                "src_lang": src,
                "tgt_lang": tgt,
                "src_text": row["translation"][src],
                "tgt_text": row["translation"][tgt],
            },
            remove_columns=["translation"],
            num_proc=4,
        )
        normalized_splits.append(ds)

    combined_dataset_Helsinki_NLP = concatenate_datasets(normalized_splits)


    data = {
        "asr": concatenate_datasets([combined_fleurs, either_low_med, combined_waxal, ds_participant, ds_flores]),
        "sign language": concatenate_datasets([sign_ds, build_sign_language_pool()]),
        "parallel": concatenate_datasets([ds_smol, combined_dataset_Helsinki_NLP])
    }
    return data
