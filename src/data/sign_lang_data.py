import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from datasets import (
    Features,
    IterableDataset,
    Value,
    concatenate_datasets,
    load_dataset,
)
from huggingface_hub import snapshot_download


@dataclass(frozen=True)
class SignDatasetSpec:
    repo_id: str
    sign_language: str
    caption_language: str
    task_type: str  # "continuous_translation" | "isolated_gloss" | "fingerspelling" | "landmarks_only"
    config_name: Optional[str] = None
    split: str = "train"
    fallback_splits: tuple[str, ...] = ("test", "validation")
    gated: bool = False
    quarantined: bool = False
    text_keys: tuple[str, ...] = ("text", "caption", "sentence", "gloss", "label", "translation")
    media_keys: tuple[str, ...] = ("video", "pose", "landmarks", "sequences", "image", "path", "file")


SIGN_POOL_SPECS: list[SignDatasetSpec] = [
    # ASL
    SignDatasetSpec("Voxel51/WLASL", "ASL", "en", "isolated_gloss"),
    SignDatasetSpec("Dayeer/WLASL", "ASL", "en", "isolated_gloss"),
    SignDatasetSpec("ZahidYasinMittha/American-Sign-Language-Dataset", "ASL", "en", "isolated_gloss"),
    SignDatasetSpec("PSewmuthu/How2Sign_Holistic", "ASL", "en", "continuous_translation"),
    SignDatasetSpec("pedroodb/glosl-flores_asl", "ASL", "en", "continuous_translation"),
    # Chinese Sign Language (CSL)
    SignDatasetSpec("ZechengLi19/CSL-News", "CSL", "zh", "continuous_translation"),
    SignDatasetSpec("ZechengLi19/CSL-News_pose", "CSL", "zh", "continuous_translation"),
    SignDatasetSpec("rzhao/CSL-Clinic", "CSL", "zh", "continuous_translation", split="test"),
    # German Sign Language (DGS) — replacements for quarantined/gated continuous & fingerspelling pools
    SignDatasetSpec("shakibyzn/phoenix14t-features", "DGS", "de", "continuous_translation"),
    SignDatasetSpec("merterm/intensified-phoenix-14-t", "DGS", "de", "continuous_translation"),
    SignDatasetSpec("fhswf/wholebody-pose-estimation-fingerspelling", "DGS", "de", "fingerspelling"),
    # Indic Sign Languages — replacements for gated Exploration-Lab/iSign
    SignDatasetSpec("Vedant3907/Hindi-Sign-Language-Dataset", "ISL/HI", "hi", "isolated_gloss"),
    SignDatasetSpec("HarshadDeshmukh/Marathi-Sign-Language-Dataset", "ISL/MR", "mr", "isolated_gloss"),
    SignDatasetSpec("vidit031/isl-isolated-40words", "ISL", "en", "isolated_gloss"),
    SignDatasetSpec(
        "kirandevraj/ISL-Fingerspelling",
        "ISL",
        "en",
        "fingerspelling",
        config_name="fingerspelling_annotations",
    ),
    SignDatasetSpec("Hemg/Indian_sign_language_dataset", "ISL", "en", "isolated_gloss"),
    # Other Regional Sign Languages
    SignDatasetSpec("LangTech-MT/LSC-Parlament", "LSC", "ca", "continuous_translation"),
    SignDatasetSpec("AAILab/KSL-LEX", "KSL", "ko", "isolated_gloss"),
    SignDatasetSpec("CrocoSign/pjm-segments", "PJM", "pl", "continuous_translation"),
    SignDatasetSpec("Ahmed-Alethary/arabic-sign-language-sigml", "ArSL", "ar", "isolated_gloss"),
    SignDatasetSpec("Birat-Poudel/Nepali-Sign-Language-Character-Dataset", "NSL", "ne", "fingerspelling"),
    SignDatasetSpec("joyzinhw/Brazilian-Sign-Language-Alphabet-Dataset", "Libras", "pt", "fingerspelling"),
    # Archive / non-streaming repos (pull via snapshot_download into scratch instead of load_dataset)
    SignDatasetSpec("Kateht/VOYA_VSL", "VSL", "vi", "landmarks_only", quarantined=True),
    SignDatasetSpec("AnnaKlez/STS-Mocap-v1", "STS", "sv", "landmarks_only", quarantined=True),
    SignDatasetSpec("Siruyy/asl-static-landmarks-v1", "ASL", "en", "fingerspelling", quarantined=True),
    SignDatasetSpec("Namonpas/thai-sign-language-tsl51", "TSL", "th", "isolated_gloss", quarantined=True),
    SignDatasetSpec("CrocoSign/pjm-data", "PJM", "pl", "continuous_translation", quarantined=True),
    SignDatasetSpec(
        "PishangShedappp/malaysian-sign-language-dataset-v1",
        "MSL",
        "ms",
        "isolated_gloss",
        quarantined=True,
    ),
    SignDatasetSpec("Bakhtyar12/Pakistani-Sign-Language", "PSL", "ur/en", "isolated_gloss", quarantined=True),
]

UNIFIED_SIGN_FEATURES = Features(
    {
        "source": Value("string"),
        "sign_language": Value("string"),
        "caption_language": Value("string"),
        "task_type": Value("string"),
        "text": Value("string"),
        "media_ref": Value("string"),
    }
)


def _extract_first_str(row: dict, keys: tuple[str, ...]) -> str:
    for k in keys:
        if k in row and row[k] is not None:
            val = row[k]
            if isinstance(val, dict):
                return str(val.get("path") or val.get("bytes") or "")
            s = str(val).strip()
            if s:
                return s
    return ""


def _normalize_row(row: dict, spec: SignDatasetSpec) -> dict:
    return {
        "source": spec.repo_id,
        "sign_language": spec.sign_language,
        "caption_language": spec.caption_language,
        "task_type": spec.task_type,
        "text": _extract_first_str(row, spec.text_keys),
        "media_ref": _extract_first_str(row, spec.media_keys),
    }


def load_single_sign_spec(
    spec: SignDatasetSpec,
    streaming: bool = True,
    token: Optional[str] = None,
    include_quarantined: bool = False,
    log_quarantined: bool = False,
) -> Optional[IterableDataset]:
    if spec.quarantined and not include_quarantined:
        if log_quarantined:
            print(f"Skipping quarantined sign repo: {spec.repo_id} ({spec.sign_language})")
        return None

    if spec.gated and not token:
        print(f"Skipping gated sign repo (no token): {spec.repo_id} ({spec.sign_language})")
        return None

    splits_to_try = (spec.split, *(s for s in spec.fallback_splits if s != spec.split))
    last_exc: Optional[Exception] = None

    for split_name in splits_to_try:
        try:
            ds = load_dataset(
                spec.repo_id,
                spec.config_name,
                split=split_name,
                streaming=streaming,
                token=token,
            )
            if ds is None:
                continue
            if not isinstance(ds, IterableDataset):
                ds = ds.to_iterable_dataset()

            col_names = ds.column_names or []
            cols_to_remove = [c for c in col_names if c not in UNIFIED_SIGN_FEATURES]
            mapped = ds.map(
                lambda ex, s=spec: _normalize_row(ex, s),
                remove_columns=cols_to_remove,
                features=UNIFIED_SIGN_FEATURES,
            )
            return mapped.filter(
                lambda ex: len(ex["text"]) > 0 or spec.task_type == "landmarks_only"
            )
        except Exception as exc:
            last_exc = exc
            if spec.gated and ("gated" in str(exc).lower() or "401" in str(exc) or "403" in str(exc)):
                print(f"Skipping gated sign repo (no access): {spec.repo_id} ({spec.sign_language})")
                return None

    print(f"Warning: skipping {spec.repo_id} ({spec.sign_language}) -> {last_exc}")
    return None


def build_sign_language_pool(
    specs: Iterable[SignDatasetSpec] = SIGN_POOL_SPECS,
    only_sentence_translation: bool = False,
    include_quarantined: bool = False,
    log_quarantined: bool = False,
) -> IterableDataset:
    hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
    streams: list[IterableDataset] = []
    for spec in specs:
        if only_sentence_translation and spec.task_type != "continuous_translation":
            continue
        stream = load_single_sign_spec(
            spec,
            streaming=True,
            token=hf_token,
            include_quarantined=include_quarantined,
            log_quarantined=log_quarantined,
        )
        if stream is not None:
            streams.append(stream)

    if not streams:
        raise RuntimeError("No sign language streams were successfully loaded.")

    return concatenate_datasets(streams)


def download_quarantined_snapshots(
    dest_root: str | Path,
    specs: Iterable[SignDatasetSpec] = SIGN_POOL_SPECS,
) -> dict[str, Path]:
    hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
    root = Path(dest_root)
    downloaded: dict[str, Path] = {}

    for spec in specs:
        if not spec.quarantined:
            continue
        target_dir = root / spec.repo_id.replace("/", "__")
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            local_path = snapshot_download(
                repo_id=spec.repo_id,
                repo_type="dataset",
                local_dir=str(target_dir),
                token=hf_token,
            )
            downloaded[spec.repo_id] = Path(local_path)
            print(f"Downloaded {spec.repo_id} -> {local_path}")
        except Exception as exc:
            print(f"Warning: failed snapshot download for {spec.repo_id} -> {exc}")

    return downloaded
