"""Deterministic remote preprocessing (DDSP-SVC 6.3 features) for a Kaggle GPU kernel.

Design constraints implemented here:

* every clip is processed with a **local** RNG seeded from ``(train.seed, split, rel_path)``,
  so pitch-augmentation keyshifts and volume shifts are independent of file order, worker count
  and prior clips (Python's salted ``hash`` is never used);
* all six DDSP-SVC streams (``units``, ``mel``, ``aug_mel``, ``f0``, ``volume``, ``aug_vol``) are
  extracted, required to share one frame count and to be **>= crop_len** frames, which makes the
  infinite-recursion failure mode of ``AudioDataset`` unreachable;
* train features are stored as fp16 and validation features as fp32 (``store_dtype`` per split);
* any per-clip error aborts the run immediately (no silent ``skip/`` moves, no partial success);
* outputs are published as a deterministic ``features.tar`` plus a hash-pinned
  ``preprocess_manifest.json`` and a human-readable ``pitch_aug_dict.json``.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import os
import random
import shutil
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..security import ensure_within, sha256_file, validate_relative_posix_path
from . import common

log = logging.getLogger(__name__)

MANIFEST_NAME = "preprocess_manifest.json"
PITCH_AUG_JSON = "pitch_aug_dict.json"
PITCH_AUG_NPY = "pitch_aug_dict.npy"
SPLITS = ("train", "val")
FEATURE_STREAMS = ("units", "mel", "aug_mel", "f0", "volume", "aug_vol")


class PreprocessError(common.RemoteError):
    """A clip could not be turned into valid, long-enough feature streams."""


@dataclass(frozen=True)
class ClipPlan:
    split: str
    rel: str
    src: Path


@dataclass(frozen=True)
class Extractors:
    f0: Any
    volume: Any
    mel: Any
    units: Any
    device: str


def _checked_dtype(value: Any, *, what: str) -> str:
    if value not in {"fp16", "fp32"}:
        raise common.RemoteSpecError(f"{what} must be 'fp16' or 'fp32'")
    return str(value)


def _int_setting(section: Mapping[str, Any], key: str, *, minimum: int = 0) -> int:
    value = section.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise common.RemoteSpecError(f"spec key {key!r} must be an integer >= {minimum}")
    return value


def _float_setting(section: Mapping[str, Any], key: str) -> float:
    value = section.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise common.RemoteSpecError(f"spec key {key!r} must be a number")
    return float(value)


def compute_crop_len(data: Mapping[str, Any]) -> int:
    """Exactly DDSP-SVC's ``AudioDataset.crop_len = int(waveform_sec * sr / hop)``."""
    sample_rate = _int_setting(data, "sampling_rate", minimum=8000)
    block_size = _int_setting(data, "block_size", minimum=1)
    duration = _float_setting(data, "duration")
    crop_len = int(duration * sample_rate / block_size)
    if crop_len < 1:
        raise common.RemoteSpecError("computed crop_len must be positive")
    return crop_len


def plan_clips(
    data_root: str | os.PathLike[str],
    features_root: str | os.PathLike[str],
    *,
    extensions: tuple[str, ...] | list[str],
) -> list[ClipPlan]:
    """Enumerate ``<data_root>/<split>/audio`` recursively (sorted) and validate every name."""
    if not extensions:
        raise common.RemoteSpecError("data.extensions must not be empty")
    suffixes = {f".{str(ext).lower().lstrip('.')}" for ext in extensions}
    root = Path(data_root)
    plans: list[ClipPlan] = []
    for split in SPLITS:
        audio_dir = root / split / "audio"
        if not audio_dir.is_dir():
            raise PreprocessError(f"dataset is missing {split}/audio")
        files = sorted(path for path in audio_dir.rglob("*") if path.is_file())
        if not files:
            raise PreprocessError(f"{split}/audio contains no clips")
        for path in files:
            relative = path.relative_to(audio_dir).as_posix()
            validate_relative_posix_path(relative, what=f"{split} clip")
            if path.suffix.lower() not in suffixes:
                raise PreprocessError(f"unexpected non-audio file in {split}/audio: {relative}")
            plans.append(ClipPlan(split=split, rel=relative, src=path))
    return plans


def _safe_output(features_root: Path, split: str, relative: str) -> Path:
    return ensure_within(features_root, f"{split}/{relative}")


def process_clip(
    plan: ClipPlan,
    *,
    extractors: Extractors,
    data: Mapping[str, Any],
    features_root: str | os.PathLike[str],
    seed: int,
    crop_len: int,
    use_pitch_aug: bool,
    store_dtype: str,
    inference_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Extract, validate and persist one clip; any failure raises (fail-fast)."""
    import librosa
    import numpy as np
    import torch

    sample_rate = int(data["sampling_rate"])
    block_size = int(data["block_size"])
    target_root = Path(features_root)
    clip_seed = common.derive_seed(seed, plan.split, plan.rel)
    rng = random.Random(clip_seed)  # noqa: S311 - deterministic augmentation, not crypto
    try:
        audio, _ = librosa.load(str(plan.src), sr=sample_rate)
        if audio.ndim > 1:
            audio = librosa.to_mono(audio)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise PreprocessError("audio is empty or non-finite")
        audio_t = torch.from_numpy(audio).float().to(extractors.device).unsqueeze(0)
        lock = inference_lock or _NULL_LOCK
        with lock:
            volume = np.asarray(extractors.volume.extract(audio))
            mel_t = extractors.mel.extract(audio_t, sample_rate)
            mel = mel_t.squeeze().detach().cpu().numpy()
            max_amp = float(torch.max(torch.abs(audio_t))) + 1e-5
            max_shift = min(1.0, float(np.log10(1.0 / max_amp)))
            log10_vol_shift = rng.uniform(-1.0, max_shift)
            keyshift = rng.uniform(-5.0, 5.0) if use_pitch_aug else 0.0
            aug_mel_t = extractors.mel.extract(
                audio_t * (10**log10_vol_shift), sample_rate, keyshift=keyshift
            )
            aug_mel = aug_mel_t.squeeze().detach().cpu().numpy()
            aug_vol = np.asarray(extractors.volume.extract(audio * (10**log10_vol_shift)))
            units_t = extractors.units.encode(audio_t, sample_rate, block_size)
            units = units_t.squeeze().detach().cpu().numpy()
            f0 = np.asarray(extractors.f0.extract(audio, uv_interp=False), dtype=np.float64)
    except PreprocessError:
        raise
    except Exception as exc:
        raise PreprocessError(
            f"{plan.split}/{plan.rel}: feature extraction failed: {type(exc).__name__}: {exc}"
        ) from exc

    if f0.ndim != 1:
        f0 = f0.reshape(-1)
    voiced = f0 != 0
    if not voiced.any():
        raise PreprocessError(f"{plan.split}/{plan.rel}: F0 extraction found no voiced frames")
    if not voiced.all():
        f0[~voiced] = np.interp(np.flatnonzero(~voiced), np.flatnonzero(voiced), f0[voiced])

    streams: dict[str, Any] = {
        "units": units,
        "mel": mel,
        "aug_mel": aug_mel,
        "f0": f0,
        "volume": volume,
        "aug_vol": aug_vol,
    }
    streams, _lengths = common.align_feature_streams(
        streams, crop_len=crop_len, rel_path=f"{plan.split}/{plan.rel}"
    )

    dtype_by_stream = {
        "units": store_dtype,
        "mel": store_dtype,
        "aug_mel": store_dtype,
        "f0": "fp32",
        "volume": "fp32",
        "aug_vol": "fp32",
    }
    for name in FEATURE_STREAMS:
        target = _safe_output(target_root, plan.split, f"{name}/{plan.rel}.npy")
        target.parent.mkdir(parents=True, exist_ok=True)
        dtype = np.float16 if dtype_by_stream[name] == "fp16" else np.float32
        array = np.ascontiguousarray(np.asarray(streams[name]), dtype=dtype)
        if not np.isfinite(array).all():  # fp16 overflow after the cast is a hard error
            raise PreprocessError(f"{plan.split}/{plan.rel}: stream {name} overflows {dtype}")
        np.save(target, array)

    audio_target = _safe_output(target_root, plan.split, f"audio/{plan.rel}")
    audio_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(plan.src, audio_target)

    frames = int(np.asarray(streams["f0"]).shape[0])
    return {
        "split": plan.split,
        "rel": plan.rel,
        "keyshift": float(keyshift),
        "frames": frames,
        "seed": clip_seed,
    }


_NULL_LOCK = threading.Lock()


def _run_clips(plans: list[ClipPlan], worker: Any, *, workers: int) -> list[dict[str, Any]]:
    """Run clip tasks; the first failure cancels everything and re-raises (fail-fast)."""
    if workers <= 1:
        return [worker(plan) for plan in plans]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, plan) for plan in plans]
        results: dict[concurrent.futures.Future[dict[str, Any]], dict[str, Any]] = {}
        try:
            for future in concurrent.futures.as_completed(futures):
                results[future] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return [results[future] for future in futures]


def _write_pitch_aug(
    features_root: Path,
    records: list[dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    import numpy as np

    aggregate: dict[str, Any] = {"schema_version": 1, "seed": seed}
    for split in SPLITS:
        entries = {r["rel"]: r["keyshift"] for r in records if r["split"] == split}
        if not entries:
            raise PreprocessError(f"split {split} produced no clips")
        for rel, keyshift in entries.items():
            if not isinstance(keyshift, float) or not (-5.0001 <= keyshift <= 5.0001):
                raise PreprocessError(f"{split}/{rel}: keyshift {keyshift!r} outside [-5, 5]")
        if split == "val" and any(value != 0.0 for value in entries.values()):
            raise PreprocessError("validation split must not use pitch augmentation")
        split_dir = features_root / split
        np.save(split_dir / PITCH_AUG_NPY, {name: float(value) for name, value in entries.items()})
        common.save_json(
            split_dir / PITCH_AUG_JSON,
            {"schema_version": 1, "split": split, "entries": entries},
        )
        aggregate[split] = entries
    common.save_json(features_root / PITCH_AUG_JSON, aggregate)
    return aggregate


def _feature_manifest(
    features_root: Path,
    *,
    spec: Mapping[str, Any],
    crop_len: int,
    records: list[dict[str, Any]],
    store_dtypes: Mapping[str, str],
) -> dict[str, Any]:
    files = []
    for path in sorted(features_root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(features_root).as_posix()
        validate_relative_posix_path(relative, what="feature file")
        files.append({"path": relative, "sha256": sha256_file(path), "size_bytes": path.stat().st_size})
    if not files:
        raise PreprocessError("feature tree is empty")
    listing = "".join(f"{entry['path']}\t{entry['sha256']}\n" for entry in files)
    splits: dict[str, Any] = {}
    for split in SPLITS:
        clips = {r["rel"]: r for r in records if r["split"] == split}
        splits[split] = {
            "store_dtype": store_dtypes[split],
            "count": len(clips),
            "clips": {
                rel: {"frames": int(record["frames"]), "keyshift": float(record["keyshift"])}
                for rel, record in sorted(clips.items())
            },
        }
    inputs = spec.get("inputs") if isinstance(spec.get("inputs"), Mapping) else {}
    data_input = inputs.get("data") if isinstance(inputs, Mapping) else None
    pretrain_pins = spec.get("pretrain_pins") if isinstance(spec.get("pretrain_pins"), Mapping) else {}
    source_dataset_manifest_sha256 = (
        data_input.get("manifest_sha256") if isinstance(data_input, Mapping) else None
    )
    pretrain_manifest_sha256 = (
        pretrain_pins.get("manifest_sha256") if isinstance(pretrain_pins, Mapping) else None
    )
    for label, digest in (
        ("inputs.data.manifest_sha256", source_dataset_manifest_sha256),
        ("pretrain_pins.manifest_sha256", pretrain_manifest_sha256),
    ):
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise common.RemoteSpecError(f"{label} must be a lowercase hex SHA-256")
    return {
        "schema_version": 1,
        "kind": "preprocess",
        "project": spec["project"],
        "config_fingerprint": spec["config_fingerprint"],
        "seed": int(spec["seeds"]["preprocess"]),
        "crop_len": crop_len,
        "data": dict(spec["data"]),
        "source_dataset_manifest_sha256": source_dataset_manifest_sha256,
        "pretrain_manifest_sha256": pretrain_manifest_sha256,
        "splits": splits,
        "files": files,
        "content_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
    }


def preprocess_features(
    spec: Mapping[str, Any],
    *,
    data_root: str | os.PathLike[str],
    features_root: str | os.PathLike[str],
    extractors: Extractors,
    output_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Pure orchestration: no git/pretrain setup, injectable extractors (unit-testable)."""
    common.validate_run_spec(spec, expected_mode="preprocess")
    data = common.spec_section(spec, "data")
    prep = common.spec_section(spec, "preprocess")
    seeds = common.spec_section(spec, "seeds")
    seed = seeds.get("preprocess")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise common.RemoteSpecError("seeds.preprocess must be a non-negative integer")
    crop_len = compute_crop_len(data)
    workers = _int_setting(prep, "workers", minimum=1)
    use_pitch_aug = prep.get("use_pitch_aug")
    if not isinstance(use_pitch_aug, bool):
        raise common.RemoteSpecError("preprocess.use_pitch_aug must be a boolean")
    store_dtypes = {
        "train": _checked_dtype(prep.get("store_dtype_train"), what="store_dtype_train"),
        "val": _checked_dtype(prep.get("store_dtype_val"), what="store_dtype_val"),
    }
    plans = plan_clips(data_root, features_root, extensions=data.get("extensions") or ["wav"])
    root = Path(features_root)
    output = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()

    def worker(plan: ClipPlan) -> dict[str, Any]:
        return process_clip(
            plan,
            extractors=extractors,
            data=data,
            features_root=root,
            seed=seed,
            crop_len=crop_len,
            use_pitch_aug=use_pitch_aug and plan.split == "train",
            store_dtype=store_dtypes[plan.split],
            inference_lock=lock,
        )

    records = _run_clips(plans, worker, workers=workers)
    _write_pitch_aug(root, records, seed=seed)
    manifest = _feature_manifest(
        root, spec=spec, crop_len=crop_len, records=records, store_dtypes=store_dtypes
    )
    common.save_json(output / MANIFEST_NAME, manifest)
    shutil.copyfile(root / PITCH_AUG_JSON, output / PITCH_AUG_JSON)
    common.create_deterministic_tar(root, output / common.FEATURES_ARCHIVE_NAME)
    return manifest


# ---------------------------------------------------------------------------
# Real extractors + kernel entry point
# ---------------------------------------------------------------------------


def load_official_extractors(spec: Mapping[str, Any], *, device: str | None = None) -> Extractors:
    """Instantiate DDSP-SVC 6.3 extractors; the caller must have chdir'd into the checkout."""
    import torch
    from ddsp.vocoder import F0_Extractor, Units_Encoder, Volume_Extractor
    from reflow.vocoder import Vocoder

    prep = common.spec_section(spec, "preprocess")
    data = common.spec_section(spec, "data")
    pretrain_paths = common.spec_section(spec, "pretrain_paths")
    if device is None:
        requested = prep.get("device")
        device = (
            requested if requested in {"cpu", "cuda"} else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise PreprocessError("CUDA requested but not available")
    sample_rate = int(data["sampling_rate"])
    block_size = int(data["block_size"])
    f0_extractor = F0_Extractor(
        str(data["f0_extractor"]),
        sample_rate,
        block_size,
        float(data["f0_min"]),
        float(data["f0_max"]),
    )
    volume_extractor = Volume_Extractor(block_size, int(data["volume_smooth_size"]))
    mel_extractor = Vocoder(
        str(pretrain_paths["vocoder_type"]), str(pretrain_paths["vocoder_ckpt"]), device=device
    )
    if mel_extractor.vocoder_sample_rate != sample_rate or mel_extractor.vocoder_hop_size != block_size:
        raise PreprocessError(
            "vocoder sample rate/hop do not match data.sampling_rate/data.block_size; "
            "DDSP-SVC would silently skip mel extraction"
        )
    units_encoder = Units_Encoder(
        str(data["encoder"]),
        str(prep["encoder_ckpt"]),
        int(data["encoder_sample_rate"]),
        int(data["encoder_hop_size"]),
        device=device,
    )
    return Extractors(
        f0=f0_extractor,
        volume=volume_extractor,
        mel=mel_extractor,
        units=units_encoder,
        device=device,
    )


def main(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Kaggle entry point for ``mode == "preprocess"``."""
    common.validate_run_spec(spec, expected_mode="preprocess")
    ddsp = common.spec_section(spec, "ddsp_svc")
    paths = common.spec_section(spec, "paths")
    kernel = spec.get("kernel") or {}
    work_dir = Path(str(paths["work_dir"])).resolve()
    output_dir = Path(str(paths["output_dir"])).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = spec["seeds"]["preprocess"]
    environment = common.seed_everything(int(seed))
    checkout = common.ensure_ddsp_svc_checkout(
        str(ddsp["repo_url"]), str(ddsp["commit"]), work_dir / "DDSP-SVC", log=log
    )
    pretrain_info = common.restore_pretrain_layout(
        common.resolve_input_dir(spec, "pretrain"),
        checkout,
        expected_ddsp_svc_commit=str(ddsp["commit"]),
        expected_pins=common.spec_section(spec, "pretrain_pins"),
    )
    log.info(
        "restored %d pretrain files (base model %s)", pretrain_info["files"], pretrain_info["base_model"]
    )
    data_root = common.extract_dataset_archive(
        common.resolve_input_dir(spec, "data"),
        work_dir / "dataset",
        expected_archive_sha256=(spec.get("inputs", {}).get("data") or {}).get("archive_sha256"),
        expected_manifest_sha256=(spec.get("inputs", {}).get("data") or {}).get("manifest_sha256"),
    )["root"]

    os.chdir(checkout)
    sys.path.insert(0, str(checkout))
    extractors = load_official_extractors(spec)
    manifest = preprocess_features(
        spec,
        data_root=data_root,
        features_root=work_dir / "features",
        extractors=extractors,
        output_dir=output_dir,
    )
    common.write_run_manifest(
        output_dir,
        kind="preprocess",
        kernel_ref=str(kernel.get("ref") or ""),
        kernel_version=kernel.get("version") if isinstance(kernel.get("version"), int) else None,
        global_step=None,
        extra={
            "feature_content_sha256": manifest["content_sha256"],
            "crop_len": manifest["crop_len"],
            "environment": environment,
            "pretrain": pretrain_info,
        },
    )
    log.info("preprocessing complete: %d feature files", len(manifest["files"]))
    return {"manifest": manifest, "output_dir": str(output_dir)}
