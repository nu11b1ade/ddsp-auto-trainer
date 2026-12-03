"""Standalone remote inference for a Kaggle GPU kernel (``mode == "infer"``).

Every checkpoint mounted as a private dataset is verified against its run
manifest (and any SHA-256 pinned in the run spec), loaded with
``weights_only=True``, and used to synthesize the fixed test set (or another
mounted audio folder) into ``<output>/step_<global_step>/``. Songs are chunked
with :mod:`local_infer` and seeded per song, so checkpoints are directly
comparable and reruns are byte-reproducible for a given device stack.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .. import local_infer
from ..security import ensure_within, sha256_file, validate_relative_posix_path
from . import common

log = logging.getLogger(__name__)

AUDIO_EXTENSIONS = ("wav", "flac", "mp3", "m4a", "ogg", "opus")


class InferError(common.RemoteError):
    """Inference input/output cannot be trusted."""


def load_inference_extractors(spec: Mapping[str, Any], *, device: str) -> local_infer.InferenceExtractors:
    """Build the F0/volume/units extractors from the checkout already on ``sys.path``."""
    from ddsp.vocoder import F0_Extractor, Units_Encoder, Volume_Extractor

    modules = SimpleNamespace(
        F0_Extractor=F0_Extractor,
        Volume_Extractor=Volume_Extractor,
        Units_Encoder=Units_Encoder,
    )
    return local_infer.load_extractors(spec, modules, device=device)


def _discover_checkpoints(root: Path, requested: Any) -> list[Path]:
    if requested is not None:
        if not isinstance(requested, (list, tuple)) or not all(isinstance(item, str) for item in requested):
            raise common.RemoteSpecError("infer.checkpoints must be a list of file names")
        found = []
        for name in requested:
            relative = validate_relative_posix_path(name, what="checkpoint file").as_posix()
            target = ensure_within(root, relative)
            if not target.is_file():
                raise InferError(f"requested checkpoint is missing: {relative}")
            found.append(target)
        return found
    candidates = []
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".pt") and name != common.RUN_MANIFEST_NAME:
                path = Path(current) / name
                if path.is_file() and not path.is_symlink():
                    candidates.append(path)
    return candidates


def _discover_audio(root: str | os.PathLike[str], extensions: Any) -> list[Path]:
    suffixes = {f".{str(ext).lower().lstrip('.')}" for ext in (extensions or AUDIO_EXTENSIONS)}
    base = Path(root)
    if not base.is_dir():
        raise InferError(f"inference audio directory does not exist: {base}")
    songs = []
    for current, dirs, files in os.walk(base, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            path = Path(current) / name
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in suffixes:
                songs.append(path)
    return songs


def _verify_checkpoint_inputs(
    root: Path, checkpoints: list[Path], spec: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Verify mounted checkpoints against their run manifest and the spec's SHA-256 pins."""
    inputs = spec.get("inputs") or {}
    entry = inputs.get("checkpoint") if isinstance(inputs, Mapping) else None
    pinned = {}
    if isinstance(entry, Mapping) and isinstance(entry.get("files"), Mapping):
        pinned = {str(name): str(sha) for name, sha in entry["files"].items()}
    manifest = None
    try:
        manifest_path = common.find_input_file(root, common.RUN_MANIFEST_NAME)
    except common.RemoteError:
        manifest_path = None
    if manifest_path is not None:
        manifest = common.load_json(manifest_path, max_bytes=32 << 20)
        if not isinstance(manifest, Mapping) or manifest.get("schema_version") != 1:
            raise InferError("checkpoint run manifest is invalid")
    verified: dict[str, dict[str, Any]] = {}
    for checkpoint in checkpoints:
        relative = checkpoint.relative_to(root).as_posix()
        digest = sha256_file(checkpoint)
        if pinned:
            expected = pinned.get(relative) or pinned.get(checkpoint.name)
            if expected is None:
                raise InferError(f"checkpoint {relative!r} is not pinned by the run spec")
            if digest != expected:
                raise InferError(f"checkpoint {relative!r} does not match its pinned SHA-256")
        if manifest is not None:
            common.verify_manifest_file(manifest, root, relative)
        verified[relative] = {"sha256": digest, "size_bytes": checkpoint.stat().st_size}
    return verified


def main(spec: Mapping[str, Any]) -> dict[str, Any]:
    common.validate_run_spec(spec, expected_mode="infer")
    import torch

    ddsp = common.spec_section(spec, "ddsp_svc")
    paths = common.spec_section(spec, "paths")
    kernels = spec.get("kernel") or {}
    infer = spec.get("infer") or {}
    seeds = common.spec_section(spec, "seeds")
    seed = seeds.get("infer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise common.RemoteSpecError("seeds.infer must be a non-negative integer")
    work_dir = Path(str(paths["work_dir"])).resolve()
    output_dir = Path(str(paths["output_dir"])).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = common.seed_everything(seed)

    checkout = common.ensure_ddsp_svc_checkout(
        str(ddsp["repo_url"]), str(ddsp["commit"]), work_dir / "DDSP-SVC", log=log
    )
    pretrain_info = common.restore_pretrain_layout(
        common.resolve_input_dir(spec, "pretrain"),
        checkout,
        expected_ddsp_svc_commit=str(ddsp["commit"]),
        expected_pins=common.spec_section(spec, "pretrain_pins"),
    )
    checkpoint_root = common.resolve_input_dir(spec, "checkpoint")
    requested = infer.get("checkpoints")
    checkpoints = _discover_checkpoints(checkpoint_root, requested)
    if not checkpoints:
        raise InferError("no .pt checkpoints found in the mounted checkpoint dataset")
    verified = _verify_checkpoint_inputs(checkpoint_root, checkpoints, spec)

    audio_root = None
    try:
        audio_root = common.resolve_input_dir(spec, "audio")
    except common.RemoteSpecError:
        audio_root = None
    if audio_root is None:
        data_inputs = (spec.get("inputs") or {}).get("data") or {}
        if not isinstance(data_inputs, Mapping):
            raise common.RemoteSpecError("run spec inputs.data must be a mapping")
        data_root = common.extract_dataset_archive(
            common.resolve_input_dir(spec, "data"),
            work_dir / "dataset",
            expected_archive_sha256=data_inputs.get("archive_sha256"),
            expected_manifest_sha256=data_inputs.get("manifest_sha256"),
        )["root"]
        songs = _discover_audio(Path(data_root) / "test_singing" / "audio", AUDIO_EXTENSIONS)
    else:
        songs = _discover_audio(audio_root, (spec.get("data") or {}).get("extensions"))
    if not songs:
        raise InferError("no input songs found for inference")

    os.chdir(checkout)
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    device_choice = str(infer.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device_choice == "cuda" and not torch.cuda.is_available():
        raise InferError("CUDA requested but not available")
    results: dict[str, Any] = {}
    with local_infer.official_modules(checkout, commit=str(ddsp["commit"])) as modules:
        model, vocoder = local_infer.build_model(spec, modules, device=device_choice)
        extractors = local_infer.load_extractors(spec, modules, device=device_choice)
        for checkpoint in checkpoints:
            payload = local_infer.checkpoint_state(checkpoint)
            model.load_state_dict(payload["model"], strict=True)
            model.eval()
            step = payload.get("global_step")
            step = int(step) if isinstance(step, int) and not isinstance(step, bool) else 0
            target = output_dir / f"step_{step}"
            outputs = local_infer.synthesize_songs(
                songs,
                output_dir=target,
                model=model,
                vocoder=vocoder,
                extractors=extractors,
                spec=spec,
                device=device_choice,
                seed=seed,
                max_chunk_sec=float(infer.get("max_chunk_sec", local_infer.DEFAULT_MAX_CHUNK_SEC)),
            )
            relative = checkpoint.relative_to(checkpoint_root).as_posix()
            results[f"step_{step}"] = {
                "checkpoint": relative,
                "checkpoint_sha256": verified[relative]["sha256"],
                "songs": [path.name for path in outputs],
            }
            log.info("checkpoint %s: synthesized %d songs", checkpoint.name, len(outputs))
            del payload
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    common.save_json(output_dir / "inference_summary.json", {"checkpoints": results})
    common.write_run_manifest(
        output_dir,
        kind="infer",
        kernel_ref=str(kernels.get("ref") or ""),
        kernel_version=kernels.get("version") if isinstance(kernels.get("version"), int) else None,
        global_step=None,
        extra={
            "environment": environment,
            "pretrain": pretrain_info,
            "songs": [path.name for path in songs],
            "checkpoints": results,
            "seed": seed,
        },
    )
    return {"checkpoints": results, "output_dir": str(output_dir)}
