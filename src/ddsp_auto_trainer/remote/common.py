"""Shared, dependency-light utilities for the self-contained Kaggle runners.

This module is bundled verbatim into the generated ``kaggle_entry.ipynb`` (see
``remote/builder.py``), so it may only depend on the standard library, the
project's own ``security`` module (also bundled) and, lazily, numpy/torch.

Everything here is deterministic or fail-closed: seeds are derived from
``hash(seed, rel_path)``-style SHA-256 material, the DDSP-SVC checkout is pinned
to an exact commit, every extracted input is hash-verified against its manifest,
and run manifests are written atomically.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
import stat
import subprocess
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from ..security import (
    IntegrityError,
    PathTraversalError,
    dump_json_safely,
    ensure_within,
    is_sha256_hex,
    load_json_strict,
    open_exclusive_temp,
    safe_extract_tar,
    safe_extract_zip,
    safe_torch_load,
    sha256_file,
    validate_relative_posix_path,
    verify_sha256,
)

RUN_MANIFEST_NAME = "run_manifest.json"
PRETRAIN_MANIFEST_NAME = "pretrain_assets_manifest.json"
DATASET_ARCHIVE_NAME = "dataset.zip"
DATASET_MANIFEST_NAME = "dataset_manifest.json"
FEATURES_ARCHIVE_NAME = "features.tar"
FEATURES_MANIFEST_NAME = "preprocess_manifest.json"
PITCH_AUG_JSON = "pitch_aug_dict.json"
PITCH_AUG_NPY = "pitch_aug_dict.npy"
PITCH_AUG_NAME = PITCH_AUG_JSON
RESUME_CHECKPOINT_NAME = "resume_latest.pt"
PRETRAIN_CHECKPOINT_NAME = "model_0.pt"

REMOTE_SPEC_SCHEMA_VERSION = 1
KAGGLE_INPUT_ROOT = Path("/kaggle/input")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_MAX_INPUT_FILE_BYTES = 4 << 30


class RemoteError(RuntimeError):
    """Base class for remote-run failures (fail closed, never continue)."""


class RemoteSpecError(RemoteError):
    """The embedded run specification is missing or malformed."""


class ManifestError(RemoteError):
    """A mounted input does not match its signed manifest."""


class CheckoutError(RemoteError):
    """The pinned DDSP-SVC checkout is missing, dirty or at the wrong commit."""


# ---------------------------------------------------------------------------
# Deterministic seeding
# ---------------------------------------------------------------------------


def derive_seed(seed: int, *parts: object) -> int:
    """Stable per-object seed from ``(seed, parts...)``; never uses Python's salted hash."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise RemoteSpecError("seed must be a non-negative integer")
    material = "\x1f".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") & 0x7FFFFFFF


def runtime_environment() -> dict[str, Any]:
    """Record the Kaggle image/runtime and pinned dependency versions in every manifest."""
    import importlib.metadata
    import json
    import platform
    import sys

    import torch

    packages: dict[str, str] = {}
    try:
        raw = json.loads(os.environ.get("DDSP_LOCKED_PACKAGES", "{}"))
        if isinstance(raw, dict):
            packages = {str(name): str(version) for name, version in sorted(raw.items())}
    except json.JSONDecodeError:
        packages = {}
    installed: dict[str, str] = {}
    for name in packages:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = "missing"
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cudnn": None if torch.backends.cudnn.version() is None else str(torch.backends.cudnn.version()),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "kaggle_kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "dependency_lock_sha256": os.environ.get("DDSP_REQUIREMENTS_LOCK_SHA256"),
        "locked_packages": packages,
        "installed_locked_packages": installed,
    }


#: Runtime fields that must match exactly before a resume checkpoint may be loaded. The GPU
#: model and the host ``platform`` string (kernel build) are deliberately *not* compared: a
#: Colab L4 <-> T4 fallback (or a fresh VM) must be able to continue the same run; they are
#: recorded as ``gpu_name`` / ``resumed_from_gpu`` instead.
RESUME_RUNTIME_KEYS = (
    "python",
    "implementation",
    "machine",
    "torch",
    "torch_cuda",
    "cudnn",
    "cuda_available",
    "dependency_lock_sha256",
    "locked_packages",
    "installed_locked_packages",
)


def runtime_compatibility_errors(stored: Any, *, current: Mapping[str, Any] | None = None) -> list[str]:
    """Return mismatches between a checkpoint's runtime snapshot and this process.

    Resuming across a different Python/Torch/CUDA/package stack silently breaks bit-exact
    continuation, so every determinism-relevant runtime field must match.
    """
    if not isinstance(stored, Mapping):
        return ["checkpoint has no runtime compatibility snapshot"]
    actual = runtime_environment() if current is None else current
    errors = []
    for key in RESUME_RUNTIME_KEYS:
        if stored.get(key) != actual.get(key):
            errors.append(f"{key}: checkpoint={stored.get(key)!r} current={actual.get(key)!r}")
    return errors


def seed_everything(seed: int) -> dict[str, Any]:
    """Seed every relevant RNG and force deterministic cuDNN behaviour; return the state."""
    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)  # only affects subprocesses started after this
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return {
        "seed": seed,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "runtime": runtime_environment(),
    }


# ---------------------------------------------------------------------------
# RNG state: weights_only-safe capture / restore
# ---------------------------------------------------------------------------


def _numpy_state_to_safe() -> dict[str, Any]:
    import numpy as np

    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "name": str(name),
        "keys_uint32_bytes": np.asarray(keys, dtype=np.uint32).tobytes(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _numpy_state_from_safe(payload: Mapping[str, Any]) -> tuple[Any, ...]:
    import numpy as np

    raw = payload.get("keys_uint32_bytes")
    if not isinstance(raw, bytes) or len(raw) % 4 != 0:
        raise RemoteError("invalid numpy RNG state")
    keys = np.frombuffer(raw, dtype=np.uint32).copy()
    return (
        str(payload["name"]),
        keys,
        int(payload["pos"]),
        int(payload["has_gauss"]),
        float(payload["cached_gaussian"]),
    )


def capture_rng_state() -> dict[str, Any]:
    """Capture Python/NumPy/Torch-CPU/Torch-CUDA RNG state using weights_only-safe objects."""
    import torch

    cuda_states = []
    if torch.cuda.is_available():
        cuda_states = [state.cpu() for state in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": _numpy_state_to_safe(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": cuda_states,
    }


def restore_rng_state(payload: Mapping[str, Any]) -> None:
    import numpy as np
    import torch

    try:
        random.setstate(payload["python"])
        np.random.set_state(_numpy_state_from_safe(payload["numpy"]))
        torch.set_rng_state(payload["torch_cpu"])
        cuda_states = payload.get("torch_cuda") or []
        if cuda_states:
            if not torch.cuda.is_available():
                raise RemoteError("checkpoint contains CUDA RNG state but CUDA is unavailable")
            if len(cuda_states) != torch.cuda.device_count():
                raise RemoteError("checkpoint CUDA RNG state count does not match the visible device count")
            torch.cuda.set_rng_state_all(cuda_states)
    except (KeyError, TypeError, ValueError) as exc:
        raise RemoteError(f"invalid RNG state in checkpoint: {exc}") from exc


# ---------------------------------------------------------------------------
# Environment snapshot
# ---------------------------------------------------------------------------


def environment_snapshot() -> dict[str, Any]:
    """Record the runtime without ever recording environment variable *values*."""
    import importlib.metadata
    import platform
    import sys

    packages = {}
    for name in (
        "torch",
        "torchaudio",
        "numpy",
        "scipy",
        "librosa",
        "soundfile",
        "transformers",
        "praat-parselmouth",
        "torchcrepe",
        "resampy",
        "pyworld",
        "setuptools",
        "ddsp-auto-trainer",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    snapshot: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "kaggle_kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "env_names": sorted(name for name in os.environ if name.startswith(("KAGGLE_", "CUDA_", "DDSP_"))),
    }
    try:
        import torch

        snapshot["torch_cuda_available"] = torch.cuda.is_available()
        snapshot["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            snapshot["gpu_names"] = [
                torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
            ]
            snapshot["cuda_capabilities"] = [
                torch.cuda.get_device_capability(index) for index in range(torch.cuda.device_count())
            ]
    except Exception as exc:  # pragma: no cover - only on broken CUDA installs
        snapshot["torch_probe_error"] = f"{type(exc).__name__}: {exc}"
    return snapshot


# ---------------------------------------------------------------------------
# DDSP-SVC pinned checkout
# ---------------------------------------------------------------------------


def _git_executable() -> str:
    executable = shutil.which("git")
    if not executable:
        raise CheckoutError("git executable not found on PATH")
    return executable


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(
        [_git_executable(), *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    if completed.returncode != 0:
        raise CheckoutError(f"git {' '.join(args)} failed: {completed.stderr.strip()[-2000:]}")
    return completed.stdout.strip()


def _git_remote_ok(repo_url: str) -> str:
    if not isinstance(repo_url, str) or not repo_url.startswith("https://github.com/"):
        raise CheckoutError("DDSP-SVC repo_url must be an https://github.com/ URL")
    if not repo_url.endswith(".git"):
        raise CheckoutError("DDSP-SVC repo_url must end with .git")
    return repo_url


def verify_ddsp_svc_checkout(checkout: str | os.PathLike[str], commit: str) -> None:
    root = Path(checkout)
    if not (root / ".git").is_dir():
        raise CheckoutError(f"not a git checkout: {root}")
    head = _run_git(["rev-parse", "HEAD"], cwd=root)
    if head != commit:
        raise CheckoutError(f"DDSP-SVC checkout is at {head}, expected pinned {commit}")
    dirty = _run_git(["status", "--porcelain", "--untracked-files=no"], cwd=root)
    if dirty:
        raise CheckoutError("DDSP-SVC checkout has tracked modifications; refusing to train on it")


def ensure_ddsp_svc_checkout(
    repo_url: str, commit: str, dest: str | os.PathLike[str], *, log: Any = None
) -> Path:
    """Clone (or reuse) the official DDSP-SVC checkout at the exact pinned commit."""
    _git_remote_ok(repo_url)
    if not _GIT_SHA_RE.match(commit):
        raise CheckoutError("DDSP-SVC commit must be a full 40-char lowercase SHA-1")
    root = Path(dest).resolve()
    if (root / ".git").is_dir():
        verify_ddsp_svc_checkout(root, commit)
        return root
    if root.exists() and any(root.iterdir()):
        raise CheckoutError(f"checkout destination is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if log:
        log.info("fetching DDSP-SVC %s @ %s", repo_url, commit)
    _run_git(["init", "-q"], cwd=root)
    _run_git(["remote", "add", "origin", repo_url], cwd=root)
    _run_git(["fetch", "-q", "--depth", "1", "origin", commit], cwd=root)
    _run_git(["checkout", "-q", "--detach", "FETCH_HEAD"], cwd=root)
    verify_ddsp_svc_checkout(root, commit)
    return root


# ---------------------------------------------------------------------------
# Input discovery + pretrain restore
# ---------------------------------------------------------------------------


def _find_input_file_matches(
    root: str | os.PathLike[str], filename: str, *, max_depth: int = 5
) -> list[Path]:
    base = Path(root)
    if not base.is_dir():
        raise RemoteError(f"input directory does not exist: {base}")
    matches: list[Path] = []
    for current, dirs, files in os.walk(base, followlinks=False):
        dirs.sort()
        depth = len(Path(current).relative_to(base).parts)
        if depth >= max_depth:
            dirs[:] = []
        if filename in files:
            candidate = Path(current) / filename
            if candidate.is_file() and not candidate.is_symlink():
                matches.append(candidate)
    return matches


def _single_input_file(matches: list[Path], filename: str, root: str | os.PathLike[str]) -> Path:
    if len(matches) > 1:
        raise RemoteError(f"input file {filename!r} is ambiguous under {root}: {matches[:3]}")
    return matches[0]


def find_input_file(root: str | os.PathLike[str], filename: str, *, max_depth: int = 5) -> Path:
    """Find one mounted input file without following symlinks; fail if missing or ambiguous."""
    matches = _find_input_file_matches(root, filename, max_depth=max_depth)
    if not matches:
        raise RemoteError(f"input file {filename!r} not found under {root}")
    return _single_input_file(matches, filename, root)


def find_optional_input_file(
    root: str | os.PathLike[str], filename: str, *, max_depth: int = 5
) -> Path | None:
    """Like :func:`find_input_file`, but return ``None`` when the file is simply absent."""
    matches = _find_input_file_matches(root, filename, max_depth=max_depth)
    if not matches:
        return None
    return _single_input_file(matches, filename, root)


def validate_pretrain_staging_manifest(
    pretrain_dir: str | os.PathLike[str],
    *,
    expected_pins: Mapping[str, Any] | None = None,
    expected_ddsp_svc_commit: str | None = None,
    manifest_name: str = PRETRAIN_MANIFEST_NAME,
) -> dict[str, Any]:
    """Validate the local flat staging sidecar *before* any GPU allocation / VM download.

    When ``expected_pins`` is given the sidecar file itself must hash to
    ``pins["manifest_sha256"]`` and every installable entry must match a pin exactly; the
    ``base_model_checkpoint`` role is mandatory. Asset blobs are re-verified at restore time.
    """
    source = Path(pretrain_dir)
    if source.is_symlink():
        raise ManifestError("pretrain staging manifest must not be a symlink")
    if source.is_file():
        if source.name != manifest_name:
            raise ManifestError(f"pretrain staging sidecar must be named {manifest_name!r}")
        manifest_path = source
    else:
        manifest_path = find_input_file(source, manifest_name)
    pins: dict[str, dict[str, Any]] = {}
    if expected_pins is not None:
        expected_manifest_sha = expected_pins.get("manifest_sha256")
        if not is_sha256_hex(expected_manifest_sha):
            raise ManifestError("run spec pretrain_pins.manifest_sha256 is invalid")
        try:
            verify_sha256(manifest_path, str(expected_manifest_sha))
        except IntegrityError as exc:
            raise ManifestError(f"pretrain staging manifest differs from its pin: {exc}") from exc
        if (
            expected_ddsp_svc_commit is not None
            and expected_pins.get("ddsp_svc_commit") != expected_ddsp_svc_commit
        ):
            raise ManifestError("run spec pretrain pins were built for a different DDSP-SVC commit")
        pinned_files = expected_pins.get("files")
        if not isinstance(pinned_files, list) or not pinned_files:
            raise ManifestError("run spec pretrain_pins.files is missing")
        for pin in pinned_files:
            if not isinstance(pin, Mapping):
                raise ManifestError("pretrain pin entry must be an object")
            install_path = validate_relative_posix_path(
                str(pin.get("install_path", "")), what="pinned install path"
            ).as_posix()
            _validate_pretrain_destination(install_path)
            digest, size = pin.get("sha256"), pin.get("size")
            if not is_sha256_hex(digest) or not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ManifestError(f"pretrain pin for {install_path} is invalid")
            if install_path in pins:
                raise ManifestError(f"pretrain pins list {install_path} twice")
            pins[install_path] = {"sha256": digest, "size": size}
    manifest = load_json_strict(manifest_path, max_bytes=8 << 20)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ManifestError("pretrain staging manifest is invalid")
    if expected_ddsp_svc_commit is not None:
        locked = manifest.get("ddsp_svc") or {}
        if locked.get("commit") != expected_ddsp_svc_commit:
            raise ManifestError("pretrain manifest was built for a different DDSP-SVC commit")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ManifestError("pretrain staging manifest lists no files")
    staged_names: set[str] = set()
    seen: set[str] = set()
    has_base_checkpoint = False
    for entry in files:
        if not isinstance(entry, Mapping):
            raise ManifestError("pretrain manifest entry must be an object")
        name = validate_relative_posix_path(str(entry.get("name", "")), what="staged name").as_posix()
        if "/" in name:
            raise ManifestError(f"pretrain manifest staged name {name!r} is nested")
        if name in staged_names:
            raise ManifestError(f"pretrain manifest lists staged name {name!r} twice")
        staged_names.add(name)
        role = entry.get("role")
        if role == "compat_report" or "install_path" not in entry:
            if role != "compat_report" or "install_path" in entry:
                raise ManifestError("pretrain manifest contains a non-installable entry with an invalid role")
            continue
        install_path = validate_relative_posix_path(
            str(entry.get("install_path", "")), what="install path"
        ).as_posix()
        _validate_pretrain_destination(install_path)
        if install_path in seen:
            raise ManifestError(f"pretrain manifest lists {install_path} twice")
        seen.add(install_path)
        digest, size = entry.get("sha256"), entry.get("size")
        if not is_sha256_hex(digest) or not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ManifestError(f"pretrain manifest entry for {install_path} has an invalid sha256/size")
        if pins:
            pin = pins.get(install_path)
            if pin is None:
                raise ManifestError(f"pretrain manifest adds an unpinned install path {install_path}")
            if str(digest) != pin["sha256"] or int(size) != pin["size"]:
                raise ManifestError(f"pretrain manifest hash/size for {install_path} differs from pins")
        if role == "base_model_checkpoint":
            has_base_checkpoint = True
    missing = sorted(set(pins) - seen)
    if missing:
        raise ManifestError(f"pretrain manifest is missing pinned destinations: {missing[:3]}")
    if not has_base_checkpoint:
        raise ManifestError("pretrain staging manifest has no base_model_checkpoint entry")
    return manifest


def _verify_vm_materialized_base(
    source_file: Path,
    name: str,
    entry: Any,
    state_dict_sha256: Any,
) -> tuple[str, int]:
    """Verify a base checkpoint re-serialised by the VM's (different) torch build.

    The uploaded staging manifest still pins the *state dict*, not the container bytes: this VM
    recorded the actual sha256/size when it materialised the file. Require that recorded identity
    and the manifest's state-dict digest, then load the bytes back and re-derive the digest.
    """
    if not isinstance(entry, Mapping):
        raise ManifestError(f"vm-materialized entry for {name} is invalid")
    if not is_sha256_hex(state_dict_sha256):
        raise ManifestError("pretrain staging manifest has no valid state_dict_sha256")
    if entry.get("state_dict_sha256") != state_dict_sha256:
        raise ManifestError(f"vm-materialized {name} state_dict digest differs from the staging manifest")
    sha256, size = entry.get("sha256"), entry.get("size")
    if not is_sha256_hex(sha256) or not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ManifestError(f"vm-materialized {name} has an invalid sha256/size")
    verify_sha256(source_file, sha256, expected_size=size)
    loaded = safe_torch_load(source_file, expected_sha256=sha256, expected_size=size)
    state = loaded.obj.get("model") if isinstance(loaded.obj, Mapping) else None
    if not isinstance(state, Mapping) or state_dict_digest(state) != state_dict_sha256:
        raise ManifestError(f"vm-materialized {name} state_dict digest differs from the staging manifest")
    return str(sha256), int(size)


def restore_pretrain_layout(
    pretrain_dir: str | os.PathLike[str],
    checkout: str | os.PathLike[str],
    *,
    expected_ddsp_svc_commit: str,
    expected_pins: Mapping[str, Any],
    manifest_name: str = PRETRAIN_MANIFEST_NAME,
) -> dict[str, Any]:
    """Rebuild DDSP-SVC's ``pretrain/`` layout from the flat Kaggle dataset.

    The mounted dataset's own manifest is untrusted input. Every staged name, install
    destination, size and SHA-256 must equal the pins embedded in the run spec by the
    local staging step; the mounted manifest file itself is hash-pinned as well.
    """
    source = Path(pretrain_dir)
    manifest_path = find_input_file(source, manifest_name)
    if not isinstance(expected_pins, Mapping):
        raise ManifestError("run spec pretrain_pins is missing")
    expected_manifest_sha = expected_pins.get("manifest_sha256")
    if not is_sha256_hex(expected_manifest_sha):
        raise ManifestError("run spec pretrain_pins.manifest_sha256 is invalid")
    verify_sha256(manifest_path, str(expected_manifest_sha))
    if expected_pins.get("ddsp_svc_commit") != expected_ddsp_svc_commit:
        raise ManifestError("run spec pretrain pins were built for a different DDSP-SVC commit")
    pinned_files = expected_pins.get("files")
    if not isinstance(pinned_files, list) or not pinned_files:
        raise ManifestError("run spec pretrain_pins.files is missing")
    vm_materialized = expected_pins.get("vm_materialized") or {}
    if not isinstance(vm_materialized, Mapping):
        raise ManifestError("run spec pretrain_pins.vm_materialized is invalid")
    pins: dict[str, dict[str, Any]] = {}
    for pin in pinned_files:
        if not isinstance(pin, Mapping):
            raise ManifestError("pretrain pin entry must be an object")
        install_path = validate_relative_posix_path(
            str(pin.get("install_path", "")), what="pinned install path"
        ).as_posix()
        _validate_pretrain_destination(install_path)
        digest = pin.get("sha256")
        size = pin.get("size")
        if not is_sha256_hex(digest) or not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ManifestError(f"pretrain pin for {install_path} is invalid")
        if install_path in pins:
            raise ManifestError(f"pretrain pins list {install_path} twice")
        pins[install_path] = {"sha256": digest, "size": size}
    manifest = load_json_strict(manifest_path, max_bytes=8 << 20)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ManifestError("pretrain staging manifest is invalid")
    locked = manifest.get("ddsp_svc") or {}
    if locked.get("commit") != expected_ddsp_svc_commit:
        raise ManifestError("pretrain manifest was built for a different DDSP-SVC commit")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ManifestError("pretrain staging manifest lists no files")
    seen: set[str] = set()
    root = Path(checkout)
    base_checkpoint: Path | None = None
    installed = 0
    for entry in files:
        if not isinstance(entry, dict):
            raise ManifestError("pretrain manifest entry must be an object")
        name = validate_relative_posix_path(str(entry.get("name", "")), what="staged name").as_posix()
        role = entry.get("role")
        if role == "compat_report" or "install_path" not in entry:
            if role != "compat_report" or "install_path" in entry:
                raise ManifestError("pretrain manifest contains a non-installable entry with an invalid role")
            # The compatibility report is covered by the pinned manifest SHA-256, but it is
            # deliberately outside the installable asset set and is never written to the checkout.
            continue
        install_path = validate_relative_posix_path(
            str(entry.get("install_path", "")), what="install path"
        ).as_posix()
        _validate_pretrain_destination(install_path)
        if install_path in seen:
            raise ManifestError(f"pretrain manifest lists {install_path} twice")
        seen.add(install_path)
        pin = pins.get(install_path)
        if pin is None:
            raise ManifestError(f"pretrain manifest adds an unpinned install path {install_path}")
        if str(entry.get("sha256")) != pin["sha256"] or int(entry.get("size", -1)) != pin["size"]:
            raise ManifestError(f"pretrain manifest hash/size for {install_path} differs from pins")
        source_file = find_input_file(source, name)
        pin_sha256, pin_size = pin["sha256"], pin["size"]
        if entry.get("role") == "base_model_checkpoint" and name in vm_materialized:
            sha256, size = _verify_vm_materialized_base(
                source_file, name, vm_materialized[name], manifest.get("state_dict_sha256")
            )
        else:
            verify_sha256(source_file, pin_sha256, expected_size=pin_size)
            sha256, size = pin_sha256, pin_size
        dest = ensure_within(root, install_path)
        if dest.exists() and (dest.is_symlink() or dest.suffix == ".py"):
            raise ManifestError(f"refusing to overwrite {install_path}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = open_exclusive_temp(dest, "wb")
        try:
            with source_file.open("rb") as src, handle:
                shutil.copyfileobj(src, handle, length=1 << 20)
            if sha256_file(tmp) != sha256:
                raise IntegrityError(f"restored pretrain file {install_path} does not match its hash")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        installed += 1
        if entry.get("role") == "base_model_checkpoint":
            base_checkpoint = dest
    missing = sorted(set(pins) - seen)
    if missing:
        raise ManifestError(f"pretrain manifest is missing pinned destinations: {missing[:3]}")
    if base_checkpoint is None or not base_checkpoint.is_file():
        raise ManifestError("pretrain dataset has no pinned base_model_checkpoint entry")
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "state_dict_sha256": manifest.get("state_dict_sha256"),
        "base_model": manifest.get("base_model"),
        "base_checkpoint": str(base_checkpoint),
        "base_checkpoint_sha256": sha256_file(base_checkpoint),
        "files": installed,
    }


def _validate_pretrain_destination(install_path: str) -> None:
    """Pretrain assets may only land in the non-code ``pretrain/`` tree."""
    rel = validate_relative_posix_path(install_path, what="pretrain install path")
    if rel.parts[0] != "pretrain" or len(rel.parts) < 2:
        raise ManifestError("pretrain assets must install under pretrain/<component>/")
    if rel.suffix.lower() == ".py":
        raise ManifestError(f"refusing to install pretrain asset with a .py path: {rel}")
    if any(part in {".git", "__pycache__"} for part in rel.parts):
        raise ManifestError(f"refusing to install pretrain asset into a code directory: {rel}")


# ---------------------------------------------------------------------------
# Kaggle auto-unpacked input trees
# ---------------------------------------------------------------------------


def _unpacked_root_candidates(source: Path, archive_name: str) -> list[Path]:
    """Return the nested archive-stem directory first, then the mount root itself."""
    candidates: list[Path] = []
    stem = Path(archive_name).stem
    if stem:
        candidates.append(source / stem)
    candidates.append(source)
    return list(dict.fromkeys(candidates))


def _verify_unpacked_tree(
    root: Path,
    expected: Mapping[str, tuple[str, int | None]],
    *,
    allowed_root_files: frozenset[str],
) -> None:
    """Verify an auto-unpacked tree exactly matches the hash-pinned manifest.

    Every manifest file must be a regular, non-symlink file with the pinned size and SHA-256.
    The tree may contain no other files except the known top-level sidecars that Kaggle mounts
    beside the auto-unpacked directory (manifest/report files), and no symlinks anywhere.
    """
    if root.is_symlink():
        raise ManifestError(f"auto-unpacked input root is a symlink: {root}")
    if not root.is_dir():
        raise ManifestError(f"auto-unpacked input root is not a directory: {root}")
    found: dict[str, Path] = {}
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        dirs.sort()
        for name in dirs:
            path = current_path / name
            if path.is_symlink():
                raise ManifestError(
                    f"auto-unpacked input contains a symlink directory: {path.relative_to(root).as_posix()}"
                )
        for name in files:
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                raise ManifestError(f"auto-unpacked input contains a symlink: {relative}")
            if not stat.S_ISREG(os.lstat(path).st_mode):
                raise ManifestError(f"auto-unpacked input contains a non-regular file: {relative}")
            if relative not in expected and not ("/" not in relative and relative in allowed_root_files):
                raise ManifestError(f"auto-unpacked input contains an unexpected file: {relative}")
            found[relative] = path
    missing = sorted(set(expected) - set(found))
    if missing:
        raise ManifestError(f"auto-unpacked input is missing manifest files: {missing[:5]}")
    total = 0
    for relative in sorted(expected):
        want_sha, want_size = expected[relative]
        path = found.get(relative)
        if path is None:
            raise ManifestError(f"auto-unpacked input is missing {relative!r}")
        actual_size = path.stat().st_size
        if want_size is not None and actual_size != want_size:
            raise ManifestError(
                f"auto-unpacked input size for {relative!r} is {actual_size}, expected {want_size}"
            )
        total += actual_size
        if total > _MAX_INPUT_FILE_BYTES:
            raise ManifestError(f"auto-unpacked input exceeds {_MAX_INPUT_FILE_BYTES} bytes")
        try:
            verify_sha256(path, want_sha, expected_size=want_size)
        except IntegrityError as exc:
            raise ManifestError(f"auto-unpacked input file {relative!r} failed verification: {exc}") from exc


def _verify_mount_root(
    mount: Path,
    *,
    allowed_root_files: frozenset[str],
    unpacked_root: Path,
) -> None:
    """Reject anything beside a nested auto-unpacked directory except known sidecars."""
    if mount.is_symlink():
        raise ManifestError(f"auto-unpacked mount root is a symlink: {mount}")
    if not mount.is_dir():
        raise ManifestError(f"auto-unpacked mount root is not a directory: {mount}")
    for entry in sorted(mount.iterdir(), key=lambda path: path.name):
        if entry == unpacked_root:
            if entry.is_symlink() or not entry.is_dir():
                raise ManifestError(f"auto-unpacked root is not a regular directory: {entry}")
            continue
        if entry.name not in allowed_root_files:
            raise ManifestError(f"unexpected entry beside auto-unpacked input: {entry.name}")
        if entry.is_symlink():
            raise ManifestError(f"auto-unpacked mount sidecar is a symlink: {entry.name}")
        if not stat.S_ISREG(os.lstat(entry).st_mode):
            raise ManifestError(f"auto-unpacked mount sidecar is not a regular file: {entry.name}")


def _copy_unpacked_tree(
    source_root: Path,
    dest_root: Path,
    expected: Mapping[str, tuple[str, int | None]],
) -> None:
    """Copy every verified manifest file into ``dest_root`` with exclusive temp writes."""
    dest = Path(dest_root)
    dest.mkdir(parents=True, exist_ok=True)
    total = 0
    for relative in sorted(expected):
        want_sha, want_size = expected[relative]
        source = ensure_within(source_root, relative)
        if want_size is None:
            want_size = source.stat().st_size
        target = ensure_within(dest, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = open_exclusive_temp(target, "wb")
        digest = hashlib.sha256()
        written = 0
        try:
            with source.open("rb") as input_stream, handle:
                while chunk := input_stream.read(1 << 20):
                    written += len(chunk)
                    total += len(chunk)
                    if written > want_size or total > _MAX_INPUT_FILE_BYTES:
                        raise ManifestError(f"auto-unpacked input file {relative!r} grew while being copied")
                    digest.update(chunk)
                    handle.write(chunk)
            if written != want_size or digest.hexdigest() != want_sha:
                raise ManifestError(f"auto-unpacked input file {relative!r} changed while being copied")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def _restore_unpacked_input(
    source: Path,
    dest: Path,
    expected: Mapping[str, tuple[str, int | None]],
    *,
    archive_name: str,
    what: str,
    allowed_root_files: frozenset[str],
) -> Path:
    """Find one exact auto-unpacked tree, verify it, then copy it into ``dest``."""
    candidates = _unpacked_root_candidates(source, archive_name)
    present = [candidate for candidate in candidates if candidate.exists() or candidate.is_symlink()]
    failures: list[str] = []
    for candidate in present:
        sidecars = allowed_root_files if candidate == source else frozenset()
        try:
            if candidate != source:
                _verify_mount_root(
                    source,
                    allowed_root_files=allowed_root_files,
                    unpacked_root=candidate,
                )
            _verify_unpacked_tree(candidate, expected, allowed_root_files=sidecars)
        except ManifestError as exc:
            failures.append(f"{candidate}: {exc}")
            continue
        _copy_unpacked_tree(candidate, dest, expected)
        return candidate
    checked = ", ".join(str(candidate) for candidate in candidates)
    detail = "; ".join(failures[:3]) if failures else "no unpacked root is present"
    raise ManifestError(
        f"{what} archive {archive_name!r} is absent and no auto-unpacked tree matched the "
        f"manifest; checked {checked}: {detail}"
    )


# ---------------------------------------------------------------------------
# Dataset archive extraction (local prepare-data -> Kaggle data dataset)
# ---------------------------------------------------------------------------


def extract_dataset_archive(
    data_dir: str | os.PathLike[str],
    dest_root: str | os.PathLike[str],
    *,
    archive_name: str = DATASET_ARCHIVE_NAME,
    manifest_name: str = DATASET_MANIFEST_NAME,
    expected_archive_sha256: str | None = None,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the pinned dataset manifest, then restore it from the archive or auto-unpacked tree.

    Kaggle may auto-extract the uploaded archive during dataset ingest, leaving ``dataset/``
    beside the manifest instead of ``dataset.zip``. The mounted manifest is always checked
    against the run spec first; the archive path is used only when that file is still present.
    """
    source = Path(data_dir)
    manifest_path = find_input_file(source, manifest_name)
    if expected_manifest_sha256:
        try:
            verify_sha256(manifest_path, expected_manifest_sha256)
        except IntegrityError as exc:
            raise ManifestError(f"mounted {manifest_name} does not match its pinned SHA-256") from exc
    manifest = load_json_strict(manifest_path, max_bytes=8 << 20)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ManifestError("dataset manifest is invalid")
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise ManifestError("dataset manifest lists no files")
    expected: dict[str, tuple[str, int | None]] = {}
    members: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ManifestError("dataset manifest entry must be an object")
        rel = validate_relative_posix_path(str(record.get("path", "")), what="dataset file").as_posix()
        sha = str(record.get("sha256", ""))
        size = record.get("bytes")
        if not isinstance(size, int) or size < 0:
            raise ManifestError(f"dataset manifest size for {rel} is invalid")
        if rel in expected:
            raise ManifestError(f"dataset manifest lists {rel!r} twice")
        expected[rel] = (sha, size)
        members[rel] = rel
    # The fixed singing test set is listed separately (no ``bytes`` field); its size comes from
    # the archive central directory or the mounted file.
    test_records = manifest.get("test_singing") or []
    if not isinstance(test_records, list):
        raise ManifestError("dataset manifest test_singing must be a list")
    for record in test_records:
        if not isinstance(record, dict):
            raise ManifestError("dataset manifest test entry must be an object")
        rel = validate_relative_posix_path(str(record.get("path", "")), what="test file").as_posix()
        sha = str(record.get("sha256", ""))
        size = record.get("bytes", record.get("size_bytes"))
        if size is not None and (not isinstance(size, int) or size < 0):
            raise ManifestError(f"dataset manifest size for test song {rel} is invalid")
        if rel in expected:
            raise ManifestError(f"dataset manifest lists {rel!r} twice")
        expected[rel] = (sha, size)
        members[rel] = rel

    archive = find_optional_input_file(source, archive_name)
    if archive is None and Path(archive_name).suffix == ".zip":
        tar_name = str(Path(archive_name).with_suffix(".tar"))
        archive = find_optional_input_file(source, tar_name)
        if archive is not None:
            archive_name = tar_name
    dest = Path(dest_root)
    dest.mkdir(parents=True, exist_ok=True)
    if archive is not None:
        if expected_archive_sha256:
            verify_sha256(archive, expected_archive_sha256)
        archive_format = "tar" if tarfile.is_tarfile(archive) else "zip"
        infos: dict[str, int] = {}
        if archive_format == "tar":
            with tarfile.open(archive, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    name = validate_relative_posix_path(member.name, what="archive member").as_posix()
                    if name in infos:
                        raise ManifestError(f"dataset archive has duplicate member {name!r}")
                    infos[name] = member.size
        else:
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    name = validate_relative_posix_path(info.filename, what="archive member").as_posix()
                    if name in infos:
                        raise ManifestError(f"dataset archive has duplicate member {name!r}")
                    infos[name] = info.file_size
        for rel, (_sha, want_size) in tuple(expected.items()):
            info_size = infos.get(rel)
            if info_size is None:
                raise ManifestError(f"dataset archive is missing {rel!r}")
            if want_size is not None and info_size != want_size:
                raise ManifestError(f"dataset archive size for {rel!r} disagrees with its manifest")
            expected[rel] = (expected[rel][0], info_size)
        unexpected = sorted(set(infos) - set(members))
        if unexpected:
            raise ManifestError(
                f"dataset archive contains files not listed in its manifest: {unexpected[:5]}"
            )
        if archive_format == "tar":
            safe_extract_tar(archive, dest, members, expected=expected, max_total_bytes=_MAX_INPUT_FILE_BYTES)
        else:
            safe_extract_zip(archive, dest, members, expected=expected, max_total_bytes=_MAX_INPUT_FILE_BYTES)
        extraction = "archive"
        archive_sha256 = sha256_file(archive)
    else:
        if not is_sha256_hex(expected_manifest_sha256):
            raise ManifestError(
                "auto-unpacked dataset input requires a pinned manifest_sha256 in the run spec"
            )
        archive_format = None
        _restore_unpacked_input(
            source,
            dest,
            expected,
            archive_name=archive_name,
            what="dataset",
            allowed_root_files=frozenset({manifest_name, "qc_report.json"}),
        )
        extraction = "auto_unpacked"
        archive_sha256 = None
    return {
        "archive_sha256": archive_sha256,
        "archive_sha256_expected": expected_archive_sha256,
        "archive_format": archive_format,
        "manifest_sha256": sha256_file(manifest_path),
        "extraction": extraction,
        "root": str(dest),
        "files": len(expected),
        "test_dir": str(dest / "test_singing" / "audio"),
        "train_dir": str(dest / "train" / "audio"),
        "val_dir": str(dest / "val" / "audio"),
    }


# ---------------------------------------------------------------------------
# Feature archive extraction (preprocess kernel output -> training kernel input)
# ---------------------------------------------------------------------------


def extract_features_archive(
    features_dir: str | os.PathLike[str],
    dest_root: str | os.PathLike[str],
    *,
    expected_archive_sha256: str | None = None,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the pinned preprocess manifest, then restore features from archive or auto-unpacked tree.

    Kaggle may auto-extract ``features.tar`` during dataset ingest, leaving ``features/`` beside
    the manifest instead of the tar file. The mounted manifest is always verified first.
    """
    source = Path(features_dir)
    manifest_path = find_input_file(source, FEATURES_MANIFEST_NAME)
    if expected_manifest_sha256:
        try:
            verify_sha256(manifest_path, expected_manifest_sha256)
        except IntegrityError as exc:
            raise ManifestError(
                f"mounted {FEATURES_MANIFEST_NAME} does not match its pinned SHA-256"
            ) from exc
    manifest = load_json_strict(manifest_path, max_bytes=64 << 20)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ManifestError("preprocess manifest is invalid")
    if manifest.get("kind") != "preprocess":
        raise ManifestError("preprocess manifest kind must be 'preprocess'")
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise ManifestError("preprocess manifest lists no files")
    members: dict[str, str] = {}
    expected: dict[str, tuple[str, int | None]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ManifestError("preprocess manifest entry must be an object")
        rel = validate_relative_posix_path(str(record.get("path", "")), what="feature file").as_posix()
        size = record.get("size_bytes")
        sha = record.get("sha256")
        if not isinstance(size, int) or size < 0 or not isinstance(sha, str):
            raise ManifestError(f"preprocess manifest entry for {rel!r} is invalid")
        if rel in members:
            raise ManifestError(f"preprocess manifest lists {rel!r} twice")
        members[rel] = rel
        expected[rel] = (sha, size)

    archive = find_optional_input_file(source, FEATURES_ARCHIVE_NAME)
    dest = Path(dest_root)
    dest.mkdir(parents=True, exist_ok=True)
    if archive is not None:
        if expected_archive_sha256:
            verify_sha256(archive, expected_archive_sha256)
        with tarfile.open(archive, "r:*") as tf:
            entries = {
                validate_relative_posix_path(member.name, what="archive member").as_posix()
                for member in tf.getmembers()
                if member.isfile()
            }
        if entries != set(members):
            missing = sorted(set(members) - entries)
            extra = sorted(entries - set(members))
            raise ManifestError(
                f"features.tar does not match its manifest (missing={missing[:3]}, extra={extra[:3]})"
            )
        safe_extract_tar(archive, dest, members, expected=expected, max_total_bytes=_MAX_INPUT_FILE_BYTES)
        extraction = "archive"
        archive_sha256 = sha256_file(archive)
    else:
        if not is_sha256_hex(expected_manifest_sha256):
            raise ManifestError(
                "auto-unpacked features input requires a pinned manifest_sha256 in the run spec"
            )
        _restore_unpacked_input(
            source,
            dest,
            expected,
            archive_name=FEATURES_ARCHIVE_NAME,
            what="features",
            allowed_root_files=frozenset({FEATURES_MANIFEST_NAME, PITCH_AUG_JSON}),
        )
        extraction = "auto_unpacked"
        archive_sha256 = None
    return {
        "archive_sha256": archive_sha256,
        "archive_sha256_expected": expected_archive_sha256,
        "manifest_sha256": sha256_file(manifest_path),
        "extraction": extraction,
        "root": str(dest),
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Deterministic tar archive for features
# ---------------------------------------------------------------------------


def create_deterministic_tar(source_dir: str | os.PathLike[str], out_path: str | os.PathLike[str]) -> Path:
    """Create a byte-stable tar (sorted names, fixed mtime/uid/gid/mode) of a directory tree."""
    source = Path(source_dir)
    target = Path(out_path)
    paths = sorted(path for path in source.rglob("*") if path.is_file())
    if not paths:
        raise RemoteError(f"refusing to archive an empty directory: {source}")
    handle, tmp = open_exclusive_temp(target, "wb")
    try:
        with handle, tarfile.open(fileobj=handle, mode="w") as archive:
            for path in paths:
                relative = path.relative_to(source).as_posix()
                info = tarfile.TarInfo(relative)
                info.size = path.stat().st_size
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                with path.open("rb") as source_handle:
                    archive.addfile(info, source_handle)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def create_deterministic_zip(
    source_dir: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    *,
    files: Iterable[str] | None = None,
) -> Path:
    """Byte-stable zip (sorted entries, fixed timestamp/uid/gid/mode) for a flat upload.

    When ``files`` is given only those relative paths are archived; the caller is
    responsible for them matching the dataset manifest exactly.
    """
    from ..security import ensure_within, validate_relative_posix_path

    source = Path(source_dir).resolve()
    target = Path(out_path)
    available = {path.relative_to(source).as_posix(): path for path in source.rglob("*") if path.is_file()}
    names = (
        sorted(available)
        if files is None
        else sorted(validate_relative_posix_path(name, what="zip member").as_posix() for name in files)
    )
    if not names:
        raise RemoteError(f"refusing to create an empty zip: {target.name}")
    if len(set(names)) != len(names):
        raise RemoteError("zip member list contains duplicates")
    paths: list[tuple[str, Path]] = []
    for name in names:
        path = ensure_within(source, name)
        if not path.is_file():
            raise RemoteError(f"zip member is missing: {name}")
        paths.append((name, path))
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = open_exclusive_temp(target, "wb")
    try:
        with (
            handle,
            zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive,
        ):
            for name, path in paths:
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.flag_bits |= 0x800  # UTF-8 names
                archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


# ---------------------------------------------------------------------------
# Feature validation
# ---------------------------------------------------------------------------


def align_feature_streams(
    streams: Mapping[str, Any], *, crop_len: int, rel_path: str
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    """Validate and truncate the six streams to the common upstream crop grid.

    The pinned mel extractor can produce ``floor(samples/hop)`` frames while RMVPE/volume/content
    units produce one extra frame. Upstream ``AudioDataset`` uses ``min(...)`` across streams, so we
    reproduce exactly that grid: mel/aug_mel must agree, units/f0/volume/aug_vol must agree, and the
    mel group may lag the other group by at most one frame. Any larger offset is a hard error.
    """
    import numpy as np

    required = ("units", "mel", "aug_mel", "f0", "volume", "aug_vol")
    missing = [name for name in required if name not in streams]
    if missing:
        raise RemoteError(f"{rel_path}: missing feature streams {missing}")
    arrays: dict[str, Any] = {}
    lengths: dict[str, int] = {}
    for name in required:
        array = np.asarray(streams[name])
        if array.ndim not in (1, 2):
            raise RemoteError(f"{rel_path}: stream {name} has shape {array.shape}")
        if not np.all(np.isfinite(array)):
            raise RemoteError(f"{rel_path}: stream {name} contains non-finite values")
        arrays[name] = array
        lengths[name] = int(array.shape[0])
    base_lengths = {lengths[name] for name in ("units", "f0", "volume", "aug_vol")}
    mel_lengths = {lengths[name] for name in ("mel", "aug_mel")}
    if len(base_lengths) != 1 or len(mel_lengths) != 1:
        raise RemoteError(f"{rel_path}: feature streams have inconsistent lengths {lengths}")
    base, mel = base_lengths.pop(), mel_lengths.pop()
    offset = base - mel
    if offset not in (0, 1):
        raise RemoteError(
            f"{rel_path}: mel has {mel} frames but f0/units/volume have {base}; expected a 0..1 "
            "frame offset from the pinned mel extractor"
        )
    target = min(lengths.values())
    if target < crop_len:
        raise RemoteError(
            f"{rel_path}: only {target} aligned frames < crop_len {crop_len}; "
            "the audio pipeline should have rejected this clip"
        )
    aligned = {name: arrays[name][:target] for name in required}
    return aligned, {name: [target] for name in required}


def validate_feature_streams(
    streams: Mapping[str, Any], *, crop_len: int, rel_path: str
) -> dict[str, list[int]]:
    """Validate the six streams; return the aligned frame count for each stream."""
    _aligned, lengths = align_feature_streams(streams, crop_len=crop_len, rel_path=rel_path)
    return lengths


# ---------------------------------------------------------------------------
# Manifest + JSON I/O
# ---------------------------------------------------------------------------


def save_json(path: str | os.PathLike[str], payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return dump_json_safely(payload, target, context=target.name)


def load_json(path: str | os.PathLike[str], *, max_bytes: int = 32 << 20) -> Any:
    return load_json_strict(path, max_bytes=max_bytes)


def write_run_manifest(
    output_dir: str | os.PathLike[str],
    *,
    kind: str,
    kernel_ref: str,
    kernel_version: int | None,
    global_step: int | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Hash every output file and write ``run_manifest.json`` last (the verification anchor)."""
    root = Path(output_dir).resolve()
    if kind not in {"train", "preprocess", "infer", "smoke"}:
        raise RemoteError(f"unknown run kind {kind!r}")
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == RUN_MANIFEST_NAME:
            continue
        if path.is_symlink():
            raise RemoteError(f"refusing to publish symlinked output {path.name}")
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    if not files:
        raise RemoteError("run produced no output files")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": kind,
        "kernel_ref": kernel_ref,
        "kernel_version": kernel_version,
        "global_step": global_step,
        "created_at_unix": int(time.time()),
        "files": files,
    }
    if extra:
        reserved = set(manifest)
        overlap = reserved.intersection(extra)
        if overlap:
            raise RemoteError(f"run manifest extra keys collide with reserved keys: {sorted(overlap)}")
        manifest.update(dict(extra))
    save_json(root / RUN_MANIFEST_NAME, manifest)
    return manifest


def verify_manifest_file(
    manifest: Mapping[str, Any], root: str | os.PathLike[str], relative_path: str
) -> dict[str, Any]:
    """Verify one file listed in a run manifest exists under ``root`` with the recorded hash."""
    target = ensure_within(root, relative_path)
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise ManifestError("run manifest has no files list")
    for entry in entries:
        if isinstance(entry, dict) and entry.get("path") == relative_path:
            try:
                verify_sha256(
                    target, str(entry.get("sha256")), expected_size=int(entry.get("size_bytes", -1))
                )
            except IntegrityError as exc:
                raise ManifestError(str(exc)) from exc
            return entry
    raise ManifestError(f"{relative_path!r} is not listed in the run manifest")


def resolve_previous_checkpoint(
    resume_dir: str | os.PathLike[str] | None,
    *,
    checkpoint_name: str = RESUME_CHECKPOINT_NAME,
    manifest_name: str = RUN_MANIFEST_NAME,
) -> tuple[Path, dict[str, Any]] | None:
    """Locate and hash-verify a previous run's ``resume_latest.pt`` in a mounted kernel source."""
    if not resume_dir:
        return None
    try:
        manifest_path = find_input_file(resume_dir, manifest_name)
    except RemoteError:
        return None
    manifest = load_json_strict(manifest_path, max_bytes=32 << 20)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ManifestError("previous run manifest is invalid")
    checkpoint = find_input_file(resume_dir, checkpoint_name)
    entry = verify_manifest_file(manifest, resume_dir, checkpoint_name)
    if entry.get("size_bytes") != checkpoint.stat().st_size:
        raise ManifestError("previous checkpoint size does not match its run manifest")
    return checkpoint, manifest


# ---------------------------------------------------------------------------
# Weights-only-safe serialization helpers
# ---------------------------------------------------------------------------


def to_weights_only_safe(value: Any, *, depth: int = 0) -> Any:
    """Convert optimizer/scheduler structures to types accepted by ``torch.load(weights_only=True)``.

    ``ChainedOptimizer`` keeps a ``set`` of ``(optimizer_idx, group_idx)`` tuples inside its
    param groups; sets are not part of the weights-only allowlist, so they are stored as
    sorted lists (which ``ChainedOptimizer.step`` iterates over identically).
    """
    import torch

    if depth > 12:
        raise RemoteError("optimizer state is nested too deeply")
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        safe: dict[Any, Any] = {}
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool, bytes)) and key is not None:
                raise RemoteError(f"unserializable optimizer-state key type {type(key).__name__}")
            safe[key] = to_weights_only_safe(item, depth=depth + 1)
        return safe
    if isinstance(value, (list, tuple)):
        return [to_weights_only_safe(item, depth=depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (to_weights_only_safe(item, depth=depth + 1) for item in value),
            key=lambda item: repr(item),
        )
    if isinstance(value, (str, int, float, bool, bytes)) or value is None:
        return value
    raise RemoteError(f"refusing to serialize non-weights_only-safe type {type(value).__name__}")


def load_weights_only(path: str | os.PathLike[str], *, map_location: str = "cpu") -> Any:
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise RemoteError(f"failed to load {Path(path).name} with weights_only=True: {exc}") from exc


# ---------------------------------------------------------------------------
# Embedded spec validation
# ---------------------------------------------------------------------------


def spec_section(spec: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = spec.get(name)
    if not isinstance(section, Mapping):
        raise RemoteSpecError(f"run spec is missing the {name!r} section")
    return section


def resolve_input_dir(spec: Mapping[str, Any], name: str) -> Path:
    """Resolve a mounted Kaggle input directory from ``inputs.<name>``.

    Entries are ``{"path": "/abs/path"}`` (tests/local) or a Kaggle dataset reference with
    ``source`` (``owner/slug``) and/or ``slug``. Current Kaggle mounts datasets at
    ``/kaggle/input/datasets/<owner>/<slug>``; the legacy ``/kaggle/input/<slug>`` layout is
    still checked as a fallback. When neither mounted directory exists, the error lists every
    candidate path that was checked.
    """
    inputs = spec_section(spec, "inputs")
    entry = inputs.get(name)
    if isinstance(entry, str):
        return Path(entry)
    if isinstance(entry, Mapping):
        path = entry.get("path")
        if isinstance(path, str) and path:
            return Path(path)

        def _component(value: Any, what: str) -> str:
            try:
                parts = validate_relative_posix_path(value, what=what)
            except (PathTraversalError, TypeError) as exc:
                raise RemoteSpecError(f"run spec input {name!r} has an invalid {what}: {value!r}") from exc
            if len(parts.parts) != 1:
                raise RemoteSpecError(
                    f"run spec input {name!r} {what} must be a single path component: {value!r}"
                )
            return parts.parts[0]

        owner_slug: tuple[str, str] | None = None
        source = entry.get("source")
        if source is not None:
            if not isinstance(source, str) or not source:
                raise RemoteSpecError(f"run spec input {name!r} source must be 'owner/slug'")
            parts = source.split("/")
            if len(parts) != 2:
                raise RemoteSpecError(f"run spec input {name!r} source must be 'owner/slug'")
            owner_slug = (
                _component(parts[0], "source owner"),
                _component(parts[1], "source slug"),
            )
        slug_value: str | None = None
        slug = entry.get("slug")
        if slug is not None:
            slug_value = _component(slug, "slug")
        if owner_slug is None and slug_value is None:
            raise RemoteSpecError(f"run spec input {name!r} must provide a path or dataset slug")

        root = Path(KAGGLE_INPUT_ROOT)
        candidates: list[Path] = []
        if owner_slug is not None:
            candidates.append(root / "datasets" / owner_slug[0] / owner_slug[1])
        legacy_slug = slug_value if slug_value is not None else (owner_slug[1] if owner_slug else None)
        if legacy_slug:
            candidates.append(root / legacy_slug)
        candidates = list(dict.fromkeys(candidates))
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        checked = ", ".join(str(candidate) for candidate in candidates)
        raise RemoteError(f"mounted dataset input {name!r} not found; checked: {checked}")
    raise RemoteSpecError(f"run spec input {name!r} must provide a path or dataset slug")


def spec_get(section: Mapping[str, Any], key: str, kind: type | tuple[type, ...], default: Any = ...) -> Any:
    if key not in section:
        if default is ...:
            raise RemoteSpecError(f"run spec is missing required key {key!r}")
        return default
    value = section[key]
    if not isinstance(value, kind) or (isinstance(value, bool) and bool not in _as_tuple(kind)):
        raise RemoteSpecError(f"run spec key {key!r} has invalid type {type(value).__name__}")
    return value


def _as_tuple(kind: type | tuple[type, ...]) -> tuple[type, ...]:
    return kind if isinstance(kind, tuple) else (kind,)


def validate_pretrain_pins(pins: Any, *, ddsp_commit: str) -> None:
    """Structurally validate the locally generated pretrain pins embedded in a run spec."""
    if not isinstance(pins, Mapping):
        raise RemoteSpecError("run spec pretrain_pins is required")
    if pins.get("schema_version") != 1:
        raise RemoteSpecError("run spec pretrain_pins.schema_version must be 1")
    if not is_sha256_hex(pins.get("manifest_sha256")):
        raise RemoteSpecError("run spec pretrain_pins must pin the staged manifest SHA-256")
    if pins.get("ddsp_svc_commit") != ddsp_commit:
        raise RemoteSpecError("run spec pretrain pins target a different DDSP-SVC commit")
    entries = pins.get("files")
    if not isinstance(entries, list) or not entries:
        raise RemoteSpecError("run spec pretrain_pins.files must not be empty")
    seen: set[str] = set()
    has_base = False
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise RemoteSpecError("run spec pretrain pin entries must be objects")
        if entry.get("role") == "compat_report":
            raise RemoteSpecError("the pretrain compatibility report is not an installable asset")
        try:
            rel = validate_relative_posix_path(
                str(entry.get("install_path", "")), what="pinned install path"
            ).as_posix()
            _validate_pretrain_destination(rel)
        except (ManifestError, PathTraversalError) as exc:
            raise RemoteSpecError(f"invalid pretrain pin destination: {exc}") from exc
        if rel in seen:
            raise RemoteSpecError(f"duplicate pretrain pin destination {rel}")
        seen.add(rel)
        if not is_sha256_hex(entry.get("sha256")):
            raise RemoteSpecError(f"pretrain pin {rel} has an invalid SHA-256")
        size = entry.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise RemoteSpecError(f"pretrain pin {rel} has an invalid size")
        if entry.get("role") == "base_model_checkpoint":
            has_base = True
    if not has_base:
        raise RemoteSpecError("run spec pretrain pins lack the exported base checkpoint")


def validate_run_spec(spec: Mapping[str, Any], *, expected_mode: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise RemoteSpecError("run spec must be a mapping")
    if spec.get("schema_version") != REMOTE_SPEC_SCHEMA_VERSION:
        raise RemoteSpecError("unsupported run spec schema_version")
    if spec.get("mode") != expected_mode:
        raise RemoteSpecError(f"run spec mode {spec.get('mode')!r} != runner mode {expected_mode!r}")
    for key in ("project", "config_fingerprint", "seeds", "ddsp_svc", "pretrain_pins"):
        if key not in spec:
            raise RemoteSpecError(f"run spec is missing {key!r}")
    if not isinstance(spec["project"], str) or not spec["project"]:
        raise RemoteSpecError("run spec project must be a non-empty string")
    if not is_sha256_hex(str(spec["config_fingerprint"])):
        raise RemoteSpecError("run spec config_fingerprint must be a 64-character sha256 hex digest")
    ddsp = spec["ddsp_svc"]
    if not isinstance(ddsp, Mapping) or not _GIT_SHA_RE.fullmatch(str(ddsp.get("commit", ""))):
        raise RemoteSpecError("run spec ddsp_svc.commit must be a full 40-character git SHA")
    validate_pretrain_pins(spec["pretrain_pins"], ddsp_commit=str(ddsp["commit"]))
    return spec


def sample_test_songs(
    dataset_root: str | os.PathLike[str], extensions: Iterable[str] = ("wav",)
) -> list[Path]:
    test_dir = Path(dataset_root) / "test_singing" / "audio"
    if not test_dir.is_dir():
        return []
    suffixes = {f".{ext.lower()}" for ext in extensions}
    return sorted(path for path in test_dir.iterdir() if path.is_file() and path.suffix.lower() in suffixes)


# ---------------------------------------------------------------------------
# State-dict digest, GPU tier and base-checkpoint pins
# ---------------------------------------------------------------------------


def state_dict_digest(state_dict: Mapping[str, Any]) -> str:
    """Same digest as ``pretrain.state_dict_digest`` (key, dtype, shape, raw bytes, key order)."""
    import torch

    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8") + b"\0")
        digest.update(f"{tensor.dtype}|{tuple(tensor.shape)}".encode() + b"\0")
        digest.update(tensor.reshape(-1).view(dtype=torch.uint8).numpy().tobytes())
    return digest.hexdigest()


_GPU_TIERS = ("H100", "A100", "L4", "T4", "G4")


def gpu_tier(name: str | None) -> str:
    """``"NVIDIA L4"`` -> ``"L4"``, ``"Tesla T4"`` -> ``"T4"``; unknown names are returned raw."""
    if not name:
        return "cpu"
    for tier in _GPU_TIERS:
        if re.search(rf"(?<![A-Za-z0-9]){tier}(?![0-9])", name, re.IGNORECASE):
            return tier
    return str(name)


def base_checkpoint_pin(pins: Mapping[str, Any]) -> dict[str, Any]:
    """The single ``role == base_model_checkpoint`` entry of ``spec["pretrain_pins"]["files"]``.

    A base checkpoint re-serialised inside the Colab VM has the same tensors but different
    container bytes than the staging host. ``pins["vm_materialized"]`` records the actual bytes
    that were materialised this run, so return those for the downstream byte check.
    """
    entries = pins.get("files") if isinstance(pins, Mapping) else None
    found = [e for e in entries or [] if isinstance(e, Mapping) and e.get("role") == "base_model_checkpoint"]
    if len(found) != 1:
        raise ManifestError("run spec pretrain pins must contain exactly one base_model_checkpoint")
    entry = dict(found[0])
    if not is_sha256_hex(entry.get("sha256")) or not isinstance(entry.get("size"), int):
        raise ManifestError("base_model_checkpoint pin has no valid sha256/size")
    vm_materialized = pins.get("vm_materialized")
    if vm_materialized is not None and not isinstance(vm_materialized, Mapping):
        raise ManifestError("run spec pretrain_pins.vm_materialized is invalid")
    expected_digest = pins.get("base_state_dict_sha256")
    if isinstance(vm_materialized, Mapping) and is_sha256_hex(expected_digest):
        matches = [
            value
            for value in vm_materialized.values()
            if isinstance(value, Mapping) and value.get("state_dict_sha256") == expected_digest
        ]
        if len(matches) > 1:
            raise ManifestError("vm-materialized pretrain pins contain ambiguous base checkpoints")
        if matches:
            vm_entry = matches[0]
            vm_sha256, vm_size = vm_entry.get("sha256"), vm_entry.get("size")
            if (
                not is_sha256_hex(vm_sha256)
                or not isinstance(vm_size, int)
                or isinstance(vm_size, bool)
                or vm_size < 0
            ):
                raise ManifestError("vm-materialized base checkpoint has no valid sha256/size")
            entry["sha256"] = vm_sha256
            entry["size"] = vm_size
    return entry


# ---------------------------------------------------------------------------
# Colab: pinned pretrain download inside the VM (``pretrain_source: download``)
# ---------------------------------------------------------------------------

PRETRAIN_DOWNLOAD_HOSTS = frozenset({"huggingface.co", "github.com"})
#: Redirect destinations accepted for pinned downloads: https-only CDN fronts of those hosts.
PRETRAIN_REDIRECT_HOSTS = frozenset(
    {
        "huggingface.co",
        "hf.co",
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "codeload.github.com",
    }
)
PRETRAIN_DOWNLOAD_KINDS = ("file", "zip_member", "sf_dlc")
_DOWNLOAD_USER_AGENT = "ddsp-auto-trainer"

Opener = Callable[[str, float], Any]


class DownloadError(RemoteError):
    """A pinned pretrain download failed or did not verify (nothing was installed)."""


def check_pretrain_url(url: Any) -> str:
    """https only, allowlisted host, no userinfo/query/fragment (no credentials in URLs)."""
    if not isinstance(url, str):
        raise DownloadError("download URL must be a string")
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in PRETRAIN_DOWNLOAD_HOSTS
        or parsed.port not in (None, 443)
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise DownloadError(f"download URL is not an allowlisted plain https URL: {parsed.hostname!r}")
    return url


def is_trusted_download_redirect(url: Any) -> bool:
    """True only for a plain ``https`` URL on a trusted download/CDN host (no credentials)."""
    if not isinstance(url, str):
        return False
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != "https" or parsed.port not in (None, 443) or parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").lower()
    return host in PRETRAIN_REDIRECT_HOSTS or host.endswith((".huggingface.co", ".hf.co"))


class _TrustedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects that leave the trusted HTTPS download hosts (no downgrade/SSRF)."""

    def redirect_request(
        self,
        req: Any,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Any:
        if not is_trusted_download_redirect(newurl):
            raise DownloadError(f"refusing to follow an untrusted download redirect to {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _default_opener(url: str, timeout: float) -> Any:
    checked = check_pretrain_url(url)  # https + host allowlist
    request = urllib.request.Request(checked, headers={"User-Agent": _DOWNLOAD_USER_AGENT})  # noqa: S310
    opener = urllib.request.build_opener(_TrustedRedirectHandler())
    return opener.open(request, timeout=timeout)


def download_pinned(
    url: str,
    dest: str | os.PathLike[str],
    *,
    sha256: str,
    size: int,
    opener: Opener | None = None,
    retries: int = 2,
    timeout: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Stream ``url`` into a temp file next to ``dest``; size-bound + SHA-256, then atomic rename.

    A verified existing ``dest`` is reused. A hash/size mismatch is tampering and fails at once
    (the temp file is deleted, ``dest`` is never written); only transport errors are retried.
    """
    check_pretrain_url(url)
    target = Path(dest)
    if target.is_symlink():
        raise DownloadError(f"refusing to download through a symlink: {target.name}")
    if target.is_file():
        try:
            verify_sha256(target, sha256, expected_size=size)
            return target
        except IntegrityError:
            target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    open_url = opener or _default_opener
    last: Exception | None = None
    for attempt in range(retries + 1):
        digest = hashlib.sha256()
        written = 0
        handle, tmp = open_exclusive_temp(target, "wb")
        try:
            with open_url(url, timeout) as response, handle as out:
                while block := response.read(1 << 20):
                    written += len(block)
                    if written > size:
                        raise IntegrityError(f"{target.name}: download exceeds the pinned size {size}")
                    digest.update(block)
                    out.write(block)
            if written != size:
                raise ConnectionError(f"truncated download ({written}/{size} bytes)")
            if digest.hexdigest() != sha256:
                raise IntegrityError(f"{target.name}: sha256 {digest.hexdigest()} != pinned {sha256}")
            tmp.replace(target)
            return target
        except IntegrityError as exc:
            raise DownloadError(str(exc)) from exc
        except OSError as exc:  # URLError/HTTPError/timeouts/truncation
            last = exc
            if attempt < retries:
                sleep(min(30.0, 2.0**attempt))
        finally:
            tmp.unlink(missing_ok=True)
    raise DownloadError(f"download of {target.name} failed: {type(last).__name__}: {last}")


def _write_verified(dest: Path, writer: Callable[[Any], None], *, sha256: str, size: int) -> None:
    handle, tmp = open_exclusive_temp(dest, "wb")
    try:
        with handle:
            writer(handle)
        verify_sha256(tmp, sha256, expected_size=size)
        tmp.replace(dest)
    except IntegrityError as exc:
        raise DownloadError(str(exc)) from exc
    finally:
        tmp.unlink(missing_ok=True)


def _extract_zip_member(archive: Path, member: str, dest: Path, *, sha256: str, size: int) -> None:
    name = validate_relative_posix_path(member, what="zip member").as_posix()

    def write(out: Any) -> None:
        with zipfile.ZipFile(archive) as zf:
            infos = [info for info in zf.infolist() if info.filename == name]
            if len(infos) != 1 or infos[0].is_dir() or infos[0].file_size != size:
                raise IntegrityError(f"zip member {name} missing, ambiguous or of unexpected size")
            with zf.open(infos[0]) as src:
                shutil.copyfileobj(src, out, length=1 << 20)

    _write_verified(dest, write, sha256=sha256, size=size)


def _extract_sf_dlc_model(
    archive: Path,
    dest: Path,
    *,
    model_entry: str,
    archive_sha256: str,
    archive_size: int,
    state_dict_sha256: str,
) -> dict[str, Any]:
    """Opcode-audited ``weights_only`` unpack of ``files[model_entry]`` -> standard ``model_0.pt``.

    The archive and its state dict are pinned. The *container* bytes written by ``torch.save``
    depend on the VM's torch version, so this returns the actual sha256/size to be used for the
    later byte check instead of the host's staging pin (the state-dict digest is the identity).
    """
    import torch

    loaded = safe_torch_load(archive, expected_sha256=archive_sha256, expected_size=archive_size)
    files = loaded.obj.get("files") if isinstance(loaded.obj, dict) else None
    checkpoint = files.get(model_entry) if isinstance(files, dict) else None
    if not isinstance(checkpoint, dict) or set(checkpoint) != {"global_step", "model"}:
        raise DownloadError(f".sf_dlc has no valid files[{model_entry!r}] checkpoint")
    state = checkpoint["model"]
    if not isinstance(state, Mapping) or state_dict_digest(state) != state_dict_sha256:
        raise DownloadError(".sf_dlc state_dict digest does not match the pinned state_dict_sha256")

    handle, tmp = open_exclusive_temp(dest, "wb")
    try:
        with handle:
            torch.save({"global_step": checkpoint["global_step"], "model": dict(state)}, handle)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    try:
        reloaded = safe_torch_load(dest)
    except (OSError, RuntimeError) as exc:
        dest.unlink(missing_ok=True)
        raise DownloadError(f"re-serialised {model_entry} could not be loaded back: {exc}") from exc
    reloaded_state = reloaded.obj.get("model") if isinstance(reloaded.obj, Mapping) else None
    if not isinstance(reloaded_state, Mapping) or state_dict_digest(reloaded_state) != state_dict_sha256:
        dest.unlink(missing_ok=True)
        raise DownloadError(
            f"re-serialised {model_entry} state_dict digest does not match the pinned state_dict_sha256"
        )
    return {
        "sha256": sha256_file(dest),
        "size": dest.stat().st_size,
        "state_dict_sha256": state_dict_sha256,
    }


def _require_sha(entry: Mapping[str, Any], key: str) -> str:
    value = entry.get(key)
    if not is_sha256_hex(value):
        raise DownloadError(f"pretrain download entry {entry.get('name')!r} has no valid {key}")
    return str(value)


def _require_size(entry: Mapping[str, Any], key: str) -> int:
    value = entry.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise DownloadError(f"pretrain download entry {entry.get('name')!r} has no valid {key}")
    return value


def validate_pretrain_download(download: Any, *, pins: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Structural + cross-pin validation of ``spec["colab_pretrain_download"]``.

    Every asset must target a pinned install path with the *same* sha256/size as
    ``spec["pretrain_pins"]``, so the download spec can never widen what gets installed.
    """
    if not isinstance(download, Mapping) or download.get("schema_version") != 1:
        raise DownloadError("colab_pretrain_download must be a schema_version 1 mapping")
    assets = download.get("assets")
    if not isinstance(assets, list) or not assets:
        raise DownloadError("colab_pretrain_download.assets must be a non-empty list")
    pinned = {
        str(entry.get("install_path")): entry
        for entry in (pins.get("files") or [])
        if isinstance(entry, Mapping)
    }
    seen: set[str] = set()
    checked: list[dict[str, Any]] = []
    for raw in assets:
        if not isinstance(raw, Mapping):
            raise DownloadError("pretrain download assets must be mappings")
        entry = dict(raw)
        name = validate_relative_posix_path(str(entry.get("name", "")), what="staged name").as_posix()
        if "/" in name or name in seen:
            raise DownloadError(f"pretrain download staged name {name!r} is nested or duplicated")
        seen.add(name)
        if entry.get("kind") not in PRETRAIN_DOWNLOAD_KINDS:
            raise DownloadError(f"pretrain download {name}: kind must be one of {PRETRAIN_DOWNLOAD_KINDS}")
        check_pretrain_url(entry.get("url"))
        sha, size = _require_sha(entry, "sha256"), _require_size(entry, "size")
        pin = pinned.get(str(entry.get("install_path")))
        if pin is None or pin.get("sha256") != sha or pin.get("size") != size:
            raise DownloadError(f"pretrain download {name} does not match its pretrain pin")
        if entry["kind"] != "file":
            _require_sha(entry, "archive_sha256")
            _require_size(entry, "archive_size")
        if entry["kind"] == "zip_member" and not isinstance(entry.get("member"), str):
            raise DownloadError(f"pretrain download {name}: zip_member needs 'member'")
        if entry["kind"] == "sf_dlc":
            if pin.get("role") != "base_model_checkpoint":
                raise DownloadError(f"pretrain download {name}: sf_dlc must produce the base checkpoint")
            _require_sha(entry, "state_dict_sha256")
            if not re.fullmatch(r"model_\d+\.pt", str(entry.get("model_entry", ""))):
                raise DownloadError(f"pretrain download {name}: invalid model_entry")
        checked.append(entry)
    return checked


def _existing_sf_dlc_materialization(dest: Path, entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Record an already-materialised base checkpoint whose container bytes differ from the pin.

    A previous run on this VM may have written ``torch.save`` output from a different torch build.
    The archive/state dict are still pinned, so accept the file only if its state-dict digest
    matches and record its actual byte identity for the later restore check.
    """
    try:
        loaded = safe_torch_load(dest)
    except (OSError, RuntimeError):
        return None
    obj = loaded.obj
    model = obj.get("model") if isinstance(obj, Mapping) else None
    if not isinstance(model, Mapping) or state_dict_digest(model) != entry.get("state_dict_sha256"):
        return None
    return {
        "sha256": loaded.sha256,
        "size": loaded.size,
        "state_dict_sha256": str(entry["state_dict_sha256"]),
    }


def materialize_pretrain_download(
    download: Mapping[str, Any],
    *,
    pins: Mapping[str, Any],
    target_dir: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str] | None = None,
    opener: Opener | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Fetch + verify every pinned pretrain asset into the flat staging layout in ``target_dir``.

    Files already present and SHA-256-verified are skipped. Archives are downloaded once into
    ``cache_dir`` (default: ``<target_dir>/../.ddsp_download_cache``) and verified *before* any
    member is unpacked. ``restore_pretrain_layout`` later re-verifies everything against the
    uploaded ``pretrain_assets_manifest.json`` and the run-spec pins. The base checkpoint's
    container bytes depend on the VM torch build, so its actual sha256/size are returned in
    ``vm_materialized`` and become the byte pin for the restore.
    """
    assets = validate_pretrain_download(download, pins=pins)
    target = Path(target_dir)
    if target.is_symlink():
        raise DownloadError("pretrain target directory must not be a symlink")
    target.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir) if cache_dir is not None else target.parent / ".ddsp_download_cache"
    cache.mkdir(parents=True, exist_ok=True)
    report: dict[str, str] = {}
    vm_materialized: dict[str, dict[str, Any]] = {}
    for entry in assets:
        dest = ensure_within(target, entry["name"])
        sha, size = entry["sha256"], entry["size"]
        if dest.is_file() and not dest.is_symlink():
            try:
                verify_sha256(dest, sha, expected_size=size)
                report[entry["name"]] = "present"
                continue
            except IntegrityError:
                vm_entry = (
                    _existing_sf_dlc_materialization(dest, entry) if entry["kind"] == "sf_dlc" else None
                )
                if vm_entry is not None:
                    vm_materialized[entry["name"]] = vm_entry
                    report[entry["name"]] = "present"
                    continue
                dest.unlink()
        if entry["kind"] == "file":
            download_pinned(entry["url"], dest, sha256=sha, size=size, opener=opener, sleep=sleep)
            report[entry["name"]] = "downloaded"
            continue
        archive = download_pinned(
            entry["url"],
            cache / entry["archive_sha256"],
            sha256=entry["archive_sha256"],
            size=entry["archive_size"],
            opener=opener,
            sleep=sleep,
        )
        if entry["kind"] == "zip_member":
            _extract_zip_member(archive, entry["member"], dest, sha256=sha, size=size)
        else:
            vm_materialized[entry["name"]] = _extract_sf_dlc_model(
                archive,
                dest,
                model_entry=entry["model_entry"],
                archive_sha256=entry["archive_sha256"],
                archive_size=entry["archive_size"],
                state_dict_sha256=entry["state_dict_sha256"],
            )
        report[entry["name"]] = "extracted"
    return {"target_dir": str(target), "assets": report, "vm_materialized": vm_materialized}
