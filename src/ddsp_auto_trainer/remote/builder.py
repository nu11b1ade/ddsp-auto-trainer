"""Kaggle bundle generation: one self-contained notebook + private kernel metadata.

Kaggle kernels upload only the files named by ``code_file``; sibling modules are
**not** shipped. The builder therefore renders a one-cell ``kaggle_entry.ipynb``
whose source embeds every required package module as a string and execs them into
synthetic ``ddsp_auto_trainer`` / ``ddsp_auto_trainer.remote`` package objects,
preserving the relative imports used locally.

Notebook kernels are mandatory for GPU scheduling: a ``kernel_type: script``
bundle with ``enable_gpu: true`` can remain QUEUED indefinitely, while the
equivalent notebook starts a 2x Tesla T4 session immediately.

The run spec is validated (schema, mode-specific inputs, pinned SHA-256s, no
credentials) and embedded as canonical JSON. ``kernel-metadata.json`` is checked
fail-closed for the literal private boolean before it is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..kaggle_client import DEFAULT_ACCELERATOR, SUPPORTED_ACCELERATORS
from ..security import (
    SecurityPolicyError,
    assert_kernel_metadata_private,
    assert_no_secrets,
    atomic_write_text,
    dump_json_safely,
    is_sha256_hex,
    sha256_file,
)
from . import common

BUNDLE_FILENAME = "kaggle_entry.ipynb"
METADATA_FILENAME = "kernel-metadata.json"
NOTEBOOK_CELL_ID = "ddsp-runner-cell"
SPEC_SCHEMA_VERSION = 1

_MODULE_ORDER = (
    "ddsp_auto_trainer.security",
    "ddsp_auto_trainer.local_infer",
    "ddsp_auto_trainer.remote",
    "ddsp_auto_trainer.remote.common",
    "ddsp_auto_trainer.remote.preprocess_runner",
    "ddsp_auto_trainer.remote.train_runner",
    "ddsp_auto_trainer.remote.infer_runner",
    "ddsp_auto_trainer.remote.smoke_runner",
)

_KERNEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,49}/[a-z0-9][a-z0-9-]{4,48}[a-z0-9]$")
_MODES = ("preprocess", "train", "infer", "smoke")


class BundleError(RuntimeError):
    """The kernel bundle or metadata is invalid and must not be pushed."""


def _package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def requirements_lock() -> str:
    """Read the pinned remote dependency lock embedded into every kernel entry."""
    path = _package_root().parent.parent / "configs" / "kaggle_requirements.lock.txt"
    if not path.is_file():
        raise BundleError(f"missing remote dependency lock: {path}")
    text = path.read_text(encoding="utf-8")
    if "==" not in text:
        raise BundleError("remote dependency lock contains no pinned packages")
    return text


def module_sources() -> dict[str, str]:
    sources: dict[str, str] = {}
    root = _package_root()
    for name in _MODULE_ORDER:
        if name == "ddsp_auto_trainer.remote":
            relative = Path("remote") / "__init__.py"
        else:
            relative = Path(name.removeprefix("ddsp_auto_trainer.").replace(".", "/"))
            relative = relative.with_suffix(".py") if relative.suffix != ".py" else relative
        path = root / relative
        if not path.is_file():
            raise BundleError(f"missing bundled module source: {relative}")
        sources[name] = path.read_text(encoding="utf-8")
    return sources


def _check_sha(value: Any, *, what: str) -> str:
    if not is_sha256_hex(value):
        raise BundleError(f"{what} must be a lowercase SHA-256")
    return value


def validate_run_spec(spec: Mapping[str, Any]) -> None:
    """Mode-aware spec validation including every pinned artifact hash."""
    if not isinstance(spec, Mapping):
        raise BundleError("run spec must be a mapping")
    if spec.get("schema_version") != SPEC_SCHEMA_VERSION:
        raise BundleError("run spec schema_version must be 1")
    mode = spec.get("mode")
    if mode not in _MODES:
        raise BundleError(f"run spec mode must be one of {_MODES}")
    for key in ("project", "config_fingerprint", "seeds", "ddsp_svc", "data", "paths"):
        if key not in spec:
            raise BundleError(f"run spec is missing {key!r}")
    _check_sha(spec["config_fingerprint"], what="config_fingerprint")
    ddsp = spec["ddsp_svc"]
    if not isinstance(ddsp, Mapping) or not re.fullmatch(r"[0-9a-f]{40}", str(ddsp.get("commit", ""))):
        raise BundleError("run spec ddsp_svc.commit must be a full 40-hex SHA")
    try:
        common.validate_pretrain_pins(spec.get("pretrain_pins"), ddsp_commit=str(ddsp["commit"]))
    except common.RemoteSpecError as exc:
        raise BundleError(str(exc)) from exc
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise BundleError("run spec inputs must be a mapping")
    if not isinstance(spec.get("seeds"), Mapping) or not spec["seeds"]:
        raise BundleError("run spec seeds must not be empty")
    paths = spec["paths"]
    if not isinstance(paths, Mapping) or not paths.get("work_dir") or not paths.get("output_dir"):
        raise BundleError("run spec paths.work_dir/output_dir are required")
    backend = spec.get("backend", "kaggle")
    if backend not in {"colab", "kaggle"}:
        raise BundleError("run spec backend must be 'colab' or 'kaggle'")
    path_only = backend == "colab"

    def require_input(name: str) -> Mapping[str, Any]:
        entry = inputs.get(name)
        if not isinstance(entry, Mapping):
            raise BundleError(f"run spec inputs.{name} is required for {mode}")
        if path_only:
            # Colab inputs are VM-local paths handed over by the orchestrator; there is no
            # Kaggle dataset version/source contract, so path-only entries are valid.
            if not entry.get("path"):
                raise BundleError(f"run spec inputs.{name} must provide a path")
            return entry
        if not entry.get("path") and not entry.get("slug"):
            raise BundleError(f"run spec inputs.{name} must provide a path or slug")
        version = entry.get("version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise BundleError(f"run spec inputs.{name}.version must be a positive dataset version")
        return entry

    if mode in {"preprocess", "train", "infer", "smoke"}:
        require_input("pretrain")
    if mode in {"preprocess", "train"} or (mode == "infer" and "data" in inputs):
        data = require_input("data")
        if not path_only:
            _check_sha(data.get("archive_sha256"), what="inputs.data.archive_sha256")
            _check_sha(data.get("manifest_sha256"), what="inputs.data.manifest_sha256")
    if mode == "train":
        features = require_input("features")
        if not path_only:
            _check_sha(features.get("archive_sha256"), what="inputs.features.archive_sha256")
            _check_sha(features.get("manifest_sha256"), what="inputs.features.manifest_sha256")
        resume = inputs.get("resume")
        if resume is not None:
            if not isinstance(resume, Mapping):
                raise BundleError("run spec inputs.resume must be a mapping")
            if not path_only:
                _check_sha(resume.get("checkpoint_sha256"), what="inputs.resume.checkpoint_sha256")
    if mode == "infer":
        checkpoint = require_input("checkpoint")
        if not path_only:
            files = checkpoint.get("files")
            if files is not None:
                if not isinstance(files, Mapping) or not files:
                    raise BundleError("inputs.checkpoint.files must be a non-empty mapping")
                for name, digest in files.items():
                    _check_sha(digest, what=f"inputs.checkpoint.files[{name!r}]")
        if "data" not in inputs and "audio" not in inputs:
            raise BundleError("infer requires inputs.data (fixed test set) or inputs.audio")
    assert_no_secrets(dict(spec), context="run spec")


def _dataset_sources(spec: Mapping[str, Any]) -> list[str]:
    sources: list[str] = []
    for entry in (spec.get("inputs") or {}).values():
        if not isinstance(entry, Mapping):
            continue
        source = entry.get("source")
        if source is None and entry.get("slug"):
            source = str(entry["slug"])
        if isinstance(source, str) and source:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}/[a-z0-9][a-z0-9-]{4,48}[a-z0-9]", source):
                raise BundleError(f"invalid Kaggle dataset source reference: {source!r}")
            if source not in sources:
                sources.append(source)
    return sorted(sources)


def render_entry(spec: Mapping[str, Any], *, entry_version: str) -> str:
    """Render the single notebook-cell source with embedded modules and spec."""
    validate_run_spec(spec)
    canonical = json.dumps(spec, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    sources = module_sources()
    lock = requirements_lock()
    return f'''"""Self-contained Kaggle notebook cell for ddsp-auto-trainer (generated; do not edit)."""
# generated by ddsp-auto-trainer {entry_version}
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import types

SPEC = json.loads({canonical!r})
REQUIREMENTS_LOCK = {lock!r}


def _locked_packages():
    pins = []
    for raw in REQUIREMENTS_LOCK.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        if "==" not in line:
            raise RuntimeError("remote dependency lock has an unpinned requirement: " + line)
        name, version = line.split("==", 1)
        pins.append((name.strip(), version.strip()))
    return pins


def _bootstrap_dependencies():
    """Install/verify the exact remote lock before importing any ML dependency."""
    import importlib.metadata

    pins = _locked_packages()
    lock_sha = hashlib.sha256(REQUIREMENTS_LOCK.encode("utf-8")).hexdigest()
    os.environ["DDSP_REQUIREMENTS_LOCK_SHA256"] = lock_sha
    os.environ["DDSP_LOCKED_PACKAGES"] = json.dumps(dict(pins), sort_keys=True)
    if os.environ.get("DDSP_SKIP_DEP_BOOTSTRAP") == "1":
        return

    def installed(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    if not all(installed(name) == version for name, version in pins):
        handle, lock_path = tempfile.mkstemp(prefix="ddsp-requirements-", suffix=".lock")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(REQUIREMENTS_LOCK)
                stream.flush()
                os.fsync(stream.fileno())
            if shutil.which("uv"):
                command = ["uv", "pip", "install", "--system", "--no-cache", "--no-deps", "-r", lock_path]
            else:
                command = [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-cache-dir",
                    "--no-deps",
                    "-r",
                    lock_path,
                ]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=1800)
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "")[-4000:]
                raise RuntimeError("remote dependency bootstrap failed:\\n" + detail)
        finally:
            try:
                os.unlink(lock_path)
            except OSError:
                pass
    mismatches = [
        f"{{name}}=={{installed(name)}} != {{version}}"
        for name, version in pins
        if installed(name) != version
    ]
    if mismatches:
        raise RuntimeError("remote dependency lock verification failed: " + "; ".join(mismatches))


# Install/verify the locked dependencies before importing any embedded module: the runners
# import numpy/torch at module scope, so bootstrap must happen first.
try:
    _bootstrap_dependencies()
except Exception:
    print(traceback.format_exc())
    raise SystemExit(1)

_module_sources = json.loads({json.dumps(sources)!r})

_PACKAGE = "ddsp_auto_trainer"
_root = types.ModuleType(_PACKAGE)
_root.__path__ = []
_root.__package__ = _PACKAGE
sys.modules[_PACKAGE] = _root
_remote = types.ModuleType(_PACKAGE + ".remote")
_remote.__path__ = []
_remote.__package__ = _PACKAGE + ".remote"
sys.modules[_PACKAGE + ".remote"] = _remote
_root.remote = _remote

for _name in [
    "ddsp_auto_trainer.security",
    "ddsp_auto_trainer.local_infer",
    "ddsp_auto_trainer.remote.common",
    "ddsp_auto_trainer.remote.preprocess_runner",
    "ddsp_auto_trainer.remote.train_runner",
    "ddsp_auto_trainer.remote.infer_runner",
    "ddsp_auto_trainer.remote.smoke_runner",
]:
    _module = types.ModuleType(_name)
    _module.__file__ = "<embedded>/" + _name.rsplit(".", 1)[-1] + ".py"
    _module.__package__ = _name.rpartition(".")[0]
    sys.modules[_name] = _module
    exec(compile(_module_sources[_name], _module.__file__, "exec"), _module.__dict__)
    _parent, _, _child = _name.rpartition(".")
    setattr(sys.modules[_parent], _child, _module)


def main() -> int:
    from ddsp_auto_trainer.security import configure_logging, redact
    from ddsp_auto_trainer.remote import (
        infer_runner,
        preprocess_runner,
        smoke_runner,
        train_runner,
    )

    configure_logging("INFO")
    runners = {{
        "preprocess": preprocess_runner.main,
        "train": train_runner.main,
        "infer": infer_runner.main,
        "smoke": smoke_runner.main,
    }}
    mode = SPEC["mode"]
    try:
        result = runners[mode](SPEC)
    except Exception:
        print(redact(traceback.format_exc()))
        return 1
    print(redact(json.dumps(result, indent=2, sort_keys=True, default=str)[:20000]))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _exit_code = main()
    if _exit_code:
        raise SystemExit(_exit_code)
'''


def render_notebook(entry_source: str, *, cell_id: str = NOTEBOOK_CELL_ID) -> dict[str, Any]:
    """Wrap rendered entry source in a clean, single-cell nbformat 4.5 notebook."""
    if not isinstance(entry_source, str) or not entry_source.strip():
        raise BundleError("notebook entry source must be a non-empty string")
    return {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": cell_id,
                "metadata": {},
                "outputs": [],
                "source": entry_source.splitlines(keepends=True),
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _machine_shape(accelerator: str | None) -> str | None:
    """Return the explicit non-default machine shape, or ``None`` for the default GPU.

    Kaggle CLI 2.2.5 deadlocks GPU notebook kernels in ``QUEUED`` when the default T4 is
    requested explicitly (``machine_shape: NvidiaTeslaT4`` and/or ``--accelerator
    NvidiaTeslaT4``). ``enable_gpu: true`` alone provisions the default 2x Tesla T4, so
    ``machine_shape`` is emitted only for an explicitly requested non-default accelerator.
    """
    if accelerator is None:
        return None
    value = accelerator.strip()
    if not value or value.casefold() == DEFAULT_ACCELERATOR.casefold():
        return None
    if value not in SUPPORTED_ACCELERATORS:
        raise BundleError(f"unsupported accelerator {value!r}; expected one of {SUPPORTED_ACCELERATORS}")
    return value


def build_kernel_bundle(
    dest_dir: str | Path,
    *,
    spec: Mapping[str, Any],
    kernel_ref: str,
    enable_internet: bool = True,
    entry_version: str = "0",
    code_file: str = BUNDLE_FILENAME,
    accelerator: str | None = None,
) -> dict[str, Any]:
    """Write ``kaggle_entry.ipynb`` + validated private ``kernel-metadata.json``.

    Kaggle ignores ``id.slug`` when creating a kernel and instead derives the URL slug from
    ``title``. The title is therefore always the requested kernel slug itself, which makes
    that derivation exactly 1-to-1. Returns metadata plus SHA-256/size of the generated
    notebook so the caller can record exactly what was pushed. No Kaggle API call happens here.
    """
    if not _KERNEL_ID_RE.match(kernel_ref):
        raise BundleError("kernel_ref must be 'owner/lowercase-slug'")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}\.ipynb", code_file):
        raise BundleError("code_file must be a simple .ipynb filename")
    validate_run_spec(spec)
    effective_spec: dict[str, Any] = dict(spec)
    existing_kernel = spec.get("kernel")
    if isinstance(existing_kernel, Mapping) and existing_kernel.get("ref") not in (None, kernel_ref):
        raise BundleError("run spec kernel.ref does not match the pushed kernel reference")
    kernel_section = dict(existing_kernel) if isinstance(existing_kernel, Mapping) else {}
    effective_spec["kernel"] = {**kernel_section, "ref": kernel_ref}
    owner, slug = kernel_ref.split("/", 1)
    metadata: dict[str, Any] = {
        "id": kernel_ref,
        # Kaggle slugifies the title into the created kernel's URL slug; use the exact
        # requested slug so a push can never land on a different kernel.
        "title": slug,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": bool(enable_internet),
        "dataset_sources": _dataset_sources(spec),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    machine_shape = _machine_shape(accelerator)
    if machine_shape is not None:
        metadata["machine_shape"] = machine_shape
    if not 6 <= len(metadata["title"]) <= 50:
        raise BundleError("kernel title must be 6-50 characters")
    if slug != slug.lower():
        raise BundleError("kernel slug must be lowercase")
    assert_kernel_metadata_private(metadata)
    assert_no_secrets(metadata, context=METADATA_FILENAME)

    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stale = [path.name for path in target_dir.iterdir() if path.name not in {code_file, METADATA_FILENAME}]
    if stale:
        raise BundleError(f"kernel bundle directory is not empty: {stale[:5]}")
    entry = render_entry(effective_spec, entry_version=entry_version)
    assert_no_secrets(entry, context=code_file, contextual=False)
    notebook = render_notebook(entry)
    # The cell deliberately assigns DDSP_* environment variables; scan the rendered notebook
    # with contextual rules disabled, exactly like the standalone entry source before it.
    assert_no_secrets(notebook, context=code_file, contextual=False)
    entry_path = target_dir / code_file
    atomic_write_text(
        entry_path,
        json.dumps(notebook, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
    )
    metadata_path = dump_json_safely(metadata, target_dir / METADATA_FILENAME, context=METADATA_FILENAME)
    assert_kernel_metadata_private(json.loads(metadata_path.read_text(encoding="utf-8")))
    return {
        "code_file": code_file,
        "code_path": str(entry_path),
        "code_sha256": sha256_file(entry_path),
        "code_size": entry_path.stat().st_size,
        "metadata_path": str(metadata_path),
        "metadata_sha256": sha256_file(metadata_path),
        "metadata": metadata,
        "dataset_sources": metadata["dataset_sources"],
        "owner": owner,
    }


# ---------------------------------------------------------------------------
# Google Colab bundle (``colab exec -f colab_entry.py``)
# ---------------------------------------------------------------------------

COLAB_ENTRY_FILENAME = "colab_entry.py"
COLAB_RESULT_NAME = "colab_exec_result.json"
COLAB_PRETRAIN_DOWNLOAD_KEY = "colab_pretrain_download"
COLAB_PRETRAIN_DIR = "/content/ddsp_in/pretrain"

_COLAB_ENTRY_TEMPLATE = '''"""Self-contained Colab entry for ddsp-auto-trainer (generated; do not edit).

colab-cli 0.8.0 exits 0 even when this script raises, so the outcome is ALWAYS written to
<output_dir>/colab_exec_result.json (ok is literal true only after a clean run that wrote
run_manifest.json) and carries the per-call $DDSP_EXEC_NONCE.
"""
# generated by ddsp-auto-trainer @@VERSION@@
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types

SPEC = json.loads(@@SPEC@@)
REQUIREMENTS_LOCK = @@LOCK@@
MODULE_SOURCES = json.loads(@@SOURCES@@)
MODULE_ORDER = @@ORDER@@
RESULT_NAME = @@RESULT_NAME@@
SECURITY_MODULE = "ddsp_auto_trainer.security"
HEARTBEAT_SECONDS = 30.0
_STARTED = time.monotonic()
_ENTRY_STARTED_AT = time.monotonic()
# Bound once the embedded security module is registered. Runners may purge sys.modules
# (e.g. import_official_ddsp_svc), so _redact() must never re-import after that point.
_REDACT_FN = None
# Absolute process clock exported for train_runner: it must cover dependency bootstrap,
# pretrain materialization and every other pre-runner phase.
os.environ["DDSP_PROCESS_START_MONOTONIC"] = "%.6f" % _ENTRY_STARTED_AT


def _log(message):
    print("[ddsp-colab] " + message, flush=True)


def _heartbeat(stop):
    # Keeps `colab exec --timeout <idle>` from treating long silent phases as a hang.
    while not stop.wait(HEARTBEAT_SECONDS):
        _log("heartbeat elapsed=%ds" % int(time.monotonic() - _STARTED))


def _register(name):
    package = "ddsp_auto_trainer"
    if package not in sys.modules:
        root = types.ModuleType(package)
        root.__path__ = []
        root.__package__ = package
        sys.modules[package] = root
        remote = types.ModuleType(package + ".remote")
        remote.__path__ = []
        remote.__package__ = package + ".remote"
        sys.modules[package + ".remote"] = remote
        root.remote = remote
    module = types.ModuleType(name)
    module.__file__ = "<embedded>/" + name.rsplit(".", 1)[-1] + ".py"
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(MODULE_SOURCES[name], module.__file__, "exec"), module.__dict__)
    parent, _, child = name.rpartition(".")
    setattr(sys.modules[parent], child, module)


def _locked_packages():
    pins = []
    for raw in REQUIREMENTS_LOCK.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        if "==" not in line:
            raise RuntimeError("remote dependency lock has an unpinned requirement: " + line)
        name, version = line.split("==", 1)
        pins.append((name.strip(), version.strip()))
    return pins


def _installed(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _bootstrap_dependencies():
    """Install missing/mismatched pins (--no-deps) BEFORE any ML import; verify afterwards."""
    pins = _locked_packages()
    lock_sha = hashlib.sha256(REQUIREMENTS_LOCK.encode("utf-8")).hexdigest()
    os.environ["DDSP_REQUIREMENTS_LOCK_SHA256"] = lock_sha
    os.environ["DDSP_LOCKED_PACKAGES"] = json.dumps(dict(pins), sort_keys=True)
    if os.environ.get("DDSP_SKIP_DEP_BOOTSTRAP") == "1":
        _log("dependency bootstrap skipped (DDSP_SKIP_DEP_BOOTSTRAP=1)")
        return
    wanted = [name + "==" + version for name, version in pins if _installed(name) != version]
    if wanted:
        _log("installing %d pinned package(s) with --no-deps" % len(wanted))
        handle, lock_path = tempfile.mkstemp(prefix="ddsp-requirements-", suffix=".txt")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write("\\n".join(wanted) + "\\n")
            commands = []
            if shutil.which("uv"):
                commands.append(["uv", "pip", "install", "--system", "--no-cache", "--no-deps"])
            commands.append([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps"])
            commands = [command + ["-r", lock_path] for command in commands]
            errors = []
            for command in commands:
                done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
                if done.returncode == 0:
                    break
                errors.append((done.stderr or done.stdout or "")[-2000:])
            else:
                raise RuntimeError("remote dependency bootstrap failed:\\n" + "\\n---\\n".join(errors))
        finally:
            try:
                os.unlink(lock_path)
            except OSError:
                pass
    mismatches = [n + "==" + str(_installed(n)) + " != " + v for n, v in pins if _installed(n) != v]
    if mismatches:
        raise RuntimeError("remote dependency lock verification failed: " + "; ".join(mismatches))


def _redact(text):
    function = _REDACT_FN
    if function is None:
        try:
            from ddsp_auto_trainer.security import redact as function
        except ImportError:
            return str(text)
    return function(str(text))


def _write_result(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def main():
    global _REDACT_FN
    output_dir = str(SPEC["paths"]["output_dir"])
    result_path = os.path.join(output_dir, RESULT_NAME)
    manifest_path = os.path.join(output_dir, "run_manifest.json")
    result = {
        "schema_version": 1,
        "nonce": os.environ.get("DDSP_EXEC_NONCE", ""),
        "mode": SPEC.get("mode"),
        "ok": False,
        "exit_code": 1,
        "run_manifest_sha256": None,
        "error": None,
        "traceback_tail": None,
    }
    stop = threading.Event()
    threading.Thread(target=_heartbeat, args=(stop,), daemon=True).start()
    try:
        # A receipt or manifest left by an earlier run on this VM must never count as success.
        for stale in (result_path, manifest_path):
            if os.path.lexists(stale):
                os.remove(stale)
        _register(SECURITY_MODULE)  # stdlib-only: redaction works even if the bootstrap fails
        from ddsp_auto_trainer.security import redact

        _REDACT_FN = redact
        _bootstrap_dependencies()
        for name in MODULE_ORDER:
            if name != SECURITY_MODULE:
                _register(name)
        from ddsp_auto_trainer.security import configure_logging
        from ddsp_auto_trainer.remote import common, infer_runner, preprocess_runner
        from ddsp_auto_trainer.remote import smoke_runner, train_runner

        configure_logging("INFO")
        download = SPEC.get("colab_pretrain_download")
        if download:
            _log("materializing pinned pretrain assets into " + str(download["target_dir"]))
            report = common.materialize_pretrain_download(
                download, pins=SPEC["pretrain_pins"], target_dir=download["target_dir"]
            )
            if report.get("vm_materialized"):
                SPEC["pretrain_pins"]["vm_materialized"] = report["vm_materialized"]
            _log("pretrain assets: " + json.dumps(report["assets"], sort_keys=True))
        runners = {
            "preprocess": preprocess_runner.main,
            "train": train_runner.main,
            "infer": infer_runner.main,
            "smoke": smoke_runner.main,
        }
        _log("running mode " + str(SPEC["mode"]))
        os.environ["DDSP_BOOTSTRAP_ELAPSED_SECONDS"] = "%.3f" % (
            time.monotonic() - _ENTRY_STARTED_AT
        )
        summary = runners[SPEC["mode"]](SPEC)
        if os.path.islink(manifest_path) or not os.path.isfile(manifest_path):
            raise RuntimeError("runner finished without writing run_manifest.json")
        with open(manifest_path, "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        result.update(ok=True, exit_code=0, run_manifest_sha256=digest)
        _log("summary: " + _redact(json.dumps(summary, sort_keys=True, default=str))[:20000])
    except BaseException as exc:
        tail = _redact(traceback.format_exc())[-4000:]
        result.update(
            ok=False,
            exit_code=1,
            run_manifest_sha256=None,
            error=_redact(type(exc).__name__ + ": " + str(exc))[:2000],
            traceback_tail=tail,
        )
        print(tail, flush=True)
    finally:
        stop.set()
        _write_result(result_path, result)
        _log("result ok=%s written to %s" % (result["ok"], result_path))
    return result


if __name__ == "__main__":
    _RESULT = main()
    # Inside the Colab kernel never raise SystemExit; standalone runs get a real exit code.
    if "ipykernel" not in sys.modules and _RESULT["exit_code"]:
        raise SystemExit(_RESULT["exit_code"])
'''


def _check_colab_download(spec: Mapping[str, Any], download: Any) -> None:
    try:
        common.validate_pretrain_download(download, pins=spec["pretrain_pins"])
    except (common.RemoteError, ValueError) as exc:
        raise BundleError(f"invalid colab pretrain download spec: {exc}") from exc
    target = download.get("target_dir")
    pretrain_input = (spec.get("inputs") or {}).get("pretrain") or {}
    if not isinstance(target, str) or not target.startswith("/") or ".." in target.split("/"):
        raise BundleError("colab pretrain download target_dir must be an absolute normalised path")
    if pretrain_input.get("path") != target:
        raise BundleError("inputs.pretrain.path must equal the colab pretrain download target_dir")


def _check_colab_pretrain_manifest(
    spec: Mapping[str, Any], pretrain_manifest_path: str | os.PathLike[str] | None
) -> None:
    """Validate the local staging sidecar + pins *before* any VM is allocated.

    A mismatch discovered only after allocation would burn CU on a doomed VM, so the
    bundle refuses to render until the sidecar that will be uploaded matches the pins.
    """
    if pretrain_manifest_path is None:
        raise BundleError(
            "pretrain_manifest_path (local pretrain_assets_manifest.json) is required when "
            "a colab pretrain download spec is used"
        )
    try:
        common.validate_pretrain_staging_manifest(
            pretrain_manifest_path,
            expected_pins=spec["pretrain_pins"],
            expected_ddsp_svc_commit=str((spec.get("ddsp_svc") or {}).get("commit")),
        )
    except (common.RemoteError, SecurityPolicyError, OSError, ValueError) as exc:
        raise BundleError(f"invalid local pretrain staging manifest for colab download: {exc}") from exc


def render_colab_entry(spec: Mapping[str, Any], *, entry_version: str = "0") -> str:
    """Render the self-contained ``colab_entry.py`` source for a validated run spec."""
    validate_run_spec(spec)
    download = spec.get(COLAB_PRETRAIN_DOWNLOAD_KEY)
    if download is not None:
        _check_colab_download(spec, download)
    canonical = json.dumps(spec, sort_keys=True, ensure_ascii=False, allow_nan=False)
    sources = module_sources()
    replacements = {
        "@@VERSION@@": re.sub(r"[^A-Za-z0-9._+-]", "_", str(entry_version)),
        "@@SPEC@@": repr(canonical),
        "@@LOCK@@": repr(requirements_lock()),
        "@@SOURCES@@": repr(json.dumps(sources, sort_keys=True)),
        "@@ORDER@@": repr([name for name in _MODULE_ORDER if name != "ddsp_auto_trainer.remote"]),
        "@@RESULT_NAME@@": repr(COLAB_RESULT_NAME),
    }
    source = _COLAB_ENTRY_TEMPLATE
    # Single-pass substitution: sequential ``str.replace`` calls could corrupt a spec value
    # that happens to contain a placeholder token (and would re-expand inserted text).
    pattern = re.compile("|".join(re.escape(token) for token in replacements))
    return pattern.sub(lambda match: replacements[match.group(0)], source)


def build_colab_bundle(
    output_dir: str | Path,
    *,
    spec: Mapping[str, Any],
    pretrain_download_spec: Mapping[str, Any] | None = None,
    pretrain_manifest_path: str | os.PathLike[str] | None = None,
    entry_version: str = "0",
) -> dict[str, Any]:
    """Write ``colab_entry.py`` for ``colab exec -f``; returns hashes of what will be executed.

    ``pretrain_download_spec`` (``pretrain_source: download``) is embedded as
    ``spec["colab_pretrain_download"]`` and validated against ``spec["pretrain_pins"]``;
    the local staging sidecar named by ``pretrain_manifest_path`` must match those pins too,
    so an upload/allocate is never spent on a doomed run.
    """
    effective: dict[str, Any] = dict(spec)
    if pretrain_download_spec is not None:
        effective[COLAB_PRETRAIN_DOWNLOAD_KEY] = dict(pretrain_download_spec)
    if "backend" not in effective:
        effective["backend"] = "colab"
    elif effective["backend"] != "colab":
        raise BundleError("build_colab_bundle requires a backend: colab run spec")
    validate_run_spec(effective)
    download = effective.get(COLAB_PRETRAIN_DOWNLOAD_KEY)
    if download is not None:
        _check_colab_download(effective, download)
        _check_colab_pretrain_manifest(effective, pretrain_manifest_path)
    entry = render_colab_entry(effective, entry_version=entry_version)
    compile(entry, COLAB_ENTRY_FILENAME, "exec")  # never ship an unparseable entry
    assert_no_secrets(entry, context=COLAB_ENTRY_FILENAME, contextual=False)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stale = [path.name for path in target_dir.iterdir() if path.name != COLAB_ENTRY_FILENAME]
    if stale:
        raise BundleError(f"colab bundle directory is not empty: {stale[:5]}")
    entry_path = target_dir / COLAB_ENTRY_FILENAME
    atomic_write_text(entry_path, entry)
    spec_canonical = json.dumps(effective, sort_keys=True, separators=(",", ":"), allow_nan=False)
    output = str(common.spec_section(effective, "paths")["output_dir"]).rstrip("/")
    return {
        "code_file": COLAB_ENTRY_FILENAME,
        "code_path": str(entry_path),
        "code_sha256": sha256_file(entry_path),
        "code_size": entry_path.stat().st_size,
        "spec_sha256": hashlib.sha256(spec_canonical.encode("utf-8")).hexdigest(),
        "mode": effective["mode"],
        "result_remote_path": f"{output}/{COLAB_RESULT_NAME}",
        "pretrain_download": pretrain_download_spec is not None,
    }
