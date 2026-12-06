"""``ddsp-trainer`` command line entry point.

The CLI is a thin, explicit orchestration layer: configuration validation,
local data/pretrain preparation, private Kaggle dataset+kernel pushes, verified
artifact pulls, resumable training, inference and four-dimensional singing
evaluation. Every Kaggle action goes through :mod:`kaggle_client`; every
artifact is registered in ``runs/<project>/state.json`` only after its SHA-256
manifest verifies.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

import typer

from ddsp_auto_trainer import __version__
from ddsp_auto_trainer.colab_client import (
    ColabAllocation,
    ColabClient,
    ColabError,
    ManagedRun,
    validate_session_name,
)
from ddsp_auto_trainer.config import (
    ConfigError,
    ProjectConfig,
    ResolvedPaths,
    find_repo_root,
    load_project_config,
    resolve_kaggle_owner,
    resolve_paths,
)
from ddsp_auto_trainer.kaggle_client import (
    DatasetRef,
    KaggleClient,
    KernelRef,
    QuotaInfo,
    stage_dataset_upload,
)
from ddsp_auto_trainer.remote import common as remote_common
from ddsp_auto_trainer.remote.builder import build_colab_bundle, build_kernel_bundle
from ddsp_auto_trainer.remote.train_runner import load_resume_payload, scaled_training_wall_seconds
from ddsp_auto_trainer.security import (
    SecurityPolicyError,
    configure_logging,
    ensure_within,
    is_sha256_hex,
    load_json_strict,
    parse_json_strict_bytes,
    sha256_file,
)
from ddsp_auto_trainer.state import (
    RunState,
    StateError,
    VerifiedOutput,
    load_or_create_state,
    state_lock,
)

app = typer.Typer(
    name="ddsp-trainer",
    help="Reproducible, privacy-first DDSP-SVC 6.3 training automation (Kaggle GPU, singing-quality-first).",
    no_args_is_help=True,
    add_completion=False,
)

KAGGLE_WORK_DIR = "/tmp/ddsp_work"  # noqa: S108 - scratch/checkout live outside the downloaded output
KAGGLE_OUTPUT_DIR = "/kaggle/working"
REMOTE_DATA_EXTENSIONS = ("wav",)
DATA_LICENSE = "CC-BY-NC-SA-4.0"

#: Conservative per-stage wall-clock plans used for the pre-allocation CU estimate. Training
#: uses ``train.max_wall_minutes``; these cover the fixed-cost preprocessing/inference stages.
COLAB_SMOKE_WALL_MINUTES = 60.0
COLAB_PREPROCESS_WALL_MINUTES = 120.0
COLAB_INFER_WALL_MINUTES = 120.0
#: Below this, allocation/setup/upload overhead dominates and the VM is almost never useful.
COLAB_MIN_WALL_MINUTES = 10.0
#: Remote dependency/pretrain/materialization setup before the optimizer loop starts.
COLAB_TRAINING_BOOTSTRAP_MINUTES = 2.0
COLAB_BACKENDS = ("colab", "kaggle")


@dataclass(frozen=True)
class Context:
    config: ProjectConfig
    paths: ResolvedPaths
    repo_root: Path
    config_path: Path

    @property
    def work_dir(self) -> Path:
        return self.paths.work_dir

    @property
    def staging_root(self) -> Path:
        # Backend-isolated mutable staging: Kaggle pins and Colab uploads never share files.
        return self.work_dir / "staging"

    @property
    def artifacts_root(self) -> Path:
        return self.work_dir / "artifacts"


@app.callback()
def main(
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Debug logging (always redacted).")
    ] = False,
) -> None:
    """DDSP-SVC 6.3 auto trainer."""
    configure_logging("DEBUG" if verbose else "INFO")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


# ---------------------------------------------------------------------------
# Context / shared helpers
# ---------------------------------------------------------------------------


def _load_context(config_path: Path) -> Context:
    try:
        config = load_project_config(config_path)
        repo_root = find_repo_root(config_path.resolve().parent)
        paths = resolve_paths(config, repo_root)
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    return Context(config=config, paths=paths, repo_root=repo_root, config_path=config_path)


def _load_state(context: Context) -> RunState:
    try:
        return load_or_create_state(
            context.work_dir,
            project=context.config.project.name,
            config_fingerprint=context.config.fingerprint(),
        )
    except StateError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None


def _owner(context: Context) -> str:
    try:
        return resolve_kaggle_owner(context.config.kaggle)
    except ConfigError:
        # OAuth/token logins may not export KAGGLE_USERNAME; ask the authenticated CLI safely.
        try:
            authenticated = KaggleClient().authenticated_owner()
            return resolve_kaggle_owner(context.config.kaggle, environ={"KAGGLE_USERNAME": authenticated})
        except Exception as exc:
            typer.echo(
                f"Kaggle owner unknown: set kaggle.owner/KAGGLE_USERNAME or authenticate the "
                f"Kaggle CLI ({type(exc).__name__})",
                err=True,
            )
            raise typer.Exit(code=2) from None


def _dataset_slug(context: Context, role: str) -> str:
    base = context.config.kaggle.dataset_slug
    suffix = {"data": "", "features": "-features", "resume": "-resume", "checkpoint": "-ckpt"}.get(
        role, f"-{role}"
    )
    slug = f"{base}{suffix}"
    if len(slug) > 50:
        slug = base[: 50 - len(suffix)].rstrip("-") + suffix
    return slug


def _dataset_ref(context: Context, role: str) -> DatasetRef:
    owner = _owner(context)
    slug = context.config.kaggle.pretrain_dataset_slug if role == "pretrain" else _dataset_slug(context, role)
    return DatasetRef(owner, slug)


def _kernel_ref(context: Context, role: str) -> KernelRef:
    slug = f"{context.config.kaggle.kernel_slug_prefix}-{role}"
    return KernelRef(_owner(context), slug[:100])


def _fresh_dir(path: Path) -> Path:
    """Delete a previous staging/bundle directory created by this project and recreate it."""
    if path.exists():
        if not path.is_dir() or path.is_symlink():
            raise typer.BadParameter(f"refusing to replace non-directory path {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _artifact_dir(context: Context, role: str, version: int) -> Path:
    target = ensure_within(context.artifacts_root, Path(role) / f"v{version}")
    if target.exists() and any(target.iterdir()):
        raise typer.BadParameter(f"artifact directory already exists: {target}")
    return target


def _download_verified_output(
    client: KaggleClient,
    state: RunState,
    *,
    role: str,
    kernel: KernelRef,
    version: int,
    artifact: Path,
    record: bool = True,
) -> VerifiedOutput:
    """Download into an exclusive sibling temp dir; publish only after full verification."""
    artifact.parent.mkdir(parents=True, exist_ok=True)
    if artifact.exists():
        raise typer.BadParameter(f"artifact directory already exists: {artifact}")
    temp = Path(tempfile.mkdtemp(prefix=f".{artifact.name}.partial-", dir=artifact.parent))
    try:
        client.download_kernel_output(kernel, version, temp)
        verified = state.verify_outputs(
            role=role,
            kernel_ref=kernel.ref,
            kernel_version=version,
            output_dir=temp,
            record=False,
        )
        temp.replace(artifact)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    verified = replace(verified, output_dir=str(artifact.resolve()))
    if record:
        state.record_verified_output(verified)
    return verified


def _require_dataset(state: RunState, role: str) -> dict[str, Any]:
    record = state.data.get("datasets", {}).get(role)
    if not isinstance(record, dict):
        raise typer.BadParameter(
            f"private {role} dataset is not recorded in state.json; run the matching "
            "prepare/preprocess command first"
        )
    return record


def _staging_root(context: Context, backend: str = "kaggle") -> Path:
    """Mutable staging namespace for one backend (Colab and Kaggle never overwrite each other)."""
    if backend not in COLAB_BACKENDS:
        raise typer.BadParameter("staging backend must be 'colab' or 'kaggle'")
    return context.staging_root / backend


def _staging_file(context: Context, role: str, name: str, *, backend: str = "kaggle") -> Path:
    target = ensure_within(_staging_root(context, backend) / role, name)
    if not target.is_file():
        raise typer.BadParameter(f"staged file is missing: {target}")
    return target


def _input(
    context: Context, role: str, *, pins: dict[str, Any] | None = None, version: int | None = None
) -> dict[str, Any]:
    ref = _dataset_ref(context, role)
    entry: dict[str, Any] = {"slug": ref.slug, "source": ref.ref}
    if version is not None:
        entry["version"] = version
    if pins:
        entry.update(pins)
    return entry


def _staged_pretrain_upload_files(staging: Path) -> dict[str, dict[str, Any]]:
    """Approved upload map for a staged pretrain dataset, including its own manifest.

    ``stage_pretrain_dataset`` writes both the installable assets and the
    ``pretrain_assets_manifest.json`` that records their hashes. The manifest is uploaded
    with the dataset so consumers can verify the pins, so it must be part of the approved
    upload boundary. ``dataset-metadata.json`` is generated by the upload boundary itself.
    """
    from ddsp_auto_trainer import pretrain

    manifest_path = ensure_within(staging, pretrain.STAGING_MANIFEST_NAME)
    if not manifest_path.is_file():
        raise typer.BadParameter(f"staged pretrain manifest is missing: {manifest_path}")
    staged_manifest = load_json_strict(manifest_path, max_bytes=8 << 20)
    entries = staged_manifest.get("files") if isinstance(staged_manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise typer.BadParameter("staged pretrain manifest is invalid")
    approved: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise typer.BadParameter("staged pretrain manifest entries must be objects")
        name = str(entry.get("name") or "")
        if not name or name in approved:
            raise typer.BadParameter("staged pretrain manifest has a missing or duplicate file name")
        approved[name] = {"sha256": entry.get("sha256"), "size_bytes": entry.get("size")}
    if pretrain.STAGING_MANIFEST_NAME in approved:
        raise typer.BadParameter("staged pretrain manifest must not list itself")
    approved[pretrain.STAGING_MANIFEST_NAME] = {
        "sha256": sha256_file(manifest_path),
        "size_bytes": manifest_path.stat().st_size,
    }
    return approved


def _publish_dataset(
    client: KaggleClient,
    state: RunState,
    *,
    role: str,
    dataset: DatasetRef,
    staging: Path,
    expected_files: dict[str, dict[str, Any]],
    notes: str,
    manifest_sha256: str | None = None,
) -> int:
    client.ensure_owner(dataset.owner)
    existing = client.dataset_exists(dataset)
    version = client.upload_dataset(
        dataset,
        staging,
        expected_files=expected_files,
        existing=existing,
        version_notes=notes,
    )
    state.record_dataset(
        role,
        dataset_ref=dataset.ref,
        version=version,
        is_private=True,
        manifest_sha256=manifest_sha256,
    )
    typer.echo(f"private dataset {dataset.ref} v{version} ready ({role})")
    return version


def _stage_upload(
    context: Context,
    role: str,
    *,
    files: dict[str, Path],
    allowlist: list[str],
    title: str,
    backend: str = "kaggle",
) -> tuple[Path, dict[str, Any]]:
    staging = _staging_root(context, backend) / role
    _fresh_dir(staging)
    summary = stage_dataset_upload(
        staging,
        dataset=_dataset_ref(context, role),
        title=title,
        license_name=DATA_LICENSE,
        files=files,
        allowed_files=allowlist,
        subtitle="Private ddsp-auto-trainer artifact (do not share)",
    )
    return staging, summary


def _expected_dataset_versions(spec: Mapping[str, Any]) -> dict[str, int]:
    """Map every mounted dataset ``owner/slug`` source to its exact pinned version.

    Kaggle's client looks versions up by the dataset source reference used in
    ``kernel-metadata.json``; role names such as ``"pretrain"`` are never valid keys.
    """
    versions: dict[str, int] = {}
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise typer.BadParameter("run spec inputs must be a mapping")
    for name, entry in inputs.items():
        if not isinstance(entry, Mapping):
            raise typer.BadParameter(f"run spec input {name!r} must be a mapping")
        source = entry.get("source") or entry.get("slug")
        version = entry.get("version")
        if not isinstance(source, str) or not source:
            raise typer.BadParameter(f"run spec input {name!r} has no dataset source")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise typer.BadParameter(f"run spec input {name!r} has no positive dataset version")
        previous = versions.get(source)
        if previous is not None and previous != version:
            raise typer.BadParameter(f"run spec pins two versions for dataset {source}")
        versions[source] = version
    return versions


def _run_kernel(
    context: Context,
    state: RunState,
    *,
    role: str,
    spec: dict[str, Any],
    timeout_seconds: int,
    record_output: bool = True,
) -> tuple[VerifiedOutput, Path, int]:
    client = KaggleClient()
    kernel = _kernel_ref(context, role)
    client.ensure_owner(kernel.owner)
    bundle = _fresh_dir(context.work_dir / "kernels" / role)
    built = build_kernel_bundle(
        bundle,
        spec=spec,
        kernel_ref=kernel.ref,
        enable_internet=context.config.kaggle.enable_internet,
        entry_version=__version__,
        accelerator=context.config.kaggle.accelerator,
    )
    expected_dataset_versions = _expected_dataset_versions(spec)
    typer.echo(f"pushing private kernel {kernel.ref} (timeout {timeout_seconds}s) ...")
    pushed = client.push_kernel(
        bundle,
        kernel,
        timeout_seconds=timeout_seconds,
        accelerator=context.config.kaggle.accelerator,
        expected_code_sha256=built["code_sha256"],
        expected_metadata_sha256=built["metadata_sha256"],
        expected_dataset_versions=expected_dataset_versions,
    )
    state.record_kernel_push(
        role,
        kernel_ref=kernel.ref,
        kernel_version=pushed.version,
        dataset_versions=expected_dataset_versions,
        metadata_sha256=built["metadata_sha256"],
    )
    typer.echo(f"kernel {kernel.ref} v{pushed.version} pushed; waiting ...")
    client.wait_for_kernel(
        kernel,
        timeout_seconds=timeout_seconds + 1800,
        poll_seconds=20.0,
    )
    artifact = _artifact_dir(context, role, pushed.version)
    verified = _download_verified_output(
        client,
        state,
        role=role,
        kernel=kernel,
        version=pushed.version,
        artifact=artifact,
        record=record_output,
    )
    typer.echo(
        f"kernel {kernel.ref} v{pushed.version}: {len(verified.files)} files SHA-256 verified -> {artifact}"
    )
    return verified, artifact, pushed.version


def _read_training_summary(verified: VerifiedOutput, output_dir: Path) -> dict[str, Any]:
    """Read ``training_summary.json`` only as a hash-pinned member of the verified output.

    Publication gates bind ``global_step``/``completed_steps``/lineage to the bytes that the
    downloaded ``run_manifest.json`` hashed. A summary missing from ``verified.files`` or
    rewritten after verification fails closed before any counter is trusted.
    """
    name = "training_summary.json"
    entry = next((item for item in verified.files if item.path == name), None)
    if entry is None:
        raise typer.BadParameter("training_summary.json is missing from the verified run_manifest.json")
    try:
        root = Path(output_dir).resolve(strict=True)
    except OSError as exc:
        raise typer.BadParameter(f"output directory is missing: {type(exc).__name__}") from exc
    if not root.is_dir():
        raise typer.BadParameter("output directory is not a directory")
    # Keep the leaf unresolved so O_NOFOLLOW rejects even an in-tree symlink.
    leaf = root / name
    try:
        # One open supplies the bytes for both the SHA-256 check and JSON parsing: a
        # path-based second read could swap the content between verification and use.
        fd = os.open(
            leaf,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
        )
    except OSError as exc:
        raise typer.BadParameter(
            f"training_summary.json is missing or not a regular file: {type(exc).__name__}"
        ) from exc
    max_bytes = 4 << 20
    try:
        details = os.fstat(fd)
        if not stat.S_ISREG(details.st_mode):
            raise typer.BadParameter("training_summary.json is missing or not a regular file")
        if details.st_size > max_bytes:
            raise typer.BadParameter("training_summary.json exceeds the 4 MiB limit")
        with os.fdopen(fd, "rb") as handle:
            fd = -1  # fdopen owns the descriptor now
            raw = handle.read(max_bytes + 1)
    except OSError as exc:
        raise typer.BadParameter(f"could not read training_summary.json: {type(exc).__name__}") from exc
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
    if len(raw) > max_bytes:
        raise typer.BadParameter("training_summary.json exceeds the 4 MiB limit")
    if hashlib.sha256(raw).hexdigest() != entry.sha256:
        raise typer.BadParameter("training_summary.json does not match the verified run_manifest.json sha256")
    try:
        payload = parse_json_strict_bytes(raw, max_bytes=max_bytes, name=name)
    except SecurityPolicyError as exc:
        raise typer.BadParameter(f"training_summary.json is not valid strict JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise typer.BadParameter("training_summary.json must be a JSON object")
    return payload


def _pinned_train_checkpoint(source: Mapping[str, Any]) -> tuple[str, str] | None:
    """Return the ``(checkpoint_path, sha256)`` a recorded chain/output pins."""
    checkpoint = source.get("local_resume_path") or source.get("checkpoint_path")
    digest = source.get("resume_sha256") or source.get("checkpoint_sha256")
    if isinstance(checkpoint, str) and isinstance(digest, str):
        return checkpoint, digest
    output_dir = source.get("output_dir")
    files = source.get("files")
    if isinstance(output_dir, str) and isinstance(files, list):
        entry = next(
            (
                item
                for item in files
                if isinstance(item, Mapping) and item.get("path") == remote_common.RESUME_CHECKPOINT_NAME
            ),
            None,
        )
        if entry is not None and isinstance(entry.get("sha256"), str):
            return str(Path(output_dir) / remote_common.RESUME_CHECKPOINT_NAME), entry["sha256"]
    return None


def _load_pinned_completed_steps(checkpoint: str, digest: str) -> int | None:
    """Read ``completed_steps`` from a SHA-256-pinned resume checkpoint, or ``None``."""
    path = Path(checkpoint)
    try:
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            return None
        payload = load_resume_payload(path)
    except Exception:
        return None
    completed = payload.get("completed_steps")
    if isinstance(completed, int) and not isinstance(completed, bool) and completed >= 0:
        return completed
    return None


def _previous_train_completed_steps(state: RunState, *, exclude: Path | None = None) -> int | None:
    """Return the pinned previous round's ``completed_steps`` (``None`` when unprovable).

    Only the verified chain/output record and its SHA-pinned ``resume_latest.pt`` are
    trusted. The on-disk ``training_summary.json`` is mutable after verification and is
    deliberately never consulted for the baseline.
    """
    try:
        excluded = exclude.resolve() if exclude is not None else None
    except OSError:
        excluded = None
    for source in (state.latest_resume(), state.data.get("outputs", {}).get("train")):
        if not isinstance(source, Mapping):
            continue
        output_dir = source.get("output_dir")
        if excluded is not None and isinstance(output_dir, str):
            try:
                if Path(output_dir).resolve() == excluded:
                    continue
            except OSError:
                pass
        value = source.get("completed_steps")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        pinned = _pinned_train_checkpoint(source)
        if pinned is None:
            continue
        completed = _load_pinned_completed_steps(*pinned)
        if completed is not None:
            return completed
    return None


def _train_reference_step(state: RunState) -> tuple[int, bool]:
    """Highest recorded train step and whether a resume chain exists (mirrors state logic)."""
    sources = [state.latest_resume(), state.data.get("outputs", {}).get("train")]
    steps = [
        int(source.get("global_step") or 0)
        for source in sources
        if isinstance(source, Mapping) and isinstance(source.get("global_step"), int)
    ]
    return max(steps, default=0), state.latest_resume() is not None


def _verify_train_advancement(
    state: RunState,
    verified: VerifiedOutput,
    artifact: Path,
    *,
    global_step: int | None,
    force_advance: bool = False,
) -> dict[str, Any]:
    """Fail closed unless this round performed optimizer updates and advanced them.

    A resumed round that would move the pointers must strictly exceed the previous round's
    ``completed_steps``; a fresh round needs at least one update. ``force_advance`` is the
    explicit ``pull --advance-resume`` rollback and only waives the strict-increase check.
    """
    summary = _read_training_summary(verified, artifact)
    completed = summary.get("completed_steps")
    initialized_from = summary.get("initialized_from")
    if (
        not isinstance(completed, int)
        or isinstance(completed, bool)
        or completed < 0
        or initialized_from not in {"pretrain", "resume"}
    ):
        raise typer.BadParameter(
            "training_summary.json does not expose completed_steps/initialized_from; refusing to "
            "publish a training round whose optimizer progress cannot be proven"
        )
    metrics = {"completed_steps": completed, "initialized_from": initialized_from}
    if completed <= 0:
        raise typer.BadParameter(
            "training output completed zero optimizer updates; refusing to publish a no-op checkpoint"
        )
    if metrics["initialized_from"] != "resume" or force_advance:
        return metrics
    reference, has_chain = _train_reference_step(state)
    if global_step is None:
        advancing = not has_chain and reference <= 0
    else:
        advancing = global_step > reference if has_chain else global_step >= reference
    if not advancing:
        # A historical/equal-step re-pull is read-only; it never moves either pointer.
        return metrics
    previous = _previous_train_completed_steps(state, exclude=artifact)
    if previous is None:
        raise typer.BadParameter(
            "cannot verify that the resumed training round advanced: the previous round does "
            "not expose completed_steps"
        )
    if completed <= previous:
        raise typer.BadParameter(
            f"training completed_steps {completed} did not strictly increase over the previous "
            f"round's {previous}; refusing to publish a no-op checkpoint"
        )
    return metrics


def _finish_train_outputs(
    state: RunState, verified: VerifiedOutput, artifact: Path, *, force_advance: bool = False
) -> None:
    resume_name = remote_common.RESUME_CHECKPOINT_NAME
    if any(entry.path == resume_name for entry in verified.files):
        _require_verified_file(verified, artifact, resume_name)
        metrics = _verify_train_advancement(
            state,
            verified,
            artifact,
            global_step=verified.global_step,
            force_advance=force_advance,
        )
        # The monotonic step decision and the pointer update happen in one locked reload:
        # a stale Kaggle completion can never roll a newer resume chain back. The locked
        # gate re-reads the CURRENT chain and requires completed_steps to strictly exceed
        # its pinned baseline before either pointer moves.
        moved, milestones = state.record_train_output(
            verified,
            force_advance=force_advance,
            completed_steps=int(metrics["completed_steps"]),
            initialized_from=str(metrics["initialized_from"]),
        )
        if moved:
            typer.echo("resume chain advanced after checkpoint SHA-256 verification")
        else:
            # Equal-step (or older) re-pulls are read-only: never move outputs.train without
            # also moving resume_chain, or `resume` would pair one artifact with another
            # round's checkpoint. --advance-resume is the only way to move both together.
            typer.echo(
                "historical train artifact verified; active resume pointer was not moved "
                "(pass --advance-resume to force it)"
            )
    else:
        milestones = state.record_milestones(verified)
    if milestones:
        typer.echo(f"recorded {len(milestones)} milestone checkpoints")


def _pretrain_pins(context: Context, *, backend: str = "kaggle") -> dict[str, Any]:
    """Pins embedded in every remote run spec; the mounted pretrain manifest is untrusted."""
    from ddsp_auto_trainer import pretrain

    manifest = pretrain.load_pretrain_manifest(context.paths.pretrain_manifest)
    staged_path = _staging_root(context, backend) / "pretrain" / pretrain.STAGING_MANIFEST_NAME
    files: list[dict[str, Any]] = []
    manifest_sha256: str | None = None
    state_dict_sha256: str | None = None
    if staged_path.is_file():
        staged = load_json_strict(staged_path, max_bytes=8 << 20)
        entries = staged.get("files") if isinstance(staged, dict) else None
        if not isinstance(entries, list) or not entries:
            raise typer.BadParameter(f"staged pretrain manifest is invalid: {staged_path}")
        for entry in entries:
            if not isinstance(entry, dict):
                raise typer.BadParameter("staged pretrain manifest entries must be objects")
            if entry.get("role") == "compat_report" or "install_path" not in entry:
                # The compatibility report is part of the hash-verified staging manifest but is
                # never an installable DDSP-SVC asset, so it must not enter the pretrain pins.
                if entry.get("role") == "compat_report" and "install_path" not in entry:
                    continue
                raise typer.BadParameter("staged pretrain manifest has an invalid non-installable entry")
            files.append(
                {
                    "install_path": entry.get("install_path"),
                    "sha256": entry.get("sha256"),
                    "size": entry.get("size"),
                    "role": entry.get("role"),
                }
            )
        if staged.get("base_model") != context.config.pretrain.base_model:
            raise typer.BadParameter("staged pretrain manifest belongs to a different base model")
        manifest_sha256 = sha256_file(staged_path)
        state_dict_sha256 = staged.get("state_dict_sha256")
    else:
        # Asset pins are still derivable from the committed YAML; the exported base checkpoint
        # hash is only known after local staging, so remote restore must fail closed without it.
        for asset in manifest.assets.values():
            for item in asset.install:
                files.append(
                    {
                        "install_path": item.dest,
                        "sha256": item.sha256,
                        "size": item.size,
                        "role": None,
                    }
                )
    return {
        "schema_version": 1,
        "manifest_sha256": manifest_sha256,
        "ddsp_svc_commit": manifest.ddsp_svc.commit,
        "base_model": context.config.pretrain.base_model,
        "base_state_dict_sha256": state_dict_sha256,
        "files": sorted(files, key=lambda entry: str(entry.get("install_path"))),
    }


def _requirements(context: Context, *, backend: str = "kaggle") -> dict[str, Any]:
    """Common spec sections derived from the validated project config."""
    data = context.config.data.model_dump(mode="json")
    data["sampling_rate"] = context.config.audio.sampling_rate
    data["extensions"] = list(REMOTE_DATA_EXTENSIONS)
    model = context.config.model.model_dump(mode="json")
    train = context.config.train.model_dump(mode="json")
    seeds = {
        "preprocess": context.config.train.seed,
        "train": context.config.train.seed,
        "infer": context.config.train.seed,
        "smoke": context.config.train.seed,
    }
    return {
        "schema_version": 1,
        "project": context.config.project.name,
        "config_fingerprint": context.config.fingerprint(),
        "seeds": seeds,
        "ddsp_svc": context.config.ddsp_svc.model_dump(mode="json"),
        "paths": {"work_dir": KAGGLE_WORK_DIR, "output_dir": KAGGLE_OUTPUT_DIR},
        "data": data,
        "model": model,
        "train": train,
        "pretrain_paths": {
            "encoder_ckpt": "pretrain/contentvec/pytorch_model.bin",
            "vocoder_type": "nsf-hifigan",
            "vocoder_ckpt": "pretrain/nsf_hifigan/model",
        },
        "pretrain_pins": _pretrain_pins(context, backend=backend),
        "preprocess": {
            "device": "cuda",
            "encoder_ckpt": "pretrain/contentvec/pytorch_model.bin",
            "use_pitch_aug": context.config.model.use_pitch_aug,
            "store_dtype_train": context.config.train.store_dtype,
            "store_dtype_val": context.config.train.val_store_dtype,
            "workers": max(1, context.config.train.num_workers),
        },
        "infer": {
            "device": "cuda",
            "infer_step": context.config.train.infer_step,
            "method": context.config.train.infer_method,
            "t_start": context.config.model.t_start,
            "max_chunk_sec": 30.0,
            "key_shift": int(context.config.evaluation.key_shift),
        },
        "smoke": {
            "resume_steps": 6,
            "batch_size": 4,
            "hidden": 16,
            "dataset_size": 7,
            "decay_step": 2,
            "gamma": 0.5,
            "lr": 0.001,
        },
        "evaluation": context.config.evaluation.model_dump(mode="json"),
    }


def _timeout_for(context: Context, role: str, override: int | None) -> int:
    if override is not None:
        if override <= 0:
            raise typer.BadParameter("--timeout-seconds must be positive")
        return override
    if role == "train":
        return int(context.config.train.max_wall_minutes * 60 + 1800)
    if role in {"preprocess", "infer"}:
        return 7200
    return 3600


# ---------------------------------------------------------------------------
# Dual-backend helpers (Google Colab primary, Kaggle standby)
# ---------------------------------------------------------------------------


def _resolve_backend(context: Context, backend: str | None) -> str:
    """Explicit ``--backend`` wins; otherwise the YAML ``config.backend`` decides."""
    selected = backend if backend is not None else getattr(context.config, "backend", "kaggle")
    if selected not in COLAB_BACKENDS:
        raise typer.BadParameter("--backend must be 'colab' or 'kaggle'")
    if selected == "colab" and _colab_settings(context) is None:
        raise typer.BadParameter("backend 'colab' requires a colab: section (with cu_budget)")
    return selected


def _colab_settings(context: Context) -> Any:
    return getattr(context.config, "colab", None)


def _colab_client(context: Context) -> ColabClient:
    settings = _colab_settings(context)
    if settings is None:
        raise typer.BadParameter("backend 'colab' requires a colab: section (with cu_budget)")
    return ColabClient(
        sessions_file=context.work_dir / "colab_sessions.json",
        auth=getattr(settings, "auth", "oauth2"),
        chunk_size_mb=getattr(settings, "chunk_size_mb", 16),
    )


def _colab_session_name(context: Context, role: str) -> str:
    settings = _colab_settings(context)
    prefix = getattr(settings, "session_prefix", "ddsp") if settings is not None else "ddsp"
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    name = f"{prefix}-{role}-{stamp}"
    if len(name) > 63:
        name = f"{prefix[:24]}-{role}-{stamp}"
    try:
        return validate_session_name(name)
    except ColabError as exc:
        raise typer.BadParameter(f"invalid Colab session name: {exc}") from None


def _colab_remote_root(context: Context) -> str:
    settings = _colab_settings(context)
    root = getattr(settings, "remote_root", "/content/ddsp") if settings is not None else "/content/ddsp"
    return str(root).rstrip("/")


def _colab_work_dir(context: Context) -> str:
    return f"{_colab_remote_root(context)}/work"


def _colab_output_dir(context: Context) -> str:
    return f"{_colab_remote_root(context)}/out"


def _colab_input_dir(context: Context, name: str) -> str:
    return f"{_colab_remote_root(context)}/in/{name}"


def _colab_spec(context: Context, *, mode: str, run_version: int, session: str) -> dict[str, Any]:
    spec = _requirements(context, backend="colab")
    spec["mode"] = mode
    spec["backend"] = "colab"
    spec["paths"] = {"work_dir": _colab_work_dir(context), "output_dir": _colab_output_dir(context)}
    spec["kernel"] = {"ref": f"colab/{session}", "version": run_version}
    return spec


def _colab_artifact_dir(context: Context, role: str, version: int) -> Path:
    target = ensure_within(context.artifacts_root, Path(role) / f"colab_v{version}")
    if target.exists():
        raise typer.BadParameter(f"artifact directory already exists: {target}")
    return target


def _colab_pending_artifact_dir(context: Context, role: str, version: int) -> Path:
    """Hidden holding area for a download that is not yet proven released."""
    parent = ensure_within(context.work_dir, Path(".pending_artifacts"))
    if parent.is_symlink():
        raise typer.BadParameter("pending artifact directory must not be a symlink")
    parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        parent.chmod(0o700)
    target = ensure_within(parent, f"{role}_colab_v{version}")
    if target.exists() or target.is_symlink():
        raise typer.BadParameter(f"pending artifact directory already exists: {target}")
    return target


def _commit_pending_colab_artifact(pending: Path, final: Path) -> Path:
    """Atomically publish a fully verified download only after proved VM release."""
    if pending.is_symlink() or not pending.is_dir():
        raise typer.BadParameter(f"pending Colab artifact is missing: {pending}")
    if final.exists() or final.is_symlink():
        raise typer.BadParameter(f"artifact directory already exists: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    pending.replace(final)
    return final


def _approved_upload_digests(state: RunState, uploads: list[tuple[Path, str]]) -> dict[Path, tuple[str, int]]:
    """Build ``{resolved path: (sha256, size)}`` from preflight-verified state records.

    Upload sources must match a hash that was recorded before this stage started; files
    mutated after preflight are rejected instead of being silently re-hashed and frozen.
    """
    approved: dict[Path, tuple[str, int]] = {}

    def add(path: str | Path, digest: Any, size: Any = None) -> None:
        if not isinstance(digest, str) or not is_sha256_hex(digest):
            return
        target = Path(path)
        if size is None:
            if not target.is_file() or target.is_symlink():
                return
            size = target.stat().st_size
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            return
        approved[target.resolve()] = (digest, size)

    artifacts = state.data.get("local_artifacts", {})
    if isinstance(artifacts, Mapping):
        for record in artifacts.values():
            if not isinstance(record, Mapping):
                continue
            root = Path(str(record.get("staging_dir") or ""))
            if not root.is_dir() or root.is_symlink():
                continue
            for entry in record.get("files") or []:
                if not isinstance(entry, Mapping):
                    continue
                relative = str(entry.get("path") or "")
                if relative:
                    add(ensure_within(root, relative), entry.get("sha256"), entry.get("size_bytes"))
            manifest_path = record.get("manifest_path")
            if isinstance(manifest_path, str):
                add(manifest_path, record.get("manifest_sha256"))

    outputs = state.data.get("outputs", {})
    if isinstance(outputs, Mapping):
        for record in outputs.values():
            if not isinstance(record, Mapping):
                continue
            output_dir = record.get("output_dir")
            if not isinstance(output_dir, str) or not output_dir:
                continue
            add(Path(output_dir) / "run_manifest.json", record.get("manifest_sha256"))
            for entry in record.get("files") or []:
                if not isinstance(entry, Mapping):
                    continue
                relative = str(entry.get("path") or "")
                if relative:
                    add(
                        ensure_within(Path(output_dir), relative),
                        entry.get("sha256"),
                        entry.get("size_bytes"),
                    )

    milestones = state.data.get("milestones", [])
    if isinstance(milestones, list):
        for entry in milestones:
            if not isinstance(entry, Mapping):
                continue
            output_dir = entry.get("output_dir")
            relative = entry.get("path")
            if isinstance(output_dir, str) and isinstance(relative, str) and relative:
                add(
                    ensure_within(Path(output_dir), relative),
                    entry.get("sha256"),
                    entry.get("size_bytes"),
                )

    chain = state.data.get("resume_chain")
    if isinstance(chain, Mapping):
        for key in ("local_resume_path", "checkpoint_path"):
            raw = chain.get(key)
            if isinstance(raw, str) and raw:
                add(
                    raw,
                    chain.get("resume_sha256") or chain.get("checkpoint_sha256"),
                    chain.get("checkpoint_size_bytes"),
                )
        output_dir = chain.get("output_dir")
        if isinstance(output_dir, str) and output_dir:
            add(Path(output_dir) / "run_manifest.json", chain.get("manifest_sha256"))

    approved_paths = {Path(source).resolve() for source, _remote in uploads}
    missing = sorted(str(path) for path in approved_paths if path not in approved)
    if missing:
        raise typer.BadParameter(
            "upload source was not preflight-approved by state.json: " + ", ".join(missing[:3])
        )
    return approved


def _verify_local_artifact(
    state: RunState,
    role: str,
    *,
    needed: list[str] | None = None,
) -> tuple[dict[str, Any], Path, dict[str, dict[str, Any]]]:
    """Re-hash a recorded local Colab staging tree before any billable GPU is allocated."""
    record = state.local_artifact(role)
    if record is None:
        raise typer.BadParameter(
            f"no verified local {role} staging artifact is recorded; run the matching "
            "prepare command with --backend colab first"
        )
    root = Path(str(record.get("staging_dir") or ""))
    if root.is_symlink() or not root.is_dir():
        raise typer.BadParameter(f"local {role} staging directory is missing: {root}")
    manifest = Path(str(record.get("manifest_path") or ""))
    manifest_sha = record.get("manifest_sha256")
    if manifest.is_symlink() or not manifest.is_file():
        raise typer.BadParameter(f"local {role} staging manifest is missing: {manifest}")
    if not isinstance(manifest_sha, str) or sha256_file(manifest) != manifest_sha:
        raise typer.BadParameter(f"local {role} staging manifest no longer matches state.json")
    entries = record.get("files")
    if not isinstance(entries, list) or not entries:
        raise typer.BadParameter(f"local {role} staging artifact has no verified files")
    verified: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise typer.BadParameter(f"local {role} staging file entries must be objects")
        name = str(entry.get("path") or "")
        if not name:
            raise typer.BadParameter(f"local {role} staging file entry has no path")
        if needed is not None and name not in needed:
            continue
        target = ensure_within(root, name)
        digest = entry.get("sha256")
        size = entry.get("size_bytes")
        if target.is_symlink() or not target.is_file():
            raise typer.BadParameter(f"local {role} staging file is missing: {name}")
        if (
            not isinstance(digest, str)
            or sha256_file(target) != digest
            or not isinstance(size, int)
            or target.stat().st_size != size
        ):
            raise typer.BadParameter(f"local {role} staging file changed: {name}")
        verified[name] = {"sha256": digest, "size_bytes": size}
    if needed is not None:
        missing = sorted(set(needed) - set(verified))
        if missing:
            raise typer.BadParameter(f"local {role} staging artifact is missing: {missing}")
    return record, root, verified


def _colab_pretrain_plan(
    context: Context,
    state: RunState,
    spec: dict[str, Any],
    uploads: list[tuple[Path, str]],
) -> tuple[dict[str, Any], dict[str, Any] | None, Path]:
    """Resolve the pretrain input (VM download or staged upload) and validate it locally."""
    from ddsp_auto_trainer import pretrain as pretrain_module

    settings = _colab_settings(context)
    source = getattr(settings, "pretrain_source", "download")
    record = state.local_artifact("pretrain")
    if record is None:
        raise typer.BadParameter(
            "no verified local pretrain staging artifact is recorded; run "
            "`ddsp-trainer prepare-pretrain --backend colab` first"
        )
    manifest = Path(str(record.get("manifest_path") or ""))
    compat = Path(str(record.get("staging_dir") or "")) / pretrain_module.COMPAT_REPORT_NAME
    needed = [compat.name] if source == "download" else None
    record, root, _verified = _verify_local_artifact(state, "pretrain", needed=needed)
    try:
        remote_common.validate_pretrain_staging_manifest(
            manifest,
            expected_pins=spec["pretrain_pins"],
            expected_ddsp_svc_commit=str(spec["ddsp_svc"]["commit"]),
        )
    except (remote_common.RemoteError, SecurityPolicyError, OSError) as exc:
        raise typer.BadParameter(f"pretrain staging manifest failed validation: {exc}") from None
    staged = load_json_strict(manifest, max_bytes=8 << 20)
    entries = staged.get("files") if isinstance(staged, dict) else None
    if not isinstance(entries, list) or not entries:
        raise typer.BadParameter("pretrain staging manifest is invalid")
    if source == "download":
        project_manifest = pretrain_module.load_pretrain_manifest(context.paths.pretrain_manifest)
        try:
            download = pretrain_module.build_colab_download_spec(
                project_manifest,
                base_model=context.config.pretrain.base_model,
                staging_manifest=staged,
                target_dir=pretrain_module.COLAB_PRETRAIN_TARGET_DIR,
            )
        except (pretrain_module.PretrainError, SecurityPolicyError) as exc:
            raise typer.BadParameter(f"cannot derive the Colab pretrain download spec: {exc}") from None
        target = str(download["target_dir"])
        uploads.extend(
            [
                (manifest, f"{target}/{manifest.name}"),
                (compat, f"{target}/{compat.name}"),
            ]
        )
        return {"path": target}, download, manifest
    target = _colab_input_dir(context, "pretrain")
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise typer.BadParameter("pretrain staging manifest entries must be objects")
        name = str(entry.get("name") or "")
        if not name:
            raise typer.BadParameter("pretrain staging manifest has an entry with no file name")
        source_file = ensure_within(root, name)
        if source_file.is_symlink() or not source_file.is_file():
            raise typer.BadParameter(f"staged pretrain file is missing: {name}")
        uploads.append((source_file, f"{target}/{name}"))
    uploads.append((manifest, f"{target}/{manifest.name}"))
    return {"path": target}, None, manifest


def _colab_data_plan(context: Context, state: RunState, uploads: list[tuple[Path, str]]) -> dict[str, Any]:
    record, root, _verified = _verify_local_artifact(state, "data")
    manifest = ensure_within(root, remote_common.DATASET_MANIFEST_NAME)
    archive = ensure_within(root, remote_common.DATASET_ARCHIVE_NAME)
    if manifest.is_symlink() or not manifest.is_file():
        raise typer.BadParameter("local data staging manifest is missing")
    if archive.is_symlink() or not archive.is_file():
        raise typer.BadParameter("local data staging archive is missing")
    if sha256_file(manifest) != record.get("manifest_sha256"):
        raise typer.BadParameter("local data staging manifest does not match state.json")
    remote = _colab_input_dir(context, "data")
    uploads.extend(
        [
            (archive, f"{remote}/{remote_common.DATASET_ARCHIVE_NAME}"),
            (manifest, f"{remote}/{remote_common.DATASET_MANIFEST_NAME}"),
        ]
    )
    return {
        "path": remote,
        "archive_sha256": sha256_file(archive),
        "manifest_sha256": sha256_file(manifest),
    }


def _colab_features_plan(
    context: Context, state: RunState, uploads: list[tuple[Path, str]]
) -> dict[str, Any]:
    _record, root, _verified = _verify_local_artifact(state, "features")
    required = ["features.tar", "preprocess_manifest.json", "pitch_aug_dict.json"]
    remote = _colab_input_dir(context, "features")
    for name in required:
        source = ensure_within(root, name)
        if source.is_symlink() or not source.is_file():
            raise typer.BadParameter(f"local features artifact is missing {name}")
        uploads.append((source, f"{remote}/{name}"))
    manifest = ensure_within(root, "preprocess_manifest.json")
    archive = ensure_within(root, "features.tar")
    return {
        "path": remote,
        "archive_sha256": sha256_file(archive),
        "manifest_sha256": sha256_file(manifest),
    }


def _colab_checkpoint_plan(
    context: Context, uploads: list[tuple[Path, str]], checkpoints: list[Path]
) -> dict[str, Any]:
    remote = _colab_input_dir(context, "checkpoint")
    pins: dict[str, str] = {}
    for checkpoint in checkpoints:
        source = Path(checkpoint)
        if source.is_symlink() or not source.is_file():
            raise typer.BadParameter(f"milestone checkpoint is not local: {source}")
        if source.name in pins:
            raise typer.BadParameter("checkpoint file names collide when staged flat")
        pins[source.name] = sha256_file(source)
        uploads.append((source, f"{remote}/{source.name}"))
    return {"path": remote, "files": pins}


def _colab_resume_checkpoint(context: Context, state: RunState) -> tuple[Path, Path, int, str, str]:
    chain = state.latest_resume()
    if chain is None:
        raise typer.BadParameter("there is no verified resume chain; run `train` first")
    backend = chain.get("source_backend", "kaggle")
    output_record = state.data.get("outputs", {}).get("train")
    fallback_output = (
        Path(str(output_record["output_dir"]))
        if isinstance(output_record, dict) and output_record.get("output_dir")
        else None
    )
    if backend == "colab":
        output_dir = Path(str(chain.get("output_dir") or "")) if chain.get("output_dir") else fallback_output
        expected = chain.get("resume_sha256")
    else:
        output_dir = fallback_output
        expected = chain.get("checkpoint_sha256")
    if output_dir is None:
        raise typer.BadParameter("the verified train output directory is not recorded")
    checkpoint = _resolve_chain_checkpoint(chain, output_dir)
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise typer.BadParameter(f"verified resume checkpoint is not local: {checkpoint}")
    if not isinstance(expected, str) or sha256_file(checkpoint) != expected:
        raise typer.BadParameter("resume_latest.pt no longer matches the recorded SHA-256")
    step = chain.get("global_step")
    if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
        raise typer.BadParameter("the resume chain has no valid positive global_step")
    run_manifest = output_dir / "run_manifest.json"
    if run_manifest.is_symlink() or not run_manifest.is_file():
        raise typer.BadParameter(f"the resume checkpoint has no run_manifest.json beside it: {output_dir}")
    manifest_sha256 = sha256_file(run_manifest)
    pinned_manifest = chain.get("manifest_sha256")
    if pinned_manifest is not None and pinned_manifest != manifest_sha256:
        raise typer.BadParameter("run_manifest.json no longer matches the resume chain SHA-256")
    if pinned_manifest is None and isinstance(output_record, dict):
        recorded_manifest = output_record.get("manifest_sha256")
        if recorded_manifest is not None and recorded_manifest != manifest_sha256:
            raise typer.BadParameter("run_manifest.json no longer matches the active train output")
    return checkpoint, run_manifest, step, expected, manifest_sha256


def _download_colab_output(
    client: ColabClient,
    state: RunState,
    *,
    session: str,
    role: str,
    run_version: int,
    remote_output: str,
    artifact: Path,
    exec_result: Mapping[str, Any],
    deadline: float | None,
    cleanup_deadline: float | None = None,
) -> VerifiedOutput:
    """Download the managed-session output tree into an exclusive temp dir, then verify."""
    artifact.parent.mkdir(parents=True, exist_ok=True)
    if artifact.exists():
        raise typer.BadParameter(f"artifact directory already exists: {artifact}")
    temp = Path(tempfile.mkdtemp(prefix=f".{artifact.name}.partial-", dir=artifact.parent))
    try:
        client.download_tree(
            session,
            remote_output,
            temp,
            deadline=deadline,
            cleanup_deadline=cleanup_deadline,
        )
        manifest = temp / remote_common.RUN_MANIFEST_NAME
        if manifest.is_symlink() or not manifest.is_file():
            raise typer.BadParameter("Colab output has no run_manifest.json")
        digest = sha256_file(manifest)
        claimed = exec_result.get("run_manifest_sha256")
        if not isinstance(claimed, str) or digest != claimed:
            raise typer.BadParameter("run_manifest.json does not match the exec receipt")
        verified = state.verify_outputs(
            role=role,
            kernel_ref=f"colab/{session}",
            kernel_version=run_version,
            output_dir=temp,
            record=False,
            strict_identity=True,
        )
        temp.replace(artifact)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return replace(verified, output_dir=str(artifact.resolve()))


def _snapshot_file(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> dict[str, Any]:
    """Copy one approved file into the private run snapshot as a read-only, re-hashed byte copy."""
    if source.is_symlink() or not source.is_file():
        raise typer.BadParameter(f"upload source is missing: {source}")
    digest = sha256_file(source)
    size = source.stat().st_size
    if expected_sha256 is not None and (
        digest != expected_sha256 or (expected_size is not None and size != expected_size)
    ):
        raise typer.BadParameter(
            f"upload source {source.name} changed after preflight approval "
            "(SHA-256/size no longer match state.json)"
        )
    if destination.exists():
        if destination.is_symlink() or not destination.is_file():
            raise typer.BadParameter(f"snapshot destination is not a regular file: {destination}")
        if sha256_file(destination) == digest and destination.stat().st_size == size:
            destination.chmod(0o400)
            return {"path": destination, "sha256": digest, "size_bytes": size}
        destination.chmod(0o600)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(0o400)
    if sha256_file(destination) != digest or destination.stat().st_size != size:
        raise typer.BadParameter(f"snapshot copy of {source.name} changed on disk")
    if expected_sha256 is not None and (
        digest != expected_sha256 or (expected_size is not None and size != expected_size)
    ):
        raise typer.BadParameter(f"snapshot copy of {source.name} does not match preflight approval")
    return {"path": destination, "sha256": digest, "size_bytes": size}


def _snapshot_uploads(
    uploads: list[tuple[Path, str]],
    root: Path,
    approved: Mapping[Path, tuple[str, int]],
) -> list[tuple[Path, str, str]]:
    """Freeze every preflight-approved upload into a private snapshot before allocating a GPU."""
    snapshot_root = _fresh_dir(root)
    snapshots: list[tuple[Path, str, str]] = []
    for index, (source, remote) in enumerate(uploads):
        source = Path(source)
        resolved = source.resolve()
        if resolved not in approved:
            raise typer.BadParameter(f"upload source was not preflight-approved: {source}")
        digest, size = approved[resolved]
        info = _snapshot_file(
            source,
            snapshot_root / f"{index:04d}_{source.name}",
            expected_sha256=digest,
            expected_size=size,
        )
        snapshots.append((info["path"], remote, info["sha256"]))
    return snapshots


def _snapshot_code(built: Mapping[str, Any], root: Path) -> tuple[Path, str]:
    """Freeze the compiled entry point; only this exact snapshot may be executed."""
    code_path = built.get("code_path")
    code_sha256 = built.get("code_sha256")
    if not isinstance(code_path, (str, Path)) or not isinstance(code_sha256, str):
        raise typer.BadParameter("Colab bundle has no compiled entry point")
    info = _snapshot_file(Path(code_path), root / f"colab_entry_{code_sha256[:12]}.py")
    if info["sha256"] != code_sha256:
        raise typer.BadParameter("compiled Colab entry changed while snapshotting")
    return info["path"], code_sha256


def _ledger_endpoint(value: Any) -> str | None:
    """Only a real, verified owned endpoint may enter the ledger ``endpoint`` field.

    Reconcile reports an unnamed assignment as ``<unidentified ...>`` so it can block
    retry/fallback, but that sentinel is not a release identity: it belongs in
    ``unresolved_reason`` and must never be recorded as a stoppable endpoint.
    """
    if isinstance(value, str):
        candidate = value.strip()
        if candidate and not candidate.startswith("<"):
            return candidate
    return None


def _run_colab_stage(
    context: Context,
    state: RunState,
    *,
    role: str,
    session: str,
    run_version: int,
    spec: dict[str, Any],
    download_spec: dict[str, Any] | None,
    pretrain_manifest_path: Path | None,
    uploads: list[tuple[Path, str]],
    planned_wall_minutes: float,
    publish: Callable[[RunState, VerifiedOutput, Path, ColabAllocation, Any], None],
    prepare: Callable[[VerifiedOutput, Path, ColabAllocation], Any] | None = None,
) -> VerifiedOutput:
    """Allocate a Colab GPU only after local validation, sync frozen inputs, verify, then publish.

    The two-phase protocol is enforced here: a pending CU reservation is persisted *before*
    ``managed_session`` may allocate, inputs and the compiled entry are snapshotted, and the
    active output/milestones/resume chain are published only after the VM release is proven.
    Any failure before publication settles the reservation conservatively instead.
    """
    settings = _colab_settings(context)
    if settings is None:
        raise typer.BadParameter("backend 'colab' requires a colab: section (with cu_budget)")
    budget = settings.cu_budget
    client = _colab_client(context)
    run_root = context.work_dir / "colab" / role / f"colab_v{run_version}"
    bundle = _fresh_dir(run_root)
    built = build_colab_bundle(
        bundle,
        spec=spec,
        pretrain_download_spec=download_spec,
        pretrain_manifest_path=pretrain_manifest_path,
        entry_version=__version__,
    )
    snapshot_root = _fresh_dir(context.work_dir / "colab" / role / f"colab_v{run_version}_snapshot")
    snapshot_root.chmod(0o700)
    approved = _approved_upload_digests(state, uploads)
    snapshots = _snapshot_uploads(uploads, snapshot_root / "inputs", approved)
    code_snapshot, code_digest = _snapshot_code(built, snapshot_root)
    final_artifact = _colab_artifact_dir(context, role, run_version)
    artifact = _colab_pending_artifact_dir(context, role, run_version)
    typer.echo(
        f"colab {role} v{run_version}: session {session}, run cap {budget.max_run_cu:.2f} CU, "
        f"project spent {state.total_colab_cu_spent():.2f}/{budget.max_project_cu:.2f} CU"
    )
    if planned_wall_minutes < COLAB_MIN_WALL_MINUTES:
        raise typer.BadParameter(
            f"planned Colab wall time {planned_wall_minutes:.1f} min is below the "
            f"{COLAB_MIN_WALL_MINUTES:.1f} min minimum; refusing to reserve or allocate a VM"
        )
    if spec.get("mode") == "train":
        # Bootstrap + artifact retrieval are fixed costs; a plan that cannot buy at least
        # one minute of optimizer work is refused before any VM is reserved.
        _colab_training_runner_wall_minutes(planned_wall_minutes, planned_wall_minutes)
    project_spent_before = state.total_colab_cu_spent()
    usage = client.usage()
    reservation = state.reserve_colab_run(
        role=role,
        session=session,
        gpu_priority=settings.gpu_priority,
        reserved_cu=budget.max_run_cu,
        balance_before=usage.balance_cu,
        max_project_cu=budget.max_project_cu,
    )
    # Recompute spend inside the reservation lock; never feed a stale pre-lock number into
    # the post-allocation budget calculation.
    reservation_entry = state.colab_reservation(reservation)
    project_spent_before = float(reservation_entry.get("project_spent_before", project_spent_before))
    reserved_balance = reservation_entry.get("balance_before")
    balance_before = (
        float(reserved_balance) if isinstance(reserved_balance, (int, float)) else usage.balance_cu
    )
    managed: ManagedRun | None = None
    prepared: Any = None
    settled = False
    started = time.monotonic()
    try:
        with client.managed_session(
            session,
            gpu_priority=settings.gpu_priority,
            high_mem=settings.high_mem,
            max_alloc_retries=budget.max_alloc_retries,
            budget=budget,
            project_spent_cu=project_spent_before,
            balance_before=balance_before,
            planned_wall_minutes=planned_wall_minutes,
            on_endpoint=lambda endpoint: state.record_colab_endpoint(reservation, endpoint),
        ) as run:
            managed = run
            allocation = run.allocation
            if allocation is None:
                raise typer.BadParameter("Colab allocation did not complete")
            typer.echo(f"allocated {allocation.gpu}; warming up Colab kernel ...")
            warmup = getattr(client, "warmup_kernel", None)
            if warmup is not None:
                warmup(session, deadline=run.deadline)
            typer.echo("uploading frozen input snapshot ...")
            for snapshot_path, remote_path, digest in snapshots:
                if sha256_file(snapshot_path) != digest:
                    raise typer.BadParameter(f"snapshot upload changed before sending: {snapshot_path.name}")
                client.upload_file(session, snapshot_path, remote_path, deadline=run.deadline)
            if spec.get("mode") == "train":
                # Recompute after uploads: only the *remaining* work window may be spent training,
                # and the rebuilt entry point is snapshotted before it can be executed.
                effective = getattr(run, "effective_training_wall_minutes", lambda: None)()
                if effective is None:
                    effective = allocation.effective_max_wall_minutes
                if effective is None:
                    raise typer.BadParameter(
                        "Colab allocation did not expose a remaining training wall window"
                    )
                runner_wall = _colab_training_runner_wall_minutes(planned_wall_minutes, float(effective))
                spec["train"]["max_wall_minutes"] = runner_wall
                built = build_colab_bundle(
                    bundle,
                    spec=spec,
                    pretrain_download_spec=download_spec,
                    pretrain_manifest_path=pretrain_manifest_path,
                    entry_version=__version__,
                )
                code_snapshot, code_digest = _snapshot_code(built, snapshot_root)
            if sha256_file(code_snapshot) != code_digest:
                raise typer.BadParameter("compiled entry snapshot changed before execution")
            log_path = context.work_dir / "logs" / f"{role}_colab_v{run_version}.log"
            exec_result = client.exec_script(
                session,
                code_snapshot,
                idle_timeout_seconds=settings.exec_idle_timeout_seconds,
                log_path=log_path,
                result_remote_path=built["result_remote_path"],
                expected_code_sha256=code_digest,
                deadline=run.deadline,
            )
            verified = _download_colab_output(
                client,
                state,
                session=session,
                role=role,
                run_version=run_version,
                remote_output=str(spec["paths"]["output_dir"]),
                artifact=artifact,
                exec_result=exec_result,
                deadline=run.deadline,
                cleanup_deadline=getattr(run, "cleanup_deadline", None),
            )
            cleanup_deadline = getattr(run, "cleanup_deadline", None)
            export_deadline: float | None = None
            if cleanup_deadline is not None:
                export_budget = min(20.0, max(0.0, cleanup_deadline - time.monotonic() - 45.0))
                if export_budget >= 5.0:
                    export_deadline = time.monotonic() + export_budget
            if cleanup_deadline is not None and export_deadline is None:
                typer.echo(
                    "warning: skipping session log export to preserve the Colab stop/verify window",
                    err=True,
                )
            else:
                try:
                    client.export_logs(
                        session,
                        context.work_dir / "logs" / f"{role}_colab_v{run_version}_session.txt",
                        deadline=export_deadline,
                    )
                except ColabError as exc:
                    typer.echo(f"warning: could not export session logs: {exc}", err=True)
            if prepare is not None:
                prepared = prepare(verified, artifact, allocation)
        if (
            managed is None
            or managed.released is not True
            or managed.balance_after is None
            or managed.allocation is None
        ):
            raise ColabError("managed session did not prove release before publication")
        allocation = managed.allocation
        # One transaction: settle the verified release *first*. Artifact promotion and
        # publication are allowed only when the ledger still records a settled, released
        # reservation for the endpoint this run actually recorded (settlement itself fails
        # closed on a conflicting release endpoint). Settlement is marked complete only
        # after the transaction's state.save() succeeds.
        settlement_ok = False
        try:
            with state.transaction():
                settled_entry = state.settle_colab_run(
                    reservation,
                    gpu=allocation.gpu,
                    endpoint=managed.endpoint or allocation.endpoint,
                    duration_sec=time.monotonic() - started,
                    balance_after=managed.balance_after,
                    cu_spent=managed.cu_spent if managed.cu_spent is not None else 0.0,
                    rate_per_hr=allocation.actual_rate_cu_per_hr,
                    released=True,
                    ok=True,
                )
                settlement_ok = (
                    settled_entry.get("status") == "settled" and settled_entry.get("released") is True
                )
                if settlement_ok:
                    # Only now, after settlement proved the recorded endpoint released,
                    # publish the hidden download atomically.
                    final_artifact = _commit_pending_colab_artifact(artifact, final_artifact)
                    verified = replace(verified, output_dir=str(final_artifact.resolve()))
                    publish(state, verified, final_artifact, allocation, prepared)
        except BaseException:
            # Detect promotion from the filesystem, not a flag: an interrupt that lands
            # immediately after the atomic rename (before any flag could be set) must
            # still be reconciled against the persisted ledger.
            if final_artifact.exists() and not artifact.exists():
                reloaded_status: Any = None
                reload_ok = False
                try:
                    with state_lock(state.path):
                        persisted = _load_state(context)
                    reloaded_status = persisted.colab_reservation(reservation).get("status")
                    reload_ok = True
                except Exception:
                    # If the locked reload fails we cannot prove the commit did not reach
                    # disk, so the published directory must stay put: a committed registry
                    # entry may already point at it.
                    reload_ok = False
                if reload_ok and reloaded_status == "pending":
                    # Commit did not reach disk: roll the promotion back so nothing is
                    # left published, and let the outer handler retry settlement.
                    with contextlib.suppress(OSError):
                        final_artifact.replace(artifact)
                elif reloaded_status in {"settled", "unresolved"}:
                    # The atomic state.json replace already committed; keep the
                    # published artifact consistent with the persisted ledger.
                    settled = True
            raise
        settled = True
        if not settlement_ok:
            raise ColabError(
                "settlement did not confirm release for the recorded endpoint; refusing to publish artifacts"
            )
        return verified
    except BaseException as exc:
        if not settled:
            allocation = managed.allocation if managed is not None else None
            released = bool(managed.released) if managed is not None else False
            receipt = None
            if managed is None:
                candidate = getattr(exc, "colab_release_receipt", None)
                if isinstance(candidate, dict) and candidate.get("released") is True:
                    receipt = candidate
            if receipt is not None:
                # A pre-yield allocation/setup failure may still have stopped the VM and
                # verified the post-stop balance; settle that proof instead of charging an
                # unresolved reservation.
                released = True
                gpu = str(receipt.get("gpu") or settings.gpu_priority[0])
                endpoint = receipt.get("endpoint")
                balance_after = receipt.get("balance_after")
                cu_spent = float(receipt.get("cu_spent") or 0.0)
                rate_per_hr = float(receipt.get("rate_per_hr") or 0.0)
            else:
                gpu = allocation.gpu if allocation is not None else str(settings.gpu_priority[0])
                if managed is not None:
                    endpoint = getattr(managed, "unresolved_endpoint", None) or getattr(
                        managed, "endpoint", None
                    )
                else:
                    # `unresolved_endpoint` is always our owned VM. A foreign endpoint is
                    # diagnostic only and must never be persisted as this reservation's VM.
                    endpoint = getattr(exc, "unresolved_endpoint", None)
                    if endpoint is None:
                        endpoint = reservation_entry.get("endpoint")
                balance_after = managed.balance_after if managed is not None else None
                cu_spent = (managed.cu_spent or 0.0) if managed is not None else 0.0
                rate_per_hr = allocation.actual_rate_cu_per_hr if allocation is not None else 0.0
            raw_endpoint = endpoint
            endpoint = _ledger_endpoint(endpoint)
            # The sentinel identity is the only record that an owned VM may still be
            # billing; reserve space for it *first* so a 500-character exception message
            # can never truncate it out of the 240-character reason.
            diagnostics: list[str] = []
            if isinstance(raw_endpoint, str) and raw_endpoint.strip() and endpoint is None:
                diagnostics.append(f"[unresolved owned identity: {raw_endpoint}]")
            foreign_endpoint = getattr(exc, "foreign_endpoint", None)
            if not isinstance(foreign_endpoint, str) or not foreign_endpoint.strip():
                foreign_endpoint = None
            if foreign_endpoint:
                diagnostics.append(f"[foreign endpoint not adopted: {foreign_endpoint}]")
            detail = f"{type(exc).__name__}: {exc}"
            prefix = " ".join(diagnostics)
            if prefix:
                budget = max(0, 240 - len(prefix) - 1)
                unsettled_reason = f"{prefix} {detail[:budget]}" if budget else prefix[:240]
            else:
                unsettled_reason = detail[:240]
            try:
                state.settle_colab_run(
                    reservation,
                    gpu=gpu,
                    endpoint=endpoint,
                    duration_sec=time.monotonic() - started,
                    balance_after=balance_after,
                    cu_spent=cu_spent,
                    rate_per_hr=rate_per_hr,
                    released=released,
                    ok=False,
                    unresolved_reason=unsettled_reason,
                    foreign_endpoint=foreign_endpoint,
                )
            except StateError as settle_error:
                typer.echo(
                    f"warning: could not settle Colab reservation {reservation}: {settle_error}",
                    err=True,
                )
        raise


def _prepare_colab_preprocess(
    verified: VerifiedOutput, artifact: Path, _allocation: ColabAllocation
) -> dict[str, Any]:
    """Validate every consumed preprocess sidecar is a manifest member (before release)."""
    for name in ("features.tar", "preprocess_manifest.json", "pitch_aug_dict.json"):
        _require_verified_file(verified, artifact, name)
    manifest = load_json_strict(artifact / "preprocess_manifest.json", max_bytes=64 << 20)
    if not isinstance(manifest, dict):
        raise typer.BadParameter("preprocess_manifest.json must be a JSON object")
    content_sha = manifest.get("content_sha256")
    return {"content_sha256": content_sha if isinstance(content_sha, str) else None}


def _publish_colab_preprocess(
    context: Context,
    state: RunState,
    verified: VerifiedOutput,
    artifact: Path,
    prepared: Any,
) -> None:
    """Publish the verified preprocess output and its locally reused feature staging."""
    match = re.fullmatch(r"colab_v(\d+)", artifact.name)
    if not match:
        raise typer.BadParameter(f"cannot determine the Colab feature version from {artifact.name!r}")
    state.record_verified_output(verified)
    feature_root = _staging_root(context, "colab") / "features"
    feature_root.mkdir(parents=True, exist_ok=True)
    staging = ensure_within(feature_root, f"v{int(match.group(1))}")
    if staging.exists():
        raise typer.BadParameter(f"feature staging version already exists: {staging}")
    staging.mkdir()
    files: dict[str, dict[str, Any]] = {}
    for name in ("features.tar", "preprocess_manifest.json", "pitch_aug_dict.json"):
        source = _require_verified_file(verified, artifact, name)
        destination = staging / name
        shutil.copyfile(source, destination)
        files[name] = {"sha256": sha256_file(destination), "size_bytes": destination.stat().st_size}
    state.record_local_artifact(
        "features",
        staging_dir=staging,
        manifest_path=staging / "preprocess_manifest.json",
        manifest_sha256=files["preprocess_manifest.json"]["sha256"],
        files=files,
        content_sha256=prepared.get("content_sha256") if isinstance(prepared, Mapping) else None,
    )
    typer.echo(f"features staged locally at {staging}; training can now reuse them")


def _prepare_colab_train_outputs(
    state: RunState,
    verified: VerifiedOutput,
    artifact: Path,
    allocation: ColabAllocation,
    *,
    expected_base_state_dict_sha256: str | None,
) -> dict[str, Any]:
    """Validate the training summary/checkpoints and compute the strict monotonic decision."""
    summary = _read_training_summary(verified, artifact)
    if summary.get("base_model_verified") is not True:
        raise typer.BadParameter("training summary does not attest base_model_verified: true")
    base_digest = summary.get("base_state_dict_sha256")
    if not isinstance(expected_base_state_dict_sha256, str) or base_digest != expected_base_state_dict_sha256:
        raise typer.BadParameter(
            "training summary base_state_dict_sha256 does not match the pinned base model"
        )
    step = summary.get("global_step")
    if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
        raise typer.BadParameter("training summary has no positive global_step")
    completed_steps = summary.get("completed_steps")
    if not isinstance(completed_steps, int) or isinstance(completed_steps, bool) or completed_steps < 0:
        raise typer.BadParameter("training summary has no valid completed_steps")
    initialized_from = summary.get("initialized_from")
    if initialized_from not in {"pretrain", "resume"}:
        raise typer.BadParameter("training summary has no valid initialized_from lineage")
    if completed_steps <= 0:
        raise typer.BadParameter(
            "training run completed zero optimizer updates; refusing to publish a no-op checkpoint"
        )
    if initialized_from == "resume":
        previous_completed = _previous_train_completed_steps(state, exclude=artifact)
        if previous_completed is None:
            raise typer.BadParameter(
                "cannot verify the resumed training round advanced: the previous round does not "
                "expose completed_steps"
            )
        if completed_steps <= previous_completed:
            raise typer.BadParameter(
                f"training completed_steps {completed_steps} did not strictly increase over the "
                f"previous round's {previous_completed}; refusing to publish a no-op checkpoint"
            )
    if verified.global_step is not None and verified.global_step != step:
        raise typer.BadParameter("training summary and run manifest disagree on global_step")
    checkpoint = _require_verified_file(verified, artifact, "resume_latest.pt")
    entry = verified.file("resume_latest.pt")
    resume_sha = sha256_file(checkpoint)
    if entry.sha256 != resume_sha:
        raise typer.BadParameter("resume_latest.pt does not match the verified run manifest")
    chain = state.latest_resume()
    active = state.data.get("outputs", {}).get("train")
    reference_steps = [
        int(source.get("global_step") or 0) for source in (chain, active) if isinstance(source, Mapping)
    ]
    newer = step > max(reference_steps, default=-1)
    return {
        "step": step,
        "completed_steps": completed_steps,
        "initialized_from": initialized_from,
        "resume_sha256": resume_sha,
        "base_state_dict_sha256": base_digest,
        "gpu_tier": str(summary.get("gpu_tier") or allocation.gpu),
        "newer": newer,
    }


def _publish_colab_train_outputs(
    state: RunState,
    verified: VerifiedOutput,
    artifact: Path,
    allocation: ColabAllocation,
    prepared: Any,
) -> None:
    """Record the verified training output and atomically advance the resume chain if newer."""
    if not isinstance(prepared, Mapping):
        raise typer.BadParameter("training publication data is missing")
    # The transaction reloaded state.json under the lock. Recompute the pointer decision
    # from *fresh* data so outputs.train and resume_chain can never diverge.
    step = int(prepared["step"])
    completed_steps = prepared.get("completed_steps")
    if not isinstance(completed_steps, int) or isinstance(completed_steps, bool) or completed_steps < 0:
        raise typer.BadParameter("training publication is missing a valid completed_steps")
    initialized_from = prepared.get("initialized_from")
    if initialized_from not in {"pretrain", "resume"}:
        raise typer.BadParameter("training publication is missing a valid initialized_from lineage")
    chain = state.latest_resume()
    active = state.data.get("outputs", {}).get("train")
    reference_steps = [
        int(source.get("global_step") or 0)
        for source in (chain, active)
        if isinstance(source, Mapping) and isinstance(source.get("global_step"), int)
    ]
    if step <= max(reference_steps, default=-1):
        if not isinstance(active, dict):
            raise typer.BadParameter(
                "state.json has a resume chain but no active train output; refusing to publish "
                "an equal/older training round into an inconsistent registry"
            )
        state.record_verified_output(verified, record_active=False)
        milestones = state.record_milestones(verified)
        if milestones:
            typer.echo(f"recorded {len(milestones)} milestone checkpoints")
        typer.echo(
            "training output is not newer than the active resume chain; neither pointer was moved",
            err=True,
        )
        return
    # Strict under-lock progress gate: both pointers move together only when this round
    # performed optimizer updates and, when resuming, strictly exceeds the CURRENT pinned
    # baseline. A mutable training_summary.json on disk is never trusted for the baseline.
    if completed_steps <= 0:
        raise typer.BadParameter(
            "training run completed zero optimizer updates; refusing to publish a no-op checkpoint"
        )
    if initialized_from == "resume":
        baseline = _previous_train_completed_steps(state)
        if baseline is None:
            raise typer.BadParameter(
                "cannot verify the resumed training round advanced: the pinned previous round "
                "does not expose completed_steps"
            )
        if completed_steps <= baseline:
            raise typer.BadParameter(
                f"training completed_steps {completed_steps} did not strictly increase over the "
                f"pinned previous round's {baseline}; refusing to publish a no-op checkpoint"
            )
    state.record_verified_output(verified, completed_steps=completed_steps)
    milestones = state.record_milestones(verified)
    if milestones:
        typer.echo(f"recorded {len(milestones)} milestone checkpoints")
    state.advance_resume_chain(
        verified,
        source_backend="colab",
        local_resume_path=artifact / "resume_latest.pt",
        resume_sha256=str(prepared["resume_sha256"]),
        global_step=step,
        output_dir=artifact,
        base_state_dict_sha256=str(prepared["base_state_dict_sha256"]),
        gpu_tier=str(prepared["gpu_tier"]),
        session=allocation.session,
        completed_steps=completed_steps,
    )
    typer.echo("resume chain advanced after local checkpoint SHA-256 verification")


def _smoke_receipt_status(state: RunState) -> str:
    record = state.data.get("outputs", {}).get("smoke")
    if not isinstance(record, dict) or record.get("kind") != "smoke":
        return "missing (run smoke-test)"
    entries = record.get("files")
    output_dir = record.get("output_dir")
    if not isinstance(entries, list) or not isinstance(output_dir, str):
        return "invalid registry entry"
    entry = next(
        (item for item in entries if isinstance(item, dict) and item.get("path") == "smoke_report.json"),
        None,
    )
    if entry is None:
        return "invalid (no smoke_report.json)"
    report = Path(output_dir) / "smoke_report.json"
    if not report.is_file() or sha256_file(report) != entry.get("sha256"):
        return "tampered (re-run smoke-test)"
    try:
        payload = load_json_strict(report, max_bytes=8 << 20)
    except SecurityPolicyError:
        return "invalid smoke report"
    return "verified ok" if isinstance(payload, dict) and payload.get("ok") is True else "failed (ok=false)"


def _current_pretrain_manifest_sha256(context: Context, state: RunState, backend: str) -> str:
    """SHA-256 of the staged pretrain manifest that the active backend would consume."""
    from ddsp_auto_trainer import pretrain

    try:
        staged = _staging_root(context, backend) / "pretrain" / pretrain.STAGING_MANIFEST_NAME
    except typer.BadParameter:
        staged = None
    if staged is not None and staged.is_file() and not staged.is_symlink():
        return sha256_file(staged)
    record = state.local_artifact("pretrain")
    digest = record.get("manifest_sha256") if isinstance(record, dict) else None
    if isinstance(digest, str):
        return digest
    raise typer.BadParameter(
        "no staged pretrain manifest is available; run `ddsp-trainer prepare-pretrain` first"
    )


def _require_smoke_receipt(context: Context, state: RunState, *, backend: str | None = None) -> None:
    """Fail closed unless the registered smoke receipt matches this backend/project/pretrain."""
    selected = backend if backend is not None else getattr(context.config, "backend", "kaggle")
    if selected not in COLAB_BACKENDS:
        raise typer.BadParameter("--backend must be 'colab' or 'kaggle'")
    record = state.data.get("outputs", {}).get("smoke")
    if not isinstance(record, dict) or record.get("kind") != "smoke":
        raise typer.BadParameter(
            "no SHA-256 verified smoke output is recorded; run `ddsp-trainer smoke-test` first"
        )
    receipt_backend = record.get("backend")
    if receipt_backend is None:
        raise typer.BadParameter(
            "the registered smoke receipt is not bound to a backend; re-run `smoke-test`"
        )
    if receipt_backend != selected:
        raise typer.BadParameter(
            f"the registered smoke receipt was produced by backend {receipt_backend!r}, "
            f"not {selected!r}; run `smoke-test --backend {selected}` first"
        )
    fingerprint = record.get("config_fingerprint")
    if not isinstance(fingerprint, str) or fingerprint != state.data.get("config_fingerprint"):
        raise typer.BadParameter("the registered smoke receipt belongs to a different configuration")
    pretrain_sha = record.get("pretrain_manifest_sha256")
    current_pretrain = _current_pretrain_manifest_sha256(context, state, selected)
    if not isinstance(pretrain_sha, str) or pretrain_sha != current_pretrain:
        raise typer.BadParameter(
            "the registered smoke receipt was produced with different pretrain assets; "
            f"re-run `smoke-test --backend {selected}`"
        )
    output_dir = record.get("output_dir")
    if not isinstance(output_dir, str) or not output_dir:
        raise typer.BadParameter("the registered smoke output has no directory")
    entries = record.get("files")
    if not isinstance(entries, list):
        raise typer.BadParameter("the registered smoke output has no verified file list")
    entry = next(
        (item for item in entries if isinstance(item, dict) and item.get("path") == "smoke_report.json"),
        None,
    )
    if entry is None:
        raise typer.BadParameter("the verified smoke output does not include smoke_report.json")
    target = ensure_within(Path(output_dir), "smoke_report.json")
    if not target.is_file():
        raise typer.BadParameter(f"verified smoke report is missing: {target}")
    if sha256_file(target) != entry.get("sha256"):
        raise typer.BadParameter("smoke_report.json no longer matches the registered SHA-256")
    report = load_json_strict(target, max_bytes=8 << 20)
    if not isinstance(report, dict) or report.get("ok") is not True:
        raise typer.BadParameter("smoke receipt does not attest success (ok != true)")


def _finish_smoke(
    context: Context,
    state: RunState,
    verified: VerifiedOutput,
    artifact: Path,
    *,
    backend: str,
    pretrain_manifest_sha256: str | None = None,
) -> None:
    """Record a smoke output together with the exact backend/pretrain/config it proved."""
    _require_verified_file(verified, artifact, "smoke_report.json")
    report = load_json_strict(artifact / "smoke_report.json", max_bytes=8 << 20)
    if not isinstance(report, dict) or report.get("ok") is not True:
        raise typer.BadParameter("smoke report does not attest success (ok != true)")
    bound_pretrain = pretrain_manifest_sha256 or _current_pretrain_manifest_sha256(context, state, backend)
    state.record_verified_output(
        verified,
        receipt_context={
            "backend": backend,
            "pretrain_manifest_sha256": bound_pretrain,
            "config_fingerprint": context.config.fingerprint(),
        },
    )


def _feature_provenance_manifest(context: Context, state: RunState, *, backend: str) -> Path | None:
    """Locate the preprocess manifest that describes the feature artifact for one backend."""
    if backend == "kaggle":
        # Never fall back to an active Colab preprocess output here: the Kaggle trainer
        # mounts the exact bytes staged/uploaded as its pinned features dataset version.
        record = state.data.get("datasets", {}).get("features")
        if not isinstance(record, dict):
            return None
        pinned = record.get("manifest_sha256")
        if not isinstance(pinned, str) or not is_sha256_hex(pinned):
            raise typer.BadParameter(
                "the Kaggle features dataset has no pinned preprocess_manifest.json digest; "
                "re-run `preprocess --push`"
            )
        candidate = _staging_file(context, "features", "preprocess_manifest.json", backend="kaggle")
        if not candidate.is_file() or candidate.is_symlink():
            return None
        if sha256_file(candidate) != pinned:
            raise typer.BadParameter(
                "staged Kaggle preprocess_manifest.json does not match the pinned features "
                "dataset digest; re-run `preprocess --push`"
            )
        return candidate
    record = state.local_artifact("features")
    if isinstance(record, dict) and isinstance(record.get("manifest_path"), str):
        candidate = Path(record["manifest_path"])
        if candidate.is_file():
            return candidate
    return None


def _verify_feature_provenance(context: Context, state: RunState, *, backend: str) -> None:
    """Refuse to train on features built from a different dataset/pretrain snapshot."""
    from ddsp_auto_trainer import pretrain

    manifest_path = _feature_provenance_manifest(context, state, backend=backend)
    if manifest_path is None:
        raise typer.BadParameter(
            "no verified preprocess manifest is available; run `preprocess` before training"
        )
    manifest = load_json_strict(manifest_path, max_bytes=64 << 20)
    if not isinstance(manifest, dict):
        raise typer.BadParameter("preprocess manifest must be a JSON object")
    data_manifest = _staging_file(context, "data", remote_common.DATASET_MANIFEST_NAME, backend=backend)
    pretrain_manifest = ensure_within(
        _staging_root(context, backend) / "pretrain", pretrain.STAGING_MANIFEST_NAME
    )
    if pretrain_manifest.is_symlink() or not pretrain_manifest.is_file():
        raise typer.BadParameter(f"staged pretrain manifest is missing: {pretrain_manifest}")
    expected = {
        "source_dataset_manifest_sha256": sha256_file(data_manifest),
        "pretrain_manifest_sha256": sha256_file(pretrain_manifest),
    }
    for field, digest in expected.items():
        recorded = manifest.get(field)
        if not isinstance(recorded, str) or len(recorded) != 64:
            raise typer.BadParameter(
                f"preprocess manifest has no {field}; re-run `preprocess` from the current inputs"
            )
        if recorded != digest:
            raise typer.BadParameter(
                f"cached features were built from different inputs ({field}); re-run `preprocess`"
            )


def _require_verified_file(verified: VerifiedOutput, artifact: Path, name: str) -> Path:
    """Return a consumed sidecar only if it is an explicit member of the verified manifest."""
    entry = verified.file(name)
    target = ensure_within(artifact, entry.path)
    if target.is_symlink() or not target.is_file():
        raise typer.BadParameter(f"verified output is missing {name}")
    if sha256_file(target) != entry.sha256 or target.stat().st_size != entry.size_bytes:
        raise typer.BadParameter(f"verified output {name} changed after manifest verification")
    return target


def _resolve_chain_checkpoint(chain: Mapping[str, Any], output_dir: str | Path | None = None) -> Path:
    """Resolve the local verified resume checkpoint for either backend's chain."""
    raw = chain.get("local_resume_path") or chain.get("checkpoint_path")
    if not isinstance(raw, str) or not raw:
        raise typer.BadParameter("the resume chain has no verified local checkpoint path")
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    if output_dir is None:
        raise typer.BadParameter("the resume chain checkpoint path is relative and has no output directory")
    return ensure_within(Path(output_dir), raw)


def _colab_planned_wall_minutes(planned: float, timeout_seconds: int | None) -> float:
    """Cap the pre-allocation wall plan by an explicit ``--timeout-seconds`` override."""
    if timeout_seconds is None:
        return planned
    if timeout_seconds < 60:
        raise typer.BadParameter("--timeout-seconds must be at least 60 seconds")
    return min(planned, timeout_seconds / 60.0)


def _colab_training_runner_wall_minutes(planned_wall_minutes: float, available_minutes: float) -> float:
    """Admit a training run only if it leaves real optimizer work after fixed overheads.

    The remote bootstrap (dependency/pretrain/materialization setup) happens before the
    runner starts, and the artifact tree still has to be downloaded after ``colab exec``.
    Both are carved out here; the returned wall is what the rebuilt remote spec receives,
    so training stops in time for the verified download and endpoint release.
    """
    retrieval_reserve = min(5.0, max(1.0, available_minutes * 0.15))
    runner_wall = min(float(planned_wall_minutes), float(available_minutes) - retrieval_reserve)
    remaining = scaled_training_wall_seconds(
        runner_wall, elapsed_seconds=COLAB_TRAINING_BOOTSTRAP_MINUTES * 60.0
    )
    if runner_wall <= 0.0 or remaining < 60.0:
        raise typer.BadParameter(
            f"Colab wall time leaves {max(0.0, remaining):.0f}s of training after the "
            f"{COLAB_TRAINING_BOOTSTRAP_MINUTES:.1f} min bootstrap allowance and a "
            f"{retrieval_reserve:.1f} min artifact-retrieval reserve; refusing to execute training"
        )
    return float(runner_wall)


# ---------------------------------------------------------------------------
# Configuration / local preparation
# ---------------------------------------------------------------------------


@app.command("validate-config")
def validate_config(
    config: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="configs/projects/<voice>.yaml"),
    ],
) -> None:
    """Strictly validate a project config (privacy, audio contract, DDSP-SVC lock, paths)."""
    context = _load_context(config)
    from ddsp_auto_trainer import pretrain

    try:
        manifest = pretrain.load_pretrain_manifest(context.paths.pretrain_manifest)
        pretrain.check_project_against_manifest(context.config, manifest)
    except (pretrain.PretrainError, ConfigError, OSError) as exc:
        typer.echo(f"invalid project config {context.config_path.name}: {exc}", err=True)
        raise typer.Exit(code=2) from None
    typer.echo(
        f"OK {context.config.project.name}: "
        f"work_dir={context.paths.work_dir.relative_to(context.repo_root).as_posix()} "
        f"base_model={context.config.pretrain.base_model}"
    )
    typer.echo(f"   fingerprint={context.config.fingerprint()}")


@app.command("quota")
def quota(
    config: Annotated[
        Path | None,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="project config (required for Colab)"
        ),
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend, else kaggle)."),
    ] = None,
) -> None:
    """Show the live Colab CU balance/burn rate or the Kaggle GPU quota."""
    if config is None and backend is None:
        info: QuotaInfo = KaggleClient().get_quota()
        typer.echo(
            f"GPU used: {info.gpu_used_hours}h, remaining: {info.gpu_remaining_hours}h, "
            f"total: {info.gpu_total_hours}h (refresh: {info.refresh_at})"
        )
        return
    if backend is not None and backend not in COLAB_BACKENDS:
        raise typer.BadParameter("--backend must be 'colab' or 'kaggle'")
    context = _load_context(config) if config is not None else None
    selected = backend if backend is not None else getattr(context.config, "backend", "kaggle")
    if selected == "kaggle":
        info = KaggleClient().get_quota()
        typer.echo(
            f"GPU used: {info.gpu_used_hours}h, remaining: {info.gpu_remaining_hours}h, "
            f"total: {info.gpu_total_hours}h (refresh: {info.refresh_at})"
        )
        return
    if context is None:
        raise typer.BadParameter("Colab quota needs a project config (CONFIG)")
    state = _load_state(context)
    usage = _colab_client(context).usage()
    typer.echo(
        f"Colab balance: {usage.balance_cu:.2f} CU, burn rate: {usage.usage_rate_per_hr:.2f} CU/h, "
        f"active assignments: {usage.active_assignments}"
    )
    settings = _colab_settings(context)
    spent = state.total_colab_cu_spent()
    if settings is not None:
        budget = settings.cu_budget
        typer.echo(
            f"project CU spent: {spent:.2f} / {budget.max_project_cu:.2f} (run cap {budget.max_run_cu:.2f})"
        )
    else:
        typer.echo(f"project CU spent: {spent:.2f} (no Colab budget configured)")
    sessions = _colab_client(context).list_sessions()
    if sessions:
        for session in sessions:
            typer.echo(f"  [{session.name}] {session.endpoint or '?'} hardware={session.hardware}")
    else:
        typer.echo("  no active Colab sessions")


@app.command("status")
def status(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    as_json: Annotated[bool, typer.Option("--json", help="Print the registry as JSON.")] = False,
) -> None:
    """Show the local registry: datasets, kernel pushes, outputs and resume chain."""
    context = _load_context(config)
    state = _load_state(context)
    if as_json:
        typer.echo(json.dumps(state.data, indent=2, sort_keys=True))
        return
    typer.echo(f"project: {state.data['project']}")
    typer.echo(f"work_dir: {context.work_dir}")
    typer.echo(f"config_fingerprint: {state.data['config_fingerprint']}")
    typer.echo(f"backend: {getattr(context.config, 'backend', 'kaggle')}")
    settings = _colab_settings(context)
    if settings is not None:
        typer.echo(
            f"colab CU spent: {state.total_colab_cu_spent():.2f} / "
            f"{settings.cu_budget.max_project_cu:.2f} "
            f"(run cap {settings.cu_budget.max_run_cu:.2f})"
        )
    typer.echo(f"smoke receipt: {_smoke_receipt_status(state)}")
    datasets = state.data.get("datasets", {})
    typer.echo("datasets:")
    for role in sorted(datasets):
        record = datasets[role]
        typer.echo(f"  {role}: {record['ref']} v{record['version']} private={record['is_private']}")
    kernels = state.data.get("kernels", {})
    typer.echo("kernels:")
    for role in sorted(kernels):
        record = kernels[role]
        typer.echo(f"  {role}: {record['ref']} v{record['version']}")
    outputs = state.data.get("outputs", {})
    typer.echo("verified outputs:")
    for role in sorted(outputs):
        record = outputs[role]
        typer.echo(
            f"  {role}: {record['kernel_ref']} v{record['kernel_version']} "
            f"step={record.get('global_step')} files={len(record.get('files', []))}"
        )
    chain = state.latest_resume()
    if chain:
        origin = chain.get("kernel_ref") or chain.get("local_resume_path") or "unknown"
        typer.echo(
            f"resume chain: backend={chain.get('source_backend', 'kaggle')} origin={origin} "
            f"step={chain.get('global_step')} gpu={chain.get('gpu_tier') or '-'} "
            f"sha256={chain.get('checkpoint_sha256')}"
        )
    else:
        typer.echo("resume chain: none")
    typer.echo(f"recorded milestones: {len(state.data.get('milestones', []))}")
    artifacts = state.data.get("local_artifacts", {})
    if isinstance(artifacts, dict) and artifacts:
        typer.echo("local staging artifacts:")
        for role in sorted(artifacts):
            record = artifacts[role]
            if isinstance(record, Mapping):
                typer.echo(f"  {role}: {record.get('staging_dir')}")


@app.command("verify-smoke")
def verify_smoke(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
) -> None:
    """Prove the registered smoke receipt matches this backend and attests ``ok: true``."""
    context = _load_context(config)
    state = _load_state(context)
    selected = _resolve_backend(context, backend)
    _require_smoke_receipt(context, state, backend=selected)
    typer.echo("verified smoke receipt: ok")


@app.command("sessions")
def sessions(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Show live Colab CU usage, active sessions and this project's CU ledger."""
    context = _load_context(config)
    state = _load_state(context)
    client = _colab_client(context)
    usage = client.usage()
    typer.echo(
        f"Colab balance: {usage.balance_cu:.2f} CU, burn rate: {usage.usage_rate_per_hr:.2f} CU/h, "
        f"active assignments: {usage.active_assignments}"
    )
    settings = _colab_settings(context)
    spent = state.total_colab_cu_spent()
    if settings is not None:
        typer.echo(
            f"project CU spent: {spent:.2f} / {settings.cu_budget.max_project_cu:.2f} "
            f"(run cap {settings.cu_budget.max_run_cu:.2f})"
        )
    else:
        typer.echo(f"project CU spent: {spent:.2f}")
    listed = client.list_sessions()
    if not listed:
        typer.echo("no active Colab sessions")
        return
    for session in listed:
        marker = "ORPHAN" if session.is_orphan else "active"
        typer.echo(
            f"  [{session.name}] {marker} endpoint={session.endpoint or '?'} hardware={session.hardware}"
        )


@app.command("stop-session")
def stop_session(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    session: Annotated[
        str | None, typer.Option("--session", help="Exact session name; default: this project's.")
    ] = None,
) -> None:
    """Stop a Colab session and *prove* release (session/endpoint gone, assignments dropped)."""
    context = _load_context(config)
    client = _colab_client(context)
    if session is not None:
        try:
            validate_session_name(session)
        except ColabError as exc:
            raise typer.BadParameter(f"invalid session name: {exc}") from None
        matches = [item for item in client.list_sessions() if item.name == session]
        if not matches:
            # Never issue a blind `colab stop -s`: a same-name replacement must not be
            # torn down because a stale local name says so. Prove absence via the
            # listing (and let the caller reconcile usage manually).
            typer.echo(
                f"session {session} is not listed by Colab; refusing a blind name-only stop "
                "(verify the VM/usage in Colab manually)",
                err=True,
            )
            return
        if len(matches) > 1:
            typer.echo(
                f"session {session} is listed multiple times by Colab; refusing to guess which VM to stop",
                err=True,
            )
            return
        expected_endpoint = matches[0].endpoint
        if not isinstance(expected_endpoint, str) or not expected_endpoint.strip():
            typer.echo(
                f"session {session} has no advertised endpoint; refusing an unpinned name-only stop",
                err=True,
            )
            return
        client.stop_session(
            session,
            verify_released=True,
            expected_endpoint=expected_endpoint,
        )
        client._scrub_colab_cli_history(session)
        typer.echo(f"session {session} stopped and release verified")
        return
    settings = _colab_settings(context)
    prefix = getattr(settings, "session_prefix", "ddsp")
    state = _load_state(context)
    try:
        with state_lock(state.path):
            # Serialize with reservation creation; a reservation may have been written
            # between the initial load and acquiring the lock, so reload inside it.
            state = _load_state(context)
            candidates = [item for item in client.list_sessions() if item.name.startswith(f"{prefix}-")]
            if not candidates:
                typer.echo("no active Colab sessions belong to this project")
                return
            open_runs = [
                entry
                for entry in state.data.get("colab_cu_ledger", [])
                if isinstance(entry, dict) and entry.get("status") in {"pending", "unresolved"}
            ]
            open_by_session: dict[str, dict[str, Any]] = {}
            for entry in open_runs:
                session_name = entry.get("session")
                if isinstance(session_name, str) and session_name:
                    open_by_session.setdefault(session_name, entry)
            live_owned = {
                str(entry.get("session")): entry
                for entry in open_runs
                if entry.get("status") == "pending" and _pid_is_alive(entry.get("owner_pid"))
            }
            stopped: list[str] = []
            for item in candidates:
                if item.name in live_owned:
                    entry = live_owned[item.name]
                    typer.echo(
                        f"WARNING: session {item.name} is owned by live Colab reservation "
                        f"{entry.get('run_version')} (process {entry.get('owner_pid')}); refusing to "
                        "stop it (wait for that run to finish)",
                        err=True,
                    )
                    continue
                reserved_entry = open_by_session.get(item.name)
                if reserved_entry is None:
                    typer.echo(
                        f"WARNING: session {item.name} is not matched by any open project "
                        "reservation; refusing to stop it by name (verify it in Colab manually)",
                        err=True,
                    )
                    continue
                # Pin the stop to the exact endpoint this project recorded: an unrecorded
                # reservation, a blank endpoint, or a same-name replacement must never be
                # torn down by `stop-session`.
                expected_endpoint = reserved_entry.get("endpoint")
                if not isinstance(expected_endpoint, str) or not expected_endpoint:
                    typer.echo(
                        f"WARNING: open reservation {reserved_entry.get('run_version')} has no "
                        f"recorded endpoint for session {item.name}; refusing to stop it by name "
                        "(verify the VM manually)",
                        err=True,
                    )
                    continue
                if item.endpoint != expected_endpoint:
                    typer.echo(
                        f"WARNING: session {item.name} is advertised at {item.endpoint or '?'} "
                        f"but the reservation recorded {expected_endpoint}; refusing to stop a "
                        "same-name replacement",
                        err=True,
                    )
                    continue
                client.stop_session(
                    item.name,
                    verify_released=True,
                    expected_endpoint=expected_endpoint,
                )
                stopped.append(item.name)
                typer.echo(f"session {item.name} stopped and release verified")
            for item in candidates:
                if item.name in stopped:
                    client._scrub_colab_cli_history(item.name)
            typer.echo(f"project CU spent: {state.total_colab_cu_spent():.2f}")
    except StateError as exc:
        typer.echo(str(exc), err=True)


def _pid_is_alive(pid: Any) -> bool:
    """Best-effort liveness check for a Colab reservation owner process."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@app.command("recover")
def recover(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Reconcile reservations even when their owner PID is alive."),
    ] = False,
) -> None:
    """Release project-owned Colab sessions left behind by a crashed run."""
    context = _load_context(config)
    selected = _resolve_backend(context, backend)
    if selected == "kaggle":
        typer.echo("no local Kaggle session to release; use `pull` to re-verify a kernel output")
        return
    state = _load_state(context)
    client = _colab_client(context)
    settings = _colab_settings(context)
    prefix = getattr(settings, "session_prefix", "ddsp")
    try:
        with state_lock(state.path):
            # Serialize with reservation creation: a reservation may have been written
            # between the initial load and acquiring the lock, so reload inside it.
            state = _load_state(context)
            open_runs = [
                entry
                for entry in state.data.get("colab_cu_ledger", [])
                if isinstance(entry, dict) and entry.get("status") in {"pending", "unresolved"}
            ]
            open_by_session: dict[str, dict[str, Any]] = {}
            for entry in open_runs:
                session_name = entry.get("session")
                if isinstance(session_name, str) and session_name:
                    open_by_session.setdefault(session_name, entry)
            # `colab sessions` prunes local entries Google has not returned yet. Capture the
            # private mappings before that probe so a pruned owned endpoint can still be
            # torn down through `colab stop` below.
            local_entries: dict[str, dict[str, Any]] = {}
            for session_name, reserved_entry in open_by_session.items():
                expected = reserved_entry.get("endpoint")
                if isinstance(expected, str) and expected.strip():
                    # Match candidates individually: a same-name replacement in
                    # sessions.json must not mask a complete sidecar backup.
                    saved = client._pinned_session_entry(session_name, expected.strip())
                else:
                    saved = client._read_local_session_entry(
                        session_name, backup=False
                    ) or client._load_recovery_entry(session_name)
                if saved is not None:
                    local_entries[session_name] = saved
            released_sessions: set[str] = set()

            def _restore_pruned_mappings() -> None:
                """Restore captured endpoint mappings that a listing probe pruned."""
                for session_name, saved_entry in local_entries.items():
                    if session_name in released_sessions:
                        continue
                    reserved_entry = open_by_session.get(session_name)
                    expected = reserved_entry.get("endpoint") if isinstance(reserved_entry, dict) else None
                    saved_endpoint = saved_entry.get("endpoint") if isinstance(saved_entry, dict) else None
                    if not (isinstance(expected, str) and isinstance(saved_endpoint, str)):
                        continue
                    if saved_endpoint.strip() != expected:
                        continue
                    live_entry = client._read_local_session_entry(session_name, backup=False)
                    if not (
                        client._is_complete_session_entry(session_name, live_entry)
                        and live_entry["endpoint"].strip() == expected
                    ):
                        # Pruned, partial, or replaced: repair from the complete backup.
                        # `_restore_local_session_entry` refuses a valid different endpoint.
                        client._restore_local_session_entry(session_name, saved_entry)

            try:
                listed = client.list_sessions()
                _restore_pruned_mappings()
                unnamed = [item for item in listed if item.is_orphan or item.name in {"", "?"}]
                for item in unnamed:
                    typer.echo(
                        f"WARNING: unnamed Colab session endpoint={item.endpoint or '?'} cannot be "
                        "attributed to this project; verify it in Colab and stop it manually",
                        err=True,
                    )
                # Ownership must be decided *before* touching any listed session: a live CLI process
                # may still own the VM it is running under this project prefix.
                live_owned = {
                    str(entry.get("session")): entry
                    for entry in open_runs
                    if entry.get("status") == "pending"
                    and not force
                    and _pid_is_alive(entry.get("owner_pid"))
                }
                listed_names = {item.name for item in listed}
                pruned_endpoints = {
                    item.endpoint
                    for item in listed
                    if (item.is_orphan or item.name in {"", "?"}) and item.endpoint
                }
                for session_name, reserved_entry in open_by_session.items():
                    expected_endpoint = reserved_entry.get("endpoint")
                    if not isinstance(expected_endpoint, str) or not expected_endpoint:
                        continue
                    if session_name in listed_names or expected_endpoint not in pruned_endpoints:
                        # Named rows are handled by the stale-session loop below; an endpoint
                        # that is not listed at all proves nothing here.
                        continue
                    if session_name in live_owned:
                        typer.echo(
                            f"WARNING: pruned endpoint for session {session_name} is owned by live "
                            f"Colab reservation {live_owned[session_name].get('run_version')} "
                            f"(process {live_owned[session_name].get('owner_pid')}); refusing to stop "
                            "it (use --force only after confirming the process no longer owns a VM)",
                            err=True,
                        )
                        continue
                    saved_entry = local_entries.get(session_name)
                    if saved_entry is None:
                        # The listing may not have pruned after all; match the live file
                        # and the sidecar separately so a replacement never masks the
                        # complete backup for the recorded endpoint.
                        saved_entry = client._pinned_session_entry(
                            session_name, expected_endpoint, allow_backup=False
                        )
                    if saved_entry is None:
                        typer.echo(
                            f"WARNING: endpoint {expected_endpoint} for session {session_name} "
                            "is listed as an unnamed assignment without a complete local mapping; "
                            "refusing to stop it by name (verify the VM manually)",
                            err=True,
                        )
                        continue
                    live_entry = client._read_local_session_entry(session_name, backup=False)
                    if not (
                        client._is_complete_session_entry(session_name, live_entry)
                        and live_entry["endpoint"].strip() == expected_endpoint
                    ) and not client._restore_local_session_entry(session_name, saved_entry):
                        typer.echo(
                            f"WARNING: could not restore the private local mapping for pruned "
                            f"session {session_name}; refusing to stop it by name",
                            err=True,
                        )
                        continue
                    client.stop_session(
                        session_name,
                        verify_released=True,
                        expected_endpoint=expected_endpoint,
                        allow_pruned_local_match=True,
                    )
                    released_sessions.add(session_name)
                    typer.echo(f"session {session_name} (pruned local mapping) stopped and release verified")
                stale = [item for item in listed if item.name.startswith(f"{prefix}-")]
                for item in stale:
                    if item.name in live_owned:
                        entry = live_owned[item.name]
                        typer.echo(
                            f"WARNING: session {item.name} is owned by live Colab reservation "
                            f"{entry.get('run_version')} (process {entry.get('owner_pid')}); refusing "
                            "to stop it (use --force only after confirming the process no longer "
                            "owns a VM)",
                            err=True,
                        )
                        continue
                    reserved_entry = open_by_session.get(item.name)
                    if reserved_entry is None:
                        typer.echo(
                            f"WARNING: session {item.name} is not matched by any open project "
                            "reservation; refusing to stop it by name (verify it in Colab manually)",
                            err=True,
                        )
                        continue
                    # Only stop the endpoint this run actually recorded: a same-name replacement
                    # or an unrecorded reservation must never be torn down by `recover`.
                    expected_endpoint = reserved_entry.get("endpoint")
                    if not isinstance(expected_endpoint, str) or not expected_endpoint:
                        typer.echo(
                            f"WARNING: open reservation {reserved_entry.get('run_version')} has no "
                            f"recorded endpoint for session {item.name}; refusing to stop it by name "
                            "(verify the VM manually)",
                            err=True,
                        )
                        continue
                    if item.endpoint != expected_endpoint:
                        typer.echo(
                            f"WARNING: session {item.name} is advertised at {item.endpoint or '?'} "
                            f"but the reservation recorded {expected_endpoint}; refusing to stop a "
                            "same-name replacement",
                            err=True,
                        )
                        continue
                    client.stop_session(
                        item.name,
                        verify_released=True,
                        expected_endpoint=expected_endpoint,
                        allow_pruned_local_match=True,
                    )
                    released_sessions.add(item.name)
                    typer.echo(f"session {item.name} stopped and release verified")
                if not stale:
                    typer.echo("no orphaned Colab sessions belong to this project")
                if open_runs:
                    # Decide on the *final* usage + listing after every stop attempt: a stale
                    # `[?]` orphan, an active assignment, or the reservation's own session name
                    # still present all mean an endpoint may be billing this project.
                    final_usage = client.usage()
                    remaining = client.list_sessions()
                    # Omit-then-reappear: an earlier listing may have pruned the mapping while
                    # the endpoint reappears only now as an unnamed `[?]` row. Restore the
                    # captured mapping, tear the owned assignment down, and re-read the proof.
                    for session_name, reserved_entry in open_by_session.items():
                        expected_endpoint = reserved_entry.get("endpoint")
                        if not isinstance(expected_endpoint, str) or not expected_endpoint:
                            continue
                        if session_name in released_sessions or session_name in live_owned:
                            continue
                        # Late reappearance may be an unnamed `[?]` row or a named row; the
                        # recorded endpoint is the identity that authorizes the teardown.
                        if not any(item.endpoint == expected_endpoint for item in remaining):
                            continue
                        saved_entry = local_entries.get(session_name)
                        saved_endpoint = (
                            saved_entry.get("endpoint") if isinstance(saved_entry, dict) else None
                        )
                        if not (
                            isinstance(saved_endpoint, str) and saved_endpoint.strip() == expected_endpoint
                        ):
                            continue
                        live_entry = client._read_local_session_entry(session_name, backup=False)
                        if not (
                            client._is_complete_session_entry(session_name, live_entry)
                            and live_entry["endpoint"].strip() == expected_endpoint
                        ) and not client._restore_local_session_entry(session_name, saved_entry):
                            typer.echo(
                                f"WARNING: could not restore the private local mapping for pruned "
                                f"session {session_name}; refusing to stop it by name",
                                err=True,
                            )
                            continue
                        client.stop_session(
                            session_name,
                            verify_released=True,
                            expected_endpoint=expected_endpoint,
                            allow_pruned_local_match=True,
                        )
                        released_sessions.add(session_name)
                        typer.echo(
                            f"session {session_name} (pruned local mapping) stopped and release verified"
                        )
                        final_usage = client.usage()
                        remaining = client.list_sessions()
                    still_listed_endpoints = {item.endpoint for item in remaining if item.endpoint}
                    still_listed_names = {item.name for item in remaining}
                    final_unnamed = [item for item in remaining if item.is_orphan or item.name in {"", "?"}]
                    blocked = [
                        entry
                        for entry in open_runs
                        if entry.get("endpoint") and entry.get("endpoint") in still_listed_endpoints
                    ]
                    still_reserved = [
                        str(entry.get("session"))
                        for entry in open_runs
                        if entry.get("session") and str(entry.get("session")) in still_listed_names
                    ]
                    if blocked or final_usage.active_assignments > 0 or final_unnamed or still_reserved:
                        typer.echo(
                            "unresolved Colab run(s) still have a live endpoint/assignment; verify the VM is "
                            "stopped before reconciling them",
                            err=True,
                        )
                    else:
                        for entry in open_runs:
                            owner_pid = entry.get("owner_pid")
                            if not force and _pid_is_alive(owner_pid):
                                typer.echo(
                                    f"WARNING: Colab reservation {entry.get('run_version')} is owned by live "
                                    f"process {owner_pid}; refusing to reconcile it (use --force only after "
                                    "confirming the process no longer owns a VM)",
                                    err=True,
                                )
                                continue
                            reconciled = state.reconcile_colab_run(
                                int(entry["run_version"]),
                                note="recover: server confirms no assignment/endpoint remains",
                                balance_after=final_usage.balance_cu,
                            )
                            typer.echo(
                                f"reconciled Colab run {reconciled['run_version']} "
                                f"({reconciled.get('role')}): {reconciled['cu_spent']:.2f} CU"
                            )
                            session_name = entry.get("session")
                            if isinstance(session_name, str) and session_name:
                                client._clear_recovery_entry(session_name)
                for item in stale:
                    client._scrub_colab_cli_history(item.name)
                typer.echo(f"project CU spent: {state.total_colab_cu_spent():.2f}")
            finally:
                ledger = state.data.get("colab_cu_ledger", [])
                open_versions = {
                    entry.get("run_version")
                    for entry in ledger
                    if isinstance(entry, dict) and entry.get("status") in {"pending", "unresolved"}
                }
                for session_name, saved_entry in local_entries.items():
                    reserved_entry = open_by_session.get(session_name)
                    if session_name in released_sessions:
                        continue
                    if (
                        not isinstance(reserved_entry, dict)
                        or reserved_entry.get("run_version") not in open_versions
                    ):
                        continue
                    live_entry = client._read_local_session_entry(session_name, backup=False)
                    if not client._is_complete_session_entry(session_name, live_entry):
                        client._restore_local_session_entry(session_name, saved_entry)
    except StateError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None


@app.command("prepare-pretrain")
def prepare_pretrain(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    push: Annotated[bool, typer.Option("--push", help="Upload the staged private pretrain dataset.")] = False,
    skip_forward: Annotated[
        bool, typer.Option("--skip-forward", help="Skip the local Unit2Wav forward compatibility probe.")
    ] = False,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
) -> None:
    """Download, hash-verify, unpack and compatibility-check all pretrained assets."""
    from ddsp_auto_trainer import pretrain

    context = _load_context(config)
    selected = _resolve_backend(context, backend)
    manifest = pretrain.load_pretrain_manifest(context.paths.pretrain_manifest)
    pretrain.check_project_against_manifest(context.config, manifest)
    checkout = pretrain.fetch_ddsp_svc(
        context.repo_root / ".cache" / "ddsp-svc" / manifest.ddsp_svc.commit,
        repo_url=manifest.ddsp_svc.repo_url,
        commit=manifest.ddsp_svc.commit,
    )
    prepared = pretrain.prepare_pretrain_assets(
        manifest,
        base_model=context.config.pretrain.base_model,
        cache_dir=context.work_dir / "cache" / "pretrain",
        install_root=context.work_dir / "pretrain",
        ddsp_svc_dir=checkout,
        run_forward=not skip_forward,
    )
    typer.echo(f"pretrain ready: {prepared.report_path} (ok={prepared.report['ok']})")
    staging = _fresh_dir(_staging_root(context, selected) / "pretrain")
    if selected == "colab":
        # Never require Kaggle credentials on the Colab path; the dataset metadata written by
        # staging is local-only bookkeeping and no upload happens.
        staging_owner = f"{context.config.project.name}-local"[:50]
        staging_slug = context.config.kaggle.pretrain_dataset_slug
    else:
        staging_owner = _owner(context)
        staging_slug = _dataset_ref(context, "pretrain").slug
    pretrain.stage_pretrain_dataset(
        prepared,
        manifest,
        out_dir=staging,
        owner=staging_owner,
        slug=staging_slug,
    )
    typer.echo(f"staged pretrain assets at {staging}")
    if selected == "colab":
        state = _load_state(context)
        staging_manifest_path = ensure_within(staging, pretrain.STAGING_MANIFEST_NAME)
        staged_manifest = load_json_strict(staging_manifest_path, max_bytes=8 << 20)
        entries = staged_manifest.get("files") if isinstance(staged_manifest, dict) else None
        if not isinstance(entries, list) or not entries:
            raise typer.BadParameter("staged pretrain manifest is invalid")
        files: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise typer.BadParameter("staged pretrain manifest entries must be objects")
            name = str(entry.get("name") or "")
            path = ensure_within(staging, name)
            if path.is_symlink() or not path.is_file():
                raise typer.BadParameter(f"staged pretrain file is missing: {name}")
            files[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        state.record_local_artifact(
            "pretrain",
            staging_dir=staging,
            manifest_path=staging_manifest_path,
            manifest_sha256=sha256_file(staging_manifest_path),
            files=files,
        )
        if push:
            typer.echo("Colab: staged locally; no Kaggle dataset was created or uploaded")
        else:
            typer.echo("recorded locally for the Colab backend (no Kaggle upload)")
        return
    if push:
        state = _load_state(context)
        _publish_dataset(
            KaggleClient(),
            state,
            role="pretrain",
            dataset=_dataset_ref(context, "pretrain"),
            staging=staging,
            expected_files=_staged_pretrain_upload_files(staging),
            notes="pinned DDSP-SVC 6.3 pretrain assets",
        )
    else:
        typer.echo("not uploaded (pass --push to create/version the private dataset)")


@app.command("prepare-data")
def prepare_data(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    push: Annotated[bool, typer.Option("--push", help="Upload the staged private data dataset.")] = False,
    force: Annotated[bool, typer.Option("--force", help="Rebuild an existing dataset directory.")] = False,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
) -> None:
    """Clean, slice, split and QC the target-voice corpus, then stage a private dataset."""
    from ddsp_auto_trainer import audio_pipeline

    context = _load_context(config)
    selected = _resolve_backend(context, backend)
    dataset_dir = context.paths.dataset_dir
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        if not force:
            raise typer.BadParameter(
                f"dataset already exists at {dataset_dir}; pass --force to rebuild it deliberately"
            )
        shutil.rmtree(dataset_dir)
    result = audio_pipeline.build_dataset_for_project(context.config, context.paths)
    manifest_path = dataset_dir / remote_common.DATASET_MANIFEST_NAME
    qc_path = dataset_dir / "qc_report.json"
    manifest = load_json_strict(manifest_path, max_bytes=8 << 20)
    members = [record["path"] for record in manifest["files"]]
    members += [record["path"] for record in manifest.get("test_singing", [])]
    if selected == "colab":
        staging = _fresh_dir(_staging_root(context, selected) / "data")
        archive = remote_common.create_deterministic_zip(dataset_dir, staging / "dataset.zip", files=members)
        shutil.copyfile(manifest_path, staging / remote_common.DATASET_MANIFEST_NAME)
        shutil.copyfile(qc_path, staging / "qc_report.json")
        files: dict[str, dict[str, Any]] = {}
        for name in ("dataset.zip", remote_common.DATASET_MANIFEST_NAME, "qc_report.json"):
            path = staging / name
            files[name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        state = _load_state(context)
        state.record_local_artifact(
            "data",
            staging_dir=staging,
            manifest_path=staging / remote_common.DATASET_MANIFEST_NAME,
            manifest_sha256=files[remote_common.DATASET_MANIFEST_NAME]["sha256"],
            files=files,
            content_sha256=files["dataset.zip"]["sha256"],
        )
        typer.echo(
            f"dataset built: {result.n_train} train / {result.n_val} val slices, "
            f"staged at {staging} (sha256={sha256_file(staging / 'dataset.zip')})"
        )
        if push:
            typer.echo("Colab: staged locally; no Kaggle dataset was created or uploaded")
        return
    tmp = _fresh_dir(context.work_dir / "tmp" / "dataset_upload")
    archive = remote_common.create_deterministic_zip(dataset_dir, tmp / "dataset.zip", files=members)
    staging, staged = _stage_upload(
        context,
        "data",
        files={
            "dataset.zip": archive,
            remote_common.DATASET_MANIFEST_NAME: manifest_path,
            "qc_report.json": qc_path,
        },
        allowlist=["dataset.zip", remote_common.DATASET_MANIFEST_NAME, "qc_report.json"],
        title=f"{context.config.project.name} ddsp63 data"[:50],
    )
    typer.echo(
        f"dataset built: {result.n_train} train / {result.n_val} val slices, "
        f"staged at {staging} (sha256={sha256_file(staging / 'dataset.zip')})"
    )
    if push:
        state = _load_state(context)
        _publish_dataset(
            KaggleClient(),
            state,
            role="data",
            dataset=_dataset_ref(context, "data"),
            staging=staging,
            expected_files=staged["files"],
            notes="processed DDSP-SVC 6.3 training data",
        )
    else:
        typer.echo("not uploaded (pass --push to create/version the private dataset)")


# ---------------------------------------------------------------------------
# Remote pipeline
# ---------------------------------------------------------------------------


@app.command("smoke-test")
def smoke_test(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    timeout_seconds: Annotated[int | None, typer.Option("--timeout-seconds")] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
) -> None:
    """Run the GPU/env/pretrain/extractor/forward/resume-equivalence smoke kernel."""
    context = _load_context(config)
    state = _load_state(context)
    selected = _resolve_backend(context, backend)
    if selected == "colab":
        uploads: list[tuple[Path, str]] = []
        run_version = state.next_colab_run_version("smoke")
        session = _colab_session_name(context, "smoke")
        spec = _colab_spec(context, mode="smoke", run_version=run_version, session=session)
        pretrain_input, download_spec, pretrain_manifest = _colab_pretrain_plan(context, state, spec, uploads)
        spec["inputs"] = {"pretrain": pretrain_input}
        _run_colab_stage(
            context,
            state,
            role="smoke",
            session=session,
            run_version=run_version,
            spec=spec,
            download_spec=download_spec,
            pretrain_manifest_path=pretrain_manifest,
            uploads=uploads,
            planned_wall_minutes=_colab_planned_wall_minutes(COLAB_SMOKE_WALL_MINUTES, timeout_seconds),
            publish=lambda publish_state, verified, artifact, _allocation, _prepared: _finish_smoke(
                context,
                publish_state,
                verified,
                artifact,
                backend="colab",
                pretrain_manifest_sha256=spec["pretrain_pins"].get("manifest_sha256"),
            ),
        )
        typer.echo("smoke run completed; inspect smoke_report.json in the verified artifact")
        return
    pretrain_record = _require_dataset(state, "pretrain")
    spec = _requirements(context)
    spec["mode"] = "smoke"
    spec["inputs"] = {
        "pretrain": _input(context, "pretrain", version=int(pretrain_record["version"])),
    }
    verified, artifact, _ = _run_kernel(
        context,
        state,
        role="smoke",
        spec=spec,
        timeout_seconds=_timeout_for(context, "smoke", timeout_seconds),
        record_output=False,
    )
    _finish_smoke(
        context,
        state,
        verified,
        artifact,
        backend="kaggle",
        pretrain_manifest_sha256=spec["pretrain_pins"].get("manifest_sha256"),
    )
    typer.echo("smoke kernel completed; inspect smoke_report.json in the verified artifact")


@app.command("preprocess")
def preprocess(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    timeout_seconds: Annotated[int | None, typer.Option("--timeout-seconds")] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
) -> None:
    """Extract DDSP-SVC features on a T4, verify them, and publish the private feature dataset."""
    context = _load_context(config)
    state = _load_state(context)
    selected = _resolve_backend(context, backend)
    if selected == "colab":
        uploads: list[tuple[Path, str]] = []
        run_version = state.next_colab_run_version("preprocess")
        session = _colab_session_name(context, "preprocess")
        spec = _colab_spec(context, mode="preprocess", run_version=run_version, session=session)
        pretrain_input, download_spec, pretrain_manifest = _colab_pretrain_plan(context, state, spec, uploads)
        data_input = _colab_data_plan(context, state, uploads)
        spec["inputs"] = {"pretrain": pretrain_input, "data": data_input}
        _run_colab_stage(
            context,
            state,
            role="preprocess",
            session=session,
            run_version=run_version,
            spec=spec,
            download_spec=download_spec,
            pretrain_manifest_path=pretrain_manifest,
            uploads=uploads,
            planned_wall_minutes=_colab_planned_wall_minutes(COLAB_PREPROCESS_WALL_MINUTES, timeout_seconds),
            prepare=_prepare_colab_preprocess,
            publish=lambda publish_state, verified, artifact, _allocation, prepared: (
                _publish_colab_preprocess(context, publish_state, verified, artifact, prepared)
            ),
        )
        return
    pretrain_record = _require_dataset(state, "pretrain")
    data_record = _require_dataset(state, "data")
    data_archive = _staging_file(context, "data", "dataset.zip")
    data_manifest = _staging_file(context, "data", "dataset_manifest.json")
    spec = _requirements(context)
    spec["mode"] = "preprocess"
    spec["inputs"] = {
        "pretrain": _input(context, "pretrain", version=int(pretrain_record["version"])),
        "data": _input(
            context,
            "data",
            version=int(data_record["version"]),
            pins={
                "archive_sha256": sha256_file(data_archive),
                "manifest_sha256": sha256_file(data_manifest),
            },
        ),
    }
    verified, artifact, _ = _run_kernel(
        context,
        state,
        role="preprocess",
        spec=spec,
        timeout_seconds=_timeout_for(context, "preprocess", timeout_seconds),
    )
    for name in ("features.tar", "preprocess_manifest.json", "pitch_aug_dict.json"):
        _require_verified_file(verified, artifact, name)
    staging, staged = _stage_upload(
        context,
        "features",
        files={
            "features.tar": artifact / "features.tar",
            "preprocess_manifest.json": artifact / "preprocess_manifest.json",
            "pitch_aug_dict.json": artifact / "pitch_aug_dict.json",
        },
        allowlist=["features.tar", "preprocess_manifest.json", "pitch_aug_dict.json"],
        title=f"{context.config.project.name} ddsp63 feats"[:50],
    )
    _publish_dataset(
        KaggleClient(),
        state,
        role="features",
        dataset=_dataset_ref(context, "features"),
        staging=staging,
        expected_files=staged["files"],
        notes="cached DDSP-SVC 6.3 features",
        manifest_sha256=sha256_file(staging / "preprocess_manifest.json"),
    )
    typer.echo(f"features staged at {staging}; training can now mount them")


def _train_spec(
    context: Context,
    state: RunState,
    *,
    resume: bool,
    max_steps: int | None,
) -> dict[str, Any]:
    pretrain_record = _require_dataset(state, "pretrain")
    data_record = _require_dataset(state, "data")
    features_record = _require_dataset(state, "features")
    # The digest was verified against the immutable Kaggle staging during preflight; do not
    # re-hash mutable staging here or the spec could pin bytes the dataset never contained.
    features_manifest_sha256 = features_record.get("manifest_sha256")
    if not isinstance(features_manifest_sha256, str) or not is_sha256_hex(features_manifest_sha256):
        raise typer.BadParameter(
            "the Kaggle features dataset has no pinned preprocess_manifest.json digest; "
            "re-run `preprocess --push`"
        )
    spec = _requirements(context)
    train = dict(spec["train"])
    if max_steps is not None:
        if max_steps <= 0:
            raise typer.BadParameter("--max-steps must be positive")
        train["max_steps"] = max_steps
        milestones = [int(step) for step in train["milestones"] if int(step) <= max_steps]
        if not milestones or milestones[-1] != max_steps:
            milestones.append(max_steps)
        train["milestones"] = sorted(set(milestones))
    spec["train"] = train
    spec["mode"] = "train"
    inputs: dict[str, Any] = {
        "pretrain": _input(context, "pretrain", version=int(pretrain_record["version"])),
        "data": _input(
            context,
            "data",
            version=int(data_record["version"]),
            pins={
                "archive_sha256": sha256_file(_staging_file(context, "data", "dataset.zip")),
                "manifest_sha256": sha256_file(_staging_file(context, "data", "dataset_manifest.json")),
            },
        ),
        "features": _input(
            context,
            "features",
            version=int(features_record["version"]),
            pins={
                "archive_sha256": sha256_file(_staging_file(context, "features", "features.tar")),
                "manifest_sha256": features_manifest_sha256,
            },
        ),
    }
    if resume:
        chain = state.latest_resume()
        if chain is None:
            raise typer.BadParameter("there is no verified resume_latest.pt in the state registry")
        output_record = state.data.get("outputs", {}).get("train")
        output_dir = (
            Path(str(output_record["output_dir"]))
            if isinstance(output_record, dict) and output_record.get("output_dir")
            else None
        )
        checkpoint = _resolve_chain_checkpoint(chain, output_dir)
        if sha256_file(checkpoint) != chain["checkpoint_sha256"]:
            raise typer.BadParameter("resume_latest.pt no longer matches the recorded SHA-256")
        manifest_dir = (
            Path(str(chain["output_dir"]))
            if isinstance(chain.get("output_dir"), str) and chain.get("output_dir")
            else (output_dir if output_dir is not None else checkpoint.parent)
        )
        run_manifest = manifest_dir / "run_manifest.json"
        if run_manifest.is_symlink() or not run_manifest.is_file():
            raise typer.BadParameter("the train artifact has no run_manifest.json")
        manifest_sha256 = sha256_file(run_manifest)
        pinned_manifest = chain.get("manifest_sha256")
        if pinned_manifest is not None and pinned_manifest != manifest_sha256:
            raise typer.BadParameter("run_manifest.json no longer matches the resume chain SHA-256")
        staging, staged = _stage_upload(
            context,
            "resume",
            files={
                "resume_latest.pt": checkpoint,
                "run_manifest.json": run_manifest,
            },
            allowlist=["resume_latest.pt", "run_manifest.json"],
            title=f"{context.config.project.name} ddsp63 resume"[:50],
            backend="kaggle",
        )
        resume_version = _publish_dataset(
            KaggleClient(),
            state,
            role="resume",
            dataset=_dataset_ref(context, "resume"),
            staging=staging,
            expected_files=staged["files"],
            notes=f"resume checkpoint step {chain['global_step']}",
        )
        inputs["resume"] = _input(
            context,
            "resume",
            version=resume_version,
            pins={
                "checkpoint_sha256": chain["checkpoint_sha256"],
                "manifest_sha256": manifest_sha256,
            },
        )
    spec["inputs"] = inputs
    return spec


def _run_train(
    context: Context,
    state: RunState,
    *,
    resume: bool,
    max_steps: int | None,
    timeout_seconds: int | None,
) -> None:
    spec = _train_spec(context, state, resume=resume, max_steps=max_steps)
    verified, artifact, _ = _run_kernel(
        context,
        state,
        role="train",
        spec=spec,
        timeout_seconds=_timeout_for(context, "train", timeout_seconds),
        record_output=False,
    )
    _finish_train_outputs(state, verified, artifact)


def _run_colab_train(
    context: Context,
    state: RunState,
    *,
    resume: bool,
    max_steps: int | None,
    timeout_seconds: int | None = None,
) -> None:
    if max_steps is not None and max_steps <= 0:
        raise typer.BadParameter("--max-steps must be positive")
    uploads: list[tuple[Path, str]] = []
    run_version = state.next_colab_run_version("train")
    session = _colab_session_name(context, "train")
    spec = _colab_spec(context, mode="train", run_version=run_version, session=session)
    train = dict(spec["train"])
    if max_steps is not None:
        train["max_steps"] = max_steps
        milestones = [int(step) for step in train["milestones"] if int(step) <= max_steps]
        if not milestones or milestones[-1] != max_steps:
            milestones.append(max_steps)
        train["milestones"] = sorted(set(milestones))
    spec["train"] = train
    pretrain_input, download_spec, pretrain_manifest = _colab_pretrain_plan(context, state, spec, uploads)
    inputs: dict[str, Any] = {
        "pretrain": pretrain_input,
        "data": _colab_data_plan(context, state, uploads),
        "features": _colab_features_plan(context, state, uploads),
    }
    if resume:
        chain = state.latest_resume()
        if chain is None:
            raise typer.BadParameter("no verified resume chain; run `train` first")
        chain_step = int(chain.get("global_step") or 0)
        if max_steps is not None and max_steps <= chain_step:
            raise typer.BadParameter("--max-steps must exceed the checkpoint's global_step")
        checkpoint, run_manifest, step, digest, manifest_sha256 = _colab_resume_checkpoint(context, state)
        remote = _colab_input_dir(context, "resume")
        uploads.extend(
            [
                (checkpoint, f"{remote}/resume_latest.pt"),
                (run_manifest, f"{remote}/run_manifest.json"),
            ]
        )
        inputs["resume"] = {
            "path": remote,
            "checkpoint_sha256": digest,
            "manifest_sha256": manifest_sha256,
            "global_step": step,
        }
    spec["inputs"] = inputs
    expected_base = spec["pretrain_pins"].get("base_state_dict_sha256")
    _run_colab_stage(
        context,
        state,
        role="train",
        session=session,
        run_version=run_version,
        spec=spec,
        download_spec=download_spec,
        pretrain_manifest_path=pretrain_manifest,
        uploads=uploads,
        planned_wall_minutes=_colab_planned_wall_minutes(float(train["max_wall_minutes"]), timeout_seconds),
        prepare=lambda verified, artifact, allocation: _prepare_colab_train_outputs(
            state,
            verified,
            artifact,
            allocation,
            expected_base_state_dict_sha256=expected_base,
        ),
        publish=lambda publish_state, verified, artifact, allocation, prepared: _publish_colab_train_outputs(
            publish_state, verified, artifact, allocation, prepared
        ),
    )


@app.command("train")
def train(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    max_steps: Annotated[int | None, typer.Option("--max-steps", help="Override train.max_steps.")] = None,
    timeout_seconds: Annotated[int | None, typer.Option("--timeout-seconds")] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
) -> None:
    """Train from the base model and save milestones and resume_latest."""
    context = _load_context(config)
    state = _load_state(context)
    selected = _resolve_backend(context, backend)
    _require_smoke_receipt(context, state, backend=selected)
    _verify_feature_provenance(context, state, backend=selected)
    if state.latest_resume() is not None:
        typer.echo(
            "warning: a verified resume chain exists; `train` starts from the base model. "
            "Use `resume` to continue the chain.",
            err=True,
        )
    if selected == "colab":
        _run_colab_train(context, state, resume=False, max_steps=max_steps, timeout_seconds=timeout_seconds)
        return
    _run_train(
        context,
        state,
        resume=False,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
    )


@app.command("resume")
def resume(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", help="New absolute step budget (> current).")
    ] = None,
    timeout_seconds: Annotated[int | None, typer.Option("--timeout-seconds")] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
) -> None:
    """Continue from the verified resume chain (model+optimizer+scheduler+RNG)."""
    context = _load_context(config)
    state = _load_state(context)
    selected = _resolve_backend(context, backend)
    _require_smoke_receipt(context, state, backend=selected)
    _verify_feature_provenance(context, state, backend=selected)
    chain = state.latest_resume()
    if chain is None:
        raise typer.BadParameter("no verified resume chain; run `train` first")
    if max_steps is not None and max_steps <= int(chain.get("global_step") or 0):
        raise typer.BadParameter("--max-steps must exceed the checkpoint's global_step")
    if selected == "colab":
        _run_colab_train(context, state, resume=True, max_steps=max_steps, timeout_seconds=timeout_seconds)
        return
    _run_train(
        context,
        state,
        resume=True,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
    )


def _verified_milestones(context: Context, state: RunState) -> dict[int, Path]:
    """Collect trained milestones across all verified rounds."""
    records = state.data.get("milestones")
    if not isinstance(records, list) or not records:
        raise typer.BadParameter(
            "no verified milestone checkpoints are recorded; run training (or pull a train artifact) first"
        )
    selected: dict[int, tuple[int, Path]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise typer.BadParameter("state.json milestones must be objects")
        version = int(record.get("kernel_version") or 0)
        relative = str(record.get("path") or "")
        step = record.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            stem = Path(relative).stem
            if not stem.startswith("model_") or not stem[6:].isdigit():
                raise typer.BadParameter(f"cannot determine milestone step from {relative!r}")
            step = int(stem[6:])
        if step == 0:
            continue
        artifact = context.artifacts_root / "train" / f"v{version}"
        recorded_dir = record.get("output_dir")
        if isinstance(recorded_dir, str) and recorded_dir:
            artifact = Path(recorded_dir)
        checkpoint = ensure_within(artifact, relative)
        if not checkpoint.is_file():
            raise typer.BadParameter(
                f"verified milestone {relative} for train v{version} is not local; "
                f"run `ddsp-trainer pull --role train --version {version}`"
            )
        expected = record.get("sha256")
        if not isinstance(expected, str) or sha256_file(checkpoint) != expected:
            raise typer.BadParameter(f"local milestone {relative} no longer matches state.json")
        previous = selected.get(step)
        if previous is None or version > previous[0]:
            selected[step] = (version, checkpoint)
    if not selected:
        raise typer.BadParameter("no verified trained milestone checkpoints are recorded")
    return {step: selected[step][1] for step in sorted(selected)}


def _select_infer_checkpoints(
    context: Context, state: RunState, train_dir: Path | None
) -> tuple[list[Path], list[int]]:
    if train_dir is None:
        milestones = _verified_milestones(context, state)
        checkpoints = list(milestones.values())
        steps = sorted(milestones)
    else:
        trained = []
        for path in train_dir.glob("model_*.pt"):
            match = re.fullmatch(r"model_([0-9]+)\.pt", path.name)
            if match and int(match[1]) > 0 and path.is_file():
                trained.append((int(match[1]), path))
        if not trained:
            raise typer.BadParameter(f"no trained model_<step>.pt checkpoints found in {train_dir}")
        trained.sort(key=lambda entry: entry[0])
        steps = [step for step, _ in trained]
        checkpoints = [path for _, path in trained]
    if len({path.name for path in checkpoints}) != len(checkpoints):
        raise typer.BadParameter("checkpoint file names collide when staged flat")
    return checkpoints, steps


@app.command("infer")
def infer(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    train_dir: Annotated[
        Path | None,
        typer.Option("--train-dir", help="Verified train artifact (defaults to the latest)."),
    ] = None,
    timeout_seconds: Annotated[int | None, typer.Option("--timeout-seconds")] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="colab|kaggle (default: config.backend)."),
    ] = None,
) -> None:
    """Synthesize the fixed singing test set with every milestone checkpoint."""
    context = _load_context(config)
    state = _load_state(context)
    selected = _resolve_backend(context, backend)
    if selected == "colab":
        uploads: list[tuple[Path, str]] = []
        checkpoints, _steps = _select_infer_checkpoints(context, state, train_dir)
        run_version = state.next_colab_run_version("infer")
        session = _colab_session_name(context, "infer")
        spec = _colab_spec(context, mode="infer", run_version=run_version, session=session)
        spec["infer"] = {**spec["infer"], "checkpoints": [path.name for path in checkpoints]}
        pretrain_input, download_spec, pretrain_manifest = _colab_pretrain_plan(context, state, spec, uploads)
        spec["inputs"] = {
            "pretrain": pretrain_input,
            "data": _colab_data_plan(context, state, uploads),
            "checkpoint": _colab_checkpoint_plan(context, uploads, checkpoints),
        }
        _run_colab_stage(
            context,
            state,
            role="infer",
            session=session,
            run_version=run_version,
            spec=spec,
            download_spec=download_spec,
            pretrain_manifest_path=pretrain_manifest,
            uploads=uploads,
            planned_wall_minutes=_colab_planned_wall_minutes(COLAB_INFER_WALL_MINUTES, timeout_seconds),
            publish=lambda publish_state, verified, _artifact, _allocation, _prepared: (
                publish_state.record_verified_output(verified)
            ),
        )
        return
    pretrain_record = _require_dataset(state, "pretrain")
    data_record = _require_dataset(state, "data")
    checkpoints, _steps = _select_infer_checkpoints(context, state, train_dir)
    files = {path.name: path for path in checkpoints}
    allowlist = sorted(files)
    staging, staged = _stage_upload(
        context,
        "checkpoint",
        files=files,
        allowlist=allowlist,
        title=f"{context.config.project.name} ddsp63 ckpt"[:50],
    )
    checkpoint_version = _publish_dataset(
        KaggleClient(),
        state,
        role="checkpoint",
        dataset=_dataset_ref(context, "checkpoint"),
        staging=staging,
        expected_files=staged["files"],
        notes=f"{len(checkpoints)} checkpoints for fixed-test-set inference",
    )
    spec = _requirements(context)
    spec["mode"] = "infer"
    spec["infer"] = {
        **spec["infer"],
        "checkpoints": [path.name for path in checkpoints],
    }
    pins = {name: info["sha256"] for name, info in staged["files"].items() if name.endswith(".pt")}
    spec["inputs"] = {
        "pretrain": _input(context, "pretrain", version=int(pretrain_record["version"])),
        "data": _input(
            context,
            "data",
            version=int(data_record["version"]),
            pins={
                "archive_sha256": sha256_file(_staging_file(context, "data", "dataset.zip")),
                "manifest_sha256": sha256_file(_staging_file(context, "data", "dataset_manifest.json")),
            },
        ),
        "checkpoint": _input(
            context,
            "checkpoint",
            version=checkpoint_version,
            pins={"files": pins},
        ),
    }
    _run_kernel(
        context,
        state,
        role="infer",
        spec=spec,
        timeout_seconds=_timeout_for(context, "infer", timeout_seconds),
    )


@app.command("pull")
def pull(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    role: Annotated[str, typer.Option("--role", help="preprocess|train|infer|smoke")] = "train",
    version: Annotated[
        int | None, typer.Option("--version", help="Kernel version (default: latest).")
    ] = None,
    advance_resume: Annotated[
        bool,
        typer.Option(
            "--advance-resume",
            help="Explicitly allow a historical pull to move the active resume pointer.",
        ),
    ] = False,
) -> None:
    """Re-download and verify a previously pushed kernel output."""
    context = _load_context(config)
    state = _load_state(context)
    record = state.data.get("kernels", {}).get(role)
    if not isinstance(record, dict):
        raise typer.BadParameter(f"no pushed {role} kernel is recorded in state.json")
    kernel = KernelRef(context.config.kaggle.owner or _owner(context), str(record["ref"]).split("/", 1)[1])
    selected = int(version if version is not None else record["version"])
    artifact = _artifact_dir(context, role, selected)
    verified = _download_verified_output(
        KaggleClient(),
        state,
        role=role,
        kernel=kernel,
        version=selected,
        artifact=artifact,
        record=role != "train",
    )
    typer.echo(f"verified {len(verified.files)} files -> {artifact}")
    if role == "train":
        _finish_train_outputs(state, verified, artifact, force_advance=advance_resume)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _latest_artifact(context: Context, role: str) -> Path:
    root = context.artifacts_root / role
    if not root.is_dir():
        raise typer.BadParameter(f"no {role} artifacts under {root}")
    versions: list[tuple[int, int, Path]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        if child.name.startswith("colab_v") and child.name[7:].isdigit():
            versions.append((int(child.name[7:]), 1, child))
        elif child.name.startswith("v") and child.name[1:].isdigit():
            versions.append((int(child.name[1:]), 0, child))
    if not versions:
        raise typer.BadParameter(f"no versioned {role} artifacts under {root}")
    return max(versions, key=lambda entry: (entry[0], entry[1]))[2]


def _evaluation_songs(context: Context) -> tuple[dict[str, Path], list[Path], dict[str, Path]]:
    manifest_path = context.paths.dataset_dir / remote_common.DATASET_MANIFEST_NAME
    if not manifest_path.is_file():
        raise typer.BadParameter(f"dataset manifest is missing: {manifest_path}")
    manifest = load_json_strict(manifest_path, max_bytes=8 << 20)
    dataset_dir = context.paths.dataset_dir
    songs: dict[str, Path] = {}
    song_languages: dict[str, str] = {}
    for record in manifest.get("test_singing", []):
        path = ensure_within(dataset_dir, record["path"])
        if not path.is_file():
            raise typer.BadParameter(f"fixed test song is missing: {path}")
        songs[path.stem] = path
        language, separator, _ = str(record.get("source", "")).partition("/")
        if separator:
            song_languages[path.stem] = language
    target_references: list[Path] = []
    references_by_language: dict[str, Path] = {}
    for record in manifest.get("files", []):
        if record.get("split") != "val":
            continue
        path = ensure_within(dataset_dir, record["path"])
        if not path.is_file():
            raise typer.BadParameter(f"held-out target reference is missing: {path}")
        target_references.append(path)
        language, separator, _ = str(record.get("source", "")).partition("/")
        if separator:
            references_by_language.setdefault(language, path)
    if not songs:
        raise typer.BadParameter("the dataset has no fixed singing test set")
    target_references_by_song = {
        song: references_by_language[language]
        for song, language in song_languages.items()
        if language in references_by_language
    }
    return songs, target_references, target_references_by_song


@app.command("evaluate")
def evaluate(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    infer_dir: Annotated[
        Path | None,
        typer.Option("--infer-dir", help="Inference artifact with step_<n> dirs (default: latest)."),
    ] = None,
    output: Annotated[Path | None, typer.Option("--output", help="Report output directory.")] = None,
) -> None:
    """Run the four-dimensional singing evaluation and write all comparison reports."""
    from ddsp_auto_trainer import evaluation as evaluation_module

    context = _load_context(config)
    if infer_dir is None:
        state = _load_state(context)
        record = state.data.get("outputs", {}).get("infer")
        if isinstance(record, dict) and isinstance(record.get("output_dir"), str):
            source = Path(record["output_dir"])
        else:
            source = _latest_artifact(context, "infer")
    else:
        source = infer_dir
    checkpoints = evaluation_module.discover_checkpoint_audio(source)
    songs, target_references, target_references_by_song = _evaluation_songs(context)
    destination = (
        output if output is not None else ensure_within(context.work_dir / "evaluation", Path(source.name))
    )
    report = evaluation_module.evaluate_checkpoints(
        project=context.config.project.name,
        checkpoints=checkpoints,
        reference_songs=songs,
        target_reference_paths=target_references,
        target_references_by_song=target_references_by_song,
        output_dir=destination,
        evaluation=context.config.evaluation.model_dump(mode="json"),
        sample_rate=context.config.audio.sampling_rate,
        f0_min=context.config.data.f0_min,
        f0_max=context.config.data.f0_max,
    )
    typer.echo(f"evaluation reports: {destination}")
    for entry in report["ranking"]:
        typer.echo(
            f"  rank {entry['rank']}: {entry['checkpoint']} (step {entry['step']}) "
            f"overall={entry['overall_score']:.4f}"
        )
