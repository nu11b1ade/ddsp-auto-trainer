"""Exact-resume DDSP-SVC 6.3 training loop for a Kaggle GPU kernel.

Unlike the official ``reflow/solver.py`` loop this runner persists *everything*
needed to continue bit-identically after a Kaggle wall-clock stop:

* model weights, the full chained Muon + AdamW optimizer state, the ``StepLR``
  scheduler, the AMP ``GradScaler`` and all Python/NumPy/Torch CPU+CUDA RNG states;
* the exact epoch / batch cursor, with a deterministic (SHA-256 keyed) epoch
  permutation that does not depend on Python's salted ``hash`` or on how many
  batches an earlier process already consumed;
* ``resume_latest.pt`` is only ever written atomically and is loadable with
  ``torch.load(..., weights_only=True)`` (optimizer ``set`` fields are stored as
  sorted lists).

The scheduler is created *before* the optimizer state is restored (PyTorch
captures ``base_lrs`` at construction), and it is stepped only when the optimizer
really updated — a skipped AMP step never desynchronises the LR schedule.

Base-model hard gate: a fresh run must load the SHA-256-pinned base checkpoint with
``strict=True`` and reproduce the pinned state-dict digest *before* step 1 (never silently
training from scratch); a resumed run must carry the same verified ``base_state_dict_sha256``.
The lineage is recorded in ``training_summary.json``, ``run_manifest.json`` and every
``resume_latest.pt``. A resume may cross GPU tiers (Colab L4 <-> T4); the tier is recorded.

Optimizer-stripped milestone checkpoints are written for the fixed singing test
set evaluation; milestone inference is isolated so a failing/memory-hungry
inference can never lose trained checkpoints.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import stat
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .. import local_infer
from ..security import ensure_within, open_exclusive_temp, sha256_file
from . import common

log = logging.getLogger(__name__)
#: Set when the bundled runner module is loaded (after dependency bootstrap) so the wall-clock
#: budget covers dataset/checkpoint/pretrain setup, not just the optimizer loop.
RUNNER_STARTED_AT = time.monotonic()
PROCESS_START_ENV = "DDSP_PROCESS_START_MONOTONIC"
#: A training run that cannot buy at least this much optimizer time must fail before
#: touching the loop rather than start a checkpoint-only session.
MIN_OPTIMIZER_SECONDS = 60.0

RESUME_FILENAME = common.RESUME_CHECKPOINT_NAME
MILESTONE_PREFIX = "model_"
RESUME_KIND = "train_resume"
MILESTONE_KIND = "milestone"
MAX_MILESTONE_COUNT = 64


def scaled_export_headroom_seconds(
    max_wall_minutes: float,
    *,
    export_headroom_minutes: float = 10.0,
) -> float:
    """Seconds reserved for checkpointing/export, scaled down for short plans.

    A fixed 10-minute headroom would leave an 8-minute training plan with zero seconds of
    real work. The safety margin therefore scales down with the plan, but never below 30 s.
    """
    wall = float(max_wall_minutes)
    safety_margin = min(10.0, max(0.5, wall * 0.2))
    return min(float(export_headroom_minutes), safety_margin) * 60.0


def scaled_training_wall_seconds(
    max_wall_minutes: float,
    *,
    elapsed_seconds: float = 0.0,
    export_headroom_minutes: float = 10.0,
) -> float:
    """Remaining optimizer-loop seconds after a *scaled* export/checkpoint headroom."""
    return max(
        0.0,
        float(max_wall_minutes) * 60.0
        - float(elapsed_seconds)
        - scaled_export_headroom_seconds(max_wall_minutes, export_headroom_minutes=export_headroom_minutes),
    )


def process_started_at() -> float | None:
    """Monotonic timestamp of the embedding Colab entry process, if it exported one.

    The entry sets this before dependency/pretrain bootstrap, giving the runner one
    absolute clock that covers *all* setup — not just the phases it can observe itself.
    """
    raw = os.environ.get(PROCESS_START_ENV)
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise TrainError(f"{PROCESS_START_ENV} must be a number") from exc
    if not math.isfinite(value):
        raise TrainError(f"{PROCESS_START_ENV} must be finite")
    return value


def bootstrap_elapsed_seconds() -> float:
    """Seconds spent before the embedded runner started (dependency/pretrain bootstrap)."""
    raw = os.environ.get("DDSP_BOOTSTRAP_ELAPSED_SECONDS", "0") or "0"
    try:
        value = float(raw)
    except ValueError as exc:
        raise TrainError("DDSP_BOOTSTRAP_ELAPSED_SECONDS must be a number") from exc
    return max(0.0, value)


def training_wall_seconds(
    max_wall_minutes: float,
    *,
    started_at: float,
    now: float | None = None,
    export_headroom_minutes: float = 10.0,
) -> float:
    """Remaining optimizer seconds after runner setup *and* any observed bootstrap.

    When the embedding entry exported its process clock, ``started_at`` already anchors
    to it and the legacy bootstrap env must not be added a second time.
    """
    current = time.monotonic() if now is None else float(now)
    legacy = 0.0 if process_started_at() is not None else bootstrap_elapsed_seconds()
    return scaled_training_wall_seconds(
        max_wall_minutes,
        elapsed_seconds=(current - started_at) + legacy,
        export_headroom_minutes=export_headroom_minutes,
    )


def absolute_wall_deadline(
    max_wall_minutes: float,
    *,
    run_started_at: float,
    export_headroom_minutes: float = 10.0,
) -> float:
    """One fixed monotonic deadline covering bootstrap, setup and optimizer work."""
    return (
        float(run_started_at)
        + float(max_wall_minutes) * 60.0
        - scaled_export_headroom_seconds(max_wall_minutes, export_headroom_minutes=export_headroom_minutes)
    )


def ensure_optimizer_window(
    wall_deadline: float | None,
    *,
    now: float | None = None,
    min_optimizer_seconds: float = MIN_OPTIMIZER_SECONDS,
) -> None:
    """Fail closed when setup consumed the budget before the first optimizer update."""
    if wall_deadline is None:
        return
    current = time.monotonic() if now is None else float(now)
    remaining = float(wall_deadline) - current
    if remaining < float(min_optimizer_seconds):
        raise TrainError(
            f"only {remaining:.1f}s of optimizer time remain before the absolute wall deadline "
            f"(minimum {float(min_optimizer_seconds):.1f}s); refusing to start a checkpoint-only "
            "training loop"
        )


class TrainError(common.RemoteError):
    """Training cannot continue safely (invalid input, non-finite state, ...)."""


def directory_bytes(root: str | os.PathLike[str]) -> int:
    """Total regular-file bytes below ``root`` (no symlink following)."""
    total = 0
    base = Path(root)
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        for name in dirnames:
            if (Path(dirpath) / name).is_symlink():
                raise TrainError(f"output directory contains a symlinked directory: {dirpath}/{name}")
        for name in filenames:
            path = Path(dirpath) / name
            info = os.lstat(path)
            if not stat.S_ISREG(info.st_mode):
                raise TrainError(f"output directory contains a non-regular file: {path}")
            total += int(info.st_size)
    return total


# ---------------------------------------------------------------------------
# Deterministic batching
# ---------------------------------------------------------------------------


def epoch_order(dataset_size: int, seed: int, epoch: int) -> list[int]:
    """Deterministic permutation keyed by ``(seed, epoch, index)`` via SHA-256."""
    if dataset_size <= 0:
        raise TrainError("dataset is empty")
    if epoch < 0:
        raise TrainError("epoch must be non-negative")
    keyed = [
        (hashlib.sha256(f"{seed}\x1f{epoch}\x1f{index}".encode()).digest(), index)
        for index in range(dataset_size)
    ]
    keyed.sort()
    return [index for _, index in keyed]


class DeterministicBatchSampler:
    """Batch sampler over the deterministic epoch permutation, optionally starting mid-epoch."""

    def __init__(self, dataset_size: int, batch_size: int, seed: int, epoch: int, start_batch: int = 0):
        if batch_size < 1:
            raise TrainError("batch_size must be >= 1")
        order = epoch_order(dataset_size, seed, epoch)
        self.batches = [order[start : start + batch_size] for start in range(0, dataset_size, batch_size)]
        if not 0 <= start_batch <= len(self.batches):
            raise TrainError(f"start_batch {start_batch} outside [0, {len(self.batches)}]")
        self.start_batch = start_batch
        self.epoch = epoch

    @property
    def total_batches(self) -> int:
        return len(self.batches)

    def __iter__(self):
        yield from self.batches[self.start_batch :]

    def __len__(self) -> int:
        return len(self.batches) - self.start_batch


class FeatureClipDataset:
    """Stochastic random-crop dataset backed by the validated six-stream feature tree.

    It deliberately replaces upstream ``reflow.data_loaders.AudioDataset``: that class loads
    ``pitch_aug_dict.npy`` with ``allow_pickle=True``. We consume the validated JSON mapping
    instead (``allow_pickle=False`` for every array) while reproducing upstream's exact crop,
    augmentation and ``aug_shift`` semantics inside the training RNG stream.
    """

    def __init__(
        self,
        manifest: Mapping[str, Any],
        root: str | os.PathLike[str],
        *,
        crop_len: int,
        n_spk: int,
        use_aug: bool = True,
    ) -> None:
        import json

        splits = manifest.get("splits")
        if not isinstance(splits, Mapping) or not isinstance(splits.get("train"), Mapping):
            raise TrainError("preprocess manifest has no train split")
        clips = splits["train"].get("clips")
        if not isinstance(clips, Mapping) or not clips:
            raise TrainError("preprocess train split has no clips")
        self.root = Path(root) / "train"
        self.crop_len = int(crop_len)
        self.n_spk = int(n_spk)
        self.use_aug = bool(use_aug)
        self.paths = sorted(str(rel) for rel in clips)
        self.frames = {str(rel): int(clips[rel]["frames"]) for rel in clips}
        pitch_path = Path(root) / common.PITCH_AUG_JSON
        payload = json.loads(pitch_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping) or not isinstance(payload.get("train"), Mapping):
            raise TrainError("pitch_aug_dict.json has no train mapping")
        self.pitch_aug = {str(rel): float(value) for rel, value in payload["train"].items()}
        if set(self.pitch_aug) != set(self.paths):
            raise TrainError("pitch_aug_dict.json train keys do not match the feature clips")

    def __len__(self) -> int:
        return len(self.paths)

    def _array(self, stream: str, rel: str) -> Any:
        import numpy as np

        array = np.load(self.root / stream / f"{rel}.npy", allow_pickle=False)
        if array.shape[0] != self.frames[rel]:
            raise TrainError(f"{stream}/{rel}: on-disk length changed after validation")
        return array

    def _spk_id(self, rel: str) -> int:
        import re

        if self.n_spk <= 1:
            return 1
        first = re.split(r"_|-", str(Path(rel).parent), maxsplit=2)[0]
        spk = int(first) if first.isdigit() else 0
        if spk < 1 or spk > self.n_spk:
            raise TrainError(f"multi-speaker training: invalid speaker id in {rel!r}")
        return spk

    def __getitem__(self, index: int) -> dict[str, Any]:
        import random

        import torch

        rel = self.paths[index]
        frame_len = self.frames[rel]
        if frame_len < self.crop_len:
            raise TrainError(f"{rel}: {frame_len} frames < crop_len {self.crop_len}")
        # Training-time stochastic augmentation; not a cryptographic RNG.
        start = random.randint(0, frame_len - self.crop_len)  # noqa: S311
        aug = random.choice([True, False]) and self.use_aug  # noqa: S311
        keyshift = self.pitch_aug[rel] if aug else 0.0
        units = torch.from_numpy(self._array("units", rel)[start : start + self.crop_len]).float()
        mel = torch.from_numpy(
            self._array("aug_mel" if aug else "mel", rel)[start : start + self.crop_len]
        ).float()
        volume = torch.from_numpy(
            self._array("aug_vol" if aug else "volume", rel)[start : start + self.crop_len]
        ).float()
        f0 = torch.from_numpy(self._array("f0", rel)[start : start + self.crop_len]).float()
        f0 = f0 * (2.0 ** (keyshift / 12.0))
        return {
            "units": units,
            "mel": mel,
            "f0": f0.unsqueeze(-1) if f0.ndim == 1 else f0,
            "volume": volume.unsqueeze(-1) if volume.ndim == 1 else volume,
            "spk_id": torch.tensor([self._spk_id(rel)], dtype=torch.long),
            "aug_shift": torch.tensor([[keyshift]], dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Loop configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopConfig:
    project: str
    config_fingerprint: str
    feature_content_sha256: str
    dataset_size: int
    batch_size: int
    seed: int
    max_steps: int
    interval_val: int
    interval_log: int
    milestones: tuple[int, ...]
    lr: float
    decay_step: int
    gamma: float
    weight_decay: float
    lambda_ddsp: float
    t_start: float
    amp_dtype: str
    infer_step: int
    infer_method: str
    max_wall_seconds: float | None = None
    #: Kaggle persists only ~20 GiB of kernel output; checkpoints *and* milestone eval audio
    #: count toward it, so accounting is in bytes rather than a checkpoint count.
    output_budget_bytes: int = 20 << 30
    #: Verified base-model lineage written into every resume checkpoint.
    base_state_dict_sha256: str | None = None
    initialized_from: str | None = None

    def validate(self) -> None:
        if self.batch_size < 1 or self.max_steps < 1 or self.interval_val < 1:
            raise TrainError("batch_size/max_steps/interval_val must be positive")
        if self.lr <= 0 or self.decay_step < 1 or not 0 < self.gamma <= 1:
            raise TrainError("invalid LR schedule")
        if self.amp_dtype not in {"fp16", "fp32"}:
            raise TrainError("amp_dtype must be fp16 or fp32")
        if self.output_budget_bytes < (1 << 30):
            raise TrainError("output_budget_bytes must be at least 1 GiB")
        if not self.milestones or any(step <= 0 for step in self.milestones):
            raise TrainError("milestones must be a non-empty list of positive steps")
        if list(self.milestones) != sorted(set(self.milestones)):
            raise TrainError("milestones must be strictly increasing")
        if self.milestones[-1] > self.max_steps:
            raise TrainError("milestones must be <= max_steps")
        if len(self.milestones) > MAX_MILESTONE_COUNT:
            raise TrainError("too many milestone checkpoints")


def loop_config_from_spec(
    spec: Mapping[str, Any], *, feature_content_sha256: str, dataset_size: int
) -> LoopConfig:
    train = common.spec_section(spec, "train")
    seeds = common.spec_section(spec, "seeds")
    seed = seeds.get("train")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise common.RemoteSpecError("seeds.train must be a non-negative integer")
    milestones = train.get("milestones")
    if not isinstance(milestones, (list, tuple)) or not all(
        isinstance(step, int) and not isinstance(step, bool) for step in milestones
    ):
        raise common.RemoteSpecError("train.milestones must be a list of integers")
    cfg = LoopConfig(
        project=str(spec["project"]),
        config_fingerprint=str(spec["config_fingerprint"]),
        feature_content_sha256=feature_content_sha256,
        dataset_size=dataset_size,
        batch_size=int(train["batch_size"]),
        seed=seed,
        max_steps=int(train["max_steps"]),
        interval_val=int(train["interval_val"]),
        interval_log=int(train["interval_log"]),
        milestones=tuple(int(step) for step in milestones),
        lr=float(train["lr"]),
        decay_step=int(train["decay_step"]),
        gamma=float(train["gamma"]),
        weight_decay=float(train.get("weight_decay", 0.1)),
        lambda_ddsp=float(train["lambda_ddsp"]),
        t_start=float(spec["model"]["t_start"]),
        amp_dtype=str(train["amp_dtype"]),
        infer_step=int(train["infer_step"]),
        infer_method=str(train["infer_method"]),
        max_wall_seconds=(
            None if train.get("max_wall_minutes") is None else float(train["max_wall_minutes"]) * 60.0
        ),
        output_budget_bytes=int(train.get("output_budget_bytes", 20 << 30)),
    )
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------
# Checkpoint (de)serialization
# ---------------------------------------------------------------------------


def model_state_cpu(model: Any) -> dict[str, Any]:
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def schedule_lr(base_lr: float, gamma: float, decay_step: int, completed_steps: int) -> float:
    """LR after ``completed_steps`` optimizer updates (matches StepLR's multiplicative schedule)."""
    if completed_steps <= 0:
        return base_lr
    exponent = completed_steps // decay_step
    return base_lr * gamma**exponent


def save_weights_only_payload(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> str:
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = open_exclusive_temp(target, "wb")
    try:
        with handle:
            torch.save(dict(payload), handle)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return sha256_file(target)


def milestone_payload(model: Any, cfg: LoopConfig, step: int) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": MILESTONE_KIND,
        "project": cfg.project,
        "config_fingerprint": cfg.config_fingerprint,
        "feature_content_sha256": cfg.feature_content_sha256,
        "global_step": step,
        "model": model_state_cpu(model),
    }


def build_resume_payload(
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    *,
    cfg: LoopConfig,
    global_step: int,
    completed_steps: int,
    next_epoch: int,
    next_batch: int,
    stop_reason: str,
) -> dict[str, Any]:
    import torch

    return {
        "schema_version": 1,
        "kind": RESUME_KIND,
        "project": cfg.project,
        "config_fingerprint": cfg.config_fingerprint,
        "feature_content_sha256": cfg.feature_content_sha256,
        "dataset_size": cfg.dataset_size,
        "batch_size": cfg.batch_size,
        "global_step": int(global_step),
        "completed_steps": int(completed_steps),
        "next_epoch": int(next_epoch),
        "next_batch": int(next_batch),
        "stop_reason": str(stop_reason),
        "amp_dtype": cfg.amp_dtype,
        "base_model_verified": cfg.base_state_dict_sha256 is not None,
        "initialized_from": cfg.initialized_from,
        "base_state_dict_sha256": cfg.base_state_dict_sha256,
        "torch_version": str(torch.__version__),
        "runtime": common.runtime_environment(),
        "model": model_state_cpu(model),
        "optimizer": common.to_weights_only_safe(optimizer.state_dict()),
        "scheduler": common.to_weights_only_safe(scheduler.state_dict()),
        "scaler": dict(scaler.state_dict()),
        "rng": common.capture_rng_state(),
    }


def load_resume_payload(path: str | os.PathLike[str]) -> dict[str, Any]:
    payload = common.load_weights_only(path)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise TrainError("resume checkpoint is not a schema_version 1 mapping")
    if payload.get("kind") != RESUME_KIND:
        raise TrainError("resume checkpoint has the wrong kind")
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "runtime"):
        if not isinstance(payload.get(key), dict):
            raise TrainError(f"resume checkpoint is missing {key!r}")
    for key in ("project", "config_fingerprint", "feature_content_sha256"):
        if not isinstance(payload.get(key), str):
            raise TrainError(f"resume checkpoint is missing {key!r}")
    for key in ("global_step", "completed_steps", "next_epoch", "next_batch", "dataset_size"):
        value = payload.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise TrainError(f"resume checkpoint {key!r} is invalid")
    if payload["completed_steps"] > payload["global_step"]:
        raise TrainError("resume checkpoint has more optimizer updates than batches")
    return payload


def verify_base_model(
    network: Any, pretrain_info: Mapping[str, Any], pins: Mapping[str, Any]
) -> dict[str, Any]:
    """Fresh-run hard gate: pinned base checkpoint -> ``strict=True`` load -> digest match.

    Raises :class:`TrainError` on a missing/tampered checkpoint, a missing or malformed
    expected digest, a strict-load mismatch or a post-load digest mismatch.
    """
    expected = pretrain_info.get("state_dict_sha256")
    if not common.is_sha256_hex(expected):
        raise TrainError("pretrain state_dict_sha256 is missing/invalid; refusing to train from scratch")
    path = Path(str(pretrain_info.get("base_checkpoint") or ""))
    if not str(pretrain_info.get("base_checkpoint") or "") or not path.is_file() or path.is_symlink():
        raise TrainError("base checkpoint (model_0.pt) is missing; refusing to train from scratch")
    try:
        pin = common.base_checkpoint_pin(pins)
        common.verify_sha256(path, pin["sha256"], expected_size=pin["size"])
        base = common.load_weights_only(path)
    except Exception as exc:
        raise TrainError(f"base checkpoint failed verification: {type(exc).__name__}: {exc}") from exc
    if not isinstance(base, dict) or not isinstance(base.get("model"), Mapping):
        raise TrainError("base checkpoint is missing its model state")
    try:
        network.load_state_dict(base["model"], strict=True)
    except Exception as exc:
        raise TrainError(f"base checkpoint does not load strictly into Unit2Wav: {exc}") from exc
    digest = common.state_dict_digest(network.state_dict())
    if digest != expected:
        raise TrainError(f"post-load state_dict digest {digest} != pinned {expected}")
    log.info("base model verified (state_dict_sha256=%s)", digest)
    return {
        "base_model_verified": True,
        "initialized_from": "pretrain",
        "base_state_dict_sha256": digest,
        "base_checkpoint_sha256": pin["sha256"],
    }


def verify_resume_lineage(
    resume: Mapping[str, Any],
    pretrain_info: Mapping[str, Any],
    *,
    amp_dtype: str,
    expected_prev_step: int | None = None,
) -> dict[str, Any]:
    """Resume hard gate: verified base lineage, AMP dtype and step. GPU tier may change."""
    expected = pretrain_info.get("state_dict_sha256")
    if not common.is_sha256_hex(expected):
        raise TrainError("pretrain state_dict_sha256 is missing/invalid; cannot verify resume lineage")
    if resume.get("base_model_verified") is not True or resume.get("base_state_dict_sha256") != expected:
        raise TrainError("resume checkpoint was not trained from the verified base model of this run")
    if resume.get("amp_dtype") != amp_dtype:
        raise TrainError(f"resume checkpoint amp_dtype {resume.get('amp_dtype')!r} != {amp_dtype!r}")
    step = resume.get("global_step")
    if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
        raise TrainError("resume checkpoint global_step must be > 0")
    if expected_prev_step is not None and step != expected_prev_step:
        raise TrainError(f"resume checkpoint global_step {step} != expected {expected_prev_step}")
    runtime = resume.get("runtime") if isinstance(resume.get("runtime"), Mapping) else {}
    return {
        "base_model_verified": True,
        "initialized_from": "resume",
        "resumed_from_step": step,
        "resumed_from_gpu": runtime.get("gpu"),
        "base_state_dict_sha256": expected,
    }


def _verify_schedule(optimizer: Any, scheduler: Any, cfg: LoopConfig, completed_steps: int) -> None:
    expected_last_epoch = completed_steps
    if int(scheduler.last_epoch) != expected_last_epoch:
        raise TrainError(
            f"scheduler last_epoch {scheduler.last_epoch} != {expected_last_epoch} "
            f"for {completed_steps} completed updates"
        )
    expected = schedule_lr(cfg.lr, cfg.gamma, cfg.decay_step, completed_steps)
    for index, group in enumerate(optimizer.param_groups):
        actual = float(group["lr"])
        base = float(scheduler.base_lrs[index]) if index < len(scheduler.base_lrs) else expected
        if not math.isclose(base, cfg.lr, rel_tol=1e-12):
            raise TrainError("scheduler base_lr does not match the configured learning rate")
        if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-12):
            raise TrainError(
                f"optimizer LR {actual} does not match schedule {expected} at step {completed_steps}"
            )


def prepare_training(
    model: Any,
    cfg: LoopConfig,
    *,
    device: str,
    resume: Mapping[str, Any] | None = None,
    optimizer_factory: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any, Any]:
    """Create optimizer/scheduler/scaler, then restore the checkpoint (scheduler first)."""
    import torch
    from torch.optim.lr_scheduler import StepLR

    completed = int(resume["completed_steps"]) if resume else 0
    if resume is not None:
        if resume["project"] != cfg.project or resume["config_fingerprint"] != cfg.config_fingerprint:
            raise TrainError("resume checkpoint belongs to a different project/configuration")
        if resume["feature_content_sha256"] != cfg.feature_content_sha256:
            raise TrainError("resume checkpoint was trained on different features")
        if resume["dataset_size"] != cfg.dataset_size:
            raise TrainError("resume checkpoint was trained on a different dataset size")
        runtime_errors = common.runtime_compatibility_errors(resume.get("runtime"))
        if runtime_errors:
            raise TrainError(
                "resume checkpoint runtime snapshot is incompatible: " + "; ".join(runtime_errors)
            )
        model.load_state_dict(resume["model"], strict=True)
    model.to(device)

    if optimizer_factory is None:
        from optimizer.muon import Muon_AdamW

        def factory(network: Any) -> Any:
            return Muon_AdamW(
                network,
                lr=cfg.lr,
                muon_args={"weight_decay": cfg.weight_decay},
                adamw_args={"weight_decay": 0},
            )

    else:
        factory = optimizer_factory
    optimizer = factory(model)
    for group in optimizer.param_groups:
        group["initial_lr"] = cfg.lr
        group["lr"] = schedule_lr(cfg.lr, cfg.gamma, cfg.decay_step, completed)
    scheduler = StepLR(
        optimizer,
        step_size=cfg.decay_step,
        gamma=cfg.gamma,
    )
    scaler = torch.amp.GradScaler(
        device="cuda" if device == "cuda" else "cpu", enabled=cfg.amp_dtype == "fp16"
    )
    if resume is not None:
        optimizer.load_state_dict(common.to_weights_only_safe(resume["optimizer"]))
        scheduler.load_state_dict(dict(resume["scheduler"]))
        scaler.load_state_dict(dict(resume["scaler"]))
        if int(scheduler.last_epoch) != completed:
            raise TrainError(f"resume scheduler last_epoch {scheduler.last_epoch} != {completed}")
        scheduler.last_epoch = completed
        common.restore_rng_state(resume["rng"])
    # Force the exact post-``completed`` schedule value. StepLR's relative decay only
    # updates on multiples of ``step_size``, so restoring its counter without restoring
    # the matching LR would silently drift when a checkpoint is resumed mid-epoch.
    for group in optimizer.param_groups:
        group["lr"] = schedule_lr(cfg.lr, cfg.gamma, cfg.decay_step, completed)
    _verify_schedule(optimizer, scheduler, cfg, completed)
    return optimizer, scheduler, scaler


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def gradients_are_finite(optimizer: Any) -> bool:
    import torch

    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                return False
    return True


def _move_batch(batch: Mapping[str, Any], device: str) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if hasattr(value, "to") else value
    return moved


def _forward_losses(
    model: Any,
    batch: Mapping[str, Any],
    *,
    vocoder: Any,
    cfg: LoopConfig,
    device: str,
) -> tuple[Any, Any]:
    import torch

    kwargs = {
        "aug_shift": batch["aug_shift"],
        "vocoder": vocoder,
        "gt_spec": batch["mel"].float(),
        "infer": False,
        "t_start": cfg.t_start,
    }
    if cfg.amp_dtype == "fp16":
        with torch.amp.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16):
            return model(batch["units"], batch["f0"], batch["volume"], batch["spk_id"], **kwargs)
    return model(batch["units"].float(), batch["f0"], batch["volume"], batch["spk_id"], **kwargs)


def _run_hook_isolated(
    hook: Callable[[int, Path], Any] | None,
    step: int,
    checkpoint_path: Path,
    model: Any,
) -> str:
    """Run milestone inference without letting it perturb RNG state or training mode."""
    if hook is None:
        return "skipped"
    rng_state = common.capture_rng_state()
    was_training = bool(getattr(model, "training", True))
    try:
        hook(step, checkpoint_path)
        return "ok"
    except Exception as exc:
        log.exception("milestone inference failed at step %d", step)
        return f"{type(exc).__name__}: {exc}"
    finally:
        common.restore_rng_state(rng_state)
        if hasattr(model, "train"):
            model.train(was_training)
        try:  # type: ignore[attr-defined]
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            log.debug("torch.cuda.empty_cache failed after milestone inference", exc_info=True)


def train_loop(
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    dataset: Any,
    *,
    cfg: LoopConfig,
    output_dir: str | os.PathLike[str],
    vocoder: Any = None,
    resume: Mapping[str, Any] | None = None,
    on_milestone: Callable[[int, Path], Any] | None = None,
    wall_clock_check: Callable[[], bool] | None = None,
    wall_deadline: float | None = None,
    min_optimizer_seconds: float = MIN_OPTIMIZER_SECONDS,
) -> dict[str, Any]:
    """Run until ``cfg.max_steps`` (absolute) or the wall-clock budget; always checkpoint."""
    import torch
    from torch.utils.data import DataLoader

    cfg.validate()
    if len(dataset) != cfg.dataset_size:
        raise TrainError(f"dataset has {len(dataset)} clips, checkpoint expects {cfg.dataset_size}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    global_step = int(resume["global_step"]) if resume else 0
    completed_steps = int(resume["completed_steps"]) if resume else 0
    start_global_step = global_step
    start_completed_steps = completed_steps
    epoch = int(resume["next_epoch"]) if resume else 0
    start_batch = int(resume["next_batch"]) if resume else 0
    if resume is not None and int(resume["batch_size"]) != cfg.batch_size:
        raise TrainError("resume checkpoint was produced with a different batch size")
    saved_milestones: set[int] = set()
    milestone_set = set(cfg.milestones)
    milestone_hook_results: dict[int, str] = {}
    stats = {"skipped_nan_ddsp": 0, "skipped_amp_nonfinite": 0, "optimizer_updates": completed_steps}
    deadline = wall_deadline
    if deadline is None and cfg.max_wall_seconds is not None:
        deadline = time.monotonic() + cfg.max_wall_seconds

    def _enforce_output_budget() -> None:
        total = directory_bytes(output)
        if total > cfg.output_budget_bytes:
            raise TrainError(
                f"kernel output is {total} bytes, exceeding the {cfg.output_budget_bytes}-byte "
                "budget (checkpoints + milestone evaluation audio)"
            )

    def _save_resume(*, next_epoch: int, next_batch: int, reason: str) -> Path:
        payload = build_resume_payload(
            model,
            optimizer,
            scheduler,
            scaler,
            cfg=cfg,
            global_step=global_step,
            completed_steps=completed_steps,
            next_epoch=next_epoch,
            next_batch=next_batch,
            stop_reason=reason,
        )
        target = output / RESUME_FILENAME
        save_weights_only_payload(target, payload)
        log.info(
            "resume checkpoint saved: step=%d updates=%d cursor=(%d,%d) reason=%s",
            global_step,
            completed_steps,
            next_epoch,
            next_batch,
            reason,
        )
        _enforce_output_budget()
        return target

    def _save_milestone(
        step: int,
        *,
        next_epoch: int,
        next_batch: int,
        publish_resume: bool = True,
        defer_hook: bool = False,
    ) -> None:
        if step in saved_milestones:
            return
        # The resumable checkpoint must hit disk before milestone inference: a long or OOM-prone
        # synthesis run must never be the difference between keeping and losing trained weights.
        if publish_resume:
            _save_resume(next_epoch=next_epoch, next_batch=next_batch, reason="milestone")
        target = output / f"{MILESTONE_PREFIX}{step}.pt"
        save_weights_only_payload(target, milestone_payload(model, cfg, step))
        saved_milestones.add(step)
        if defer_hook:
            # The checkpoint is on disk; inline synthesis would consume the minimum
            # optimizer window reserved by the absolute wall deadline.
            milestone_hook_results[step] = "deferred_tight_budget"
        else:
            milestone_hook_results[step] = _run_hook_isolated(on_milestone, step, target, model)
        log.info("milestone checkpoint saved: %s (inference %s)", target.name, milestone_hook_results[step])
        _enforce_output_budget()

    model.train()
    if resume is None:
        # step_0 is the base-model baseline: it must always exist for later checkpoint comparison.
        # Its inference hook is deferred when the remaining absolute budget cannot also spare
        # the minimum optimizer window plus a synthesis allowance.
        defer_step_zero_hook = (
            wall_deadline is not None
            and (wall_deadline - time.monotonic()) < float(min_optimizer_seconds) + 60.0
        )
        _save_milestone(
            0,
            next_epoch=0,
            next_batch=0,
            defer_hook=defer_step_zero_hook,
        )
        if wall_deadline is not None and global_step < cfg.max_steps:
            # Step-0 checkpointing may have consumed the admitted window; never exit with
            # zero optimizer updates after a run that passed the pre-loop floor.
            ensure_optimizer_window(
                wall_deadline,
                min_optimizer_seconds=min_optimizer_seconds,
            )

    stop_reason = "max_steps"
    stopped = False
    checkpoint_path = output / RESUME_FILENAME
    while global_step < cfg.max_steps and not stopped:
        if deadline is not None and time.monotonic() >= deadline:
            stop_reason = "wall_clock"
            checkpoint_path = _save_resume(next_epoch=epoch, next_batch=start_batch, reason=stop_reason)
            break
        sampler = DeterministicBatchSampler(
            len(dataset), cfg.batch_size, cfg.seed, epoch, start_batch=start_batch
        )
        total_batches = sampler.total_batches
        # Dedicated generator: constructing a mid-epoch iterator must never advance the global
        # CPU RNG stream that the resume checkpoint restores.
        loader_generator = torch.Generator()
        loader_generator.manual_seed(common.derive_seed(cfg.seed, "dataloader", epoch))
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=0,  # worker processes would hide the Python RNG used by AudioDataset
            pin_memory=False,
            generator=loader_generator,
        )
        iterator = iter(loader)
        current_batch = start_batch
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                stop_reason = "wall_clock"
                start_batch = current_batch
                checkpoint_path = _save_resume(next_epoch=epoch, next_batch=current_batch, reason=stop_reason)
                stopped = True
                break
            try:
                batch = next(iterator)
            except StopIteration:
                break
            global_step += 1
            optimizer.zero_grad(set_to_none=True)
            data = _move_batch(batch, str(next(model.parameters()).device))
            ddsp_loss, reflow_loss = _forward_losses(
                model, data, vocoder=vocoder, cfg=cfg, device=str(next(model.parameters()).device)
            )
            ddsp_value = float(ddsp_loss.detach())
            reflow_value = float(reflow_loss.detach())
            if math.isnan(ddsp_value):
                stats["skipped_nan_ddsp"] += 1
                optimizer.zero_grad(set_to_none=True)
            elif math.isnan(reflow_value):
                raise TrainError(f"NaN reflow loss at global step {global_step}")
            else:
                loss = cfg.lambda_ddsp * ddsp_loss + reflow_loss
                if cfg.amp_dtype == "fp16":
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if gradients_are_finite(optimizer):
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()
                        completed_steps += 1
                    else:
                        stats["skipped_amp_nonfinite"] += 1
                        scaler.step(optimizer)  # GradScaler sees found_inf and skips
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    loss.backward()
                    if not gradients_are_finite(optimizer):
                        raise TrainError(f"non-finite gradients at global step {global_step}")
                    optimizer.step()
                    scheduler.step()
                    completed_steps += 1
                stats["optimizer_updates"] = completed_steps
                if global_step % cfg.interval_log == 0:
                    log.info(
                        "step %d | epoch %d batch %d/%d | lr %.6g | loss %.4f (ddsp %.4f, reflow %.4f)",
                        global_step,
                        epoch,
                        current_batch + 1,
                        total_batches,
                        float(optimizer.param_groups[0]["lr"]),
                        ddsp_value + reflow_value,
                        ddsp_value,
                        reflow_value,
                    )

            after = current_batch + 1
            cursor_epoch, cursor_batch = (epoch + 1, 0) if after >= total_batches else (epoch, after)
            if global_step in milestone_set:
                _save_milestone(global_step, next_epoch=cursor_epoch, next_batch=cursor_batch)
            if global_step % cfg.interval_val == 0:
                _save_resume(next_epoch=cursor_epoch, next_batch=cursor_batch, reason="interval")
            if global_step >= cfg.max_steps:
                stop_reason = "max_steps"
                epoch, start_batch = cursor_epoch, cursor_batch
                checkpoint_path = _save_resume(
                    next_epoch=cursor_epoch, next_batch=cursor_batch, reason=stop_reason
                )
                _save_milestone(
                    global_step,
                    next_epoch=cursor_epoch,
                    next_batch=cursor_batch,
                    publish_resume=False,
                )
                stopped = True
                break
            current_batch = after
        if not stopped:
            epoch += 1
            start_batch = 0
        if wall_clock_check is not None and wall_clock_check():
            stop_reason = "external_stop"
            checkpoint_path = _save_resume(next_epoch=epoch, next_batch=start_batch, reason=stop_reason)
            break

    if global_step > 0:
        _save_milestone(
            global_step,
            next_epoch=epoch,
            next_batch=start_batch,
            publish_resume=False,
        )
    if not checkpoint_path.is_file():
        checkpoint_path = _save_resume(next_epoch=epoch, next_batch=start_batch, reason=stop_reason)
    updates_in_run = completed_steps - start_completed_steps
    if cfg.max_steps > start_global_step and updates_in_run <= 0:
        # fp16 can legitimately skip every batch (non-finite gradients) while ``global_step``
        # still advances. Such a run must never be published as if it had trained.
        raise TrainError(
            "training run completed zero optimizer updates (all batches skipped or halted before "
            "any update); refusing to publish a no-op checkpoint"
        )
    return {
        "global_step": global_step,
        "completed_steps": completed_steps,
        "updates_in_run": updates_in_run,
        "stop_reason": stop_reason,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "milestones": sorted(saved_milestones),
        "milestone_inference": milestone_hook_results,
        "stats": stats,
        "final_epoch": epoch,
        "final_batch": start_batch,
    }


# ---------------------------------------------------------------------------
# Feature layout validation
# ---------------------------------------------------------------------------


def validate_feature_manifest(
    manifest: Mapping[str, Any],
    features_root: str | os.PathLike[str],
    *,
    project: str,
    config_fingerprint: str,
    crop_len: int,
    expected_source_dataset_manifest_sha256: str | None = None,
    expected_pretrain_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the extracted feature tree (structure + every stream's on-disk length + provenance)."""
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "preprocess":
        raise TrainError("invalid preprocess manifest")
    if manifest.get("project") != project:
        raise TrainError("preprocess manifest belongs to a different project")
    if manifest.get("config_fingerprint") != config_fingerprint:
        raise TrainError("preprocess manifest was built from a different configuration")
    if int(manifest.get("crop_len", -1)) != crop_len:
        raise TrainError("preprocess crop_len differs from this training configuration")
    provenance = (
        (
            "source_dataset_manifest_sha256",
            expected_source_dataset_manifest_sha256,
            "source dataset manifest",
        ),
        ("pretrain_manifest_sha256", expected_pretrain_manifest_sha256, "pretrain manifest"),
    )
    for field, expected, label in provenance:
        if expected is None:
            continue
        recorded = manifest.get(field)
        if not isinstance(recorded, str) or len(recorded) != 64:
            raise TrainError(f"preprocess manifest has no {field}; rebuild features from the current inputs")
        if recorded != expected:
            raise TrainError(
                f"preprocess manifest {label} SHA-256 does not match the current inputs; "
                "the dataset or pretrain assets changed after preprocessing"
            )
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise TrainError("preprocess manifest lists no files")
    listed = {str(entry.get("path")) for entry in files if isinstance(entry, dict)}
    root = Path(features_root)
    splits = manifest.get("splits")
    if not isinstance(splits, Mapping) or set(splits) != {"train", "val"}:
        raise TrainError("preprocess manifest must contain train and val splits")
    audio_json = common.load_json(root / common.PITCH_AUG_JSON, max_bytes=64 << 20)
    if not isinstance(audio_json, Mapping) or audio_json.get("schema_version") != 1:
        raise TrainError("pitch_aug_dict.json is invalid")
    summary: dict[str, Any] = {}
    for split in ("train", "val"):
        info = splits[split]
        if not isinstance(info, Mapping) or not isinstance(info.get("clips"), Mapping):
            raise TrainError(f"preprocess manifest split {split} is invalid")
        clips = info["clips"]
        if not clips:
            raise TrainError(f"preprocess split {split} has no clips")
        if info.get("store_dtype") not in {"fp16", "fp32"}:
            raise TrainError(f"preprocess split {split} has an invalid store_dtype")
        expected_keys = set(clips)
        dict_entries = audio_json.get(split)
        if not isinstance(dict_entries, Mapping) or set(dict_entries) != expected_keys:
            raise TrainError(f"pitch augmentation keys for {split} do not match the clips")
        for rel, clip in clips.items():
            if not isinstance(clip, Mapping):
                raise TrainError(f"invalid clip record {split}/{rel}")
            frames = clip.get("frames")
            if not isinstance(frames, int) or frames < crop_len:
                raise TrainError(f"{split}/{rel}: {frames!r} frames < crop_len {crop_len}")
            keyshift = dict_entries[rel]
            if not isinstance(keyshift, (int, float)) or isinstance(keyshift, bool):
                raise TrainError(f"{split}/{rel}: invalid pitch keyshift")
            if not -5.0001 <= float(keyshift) <= 5.0001:
                raise TrainError(f"{split}/{rel}: pitch keyshift outside [-5, 5]")
            if split == "val" and float(keyshift) != 0.0:
                raise TrainError(f"{split}/{rel}: validation keyshift must be 0")
            for kind in ("audio", "units", "mel", "aug_mel", "f0", "volume", "aug_vol"):
                suffix = ".wav" if kind == "audio" else ".npy"
                path = f"{split}/{kind}/{rel}{suffix}" if kind != "audio" else f"{split}/audio/{rel}"
                if path not in listed:
                    raise TrainError(f"preprocess manifest is missing {path}")
                target = ensure_within(root, path)
                if not target.is_file():
                    raise TrainError(f"extracted feature file is missing: {path}")
                if kind != "audio":
                    array = np.load(target, mmap_mode="r", allow_pickle=False)
                    if int(array.shape[0]) != frames:
                        raise TrainError(f"{path}: on-disk length {array.shape[0]} != {frames}")
        for dict_name in (common.PITCH_AUG_NPY, common.PITCH_AUG_JSON):
            relative_dict = f"{split}/{dict_name}"
            if relative_dict not in listed:
                raise TrainError(f"preprocess manifest is missing {relative_dict}")
            if not ensure_within(root, relative_dict).is_file():
                raise TrainError(f"extracted pitch augmentation file is missing: {relative_dict}")
        summary[split] = {"clips": len(clips), "store_dtype": info.get("store_dtype")}
    summary["crop_len"] = crop_len
    summary["content_sha256"] = manifest.get("content_sha256")
    return summary


def _resolve_features(spec: Mapping[str, Any], work_dir: Path) -> tuple[dict[str, Any], Path]:
    inputs = spec.get("inputs") or {}
    features_input = inputs.get("features") if isinstance(inputs, Mapping) else None
    if not isinstance(features_input, Mapping):
        raise common.RemoteSpecError("run spec inputs.features is required for training")
    dest = work_dir / "features"
    extracted = common.extract_features_archive(
        common.resolve_input_dir(spec, "features"),
        dest,
        expected_archive_sha256=features_input.get("archive_sha256"),
        expected_manifest_sha256=features_input.get("manifest_sha256"),
    )
    data = common.spec_section(spec, "data")
    inputs = spec.get("inputs") if isinstance(spec.get("inputs"), Mapping) else {}
    data_input = inputs.get("data") if isinstance(inputs, Mapping) else None
    pins = spec.get("pretrain_pins") if isinstance(spec.get("pretrain_pins"), Mapping) else {}
    expected_data_manifest = data_input.get("manifest_sha256") if isinstance(data_input, Mapping) else None
    expected_pretrain_manifest = pins.get("manifest_sha256") if isinstance(pins, Mapping) else None
    crop_len = int(data["duration"] * int(data["sampling_rate"]) / int(data["block_size"]))
    summary = validate_feature_manifest(
        extracted["manifest"],
        dest,
        project=str(spec["project"]),
        config_fingerprint=str(spec["config_fingerprint"]),
        crop_len=crop_len,
        expected_source_dataset_manifest_sha256=expected_data_manifest,
        expected_pretrain_manifest_sha256=expected_pretrain_manifest,
    )
    return {"extracted": extracted, "summary": summary}, dest


# ---------------------------------------------------------------------------
# Kernel entry point
# ---------------------------------------------------------------------------


def _optional_input(spec: Mapping[str, Any], name: str) -> Path | None:
    try:
        return common.resolve_input_dir(spec, name)
    except common.RemoteSpecError:
        return None


def _load_resume(spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    resume_dir = _optional_input(spec, "resume")
    if resume_dir is None:
        return None
    found = common.resolve_previous_checkpoint(resume_dir)
    if found is None:
        raise TrainError("resume input is mounted but contains no verified resume_latest.pt")
    path, run_manifest = found
    inputs = spec.get("inputs") or {}
    expected = (inputs.get("resume") or {}) if isinstance(inputs, Mapping) else {}
    expected_sha = expected.get("checkpoint_sha256") if isinstance(expected, Mapping) else None
    if expected_sha and sha256_file(path) != expected_sha:
        raise TrainError("mounted resume checkpoint does not match the SHA-256 pinned in the run spec")
    expected_manifest = expected.get("manifest_sha256") if isinstance(expected, Mapping) else None
    if expected_manifest is not None:
        if not common.is_sha256_hex(expected_manifest):
            raise TrainError("run spec resume.manifest_sha256 is not a valid SHA-256")
        try:
            manifest_path = common.find_input_file(resume_dir, common.RUN_MANIFEST_NAME)
        except common.RemoteError as exc:
            raise TrainError("mounted resume input has no run_manifest.json to verify") from exc
        if sha256_file(manifest_path) != expected_manifest:
            raise TrainError(
                "mounted resume run_manifest.json does not match the SHA-256 pinned in the run spec"
            )
    payload = load_resume_payload(path)
    return payload, {
        "checkpoint_sha256": sha256_file(path),
        "manifest_sha256": run_manifest.get("sha256"),
        "global_step": payload["global_step"],
        "completed_steps": payload["completed_steps"],
    }


def build_model(spec: Mapping[str, Any], device: str) -> Any:
    from reflow.vocoder import Unit2Wav, Vocoder

    data = common.spec_section(spec, "data")
    model = common.spec_section(spec, "model")
    paths = common.spec_section(spec, "pretrain_paths")
    vocoder = Vocoder(str(paths["vocoder_type"]), str(paths["vocoder_ckpt"]), device=device)
    network = Unit2Wav(
        int(data["sampling_rate"]),
        int(data["block_size"]),
        int(model["win_length"]),
        int(data["encoder_out_channels"]),
        int(model["n_spk"]),
        bool(model["use_norm"]),
        bool(model["use_attention"]),
        bool(model["use_pitch_aug"]),
        vocoder.dimension,
        int(model["n_aux_layers"]),
        int(model["n_aux_chans"]),
        int(model["n_layers"]),
        int(model["n_chans"]),
    )
    return network, vocoder


def enforce_final_output_budget(output_dir: str | os.PathLike[str], cfg: LoopConfig) -> None:
    """Check the byte budget *after* the summary and run manifest are written.

    The in-loop checks only see checkpoints and milestone audio; the two final JSON files
    (and anything else written after the last checkpoint) must be counted too.
    """
    total_bytes = directory_bytes(output_dir)
    if total_bytes > cfg.output_budget_bytes:
        raise TrainError(
            f"kernel output is {total_bytes} bytes after summary + run_manifest, exceeding the "
            f"{cfg.output_budget_bytes}-byte budget"
        )


def build_milestone_inference_hook(
    *,
    test_songs: Any,
    output_dir: str | os.PathLike[str],
    model: Any,
    vocoder: Any,
    extractors: Any,
    spec: Mapping[str, Any],
    device: str,
    seed: int,
) -> Callable[[int, Path], None]:
    """Create the milestone synthesis callback used by the training loop.

    The callback delegates to :func:`local_infer.synthesize_songs` (bundled into the
    self-contained kernel entry). It intentionally returns nothing; the training loop
    records success/failure in ``summary["milestone_inference"]``.
    """
    hook_root = Path(output_dir)

    def hook(step: int, checkpoint: Path) -> None:
        log.info("synthesizing milestone audio at step %d from %s", step, checkpoint.name)
        local_infer.synthesize_songs(
            test_songs,
            output_dir=hook_root / f"step_{step}",
            model=model,
            vocoder=vocoder,
            extractors=extractors,
            spec=spec,
            device=device,
            seed=seed,
        )

    return hook


def main(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Kaggle entry point for ``mode == "train"`` (fresh or resume)."""
    # One absolute clock for bootstrap + setup + optimizer: the Colab entry exports its
    # process start before dependency bootstrap; a direct runner invocation falls back to
    # module import time plus the legacy bootstrap offset.
    process_start = process_started_at()
    started_at = process_start if process_start is not None else RUNNER_STARTED_AT
    common.validate_run_spec(spec, expected_mode="train")
    import torch

    ddsp = common.spec_section(spec, "ddsp_svc")
    paths = common.spec_section(spec, "paths")
    data = common.spec_section(spec, "data")
    train_spec = common.spec_section(spec, "train")
    model_spec = common.spec_section(spec, "model")
    kernel = spec.get("kernel") or {}
    work_dir = Path(str(paths["work_dir"])).resolve()
    output_dir = Path(str(paths["output_dir"])).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(common.spec_section(spec, "seeds")["train"])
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
    data_inputs = (spec.get("inputs") or {}).get("data") or {}
    data_info = common.extract_dataset_archive(
        common.resolve_input_dir(spec, "data"),
        work_dir / "dataset",
        expected_archive_sha256=data_inputs.get("archive_sha256"),
        expected_manifest_sha256=data_inputs.get("manifest_sha256"),
    )
    features_info, features_root = _resolve_features(spec, work_dir)

    os.chdir(checkout)
    sys_path_insert(checkout)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, vocoder = build_model(spec, device)
    resume_bundle = _load_resume(spec)
    resume = resume_bundle[0] if resume_bundle else None
    resume_info = resume_bundle[1] if resume_bundle else None
    if resume is None:
        lineage = verify_base_model(network, pretrain_info, common.spec_section(spec, "pretrain_pins"))
    else:
        resume_input = (spec.get("inputs") or {}).get("resume") or {}
        expected_step = resume_input.get("global_step") if isinstance(resume_input, Mapping) else None
        lineage = verify_resume_lineage(
            resume,
            pretrain_info,
            amp_dtype=str(train_spec["amp_dtype"]),
            expected_prev_step=expected_step if isinstance(expected_step, int) else None,
        )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    lineage["gpu_name"] = gpu_name
    lineage["gpu_tier"] = common.gpu_tier(gpu_name)

    dataset = FeatureClipDataset(
        features_info["extracted"]["manifest"],
        features_root,
        crop_len=int(features_info["summary"]["crop_len"]),
        n_spk=int(model_spec["n_spk"]),
        use_aug=bool(data.get("use_pitch_aug", True)),
    )
    cfg = loop_config_from_spec(
        spec,
        feature_content_sha256=str(features_info["summary"]["content_sha256"]),
        dataset_size=len(dataset),
    )
    cfg = replace(
        cfg,
        base_state_dict_sha256=lineage["base_state_dict_sha256"],
        initialized_from=lineage["initialized_from"],
    )
    wall_minutes = train_spec.get("max_wall_minutes")
    wall_deadline: float | None = None
    if wall_minutes is not None:
        # Compute the deadline exactly once: no later phase may extend it by restarting
        # a relative timer after setup.
        wall_deadline = absolute_wall_deadline(
            float(wall_minutes),
            run_started_at=started_at,
            export_headroom_minutes=float(train_spec.get("export_headroom_minutes", 10)),
        )
        cfg = replace(cfg, max_wall_seconds=max(0.0, wall_deadline - time.monotonic()))

    inference_hook = None
    if bool(train_spec.get("infer_on_milestones", True)):
        try:
            from . import infer_runner

            infer_extractors = infer_runner.load_inference_extractors(spec, device=device)
            test_songs = common.sample_test_songs(data_info["root"])
            if test_songs:
                inference_hook = build_milestone_inference_hook(
                    test_songs=test_songs,
                    output_dir=output_dir / "milestone_audio",
                    model=network,
                    vocoder=vocoder,
                    extractors=infer_extractors,
                    spec=spec,
                    device=device,
                    seed=common.derive_seed(seed, "milestone-inference"),
                )

        except Exception:
            log.exception("milestone inference is unavailable; training continues without it")
            inference_hook = None

    # Restore optimizer/scheduler/RNG only after every model/extractor/dataset has been created:
    # initializing those objects may consume RNG and would otherwise desynchronise a resume.
    optimizer, scheduler, scaler = prepare_training(network, cfg, device=device, resume=resume)
    # Extractor/optimizer setup is the last unbounded phase before the loop: if it consumed
    # the entire absolute budget, fail instead of writing step-0/checkpoint-only output.
    min_optimizer_seconds = MIN_OPTIMIZER_SECONDS
    ensure_optimizer_window(wall_deadline, min_optimizer_seconds=min_optimizer_seconds)

    summary = train_loop(
        network,
        optimizer,
        scheduler,
        scaler,
        dataset,
        cfg=cfg,
        output_dir=output_dir,
        vocoder=vocoder,
        resume=resume,
        on_milestone=inference_hook,
        wall_deadline=wall_deadline,
        min_optimizer_seconds=min_optimizer_seconds,
    )
    summary.update(lineage)
    common.save_json(output_dir / "training_summary.json", summary)
    common.write_run_manifest(
        output_dir,
        kind="train",
        kernel_ref=str(kernel.get("ref") or ""),
        kernel_version=kernel.get("version") if isinstance(kernel.get("version"), int) else None,
        global_step=summary["global_step"],
        extra={
            "summary": {
                "stop_reason": summary["stop_reason"],
                "completed_steps": summary["completed_steps"],
                "updates_in_run": summary["updates_in_run"],
                "milestones": summary["milestones"],
                "milestone_inference": summary["milestone_inference"],
                "stats": summary["stats"],
            },
            "environment": environment,
            "pretrain": pretrain_info,
            "data": {"archive_sha256": data_info["archive_sha256"]},
            "features": {
                "archive_sha256": features_info["extracted"]["archive_sha256"],
                "manifest_sha256": features_info["extracted"]["manifest_sha256"],
                "content_sha256": features_info["summary"]["content_sha256"],
                "crop_len": features_info["summary"]["crop_len"],
            },
            "resume": resume_info,
            **lineage,
        },
    )
    # Final byte budget check covers training_summary.json and run_manifest.json themselves,
    # not just the checkpoint/milestone files checked while the loop was running.
    enforce_final_output_budget(output_dir, cfg)
    return summary


def sys_path_insert(checkout: Path) -> None:
    import sys

    root = str(checkout)
    if root not in sys.path:
        sys.path.insert(0, root)
