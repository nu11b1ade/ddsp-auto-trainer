"""Resume-equivalence, deterministic seeding and weights_only serialization tests.

The central test is a real mid-epoch stop with an LR-decay boundary and an AMP
step that is deliberately skipped for non-finite gradients. The resumed run must
match an uninterrupted run bit-for-bit (model, optimizer, scheduler and RNG).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from ddsp_auto_trainer.remote import common, train_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
DDSP_SVC_COMMIT = "6f3baa7f264a38b22ab60389719f1f7432c99964"
OFFICIAL_DDSP_DIR = Path(os.environ.get("DDSP_SVC_DIR", REPO_ROOT / ".cache" / "ddsp-svc" / DDSP_SVC_COMMIT))


def test_short_training_plan_scales_the_export_margin_instead_of_starving() -> None:
    # 8-minute plan: a fixed 10-minute headroom would leave zero training time.
    assert train_runner.scaled_training_wall_seconds(8.0) == pytest.approx(384.0)
    assert train_runner.scaled_training_wall_seconds(60.0) == pytest.approx(3000.0)
    assert train_runner.scaled_training_wall_seconds(8.0, elapsed_seconds=60.0) == pytest.approx(324.0)


def test_training_wall_accounts_for_pre_runner_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DDSP_BOOTSTRAP_ELAPSED_SECONDS", "120")
    monkeypatch.delenv(train_runner.PROCESS_START_ENV, raising=False)
    # 100 s inside the runner + 120 s dependency/pretrain bootstrap = 220 s consumed.
    assert train_runner.training_wall_seconds(10.0, started_at=900.0, now=1000.0) == pytest.approx(
        train_runner.scaled_training_wall_seconds(10.0, elapsed_seconds=220.0)
    )


def test_process_start_clock_replaces_the_legacy_bootstrap_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DDSP_BOOTSTRAP_ELAPSED_SECONDS", "999")
    monkeypatch.setenv(train_runner.PROCESS_START_ENV, "900.0")
    # The process clock already spans dependency bootstrap: only 100 s is charged, and
    # the legacy runner-relative offset must not be counted a second time.
    assert train_runner.training_wall_seconds(10.0, started_at=900.0, now=1000.0) == pytest.approx(
        train_runner.scaled_training_wall_seconds(10.0, elapsed_seconds=100.0)
    )


def test_absolute_wall_deadline_is_anchored_before_setup_and_never_restarts() -> None:
    # 10-minute plan -> 2-minute scaled export headroom, fixed against process start.
    assert train_runner.absolute_wall_deadline(10.0, run_started_at=1000.0) == pytest.approx(1480.0)
    # Setup time does not extend it: the same deadline is used after extractor/optimizer init.
    assert train_runner.absolute_wall_deadline(8.0, run_started_at=500.0) == pytest.approx(
        500.0 + 480.0 - 96.0
    )


def test_optimizer_floor_fails_closed_when_setup_consumed_the_budget() -> None:
    with pytest.raises(train_runner.TrainError, match=r"only 30\.0s of optimizer time"):
        train_runner.ensure_optimizer_window(1000.0, now=970.0)
    # Exactly the 60 s floor is still admitted.
    train_runner.ensure_optimizer_window(1000.0, now=940.0)
    # No wall budget at all is always admissible.
    train_runner.ensure_optimizer_window(None, now=10_000.0)


def _config(**overrides: Any) -> train_runner.LoopConfig:
    values: dict[str, Any] = {
        "project": "test",
        "config_fingerprint": "a" * 64,
        "feature_content_sha256": "b" * 64,
        "dataset_size": 7,
        "batch_size": 3,
        "seed": 1234,
        "max_steps": 8,
        "interval_val": 3,
        "interval_log": 100,
        "milestones": (4, 8),
        "lr": 1e-3,
        "decay_step": 2,
        "gamma": 0.5,
        "weight_decay": 0.1,
        "lambda_ddsp": 1.0,
        "t_start": 0.0,
        "amp_dtype": "fp16",
        "infer_step": 5,
        "infer_method": "euler",
    }
    values.update(overrides)
    return train_runner.LoopConfig(**values)


class _InfGradient(torch.autograd.Function):
    """Finite forward (zero loss) with an infinite backward gradient."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        ctx.shape = value.shape
        return torch.zeros_like(value)

    @staticmethod
    def backward(ctx: Any, grad_output: Any) -> torch.Tensor:
        return torch.full(ctx.shape, float("inf"), dtype=torch.float32)


class ProbeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 12), nn.Tanh(), nn.Linear(12, 3))

    def forward(
        self,
        units: torch.Tensor,
        f0: torch.Tensor,
        volume: torch.Tensor,
        spk_id: torch.Tensor | None = None,
        aug_shift: torch.Tensor | None = None,
        vocoder: Any = None,
        gt_spec: torch.Tensor | None = None,
        infer: bool = True,
        t_start: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert gt_spec is not None
        # A sentinel row forces the AMP skip branch while keeping both losses finite.
        if bool((units.detach().abs() > 50).any()):
            loss = _InfGradient.apply(self.net[0].weight).sum()
            return loss, loss * 0
        prediction = self.net(units.float())
        ddsp = torch.nn.functional.mse_loss(prediction, gt_spec.float())
        reflow = prediction.mean() ** 2
        return ddsp, reflow


class ProbeDataset:
    """Data is stable for a given index; Python RNG is consumed to test RNG restoration."""

    def __init__(self) -> None:
        self.size = 7

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, Any]:
        jitter = random.random()
        generator = torch.Generator().manual_seed(index * 7919 + 3)
        frames = 4
        units = torch.randn(frames, 8, generator=generator) * 0.1 + jitter * 0.01
        if index == 0:
            units[0, 0] = 100.0  # sentinel: this sample hits the AMP-skip branch
        return {
            "units": units,
            "f0": torch.randn(frames, 1, generator=generator) * 10 + 200,
            "volume": torch.rand(frames, 1, generator=generator),
            "spk_id": torch.ones(frames, dtype=torch.long),
            "aug_shift": torch.zeros(1, 1),
            "mel": torch.randn(frames, 3, generator=generator) * 0.1,
        }


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build(seed: int) -> tuple[ProbeModel, torch.optim.Optimizer]:
    _seed_all(seed)
    model = ProbeModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, optimizer


def _prepare(
    model: ProbeModel,
    optimizer: torch.optim.Optimizer,
    cfg: train_runner.LoopConfig,
    *,
    resume: dict[str, Any] | None = None,
) -> tuple[torch.optim.Optimizer, Any, Any]:
    return train_runner.prepare_training(
        model,
        cfg,
        device="cpu",
        resume=resume,
        optimizer_factory=lambda _network: optimizer,
    )


def _state_equal(reference: dict[str, torch.Tensor], other: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(reference[key], other[key]) for key in reference)


def _assert_nested_equal(reference: Any, other: Any, path: str = "root") -> None:
    """Deep equality for ChainedOptimizer state dicts (tensors, dicts, lists, sets)."""
    if isinstance(reference, torch.Tensor):
        assert isinstance(other, torch.Tensor), f"{path}: type mismatch"
        assert torch.equal(reference, other), f"{path}: tensor mismatch"
    elif isinstance(reference, dict):
        assert isinstance(other, dict) and set(reference) == set(other), f"{path}: key mismatch"
        for key in reference:
            _assert_nested_equal(reference[key], other[key], f"{path}.{key}")
    elif isinstance(reference, (list, tuple)):
        assert isinstance(other, (list, tuple)) and len(reference) == len(other), f"{path}: length"
        for index, (left, right) in enumerate(zip(reference, other, strict=True)):
            _assert_nested_equal(left, right, f"{path}[{index}]")
    elif isinstance(reference, (set, frozenset)):
        assert set(reference) == set(other), f"{path}: set mismatch"
    else:
        assert reference == other, f"{path}: {reference!r} != {other!r}"


def _require_real_muon(cfg: train_runner.LoopConfig):
    """Return an optimizer factory backed by the pinned DDSP-SVC ``Muon_AdamW``."""
    if not (OFFICIAL_DDSP_DIR / "optimizer" / "muon.py").is_file():
        pytest.skip(f"pinned DDSP-SVC checkout not present at {OFFICIAL_DDSP_DIR}")
    root = str(OFFICIAL_DDSP_DIR)
    added = root not in sys.path
    if added:
        sys.path.insert(0, root)
    try:
        from optimizer.muon import Muon_AdamW
    finally:
        if added:
            sys.path.remove(root)

    def factory(model: Any) -> Any:
        return Muon_AdamW(
            model,
            lr=cfg.lr,
            muon_args={"weight_decay": cfg.weight_decay},
            adamw_args={"weight_decay": 0},
        )

    return factory


class TracingFeatureClipDataset(train_runner.FeatureClipDataset):
    """Real random-crop feature dataset that records every sample actually fetched."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.batch_trace: list[tuple[int, str, str, float]] = []

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        digest = hashlib.sha256(item["units"].numpy().tobytes()).hexdigest()
        f0_digest = hashlib.sha256(item["f0"].numpy().tobytes()).hexdigest()
        self.batch_trace.append((index, digest, f0_digest, float(item["aug_shift"].item())))
        return item


def _trace_lrs(optimizer: Any) -> list[tuple[float, ...]]:
    """Record the LR each optimizer step actually runs with."""
    trace: list[tuple[float, ...]] = []
    original = optimizer.step

    def step(closure: Any = None) -> Any:
        trace.append(tuple(float(group["lr"]) for group in optimizer.param_groups))
        return original(closure=closure) if closure is not None else original()

    step._wrapped_by_lr_sched = True  # type: ignore[attr-defined]
    optimizer.step = step
    return trace


def _stochastic_feature_tree(
    tmp_path: Path, *, crop_len: int = 8, train_clips: int = 7, frames: int = 12
) -> tuple[Path, dict[str, Any]]:
    """Feature tree with non-zero per-clip data so random crops are observable.

    One clip carries an infinite-gradient sentinel in ``units`` so every epoch that
    reaches it exercises the AMP GradScaler skip path.
    """
    root = tmp_path / "features"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "preprocess",
        "project": "test",
        "config_fingerprint": "a" * 64,
        "crop_len": crop_len,
        "splits": {},
        "files": [],
    }
    rng = np.random.default_rng(20261202)
    for split in ("train", "val"):
        clips: dict[str, Any] = {}
        entries: dict[str, float] = {}
        count = train_clips if split == "train" else 1
        for index in range(count):
            rel = f"{split}_clip_{index}.wav"
            clips[rel] = {"frames": frames, "keyshift": 0.0}
            entries[rel] = 0.0
            audio = root / split / "audio" / rel
            audio.parent.mkdir(parents=True, exist_ok=True)
            audio.write_bytes(b"RIFF")
            for stream in ("units", "mel", "aug_mel", "f0", "volume", "aug_vol"):
                if stream == "units":
                    width = 8
                elif stream in {"mel", "aug_mel"}:
                    width = 3
                else:
                    width = 2
                values = rng.standard_normal((frames, width)).astype(np.float32)
                if split == "train" and index == 0 and stream == "units":
                    values[:, 0] = 100.0
                path = root / split / stream / f"{rel}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, values)
        (root / split / "pitch_aug_dict.npy").parent.mkdir(parents=True, exist_ok=True)
        np.save(root / split / "pitch_aug_dict.npy", entries)
        (root / split / "pitch_aug_dict.json").write_text(
            json.dumps({"schema_version": 1, "split": split, "entries": entries}),
            encoding="utf-8",
        )
        manifest["splits"][split] = {
            "store_dtype": "fp32" if split == "val" else "fp16",
            "clips": clips,
        }
    root.joinpath("pitch_aug_dict.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "train": dict.fromkeys(manifest["splits"]["train"]["clips"], 0.0),
                "val": dict.fromkeys(manifest["splits"]["val"]["clips"], 0.0),
            }
        ),
        encoding="utf-8",
    )
    manifest["files"] = [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    return root, manifest


def test_derive_seed_is_deterministic_and_separated() -> None:
    first = common.derive_seed(7, "train", "clip.wav")
    assert first == common.derive_seed(7, "train", "clip.wav")
    assert first != common.derive_seed(7, "val", "clip.wav")
    assert first != common.derive_seed(8, "train", "clip.wav")
    assert 0 <= first < 1 << 63


def test_epoch_order_is_stable_and_seeded() -> None:
    first = train_runner.epoch_order(13, seed=99, epoch=3)
    assert first == train_runner.epoch_order(13, seed=99, epoch=3)
    assert sorted(first) == list(range(13))
    assert first != train_runner.epoch_order(13, seed=99, epoch=4)


def test_batch_sampler_resumes_mid_epoch() -> None:
    full = list(train_runner.DeterministicBatchSampler(10, 3, seed=5, epoch=2, start_batch=0))
    resumed = list(train_runner.DeterministicBatchSampler(10, 3, seed=5, epoch=2, start_batch=2))
    assert resumed == full[2:]


def test_to_weights_only_safe_preserves_optimizer_keys(tmp_path: Path) -> None:
    payload = {
        "optimizer": {
            "state": {11: {"step": torch.tensor(2.0), "exp_avg": torch.ones(2)}},
            "param_groups": [{"params": [11], "lr": 0.1, "tags": {"b", "a"}}],
        },
        "tuple": (1, 2),
        "value": 3,
    }
    safe = train_runner.common.to_weights_only_safe(payload)
    target = tmp_path / "safe.pt"
    torch.save(safe, target)
    loaded = torch.load(target, map_location="cpu", weights_only=True)
    assert 11 in loaded["optimizer"]["state"]
    assert loaded["optimizer"]["param_groups"][0]["params"] == [11]
    assert loaded["optimizer"]["param_groups"][0]["tags"] == ["a", "b"]
    assert loaded["tuple"] == [1, 2]
    assert loaded["value"] == 3


def test_prepare_training_restores_exact_optimizer_scheduler_and_rng(tmp_path: Path) -> None:
    seed = 17
    model, optimizer = _build(seed)
    cfg = _config(max_steps=2, milestones=(2,), interval_val=1)
    optimizer, scheduler, scaler = _prepare(model, optimizer, cfg)
    _seed_all(seed)
    summary = train_runner.train_loop(
        model,
        optimizer,
        scheduler,
        scaler,
        ProbeDataset(),
        cfg=cfg,
        output_dir=tmp_path / "first",
    )
    payload = train_runner.load_resume_payload(Path(summary["checkpoint"]))

    model2, optimizer2 = _build(seed + 1)
    optimizer2, scheduler2, _scaler2 = _prepare(model2, optimizer2, cfg, resume=payload)
    assert _state_equal(model.state_dict(), model2.state_dict())
    assert scheduler.last_epoch == scheduler2.last_epoch
    assert scheduler.get_last_lr() == scheduler2.get_last_lr()
    assert optimizer.state_dict()["param_groups"][0]["lr"] == optimizer2.state_dict()["param_groups"][0]["lr"]
    rng = common.capture_rng_state()
    assert rng["python"] == payload["rng"]["python"]
    assert np.array_equal(rng["numpy"], np.asarray(payload["rng"]["numpy"]))
    assert torch.equal(rng["torch_cpu"], payload["rng"]["torch_cpu"])


def test_mid_epoch_lr_decay_amp_skip_resume_is_bit_identical(tmp_path: Path) -> None:
    seed = 4242
    full_config = _config(max_steps=8, milestones=(4, 8), interval_val=3)
    split_config = _config(max_steps=4, milestones=(4,), interval_val=3)

    full_model, full_optimizer = _build(seed)
    full_optimizer, full_scheduler, full_scaler = _prepare(full_model, full_optimizer, full_config)
    _seed_all(seed + 100)
    full_summary = train_runner.train_loop(
        full_model,
        full_optimizer,
        full_scheduler,
        full_scaler,
        ProbeDataset(),
        cfg=full_config,
        output_dir=tmp_path / "full",
    )
    assert full_summary["stats"]["skipped_amp_nonfinite"] >= 1, "the AMP-skip branch was not exercised"

    part_model, part_optimizer = _build(seed)
    part_optimizer, part_scheduler, part_scaler = _prepare(part_model, part_optimizer, split_config)
    _seed_all(seed + 100)
    part_summary = train_runner.train_loop(
        part_model,
        part_optimizer,
        part_scheduler,
        part_scaler,
        ProbeDataset(),
        cfg=split_config,
        output_dir=tmp_path / "part",
    )
    payload = train_runner.load_resume_payload(Path(part_summary["checkpoint"]))
    assert payload["next_epoch"] == 1 or payload["next_batch"] > 0

    resumed_model, resumed_optimizer = _build(seed + 999)
    resumed_optimizer, resumed_scheduler, resumed_scaler = _prepare(
        resumed_model, resumed_optimizer, full_config, resume=payload
    )
    resumed_summary = train_runner.train_loop(
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
        resumed_scaler,
        ProbeDataset(),
        cfg=full_config,
        output_dir=tmp_path / "resumed",
        resume=payload,
    )
    assert resumed_summary["global_step"] == full_summary["global_step"] == 8
    assert _state_equal(full_model.state_dict(), resumed_model.state_dict())
    assert full_scheduler.last_epoch == resumed_scheduler.last_epoch
    assert full_scheduler.get_last_lr() == resumed_scheduler.get_last_lr()
    assert (
        full_optimizer.state_dict()["param_groups"][0]["lr"]
        == (resumed_optimizer.state_dict()["param_groups"][0]["lr"])
    )

    full_rng = common.capture_rng_state()
    resumed_rng = common.capture_rng_state()
    assert full_rng["python"] == resumed_rng["python"]
    assert np.array_equal(full_rng["numpy"], resumed_rng["numpy"])
    assert torch.equal(full_rng["torch_cpu"], resumed_rng["torch_cpu"])


def test_real_muon_random_crop_resume_is_batch_exact(tmp_path: Path) -> None:
    """Real DDSP ``Muon_AdamW`` + stochastic crops, split mid-epoch across an LR decay.

    The split at step 4 lands on epoch 1 batch 0, so resuming starts at batch 1. The
    stochastic feature dataset consumes the global Python RNG for its random crop and
    pitch augmentation, and one clip forces the AMP GradScaler skip branch.
    """
    root, manifest = _stochastic_feature_tree(tmp_path)
    train_runner.validate_feature_manifest(
        manifest, root, project="test", config_fingerprint="a" * 64, crop_len=8
    )
    seed = 4242
    full_config = _config(max_steps=8, milestones=(4, 8), interval_val=3)
    split_config = _config(max_steps=4, milestones=(4,), interval_val=3)
    factory = _require_real_muon(full_config)

    def make_dataset() -> TracingFeatureClipDataset:
        return TracingFeatureClipDataset(manifest, root, crop_len=8, n_spk=1, use_aug=True)

    def execute(
        cfg: train_runner.LoopConfig,
        output: str,
        *,
        resume: dict[str, Any] | None = None,
        dataset: TracingFeatureClipDataset | None = None,
        seed_model: int = seed,
    ) -> tuple[Any, ...]:
        _seed_all(seed_model)
        model = ProbeModel()
        optimizer, scheduler, scaler = train_runner.prepare_training(
            model,
            cfg,
            device="cpu",
            resume=resume,
            optimizer_factory=factory,
        )
        if resume is None:
            _seed_all(seed + 100)
        lrs = _trace_lrs(optimizer)
        data = dataset if dataset is not None else make_dataset()
        summary = train_runner.train_loop(
            model,
            optimizer,
            scheduler,
            scaler,
            data,
            cfg=cfg,
            output_dir=tmp_path / output,
            resume=resume,
        )
        return model, optimizer, scheduler, scaler, lrs, summary, data

    full_model, full_optimizer, full_scheduler, _, full_lrs, full_summary, full_data = execute(
        full_config, "full"
    )
    assert full_summary["stats"]["skipped_amp_nonfinite"] >= 1
    assert len(full_optimizer.optimizers) == 2  # real Muon + AdamW chain

    _part_model, _part_optimizer, _part_scheduler, _, part_lrs, part_summary, part_data = execute(
        split_config, "part"
    )
    payload = train_runner.load_resume_payload(Path(part_summary["checkpoint"]))
    assert payload["next_epoch"] == 1 and payload["next_batch"] == 1, "split must be mid-epoch"

    resumed_model, resumed_optimizer, resumed_scheduler, _, resumed_lrs, resumed_summary, resumed_data = (
        execute(full_config, "resumed", resume=payload, seed_model=seed + 999)
    )
    assert resumed_summary["global_step"] == full_summary["global_step"] == 8

    # Exact batch sequence: every clip index, crop, augmentation and F0 value fetched.
    assert part_data.batch_trace + resumed_data.batch_trace == full_data.batch_trace
    assert part_lrs + resumed_lrs == full_lrs
    assert [round(lr[0], 8) for lr in full_lrs] == [
        0.001,
        0.001,
        0.0005,
        0.0005,
        0.00025,
        0.00025,
        0.000125,
        0.000125,
    ][: len(full_lrs)]

    assert _state_equal(full_model.state_dict(), resumed_model.state_dict())
    assert full_scheduler.last_epoch == resumed_scheduler.last_epoch
    assert full_scheduler.get_last_lr() == resumed_scheduler.get_last_lr()
    assert full_optimizer.param_groups[0]["lr"] == resumed_optimizer.param_groups[0]["lr"]
    _assert_nested_equal(
        common.to_weights_only_safe(full_optimizer.state_dict()),
        common.to_weights_only_safe(resumed_optimizer.state_dict()),
    )

    full_rng = common.capture_rng_state()
    resumed_rng = common.capture_rng_state()
    assert full_rng["python"] == resumed_rng["python"]
    assert np.array_equal(full_rng["numpy"], resumed_rng["numpy"])
    assert torch.equal(full_rng["torch_cpu"], resumed_rng["torch_cpu"])


def test_step_zero_is_saved_then_an_expired_absolute_deadline_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, manifest = _stochastic_feature_tree(tmp_path)
    cfg = _config(max_steps=4, milestones=(4,), interval_val=2, max_wall_seconds=10_000.0)
    factory = _require_real_muon(cfg)
    clock = [100.0]
    monkeypatch.setattr(train_runner.time, "monotonic", lambda: clock[0])
    _seed_all(5)
    model = ProbeModel()
    optimizer, scheduler, scaler = train_runner.prepare_training(
        model, cfg, device="cpu", optimizer_factory=factory
    )
    dataset = TracingFeatureClipDataset(manifest, root, crop_len=8, n_spk=1, use_aug=True)
    hooks: list[int] = []
    output = tmp_path / "absolute-deadline"
    with pytest.raises(train_runner.TrainError, match=r"checkpoint-only|optimizer time"):
        train_runner.train_loop(
            model,
            optimizer,
            scheduler,
            scaler,
            dataset,
            cfg=cfg,
            output_dir=output,
            on_milestone=lambda step, _path: hooks.append(step),
            wall_deadline=clock[0] - 1.0,
        )
    # The long relative cfg budget is ignored; the step-0 baseline is always written,
    # but its synthesis hook is deferred and the loop fails closed before zero updates.
    assert (output / "model_0.pt").is_file()
    assert (output / train_runner.RESUME_FILENAME).is_file()
    assert hooks == []


def test_tight_step_zero_defers_inference_but_still_guarantees_optimizer_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, manifest = _stochastic_feature_tree(tmp_path)
    cfg = _config(max_steps=2, milestones=(2,), interval_val=1, max_wall_seconds=10_000.0)
    factory = _require_real_muon(cfg)
    clock = [100.0]
    monkeypatch.setattr(train_runner.time, "monotonic", lambda: clock[0])
    _seed_all(6)
    model = ProbeModel()
    optimizer, scheduler, scaler = train_runner.prepare_training(
        model, cfg, device="cpu", optimizer_factory=factory
    )
    dataset = TracingFeatureClipDataset(manifest, root, crop_len=8, n_spk=1, use_aug=True)
    hooks: list[int] = []
    summary = train_runner.train_loop(
        model,
        optimizer,
        scheduler,
        scaler,
        dataset,
        cfg=cfg,
        output_dir=tmp_path / "tight-step-zero",
        on_milestone=lambda step, _path: hooks.append(step),
        # 61 s remains: enough for the 60 s optimizer floor, too tight for the +60 s
        # inline-synthesis allowance at step 0.
        wall_deadline=clock[0] + 61.0,
        min_optimizer_seconds=60.0,
    )
    # The first batch carries the AMP-skip sentinel; the second batch still performs an
    # optimizer update, so the run has real progress to publish.
    assert summary["global_step"] == 2
    assert summary["completed_steps"] == 1
    assert summary["updates_in_run"] == 1
    assert summary["milestone_inference"][0] == "deferred_tight_budget"
    assert hooks == [2]


def test_wall_clock_stop_checks_deadline_before_prefetch_and_resumes_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, manifest = _stochastic_feature_tree(tmp_path)
    seed = 77
    full_config = _config(max_steps=6, milestones=(6,), interval_val=3)
    stop_config = _config(max_steps=6, milestones=(6,), interval_val=3, max_wall_seconds=5.0)
    factory = _require_real_muon(full_config)

    clock = [0.0]

    class ClockDataset(TracingFeatureClipDataset):
        def __getitem__(self, index: int) -> dict[str, Any]:
            item = super().__getitem__(index)
            clock[0] += 1.0  # each fetched sample advances the fake wall clock
            return item

    def make_dataset() -> TracingFeatureClipDataset:
        return TracingFeatureClipDataset(manifest, root, crop_len=8, n_spk=1, use_aug=True)

    def execute(
        cfg: train_runner.LoopConfig,
        output: str,
        *,
        resume: dict[str, Any] | None = None,
        dataset: TracingFeatureClipDataset | None = None,
    ) -> tuple[Any, ...]:
        _seed_all(seed)
        model = ProbeModel()
        optimizer, scheduler, scaler = train_runner.prepare_training(
            model, cfg, device="cpu", resume=resume, optimizer_factory=factory
        )
        if resume is None:
            _seed_all(seed + 100)
        lrs = _trace_lrs(optimizer)
        data = dataset if dataset is not None else make_dataset()
        summary = train_runner.train_loop(
            model,
            optimizer,
            scheduler,
            scaler,
            data,
            cfg=cfg,
            output_dir=tmp_path / output,
            resume=resume,
        )
        return model, optimizer, scheduler, lrs, summary, data

    full_model, full_optimizer, full_scheduler, full_lrs, _, full_data = execute(full_config, "full")

    real_monotonic = train_runner.time.monotonic
    monkeypatch.setattr(train_runner.time, "monotonic", lambda: clock[0])
    try:
        _part_model, _, _part_scheduler, part_lrs, part_summary, part_data = execute(
            stop_config, "part", dataset=ClockDataset(manifest, root, crop_len=8, n_spk=1)
        )
    finally:
        monkeypatch.setattr(train_runner.time, "monotonic", real_monotonic)
    assert part_summary["stop_reason"] == "wall_clock"
    assert part_summary["global_step"] == 2
    assert part_summary["final_epoch"] == 0 and part_summary["final_batch"] == 2
    payload = train_runner.load_resume_payload(Path(part_summary["checkpoint"]))
    assert (payload["next_epoch"], payload["next_batch"]) == (0, 2)
    assert payload["stop_reason"] == "wall_clock"

    resumed_model, resumed_optimizer, resumed_scheduler, resumed_lrs, resumed_summary, resumed_data = execute(
        full_config, "resumed", resume=payload
    )
    assert resumed_summary["global_step"] == 6
    assert part_data.batch_trace + resumed_data.batch_trace == full_data.batch_trace
    assert part_lrs + resumed_lrs == full_lrs
    assert _state_equal(full_model.state_dict(), resumed_model.state_dict())
    assert full_scheduler.last_epoch == resumed_scheduler.last_epoch
    assert full_scheduler.get_last_lr() == resumed_scheduler.get_last_lr()
    _assert_nested_equal(
        common.to_weights_only_safe(full_optimizer.state_dict()),
        common.to_weights_only_safe(resumed_optimizer.state_dict()),
    )


def test_milestone_hook_is_isolated_and_resume_is_published_before_it(tmp_path: Path) -> None:
    seed = 909
    cfg = _config(max_steps=2, milestones=(1, 2), interval_val=2)

    def run(output: str, hook: Any = None) -> tuple[Any, dict[str, Any]]:
        _seed_all(seed)
        model = ProbeModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer, scheduler, scaler = _prepare(model, optimizer, cfg)
        _seed_all(seed + 1)
        summary = train_runner.train_loop(
            model,
            optimizer,
            scheduler,
            scaler,
            ProbeDataset(),
            cfg=cfg,
            output_dir=tmp_path / output,
            on_milestone=hook,
        )
        return model, summary

    reference_model, reference_summary = run("reference")
    calls: list[tuple[int, bool, bool]] = []

    def hook(step: int, checkpoint: Path) -> None:
        calls.append(
            (
                step,
                checkpoint.is_file(),
                (checkpoint.parent / train_runner.RESUME_FILENAME).is_file(),
            )
        )
        random.random()  # must be restored by _run_hook_isolated
        torch.manual_seed(123456)  # must also be restored
        raise AssertionError("deliberately failing milestone inference must not lose training")

    hooked_model, hooked_summary = run("hooked", hook)
    assert [step for step, _, _ in calls] == [0, 1, 2]
    assert all(checkpoint and resume for _, checkpoint, resume in calls), "resume must be first"
    assert all(
        result.startswith("AssertionError") for result in hooked_summary["milestone_inference"].values()
    )
    assert _state_equal(reference_model.state_dict(), hooked_model.state_dict())
    assert hooked_summary["global_step"] == reference_summary["global_step"] == 2
    reference_rng = common.capture_rng_state()
    assert reference_rng["python"] == common.capture_rng_state()["python"]


def test_output_budget_is_enforced_in_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _config(max_steps=1, milestones=(1,), interval_val=1, output_budget_bytes=1 << 30)
    seed = 55
    _seed_all(seed)
    model = ProbeModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer, scheduler, scaler = _prepare(model, optimizer, cfg)
    monkeypatch.setattr(train_runner, "directory_bytes", lambda _root: (1 << 30) + 1)
    with pytest.raises(train_runner.TrainError, match="budget"):
        train_runner.train_loop(
            model,
            optimizer,
            scheduler,
            scaler,
            ProbeDataset(),
            cfg=cfg,
            output_dir=tmp_path / "budget",
        )


def test_resume_payload_rejects_bad_schema(tmp_path: Path) -> None:
    target = tmp_path / "bad.pt"
    torch.save({"schema_version": 1, "kind": "milestone"}, target)
    with pytest.raises(train_runner.TrainError):
        train_runner.load_resume_payload(target)


def _feature_tree(tmp_path: Path, *, crop_len: int = 8) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "features"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "preprocess",
        "project": "test",
        "config_fingerprint": "a" * 64,
        "crop_len": crop_len,
        "splits": {},
        "files": [],
    }
    for split in ("train", "val"):
        clips: dict[str, Any] = {}
        entries: dict[str, float] = {}
        for name in (f"{split}_clip",):
            rel = f"{name}.wav"
            clips[rel] = {"frames": crop_len + 2, "keyshift": 0.0}
            entries[rel] = 0.0
            audio = root / split / "audio" / rel
            audio.parent.mkdir(parents=True, exist_ok=True)
            audio.write_bytes(b"RIFF")
            for stream in ("units", "mel", "aug_mel", "f0", "volume", "aug_vol"):
                path = root / split / stream / f"{rel}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, np.zeros((crop_len + 2, 2), dtype=np.float32))
        (root / split / "pitch_aug_dict.npy").parent.mkdir(parents=True, exist_ok=True)
        np.save(root / split / "pitch_aug_dict.npy", entries)
        (root / split / "pitch_aug_dict.json").write_text(
            json.dumps({"schema_version": 1, "split": split, "entries": entries}), encoding="utf-8"
        )
        manifest["splits"][split] = {
            "store_dtype": "fp32" if split == "val" else "fp16",
            "clips": clips,
        }
    root.joinpath("pitch_aug_dict.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "train": {"train_clip.wav": 0.0},
                "val": {"val_clip.wav": 0.0},
            }
        ),
        encoding="utf-8",
    )
    manifest["files"] = [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    return root, manifest


def test_validate_feature_manifest_accepts_and_rejects_broken_streams(tmp_path: Path) -> None:
    root, manifest = _feature_tree(tmp_path)
    summary = train_runner.validate_feature_manifest(
        manifest,
        root,
        project="test",
        config_fingerprint="a" * 64,
        crop_len=8,
    )
    assert summary["train"]["clips"] == 1
    assert summary["val"]["store_dtype"] == "fp32"

    broken = json.loads(json.dumps(manifest))
    broken["splits"]["train"]["clips"]["train_clip.wav"]["frames"] = 2
    with pytest.raises(train_runner.TrainError):
        train_runner.validate_feature_manifest(
            broken, root, project="test", config_fingerprint="a" * 64, crop_len=8
        )

    (root / "train" / "pitch_aug_dict.json").unlink()
    with pytest.raises(train_runner.TrainError):
        train_runner.validate_feature_manifest(
            manifest, root, project="test", config_fingerprint="a" * 64, crop_len=8
        )


def test_all_batches_skipped_fp16_run_fails_closed_as_zero_update(
    tmp_path: Path,
) -> None:
    """An fp16 run whose every batch has non-finite gradients must not be published."""

    class AlwaysSkipDataset(ProbeDataset):
        def __getitem__(self, index: int) -> dict[str, Any]:
            item = super().__getitem__(index)
            item["units"][0, 0] = 100.0  # sentinel in every batch -> AMP skip everywhere
            return item

    seed = 31
    model, optimizer = _build(seed)
    cfg = _config(max_steps=3, milestones=(3,), interval_val=1)
    optimizer, scheduler, scaler = _prepare(model, optimizer, cfg)
    output = tmp_path / "zero-updates"
    with pytest.raises(train_runner.TrainError, match="zero optimizer updates"):
        train_runner.train_loop(
            model,
            optimizer,
            scheduler,
            scaler,
            AlwaysSkipDataset(),
            cfg=cfg,
            output_dir=output,
        )
    # The run still checkpointed its (unchanged) state, but never wrote a publishable summary.
    assert (output / train_runner.RESUME_FILENAME).is_file()
    assert not (output / "training_summary.json").exists()


def test_prepare_training_rejects_a_mismatched_runtime_snapshot(tmp_path: Path) -> None:
    seed = 19
    model, optimizer = _build(seed)
    # The first batch carries the AMP-skip sentinel; step 2 performs the first real update
    # so the run is publishable (a zero-update run now fails closed).
    cfg = _config(max_steps=2, milestones=(2,), interval_val=1)
    optimizer, scheduler, scaler = _prepare(model, optimizer, cfg)
    summary = train_runner.train_loop(
        model,
        optimizer,
        scheduler,
        scaler,
        ProbeDataset(),
        cfg=cfg,
        output_dir=tmp_path / "first",
    )
    payload = train_runner.load_resume_payload(Path(summary["checkpoint"]))
    assert payload["runtime"]["torch"] == str(torch.__version__)
    payload["runtime"]["torch"] = "0.0.0-not-the-pinned-runtime"
    model2, optimizer2 = _build(seed + 1)
    with pytest.raises(train_runner.TrainError, match="runtime snapshot is incompatible"):
        _prepare(model2, optimizer2, cfg, resume=payload)


def test_final_output_budget_counts_summary_and_run_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(output_budget_bytes=1 << 30)
    output = tmp_path / "final"
    output.mkdir()
    (output / "training_summary.json").write_text("{}", encoding="utf-8")
    (output / "run_manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(train_runner, "directory_bytes", lambda _root: 1 << 30)
    train_runner.enforce_final_output_budget(output, cfg)
    monkeypatch.setattr(train_runner, "directory_bytes", lambda _root: (1 << 30) + 1)
    with pytest.raises(train_runner.TrainError, match="summary \\+ run_manifest"):
        train_runner.enforce_final_output_budget(output, cfg)


# ---------------------------------------------------------------------------
# Base-model hard gate + cross-GPU-tier resume lineage
# ---------------------------------------------------------------------------


def _base_fixture(tmp_path: Path, *, seed: int = 5) -> tuple[ProbeModel, dict[str, Any], dict[str, Any]]:
    """A pinned ``model_0.pt`` for ProbeModel plus matching pretrain_info / pins."""
    torch.manual_seed(seed)
    source = ProbeModel()
    path = tmp_path / "pretrain" / "model_0.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"global_step": 0, "model": source.state_dict()}, path)
    digest = common.state_dict_digest(source.state_dict())
    pins = {
        "files": [
            {
                "install_path": "pretrain/model_0.pt",
                "role": "base_model_checkpoint",
                "sha256": common.sha256_file(path),
                "size": path.stat().st_size,
            }
        ]
    }
    info = {"base_checkpoint": str(path), "state_dict_sha256": digest}
    torch.manual_seed(seed + 100)
    return ProbeModel(), info, pins  # a fresh, *differently* initialised network


def test_fresh_run_loads_and_verifies_the_pinned_base_model(tmp_path: Path) -> None:
    network, info, pins = _base_fixture(tmp_path)
    assert common.state_dict_digest(network.state_dict()) != info["state_dict_sha256"]
    lineage = train_runner.verify_base_model(network, info, pins)
    assert lineage["base_model_verified"] is True
    assert lineage["initialized_from"] == "pretrain"
    assert lineage["base_state_dict_sha256"] == info["state_dict_sha256"]
    assert common.state_dict_digest(network.state_dict()) == info["state_dict_sha256"]


def test_missing_base_checkpoint_never_trains_from_scratch(tmp_path: Path) -> None:
    network, info, pins = _base_fixture(tmp_path)
    Path(info["base_checkpoint"]).unlink()
    before = common.state_dict_digest(network.state_dict())
    with pytest.raises(train_runner.TrainError, match="missing"):
        train_runner.verify_base_model(network, info, pins)
    with pytest.raises(train_runner.TrainError, match="missing"):
        train_runner.verify_base_model(network, {**info, "base_checkpoint": None}, pins)
    assert common.state_dict_digest(network.state_dict()) == before


@pytest.mark.parametrize("digest", [None, "", "abc", "A" * 64])
def test_missing_or_invalid_expected_digest_is_rejected(tmp_path: Path, digest: Any) -> None:
    network, info, pins = _base_fixture(tmp_path)
    with pytest.raises(train_runner.TrainError, match="state_dict_sha256"):
        train_runner.verify_base_model(network, {**info, "state_dict_sha256": digest}, pins)


def test_tampered_base_checkpoint_is_rejected_by_pin(tmp_path: Path) -> None:
    network, info, pins = _base_fixture(tmp_path)
    path = Path(info["base_checkpoint"])
    torch.save({"global_step": 0, "model": ProbeModel().state_dict()}, path)
    with pytest.raises(train_runner.TrainError, match="verification"):
        train_runner.verify_base_model(network, info, pins)


def test_tampered_weights_with_matching_file_pin_fail_the_digest(tmp_path: Path) -> None:
    network, info, pins = _base_fixture(tmp_path)
    path = Path(info["base_checkpoint"])
    state = ProbeModel().state_dict()
    torch.save({"global_step": 0, "model": state}, path)
    pins["files"][0].update(sha256=common.sha256_file(path), size=path.stat().st_size)
    with pytest.raises(train_runner.TrainError, match="digest"):
        train_runner.verify_base_model(network, info, pins)


def test_strict_load_mismatch_is_a_train_error(tmp_path: Path) -> None:
    _network, info, pins = _base_fixture(tmp_path)
    other = nn.Sequential(nn.Linear(2, 2))
    with pytest.raises(train_runner.TrainError, match="strictly"):
        train_runner.verify_base_model(other, info, pins)


def _resume_payload(info: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "global_step": 6,
        "amp_dtype": "fp16",
        "base_model_verified": True,
        "initialized_from": "pretrain",
        "base_state_dict_sha256": info["state_dict_sha256"],
        "runtime": {"gpu": "NVIDIA L4"},
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"base_state_dict_sha256": "c" * 64}, "verified base model"),
        ({"base_state_dict_sha256": None}, "verified base model"),
        ({"base_model_verified": False}, "verified base model"),
        ({"amp_dtype": "fp32"}, "amp_dtype"),
        ({"global_step": 0}, "> 0"),
    ],
)
def test_resume_lineage_mismatches_are_rejected(
    tmp_path: Path, overrides: dict[str, Any], fragment: str
) -> None:
    _network, info, _pins = _base_fixture(tmp_path)
    with pytest.raises(train_runner.TrainError, match=fragment):
        train_runner.verify_resume_lineage(_resume_payload(info, **overrides), info, amp_dtype="fp16")


def test_resume_step_must_match_the_expected_previous_step(tmp_path: Path) -> None:
    _network, info, _pins = _base_fixture(tmp_path)
    with pytest.raises(train_runner.TrainError, match="expected 7"):
        train_runner.verify_resume_lineage(
            _resume_payload(info), info, amp_dtype="fp16", expected_prev_step=7
        )


def test_cross_gpu_tier_resume_is_accepted_and_recorded(tmp_path: Path) -> None:
    _network, info, _pins = _base_fixture(tmp_path)
    lineage = train_runner.verify_resume_lineage(
        _resume_payload(info), info, amp_dtype="fp16", expected_prev_step=6
    )
    assert lineage == {
        "base_model_verified": True,
        "initialized_from": "resume",
        "resumed_from_step": 6,
        "resumed_from_gpu": "NVIDIA L4",
        "base_state_dict_sha256": info["state_dict_sha256"],
    }
    current = {key: f"v-{key}" for key in common.RESUME_RUNTIME_KEYS}
    stored = {**current, "gpu": "NVIDIA L4", "platform": "Linux-colab-a"}
    assert common.runtime_compatibility_errors(stored, current={**current, "gpu": "Tesla T4"}) == []
    assert "gpu" not in common.RESUME_RUNTIME_KEYS and "torch" in common.RESUME_RUNTIME_KEYS


def test_real_l4_to_t4_cross_tier_resume_is_compatible(tmp_path: Path) -> None:
    """A run started on an NVIDIA L4 must resume unchanged on a Tesla T4 (and vice versa)."""
    _network, info, _pins = _base_fixture(tmp_path)
    payload = _resume_payload(
        info, runtime={"gpu": "NVIDIA L4", "platform": "Linux-colab-l4", "machine": "x86_64"}
    )
    lineage = train_runner.verify_resume_lineage(payload, info, amp_dtype="fp16", expected_prev_step=6)
    assert lineage["resumed_from_gpu"] == "NVIDIA L4"
    assert common.gpu_tier("NVIDIA L4") == "L4"
    assert common.gpu_tier("Tesla T4") == "T4"
    current = {key: f"v-{key}" for key in common.RESUME_RUNTIME_KEYS}
    stored = {**current, "gpu": "NVIDIA L4", "platform": "Linux-colab-l4"}
    assert (
        common.runtime_compatibility_errors(
            stored, current={**current, "gpu": "Tesla T4", "platform": "Linux-colab-t4"}
        )
        == []
    )


def test_resume_checkpoint_records_base_lineage(tmp_path: Path) -> None:
    model, optimizer = _build(3)
    cfg = _config(
        max_steps=2,
        milestones=(2,),
        interval_val=1,
        base_state_dict_sha256="d" * 64,
        initialized_from="pretrain",
    )
    optimizer, scheduler, scaler = _prepare(model, optimizer, cfg)
    summary = train_runner.train_loop(
        model, optimizer, scheduler, scaler, ProbeDataset(), cfg=cfg, output_dir=tmp_path / "out"
    )
    payload = train_runner.load_resume_payload(Path(summary["checkpoint"]))
    assert payload["base_model_verified"] is True
    assert payload["initialized_from"] == "pretrain"
    assert payload["base_state_dict_sha256"] == "d" * 64
    assert payload["amp_dtype"] == "fp16"
    lineage = train_runner.verify_resume_lineage(
        payload, {"state_dict_sha256": "d" * 64}, amp_dtype="fp16", expected_prev_step=2
    )
    assert lineage["initialized_from"] == "resume" and lineage["resumed_from_step"] == 2
