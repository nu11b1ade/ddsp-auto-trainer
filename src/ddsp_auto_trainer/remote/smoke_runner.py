"""GPU smoke test for the pinned DDSP-SVC 6.3 stack (``mode == "smoke"``; Kaggle or Colab).

Runs on the actual GPU before any real training and verifies:

1. CUDA/GPU/package environment: any CUDA GPU with compute capability >= sm_75 (Kaggle/Colab
   T4 ``sm_75``, Colab L4 ``sm_89``, A100/H100); the GPU tier and backend are reported;
2. the exported base checkpoint still hashes to the ``.sf_dlc`` state-dict digest;
3. ``Unit2Wav``/``Vocoder``/ContentVec/RMVPE all load and run on the GPU, mel and
   unit shapes agree, and a real fp16 forward/backward produces finite losses/grads;
4. high-note F0 extraction (880 Hz) and ±12-semitone transposition arithmetic;
5. an end-to-end mid-epoch, cross-LR-decay, AMP resume-equivalence check using the
   production training loop. A failed check writes the report and fails the kernel.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import common

log = logging.getLogger(__name__)

REPORT_NAME = "smoke_report.json"


class SmokeError(common.RemoteError):
    """At least one required smoke check failed."""


#: Minimum CUDA compute capability (T4 = sm_75; L4 = sm_89 and newer tiers also pass).
MIN_COMPUTE_CAPABILITY = (7, 5)

#: Re-exported for backward compatibility; the shared implementation lives in ``common``.
state_dict_digest = common.state_dict_digest


def _tone(frequency: float, sample_rate: int, seconds: float, amplitude: float = 0.5) -> np.ndarray:
    time = np.arange(int(sample_rate * seconds), dtype=np.float64) / sample_rate
    wave = (
        0.6 * np.sin(2 * np.pi * frequency * time)
        + 0.25 * np.sin(2 * np.pi * 2 * frequency * time)
        + 0.15 * np.sin(2 * np.pi * 3 * frequency * time)
    )
    peak = float(np.max(np.abs(wave))) or 1.0
    return (amplitude * wave / peak).astype(np.float32)


def _check(report: dict[str, Any], name: str, ok: bool, **details: Any) -> bool:
    report["checks"].append({"name": name, "ok": bool(ok), **details})
    if not ok:
        report["ok"] = False
        log.error("smoke check failed: %s (%s)", name, details)
    else:
        log.info("smoke check ok: %s", name)
    return ok


def _probe_environment(report: dict[str, Any], *, backend: str = "kaggle") -> bool:
    import torch

    snapshot = common.environment_snapshot()
    cuda = bool(torch.cuda.is_available())
    capabilities: list[tuple[int, int]] = []
    names: list[str] = []
    if cuda:
        for index in range(torch.cuda.device_count()):
            capabilities.append(tuple(torch.cuda.get_device_capability(index)))
            names.append(str(torch.cuda.get_device_name(index)))
    # DDSP-SVC trains on device 0 only: a beefy secondary device must not mask an
    # unsupported primary GPU (e.g. device 0 = P100, device 1 = L4).
    primary_capability = tuple(torch.cuda.get_device_capability(0)) if cuda else None
    supported = primary_capability is not None and primary_capability >= MIN_COMPUTE_CAPABILITY
    tier = common.gpu_tier(names[0] if names else None)
    snapshot["gpu_tier"] = tier
    snapshot["backend"] = backend
    report["environment"] = snapshot
    return _check(
        report,
        "cuda_environment",
        cuda and torch.version.cuda is not None and supported,
        cuda_available=cuda,
        cuda_version=torch.version.cuda,
        capabilities=capabilities,
        primary_capability=primary_capability,
        t4_sm75=any(tuple(cap) == (7, 5) for cap in capabilities),
        min_capability=list(MIN_COMPUTE_CAPABILITY),
        supported_capability=supported,
        gpu_names=names,
        gpu_tier=tier,
        backend=backend,
    )


def _probe_checkpoint(report: dict[str, Any], pretrain_info: Mapping[str, Any], model: Any) -> bool:
    digest = state_dict_digest(model.state_dict())
    expected = pretrain_info.get("state_dict_sha256")
    return _check(
        report,
        "base_checkpoint_digest",
        bool(expected) and digest == expected,
        state_dict_sha256=digest,
        expected=expected,
    )


def _probe_extractors(
    report: dict[str, Any], *, spec: Mapping[str, Any], extractors: Any, vocoder: Any, device: str
) -> tuple[bool, Any]:
    import torch

    data = common.spec_section(spec, "data")
    sample_rate = int(data["sampling_rate"])
    block = int(data["block_size"])
    audio = _tone(440.0, sample_rate, 1.5)
    audio_t = torch.from_numpy(audio).unsqueeze(0).to(device)
    with torch.no_grad():
        f0 = np.asarray(extractors.f0.extract(audio, uv_interp=False), dtype=np.float64)
        voiced = f0[f0 > 0]
        median = float(np.median(voiced)) if voiced.size else 0.0
        volume = np.asarray(extractors.volume.extract(audio))
        mel = vocoder.extract(audio_t, sample_rate)
        units = extractors.units.encode(audio_t, sample_rate, block)
    # The pinned DDSP-SVC vocoder returns ``[batch, frames, mel_bins]`` (``[B, T, 128]``);
    # frames are axis 1. Reading axis -1 would mistake the mel-bin count for time and reject
    # perfectly valid 129-frame targets from a 3.0 s probe.
    mel_frames = int(mel.shape[1]) if mel.ndim == 3 else 0
    expected_frames = audio.size // block + 1
    aligned_frames = min(int(f0.shape[0]), int(volume.shape[0]), int(units.shape[1]), mel_frames)
    mel_np = mel.detach().float().cpu().numpy()
    mel_ok = bool(np.isfinite(mel_np).all()) and mel_np.ndim == 3 and mel_frames >= 1
    offset_ok = mel_frames in {expected_frames, expected_frames - 1}
    f0 = f0[:aligned_frames]
    volume = volume[:aligned_frames]
    units = units[:, :aligned_frames]
    mel = mel[:, :aligned_frames, :]
    ok = (
        voiced.size > 0
        and abs(median - 440.0) / 440.0 < 0.05
        and f0.shape[0] == volume.shape[0] == int(units.shape[1]) == aligned_frames
        and aligned_frames >= 1
        and offset_ok
        and mel_ok
        and mel.device.type == device.split(":")[0]
        and units.device.type == device.split(":")[0]
        and mel.shape[0] == 1
    )
    _check(
        report,
        "rmvpe_440hz",
        abs(median - 440.0) / 440.0 < 0.05 if voiced.size else False,
        median_hz=median,
        voiced_frames=int(voiced.size),
        f0_frames=int(f0.shape[0]),
        expected_frames=expected_frames,
    )
    _check(
        report,
        "gpu_mel_units",
        mel.device.type == device.split(":")[0]
        and units.device.type == device.split(":")[0]
        and int(units.shape[1]) == aligned_frames
        and mel.shape[0] == 1
        and mel_ok,
        mel_shape=list(mel.shape),
        mel_frames=mel_frames,
        units_shape=list(units.shape),
        aligned_frames=aligned_frames,
        mel_f0_offset=expected_frames - mel_frames,
        vocoder_sample_rate=vocoder.vocoder_sample_rate,
        vocoder_hop_size=vocoder.vocoder_hop_size,
        real_mel_target=True,
    )
    return ok, {"audio_t": audio_t, "f0": f0, "volume": volume, "mel": mel, "units": units}


def _probe_high_notes(report: dict[str, Any], *, spec: Mapping[str, Any], extractors: Any) -> bool:
    data = common.spec_section(spec, "data")
    sample_rate = int(data["sampling_rate"])
    f0_max = float(data["f0_max"])
    high = _tone(880.0, sample_rate, 1.5)
    low = _tone(440.0, sample_rate, 1.5)
    f0 = np.asarray(extractors.f0.extract(high, uv_interp=False), dtype=np.float64)
    low_f0 = np.asarray(extractors.f0.extract(low, uv_interp=False), dtype=np.float64)
    voiced = f0[f0 > 0]
    low_voiced = low_f0[low_f0 > 0]
    median = float(np.median(voiced)) if voiced.size else 0.0
    low_median = float(np.median(low_voiced)) if low_voiced.size else 0.0
    measured_ratio = median / low_median if low_median > 0 else 0.0
    shifted_up = median * 2 ** (12 / 12)
    shifted_down = median * 2 ** (-12 / 12)
    ok = (
        voiced.size > 0
        and low_voiced.size > 0
        and abs(median - 880.0) / 880.0 < 0.05
        and abs(low_median - 440.0) / 440.0 < 0.05
        and abs(measured_ratio - 2.0) < 0.1
        and 440.0 <= median <= f0_max
        and abs(shifted_up - 2 * median) < 1e-6
        and abs(shifted_down - median / 2) < 1e-6
    )
    return _check(
        report,
        "high_note_and_transpose",
        ok,
        median_hz=median,
        low_median_hz=low_median,
        measured_octave_ratio=measured_ratio,
        f0_max=f0_max,
        up_octave_hz=shifted_up,
        down_octave_hz=shifted_down,
        voiced_frames=int(voiced.size),
    )


def _probe_forward(
    report: dict[str, Any],
    *,
    spec: Mapping[str, Any],
    model: Any,
    vocoder: Any,
    tensors: Mapping[str, Any],
    device: str,
    allow_cpu_for_test: bool = False,
) -> bool:
    import torch

    cuda_active = device.startswith("cuda") and torch.cuda.is_available()
    if not cuda_active and not allow_cpu_for_test:
        return _check(
            report,
            "fp16_forward_backward",
            False,
            reason="cuda_unavailable",
            amp_enabled=False,
            amp_dtype="cpu_unavailable",
            device=device,
        )
    model_cfg = common.spec_section(spec, "model")
    model.train()
    # These tensors were produced by the extractor probe under no_grad. Clone them out of that
    # context so the real fp16 forward/backward below can save them for autograd safely.
    units = tensors["units"].detach().clone().to(device)
    f0 = torch.from_numpy(tensors["f0"].reshape(1, -1, 1)).float().to(device)
    volume = torch.from_numpy(tensors["volume"].reshape(1, -1, 1)).float().to(device)
    spk_id = torch.ones((1, 1), dtype=torch.long, device=device)
    mel = tensors["mel"].detach().clone().float().to(device)
    scaler = torch.amp.GradScaler(device="cuda", enabled=cuda_active)
    # Step 1 of real AMP routinely overflows at the default 65536 scale. Mirror train_runner:
    # a zero-LR optimizer lets GradScaler.step() observe found_inf and halve the scale without
    # ever mutating the model, so retry until the *unscaled* gradients are finite.
    probe_opt = torch.optim.SGD(model.parameters(), lr=0.0)
    max_attempts = 16
    attempts = max_attempts if cuda_active else 1
    finite = False
    backoff_steps = 0
    nonfinite: list[str] = []
    try:
        autocast = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if cuda_active
            else contextlib.nullcontext()
        )
        for attempt in range(attempts):
            if cuda_active and scaler.get_scale() < 1.0:
                break
            nonfinite = []
            probe_opt.zero_grad(set_to_none=True)
            with autocast:
                ddsp_loss, reflow_loss = model(
                    units,
                    f0,
                    volume,
                    spk_id,
                    aug_shift=torch.zeros((1, 1), device=device),
                    vocoder=vocoder,
                    gt_spec=mel,
                    infer=False,
                    t_start=float(model_cfg["t_start"]),
                )
            loss = ddsp_loss + reflow_loss
            if not (math_is_finite(ddsp_loss) and math_is_finite(reflow_loss)):
                break
            scaler.scale(loss).backward()
            if cuda_active:
                scaler.unscale_(probe_opt)
            nonfinite = [
                name
                for name, parameter in model.named_parameters()
                if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
            ]
            if not nonfinite:
                finite = True
                backoff_steps = attempt
                break
            if cuda_active and attempt + 1 < max_attempts:
                scaler.step(probe_opt)  # GradScaler sees found_inf and skips
                scaler.update()  # halve the scale, exactly like the real train loop
                continue
            break
    except Exception as exc:
        return _check(report, "fp16_forward_backward", False, error=f"{type(exc).__name__}: {exc}")
    finally:
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    details: dict[str, Any] = {
        "ddsp_loss": float(ddsp_loss.detach()),
        "reflow_loss": float(reflow_loss.detach()),
        "amp_enabled": cuda_active,
        "amp_dtype": "fp16" if cuda_active else "cpu",
        "final_scale": float(scaler.get_scale()) if cuda_active else 1.0,
        "backoff_steps": backoff_steps,
    }
    if not finite:
        details["nonfinite_params"] = nonfinite[:10]
    return _check(report, "fp16_forward_backward", finite, **details)


def math_is_finite(value: Any) -> bool:
    import math

    try:
        return math.isfinite(float(value.detach()))
    except Exception:
        return False


def _probe_resume_equivalence(report: dict[str, Any], *, spec: Mapping[str, Any], device: str) -> bool:
    """Real mid-epoch + LR-decay + AMP-skip-free GPU resume equivalence using the train loop."""
    import random

    import torch
    from torch import nn

    from . import train_runner

    smoke = common.spec_section(spec, "smoke")
    seeds = common.spec_section(spec, "seeds")
    steps = int(smoke.get("resume_steps", 6))
    mid = max(1, steps // 2)
    batch_size = int(smoke.get("batch_size", 4))
    hidden = int(smoke.get("hidden", 16))
    dataset_size = int(smoke.get("dataset_size", 7))
    decay_step = int(smoke.get("decay_step", 2))
    gamma = float(smoke.get("gamma", 0.5))
    lr = float(smoke.get("lr", 1e-3))
    seed = int(seeds["smoke"])

    class _InfGradient(torch.autograd.Function):
        """Finite zero forward with an infinite backward gradient (forces a GradScaler skip)."""

        @staticmethod
        def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(value)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> torch.Tensor:
            return torch.full_like(grad_output, float("inf"))

    class ProbeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8, hidden), nn.Tanh(), nn.Linear(hidden, 3))
            self.bomb = nn.Parameter(torch.zeros(()))
            # Part of the model state so a mid-epoch split/resume sees the same forced-skip step.
            self.register_buffer("call_index", torch.zeros((), dtype=torch.long))

        def forward(
            self,
            units,
            f0,
            volume,
            spk_id=None,
            aug_shift=None,
            vocoder=None,
            gt_spec=None,
            infer=True,
            t_start=0.0,
        ):
            call_index = int(self.call_index.item())
            self.call_index.add_(1)
            prediction = self.net(units.float())
            ddsp_loss = torch.nn.functional.mse_loss(prediction, gt_spec.float())
            reflow_loss = prediction.mean() ** 2
            if call_index == 1:
                # The loss stays finite, but the gradient is non-finite; the production loop must
                # skip this optimizer update and not advance the LR scheduler.
                reflow_loss = reflow_loss + _InfGradient.apply(self.bomb) * 0.0
            return ddsp_loss, reflow_loss

    class ProbeDataset:
        def __len__(self) -> int:
            return dataset_size

        def __getitem__(self, index: int) -> dict[str, Any]:
            generator = torch.Generator().manual_seed(
                seed + index + int(random.random() * 1000)  # noqa: S311 - test signal, not crypto
            )
            frames = 5
            return {
                "units": torch.randn(frames, 8, generator=generator),
                "f0": torch.randn(frames, 1, generator=generator) * 40 + 200,
                "volume": torch.rand(frames, 1, generator=generator),
                "spk_id": torch.ones(frames, dtype=torch.long),
                "aug_shift": torch.zeros(1, 1),
                "mel": torch.randn(frames, 3, generator=generator),
            }

    def config(max_steps: int, milestones: tuple[int, ...]) -> train_runner.LoopConfig:
        return train_runner.LoopConfig(
            project="smoke",
            config_fingerprint="c" * 64,
            feature_content_sha256="d" * 64,
            dataset_size=dataset_size,
            batch_size=batch_size,
            seed=seed,
            max_steps=max_steps,
            interval_val=max(1, mid - 1),
            interval_log=100,
            milestones=milestones,
            lr=lr,
            decay_step=decay_step,
            gamma=gamma,
            weight_decay=0.1,
            lambda_ddsp=1.0,
            t_start=0.0,
            amp_dtype="fp16",
            infer_step=5,
            infer_method="euler",
        )

    def build() -> tuple[Any, Any]:
        from optimizer.muon import Muon_AdamW

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = ProbeModel().to(device)
        optimizer = Muon_AdamW(
            model,
            lr=lr,
            muon_args={"weight_decay": 0.1},
            adamw_args={"weight_decay": 0},
        )
        return model, optimizer

    try:
        dataset = ProbeDataset()
        full_model, full_optimizer = build()
        cfg_full = config(steps, (max(1, mid - 1), steps))
        full_optimizer, full_scheduler, full_scaler = train_runner.prepare_training(
            full_model, cfg_full, device=device, optimizer_factory=lambda net: full_optimizer
        )
        with _temporary_dir() as root:
            train_runner.train_loop(
                full_model,
                full_optimizer,
                full_scheduler,
                full_scaler,
                dataset,
                cfg=cfg_full,
                output_dir=Path(root) / "full",
                vocoder=None,
            )
            reference = {key: value.detach().clone() for key, value in full_model.state_dict().items()}

            part_model, part_optimizer = build()
            cfg_part = config(mid, (max(1, mid - 1),))
            part_optimizer, part_scheduler, part_scaler = train_runner.prepare_training(
                part_model, cfg_part, device=device, optimizer_factory=lambda net: part_optimizer
            )
            part_summary = train_runner.train_loop(
                part_model,
                part_optimizer,
                part_scheduler,
                part_scaler,
                ProbeDataset(),
                cfg=cfg_part,
                output_dir=Path(root) / "part",
                vocoder=None,
            )
            payload = train_runner.load_resume_payload(Path(part_summary["checkpoint"]))
            resumed_model, resumed_optimizer = build()
            cfg_resume = config(steps, (max(1, mid - 1), steps))
            resumed_optimizer, resumed_scheduler, resumed_scaler = train_runner.prepare_training(
                resumed_model,
                cfg_resume,
                device=device,
                resume=payload,
                optimizer_factory=lambda net: resumed_optimizer,
            )
            train_runner.train_loop(
                resumed_model,
                resumed_optimizer,
                resumed_scheduler,
                resumed_scaler,
                ProbeDataset(),
                cfg=cfg_resume,
                output_dir=Path(root) / "resumed",
                vocoder=None,
                resume=payload,
            )
        equal = all(torch.equal(value, resumed_model.state_dict()[key]) for key, value in reference.items())
        max_delta = max(
            float((value - resumed_model.state_dict()[key]).abs().max())
            for key, value in reference.items()
            if value.dtype.is_floating_point
        )
        forced_amp_skip = int(part_summary["stats"]["skipped_amp_nonfinite"]) >= 1
    except Exception as exc:
        return _check(report, "resume_equivalence", False, error=f"{type(exc).__name__}: {exc}")
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return _check(
        report,
        "resume_equivalence",
        equal and forced_amp_skip,
        steps=steps,
        mid_epoch_step=mid,
        max_weight_delta=max_delta,
        amp_dtype="fp16",
        optimizer="Muon_AdamW",
        forced_amp_skips=int(part_summary["stats"]["skipped_amp_nonfinite"]),
        decay_step=decay_step,
    )


class _temporary_dir:
    def __enter__(self) -> str:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        return self._tmp.name

    def __exit__(self, *args: Any) -> None:
        self._tmp.cleanup()


def main(spec: Mapping[str, Any]) -> dict[str, Any]:
    common.validate_run_spec(spec, expected_mode="smoke")
    ddsp = common.spec_section(spec, "ddsp_svc")
    paths = common.spec_section(spec, "paths")
    seeds = common.spec_section(spec, "seeds")
    kernel = spec.get("kernel") or {}
    work_dir = Path(str(paths["work_dir"])).resolve()
    output_dir = Path(str(paths["output_dir"])).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = seeds.get("smoke")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise common.RemoteSpecError("seeds.smoke must be a non-negative integer")
    common.seed_everything(seed)

    report: dict[str, Any] = {"schema_version": 1, "ok": True, "checks": []}
    _probe_environment(report, backend=str(spec.get("backend", "kaggle")))
    checkout = common.ensure_ddsp_svc_checkout(
        str(ddsp["repo_url"]), str(ddsp["commit"]), work_dir / "DDSP-SVC", log=log
    )
    pretrain_info = common.restore_pretrain_layout(
        common.resolve_input_dir(spec, "pretrain"),
        checkout,
        expected_ddsp_svc_commit=str(ddsp["commit"]),
        expected_pins=common.spec_section(spec, "pretrain_pins"),
    )
    report["pretrain"] = pretrain_info
    os.chdir(checkout)
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    import torch

    from . import infer_runner, train_runner

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocoder = train_runner.build_model(spec, device)
    model.to(device)
    base = common.load_weights_only(pretrain_info["base_checkpoint"])
    if not isinstance(base, dict) or "model" not in base:
        raise SmokeError("base checkpoint has no model state")
    model.load_state_dict(base["model"], strict=True)
    _probe_checkpoint(report, pretrain_info, model)

    try:
        extractors = infer_runner.load_inference_extractors(spec, device=device)
        ok_extractors, tensors = _probe_extractors(
            report, spec=spec, extractors=extractors, vocoder=vocoder, device=device
        )
        if ok_extractors:
            _probe_high_notes(report, spec=spec, extractors=extractors)
            _probe_forward(report, spec=spec, model=model, vocoder=vocoder, tensors=tensors, device=device)
        else:
            _check(report, "extractor_dependent_checks", False, reason="extractor probe failed")
    except Exception as exc:
        _check(report, "extractor_probes", False, error=f"{type(exc).__name__}: {exc}")
    finally:
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _probe_resume_equivalence(report, spec=spec, device=device)
    report["ok"] = all(check["ok"] for check in report["checks"])
    common.save_json(output_dir / REPORT_NAME, report)
    common.write_run_manifest(
        output_dir,
        kind="smoke",
        kernel_ref=str(kernel.get("ref") or ""),
        kernel_version=kernel.get("version") if isinstance(kernel.get("version"), int) else None,
        global_step=None,
        extra={"smoke_ok": report["ok"], "environment": report.get("environment")},
    )
    if not report["ok"]:
        failed = [check["name"] for check in report["checks"] if not check["ok"]]
        raise SmokeError(f"smoke checks failed: {failed}")
    return report
