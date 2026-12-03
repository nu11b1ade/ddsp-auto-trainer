"""Smoke runner extractor probe: real device placement and mel/f0 grid alignment."""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from ddsp_auto_trainer.remote import smoke_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
DDSP_SVC_COMMIT = "6f3baa7f264a38b22ab60389719f1f7432c99964"
OFFICIAL_DDSP_DIR = Path(os.environ.get("DDSP_SVC_DIR", REPO_ROOT / ".cache" / "ddsp-svc" / DDSP_SVC_COMMIT))


class _F0:
    def extract(self, audio: np.ndarray, uv_interp: bool = False) -> np.ndarray:
        frames = audio.size // 512 + 1
        return np.full(frames, 440.0)


class _Volume:
    def extract(self, audio: np.ndarray) -> np.ndarray:
        frames = audio.size // 512 + 1
        return np.full(frames, 0.5)


class _Units:
    def encode(self, audio_t: torch.Tensor, sample_rate: int, block: int) -> torch.Tensor:
        assert audio_t.device.type == "cpu"
        frames = audio_t.shape[-1] // block + 1
        return torch.zeros(1, frames, 8, device=audio_t.device)


class _Vocoder:
    vocoder_sample_rate = 44100
    vocoder_hop_size = 512

    def __init__(self) -> None:
        self.window: torch.Tensor | None = None

    def extract(self, audio_t: torch.Tensor, sample_rate: int) -> torch.Tensor:
        assert audio_t.device.type == "cpu"
        if self.window is None:
            # Mirrors DDSP-SVC nvSTFT lazily caching its window on first inference.
            self.window = torch.ones(1, dtype=torch.float32, device=audio_t.device)
        frames = audio_t.shape[-1] // 512  # the pinned mel extractor emits floor(samples/hop)
        # Real DDSP-SVC vocoder layout: [batch, frames, mel_bins], not [batch, bins, frames].
        return torch.zeros(1, frames, 80, device=audio_t.device)


def test_probe_extractors_aligns_mel_and_keeps_inputs_on_the_model_device() -> None:
    spec = {"data": {"sampling_rate": 44100, "block_size": 512}}
    report: dict[str, object] = {"checks": []}
    extractors = SimpleNamespace(f0=_F0(), volume=_Volume(), units=_Units())
    ok, tensors = smoke_runner._probe_extractors(
        report, spec=spec, extractors=extractors, vocoder=_Vocoder(), device="cpu"
    )
    assert ok is True
    expected = 44100 * 3 // 2 // 512 + 1
    assert tensors["mel"].shape[1] == expected - 1
    assert tensors["f0"].shape[0] == expected - 1
    assert tensors["units"].shape[1] == expected - 1
    assert tensors["mel"].device.type == "cpu"
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["rmvpe_440hz"]["ok"] is True
    assert checks["gpu_mel_units"]["mel_f0_offset"] == 1
    assert checks["gpu_mel_units"]["real_mel_target"] is True


class _AutogradProbeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(8, 80)

    def forward(
        self,
        units: torch.Tensor,
        f0: torch.Tensor,
        volume: torch.Tensor,
        spk_id: torch.Tensor,
        aug_shift: torch.Tensor | None = None,
        vocoder: object | None = None,
        gt_spec: torch.Tensor | None = None,
        infer: bool = True,
        t_start: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prediction = self.projection(units)
        assert gt_spec is not None
        assert isinstance(vocoder, _Vocoder)
        assert vocoder.window is not None
        ddsp_loss = torch.nn.functional.mse_loss(prediction, gt_spec)
        # Reuse the vocoder's lazily cached tensor inside the differentiable loss: an
        # inference_mode cache would fail here even after detach/clone of units/mel.
        reflow_loss = prediction.square().mean() * vocoder.window.mean()
        return ddsp_loss, reflow_loss


def test_probe_forward_reports_cpu_as_unavailable_instead_of_fake_fp16() -> None:
    spec = {"model": {"t_start": 0.0}}
    report: dict[str, object] = {"checks": []}
    tensors = {
        "units": torch.zeros(1, 5, 8),
        "f0": np.full(5, 220.0),
        "volume": np.full(5, 0.5),
        "mel": torch.zeros(1, 5, 80),
    }
    assert (
        smoke_runner._probe_forward(
            report,
            spec=spec,
            model=_AutogradProbeModel(),
            vocoder=_Vocoder(),
            tensors=tensors,
            device="cpu",
        )
        is False
    )
    check = next(item for item in report["checks"] if item["name"] == "fp16_forward_backward")
    assert check["ok"] is False
    assert check["reason"] == "cuda_unavailable"
    assert check["amp_enabled"] is False
    assert check["amp_dtype"] == "cpu_unavailable"


def test_probe_forward_backward_accepts_no_grad_extractor_outputs() -> None:
    """Real extractor outputs -> real autograd backward (the T4 inference-tensor regression)."""
    spec = {"data": {"sampling_rate": 44100, "block_size": 512}, "model": {"t_start": 0.0}}
    report: dict[str, object] = {"checks": []}
    extractors = SimpleNamespace(f0=_F0(), volume=_Volume(), units=_Units())
    vocoder = _Vocoder()
    ok, tensors = smoke_runner._probe_extractors(
        report, spec=spec, extractors=extractors, vocoder=vocoder, device="cpu"
    )
    assert ok is True
    assert vocoder.window is not None
    assert torch.is_inference(vocoder.window) is False

    model = _AutogradProbeModel()
    backward_grads: list[torch.Tensor] = []
    model.projection.weight.register_hook(backward_grads.append)

    assert smoke_runner._probe_forward(
        report,
        spec=spec,
        model=model,
        vocoder=vocoder,
        tensors=tensors,
        device="cpu",
        allow_cpu_for_test=True,
    )
    assert backward_grads
    check = next(item for item in report["checks"] if item["name"] == "fp16_forward_backward")
    assert check["ok"] is True
    assert check["amp_enabled"] is False
    assert check["amp_dtype"] == "cpu"
    assert np.isfinite(check["ddsp_loss"])
    assert np.isfinite(check["reflow_loss"])


class _FakeAmpScaler:
    """GradScaler stand-in: halves its scale on update(); gradients pass through unchanged."""

    def __init__(self, initial_scale: float = 65536.0) -> None:
        self.scale_value = float(initial_scale)
        self.updates = 0

    def get_scale(self) -> float:
        return self.scale_value

    def scale(self, value: torch.Tensor) -> torch.Tensor:
        return value

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        return None

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        return None

    def update(self) -> None:
        self.updates += 1
        self.scale_value /= 2.0


class _OverflowOnceModel(_AutogradProbeModel):
    """Backward produces inf gradients for the first ``overflow_backwards`` probes."""

    def __init__(self, overflow_backwards: int) -> None:
        super().__init__()
        self._remaining_overflows = overflow_backwards
        self.backward_calls = 0

        def overflow(grad: torch.Tensor) -> torch.Tensor:
            self.backward_calls += 1
            if self.backward_calls <= self._remaining_overflows:
                return torch.full_like(grad, float("inf"))
            return grad

        self.projection.weight.register_hook(overflow)


def _install_fake_cuda_amp(monkeypatch: pytest.MonkeyPatch, scaler: _FakeAmpScaler) -> None:
    """Drive the cuda/AMP branch on CPU tensors with a simulated GradScaler."""
    original_to = torch.Tensor.to
    original_ones, original_zeros = torch.ones, torch.zeros

    def fake_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if args and args[0] == "cuda":
            return self
        return original_to(self, *args, **kwargs)

    def fake_factory(factory: Any) -> Any:
        def make(*args: object, **kwargs: object) -> torch.Tensor:
            kwargs.pop("device", None)
            return factory(*args, **kwargs)

        return make

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    monkeypatch.setattr(torch, "ones", fake_factory(original_ones))
    monkeypatch.setattr(torch, "zeros", fake_factory(original_zeros))
    monkeypatch.setattr(torch.amp, "GradScaler", lambda **_kwargs: scaler)
    monkeypatch.setattr(torch.amp, "autocast", lambda **_kwargs: contextlib.nullcontext())


def _probe_forward_tensors() -> dict[str, Any]:
    return {
        "units": torch.zeros(1, 5, 8),
        "f0": np.full(5, 220.0),
        "volume": np.full(5, 0.5),
        "mel": torch.zeros(1, 5, 80),
    }


def test_probe_forward_recovers_after_a_grad_scaler_overflow_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scaler = _FakeAmpScaler()
    _install_fake_cuda_amp(monkeypatch, scaler)
    model = _OverflowOnceModel(overflow_backwards=1)
    vocoder = _Vocoder()
    vocoder.window = torch.ones(1)
    report: dict[str, Any] = {"checks": []}

    assert smoke_runner._probe_forward(
        report,
        spec={"model": {"t_start": 0.0}},
        model=model,
        vocoder=vocoder,
        tensors=_probe_forward_tensors(),
        device="cuda",
    )
    check = next(item for item in report["checks"] if item["name"] == "fp16_forward_backward")
    assert check["ok"] is True
    assert check["amp_enabled"] is True
    assert check["amp_dtype"] == "fp16"
    assert check["backoff_steps"] == 1
    assert check["final_scale"] == 32768.0
    assert "nonfinite_params" not in check
    assert scaler.updates == 1
    assert model.backward_calls == 2


def test_probe_forward_fails_closed_when_amp_overflow_never_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scaler = _FakeAmpScaler()
    _install_fake_cuda_amp(monkeypatch, scaler)
    model = _OverflowOnceModel(overflow_backwards=10**9)
    vocoder = _Vocoder()
    vocoder.window = torch.ones(1)
    report: dict[str, Any] = {"checks": []}

    assert not smoke_runner._probe_forward(
        report,
        spec={"model": {"t_start": 0.0}},
        model=model,
        vocoder=vocoder,
        tensors=_probe_forward_tensors(),
        device="cuda",
    )
    check = next(item for item in report["checks"] if item["name"] == "fp16_forward_backward")
    assert check["ok"] is False
    assert check["nonfinite_params"] == ["projection.weight"]
    assert check["backoff_steps"] == 0
    assert check["final_scale"] == 2.0
    assert scaler.updates == 15
    assert model.backward_calls == 16


@pytest.mark.skipif(
    not (OFFICIAL_DDSP_DIR / "optimizer" / "muon.py").is_file(),
    reason="pinned DDSP-SVC checkout not present",
)
def test_resume_probe_uses_real_muon_and_forces_an_amp_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(OFFICIAL_DDSP_DIR))
    try:
        report: dict[str, object] = {"checks": []}
        spec = {
            "smoke": {
                # mid=3 gives the part run enough steps to get past the initial
                # GradScaler skips and perform a real optimizer update before publishing.
                "resume_steps": 6,
                "batch_size": 2,
                "hidden": 8,
                "dataset_size": 3,
                "decay_step": 1,
                "lr": 0.001,
                "gamma": 0.5,
            },
            "seeds": {"smoke": 7},
        }
        ok = smoke_runner._probe_resume_equivalence(report, spec=spec, device="cpu")
    finally:
        for name in [name for name in sys.modules if name == "optimizer" or name.startswith("optimizer.")]:
            del sys.modules[name]
    assert ok is True
    check = next(item for item in report["checks"] if item["name"] == "resume_equivalence")
    assert check["ok"] is True
    assert check["optimizer"] == "Muon_AdamW"
    assert check["forced_amp_skips"] >= 1


@pytest.mark.parametrize(
    ("name", "capability", "tier", "ok"),
    [
        ("NVIDIA L4", (8, 9), "L4", True),
        ("Tesla T4", (7, 5), "T4", True),
        ("NVIDIA A100-SXM4-40GB", (8, 0), "A100", True),
        ("NVIDIA H100 80GB HBM3", (9, 0), "H100", True),
        ("Tesla P100-PCIE-16GB", (6, 0), "Tesla P100-PCIE-16GB", False),
    ],
)
def test_probe_environment_accepts_sm75_and_newer(
    monkeypatch: pytest.MonkeyPatch, name: str, capability: tuple[int, int], tier: str, ok: bool
) -> None:
    monkeypatch.setattr(smoke_runner.common, "environment_snapshot", lambda: {"python": "3.11"})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=0: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _index=0: name)
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    report: dict = {"ok": True, "checks": []}
    assert smoke_runner._probe_environment(report, backend="colab") is ok
    check = report["checks"][0]
    assert check["name"] == "cuda_environment" and check["ok"] is ok
    assert check["gpu_tier"] == tier and check["backend"] == "colab"
    assert check["t4_sm75"] is (capability == (7, 5))
    assert report["environment"]["gpu_tier"] == tier and report["environment"]["backend"] == "colab"


def test_probe_environment_fails_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(smoke_runner.common, "environment_snapshot", dict)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    report: dict = {"ok": True, "checks": []}
    assert smoke_runner._probe_environment(report) is False
    assert report["environment"]["gpu_tier"] == "cpu" and report["environment"]["backend"] == "kaggle"


def test_state_dict_digest_is_shared_with_common() -> None:
    assert smoke_runner.state_dict_digest is smoke_runner.common.state_dict_digest


def test_probe_environment_checks_device_zero_specifically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A supported secondary GPU must not mask an unsupported primary (DDSP trains on device 0)."""
    monkeypatch.setattr(smoke_runner.common, "environment_snapshot", lambda: {"python": "3.11"})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    capabilities = {0: (6, 0), 1: (8, 9)}
    names = {0: "Tesla P100-PCIE-16GB", 1: "NVIDIA L4"}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: capabilities[index])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=0: names[index])
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    report: dict = {"ok": True, "checks": []}
    assert smoke_runner._probe_environment(report, backend="colab") is False
    check = report["checks"][0]
    assert check["primary_capability"] == (6, 0)
    assert check["supported_capability"] is False and check["ok"] is False
    assert check["gpu_tier"] == "Tesla P100-PCIE-16GB"
    assert report["environment"]["backend"] == "colab"
