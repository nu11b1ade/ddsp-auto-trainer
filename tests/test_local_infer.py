"""Deterministic chunk planning/merging for long-form inference."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from ddsp_auto_trainer import local_infer
from ddsp_auto_trainer.remote import train_runner


def test_song_file_uses_spec_key_shift_unless_explicitly_overridden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[float] = []

    def fake_synth(audio, **kwargs):
        captured.append(float(kwargs["key_shift"]))
        return np.zeros(16, dtype=np.float32)

    monkeypatch.setattr(local_infer, "load_audio", lambda *_args, **_kwargs: np.zeros(16, dtype=np.float32))
    monkeypatch.setattr(local_infer, "synthesize_audio", fake_synth)
    monkeypatch.setattr(local_infer, "write_audio", lambda destination, _audio, _sr: Path(destination))
    spec = {
        "data": {"sampling_rate": 44100, "block_size": 512},
        "infer": {"key_shift": 2},
        "model": {"t_start": 0.0},
    }
    destination = tmp_path / "out.wav"
    local_infer.synthesize_song_file(
        tmp_path / "song.wav",
        destination,
        model=None,
        vocoder=None,
        extractors=None,
        spec=spec,
        seed=1,
    )
    local_infer.synthesize_song_file(
        tmp_path / "song.wav",
        destination,
        model=None,
        vocoder=None,
        extractors=None,
        spec=spec,
        seed=1,
        key_shift=-3,
    )
    assert captured == [2.0, -3.0]


def test_plan_chunks_short_audio_is_single_chunk() -> None:
    chunks = local_infer.plan_chunks(44100, 44100, max_chunk_sec=2.0)
    assert chunks == [local_infer.Chunk(0, 44100)]


def test_plan_chunks_covers_audio_and_prefers_silence() -> None:
    sample_rate = 1000
    total = 8000
    envelope = np.full(total // 10, -10.0)
    envelope[300:360] = -90.0  # 600 ms of silence around sample 3000
    chunks = local_infer.plan_chunks(
        total,
        sample_rate,
        rms_db=envelope,
        max_chunk_sec=3.0,
        overlap_ms=50.0,
        min_silence_ms=300.0,
    )
    assert chunks[0].start == 0
    assert chunks[-1].end == total
    for left, right in itertools.pairwise(chunks):
        assert left.end >= right.start  # no gap
        assert right.start - left.start <= 3000 + 2 * 50
        assert right.end - right.start <= 3000 + 2 * 50
    boundaries = {chunk.end for chunk in chunks[:-1]}
    assert any(2900 <= boundary <= 3100 for boundary in boundaries)


def test_plan_chunks_hard_cap_without_silence() -> None:
    chunks = local_infer.plan_chunks(
        20000,
        1000,
        rms_db=np.full(2000, -5.0),
        max_chunk_sec=3.0,
        overlap_ms=20.0,
        min_silence_ms=300.0,
    )
    assert chunks[0].start == 0
    assert chunks[-1].end == 20000
    assert all(chunk.length <= 3040 for chunk in chunks)
    assert len(chunks) >= 6


def test_merge_chunks_reconstructs_constant_signal() -> None:
    pieces = [
        (local_infer.Chunk(0, 100), np.ones(100)),
        (local_infer.Chunk(80, 200), np.ones(120)),
    ]
    merged = local_infer.merge_chunks(pieces, total_samples=200)
    assert merged.shape == (200,)
    assert np.allclose(merged, 1.0)


def test_merge_chunks_pads_short_piece_and_averages_channels() -> None:
    stereo_like = np.stack([np.ones(50), np.ones(50)], axis=0)
    merged = local_infer.merge_chunks([(local_infer.Chunk(0, 60), stereo_like)], total_samples=60)
    assert merged.shape == (60,)
    assert np.allclose(merged[:50], 1.0)
    assert np.allclose(merged[50:], 0.0)


def test_plan_chunks_rejects_invalid_parameters() -> None:
    with pytest.raises(local_infer.InferenceError):
        local_infer.plan_chunks(0, 44100)
    with pytest.raises(local_infer.InferenceError):
        local_infer.plan_chunks(1000, 1000, max_chunk_sec=0)
    with pytest.raises(local_infer.InferenceError):
        local_infer.plan_chunks(10000, 1000, max_chunk_sec=1.0)  # rms_db missing


class _HookModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, units, f0, volume, spk_id, **kwargs):
        frames = int(units.shape[1])
        return torch.zeros(1, frames, 80)


class _HookVocoder:
    def infer(self, mel, f0):
        return torch.ones(1, 1, 1024)


class _HookUnits:
    def encode(self, audio_t, sample_rate, block):
        frames = int(audio_t.shape[-1] // block) + 1
        return torch.zeros(1, frames, 8, device=audio_t.device)


class _HookCurve:
    def extract(self, audio, **_kwargs):
        return np.full(audio.size // 512 + 1, 220.0)


class _LazyCacheVocoder:
    """Mirrors DDSP-SVC's STFT helpers: caches window/mel-basis tensors on first use."""

    def __init__(self) -> None:
        self.window: torch.Tensor | None = None
        self.mel_basis: torch.Tensor | None = None

    def _ensure_cache(self, device: torch.device) -> None:
        if self.window is None:
            self.window = torch.hann_window(16, device=device)
            self.mel_basis = torch.linspace(0.5, 1.5, 80, device=device)

    def infer(self, mel: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        self._ensure_cache(mel.device)
        return torch.zeros(1, 1, 1024, device=mel.device)


class _InferenceMelModel(torch.nn.Module):
    def forward(self, units, f0, volume, spk_id, **_kwargs):
        frames = int(units.shape[1])
        return torch.zeros(1, frames, 80, device=units.device)


class _VocoderReusingTrainingModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(8, 80)

    def forward(self, units, f0, volume, spk_id, vocoder=None, **_kwargs):
        assert isinstance(vocoder, _LazyCacheVocoder)
        assert vocoder.window is not None and vocoder.mel_basis is not None
        mel = self.projection(units)
        cached = vocoder.mel_basis * vocoder.window.mean()
        return (mel * cached).mean()


def test_milestone_inference_cache_does_not_poison_step_one_autograd() -> None:
    """Step-0 inference must not leave inference tensors cached on the shared vocoder."""
    vocoder = _LazyCacheVocoder()
    extractors = local_infer.InferenceExtractors(
        f0=_HookCurve(), volume=_HookCurve(), units=_HookUnits(), device="cpu"
    )
    audio = np.full(2048, 0.1, dtype=np.float32)
    wav = local_infer._segment_audio(
        audio,
        model=_InferenceMelModel(),
        vocoder=vocoder,
        extractors=extractors,
        sample_rate=44100,
        block_size=512,
        infer_step=2,
        method="euler",
        t_start=0.0,
        key_shift=0.0,
    )
    assert wav.shape == (1024,)
    assert vocoder.window is not None and vocoder.mel_basis is not None
    assert torch.is_inference(vocoder.window) is False
    assert torch.is_inference(vocoder.mel_basis) is False

    # Step 1 reuses the same vocoder (and its lazily cached STFT tensors) under autograd.
    model = _VocoderReusingTrainingModel()
    loss = model(
        torch.zeros(1, 5, 8),
        torch.zeros(1, 5, 1),
        torch.zeros(1, 5, 1),
        torch.ones(1, 1, dtype=torch.long),
        vocoder=vocoder,
    )
    loss.backward()
    assert model.projection.weight.grad is not None
    assert torch.isfinite(model.projection.weight.grad).all()


def test_milestone_inference_hook_actually_writes_audio(tmp_path: Path) -> None:
    song = local_infer.write_audio(tmp_path / "source.wav", np.full(4410, 0.1), 44100)
    extractors = local_infer.InferenceExtractors(
        f0=_HookCurve(), volume=_HookCurve(), units=_HookUnits(), device="cpu"
    )
    spec = {
        "data": {"sampling_rate": 44100, "block_size": 512},
        "infer": {"infer_step": 2, "method": "euler", "key_shift": 0, "t_start": 0.0},
        "model": {"t_start": 0.0},
    }
    hook = train_runner.build_milestone_inference_hook(
        test_songs=[song],
        output_dir=tmp_path / "milestone",
        model=_HookModel(),
        vocoder=_HookVocoder(),
        extractors=extractors,
        spec=spec,
        device="cpu",
        seed=7,
    )
    hook(15, tmp_path / "model_15.pt")
    audio_out = tmp_path / "milestone" / "step_15" / "source.wav"
    assert audio_out.is_file()
    assert audio_out.stat().st_size > 44
    assert local_infer.synthesis_metrics_path(audio_out).is_file()


def test_synthesis_clipping_metrics_measure_the_raw_waveform() -> None:
    metrics = local_infer.synthesis_clipping_metrics(np.array([0.5, 2.0, -3.0]), 44100)
    assert metrics["pre_gain_clip_ratio"] == pytest.approx(2 / 3)
    assert metrics["raw_peak"] == pytest.approx(3.0)
    assert metrics["peak_normalized"] is True


def test_synthesize_song_file_records_pre_gain_clipping_before_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = np.array([0.25, 2.0, -2.0, 0.0], dtype=np.float64)
    monkeypatch.setattr(local_infer, "load_audio", lambda *_args, **_kwargs: raw)
    monkeypatch.setattr(local_infer, "synthesize_audio", lambda *_args, **_kwargs: raw)
    spec = {"data": {"sampling_rate": 44100, "block_size": 512}, "model": {"t_start": 0.0}}
    destination = tmp_path / "out.wav"
    local_infer.synthesize_song_file(
        tmp_path / "song.wav", destination, model=None, vocoder=None, extractors=None, spec=spec, seed=1
    )
    sidecar = local_infer.synthesis_metrics_path(destination)
    payload = __import__("json").loads(sidecar.read_text(encoding="utf-8"))
    assert payload["pre_gain_clip_ratio"] == pytest.approx(0.5)
    assert payload["peak_normalized"] is True
    # The written PCM_16 preview is peak-normalized to full scale; the recorded diagnostic is
    # the raw model output, which is what evaluation must use for the pre-gain clipping ratio.
    import soundfile as sf

    written, _ = sf.read(destination)
    assert np.max(np.abs(written)) <= 1.0
    assert payload["raw_peak"] == pytest.approx(2.0)
