"""Audio cleaning / 24k->44.1k resampling / slicing (hard >= 2.5 s guarantee) / loudness / QC /
source-grouped split / fixed singing test set / end-to-end dataset build (synthetic audio only)."""

from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from conftest import ffmpeg_available, harmonic_tone, silence, utterance, write_audio
from ddsp_auto_trainer import audio_pipeline as ap
from ddsp_auto_trainer.config import AudioSection, QCSection, SplitSection
from ddsp_auto_trainer.security import PathTraversalError, sha256_file

SR = ap.TARGET_SAMPLE_RATE
AUDIO = AudioSection()
QC = QCSection()
MIN_LEN = math.ceil(AUDIO.min_duration_sec * SR)
MAX_LEN = math.floor(AUDIO.max_duration_sec * SR)


def tone_db(x: np.ndarray, sr: int, freq: float) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, 1 / sr)
    band = (freqs > freq * 0.97) & (freqs < freq * 1.03)
    return 20 * math.log10(spectrum[band].max() + 1e-20)


def sine(freq: float, seconds: float, sr: int, amp: float = 0.5) -> np.ndarray:
    return amp * np.sin(2 * np.pi * freq * np.arange(round(seconds * sr)) / sr)


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "suffix,fmt,subtype",
    [
        (".wav", "WAV", "PCM_16"),
        (".flac", "FLAC", "PCM_24"),
        (".ogg", "OGG", "VORBIS"),
        (".mp3", "MP3", "MPEG_LAYER_III"),
    ],
)
def test_decode_formats_via_libsndfile(tmp_path: Path, suffix: str, fmt: str, subtype: str) -> None:
    x = harmonic_tone(1.5, 24000, seed=1)
    path = tmp_path / f"a{suffix}"
    sf.write(path, np.stack([x, 0.5 * x], axis=1), 24000, format=fmt, subtype=subtype)
    decoded = ap.decode_audio(path)
    assert decoded.decoder == "soundfile"
    assert decoded.sample_rate == 24000 and decoded.samples.dtype == np.float32
    assert decoded.samples.shape[1] == 2
    assert abs(decoded.samples.shape[0] / 24000 - 1.5) < 0.1


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_decode_m4a_via_ffmpeg(tmp_path: Path) -> None:
    wav = write_audio(tmp_path / "src.wav", harmonic_tone(2.0, 44100, seed=2), 44100)
    m4a = tmp_path / "song.m4a"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", str(m4a)], check=True
    )
    decoded = ap.decode_audio(m4a)
    assert decoded.decoder == "ffmpeg" and decoded.sample_rate == 44100
    assert abs(decoded.samples.shape[0] / 44100 - 2.0) < 0.1
    with pytest.raises(ap.AudioDecodeError):
        ap.decode_audio(m4a, ffmpeg=str(tmp_path / "missing-ffmpeg"))


def test_decode_corrupt_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.wav"
    bad.write_bytes(os.urandom(2048))
    with pytest.raises(ap.AudioDecodeError):
        ap.decode_audio(bad, ffmpeg=str(tmp_path / "missing-ffmpeg"))


def test_decode_ffmpeg_uses_protocol_whitelist_and_minimal_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "in" / "song.m4a"
    source.parent.mkdir()
    source.write_bytes(b"not really an m4a")
    monkeypatch.setenv("KAGGLE_KEY", "opaque-kaggle-value")
    monkeypatch.setenv("LD_PRELOAD", "/tmp/evil.dylib")
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((list(command), dict(kwargs)))
        sf.write(command[-1], harmonic_tone(1.0, 22050, seed=80), 22050, subtype="PCM_16")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ap.subprocess, "run", fake_run)
    decoded = ap.decode_audio(source, ffmpeg=str(tmp_path / "bin" / "ffmpeg"))
    assert decoded.decoder == "ffmpeg" and decoded.sample_rate == 22050
    command, kwargs = calls[0]
    assert command[command.index("-protocol_whitelist") + 1] == "file,pipe"
    assert command[command.index("-i") + 1] == f"file:{source.resolve()}"
    assert kwargs["timeout"] == 900
    environment = kwargs["env"]
    assert "KAGGLE_KEY" not in environment and "LD_PRELOAD" not in environment
    assert environment["LC_ALL"] == "C" and environment["LANG"] == "C"
    assert environment["PATH"]


def test_decode_ffmpeg_diagnostics_hide_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "private-dir" / "a.m4a"
    source.parent.mkdir()
    source.write_bytes(b"broken")
    executable = tmp_path / "tools" / "ffmpeg"
    stderr = (
        f"{source.resolve()}: Invalid data found when processing input\n"
        f"{executable}: error while opening encoder for output stream\n"
    )

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", stderr)

    monkeypatch.setattr(ap.subprocess, "run", fake_run)
    with pytest.raises(ap.AudioDecodeError) as excinfo:
        ap.decode_audio(source, ffmpeg=str(executable))
    message = str(excinfo.value)
    assert str(tmp_path) not in message and str(executable) not in message
    assert "a.m4a" in message and "ffmpeg" in message
    assert "Invalid data found" in message


def test_qc_reports_sanitize_ffmpeg_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "broken.m4a"
    source.write_bytes(b"broken")
    stderr = f"{source.resolve()}: moov atom not found\n{tmp_path}/bin/ffmpeg: invalid data\n"

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", stderr)

    monkeypatch.setattr(ap.subprocess, "run", fake_run)
    record, slices, dropped = ap.process_training_source(
        source, "broken.m4a", sha256_file(source), AUDIO, QC, ffmpeg=str(tmp_path / "bin" / "ffmpeg")
    )
    assert record.status == "rejected" and record.reasons == ["decode_error"]
    assert slices == [] and dropped == []
    error = record.info["error"]
    assert "moov atom not found" in error and "broken.m4a" in error
    assert str(tmp_path) not in error, "QC diagnostics must not leak local absolute paths"


def test_ffmpeg_version_reports_only_the_version_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command, 0, "ffmpeg version 7.0.1-test Copyright (c) 2000-2024\n", ""
        )

    monkeypatch.setattr(ap.subprocess, "run", fake_run)
    assert ap.ffmpeg_version(str(tmp_path / "ffmpeg")) == "7.0.1-test"

    def failing(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "boom")

    monkeypatch.setattr(ap.subprocess, "run", failing)
    assert ap.ffmpeg_version(str(tmp_path / "ffmpeg")) is None


def test_to_mono_averages_channels() -> None:
    stereo = np.stack([np.full(10, 0.5), np.full(10, -0.1)], axis=1).astype(np.float32)
    mono = ap.to_mono(stereo)
    assert mono.dtype == np.float32 and np.allclose(mono, 0.2)


# ---------------------------------------------------------------------------
# Resampling & cleaning
# ---------------------------------------------------------------------------


def test_resample_24k_to_44k_preserves_content_without_imaging() -> None:
    x = sine(1000, 2.0, 24000, amp=0.5) + sine(11000, 2.0, 24000, amp=0.25)
    y = ap.resample(x, 24000, SR)
    assert y.dtype == np.float32
    assert abs(y.size - round(x.size * SR / 24000)) <= 1
    assert abs(tone_db(y, SR, 1000) - tone_db(x, 24000, 1000) - 20 * math.log10(y.size / x.size)) < 0.2
    spectrum = np.abs(np.fft.rfft(y * np.hanning(y.size)))
    freqs = np.fft.rfftfreq(y.size, 1 / SR)
    images = spectrum[freqs > 12500].max()
    assert 20 * math.log10(images / spectrum.max()) < -90, (
        "soxr HQ must suppress spectral images above 12 kHz"
    )
    same = ap.resample(y, SR, SR)
    assert np.array_equal(same, y) and same is not y


def test_dc_removal_and_zero_phase_highpass() -> None:
    sr = SR
    assert abs(ap.remove_dc(sine(200, 1.0, sr) + 0.2).mean()) < 1e-12
    low = ap.highpass_zero_phase(sine(20, 4.0, sr), sr, 40.0, 4)
    mid = ap.highpass_zero_phase(sine(200, 4.0, sr), sr, 40.0, 4)
    core = slice(sr, 3 * sr)
    assert 20 * math.log10(np.abs(low[core]).max() / 0.5) < -30, "20 Hz rumble must be strongly attenuated"
    reference = sine(200, 4.0, sr)
    assert np.max(np.abs(mid[core] - reference[core])) < 2e-3, "passband must be untouched and zero-phase"
    lag = np.argmax(signal.correlate(mid[core], reference[core], mode="full")) - (core.stop - core.start - 1)
    assert lag == 0
    assert ap.highpass_zero_phase(np.zeros(3), sr, 40.0, 4).shape == (3,)


def test_frame_rms_and_peak() -> None:
    db, hop = ap.frame_rms_db(sine(440, 1.0, SR, amp=0.1), SR, 40.0, 10.0)
    assert hop == 441 and db.size == 1 + SR // 441
    assert abs(np.median(db) - 20 * math.log10(0.1 / math.sqrt(2))) < 0.2
    assert ap.peak_dbfs(np.zeros(5)) == -math.inf
    assert abs(ap.peak_dbfs(np.array([0.5, -1.0])) - 0.0) < 1e-12


def test_loudness_normalization_hits_target_or_peak_ceiling() -> None:
    quiet = harmonic_tone(4.0, SR, amplitude=0.05, seed=3)
    result = ap.loudness_normalize(quiet, SR, -18.0, -1.0)
    assert result is not None and not result.peak_limited
    assert abs(result.output_lufs - (-18.0)) < 0.1
    assert result.output_peak_dbfs <= -1.0 + 1e-9
    spiky = 0.01 * harmonic_tone(4.0, SR, amplitude=1.0, seed=4)
    spiky[SR::SR] = 0.9
    limited = ap.loudness_normalize(spiky, SR, -18.0, -1.0)
    assert limited is not None and limited.peak_limited
    assert abs(limited.output_peak_dbfs - (-1.0)) < 1e-6
    assert limited.output_lufs < -18.0
    assert ap.loudness_normalize(np.zeros(4 * SR), SR, -18.0, -1.0) is None


def test_voiced_ratio_separates_voice_from_noise() -> None:
    assert ap.voiced_ratio(harmonic_tone(3.0, SR, seed=5), SR, 65, 1100) > 0.9
    noise = 0.3 * np.random.default_rng(0).standard_normal(3 * SR)
    assert ap.voiced_ratio(noise, SR, 65, 1100) < ap.NO_F0_RATIO


def test_pcm16_conversion_is_explicit_and_clipped() -> None:
    pcm = ap.to_pcm16(np.array([0.0, 0.5, -1.0, 1.5, -1.5]))
    assert pcm.dtype == np.int16
    # -1.0 dBFS is enforced in integer units *after* rounding.
    limit = ap.pcm16_peak_limit(-1.0)
    assert limit == 29204
    assert pcm.tolist() == [0, 16384, -limit, limit, -limit]
    full_scale = ap.to_pcm16(np.array([-1.0, 1.0]), peak_ceiling_dbfs=0.0)
    assert full_scale.tolist() == [-ap.PCM16_MAX, ap.PCM16_MAX]
    assert ap.peak_dbfs(pcm / ap.PCM16_SCALE) <= -1.0


# ---------------------------------------------------------------------------
# Slicing
# ---------------------------------------------------------------------------


def test_validate_slice_bounds_uses_exact_fractional_duration_limits() -> None:
    audio = AudioSection(min_duration_sec=2.5501, max_duration_sec=5.2)
    min_len = math.ceil(audio.min_duration_sec * SR)
    max_len = math.floor(audio.max_duration_sec * SR)
    n_samples = max_len + 1000
    ap.validate_slice_bounds(0, min_len, n_samples, SR, audio)
    ap.validate_slice_bounds(10, 10 + max_len, n_samples, SR, audio)
    with pytest.raises(ValueError, match="outside"):
        ap.validate_slice_bounds(0, min_len - 1, n_samples, SR, audio)
    with pytest.raises(ValueError, match="outside"):
        ap.validate_slice_bounds(10, 10 + max_len + 1, n_samples, SR, audio)
    for bad_start, bad_end, n in [
        (1.0, min_len, n_samples),
        (0, float(min_len), n_samples),
        (True, min_len, n_samples),
        (-1, min_len, n_samples),
        (0, n_samples + 1, n_samples),
        (min_len, min_len, n_samples),
    ]:
        with pytest.raises(ValueError):
            ap.validate_slice_bounds(bad_start, bad_end, n, SR, audio)


def test_active_spans_bridge_short_gaps() -> None:
    active = np.array([0, 1, 1, 0, 0, 0, 1, 0, 1, 0], dtype=bool)
    assert ap.active_spans(active, 2) == [(1, 3), (6, 9)]
    assert ap.active_spans(active, 5) == [(1, 9)]
    assert ap.active_spans(np.zeros(5, dtype=bool), 2) == []


def test_frames_to_samples_never_overlap() -> None:
    spans = ap.frames_to_samples([(0, 10), (12, 20)], hop=100, keep=300, n_samples=1900)
    assert spans[0] == (0, 1300)
    assert spans[1][0] >= spans[0][1] and spans[1][1] == 1900


def _check_partition(pieces: list[tuple[int, int]], start: int, end: int) -> None:
    assert pieces[0][0] == start and pieces[-1][1] == end
    for (_, a_end), (b_start, _) in itertools.pairwise(pieces):
        assert a_end == b_start
    for s, e in pieces:
        assert MIN_LEN <= e - s <= MAX_LEN, (s, e)


def test_split_long_span_partitions_any_length() -> None:
    rng = np.random.default_rng(42)
    hop = 441
    for _ in range(200):
        length = int(rng.integers(MAX_LEN + 1, 6 * MAX_LEN))
        start = int(rng.integers(0, SR))
        energy = rng.normal(-30, 6, size=(start + length) // hop + 2)
        pieces = ap.split_long_span((start, start + length), MIN_LEN, MAX_LEN, energy, hop)
        _check_partition(pieces, start, start + length)


def test_split_long_span_handles_hours_without_recursion_limits() -> None:
    hop = 441
    length = 2 * 3600 * SR  # two hours with no usable pause -> > 1000 pieces
    energy = np.random.default_rng(3).normal(-30, 6, size=length // hop + 2)
    pieces = ap.split_long_span((0, length), MIN_LEN, MAX_LEN, energy, hop)
    assert len(pieces) > 1000
    _check_partition(pieces, 0, length)


def test_split_long_span_cuts_at_energy_valley() -> None:
    hop = 441
    energy = np.full(12 * SR // hop + 2, -20.0)
    valley = round(5.0 * SR / hop)
    energy[valley] = -80.0
    pieces = ap.split_long_span((0, 12 * SR), MIN_LEN, MAX_LEN, energy, hop)
    assert pieces[0] == (0, valley * hop)


def test_merge_short_spans() -> None:
    s = SR
    kept, dropped = ap.merge_short_spans([(0, 3 * s), (int(3.4 * s), 4 * s)], MIN_LEN, MAX_LEN, s)
    assert kept == [(0, 4 * s)] and dropped == []
    kept, dropped = ap.merge_short_spans([(0, 3 * s), (6 * s, 7 * s)], MIN_LEN, MAX_LEN, s)
    assert kept == [(0, 3 * s)] and dropped == [(6 * s, 7 * s)], "gap above max_merge_gap: drop"
    kept, dropped = ap.merge_short_spans(
        [(0, int(9.5 * s)), (int(9.8 * s), int(10.8 * s))], MIN_LEN, MAX_LEN, s
    )
    assert dropped == [(int(9.8 * s), int(10.8 * s))], "merge would exceed max_duration: drop"
    kept, dropped = ap.merge_short_spans(
        [(0, s), (int(1.2 * s), int(2.0 * s)), (int(2.1 * s), int(3.0 * s))], MIN_LEN, MAX_LEN, s
    )
    assert kept == [(0, int(3.0 * s))] and dropped == []
    kept, _ = ap.merge_short_spans(
        [(0, 3 * s), (int(3.5 * s), int(4.0 * s)), (int(4.5 * s), int(8 * s))], MIN_LEN, MAX_LEN, s
    )
    assert kept == [(0, int(4.0 * s)), (int(4.5 * s), 8 * s)], "ties merge with the previous span"


def test_plan_slices_hard_duration_guarantee_on_random_layouts() -> None:
    rng = np.random.default_rng(7)
    for trial in range(25):
        layout: list[tuple[str, float]] = [("s", 0.3)]
        for _ in range(int(rng.integers(2, 9))):
            layout.append(("v", float(rng.choice([0.4, 1.0, 2.0, 3.5, 6.0, 9.5, 14.0, 23.0]))))
            layout.append(("s", float(rng.choice([0.1, 0.25, 0.4, 0.8, 1.5, 3.0]))))
        x = utterance(SR, layout, seed=trial)
        plan = ap.plan_slices(x, SR, AUDIO)
        for s, e in plan.spans:
            assert MIN_LEN <= e - s <= MAX_LEN, (trial, s, e)
        assert all(e - s < MIN_LEN for s, e in plan.dropped)
        bounds = sorted(plan.spans + plan.dropped)
        assert all(a[1] <= b[0] for a, b in itertools.pairwise(bounds)), "slices never overlap"


def test_long_continuous_phrase_is_split_and_short_isolated_phrase_dropped() -> None:
    long_take = utterance(SR, [("s", 0.3), ("v", 25.0), ("s", 0.3)], seed=1)
    plan = ap.plan_slices(long_take, SR, AUDIO)
    assert len(plan.spans) >= 3 and not plan.dropped
    isolated = utterance(SR, [("s", 0.5), ("v", 3.0), ("s", 2.0), ("v", 1.0), ("s", 0.5)], seed=2)
    plan = ap.plan_slices(isolated, SR, AUDIO)
    assert len(plan.spans) == 1 and len(plan.dropped) == 1
    nearby = utterance(SR, [("s", 0.5), ("v", 3.0), ("s", 0.6), ("v", 1.0), ("s", 0.5)], seed=3)
    plan = ap.plan_slices(nearby, SR, AUDIO)
    assert len(plan.spans) == 1 and not plan.dropped
    assert plan.spans[0][1] - plan.spans[0][0] > 4.4 * SR, "short phrase merged into its neighbour"


def test_slicing_is_independent_of_recording_level() -> None:
    x = utterance(SR, [("s", 0.5), ("v", 3.0), ("s", 0.8), ("v", 4.0), ("s", 0.5)], seed=4)
    loud = ap.plan_slices(x, SR, AUDIO).spans
    quiet = ap.plan_slices(x * 10 ** (-30 / 20), SR, AUDIO).spans
    assert loud == quiet and len(loud) == 2


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------


def _process(
    tmp_path: Path, name: str, data: np.ndarray, sr: int = 24000, subtype: str | None = None
) -> tuple[Any, list[Any], list[Any]]:
    path = write_audio(tmp_path / name, data, sr, subtype)
    return ap.process_training_source(path, name, sha256_file(path), AUDIO, QC)


def test_qc_accepts_clean_voice_and_records_metrics(tmp_path: Path) -> None:
    record, slices, dropped = _process(
        tmp_path, "ok.wav", utterance(24000, [("s", 0.3), ("v", 4.0), ("s", 0.3)], seed=5)
    )
    assert record.status == "ok" and len(slices) == 1 and not dropped
    metrics = slices[0].metrics
    assert slices[0].accepted and slices[0].audio is not None
    assert metrics["voiced_ratio"] > 0.8 and metrics["clipping_ratio"] == 0
    assert abs(metrics["output_lufs"] - (-18.0)) < 0.2 and metrics["output_peak_dbfs"] <= -1.0
    assert record.info["sample_rate_in"] == 24000 and record.info["channels_in"] == 1


@pytest.mark.parametrize(
    "name,builder,reason",
    [
        (
            "clipped.wav",
            lambda: np.clip(utterance(24000, [("v", 4.0)], seed=6) * 8, -1, 1),
            ap.RejectReason.CLIPPING,
        ),
        (
            "noise.wav",
            lambda: 0.2 * np.random.default_rng(1).standard_normal(24000 * 4),
            ap.RejectReason.NO_F0,
        ),
        ("quiet.wav", lambda: utterance(24000, [("v", 3.5)], seed=7) * 0.005, ap.RejectReason.PEAK_TOO_LOW),
        (
            "mostly_unvoiced.wav",
            lambda: np.concatenate(
                [
                    harmonic_tone(0.9, 24000, amplitude=0.2, seed=8),
                    0.15
                    * signal.sosfilt(
                        signal.butter(4, 3000, "highpass", fs=24000, output="sos"),
                        np.random.default_rng(2).standard_normal(24000 * 3),
                    ),
                ]
            ),
            ap.RejectReason.LOW_VOICED_RATIO,
        ),
    ],
)
def test_qc_rejections_have_structured_reasons(
    tmp_path: Path, name: str, builder: Any, reason: ap.RejectReason
) -> None:
    record, slices, _ = _process(tmp_path, name, builder())
    assert slices, "the segment must reach QC (not be dropped by slicing)"
    assert reason.value in slices[0].reasons
    assert not slices[0].accepted and slices[0].audio is None
    assert record.status == "rejected" and reason.value in record.reasons


def test_source_level_rejections(tmp_path: Path) -> None:
    nan = utterance(24000, [("v", 3.0)], seed=9).astype(np.float32)
    nan[100] = np.nan
    record, slices, _ = _process(tmp_path, "nan.wav", nan, subtype="FLOAT")
    assert record.reasons == [ap.RejectReason.NON_FINITE.value] and not slices
    record, _, _ = _process(tmp_path, "short.wav", harmonic_tone(1.5, 24000, seed=10))
    assert record.reasons == [ap.RejectReason.TOO_SHORT.value]
    record, _, _ = _process(tmp_path, "silent.wav", np.zeros(24000 * 4))
    assert record.reasons == [ap.RejectReason.SILENT.value]
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"RIFF" + os.urandom(100))
    record, _, _ = ap.process_training_source(
        corrupt, "corrupt.wav", "0" * 64, AUDIO, QC, ffmpeg=str(tmp_path / "none")
    )
    assert record.reasons == [ap.RejectReason.DECODE_ERROR.value]


# ---------------------------------------------------------------------------
# Train / val split
# ---------------------------------------------------------------------------


def _slice(group: str, index: int, start: float, duration: float) -> ap.SliceRecord:
    return ap.SliceRecord(
        slice_id=f"{group}_{index:03d}",
        group=group,
        source=f"{group}.wav",
        index=index,
        start_sample=round(start * SR),
        end_sample=round((start + duration) * SR),
        sample_rate=SR,
        metrics={},
    )


def _corpus_slices() -> list[ap.SliceRecord]:
    slices = []
    for g in range(15):
        duration = (3.0, 6.0, 9.0)[g % 3]
        for i in range(1 + g % 2):
            slices.append(_slice(f"g{g:02d}", i, i * 10.0, duration))
    return slices


def test_split_is_grouped_deterministic_and_covers_durations() -> None:
    slices = _corpus_slices()
    plan = ap.assign_splits(slices, val_count=5, seed=1234)
    assert plan.strategy == "group"
    assert plan == ap.assign_splits(list(reversed(slices)), val_count=5, seed=1234), "order-independent"
    assert 1 <= len(plan.val) <= 5
    group_of = {s.slice_id: s.group for s in slices}
    assert {group_of[i] for i in plan.val}.isdisjoint({group_of[i] for i in plan.train}), "no source leakage"
    assert len(plan.train) + len(plan.val) == len(slices)
    durations = {round((s.end_sample - s.start_sample) / SR) for s in slices if s.slice_id in plan.val}
    assert len(durations) >= 2, "validation should cover different durations"
    seeds = {tuple(ap.assign_splits(slices, val_count=5, seed=seed).val) for seed in range(6)}
    assert len(seeds) > 1, "the seed changes the selection"


def test_language_split_keeps_whole_sources_and_covers_each_language() -> None:
    quotas = {"zh": 2, "ja": 3, "en": 4}
    slices = [
        _slice(f"{language}/source-{source}", index, index * 6, 3 + source)
        for language in quotas
        for source in range(4)
        for index in range(1 + source % 2)
    ]
    plan = ap.assign_splits(slices, val_count=quotas, seed=1234)
    assert plan.strategy == "group_by_language"
    assert plan == ap.assign_splits(
        list(reversed(slices)), val_count=dict(reversed(list(quotas.items()))), seed=1234
    )
    assert set(plan.train) | set(plan.val) == {item.slice_id for item in slices}
    train_groups = {item.group for item in slices if item.slice_id in plan.train}
    val_groups = {item.group for item in slices if item.slice_id in plan.val}
    assert train_groups.isdisjoint(val_groups)
    for language, count in quotas.items():
        prefix = f"{language}/"
        assert sum(take.startswith(prefix) for take in plan.val) == count
        assert any(take.startswith(prefix) for take in plan.train)


def test_language_split_rejects_missing_or_unclassified_sources() -> None:
    slices = [_slice(f"zh/source-{number}", 0, 0, 4) for number in range(2)]
    quotas = {"zh": 1, "en": 1}
    with pytest.raises(ap.DatasetSplitError, match="language en"):
        ap.assign_splits(slices, val_count=quotas, seed=1234)
    with pytest.raises(ap.DatasetSplitError, match="outside the configured language directories"):
        ap.assign_splits([*slices, _slice("flat-source", 0, 0, 4)], val_count=quotas, seed=1234)


def test_split_rejects_single_source_instead_of_leaking_across_splits() -> None:
    slices = [_slice("only", i, i * 5.0, 4.0) for i in range(8)]
    with pytest.raises(ap.DatasetSplitError, match="disjoint usable source groups"):
        ap.assign_splits(slices, val_count=3, seed=1)


def test_split_errors_when_impossible() -> None:
    with pytest.raises(ap.DatasetSplitError):
        ap.assign_splits([_slice("a", 0, 0, 3)], val_count=1, seed=0)
    with pytest.raises(ap.DatasetSplitError):
        ap.assign_splits([_slice("a", 0, 0, 3), _slice("b", 0, 0, 3)], val_count=2, seed=0)
    with pytest.raises(ap.DatasetSplitError):
        ap.assign_splits([_slice("a", 0, 0, 3), _slice("a", 1, 4, 3)], val_count=1, seed=0)
    rejected = _slice("c", 0, 0, 3)
    rejected.reasons.append("clipping")
    with pytest.raises(ap.DatasetSplitError):
        ap.assign_splits([_slice("a", 0, 0, 3), rejected], val_count=1, seed=0)


# ---------------------------------------------------------------------------
# Fixed singing test set
# ---------------------------------------------------------------------------


def test_test_song_is_only_resampled_and_downmixed(tmp_path: Path) -> None:
    sr_in = 48000
    left = np.concatenate(
        [harmonic_tone(2.0, sr_in, 330, seed=1), silence(2.0, sr_in), harmonic_tone(3.0, sr_in, 440, seed=2)]
    )
    stereo = np.stack([left, 0.5 * left], axis=1)
    src = write_audio(tmp_path / "in" / "Song A.wav", stereo, sr_in, "FLOAT")
    record = ap.process_test_song(src, "Song A.wav", sha256_file(src), tmp_path / "out")
    out, sr = sf.read(tmp_path / "out" / record.path, dtype="int16")
    assert sr == SR and out.ndim == 1 and sf.info(tmp_path / "out" / record.path).subtype == "PCM_16"
    expected = ap.to_pcm16(ap.resample(ap.to_mono(stereo.astype(np.float32)), sr_in, SR))
    assert np.array_equal(out, expected), "no trimming, filtering or loudness change: sample-aligned"
    assert record.num_samples == record.expected_num_samples == round(stereo.shape[0] * SR / sr_in)
    assert record.anti_clip_gain_db == 0.0 and record.channels_in == 2


def test_test_song_anti_clip_gain_only_when_needed(tmp_path: Path) -> None:
    square = np.sign(sine(1000, 2.0, 24000, amp=1.0)).astype(np.float32)
    src = write_audio(tmp_path / "square.wav", square, 24000, "FLOAT")
    record = ap.process_test_song(src, "square.wav", sha256_file(src), tmp_path / "out")
    pcm, _ = sf.read(tmp_path / "out" / record.path, dtype="int16")
    assert record.anti_clip_gain_db < 0
    assert int(np.abs(pcm.astype(np.int32)).max()) <= ap.PCM16_MAX
    assert np.mean(np.abs(pcm) >= 32767) < 0.001, "uniform gain, not clipping"


# ---------------------------------------------------------------------------
# End-to-end dataset build
# ---------------------------------------------------------------------------


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Path]:
    raw, test = tmp_path / "raw", tmp_path / "test_singing"
    for i in range(10):
        layout = [
            ("s", 0.3),
            ("v", 1.5 + 0.4 * (i % 3)),
            ("s", 0.15),
            ("v", 1.6),
            ("s", 0.7),
            ("v", 2.6 + 0.6 * (i % 4)),
            ("s", 0.4),
        ]
        if i % 3 == 0:
            data = utterance(48000, layout, seed=i)
            write_audio(
                raw / "spk" / f"utt_{i:02d}.wav", np.stack([data, data * 0.9], axis=1), 48000, "PCM_24"
            )
        else:
            write_audio(raw / "spk" / f"utt_{i:02d}.wav", utterance(24000, layout, seed=i), 24000, "PCM_16")
    sf.write(
        raw / "extra" / "phrase.flac" if (raw / "extra").mkdir() is None else None,
        utterance(24000, [("v", 5.0)], seed=50),
        24000,
    )
    sf.write(
        raw / "extra" / "phrase.mp3",
        utterance(44100, [("s", 0.2), ("v", 4.0), ("s", 0.2)], seed=51),
        44100,
        format="MP3",
    )
    write_audio(
        raw / "extra" / "long_take.ogg",
        utterance(24000, [("s", 0.2), ("v", 23.0), ("s", 0.2)], seed=52),
        24000,
    )
    shutil.copy(raw / "spk" / "utt_01.wav", raw / "extra" / "utt_01_copy.wav")
    write_audio(
        raw / "bad" / "clipped.wav", np.clip(utterance(24000, [("v", 4.0)], seed=53) * 8, -1, 1), 24000
    )
    write_audio(raw / "bad" / "noise.wav", 0.2 * np.random.default_rng(3).standard_normal(24000 * 4), 24000)
    (raw / "spk" / "._utt_00.wav").write_bytes(b"\x00\x05\x16\x07AppleDouble")
    (raw / ".DS_Store").write_bytes(b"junk")
    (raw / "notes.txt").write_text("not audio", encoding="utf-8")
    write_audio(test / "song_a.wav", harmonic_tone(6.0, 48000, 330, seed=60), 48000, "PCM_24")
    write_audio(test / "歌曲 B.flac", np.stack([harmonic_tone(5.0, 44100, 392, seed=61)] * 2, axis=1), 44100)
    return {"raw": raw, "test": test, "root": tmp_path}


def _build(corpus: dict[str, Path], name: str, **kwargs: Any) -> ap.DatasetBuildResult:
    return ap.build_dataset(
        AUDIO,
        QC,
        SplitSection(val_count=4, seed=1234),
        input_dir=corpus["raw"],
        out_dir=corpus["root"] / name,
        test_dir=corpus["test"],
        project="pytest",
        **kwargs,
    )


def test_build_dataset_group_by_stem_keeps_reencoded_copies_together(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    test = tmp_path / "test"
    raw.mkdir()
    test.mkdir()
    # Same stems, different containers/encodings: content hashes differ, the recording is one.
    write_audio(raw / "take.wav", utterance(24000, [("v", 4.0)], seed=71), 24000)
    write_audio(raw / "take.flac", utterance(24000, [("v", 4.2)], seed=72), 24000)
    write_audio(raw / "other.wav", utterance(24000, [("v", 4.4)], seed=73), 24000)
    write_audio(test / "song.wav", harmonic_tone(5.0, 44100, 330, seed=74), 44100)
    result = ap.build_dataset(
        AUDIO,
        QC,
        SplitSection(val_count=1, seed=1234),
        input_dir=raw,
        out_dir=tmp_path / "out",
        test_dir=test,
        project="pytest",
        group_by_stem=True,
    )
    report = json.loads((result.out_dir / "qc_report.json").read_text(encoding="utf-8"))
    groups = {entry["source"]: entry["group"] for entry in report["sources"] if entry.get("status") == "ok"}
    assert groups["take.wav"] == groups["take.flac"] == "take"
    assert groups["other.wav"] != "take"


def test_build_dataset_layout_format_and_reports(corpus: dict[str, Path]) -> None:
    result = _build(corpus, "out")
    out = result.out_dir
    assert sorted(p.name for p in out.iterdir()) == [
        "dataset_manifest.json",
        "qc_report.json",
        "test_singing",
        "train",
        "val",
    ]
    files = result.manifest["files"]
    assert result.n_train >= 10 and result.n_val == 4
    for entry in files:
        path = out / entry["path"]
        info = sf.info(path)
        assert (info.samplerate, info.channels, info.subtype, info.format) == (44100, 1, "PCM_16", "WAV")
        assert 2.5 <= info.frames / info.samplerate <= 10.0
        assert sha256_file(path) == entry["sha256"]
        audio, _ = sf.read(path)
        assert ap.peak_dbfs(audio) <= -1.0 + 0.01
        loudness = ap.integrated_loudness(audio, SR)
        assert loudness <= -18.0 + 0.3
    on_disk = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.wav"))
    listed = sorted([f["path"] for f in files] + [t["path"] for t in result.manifest["test_singing"]])
    assert on_disk == listed
    assert len(result.manifest["test_singing"]) == 2
    groups = {split: {f["group"] for f in files if f["split"] == split} for split in ("train", "val")}
    assert groups["train"].isdisjoint(groups["val"])
    report = json.loads((out / "qc_report.json").read_text(encoding="utf-8"))
    by_source = {s["source"]: s for s in report["sources"]}
    assert by_source["bad/clipped.wav"]["reasons"] == ["clipping"]
    assert by_source["bad/noise.wav"]["reasons"] == ["no_f0"]
    # sources are processed in sorted path order: the later duplicate is rejected
    assert by_source["extra/utt_01_copy.wav"]["status"] == "ok"
    assert by_source["spk/utt_01.wav"]["reasons"] == ["duplicate_source"]
    assert by_source["spk/utt_01.wav"]["duplicate_of"] == "extra/utt_01_copy.wav"
    assert by_source["extra/long_take.ogg"]["status"] == "ok"
    assert "spk/._utt_00.wav" not in by_source and "notes.txt" not in by_source
    assert report["summary"]["rejections_by_reason"]["duplicate_source"] == 1
    text = (out / "dataset_manifest.json").read_text(encoding="utf-8") + json.dumps(report)
    assert str(corpus["root"]) not in text, "reports must not contain local absolute paths"
    stats = result.manifest["stats"]["train"]
    assert (
        stats["min_sec"] >= 2.5
        and stats["max_sec"] <= 10.0
        and sum(stats["histogram"].values()) == stats["count"]
    )
    assert result.manifest["format"] == {
        "sample_rate": 44100,
        "channels": 1,
        "subtype": "PCM_16",
        "container": "WAV",
    }


def test_build_dataset_is_deterministic(corpus: dict[str, Path]) -> None:
    first = _build(corpus, "run1")
    second = _build(corpus, "run2")
    assert (first.out_dir / "dataset_manifest.json").read_bytes() == (
        second.out_dir / "dataset_manifest.json"
    ).read_bytes()
    assert (first.out_dir / "qc_report.json").read_bytes() == (second.out_dir / "qc_report.json").read_bytes()
    assert first.manifest["content_sha256"] == second.manifest["content_sha256"]


def test_build_dataset_refuses_existing_output_and_cleans_up_on_failure(corpus: dict[str, Path]) -> None:
    existing = corpus["root"] / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("user data", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _build(corpus, "existing")
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "user data"
    (corpus["test"] / "broken.wav").write_bytes(b"RIFF" + os.urandom(64))
    with pytest.raises(ap.AudioDecodeError):
        _build(corpus, "failed", ffmpeg=str(corpus["root"] / "no-ffmpeg"))
    assert not (corpus["root"] / "failed").exists()
    assert not list(corpus["root"].glob(".failed.partial-*")), "staging directory must be removed"


def test_build_dataset_rejects_training_copies_of_test_songs(corpus: dict[str, Path]) -> None:
    shutil.copy(corpus["test"] / "song_a.wav", corpus["raw"] / "extra" / "leaked_song.wav")
    result = _build(corpus, "out")
    by_source = {s["source"]: s for s in result.qc_report["sources"]}
    assert by_source["extra/leaked_song.wav"]["reasons"] == ["test_set_overlap"]
    assert all(f["source"] != "extra/leaked_song.wav" for f in result.manifest["files"])


def test_build_dataset_detects_decoded_duplicates_across_containers(corpus: dict[str, Path]) -> None:
    # Same samples re-encoded as FLAC: raw bytes differ, decoded fingerprint is identical.
    test_samples, rate = sf.read(corpus["test"] / "song_a.wav", dtype="float32", always_2d=True)
    sf.write(
        corpus["raw"] / "extra" / "song_a_reencoded.flac",
        test_samples,
        rate,
        subtype="PCM_24",
    )
    train_samples, train_rate = sf.read(corpus["raw"] / "spk" / "utt_02.wav", dtype="float32", always_2d=True)
    sf.write(
        corpus["raw"] / "extra" / "utt_02_reencoded.flac",
        train_samples,
        train_rate,
        subtype="PCM_16",
    )
    result = _build(corpus, "decoded-dups")
    by_source = {s["source"]: s for s in result.qc_report["sources"]}
    assert by_source["extra/song_a_reencoded.flac"]["reasons"] == ["test_set_overlap"]
    assert by_source["extra/song_a_reencoded.flac"]["decoded_duplicate_of"] == "test_singing"
    assert by_source["spk/utt_02.wav"]["reasons"] == ["duplicate_source"]
    assert by_source["spk/utt_02.wav"]["decoded_duplicate_of"] == "extra/utt_02_reencoded.flac"
    for source in ("extra/song_a_reencoded.flac", "spk/utt_02.wav"):
        assert all(f["source"] != source for f in result.manifest["files"])


def test_build_dataset_fails_when_configured_test_set_is_empty(corpus: dict[str, Path]) -> None:
    empty = corpus["root"] / "empty-test-set"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=r"test_singing_dir.*no usable singing tracks"):
        ap.build_dataset(
            AUDIO,
            QC,
            SplitSection(val_count=4, seed=1234),
            input_dir=corpus["raw"],
            out_dir=corpus["root"] / "no-test-songs",
            test_dir=empty,
            project="pytest",
        )
    assert not (corpus["root"] / "no-test-songs").exists()
    assert not list(corpus["root"].glob(".no-test-songs.partial-*"))


def test_build_dataset_requires_a_fixed_song_for_each_configured_language(tmp_path: Path) -> None:
    raw, test, output = (tmp_path / name for name in ("raw", "test", "dataset"))
    for root in (raw, test):
        write_audio(root / "zh" / "source.wav", harmonic_tone(4.0, SR, 330), SR)
    with pytest.raises(FileNotFoundError, match="no fixed singing tracks for: en"):
        ap.build_dataset(
            AUDIO,
            QC,
            SplitSection(val_count={"zh": 1, "en": 1}),
            input_dir=raw,
            out_dir=output,
            test_dir=test,
        )
    assert not output.exists()


def test_build_dataset_manifest_records_provenance_and_sample_offsets(corpus: dict[str, Path]) -> None:
    fingerprint = "a1" * 32
    result = _build(corpus, "provenance", config_fingerprint=fingerprint)
    manifest = result.manifest
    provenance = manifest["provenance"]
    assert provenance["config_sha256"] == fingerprint
    assert provenance["code_sha256"] is not None and len(provenance["code_sha256"]) == 64
    assert provenance["lock_sha256"] is not None and len(provenance["lock_sha256"]) == 64
    assert provenance["ffmpeg_version"] == ap.ffmpeg_version(None)
    min_len = math.ceil(AUDIO.min_duration_sec * AUDIO.sampling_rate)
    max_len = math.floor(AUDIO.max_duration_sec * AUDIO.sampling_rate)
    for entry in manifest["files"]:
        assert entry["end_sample"] - entry["start_sample"] == entry["num_samples"]
        assert min_len <= entry["num_samples"] <= max_len
        assert entry["start_sec"] == round(entry["start_sample"] / AUDIO.sampling_rate, 4)
        assert entry["end_sec"] == round(entry["end_sample"] / AUDIO.sampling_rate, 4)
    by_source = {s["source"]: s for s in manifest["sources"]}
    assert len(by_source["spk/utt_00.wav"]["decoded_sha256"]) == 64
    assert by_source["spk/utt_01.wav"]["decoded_sha256"] is None  # raw-byte duplicate, never decoded


def test_discovery_rejects_symlinks_escaping_the_input_root(corpus: dict[str, Path]) -> None:
    outside = corpus["root"] / "outside.wav"
    write_audio(outside, harmonic_tone(3.0, 24000, seed=70), 24000)
    (corpus["raw"] / "spk" / "sneaky.wav").symlink_to(outside)
    with pytest.raises(PathTraversalError):
        ap.discover_audio_files(corpus["raw"], AUDIO.extensions)


def test_safe_stem() -> None:
    assert ap.safe_stem("spk/utt 01 (take#2)") == "spk_utt_01_take_2"
    assert ap.safe_stem("歌曲") == "src"
    assert ap.safe_stem("Café") == "Cafe"
    assert len(ap.safe_stem("x" * 200)) == 40
