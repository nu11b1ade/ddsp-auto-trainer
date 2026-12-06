"""Four-dimensional singing evaluation for fixed test-set checkpoints.

The evaluation deliberately answers "which checkpoint sounds better?", not "which
checkpoint has lower training loss?". Four dimensions are measured on every
fixed test song for every trained checkpoint:

* **timbre** — WavLM speaker-embedding cosine similarity against a held-out
  target-voice reference set (speech-trained model: auxiliary evidence only);
* **pitch** — F0 RMSE/MAE in cents, accuracy at 25/50 cents (reference-voiced
  frames predicted unvoiced count as errors), voiced/unvoiced F1 and octave jumps;
* **high-note stability** — metrics restricted to reference frames at or above
  ``high_note_hz`` (explicit N/A when a song has no such frames), including the
  standard deviation of relative ΔF0 errors so natural vibrato is not punished;
* **naturalness** — HNR, spectral convergence/flux, pre/post clipping, LUFS,
  true peak and silence leakage.

Scores use frozen, explicit weights from the project config. Training loss is
never an input to the ranking. All reports are offline and self-contained:
``metrics.json``, ``metrics.csv``, ``checkpoint_comparison.md``,
``comparison.html`` (loudness-matched previews + blind A/B toggle) and
``human_eval_rubric.csv``.
"""

from __future__ import annotations

import csv
import hashlib
import html
import itertools
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import librosa
import numpy as np
import parselmouth
import soundfile as sf
from scipy.signal import resample_poly

from ddsp_auto_trainer import audio_pipeline
from ddsp_auto_trainer.config import DEFAULT_DIMENSION_WEIGHTS, DEFAULT_METRIC_WEIGHTS
from ddsp_auto_trainer.security import dump_json_safely, load_json_strict

log = logging.getLogger(__name__)

PITCH_TIME_STEP = 0.01
DROPOUT_PENALTY_CENTS = 1200.0
OCTAVE_TOLERANCE_CENTS = 150.0
STFT_N_FFT = 2048
STFT_HOP = 512
CLIP_LEVEL = 0.999
SILENCE_RMS_DBFS = -50.0
MIN_SPECTRAL_FRAMES = 2

#: Exact Hugging Face commit for microsoft/wavlm-base-plus-sv (pinned, never floating).
WAVLM_REVISION = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
TIMBRE_WINDOW_SEC = 3.0

DIMENSIONS = ("timbre", "pitch", "high_note", "naturalness")

STEP_DIR_RE = re.compile(r"^step_(\d+)$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")

METRIC_UNITS: dict[str, str] = {
    "timbre_cosine_similarity": "cosine",
    "f0_rmse_cents": "cents",
    "f0_mae_cents": "cents",
    "pitch_acc_25c": "ratio",
    "pitch_acc_50c": "ratio",
    "vuv_f1": "ratio",
    "octave_error_rate": "ratio",
    "high_f0_rmse_cents": "cents",
    "high_delta_f0_err_std_cents": "cents",
    "high_voicing_retention": "ratio",
    "high_hnr_db": "dB",
    "high_spectral_flatness": "ratio",
    "hnr_db": "dB",
    "spectral_convergence": "ratio",
    "spectral_flux_diff": "ratio",
    "pre_clip_ratio": "ratio",
    "post_clip_ratio": "ratio",
    "lufs": "LUFS",
    "true_peak_dbtp": "dBTP",
    "silence_leakage_db": "dB",
}
DIAGNOSTIC_UNITS: dict[str, str] = {
    "dropout_rate": "ratio",
    "octave_error_rate": "ratio",
    "effective_high_note_hz": "Hz",
    "high_note_frames": "frames",
    "high_note_voiced_frames": "frames",
    "ref_voiced_frames": "frames",
    "duration_sec": "s",
}
ALL_METRICS = tuple(METRIC_UNITS)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricRule:
    dimension: str
    direction: str  # "higher" | "lower" | "target" | "peak"
    low: float
    high: float


METRIC_RULES: dict[str, MetricRule] = {
    # Timbre: cosine similarity of L2-normalised speaker embeddings.
    "timbre_cosine_similarity": MetricRule("timbre", "higher", 0.40, 0.95),
    # Pitch: dropouts already carry a 1200-cent penalty in the raw metrics.
    "f0_rmse_cents": MetricRule("pitch", "lower", 0.0, 600.0),
    "f0_mae_cents": MetricRule("pitch", "lower", 0.0, 600.0),
    "pitch_acc_25c": MetricRule("pitch", "higher", 0.0, 1.0),
    "pitch_acc_50c": MetricRule("pitch", "higher", 0.0, 1.0),
    "vuv_f1": MetricRule("pitch", "higher", 0.0, 1.0),
    "octave_error_rate": MetricRule("pitch", "lower", 0.0, 0.20),
    # High note: strict reference-F0 mask; N/A is excluded, never scored as zero.
    "high_f0_rmse_cents": MetricRule("high_note", "lower", 0.0, 400.0),
    "high_delta_f0_err_std_cents": MetricRule("high_note", "lower", 0.0, 300.0),
    "high_voicing_retention": MetricRule("high_note", "higher", 0.0, 1.0),
    "high_hnr_db": MetricRule("high_note", "higher", 0.0, 25.0),
    "high_spectral_flatness": MetricRule("high_note", "lower", 0.0, 0.20),
    # Naturalness / basic audio quality.
    "hnr_db": MetricRule("naturalness", "higher", 0.0, 25.0),
    "spectral_convergence": MetricRule("naturalness", "lower", 0.0, 1.0),
    "spectral_flux_diff": MetricRule("naturalness", "lower", 0.0, 1.0),
    "pre_clip_ratio": MetricRule("naturalness", "lower", 0.0, 0.01),
    "post_clip_ratio": MetricRule("naturalness", "lower", 0.0, 0.01),
    # Target loudness for previews/report; score penalises deviation.
    "lufs": MetricRule("naturalness", "target", -18.0, 10.0),
    "true_peak_dbtp": MetricRule("naturalness", "peak", -1.0, 6.0),
    "silence_leakage_db": MetricRule("naturalness", "lower", -60.0, -6.0),
}


class EvaluationError(RuntimeError):
    """Evaluation inputs or weights are invalid; no report should be trusted."""


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def metric_score(metric: str, value: Any) -> float | None:
    """Map a raw metric to ``[0, 1]`` (higher is better); ``None`` when unavailable."""
    if value is None or not _finite(value):
        return None
    rule = METRIC_RULES.get(metric)
    if rule is None:
        raise EvaluationError(f"no scoring rule for metric {metric!r}")
    number = float(value)
    if rule.direction == "higher":
        span = rule.high - rule.low
        return _clamp01((number - rule.low) / span) if span > 0 else None
    if rule.direction == "lower":
        span = rule.high - rule.low
        return _clamp01((rule.high - number) / span) if span > 0 else None
    if rule.direction == "target":
        return _clamp01(1.0 - abs(number - rule.low) / rule.high)
    if rule.direction == "peak":
        if number <= rule.low:
            return 1.0
        span = rule.high - rule.low
        return _clamp01(1.0 - (number - rule.low) / span) if span > 0 else None
    raise EvaluationError(f"unknown scoring direction {rule.direction!r}")


def validate_weights(
    dimension_weights: Mapping[str, float], metric_weights: Mapping[str, Mapping[str, float]]
) -> None:
    """Fail closed on missing/unknown metrics or weights that do not sum to one."""

    def check_group(group: Mapping[str, float], what: str) -> None:
        if not group:
            raise EvaluationError(f"{what} must not be empty")
        total = 0.0
        for key, value in group.items():
            if not _finite(value) or float(value) < 0:
                raise EvaluationError(f"{what}[{key!r}] must be a non-negative number")
            total += float(value)
        if abs(total - 1.0) > 1e-5:
            raise EvaluationError(f"{what} must sum to 1.0 (got {total:.6f})")

    if set(dimension_weights) != set(DIMENSIONS):
        raise EvaluationError(f"dimension_weights must use exactly {list(DIMENSIONS)}")
    check_group(dimension_weights, "dimension_weights")
    if set(metric_weights) != set(DIMENSIONS):
        raise EvaluationError(f"metric_weights must use exactly {list(DIMENSIONS)}")
    for dimension in DIMENSIONS:
        expected = {name for name, rule in METRIC_RULES.items() if rule.dimension == dimension}
        if set(metric_weights[dimension]) != expected:
            raise EvaluationError(f"metric_weights.{dimension} must use exactly {sorted(expected)}")
        check_group(metric_weights[dimension], f"metric_weights.{dimension}")


def score_dimensions(
    aggregate: Mapping[str, Any],
    *,
    dimension_weights: Mapping[str, float],
    metric_weights: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Composite score per dimension and overall, renormalised over available metrics."""
    scores: dict[str, Any] = {}
    for dimension in DIMENSIONS:
        used = 0.0
        total = 0.0
        contributions: dict[str, float] = {}
        for metric, weight in metric_weights[dimension].items():
            score = metric_score(metric, aggregate.get(metric))
            if score is None:
                continue
            used += float(weight)
            total += float(weight) * score
            contributions[metric] = score
        scores[dimension] = {
            "score": None if used <= 0 else total / used,
            "available_weight": used,
            "metrics": contributions,
        }
    weighted = 0.0
    used_weight = 0.0
    for dimension in DIMENSIONS:
        value = scores[dimension]["score"]
        if value is None:
            continue
        weight = float(dimension_weights[dimension])
        weighted += weight * value
        used_weight += weight
    scores["overall"] = {
        "score": None if used_weight <= 0 else weighted / used_weight,
        "available_weight": used_weight,
    }
    return scores


# ---------------------------------------------------------------------------
# DSP metrics
# ---------------------------------------------------------------------------


def extract_f0_with_times(
    audio: np.ndarray,
    sample_rate: int,
    *,
    f0_min: float,
    f0_max: float,
    time_step: float = PITCH_TIME_STEP,
) -> tuple[np.ndarray, np.ndarray]:
    """Praat F0 (0 = unvoiced) plus the actual center timestamp of every pitch frame."""
    data = np.asarray(audio, dtype=np.float64).reshape(-1)
    if data.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    sound = parselmouth.Sound(data, sampling_frequency=sample_rate)
    pitch = sound.to_pitch_ac(
        time_step=time_step,
        pitch_floor=float(f0_min),
        pitch_ceiling=float(f0_max),
        voicing_threshold=0.6,
    )
    frequencies = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    times = np.asarray(pitch.xs(), dtype=np.float64)
    if times.size != frequencies.size:
        raise EvaluationError("Praat returned inconsistent F0 frame timestamps")
    return frequencies, times


def extract_f0(
    audio: np.ndarray,
    sample_rate: int,
    *,
    f0_min: float,
    f0_max: float,
    time_step: float = PITCH_TIME_STEP,
) -> np.ndarray:
    """Praat autocorrelation F0 in Hz (0 = unvoiced), one value per ``time_step``."""
    frequencies, _times = extract_f0_with_times(
        audio,
        sample_rate,
        f0_min=f0_min,
        f0_max=f0_max,
        time_step=time_step,
    )
    return frequencies


def extract_hnr(
    audio: np.ndarray,
    sample_rate: int,
    *,
    f0_min: float,
    time_step: float = PITCH_TIME_STEP,
) -> np.ndarray:
    """Praat harmonic-to-noise ratio (dB) aligned to the F0 frame grid."""
    data = np.asarray(audio, dtype=np.float64).reshape(-1)
    if data.size == 0:
        return np.zeros(0, dtype=np.float64)
    sound = parselmouth.Sound(data, sampling_frequency=sample_rate)
    harmonicity = sound.to_harmonicity(time_step=time_step, minimum_pitch=float(f0_min))
    return np.asarray(harmonicity.values, dtype=np.float64).reshape(-1)


def _error_cents(reference_hz: np.ndarray, prediction_hz: np.ndarray) -> np.ndarray:
    return 1200.0 * np.log2(prediction_hz / reference_hz)


def _vuv_f1(reference_voiced: np.ndarray, predicted_voiced: np.ndarray) -> float | None:
    if reference_voiced.size == 0:
        return None
    true_positive = int(np.count_nonzero(reference_voiced & predicted_voiced))
    false_positive = int(np.count_nonzero(~reference_voiced & predicted_voiced))
    false_negative = int(np.count_nonzero(reference_voiced & ~predicted_voiced))
    denominator = 2 * true_positive + false_positive + false_negative
    return 1.0 if denominator == 0 else 2.0 * true_positive / denominator


def _high_note_threshold(
    reference_f0: np.ndarray,
    *,
    high_note_hz: float,
    min_frames: int,
) -> tuple[float | None, str]:
    voiced = reference_f0[reference_f0 > 0]
    if voiced.size == 0:
        return None, "no_voiced_frames"
    count = int(np.count_nonzero(voiced >= high_note_hz))
    if count >= min_frames:
        return float(high_note_hz), "ok"
    # Strict N/A: never lower the threshold to manufacture a score from percentile frames.
    return None, "insufficient_high_frames"


def _align_pitch(
    reference_f0: np.ndarray, prediction_f0: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align to the reference grid without truncating a short prediction's missing tail.

    Missing prediction frames stay zero (= unvoiced) so they are counted as dropouts and
    penalised in the error metrics; a half-length prediction cannot score 100% on the
    frames it never produced.
    """
    reference = np.asarray(reference_f0, dtype=np.float64)
    truncated = np.asarray(prediction_f0[: reference.size], dtype=np.float64)
    prediction = np.zeros(reference.size, dtype=np.float64)
    prediction[: truncated.size] = truncated
    reference_voiced = reference > 0
    prediction_voiced = prediction > 0
    return reference, prediction, reference_voiced, prediction_voiced


def pitch_metrics(
    reference_f0: np.ndarray,
    prediction_f0: np.ndarray,
    *,
    high_note_hz: float = 440.0,
    min_high_note_frames: int = 20,
) -> dict[str, Any]:
    """Pitch accuracy + high-note stability on one aligned pair of F0 tracks."""
    reference, prediction, reference_voiced, prediction_voiced = _align_pitch(reference_f0, prediction_f0)
    frames = reference.size
    result: dict[str, Any] = {
        "ref_voiced_frames": int(np.count_nonzero(reference_voiced)),
        "ref_total_frames": int(frames),
        "dropout_rate": None,
        "f0_rmse_cents": None,
        "f0_mae_cents": None,
        "pitch_acc_25c": None,
        "pitch_acc_50c": None,
        "vuv_f1": None,
        "octave_error_rate": None,
        "high_note_status": "no_voiced_frames",
        "effective_high_note_hz": None,
        "high_note_frames": 0,
        "high_note_voiced_frames": 0,
        "high_f0_rmse_cents": None,
        "high_delta_f0_err_std_cents": None,
        "high_voicing_retention": None,
    }
    if frames == 0 or not reference_voiced.any():
        return result

    joined = reference_voiced & prediction_voiced
    voiced_indices = np.flatnonzero(reference_voiced)
    joined_in_voiced = prediction_voiced[voiced_indices]
    errors = np.full(voiced_indices.size, DROPOUT_PENALTY_CENTS)
    errors[joined_in_voiced] = np.abs(_error_cents(reference[joined], prediction[joined]))
    result["dropout_rate"] = float(np.mean(~prediction_voiced[reference_voiced]))
    result["f0_rmse_cents"] = float(np.sqrt(np.mean(errors**2)))
    result["f0_mae_cents"] = float(np.mean(errors))
    result["pitch_acc_25c"] = float(np.mean(errors <= 25.0))
    result["pitch_acc_50c"] = float(np.mean(errors <= 50.0))
    result["vuv_f1"] = _vuv_f1(reference_voiced, prediction_voiced)
    signed = _error_cents(reference[joined], prediction[joined])
    octave = np.zeros(voiced_indices.size, dtype=bool)
    if signed.size:
        octave[joined_in_voiced] = (
            np.minimum(np.abs(signed - 1200.0), np.abs(signed + 1200.0)) <= OCTAVE_TOLERANCE_CENTS
        )
    result["octave_error_rate"] = float(np.mean(octave))

    threshold, status = _high_note_threshold(
        reference, high_note_hz=high_note_hz, min_frames=min_high_note_frames
    )
    result["high_note_status"] = status
    if threshold is None:
        return result
    high = reference_voiced & (reference >= threshold)
    high_frames = int(np.count_nonzero(high))
    result["effective_high_note_hz"] = float(threshold)
    result["high_note_frames"] = high_frames
    if high_frames == 0:
        return result
    high_joined = high & prediction_voiced
    result["high_note_voiced_frames"] = int(np.count_nonzero(high_joined))
    high_errors = np.full(high_frames, DROPOUT_PENALTY_CENTS)
    high_errors[high_joined[high]] = np.abs(_error_cents(reference[high_joined], prediction[high_joined]))
    result["high_f0_rmse_cents"] = float(np.sqrt(np.mean(high_errors**2)))
    result["high_voicing_retention"] = float(np.mean(prediction_voiced[high]))

    # Relative ΔF0 error: std(log-ratio deltas) in cents on consecutive high frames.
    deltas_ref: list[float] = []
    deltas_pred: list[float] = []
    indices = np.flatnonzero(high)
    for left, right in itertools.pairwise(indices):
        if right != left + 1:
            continue  # only adjacent high-note frames define a meaningful ΔF0
        if not (prediction_voiced[left] and prediction_voiced[right]):
            continue
        if reference[left] <= 0 or reference[right] <= 0:
            continue
        deltas_ref.append(1200.0 * math.log2(float(reference[right] / reference[left])))
        deltas_pred.append(1200.0 * math.log2(float(prediction[right] / prediction[left])))
    if len(deltas_ref) >= MIN_SPECTRAL_FRAMES:
        error_std = float(np.std(np.asarray(deltas_pred) - np.asarray(deltas_ref)))
        result["high_delta_f0_err_std_cents"] = error_std
        result["high_delta_f0_ref_std_cents"] = float(np.std(deltas_ref))
        result["high_delta_f0_pred_std_cents"] = float(np.std(deltas_pred))
    return result


def _stft_magnitude(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32).reshape(-1)
    if data.size < STFT_N_FFT:
        data = np.pad(data, (0, STFT_N_FFT - data.size))
    return np.abs(
        librosa.stft(
            data,
            n_fft=STFT_N_FFT,
            hop_length=STFT_HOP,
            win_length=STFT_N_FFT,
            center=True,
        )
    )


def spectral_flatness_db(magnitude: np.ndarray) -> np.ndarray:
    """Per-frame spectral flatness (0 = tonal, 1 = noise), mean over frequency."""
    power = np.asarray(magnitude, dtype=np.float64) ** 2 + 1e-12
    geometric = np.exp(np.mean(np.log(power), axis=0))
    arithmetic = np.mean(power, axis=0)
    return np.clip(geometric / (arithmetic + 1e-12), 0.0, 1.0)


def _frame_times_to_pitch_indices(
    n_stft_frames: int,
    sample_rate: int,
    n_pitch_frames: int,
    pitch_times: np.ndarray | None = None,
) -> np.ndarray:
    times = np.arange(n_stft_frames, dtype=np.float64) * STFT_HOP / sample_rate
    if pitch_times is not None and pitch_times.size == n_pitch_frames and n_pitch_frames:
        # Nearest real Praat centre time instead of assuming frames start exactly at t=0.
        indices = np.searchsorted(pitch_times, times)
        indices = np.clip(indices, 1, max(1, n_pitch_frames - 1))
        left = pitch_times[indices - 1]
        right = pitch_times[np.minimum(indices, n_pitch_frames - 1)]
        choose_left = np.abs(times - left) <= np.abs(right - times)
        indices = np.where(choose_left, indices - 1, np.minimum(indices, n_pitch_frames - 1))
    else:
        indices = np.rint(times / PITCH_TIME_STEP).astype(int)
    return np.clip(indices, 0, max(0, n_pitch_frames - 1))


def _frame_rms_db(
    audio: np.ndarray, sample_rate: int, n_frames: int, time_step: float = PITCH_TIME_STEP
) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float64).reshape(-1)
    hop = max(1, round(sample_rate * time_step))
    values = np.empty(n_frames, dtype=np.float64)
    for index in range(n_frames):
        segment = data[index * hop : index * hop + hop]
        rms = float(np.sqrt(np.mean(segment**2))) if segment.size else 0.0
        values[index] = 20.0 * math.log10(rms) if rms > 0 else -240.0
    return values


def _mean_finite(values: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    data = np.asarray(values, dtype=np.float64).reshape(-1)
    if mask is not None:
        length = min(data.size, mask.size)
        data = data[:length]
        mask = mask[:length]
        data = data[mask & np.isfinite(data)]
    else:
        data = data[np.isfinite(data)]
    return float(np.mean(data)) if data.size else None


def high_note_spectral_flatness(
    prediction_audio: np.ndarray,
    sample_rate: int,
    reference_f0: np.ndarray,
    *,
    threshold: float,
    pitch_times: np.ndarray | None = None,
) -> float | None:
    if reference_f0.size == 0:
        return None
    magnitude = _stft_magnitude(prediction_audio, sample_rate)
    if magnitude.shape[1] == 0:
        return None
    flatness = spectral_flatness_db(magnitude)
    indices = _frame_times_to_pitch_indices(
        flatness.size, sample_rate, reference_f0.size, pitch_times=pitch_times
    )
    high = reference_f0[indices] >= threshold
    return _mean_finite(flatness, high)


def naturalness_metrics(
    reference_audio: np.ndarray,
    prediction_audio: np.ndarray,
    sample_rate: int,
    reference_f0: np.ndarray,
    prediction_hnr: np.ndarray,
    *,
    reference_pitch_times: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full-song naturalness/quality metrics (no high-note mask)."""
    reference = np.asarray(reference_audio, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction_audio, dtype=np.float64).reshape(-1)
    result: dict[str, Any] = {
        "hnr_db": None,
        "spectral_convergence": None,
        "spectral_flux_diff": None,
        "pre_clip_ratio": float(np.mean(np.abs(prediction) >= CLIP_LEVEL)) if prediction.size else None,
        "post_clip_ratio": None,
        "lufs": None,
        "true_peak_dbtp": None,
        "silence_leakage_db": None,
    }
    if reference.size == 0 or prediction.size == 0:
        return result

    # HNR on reference-voiced frames (aligned pitch frame grid).
    length = min(reference_f0.size, prediction_hnr.size)
    voiced = reference_f0[:length] > 0
    result["hnr_db"] = _mean_finite(prediction_hnr[:length], voiced)

    ref_mag = _stft_magnitude(reference, sample_rate)
    pred_mag = _stft_magnitude(prediction, sample_rate)
    frames = min(ref_mag.shape[1], pred_mag.shape[1])
    if frames >= MIN_SPECTRAL_FRAMES:
        ref_mag = ref_mag[:, :frames]
        pred_mag = pred_mag[:, :frames]
        denominator = float(np.linalg.norm(ref_mag)) + 1e-12
        result["spectral_convergence"] = float(np.linalg.norm(ref_mag - pred_mag) / denominator)
        flux_ref = np.linalg.norm(np.diff(ref_mag, axis=1), axis=0)
        flux_pred = np.linalg.norm(np.diff(pred_mag, axis=1), axis=0)
        baseline = float(np.mean(flux_ref)) + 1e-12
        result["spectral_flux_diff"] = float(np.mean(np.abs(flux_pred - flux_ref)) / baseline)

    lufs = audio_pipeline.integrated_loudness(prediction, sample_rate)
    result["lufs"] = float(lufs) if math.isfinite(lufs) else None
    oversampled = resample_poly(prediction, 4, 1)
    true_peak = audio_pipeline.peak_dbfs(oversampled)
    result["true_peak_dbtp"] = float(true_peak) if math.isfinite(true_peak) else None

    # Silence leakage: predicted level in reference-silent frames relative to voiced frames.
    n_frames = min(reference_f0.size, prediction_hnr.size)
    if n_frames > 1:
        ref_rms = _frame_rms_db(reference, sample_rate, n_frames)
        pred_rms = _frame_rms_db(prediction, sample_rate, n_frames)
        silent = (reference_f0[:n_frames] <= 0) & (ref_rms < SILENCE_RMS_DBFS)
        voiced_mask = reference_f0[:n_frames] > 0
        if silent.any() and voiced_mask.any():
            result["silence_leakage_db"] = float(np.mean(pred_rms[silent]) - np.mean(pred_rms[voiced_mask]))
            result["silence_frames"] = int(np.count_nonzero(silent))
    return result


# ---------------------------------------------------------------------------
# Timbre embedding
# ---------------------------------------------------------------------------


@runtime_checkable
class SpeakerEmbedder(Protocol):
    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray: ...


class WavLMSpeakerEmbedder:
    """Pinned ``microsoft/wavlm-base-plus-sv`` x-vector embedder (lazy heavy imports)."""

    def __init__(self, model_name: str, *, device: str | None = None) -> None:
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoFeatureExtractor.from_pretrained(model_name, revision=WAVLM_REVISION)
        self.model = (
            WavLMForXVector.from_pretrained(model_name, revision=WAVLM_REVISION).to(self.device).eval()
        )

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        import torch

        data = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sample_rate != 16000 and data.size:
            data = librosa.resample(data, orig_sr=sample_rate, target_sr=16000)
        inputs = self.processor(data, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            embeddings = self.model(**inputs).embeddings
        vector = embeddings.squeeze(0).detach().float().cpu().numpy()
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 0 else vector


def _fixed_voiced_window(
    audio: np.ndarray,
    sample_rate: int,
    *,
    f0_min: float,
    f0_max: float,
    window_sec: float = TIMBRE_WINDOW_SEC,
) -> np.ndarray:
    """Deterministically crop the first sufficiently long voiced window for timbre embedding.

    Using the same fixed duration and selection rule for every take makes speaker-embedding
    cosine similarities comparable instead of depending on clip length or silence.
    """
    data = np.asarray(audio, dtype=np.float64).reshape(-1)
    window = max(1, round(window_sec * sample_rate))
    if data.size <= window:
        return data
    f0 = extract_f0(data, sample_rate, f0_min=f0_min, f0_max=f0_max)
    frame = max(1, round(PITCH_TIME_STEP * sample_rate))
    voiced = f0 > 0
    run = 0
    for index, is_voiced in enumerate(voiced):
        run = run + 1 if is_voiced else 0
        if run * frame >= window:
            end = min(data.size, (index + 1) * frame)
            start = max(0, end - window)
            return data[start:end]
    return data[:window]


def _normalise_vector(vector: np.ndarray) -> np.ndarray:
    data = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(data))
    return data / norm if norm > 0 else data


def _mean_embedding(vectors: Sequence[np.ndarray]) -> np.ndarray | None:
    normalised = [_normalise_vector(vector) for vector in vectors if vector.size]
    if not normalised:
        return None
    return _normalise_vector(np.mean(np.stack(normalised, axis=0), axis=0))


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float | None:
    a = _normalise_vector(first)
    b = _normalise_vector(second)
    if a.size == 0 or a.size != b.size:
        return None
    value = float(np.dot(a, b))
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------------------
# Checkpoint discovery / audio
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointAudio:
    name: str
    step: int
    directory: Path


def discover_checkpoint_audio(infer_output_dir: str | Path) -> list[CheckpointAudio]:
    """Find trained ``step_<global_step>/`` directories from the infer runner."""
    root = Path(infer_output_dir)
    if not root.is_dir():
        raise EvaluationError(f"inference output directory does not exist: {root}")
    found: list[CheckpointAudio] = []
    for child in sorted(root.iterdir()):
        match = STEP_DIR_RE.match(child.name)
        if match is None or not child.is_dir():
            continue
        step = int(match.group(1))
        if step > 0:
            found.append(CheckpointAudio(name=child.name, step=step, directory=child))
    if not found:
        raise EvaluationError(f"no trained step_<n> checkpoint directories under {root}")
    steps = [item.step for item in found]
    if len(steps) != len(set(steps)):
        raise EvaluationError("duplicate checkpoint steps in inference output")
    return sorted(found, key=lambda item: item.step)


def _load_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    try:
        audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    except Exception as exc:
        raise EvaluationError(f"cannot read audio {Path(path).name!r}: {type(exc).__name__}") from exc
    data = np.asarray(audio, dtype=np.float64).reshape(-1)
    if data.size == 0 or not np.all(np.isfinite(data)):
        raise EvaluationError(f"audio {Path(path).name!r} is empty or non-finite")
    return data


def _synthesis_sidecar(path: str | Path) -> dict[str, Any]:
    """Read the inference metrics sidecar written next to a synthesized wav."""
    sidecar = Path(path).with_suffix(".json")
    if not sidecar.is_file():
        return {}
    try:
        payload = load_json_strict(sidecar, max_bytes=1 << 20)
    except Exception as exc:  # unreadable sidecar must not hide the audio itself
        log.warning("cannot read synthesis metrics sidecar %s: %s", sidecar.name, exc)
        return {}
    return payload if isinstance(payload, dict) else {}


def _sidecar_pre_clip(payload: Mapping[str, Any]) -> float | None:
    value = payload.get("pre_gain_clip_ratio")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        return None
    return number


def _reference_song_files(reference_songs: Mapping[str, Path], directory: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for key in reference_songs:
        candidate = directory / f"{key}.wav"
        if candidate.is_file():
            found[key] = candidate
    return found


def _evaluate_song(
    *,
    song: str,
    reference_audio: np.ndarray,
    prediction_audio: np.ndarray,
    sample_rate: int,
    reference_f0: np.ndarray,
    target_embedding: np.ndarray | None,
    embedder: SpeakerEmbedder | None,
    f0_min: float,
    f0_max: float,
    high_note_hz: float,
    min_high_note_frames: int,
    key_shift: int,
    reference_pitch_times: np.ndarray | None = None,
) -> dict[str, Any]:
    prediction_f0 = extract_f0(prediction_audio, sample_rate, f0_min=f0_min, f0_max=f0_max)
    prediction_hnr = extract_hnr(prediction_audio, sample_rate, f0_min=f0_min)
    shifted_reference = reference_f0 * (2.0 ** (key_shift / 12.0))
    metrics = pitch_metrics(
        shifted_reference,
        prediction_f0,
        high_note_hz=high_note_hz,
        min_high_note_frames=min_high_note_frames,
    )
    threshold = metrics.get("effective_high_note_hz")
    metrics["high_hnr_db"] = None
    metrics["high_spectral_flatness"] = None
    if threshold is not None:
        length = min(shifted_reference.size, prediction_hnr.size)
        high_mask = (shifted_reference[:length] > 0) & (shifted_reference[:length] >= threshold)
        metrics["high_hnr_db"] = _mean_finite(prediction_hnr[:length], high_mask)
        metrics["high_spectral_flatness"] = high_note_spectral_flatness(
            prediction_audio,
            sample_rate,
            shifted_reference,
            threshold=float(threshold),
            pitch_times=reference_pitch_times,
        )
    naturalness = naturalness_metrics(
        reference_audio,
        prediction_audio,
        sample_rate,
        shifted_reference,
        prediction_hnr,
        reference_pitch_times=reference_pitch_times,
    )
    metrics.update(naturalness)
    metrics["duration_sec"] = float(prediction_audio.size / sample_rate)
    metrics["timbre_cosine_similarity"] = None
    if target_embedding is not None and embedder is not None:
        window = _fixed_voiced_window(prediction_audio, sample_rate, f0_min=f0_min, f0_max=f0_max)
        embedding = embedder.embed(window, sample_rate)
        metrics["timbre_cosine_similarity"] = cosine_similarity(embedding, target_embedding)
    metrics["song"] = song
    return metrics


def _aggregate_songs(songs: Mapping[str, Mapping[str, Any]], metrics: Sequence[str]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for metric in metrics:
        values = [float(row[metric]) for row in songs.values() if _finite(row.get(metric))]
        aggregate[metric] = float(np.mean(values)) if values else None
    for diagnostic in ("dropout_rate", "effective_high_note_hz", "high_note_frames"):
        values = [float(row[diagnostic]) for row in songs.values() if _finite(row.get(diagnostic))]
        aggregate[diagnostic] = float(np.mean(values)) if values else None
    available = sum(1 for row in songs.values() if row.get("high_note_status") in {"ok"})
    aggregate["high_note_available_songs"] = available
    aggregate["high_note_total_songs"] = len(songs)
    return aggregate


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _fmt(value: Any, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}" if _finite(value) else "N/A"


def _safe_name(value: str) -> str:
    if SAFE_NAME_RE.match(value):
        return value
    return "value_" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]


def _blind_order(song: str, names: Sequence[str]) -> list[str]:
    ranked = sorted(
        names,
        key=lambda name: hashlib.sha256(f"{song}\x1f{name}".encode()).hexdigest(),
    )
    return ranked


def _blind_label(index: int) -> str:
    label = ""
    number = index
    while True:
        label = chr(ord("A") + number % 26) + label
        number //= 26
        if number == 0:
            return label


def _preview_metrics(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    lufs = audio_pipeline.integrated_loudness(audio, sample_rate) if audio.size else float("nan")
    oversampled = resample_poly(audio, 4, 1) if audio.size else np.zeros(0)
    true_peak = audio_pipeline.peak_dbfs(oversampled) if oversampled.size else float("nan")
    return {
        "clip_ratio": float(np.mean(np.abs(audio) >= CLIP_LEVEL)) if audio.size else None,
        "lufs": float(lufs) if math.isfinite(lufs) else None,
        "true_peak_dbtp": float(true_peak) if math.isfinite(true_peak) else None,
    }


def _write_preview(
    source: str | Path,
    destination: Path,
    *,
    sample_rate: int,
    target_lufs: float,
    peak_dbfs: float,
    pre_clip_ratio: float | None = None,
) -> dict[str, Any]:
    audio = _load_audio(source, sample_rate)
    result = audio_pipeline.loudness_normalize(
        audio, sample_rate, target_lufs=target_lufs, peak_ceiling_dbfs=peak_dbfs
    )
    preview = result.audio if result is not None else audio
    peak = float(np.max(np.abs(preview))) if preview.size else 0.0
    ceiling = 10.0 ** (peak_dbfs / 20.0)
    attenuated = bool(peak > ceiling and peak > 0)
    if attenuated:
        preview = preview * (ceiling / peak)
    if pre_clip_ratio is not None:
        source_pre_clip = float(pre_clip_ratio)
        pre_clip_source = "raw_synthesis_sidecar"
    else:
        source_pre_clip = float(np.mean(np.abs(audio) >= CLIP_LEVEL)) if audio.size else None
        pre_clip_source = "written_audio"
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        destination,
        audio_pipeline.to_pcm16(preview),
        sample_rate,
        subtype="PCM_16",
        format="WAV",
    )
    # post_clip_ratio is measured on the actually written PCM_16 preview, not the in-memory array.
    written = _load_audio(destination, sample_rate)
    metrics = {
        "source_pre_clip_ratio": source_pre_clip,
        "pre_clip_source": pre_clip_source,
        "peak_limited": attenuated,
        **{f"source_{key}": value for key, value in _preview_metrics(audio, sample_rate).items()},
        **{f"preview_{key}": value for key, value in _preview_metrics(written, sample_rate).items()},
    }
    return metrics


def write_metrics_csv(path: Path, checkpoints: Mapping[str, Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["checkpoint", "step", "song", "metric", "value", "unit"])
        for name, payload in checkpoints.items():
            step = payload["step"]
            aggregate = payload["aggregate"]
            for metric in list(ALL_METRICS) + sorted(DIAGNOSTIC_UNITS):
                if metric in aggregate:
                    writer.writerow(
                        [
                            name,
                            step,
                            "__aggregate__",
                            metric,
                            "" if aggregate[metric] is None else f"{aggregate[metric]:.6f}",
                            METRIC_UNITS.get(metric, DIAGNOSTIC_UNITS.get(metric, "ratio")),
                        ]
                    )
            for song, row in payload["songs"].items():
                for metric in list(ALL_METRICS) + sorted(DIAGNOSTIC_UNITS):
                    if metric in row:
                        writer.writerow(
                            [
                                name,
                                step,
                                song,
                                metric,
                                "" if row[metric] is None else f"{row[metric]:.6f}",
                                METRIC_UNITS.get(metric, DIAGNOSTIC_UNITS.get(metric, "ratio")),
                            ]
                        )


def write_comparison_markdown(
    path: Path,
    *,
    project: str,
    checkpoints: Mapping[str, Mapping[str, Any]],
    notes: Sequence[str],
) -> None:
    names = sorted(checkpoints, key=lambda name: checkpoints[name]["step"])
    lines = [
        f"# Checkpoint comparison — {project}",
        "",
        "> Ranking uses a composite of timbre, pitch, high-note stability and naturalness. "
        "Training loss is **not** used as a ranking signal.",
        "",
        "| Rank | Checkpoint | Step | Timbre | Pitch | High-note | Naturalness | Overall |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        payload = checkpoints[name]
        scores = payload["scores"]
        row_template = "| {rank} | {name} | {step} | {timbre} | {pitch} | {high} | {natural} | {overall} |"
        lines.append(
            row_template.format(
                rank=payload.get("rank", "—"),
                name=name,
                step=payload["step"],
                timbre=_fmt(scores["timbre"]["score"]),
                pitch=_fmt(scores["pitch"]["score"]),
                high=_fmt(scores["high_note"]["score"]),
                natural=_fmt(scores["naturalness"]["score"]),
                overall=_fmt(scores["overall"]["score"]),
            )
        )
    lines += ["", "## Aggregate metrics", ""]
    metric_names = [
        "f0_rmse_cents",
        "f0_mae_cents",
        "pitch_acc_25c",
        "pitch_acc_50c",
        "vuv_f1",
        "octave_error_rate",
        "high_f0_rmse_cents",
        "high_delta_f0_err_std_cents",
        "high_voicing_retention",
        "high_hnr_db",
        "high_spectral_flatness",
        "hnr_db",
        "spectral_convergence",
        "spectral_flux_diff",
        "post_clip_ratio",
        "lufs",
        "true_peak_dbtp",
        "timbre_cosine_similarity",
    ]
    header = "| Checkpoint | " + " | ".join(metric_names) + " |"
    lines += [header, "| --- | " + " | ".join("---:" for _ in metric_names) + " |"]
    for name in names:
        payload = checkpoints[name]
        row = " | ".join(_fmt(payload["aggregate"].get(metric)) for metric in metric_names)
        lines.append(f"| {name} | {row} |")
    lines += ["", "## High-note availability", ""]
    for name in names:
        payload = checkpoints[name]
        aggregate = payload["aggregate"]
        lines.append(
            f"- **{name}**: {aggregate.get('high_note_available_songs', 0)}/"
            f"{aggregate.get('high_note_total_songs', 0)} songs with high-note frames"
        )
        unavailable = [
            song for song, row in payload["songs"].items() if row.get("high_note_status") not in {"ok"}
        ]
        if unavailable:
            lines.append(f"  - N/A: {', '.join(sorted(unavailable))}")
    if notes:
        lines += ["", "## Notes", ""] + [f"- {note}" for note in notes]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_human_rubric(
    path: Path,
    *,
    checkpoints: Mapping[str, Mapping[str, Any]],
    songs: Sequence[str],
) -> None:
    names = sorted(checkpoints, key=lambda name: checkpoints[name]["step"])
    dimensions = ("timbre_similarity", "pitch_accuracy", "high_note_stability", "naturalness", "overall")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_take", "song", "dimension", "score_1_5", "comment"])
        for song in songs:
            for index, _name in enumerate(_blind_order(song, names)):
                label = f"{_safe_name(song)}:{_blind_label(index)}"
                for dimension in dimensions:
                    writer.writerow([label, song, dimension, "", ""])


def write_blind_key(
    path: Path,
    *,
    checkpoints: Mapping[str, Mapping[str, Any]],
    songs: Sequence[str],
) -> None:
    """Reveal mapping kept outside the rubric so listening stays genuinely blind."""
    names = sorted(checkpoints, key=lambda name: checkpoints[name]["step"])
    key = {
        song: {_blind_label(index): name for index, name in enumerate(_blind_order(song, names))}
        for song in songs
    }
    dump_json_safely({"schema_version": 1, "blind_key": key}, path, context="blind_key.json")


def _score_table_html(checkpoints: Mapping[str, Mapping[str, Any]]) -> str:
    names = sorted(checkpoints, key=lambda name: checkpoints[name]["step"])
    rows = []
    for name in names:
        payload = checkpoints[name]
        scores = payload["scores"]
        rows.append(
            '<tr><td class="checkpoint-name">{name}</td><td>{step}</td>'
            "<td>{timbre}</td><td>{pitch}</td><td>{high}</td><td>{natural}</td><td>{overall}</td></tr>".format(
                name=html.escape(name),
                step=payload["step"],
                timbre=_fmt(scores["timbre"]["score"]),
                pitch=_fmt(scores["pitch"]["score"]),
                high=_fmt(scores["high_note"]["score"]),
                natural=_fmt(scores["naturalness"]["score"]),
                overall=_fmt(scores["overall"]["score"]),
            )
        )
    return (
        "<table><thead><tr><th>Checkpoint</th><th>Step</th><th>Timbre</th><th>Pitch</th>"
        "<th>High-note</th><th>Naturalness</th><th>Overall</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _preview_src(relative: Path) -> str:
    return relative.as_posix()


def write_comparison_html(
    path: Path,
    *,
    project: str,
    checkpoints: Mapping[str, Mapping[str, Any]],
    songs: Sequence[str],
    preview_paths: Mapping[tuple[str, str], Path],
    reference_previews: Mapping[str, Path],
    target_previews: Mapping[str, Path] | None = None,
    preview_metrics: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    names = sorted(checkpoints, key=lambda name: checkpoints[name]["step"])
    target_previews = target_previews or {}
    preview_metrics = preview_metrics or {}

    def _preview_caption(key: str) -> str:
        info = preview_metrics.get(key, {})
        lufs = info.get("preview_lufs")
        peak = info.get("preview_true_peak_dbtp")
        limited = " (peak-limited)" if info.get("peak_limited") else ""
        if not _finite(lufs) and not _finite(peak):
            return ""
        return f'<span class="tag preview-meta">LUFS {_fmt(lufs)} / TP {_fmt(peak, 2)} dBTP{limited}</span>'

    sections = []
    for song in songs:
        order = _blind_order(song, names)
        rows = []
        for kind, label, preview in (
            ("reference", "Source vocal", reference_previews.get(song)),
            ("target", "Target voice (speech)", target_previews.get(song)),
        ):
            if preview is None:
                continue
            src = html.escape(_preview_src(preview.relative_to(path.parent)))
            rows.append(
                f'<div class="take {kind}"><span class="tag">{label}</span>'
                f'<audio controls preload="none" aria-label="{label}" src="{src}"></audio>'
                f"{_preview_caption(f'{kind}/{song}')}</div>"
            )
        takes = []
        for index, name in enumerate(order):
            preview = preview_paths.get((name, song))
            if preview is None:
                continue
            src = html.escape(_preview_src(preview.relative_to(path.parent)))
            label = _blind_label(index)
            takes.append(
                '<div class="take candidate">'
                f'<span class="tag blind">{label}</span>'
                f'<span class="tag checkpoint-name">{html.escape(name)}</span>'
                f'<audio controls preload="none" src="{src}"></audio>'
                f"{_preview_caption(f'{name}/{song}')}"
                f'<button type="button" class="cross-out" aria-label="Cross out take {label}"'
                ' aria-pressed="false">Cross out</button></div>'
            )
        sections.append(
            f"<section><h2>{html.escape(song)}</h2>{''.join(rows)}"
            f'<div class="candidates">{"".join(takes)}</div></section>'
        )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Checkpoint comparison — {html.escape(project)}</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 960px;
       padding: 0 1rem; line-height: 1.5; }}
h1 {{ font-size: 1.5rem; }}
section {{ border-top: 1px solid #8884; margin-top: 2rem; padding-top: 1rem; }}
.take {{ display: flex; flex-wrap: wrap; align-items: center; gap: .6rem; margin: .5rem 0; }}
.tag {{ min-width: 5rem; font-weight: 600; }}
.take.reference .tag, .take.target .tag {{ color: #0a7; }}
.take.crossed-out .tag {{ text-decoration: line-through; }}
.take.crossed-out audio {{ opacity: .55; }}
.cross-out {{ margin-inline-start: auto; }}
.checkpoint-name {{ visibility: hidden; }}
body.revealed .checkpoint-name {{ visibility: visible; }}
.scores {{ display: none; }}
body.revealed .scores {{ display: block; }}
audio {{ flex: 1 1 320px; min-width: 240px; }}
button {{ padding: .5rem 1rem; font: inherit; cursor: pointer; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
th, td {{ border: 1px solid #8884; padding: .3rem .5rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.note {{ padding: .75rem 1rem; background: #8881; border-radius: .4rem; }}
</style>
</head>
<body>
<h1>Checkpoint comparison — {html.escape(project)}</h1>
<p class="note">Previews are loudness-matched to <strong>-18 LUFS</strong> (peak limited). Listen blind:
the checkpoint names and scores stay hidden until you press <em>Reveal checkpoints</em>. Final selection must
combine this blind listening with the objective report. Use <em>Cross out</em> to move a take to the
bottom of its song, or <em>Restore</em> to put it back.</p>
<button type="button" id="reveal">Reveal checkpoints</button>
{"".join(sections)}
<div class="scores">{_score_table_html(checkpoints)}</div>
<script>
document.getElementById('reveal').addEventListener('click', function () {{
  document.body.classList.toggle('revealed');
  this.textContent = document.body.classList.contains('revealed')
    ? 'Hide checkpoints' : 'Reveal checkpoints';
}});
document.querySelectorAll('.candidates').forEach(function (group) {{
  const takes = Array.from(group.children);
  group.addEventListener('click', function (event) {{
    const button = event.target.closest('.cross-out');
    if (!button) return;

    const take = button.closest('.candidate');
    const label = take.querySelector('.blind').textContent;
    const crossedOut = take.classList.toggle('crossed-out');
    button.textContent = crossedOut ? 'Restore' : 'Cross out';
    button.setAttribute('aria-label', `${{button.textContent}} take ${{label}}`);
    button.setAttribute('aria-pressed', String(crossedOut));

    if (crossedOut) {{
      take.querySelector('audio').pause();
      group.append(take);
    }} else {{
      const next = takes.slice(takes.indexOf(take) + 1).find(
        candidate => !candidate.classList.contains('crossed-out')
      );
      const firstCrossedOut = group.querySelector('.crossed-out');
      group.insertBefore(take, next || firstCrossedOut);
    }}
    button.focus({{preventScroll: true}});
  }});
}});
</script>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def evaluate_checkpoints(
    *,
    project: str,
    checkpoints: Sequence[CheckpointAudio],
    reference_songs: Mapping[str, str | Path],
    target_reference_paths: Sequence[str | Path],
    output_dir: str | Path,
    evaluation: Mapping[str, Any],
    sample_rate: int,
    f0_min: float,
    f0_max: float,
    embedder: SpeakerEmbedder | None = None,
    target_references_by_song: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Evaluate trained checkpoints on every fixed test song and write all reports."""
    checkpoints = [item for item in checkpoints if item.step > 0]
    if not checkpoints:
        raise EvaluationError("at least one trained checkpoint is required")
    if not reference_songs:
        raise EvaluationError("at least one fixed test song is required")
    if evaluation.get("f0_method") != "parselmouth":
        raise EvaluationError("local evaluation supports evaluation.f0_method: parselmouth")
    dimension_weights = dict(evaluation.get("dimension_weights", DEFAULT_DIMENSION_WEIGHTS))
    metric_weights = {
        key: dict(value) for key, value in evaluation.get("metric_weights", DEFAULT_METRIC_WEIGHTS).items()
    }
    validate_weights(dimension_weights, metric_weights)
    high_note_hz = float(evaluation.get("high_note_hz", 440.0))
    min_high_note_frames = int(evaluation.get("min_high_note_frames", 20))
    key_shift = int(evaluation.get("key_shift", 0))
    preview_lufs = float(evaluation.get("loudness_match_lufs", -18.0))
    preview_peak = float(evaluation.get("preview_peak_dbfs", -1.0))
    speaker_model = str(evaluation.get("speaker_model", "microsoft/wavlm-base-plus-sv"))

    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise EvaluationError(f"evaluation output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    songs: dict[str, dict[str, Any]] = {}
    for key in reference_songs:
        if not isinstance(key, str) or not key or Path(key).name != key:
            raise EvaluationError(f"invalid test song key {key!r}")
        songs[key] = {}
    names = [item.name for item in checkpoints]
    if len(names) != len(set(names)):
        raise EvaluationError("duplicate checkpoint names")
    for item in checkpoints:
        if not SAFE_NAME_RE.match(item.name):
            raise EvaluationError(f"unsafe checkpoint name {item.name!r}")
        if not item.directory.is_dir():
            raise EvaluationError(f"checkpoint output directory missing: {item.directory}")

    notes: list[str] = []
    reference_data: dict[str, np.ndarray] = {}
    reference_f0: dict[str, np.ndarray] = {}
    reference_pitch_times: dict[str, np.ndarray] = {}
    for song, source in reference_songs.items():
        reference_data[song] = _load_audio(source, sample_rate)
        f0_values, f0_times = extract_f0_with_times(
            reference_data[song], sample_rate, f0_min=f0_min, f0_max=f0_max
        )
        reference_f0[song] = f0_values
        reference_pitch_times[song] = f0_times

    target_embedding = None
    if target_reference_paths:
        if embedder is None:
            embedder = WavLMSpeakerEmbedder(speaker_model)
        vectors = [
            embedder.embed(
                _fixed_voiced_window(
                    _load_audio(path, sample_rate), sample_rate, f0_min=f0_min, f0_max=f0_max
                ),
                sample_rate,
            )
            for path in target_reference_paths
        ]
        target_embedding = _mean_embedding(vectors)
        if target_embedding is None:
            notes.append("Timbre similarity unavailable: held-out target references produced no embeddings.")
    else:
        notes.append(
            "Timbre similarity unavailable: no held-out target reference audio was supplied, so the "
            "timbre dimension is excluded from the composite (not scored as zero)."
        )

    checkpoint_payloads: dict[str, dict[str, Any]] = {}
    preview_paths: dict[tuple[str, str], Path] = {}
    preview_metrics: dict[str, dict[str, Any]] = {}
    reference_previews: dict[str, Path] = {}
    target_previews: dict[str, Path] = {}
    target_preview_cache: dict[Path, tuple[Path, dict[str, Any]]] = {}
    target_references_by_song = target_references_by_song or {}
    default_target = target_reference_paths[0] if target_reference_paths else None
    preview_root = output / "preview"
    for song in songs:
        destination = preview_root / "reference" / f"{_safe_name(song)}.wav"
        info = _write_preview(
            reference_songs[song],
            destination,
            sample_rate=sample_rate,
            target_lufs=preview_lufs,
            peak_dbfs=preview_peak,
        )
        reference_previews[song] = destination
        preview_metrics[f"reference/{song}"] = info

        target_source = target_references_by_song.get(song, default_target)
        if target_source is not None:
            target_path = Path(target_source)
            if target_path not in target_preview_cache:
                destination = preview_root / "target" / f"{len(target_preview_cache) + 1}.wav"
                info = _write_preview(
                    target_path,
                    destination,
                    sample_rate=sample_rate,
                    target_lufs=preview_lufs,
                    peak_dbfs=preview_peak,
                )
                target_preview_cache[target_path] = destination, info
            target_previews[song], preview_metrics[f"target/{song}"] = target_preview_cache[target_path]

    for item in sorted(checkpoints, key=lambda entry: entry.step):
        predictions = _reference_song_files(reference_songs, item.directory)
        missing = sorted(set(songs) - set(predictions))
        if missing:
            raise EvaluationError(
                f"{item.name}: missing synthesized audio for {', '.join(missing)}; "
                "all checkpoints must cover the identical fixed song set"
            )
        song_rows: dict[str, dict[str, Any]] = {}
        for song in songs:
            blind_index = _blind_order(song, names).index(item.name)
            blind_name = _blind_label(blind_index)
            prediction_audio = _load_audio(predictions[song], sample_rate)
            row = _evaluate_song(
                song=song,
                reference_audio=reference_data[song],
                prediction_audio=prediction_audio,
                sample_rate=sample_rate,
                reference_f0=reference_f0[song],
                target_embedding=target_embedding,
                embedder=embedder,
                f0_min=f0_min,
                f0_max=f0_max,
                high_note_hz=high_note_hz,
                min_high_note_frames=min_high_note_frames,
                key_shift=key_shift,
                reference_pitch_times=reference_pitch_times[song],
            )
            destination = preview_root / "blind" / _safe_name(song) / f"{blind_name}.wav"
            sidecar = _synthesis_sidecar(predictions[song])
            info = _write_preview(
                predictions[song],
                destination,
                sample_rate=sample_rate,
                target_lufs=preview_lufs,
                peak_dbfs=preview_peak,
                pre_clip_ratio=_sidecar_pre_clip(sidecar),
            )
            row["preview"] = info
            row["pre_clip_ratio"] = info["source_pre_clip_ratio"]
            row["pre_clip_source"] = info["pre_clip_source"]
            row["post_clip_ratio"] = info["preview_clip_ratio"]
            row["preview_lufs"] = info["preview_lufs"]
            row["preview_true_peak_dbtp"] = info["preview_true_peak_dbtp"]
            row["peak_limited"] = info["peak_limited"]
            song_rows[song] = row
            preview_paths[(item.name, song)] = destination
            preview_metrics[f"{item.name}/{song}"] = info
        aggregate = _aggregate_songs(song_rows, ALL_METRICS)
        scores = score_dimensions(
            aggregate,
            dimension_weights=dimension_weights,
            metric_weights=metric_weights,
        )
        checkpoint_payloads[item.name] = {
            "step": item.step,
            "songs": song_rows,
            "aggregate": aggregate,
            "scores": scores,
        }

    ranking = sorted(
        (
            (payload["scores"]["overall"]["score"], name)
            for name, payload in checkpoint_payloads.items()
            if _finite(payload["scores"]["overall"]["score"])
        ),
        key=lambda pair: (-pair[0], checkpoint_payloads[pair[1]]["step"]),
    )
    for rank, (_, name) in enumerate(ranking, start=1):
        checkpoint_payloads[name]["rank"] = rank
    for payload in checkpoint_payloads.values():
        payload.setdefault("rank", None)

    if all(
        payload["aggregate"].get("high_note_available_songs", 0) == 0
        for payload in checkpoint_payloads.values()
    ):
        notes.append(
            "High-note stability is N/A for every checkpoint: no fixed test song contains at least "
            f"{min_high_note_frames} reference-voiced frames above the configured threshold."
        )

    report = {
        "schema_version": 1,
        "kind": "singing_evaluation",
        "generated_at": datetime.now(UTC).isoformat(),
        "project": project,
        "sample_rate": int(sample_rate),
        "songs": sorted(songs),
        "target_references": len(target_reference_paths),
        "weights": {
            "dimensions": dimension_weights,
            "metrics": metric_weights,
        },
        "loss_used_for_ranking": False,
        "ranking": [
            {
                "rank": rank,
                "checkpoint": name,
                "step": checkpoint_payloads[name]["step"],
                "overall_score": float(score),
            }
            for rank, (score, name) in enumerate(ranking, start=1)
        ],
        "checkpoints": checkpoint_payloads,
        "previews": preview_metrics,
        "notes": notes,
    }
    report = _json_safe(report)
    dump_json_safely(report, output / "metrics.json", context="metrics.json")
    write_metrics_csv(output / "metrics.csv", checkpoint_payloads)
    write_comparison_markdown(
        output / "checkpoint_comparison.md",
        project=project,
        checkpoints=checkpoint_payloads,
        notes=notes,
    )
    write_comparison_html(
        output / "comparison.html",
        project=project,
        checkpoints=checkpoint_payloads,
        songs=sorted(songs),
        preview_paths=preview_paths,
        reference_previews=reference_previews,
        target_previews=target_previews,
        preview_metrics=preview_metrics,
    )
    write_human_rubric(
        output / "human_eval_rubric.csv",
        checkpoints=checkpoint_payloads,
        songs=sorted(songs),
    )
    write_blind_key(
        output / "blind_key.json",
        checkpoints=checkpoint_payloads,
        songs=sorted(songs),
    )
    log.info(
        "evaluation complete: %d checkpoints, %d songs, best=%s",
        len(checkpoint_payloads),
        len(songs),
        ranking[0][1] if ranking else "N/A",
    )
    return report
