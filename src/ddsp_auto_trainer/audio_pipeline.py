"""Deterministic audio preparation for DDSP-SVC 6.3 training data.

Training corpus (per source file, in sorted order):

1. decode (libsndfile; ffmpeg fallback for m4a / anything libsndfile rejects) -> float32,
   per-channel clip mask recorded *before* any processing, downmix to mono;
2. soxr HQ resampling to 44.1 kHz;
3. DC removal + zero-phase Butterworth high-pass (``sosfiltfilt``, default 40 Hz, order 4);
4. RMS silence slicing (threshold measured after gain-normalising the source to the target
   loudness, so slicing does not depend on recording level): long voiced spans are split at
   energy valleys, short ones merged with a neighbour or dropped — every written slice is
   guaranteed to lie in ``[min_duration_sec, max_duration_sec]`` (>= 2.5 s);
5. per-slice pyloudnorm integrated loudness normalisation to ``target_lufs`` with a sample-peak
   ceiling (gain is reduced instead of limiting/clipping);
6. QC with structured rejection reasons (clipping ratio, voiced (F0) ratio, raw peak, no F0...);
7. deterministic, source-grouped train/val split (no source contributes to both splits);
8. 16-bit PCM mono WAV output + ``dataset_manifest.json`` (SHA-256 of every file, statistics)
   + ``qc_report.json`` (per-source / per-slice metrics and reasons).

Fixed singing test set: only sample-rate / channel normalisation (decode -> mono -> 44.1 kHz),
never sliced or trimmed, so it stays sample-aligned with the source dry vocal. The only other
change is a uniform anti-clip gain when resampling overshoot would exceed int16 full scale.

Reports only contain paths relative to the input / output roots (no local absolute paths).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth
import pyloudnorm
import soundfile as sf
import soxr
from scipy import signal

from ddsp_auto_trainer import __version__
from ddsp_auto_trainer.config import AudioSection, ProjectConfig, QCSection, ResolvedPaths, SplitSection
from ddsp_auto_trainer.security import (
    dump_json_safely,
    ensure_within,
    open_exclusive_temp,
    sha256_file,
)

log = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 44100
PCM16_SCALE = 32768.0
PCM16_MAX = 32767
#: Below this voiced-frame ratio a slice is considered to have no F0 at all (noise / silence).
NO_F0_RATIO = 0.02
F0_TIME_STEP = 0.01
MANIFEST_NAME = "dataset_manifest.json"
QC_REPORT_NAME = "qc_report.json"
FFMPEG_PROTOCOL_WHITELIST = "file,pipe"


def _ffmpeg_environment() -> dict[str, str]:
    """Minimal environment for ffmpeg: no API tokens, credentials or unrelated caller state."""
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C",
        "LC_ALL": "C",
        "TZ": "UTC",
        "AV_LOG_FORCE_NOCOLOR": "1",
    }
    if "SYSTEMROOT" in os.environ:  # required by Windows DLL loading
        environment["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return environment


def _sanitize_external_message(text: str, *, source: Path, executable: str | None) -> str:
    """Remove absolute local paths and executable locations from ffmpeg diagnostics."""
    cleaned = text
    replacements = {str(source.resolve()): source.name, str(source): source.name}
    if executable:
        executable_path = Path(executable)
        replacements[str(executable_path.resolve())] = "ffmpeg"
        replacements[str(executable_path)] = "ffmpeg"
    for old in sorted((value for value in replacements if value), key=len, reverse=True):
        cleaned = cleaned.replace(old, replacements[old])
    cleaned = re.sub(r"(?<![\w:])/(?:[^\s:'\"<>]+)", "<path>", cleaned)
    cleaned = re.sub(r"\b[A-Za-z]:\\(?:[^\s:'\"<>]+\\)*[^\s:'\"<>]*", "<path>", cleaned)
    return cleaned[:300]


def ffmpeg_version(executable: str | None = None) -> str | None:
    """Return the ffmpeg version string (never the absolute executable path), or ``None``."""
    chosen = executable or shutil.which("ffmpeg")
    if not chosen:
        return None
    try:
        completed = subprocess.run(
            [chosen, "-version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            env=_ffmpeg_environment(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    first_line = completed.stdout.splitlines()[0] if completed.stdout else ""
    match = re.search(r"\bffmpeg version (\S+)", first_line)
    return match.group(1) if match else "unknown"


def decoded_audio_sha256(decoded: DecodedAudio) -> str:
    """Content fingerprint of decoded samples (detects duplicates across containers/encodings)."""
    samples = np.ascontiguousarray(decoded.samples, dtype="<f4")
    digest = hashlib.sha256()
    digest.update(f"{decoded.sample_rate}:{samples.shape[0]}:{samples.shape[1]}".encode())
    digest.update(samples.tobytes())
    return digest.hexdigest()


class AudioDecodeError(RuntimeError):
    """A file could not be decoded."""


class DatasetSplitError(RuntimeError):
    """A leakage-safe train/val split is impossible with the accepted slices."""


class RejectReason(StrEnum):
    DECODE_ERROR = "decode_error"
    EMPTY_AUDIO = "empty_audio"
    NON_FINITE = "non_finite_samples"
    DUPLICATE_SOURCE = "duplicate_source"
    TEST_SET_OVERLAP = "test_set_overlap"
    SILENT = "silent"
    TOO_SHORT = "too_short"
    CLIPPING = "clipping"
    PEAK_TOO_LOW = "peak_too_low"
    NO_F0 = "no_f0"
    LOW_VOICED_RATIO = "low_voiced_ratio"
    DURATION_OUT_OF_RANGE = "duration_out_of_range"


# ---------------------------------------------------------------------------
# Decoding & DSP primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecodedAudio:
    samples: np.ndarray  # float32, shape (n_frames, n_channels)
    sample_rate: int
    decoder: str


def _validated(decoded: DecodedAudio, name: str) -> DecodedAudio:
    data = decoded.samples
    if data.ndim != 2 or data.shape[1] < 1 or decoded.sample_rate <= 0:
        raise AudioDecodeError(f"{name}: invalid decoded shape {data.shape} / rate {decoded.sample_rate}")
    return decoded


def decode_audio(path: str | os.PathLike[str], *, ffmpeg: str | None = None) -> DecodedAudio:
    """Decode to float32 ``(frames, channels)``; libsndfile first, ffmpeg as fallback (m4a...)."""
    source = Path(path)
    errors: list[str] = []
    if source.suffix.lower() != ".m4a":
        try:
            data, rate = sf.read(source, dtype="float32", always_2d=True)
            return _validated(DecodedAudio(np.ascontiguousarray(data), int(rate), "soundfile"), source.name)
        except (sf.LibsndfileError, RuntimeError, TypeError, ValueError) as exc:
            errors.append(f"soundfile: {exc}")
    executable = ffmpeg or shutil.which("ffmpeg")
    if executable is None:
        raise AudioDecodeError(
            f"{source.name}: cannot decode ({'; '.join(errors) or 'needs ffmpeg'}); ffmpeg not found"
        )
    with tempfile.TemporaryDirectory(prefix="ddsp-decode-") as tmp:
        decoded_path = Path(tmp) / "decoded.wav"
        command = [
            executable, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-protocol_whitelist", FFMPEG_PROTOCOL_WHITELIST,
            "-i", f"file:{source.resolve()}", "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-c:a", "pcm_f32le", "-f", "wav", "-y", str(decoded_path),
        ]  # fmt: skip
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
                env=_ffmpeg_environment(),
            )
        except subprocess.TimeoutExpired:
            raise AudioDecodeError(f"{source.name}: ffmpeg timed out") from None
        except OSError as exc:
            raise AudioDecodeError(f"{source.name}: cannot run ffmpeg ({type(exc).__name__})") from None
        if completed.returncode != 0 or not decoded_path.is_file():
            detail = _sanitize_external_message(completed.stderr or "", source=source, executable=executable)
            raise AudioDecodeError(f"{source.name}: ffmpeg failed: {detail}")
        try:
            data, rate = sf.read(decoded_path, dtype="float32", always_2d=True)
        except (sf.LibsndfileError, RuntimeError) as exc:
            raise AudioDecodeError(f"{source.name}: ffmpeg output unreadable ({exc})") from None
    return _validated(DecodedAudio(np.ascontiguousarray(data), int(rate), "ffmpeg"), source.name)


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Average channels (float64 accumulation) -> float32 mono."""
    if samples.ndim == 1:
        return samples.astype(np.float32, copy=True)
    return samples.astype(np.float64).mean(axis=1).astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int = TARGET_SAMPLE_RATE, quality: str = "HQ") -> np.ndarray:
    """High-quality soxr resampling (identity copy when rates already match)."""
    data = np.ascontiguousarray(x, dtype=np.float32)
    if sr_in == sr_out:
        return data.copy()
    return np.asarray(soxr.resample(data, sr_in, sr_out, quality=quality), dtype=np.float32)


def remove_dc(x: np.ndarray) -> np.ndarray:
    data = np.asarray(x, dtype=np.float64)
    return data - data.mean() if data.size else data


def highpass_zero_phase(x: np.ndarray, sr: int, cutoff_hz: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth high-pass (forward-backward, so magnitude is applied twice)."""
    data = np.asarray(x, dtype=np.float64)
    if data.size < 4:
        return data.copy()
    sos = signal.butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    default_pad = 3 * (2 * len(sos) + 1)
    padlen = min(data.size - 1, max(default_pad, round(3 * sr / cutoff_hz)))
    return signal.sosfiltfilt(sos, data, padlen=padlen)


def frame_rms_db(x: np.ndarray, sr: int, window_ms: float, hop_ms: float) -> tuple[np.ndarray, int]:
    """Centered frame RMS in dBFS (frame ``i`` is centered on sample ``i * hop``)."""
    data = np.asarray(x, dtype=np.float64)
    hop = max(1, round(sr * hop_ms / 1000.0))
    win = max(hop, round(sr * window_ms / 1000.0))
    n_frames = 1 + data.size // hop
    padded = np.pad(data, (win // 2, win - win // 2))
    cumulative = np.concatenate(([0.0], np.cumsum(padded * padded)))
    starts = np.arange(n_frames) * hop
    energy = np.maximum((cumulative[starts + win] - cumulative[starts]) / win, 0.0)
    return 20.0 * np.log10(np.maximum(np.sqrt(energy), 1e-10)), hop


def peak_dbfs(x: np.ndarray) -> float:
    peak = float(np.max(np.abs(x))) if np.size(x) else 0.0
    return 20.0 * math.log10(peak) if peak > 0 else -math.inf


@lru_cache(maxsize=8)
def _meter(sr: int) -> pyloudnorm.Meter:
    return pyloudnorm.Meter(sr)  # ITU-R BS.1770-4, 400 ms blocks


def integrated_loudness(x: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS (``-inf`` for silence or audio shorter than one 400 ms block)."""
    data = np.asarray(x, dtype=np.float64)
    if data.size < int(0.4 * sr) + 1:
        return -math.inf
    value = float(_meter(sr).integrated_loudness(data))
    return value if math.isfinite(value) else -math.inf


@dataclass(frozen=True)
class LoudnessResult:
    audio: np.ndarray
    input_lufs: float
    gain_db: float
    output_lufs: float
    output_peak_dbfs: float
    peak_limited: bool


def loudness_normalize(
    x: np.ndarray, sr: int, target_lufs: float, peak_ceiling_dbfs: float
) -> LoudnessResult | None:
    """Gain-only normalisation to ``target_lufs``; if that would push the sample peak above the
    ceiling, the gain is reduced so the peak sits exactly at the ceiling. ``None`` for silence."""
    data = np.asarray(x, dtype=np.float64)
    loudness = integrated_loudness(data, sr)
    peak = peak_dbfs(data)
    if not math.isfinite(loudness) or not math.isfinite(peak):
        return None
    gain_db = target_lufs - loudness
    limited = peak + gain_db > peak_ceiling_dbfs
    if limited:
        gain_db = peak_ceiling_dbfs - peak
    out = data * (10.0 ** (gain_db / 20.0))
    return LoudnessResult(
        audio=out,
        input_lufs=loudness,
        gain_db=gain_db,
        output_lufs=integrated_loudness(out, sr),
        output_peak_dbfs=peak_dbfs(out),
        peak_limited=limited,
    )


def voiced_ratio(x: np.ndarray, sr: int, f0_floor: float, f0_ceil: float) -> float:
    """Fraction of 10 ms frames with a Praat (autocorrelation) F0 estimate."""
    sound = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=sr)
    pitch = sound.to_pitch_ac(time_step=F0_TIME_STEP, pitch_floor=f0_floor, pitch_ceiling=f0_ceil)
    frequencies = pitch.selected_array["frequency"]
    return float(np.mean(frequencies > 0)) if frequencies.size else 0.0


def pcm16_peak_limit(peak_ceiling_dbfs: float = -1.0) -> int:
    """Largest int16 magnitude that stays at/below ``peak_ceiling_dbfs`` after quantization."""
    if peak_ceiling_dbfs >= 0.0:
        return PCM16_MAX
    limit = math.floor(PCM16_SCALE * 10.0 ** (peak_ceiling_dbfs / 20.0))
    return max(1, min(PCM16_MAX, limit))


def to_pcm16(x: np.ndarray, *, peak_ceiling_dbfs: float = -1.0) -> np.ndarray:
    """Explicit float -> int16 conversion with a quantized peak ceiling.

    The ceiling is enforced in integer units *after* rounding, so a sample can never round up
    across -1.0 dBFS (or whatever ``peak_ceiling_dbfs`` is) even for full-scale input.
    """
    limit = pcm16_peak_limit(peak_ceiling_dbfs)
    rounded = np.rint(np.asarray(x, dtype=np.float64) * PCM16_SCALE)
    return np.clip(rounded, -limit, limit).astype(np.int16)


def write_pcm16_wav(path: Path, x: np.ndarray, sr: int, *, peak_ceiling_dbfs: float = -1.0) -> np.ndarray:
    pcm = to_pcm16(x, peak_ceiling_dbfs=peak_ceiling_dbfs)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = open_exclusive_temp(path, "wb")
    try:
        with handle:
            sf.write(handle, pcm, sr, subtype="PCM_16", format="WAV")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return pcm


# ---------------------------------------------------------------------------
# Slicing
# ---------------------------------------------------------------------------

Span = tuple[int, int]


def active_spans(active: np.ndarray, min_silence_frames: int) -> list[Span]:
    """Frame spans ``[start, end)`` of activity; inactive gaps shorter than ``min_silence_frames``
    are bridged (they stay inside the span)."""
    index = np.flatnonzero(active)
    if index.size == 0:
        return []
    gaps = np.diff(index) - 1
    breaks = np.flatnonzero(gaps >= max(1, min_silence_frames))
    starts = np.concatenate(([index[0]], index[breaks + 1]))
    ends = np.concatenate((index[breaks] + 1, [index[-1] + 1]))
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def frames_to_samples(spans: Sequence[Span], hop: int, keep: int, n_samples: int) -> list[Span]:
    """Frame spans -> sample spans padded with ``keep`` samples of context, non-overlapping."""
    out: list[Span] = []
    for start_frame, end_frame in spans:
        start = max(0, start_frame * hop - keep)
        end = min(n_samples, end_frame * hop + keep)
        if out and start < out[-1][1]:
            start = out[-1][1]
        if end > start:
            out.append((start, end))
    return out


def split_long_span(span: Span, min_len: int, max_len: int, energy_db: np.ndarray, hop: int) -> list[Span]:
    """Split a span longer than ``max_len`` at the quietest frame such that every piece ends up in
    ``[min_len, max_len]`` (requires ``max_len >= 2 * min_len``). Iterative: no recursion limit
    for hour-long takes without pauses.

    Cut window: if ``L <= 2 * max`` both halves are forced into ``[min, max]``; otherwise the first
    piece is taken from ``[min, max]`` (the remainder is ``> max`` and is split again)."""
    pieces: list[Span] = []
    pending = [span]
    while pending:
        start, end = pending.pop()
        length = end - start
        if length <= max_len:
            pieces.append((start, end))
            continue
        if length <= 2 * max_len:
            lo, hi = start + max(min_len, length - max_len), start + min(max_len, length - min_len)
        else:
            lo, hi = start + min_len, start + max_len
        first, last = math.ceil(lo / hop), math.floor(hi / hop)
        first, last = max(first, 0), min(last, energy_db.size - 1)
        cut = (lo + hi) // 2
        if first <= last:
            cut = (first + int(np.argmin(energy_db[first : last + 1]))) * hop
        cut = min(max(cut, lo), hi)
        pending.extend([(cut, end), (start, cut)])  # LIFO: left piece is emitted first
    return pieces


def merge_short_spans(
    spans: Sequence[Span], min_len: int, max_len: int, max_gap: int
) -> tuple[list[Span], list[Span]]:
    """Merge every span shorter than ``min_len`` into its nearest neighbour (smaller gap first,
    previous on ties) when the merged span stays ``<= max_len`` and the gap ``<= max_gap``;
    otherwise drop it. Returns ``(kept, dropped)``."""
    kept = list(spans)
    dropped: list[Span] = []
    while True:
        short = next((i for i, (s, e) in enumerate(kept) if e - s < min_len), None)
        if short is None:
            return kept, dropped
        s, e = kept[short]
        candidates: list[tuple[int, int, int]] = []
        if short > 0:
            ps, pe = kept[short - 1]
            if s - pe <= max_gap and e - ps <= max_len:
                candidates.append((s - pe, 0, short - 1))
        if short + 1 < len(kept):
            ns, ne = kept[short + 1]
            if ns - e <= max_gap and ne - s <= max_len:
                candidates.append((ns - e, 1, short + 1))
        if not candidates:
            dropped.append(kept.pop(short))
            continue
        _, _, other = min(candidates)
        a, b = sorted((short, other))
        kept[a : b + 1] = [(kept[a][0], kept[b][1])]


@dataclass(frozen=True)
class SlicePlan:
    spans: list[Span]
    dropped: list[Span]
    source_lufs: float
    detection_offset_db: float


def validate_slice_bounds(start: int, end: int, n_samples: int, sr: int, audio: AudioSection) -> None:
    """Validate integer sample bounds derived from fractional-duration settings.

    ``start``/``end`` must be real integers (not floats), lie inside the source and produce a
    length inside ``[ceil(min_duration*sr), floor(max_duration*sr)]``.
    """
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
    ):
        raise ValueError("slice bounds must be integers")
    if not (0 <= start < end <= n_samples):
        raise ValueError(f"slice bounds [{start}, {end}) are outside [0, {n_samples})")
    min_len = math.ceil(audio.min_duration_sec * sr)
    max_len = math.floor(audio.max_duration_sec * sr)
    length = end - start
    if not (min_len <= length <= max_len):
        raise ValueError(f"slice length {length} samples is outside [{min_len}, {max_len}]")


def plan_slices(x: np.ndarray, sr: int, audio: AudioSection) -> SlicePlan:
    """Silence-based slicing plan with the hard ``[min, max]`` duration guarantee."""
    source_lufs = integrated_loudness(x, sr)
    offset = audio.target_lufs - source_lufs if math.isfinite(source_lufs) else 0.0
    rms_db, hop = frame_rms_db(x, sr, audio.rms_window_ms, audio.rms_hop_ms)
    relative_db = rms_db + offset
    min_silence_frames = math.ceil(audio.min_silence_ms / audio.rms_hop_ms)
    frame_spans = active_spans(relative_db >= audio.silence_threshold_db, min_silence_frames)
    keep = round(sr * audio.keep_silence_ms / 1000.0)
    spans = frames_to_samples(frame_spans, hop, keep, x.size)
    min_len = math.ceil(audio.min_duration_sec * sr)
    max_len = math.floor(audio.max_duration_sec * sr)
    pieces = [piece for span in spans for piece in split_long_span(span, min_len, max_len, relative_db, hop)]
    kept, dropped = merge_short_spans(pieces, min_len, max_len, round(audio.max_merge_gap_sec * sr))
    illegal = [span for span in kept if not (min_len <= span[1] - span[0] <= max_len)]
    if illegal:  # pragma: no cover - guarded by the algorithm; kept as a hard invariant
        raise AssertionError(f"slice duration invariant violated: {illegal[:3]}")
    for start, end in kept:
        validate_slice_bounds(start, end, x.size, sr, audio)
    return SlicePlan(spans=kept, dropped=dropped, source_lufs=source_lufs, detection_offset_db=offset)


# ---------------------------------------------------------------------------
# Dataset records
# ---------------------------------------------------------------------------


def safe_stem(text: str, max_len: int = 40) -> str:
    """ASCII, filesystem/Kaggle-safe stem (unicode is transliterated or dropped)."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", ascii_text).strip("._-")
    return cleaned[:max_len].rstrip("._-") or "src"


def _round(value: float, digits: int = 4) -> float | None:
    return round(value, digits) if math.isfinite(value) else None


@dataclass
class SliceRecord:
    slice_id: str
    group: str
    source: str
    index: int
    start_sample: int
    end_sample: int
    sample_rate: int
    metrics: dict[str, Any]
    reasons: list[str] = field(default_factory=list)
    split: str | None = None
    path: str | None = None
    sha256: str | None = None
    audio: np.ndarray | None = field(default=None, repr=False)

    @property
    def duration_sec(self) -> float:
        return (self.end_sample - self.start_sample) / self.sample_rate

    @property
    def accepted(self) -> bool:
        return not self.reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "source": self.source,
            "group": self.group,
            "index": self.index,
            "start_sec": round(self.start_sample / self.sample_rate, 4),
            "end_sec": round(self.end_sample / self.sample_rate, 4),
            "duration_sec": round(self.duration_sec, 4),
            "accepted": self.accepted,
            "reasons": list(self.reasons),
            "metrics": self.metrics,
            "split": self.split,
            "path": self.path,
            "sha256": self.sha256,
        }


@dataclass
class SourceRecord:
    source: str
    sha256: str
    group: str
    status: str = "ok"
    reasons: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


def _clip_cumsum(samples: np.ndarray, clip_level: float) -> np.ndarray:
    clipped = np.max(np.abs(samples), axis=1) >= clip_level
    return np.concatenate(([0], np.cumsum(clipped, dtype=np.int64)))


def _clip_ratio(cumsum: np.ndarray, sr_in: int, start_sec: float, end_sec: float) -> float:
    n = cumsum.size - 1
    a = min(n, max(0, math.floor(start_sec * sr_in)))
    b = min(n, max(a, math.ceil(end_sec * sr_in)))
    return float(cumsum[b] - cumsum[a]) / max(1, b - a)


def process_training_source(
    path: Path,
    rel: str,
    source_sha256: str,
    audio: AudioSection,
    qc: QCSection,
    *,
    ffmpeg: str | None = None,
    group: str | None = None,
) -> tuple[SourceRecord, list[SliceRecord], list[dict[str, Any]]]:
    """Decode, clean and slice one source; returns (source record, slices with QC, dropped segments)."""
    slice_prefix = f"{safe_stem(Path(rel).with_suffix('').as_posix())}-{source_sha256[:10]}"
    group = group or slice_prefix
    record = SourceRecord(source=rel, sha256=source_sha256, group=group)
    try:
        decoded = decode_audio(path, ffmpeg=ffmpeg)
    except AudioDecodeError as exc:
        record.status, record.reasons = "rejected", [RejectReason.DECODE_ERROR.value]
        record.info["error"] = _sanitize_external_message(str(exc), source=path, executable=ffmpeg)
        return record, [], []
    samples, sr_in = decoded.samples, decoded.sample_rate
    record.info["decoded_sha256"] = decoded_audio_sha256(decoded)
    record.info.update(
        decoder=decoded.decoder,
        sample_rate_in=sr_in,
        channels_in=int(samples.shape[1]),
        duration_in_sec=round(samples.shape[0] / sr_in, 4),
    )
    if samples.shape[0] == 0:
        record.status, record.reasons = "rejected", [RejectReason.EMPTY_AUDIO.value]
        return record, [], []
    if not np.isfinite(samples).all():
        record.status, record.reasons = "rejected", [RejectReason.NON_FINITE.value]
        return record, [], []
    clip_cumsum = _clip_cumsum(samples, qc.clip_level)
    sr = audio.sampling_rate
    x = resample(to_mono(samples), sr_in, sr, audio.resample_quality)
    x = highpass_zero_phase(remove_dc(x), sr, audio.highpass_hz, audio.highpass_order)
    if x.size < math.ceil(audio.min_duration_sec * sr):
        record.status, record.reasons = "rejected", [RejectReason.TOO_SHORT.value]
        return record, [], []
    plan = plan_slices(x, sr, audio)
    record.info.update(
        source_lufs=_round(plan.source_lufs), detection_offset_db=_round(plan.detection_offset_db)
    )
    dropped = [
        {
            "source": rel,
            "start_sec": round(s / sr, 4),
            "end_sec": round(e / sr, 4),
            "duration_sec": round((e - s) / sr, 4),
            "reason": RejectReason.TOO_SHORT.value,
        }
        for s, e in plan.dropped
    ]
    if not plan.spans:
        record.status = "rejected"
        record.reasons = [RejectReason.TOO_SHORT.value if plan.dropped else RejectReason.SILENT.value]
        return record, [], dropped
    slices: list[SliceRecord] = []
    for index, (start, end) in enumerate(plan.spans):
        segment = x[start:end]
        raw_peak = peak_dbfs(segment)
        clip_ratio = _clip_ratio(clip_cumsum, sr_in, start / sr, end / sr)
        normalized = loudness_normalize(segment, sr, audio.target_lufs, audio.peak_ceiling_dbfs)
        metrics: dict[str, Any] = {"raw_peak_dbfs": _round(raw_peak), "clipping_ratio": round(clip_ratio, 6)}
        reasons: list[str] = []
        if clip_ratio > qc.max_clipping_ratio:
            reasons.append(RejectReason.CLIPPING.value)
        if not math.isfinite(raw_peak) or raw_peak < qc.min_peak_dbfs:
            reasons.append(RejectReason.PEAK_TOO_LOW.value)
        output: np.ndarray | None = None
        if normalized is None:
            reasons.append(RejectReason.SILENT.value)
        else:
            output = normalized.audio
            ratio = voiced_ratio(output, sr, qc.f0_floor_hz, qc.f0_ceil_hz)
            rel_db, _ = frame_rms_db(output, sr, audio.rms_window_ms, audio.rms_hop_ms)
            metrics.update(
                input_lufs=_round(normalized.input_lufs),
                gain_db=_round(normalized.gain_db),
                output_lufs=_round(normalized.output_lufs),
                output_peak_dbfs=_round(normalized.output_peak_dbfs),
                peak_limited=normalized.peak_limited,
                voiced_ratio=round(ratio, 4),
                active_ratio=round(float(np.mean(rel_db >= audio.silence_threshold_db)), 4),
            )
            if ratio < NO_F0_RATIO:
                reasons.append(RejectReason.NO_F0.value)
            elif ratio < qc.min_voiced_ratio:
                reasons.append(RejectReason.LOW_VOICED_RATIO.value)
        duration = (end - start) / sr
        if not (audio.min_duration_sec <= duration + 1e-9 and duration <= audio.max_duration_sec + 1e-9):
            reasons.append(RejectReason.DURATION_OUT_OF_RANGE.value)
        slices.append(
            SliceRecord(
                slice_id=f"{slice_prefix}_{index:03d}",
                group=group,
                source=rel,
                index=index,
                start_sample=start,
                end_sample=end,
                sample_rate=sr,
                metrics=metrics,
                reasons=reasons,
                audio=output if not reasons else None,
            )
        )
    if not any(s.accepted for s in slices):
        record.status = "rejected"
        record.reasons = sorted({reason for s in slices for reason in s.reasons})
    return record, slices, dropped


# ---------------------------------------------------------------------------
# Train / val split
# ---------------------------------------------------------------------------


@dataclass
class SplitPlan:
    strategy: str
    train: list[str]
    val: list[str]
    excluded: list[str]
    val_groups: list[str]
    notes: list[str] = field(default_factory=list)


def _hash_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def assign_splits(slices: Sequence[SliceRecord], val_count: int | Mapping[str, int], seed: int) -> SplitPlan:
    """Split whole source groups, with optional quotas by top-level language directory."""
    if isinstance(val_count, int):
        return _assign_grouped_splits(slices, val_count, seed)
    by_language: dict[str, list[SliceRecord]] = {language: [] for language in val_count}
    for item in slices:
        if item.accepted:
            language = item.source.partition("/")[0]
            if language not in by_language:
                raise DatasetSplitError(
                    f"source {item.source!r} is outside the configured language directories"
                )
            by_language[language].append(item)
    combined = SplitPlan("group_by_language", [], [], [], [])
    for language, count in sorted(val_count.items()):
        try:
            plan = _assign_grouped_splits(by_language[language], count, seed)
        except DatasetSplitError as exc:
            raise DatasetSplitError(f"language {language}: {exc}") from exc
        combined.train.extend(plan.train)
        combined.val.extend(plan.val)
        combined.excluded.extend(plan.excluded)
        combined.val_groups.extend(plan.val_groups)
        combined.notes.extend(f"{language}: {note}" for note in plan.notes)
    return combined


def _assign_grouped_splits(slices: Sequence[SliceRecord], val_count: int, seed: int) -> SplitPlan:
    """Deterministic, strictly disjoint source-grouped train/val split.

    Whole source groups are moved to validation in a seeded hash order, round-robin across
    duration terciles (so validation covers short / medium / long clips), while the validation
    size stays ``<= val_count`` and at least one group remains for training. There is deliberately
    no single-source fallback: a source file must never contribute to both train and validation.
    """
    accepted = sorted((s for s in slices if s.accepted), key=lambda s: (s.group, s.index))
    if len(accepted) < 2:
        raise DatasetSplitError(f"need at least 2 accepted slices for train+val, got {len(accepted)}")
    if val_count >= len(accepted):
        raise DatasetSplitError(f"split.val_count={val_count} must be < accepted slices ({len(accepted)})")
    groups: dict[str, list[SliceRecord]] = {}
    for item in accepted:
        groups.setdefault(item.group, []).append(item)
    if len(groups) < 2:
        raise DatasetSplitError(
            "need at least 2 disjoint usable source groups for train and validation; "
            f"got {len(groups)} (splitting one recording across both splits is forbidden)"
        )

    durations = sorted(s.duration_sec for s in accepted)
    q1, q2 = durations[len(durations) // 3], durations[(2 * len(durations)) // 3]

    def stratum(name: str) -> int:
        median = float(np.median([s.duration_sec for s in groups[name]]))
        return 0 if median < q1 else (1 if median < q2 else 2)

    buckets: dict[int, list[str]] = {0: [], 1: [], 2: []}
    for name in sorted(groups, key=lambda g: _hash_key(seed, g)):
        buckets[stratum(name)].append(name)
    order: list[str] = []
    while any(buckets.values()):
        for level in (0, 1, 2):
            if buckets[level]:
                order.append(buckets[level].pop(0))
    val_groups: list[str] = []
    n_val = 0
    for name in order:
        size = len(groups[name])
        if n_val + size <= val_count and len(groups) - len(val_groups) > 1:
            val_groups.append(name)
            n_val += size
            if n_val == val_count:
                break
    if n_val == 0:
        raise DatasetSplitError(
            f"no whole source group fits split.val_count={val_count} without splitting a source; "
            "increase split.val_count"
        )
    val = sorted(s.slice_id for g in val_groups for s in groups[g])
    train = sorted(s.slice_id for g in groups if g not in val_groups for s in groups[g])
    if not train:  # pragma: no cover - guarded by the loop above
        raise DatasetSplitError("no source group remains for training")
    notes = [] if n_val == val_count else [f"validation has {n_val} slices (< val_count={val_count})"]
    return SplitPlan("group", train, val, [], sorted(val_groups), notes)


# ---------------------------------------------------------------------------
# Fixed singing test set
# ---------------------------------------------------------------------------


@dataclass
class TestSongRecord:
    source: str
    source_sha256: str
    decoded_sha256: str
    path: str
    sha256: str
    sample_rate_in: int
    channels_in: int
    num_samples_in: int
    num_samples: int
    expected_num_samples: int
    anti_clip_gain_db: float
    duration_sec: float
    clipping_ratio_in: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def process_test_song(
    path: Path,
    rel: str,
    source_sha256: str,
    out_dir: Path,
    *,
    sr: int = TARGET_SAMPLE_RATE,
    quality: str = "HQ",
    clip_level: float = 0.999,
    ffmpeg: str | None = None,
) -> TestSongRecord:
    """Sample-rate / channel normalisation only (no slicing, trimming, filtering or loudness)."""
    decoded = decode_audio(path, ffmpeg=ffmpeg)
    samples = decoded.samples
    if samples.shape[0] == 0 or not np.isfinite(samples).all():
        raise AudioDecodeError(f"test song {rel}: empty or non-finite audio")
    x = resample(to_mono(samples), decoded.sample_rate, sr, quality).astype(np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    gain = 1.0
    if peak * PCM16_SCALE > PCM16_MAX:
        gain = (PCM16_MAX / PCM16_SCALE) / peak
        x = x * gain
    name = f"{safe_stem(Path(rel).with_suffix('').as_posix())}-{source_sha256[:10]}.wav"
    target = ensure_within(out_dir, name)
    # The fixed test set only protects int16 full scale; it must not be loudness- or peak-normalised.
    pcm = write_pcm16_wav(target, x, sr, peak_ceiling_dbfs=0.0)
    clipped = np.max(np.abs(samples), axis=1) >= clip_level
    return TestSongRecord(
        source=rel,
        source_sha256=source_sha256,
        decoded_sha256=decoded_audio_sha256(decoded),
        path=name,
        sha256=sha256_file(target),
        sample_rate_in=decoded.sample_rate,
        channels_in=int(samples.shape[1]),
        num_samples_in=int(samples.shape[0]),
        num_samples=int(pcm.shape[0]),
        expected_num_samples=round(samples.shape[0] * sr / decoded.sample_rate),
        anti_clip_gain_db=round(20 * math.log10(gain), 4),
        duration_sec=round(pcm.shape[0] / sr, 4),
        clipping_ratio_in=round(float(np.mean(clipped)), 6),
    )


# ---------------------------------------------------------------------------
# Discovery & orchestration
# ---------------------------------------------------------------------------


def discover_audio_files(root: str | os.PathLike[str], extensions: Sequence[str]) -> list[tuple[str, Path]]:
    """Sorted ``(relative posix path, absolute path)`` of audio files under ``root``.

    Hidden files/directories (``.DS_Store``, AppleDouble ``._x.wav``) are skipped, directory
    symlinks are not followed and file symlinks must resolve inside ``root`` (fail-closed).
    """
    base = Path(root).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"audio directory not found: {Path(root).name}")
    allowed = {ext.lower().lstrip(".") for ext in extensions}
    found: list[tuple[str, Path]] = []
    for directory, subdirs, files in os.walk(base, followlinks=False):
        subdirs[:] = sorted(d for d in subdirs if not d.startswith("."))
        for name in sorted(files):
            if name.startswith(".") or Path(name).suffix.lower().lstrip(".") not in allowed:
                continue
            candidate = Path(directory) / name
            ensure_within(base, candidate)
            found.append((candidate.relative_to(base).as_posix(), candidate))
    return sorted(found)


def duration_stats(durations: Sequence[float], edges: Sequence[float]) -> dict[str, Any]:
    if not durations:
        return {"count": 0, "total_sec": 0.0}
    values = np.asarray(durations, dtype=np.float64)
    counts, _ = np.histogram(values, bins=np.asarray(edges, dtype=np.float64))
    labels = [f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)]
    return {
        "count": int(values.size),
        "total_sec": round(float(values.sum()), 3),
        "min_sec": round(float(values.min()), 3),
        "max_sec": round(float(values.max()), 3),
        "mean_sec": round(float(values.mean()), 3),
        "p50_sec": round(float(np.median(values)), 3),
        "histogram": dict(zip(labels, (int(c) for c in counts), strict=True)),
    }


def _library_versions() -> dict[str, str]:
    import pydantic
    import scipy

    return {
        "ddsp_auto_trainer": __version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "soxr": soxr.__version__,
        "pyloudnorm": getattr(pyloudnorm, "__version__", "unknown"),
        "soundfile": sf.__version__,
        "libsndfile": sf.__libsndfile_version__,
        "parselmouth": parselmouth.VERSION,
        "pydantic": pydantic.VERSION,
    }


def _code_sha256() -> str:
    """SHA-256 of every packaged ``.py`` file (deterministic provenance of the dataset builder)."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _lock_sha256() -> str | None:
    """SHA-256 of the repository ``uv.lock`` (``None`` if the builder runs outside a checkout)."""
    lock = Path(__file__).resolve().parents[2] / "uv.lock"
    return sha256_file(lock) if lock.is_file() else None


@dataclass
class DatasetBuildResult:
    out_dir: Path
    manifest: dict[str, Any]
    qc_report: dict[str, Any]

    @property
    def n_train(self) -> int:
        return sum(1 for f in self.manifest["files"] if f["split"] == "train")

    @property
    def n_val(self) -> int:
        return sum(1 for f in self.manifest["files"] if f["split"] == "val")


def build_dataset(
    audio: AudioSection,
    qc: QCSection,
    split: SplitSection,
    *,
    input_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    test_dir: str | os.PathLike[str] | None = None,
    project: str = "",
    ffmpeg: str | None = None,
    config_fingerprint: str | None = None,
    group_by_stem: bool = False,
) -> DatasetBuildResult:
    """Build ``out_dir/{train,val}/audio``, ``out_dir/test_singing/audio`` and the reports.

    ``out_dir`` must not exist (or be empty); everything is built in a sibling staging directory
    and renamed into place only on success. Accepted slices are written to disk as soon as their
    source is processed (bounded memory) and moved into their split afterwards.
    """
    target = Path(out_dir)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"dataset output directory already exists and is not empty: {target.name}")
    sources = discover_audio_files(input_dir, audio.extensions)
    if not sources:
        raise FileNotFoundError("no audio files found in the training input directory")
    tests = discover_audio_files(test_dir, audio.extensions) if test_dir is not None else []
    if test_dir is not None and not tests:
        raise FileNotFoundError(
            "test_singing_dir is configured but contains no usable singing tracks; "
            "provide the fixed dry-vocal test set or remove paths.test_singing_dir"
        )
    if test_dir is not None and isinstance(split.val_count, dict):
        missing = split.val_count.keys() - {rel.partition("/")[0] for rel, _ in tests}
        if missing:
            raise FileNotFoundError(
                f"test_singing_dir has no fixed singing tracks for: {', '.join(sorted(missing))}"
            )
    test_hashes = {rel: sha256_file(path) for rel, path in tests}
    test_hash_set = set(test_hashes.values())

    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial-", dir=target.parent))
    pool = staging / "_pool"
    pool.mkdir(parents=True)
    try:
        # 1) Fixed singing test set first: it must be complete and valid (fail-closed).
        test_records = []
        test_decoded_hashes: set[str] = set()
        for rel, path in tests:
            record = process_test_song(
                path,
                rel,
                test_hashes[rel],
                staging / "test_singing" / "audio",
                sr=audio.sampling_rate,
                quality=audio.resample_quality,
                clip_level=qc.clip_level,
                ffmpeg=ffmpeg,
            ).to_dict()
            record["path"] = f"test_singing/audio/{record['path']}"
            test_records.append(record)
            test_decoded_hashes.add(record["decoded_sha256"])
        if test_dir is not None and not test_records:
            raise AudioDecodeError("test_singing_dir produced no usable singing tracks")

        # 2) Training sources -> QC'd slices written to the pool.
        source_records: list[SourceRecord] = []
        all_slices: list[SliceRecord] = []
        dropped_segments: list[dict[str, Any]] = []
        seen: dict[str, str] = {}
        seen_decoded: dict[str, str] = {}
        for number, (rel, path) in enumerate(sources, start=1):
            digest = sha256_file(path)
            stem = safe_stem(Path(rel).with_suffix("").as_posix())
            # Recording-level grouping keeps re-encoded/segmented copies of one performance in
            # the same split; the default adds the content hash so unrelated same-named files
            # are not forced together.
            group = stem if group_by_stem else f"{stem}-{digest[:10]}"
            if digest in seen:
                source_records.append(
                    SourceRecord(
                        rel,
                        digest,
                        group,
                        "rejected",
                        [RejectReason.DUPLICATE_SOURCE.value],
                        {"duplicate_of": seen[digest]},
                    )
                )
                continue
            seen[digest] = rel
            if digest in test_hash_set:
                source_records.append(
                    SourceRecord(rel, digest, group, "rejected", [RejectReason.TEST_SET_OVERLAP.value])
                )
                continue
            record, slices, dropped = process_training_source(
                path, rel, digest, audio, qc, ffmpeg=ffmpeg, group=group
            )
            decoded_digest = record.info.get("decoded_sha256")
            if record.status == "ok" and isinstance(decoded_digest, str):
                if decoded_digest in test_decoded_hashes:
                    record.status = "rejected"
                    record.reasons = [RejectReason.TEST_SET_OVERLAP.value]
                    record.info["decoded_duplicate_of"] = "test_singing"
                    source_records.append(record)
                    continue
                if decoded_digest in seen_decoded:
                    record.status = "rejected"
                    record.reasons = [RejectReason.DUPLICATE_SOURCE.value]
                    record.info["decoded_duplicate_of"] = seen_decoded[decoded_digest]
                    source_records.append(record)
                    continue
                seen_decoded[decoded_digest] = rel
            for item in slices:
                if item.accepted and item.audio is not None:
                    write_pcm16_wav(
                        pool / f"{item.slice_id}.wav",
                        item.audio,
                        item.sample_rate,
                        peak_ceiling_dbfs=audio.peak_ceiling_dbfs,
                    )
                item.audio = None
            source_records.append(record)
            all_slices.extend(slices)
            dropped_segments.extend(dropped)
            if number % 50 == 0:
                log.info("processed %d/%d sources", number, len(sources))

        # 3) Deterministic source-grouped split, then move pool files into place.
        plan = assign_splits(all_slices, split.val_count, split.seed)
        membership = {**dict.fromkeys(plan.train, "train"), **dict.fromkeys(plan.val, "val")}
        files: list[dict[str, Any]] = []
        for item in all_slices:
            if not item.accepted:
                continue
            pooled = pool / f"{item.slice_id}.wav"
            item.split = membership.get(item.slice_id)
            if item.split is None:  # defensive: every accepted slice must belong to a split
                pooled.unlink()
                continue
            rel_path = f"{item.split}/audio/{item.slice_id}.wav"
            dest = ensure_within(staging, rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            pooled.replace(dest)
            item.path, item.sha256 = rel_path, sha256_file(dest)
            num_samples = item.end_sample - item.start_sample
            files.append(
                {
                    "path": rel_path,
                    "split": item.split,
                    "sha256": item.sha256,
                    "bytes": dest.stat().st_size,
                    "num_samples": num_samples,
                    "duration_sec": round(num_samples / item.sample_rate, 4),
                    "source": item.source,
                    "group": item.group,
                    "start_sample": item.start_sample,
                    "end_sample": item.end_sample,
                    "start_sec": round(item.start_sample / item.sample_rate, 4),
                    "end_sec": round(item.end_sample / item.sample_rate, 4),
                }
            )
        pool.rmdir()
        files.sort(key=lambda f: f["path"])

        # 4) Reports.
        edges = list(np.linspace(audio.min_duration_sec, audio.max_duration_sec, 5))
        sources_with_slices = {s.source for s in all_slices}
        reason_counts = Counter(reason for s in all_slices for reason in s.reasons)
        reason_counts.update(d["reason"] for d in dropped_segments)
        reason_counts.update(
            reason for r in source_records if r.source not in sources_with_slices for reason in r.reasons
        )
        params = {
            "audio": audio.model_dump(mode="json"),
            "qc": qc.model_dump(mode="json"),
            "split": split.model_dump(mode="json"),
            "no_f0_ratio": NO_F0_RATIO,
            "f0_time_step": F0_TIME_STEP,
        }
        listing = "".join(f"{f['path']}\t{f['sha256']}\n" for f in files)
        listing += "".join(
            f"{t['path']}\t{t['sha256']}\n" for t in sorted(test_records, key=lambda t: t["path"])
        )
        manifest = {
            "schema_version": 1,
            "project": project,
            "generator": _library_versions(),
            "format": {
                "sample_rate": audio.sampling_rate,
                "channels": 1,
                "subtype": audio.output_subtype,
                "container": "WAV",
            },
            "params": params,
            "provenance": {
                "code_sha256": _code_sha256(),
                "lock_sha256": _lock_sha256(),
                "config_sha256": config_fingerprint,
                "ffmpeg_version": ffmpeg_version(ffmpeg),
            },
            "sources": [
                {
                    "source": r.source,
                    "sha256": r.sha256,
                    "decoded_sha256": r.info.get("decoded_sha256"),
                    "group": r.group,
                    "status": r.status,
                    "reasons": list(r.reasons),
                }
                for r in source_records
            ],
            "split": {
                "strategy": plan.strategy,
                "seed": split.seed,
                "val_count_requested": (
                    split.val_count if isinstance(split.val_count, int) else sum(split.val_count.values())
                ),
                "val_count": len(plan.val),
                "val_groups": plan.val_groups,
                "excluded_slices": plan.excluded,
                "notes": plan.notes,
            },
            "files": files,
            "test_singing": sorted(test_records, key=lambda t: t["path"]),
            "stats": {
                "train": duration_stats([f["duration_sec"] for f in files if f["split"] == "train"], edges),
                "val": duration_stats([f["duration_sec"] for f in files if f["split"] == "val"], edges),
                "test_singing": {
                    "count": len(test_records),
                    "total_sec": round(sum(t["duration_sec"] for t in test_records), 3),
                },
            },
            "content_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        }
        qc_report = {
            "schema_version": 1,
            "project": project,
            "params": params,
            "summary": {
                "sources_total": len(source_records),
                "sources_rejected": sum(1 for r in source_records if r.status != "ok"),
                "slices_total": len(all_slices),
                "slices_accepted": sum(1 for s in all_slices if s.accepted),
                "slices_rejected": sum(1 for s in all_slices if not s.accepted),
                "segments_dropped_too_short": len(dropped_segments),
                "rejections_by_reason": dict(sorted(reason_counts.items())),
                "train": sum(1 for f in files if f["split"] == "train"),
                "val": sum(1 for f in files if f["split"] == "val"),
                "test_singing": len(test_records),
            },
            "sources": [
                {
                    "source": r.source,
                    "sha256": r.sha256,
                    "group": r.group,
                    "status": r.status,
                    "reasons": r.reasons,
                    **r.info,
                }
                for r in source_records
            ],
            "slices": [s.to_dict() for s in all_slices],
            "dropped_segments": dropped_segments,
        }
        dump_json_safely(manifest, staging / MANIFEST_NAME)
        dump_json_safely(qc_report, staging / QC_REPORT_NAME)
        if target.exists():
            target.rmdir()
        staging.replace(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    log.info(
        "dataset ready: %d train / %d val / %d test songs, %d slices rejected",
        qc_report["summary"]["train"],
        qc_report["summary"]["val"],
        len(test_records),
        qc_report["summary"]["slices_rejected"],
    )
    return DatasetBuildResult(out_dir=target, manifest=manifest, qc_report=qc_report)


def build_dataset_for_project(config: ProjectConfig, paths: ResolvedPaths) -> DatasetBuildResult:
    return build_dataset(
        config.audio,
        config.qc,
        config.split,
        input_dir=paths.raw_audio_dir,
        out_dir=paths.dataset_dir,
        test_dir=paths.test_singing_dir,
        project=config.project.name,
        config_fingerprint=config.fingerprint(),
        group_by_stem=bool(config.data.group_by_stem),
    )
