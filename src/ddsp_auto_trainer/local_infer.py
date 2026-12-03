"""Local/remote singing inference built on the official DDSP-SVC 6.3 modules.

Long songs are split at low-energy points (and hard-capped) into overlapping
chunks; each chunk is converted independently and the pieces are merged with a
linear crossfade, which bounds GPU memory without the OOM risk of the official
``batch_infer.py`` whole-song path.

Every song gets a deterministic seed derived from ``(seed, song relative path)``
inside a ``torch.random.fork_rng`` block, so RectifiedFlow's stochastic sampling
is reproducible and independent of song order or of any other checkpoint run in
the same process.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .security import dump_json_safely

log = logging.getLogger(__name__)

DEFAULT_MAX_CHUNK_SEC = 30.0
DEFAULT_OVERLAP_MS = 50.0
DEFAULT_WINDOW_MS = 40.0
DEFAULT_HOP_MS = 10.0
#: Full-scale threshold for the *pre-gain* clipping diagnostic of the raw model output.
SYNTHESIS_CLIP_LEVEL = 1.0

_DDSP_PACKAGE_ROOTS = (
    "reflow",
    "ddsp",
    "encoder",
    "nsf_hifigan",
    "logger",
    "optimizer",
    "slicer",
)


class InferenceError(RuntimeError):
    """Inference cannot run safely (bad checkpoint, unsafe or unreadable audio)."""


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class InferenceExtractors:
    f0: Any
    volume: Any
    units: Any
    device: str


# ---------------------------------------------------------------------------
# Deterministic chunk planning
# ---------------------------------------------------------------------------


def _rms_db(audio: np.ndarray, sample_rate: int, window_ms: float, hop_ms: float) -> np.ndarray:
    window = max(1, round(sample_rate * window_ms / 1000.0))
    hop = max(1, round(sample_rate * hop_ms / 1000.0))
    if audio.size == 0:
        return np.zeros(0, dtype=np.float64)
    if audio.size < window:
        audio = np.pad(audio, (0, window - audio.size))
    frames = 1 + (audio.size - window) // hop
    squared = np.concatenate(([0.0], np.cumsum(audio.astype(np.float64) ** 2)))
    starts = np.arange(frames, dtype=np.int64) * hop
    means = (squared[starts + window] - squared[starts]) / float(window)
    return 10.0 * np.log10(means + 1e-24)


def _quietest_point(
    db: np.ndarray, start_frame: int, end_frame: int, *, default_sample: int, hop: int
) -> int:
    start_frame = max(0, start_frame)
    end_frame = min(len(db), end_frame)
    if end_frame <= start_frame:
        return default_sample
    index = int(np.argmin(db[start_frame:end_frame])) + start_frame
    return int(index * hop)


def plan_chunks(
    num_samples: int,
    sample_rate: int,
    *,
    rms_db: np.ndarray | None = None,
    threshold_db: float = -40.0,
    min_silence_ms: float = 300.0,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    overlap_ms: float = DEFAULT_OVERLAP_MS,
    min_chunk_sec: float = 0.25,
) -> list[Chunk]:
    """Plan overlapping chunks covering ``[0, num_samples)`` deterministically."""
    if num_samples <= 0:
        raise InferenceError("audio is empty")
    if max_chunk_sec <= 0 or overlap_ms < 0:
        raise InferenceError("invalid chunking parameters")
    hop = max(1, round(sample_rate * DEFAULT_HOP_MS / 1000.0))
    max_len = max(hop, round(max_chunk_sec * sample_rate))
    overlap = round(overlap_ms * sample_rate / 1000.0)
    if num_samples <= max_len:
        return [Chunk(0, num_samples)]
    if rms_db is None:
        raise InferenceError("rms_db is required for audio longer than one chunk")
    if rms_db.size == 0:
        raise InferenceError("RMS envelope is empty")

    splits: list[int] = []
    silent_frames = np.flatnonzero(rms_db < threshold_db)
    min_silence_frames = max(1, round(min_silence_ms / DEFAULT_HOP_MS))
    if silent_frames.size:
        runs: list[tuple[int, int]] = []
        run_start = int(silent_frames[0])
        previous = int(silent_frames[0])
        for value in silent_frames[1:]:
            value = int(value)
            if value != previous + 1:
                runs.append((run_start, previous))
                run_start = value
            previous = value
        runs.append((run_start, previous))
        for run_start, run_end in runs:
            if run_end - run_start + 1 < min_silence_frames:
                continue
            split = _quietest_point(rms_db, run_start, run_end + 1, default_sample=run_start * hop, hop=hop)
            if hop <= split <= num_samples - hop:
                splits.append(split)

    # Cover with hard splits at quiet points near the max chunk length.
    boundaries: list[int] = []
    position = 0
    for split in sorted(set(splits)):
        if split <= position:
            continue
        while split - position > max_len:
            target = min(position + max_len, num_samples)
            search_start = max(position + max_len // 2, target - max_len // 4)
            candidate = _quietest_point(
                rms_db,
                search_start // hop,
                target // hop + 1,
                default_sample=target,
                hop=hop,
            )
            candidate = min(max(candidate, position + hop), num_samples)
            boundaries.append(candidate)
            position = candidate
        boundaries.append(split)
        position = split
    while num_samples - position > max_len:
        target = position + max_len
        candidate = _quietest_point(
            rms_db,
            (target - max_len // 4) // hop,
            target // hop + 1,
            default_sample=target,
            hop=hop,
        )
        candidate = min(max(candidate, position + hop), num_samples)
        boundaries.append(candidate)
        position = candidate
    boundaries.append(num_samples)
    boundaries = sorted(set(boundaries))

    spans: list[tuple[int, int]] = []
    previous = 0
    for boundary in boundaries:
        if boundary - previous >= int(min_chunk_sec * sample_rate):
            spans.append((previous, boundary))
            previous = boundary
    if previous < num_samples:
        if spans:
            spans[-1] = (spans[-1][0], num_samples)
        else:
            spans = [(0, num_samples)]

    chunks: list[Chunk] = []
    for index, (start, end) in enumerate(spans):
        left = start if index == 0 else max(0, start - overlap)
        right = end if index == len(spans) - 1 else min(num_samples, end + overlap)
        chunks.append(Chunk(left, right))
    return chunks


def merge_chunks(pieces: Sequence[tuple[Chunk, np.ndarray]], total_samples: int) -> np.ndarray:
    """Place chunk audio at its absolute offset and linearly crossfade overlaps."""
    result = np.zeros(total_samples, dtype=np.float64)
    previous_end = 0
    for index, (chunk, audio) in enumerate(pieces):
        if audio.ndim > 1:
            audio = audio.mean(axis=1) if audio.shape[0] > audio.shape[1] else audio.mean(axis=0)
        expected = chunk.length
        if audio.size < expected:
            audio = np.pad(audio, (0, expected - audio.size))
        audio = np.asarray(audio[:expected], dtype=np.float64)
        if index == 0:
            result[chunk.start : chunk.end] = audio
        else:
            overlap = max(0, min(previous_end - chunk.start, audio.size))
            if overlap:
                fade = np.linspace(0.0, 1.0, overlap, endpoint=True)
                result[chunk.start : chunk.start + overlap] = (
                    result[chunk.start : chunk.start + overlap] * (1.0 - fade) + audio[:overlap] * fade
                )
            remainder_start = chunk.start + overlap
            remainder = audio[overlap : overlap + max(0, chunk.end - remainder_start)]
            result[remainder_start : remainder_start + remainder.size] = remainder
        previous_end = max(previous_end, chunk.end)
    return result


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------


def load_audio(path: str | os.PathLike[str], sample_rate: int) -> np.ndarray:
    import librosa

    try:
        audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    except Exception as exc:
        raise InferenceError(f"failed to decode {Path(path).name}: {exc}") from exc
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise InferenceError(f"{Path(path).name}: empty or non-finite audio")
    return audio


def write_audio(path: str | os.PathLike[str], audio: np.ndarray, sample_rate: int) -> Path:
    import soundfile as sf

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    sf.write(str(target), np.clip(audio, -1.0, 1.0), sample_rate, subtype="PCM_16")
    return target


# ---------------------------------------------------------------------------
# Official DDSP-SVC imports
# ---------------------------------------------------------------------------


def _git(args: list[str], cwd: Path) -> str:
    import shutil

    git = shutil.which("git")
    if not git:
        raise InferenceError("git executable not found on PATH")
    completed = subprocess.run(
        [git, *args], cwd=str(cwd), capture_output=True, text=True, check=False, timeout=120
    )
    if completed.returncode != 0:
        raise InferenceError(f"git {' '.join(args)} failed: {completed.stderr.strip()[-1000:]}")
    return completed.stdout.strip()


def verify_checkout(checkout: str | os.PathLike[str], commit: str | None = None) -> Path:
    root = Path(checkout).resolve()
    if not (root / ".git").is_dir():
        raise InferenceError(f"not a DDSP-SVC git checkout: {root}")
    if commit is not None:
        head = _git(["rev-parse", "HEAD"], root)
        if head != commit:
            raise InferenceError(f"DDSP-SVC checkout is at {head}, expected pinned {commit}")
        if _git(["status", "--porcelain", "--untracked-files=no"], root):
            raise InferenceError("DDSP-SVC checkout has tracked modifications")
    return root


def _module_inside(module: Any, root: Path) -> bool:
    locations = []
    if getattr(module, "__file__", None):
        locations = [Path(module.__file__).resolve()]
    elif getattr(module, "__path__", None):
        locations = [Path(entry).resolve() for entry in module.__path__]
    return bool(locations) and all(location.is_relative_to(root) for location in locations)


@contextlib.contextmanager
def official_modules(
    checkout: str | os.PathLike[str], *, commit: str | None = None
) -> Iterator[SimpleNamespace]:
    """Import the official classes from the pinned checkout, isolating them on exit."""
    import importlib

    root = verify_checkout(checkout, commit)
    for name in list(sys.modules):
        if name.split(".", 1)[0] in _DDSP_PACKAGE_ROOTS:
            module = sys.modules[name]
            if not _module_inside(module, root):
                raise InferenceError(f"module {name!r} is already imported from elsewhere")
            del sys.modules[name]
    root_str = str(root)
    sys.path.insert(0, root_str)
    try:
        vocoder = importlib.import_module("reflow.vocoder")
        ddsp_vocoder = importlib.import_module("ddsp.vocoder")
        for module in (vocoder, ddsp_vocoder):
            if not _module_inside(module, root):
                raise InferenceError(f"{module.__name__} did not load from the pinned checkout")
        yield SimpleNamespace(
            Vocoder=vocoder.Vocoder,
            Unit2Wav=vocoder.Unit2Wav,
            F0_Extractor=ddsp_vocoder.F0_Extractor,
            Volume_Extractor=ddsp_vocoder.Volume_Extractor,
            Units_Encoder=ddsp_vocoder.Units_Encoder,
            checkout=root,
        )
    finally:
        stale = [
            name
            for name, module in list(sys.modules.items())
            if name.split(".", 1)[0] in _DDSP_PACKAGE_ROOTS or _module_inside(module, root)
        ]
        with contextlib.suppress(ValueError):
            sys.path.remove(root_str)
        for name in stale:
            sys.modules.pop(name, None)


def load_extractors(spec: Mapping[str, Any], modules: SimpleNamespace, *, device: str) -> InferenceExtractors:
    data = spec["data"]
    paths = spec["pretrain_paths"]
    extractors = InferenceExtractors(
        f0=modules.F0_Extractor(
            str(data["f0_extractor"]),
            int(data["sampling_rate"]),
            int(data["block_size"]),
            float(data["f0_min"]),
            float(data["f0_max"]),
        ),
        volume=modules.Volume_Extractor(int(data["block_size"]), int(data["volume_smooth_size"])),
        units=modules.Units_Encoder(
            str(data["encoder"]),
            str(paths["encoder_ckpt"]),
            int(data["encoder_sample_rate"]),
            int(data["encoder_hop_size"]),
            device=device,
        ),
        device=device,
    )
    return extractors


def build_model(spec: Mapping[str, Any], modules: SimpleNamespace, *, device: str) -> tuple[Any, Any]:
    data = spec["data"]
    model_spec = spec["model"]
    vocoder = modules.Vocoder(
        str(spec["pretrain_paths"]["vocoder_type"]),
        str(spec["pretrain_paths"]["vocoder_ckpt"]),
        device=device,
    )
    network = modules.Unit2Wav(
        int(data["sampling_rate"]),
        int(data["block_size"]),
        int(model_spec["win_length"]),
        int(data["encoder_out_channels"]),
        int(model_spec["n_spk"]),
        bool(model_spec["use_norm"]),
        bool(model_spec["use_attention"]),
        bool(model_spec["use_pitch_aug"]),
        vocoder.dimension,
        int(model_spec["n_aux_layers"]),
        int(model_spec["n_aux_chans"]),
        int(model_spec["n_layers"]),
        int(model_spec["n_chans"]),
    )
    return network.to(device), vocoder


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def checkpoint_state(path: str | os.PathLike[str]) -> dict[str, Any]:
    import torch

    target = Path(path)
    if not target.is_file():
        raise InferenceError(f"checkpoint not found: {target.name}")
    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise InferenceError(f"{target.name} is not a weights_only-safe checkpoint: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise InferenceError(f"{target.name} has no model state dict")
    return payload


def _segment_audio(
    audio: np.ndarray,
    *,
    model: Any,
    vocoder: Any,
    extractors: InferenceExtractors,
    sample_rate: int,
    block_size: int,
    infer_step: int,
    method: str,
    t_start: float,
    key_shift: float,
) -> np.ndarray:
    import torch

    audio_t = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0).to(extractors.device)
    with torch.no_grad():
        units = extractors.units.encode(audio_t, sample_rate, block_size)
        f0 = np.asarray(extractors.f0.extract(audio, uv_interp=True), dtype=np.float64).reshape(-1)
        volume = np.asarray(extractors.volume.extract(audio), dtype=np.float64).reshape(-1)
        frames = min(int(units.size(1)), f0.size, volume.size)
        if frames <= 0:
            return np.zeros(audio.size, dtype=np.float64)
        units = units[:, :frames]
        f0 = f0[:frames]
        if not np.any(f0 > 0):
            f0 = np.zeros(frames)
        else:
            voiced = f0 > 0
            if not voiced.all():
                f0[~voiced] = np.interp(np.flatnonzero(~voiced), np.flatnonzero(voiced), f0[voiced])
        f0 = f0 * float(2.0 ** (key_shift / 12.0))
        f0_t = torch.from_numpy(f0.astype(np.float32)).view(1, -1, 1).to(extractors.device)
        volume_t = torch.from_numpy(volume[:frames].astype(np.float32)).view(1, -1, 1).to(extractors.device)
        spk_id = torch.ones((1, 1), dtype=torch.long, device=extractors.device)
        aug_shift = torch.zeros((1, 1), dtype=torch.float32, device=extractors.device)
        mel = model(
            units,
            f0_t,
            volume_t,
            spk_id,
            aug_shift=aug_shift,
            vocoder=vocoder,
            infer=True,
            infer_step=infer_step,
            method=method,
            t_start=t_start,
        )
        wav = vocoder.infer(mel, f0_t)
    return wav.squeeze().detach().cpu().numpy().astype(np.float64)


def synthesize_audio(
    audio: np.ndarray,
    *,
    model: Any,
    vocoder: Any,
    extractors: InferenceExtractors,
    sample_rate: int,
    block_size: int,
    infer_step: int,
    method: str,
    t_start: float,
    key_shift: float,
    seed: int,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
) -> np.ndarray:
    """Convert one song deterministically (per-song RNG fork, chunked, crossfaded)."""
    import torch

    rms_db = _rms_db(audio, sample_rate, DEFAULT_WINDOW_MS, DEFAULT_HOP_MS)
    chunks = plan_chunks(audio.size, sample_rate, rms_db=rms_db, max_chunk_sec=max_chunk_sec)
    devices = list(range(torch.cuda.device_count())) if str(extractors.device).startswith("cuda") else []
    pieces: list[tuple[Chunk, np.ndarray]] = []
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.random.fork_rng(devices=devices, enabled=True):
            torch.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed_all(seed)
            for index, chunk in enumerate(chunks):
                log.debug("synthesizing chunk %d/%d [%d:%d]", index + 1, len(chunks), chunk.start, chunk.end)
                piece = _segment_audio(
                    audio[chunk.start : chunk.end],
                    model=model,
                    vocoder=vocoder,
                    extractors=extractors,
                    sample_rate=sample_rate,
                    block_size=block_size,
                    infer_step=infer_step,
                    method=method,
                    t_start=t_start,
                    key_shift=key_shift,
                )
                pieces.append((chunk, piece))
    finally:
        model.train(was_training)
    return merge_chunks(pieces, audio.size)


def synthesis_metrics_path(destination: str | os.PathLike[str]) -> Path:
    """Sidecar JSON path paired with a synthesized ``*.wav`` output."""
    return Path(destination).with_suffix(".json")


def synthesis_clipping_metrics(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Measure clipping on the raw float waveform *before* any peak normalization."""
    data = np.asarray(audio, dtype=np.float64).reshape(-1)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    return {
        "schema_version": 1,
        "sample_rate": int(sample_rate),
        "pre_gain_clip_ratio": float(np.mean(np.abs(data) >= SYNTHESIS_CLIP_LEVEL)) if data.size else None,
        "raw_peak": peak,
        "raw_peak_dbfs": float(20.0 * np.log10(peak)) if peak > 0 else None,
        "peak_normalized": bool(peak > 1.0),
    }


def synthesize_song_file(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    model: Any,
    vocoder: Any,
    extractors: InferenceExtractors,
    spec: Mapping[str, Any],
    seed: int,
    key_shift: float | None = None,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
) -> Path:
    data = spec["data"]
    infer = spec.get("infer") or {}
    if key_shift is None:
        key_shift = float(infer.get("key_shift", 0.0))
    audio = load_audio(source, int(data["sampling_rate"]))
    result = synthesize_audio(
        audio,
        model=model,
        vocoder=vocoder,
        extractors=extractors,
        sample_rate=int(data["sampling_rate"]),
        block_size=int(data["block_size"]),
        infer_step=int(infer.get("infer_step", 50)),
        method=str(infer.get("method", "euler")),
        t_start=float(infer.get("t_start", spec["model"].get("t_start", 0.0))),
        key_shift=float(key_shift),
        seed=seed,
        max_chunk_sec=max_chunk_sec,
    )
    sample_rate = int(data["sampling_rate"])
    metrics = synthesis_clipping_metrics(result, sample_rate)
    target = write_audio(destination, result, sample_rate)
    dump_json_safely(metrics, synthesis_metrics_path(target), context="synthesis metrics")
    return target


def synthesize_songs(
    songs: Sequence[str | os.PathLike[str]],
    *,
    output_dir: str | os.PathLike[str],
    model: Any,
    vocoder: Any,
    extractors: InferenceExtractors,
    spec: Mapping[str, Any],
    device: str,
    seed: int,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
) -> list[Path]:
    """Synthesize several songs into ``output_dir`` with a per-song stable seed."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for song in songs:
        song_path = Path(song)
        relative = song_path.name
        song_seed = (
            int.from_bytes(hashlib.sha256(f"{seed}\x1f{relative}".encode()).digest()[:8], "big") & 0x7FFFFFFF
        )
        destination = output / f"{song_path.stem}.wav"
        results.append(
            synthesize_song_file(
                song_path,
                destination,
                model=model,
                vocoder=vocoder,
                extractors=extractors,
                spec=spec,
                seed=song_seed,
                max_chunk_sec=max_chunk_sec,
            )
        )
    return results
