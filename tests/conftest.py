"""Shared fixtures: deterministic synthetic voice audio + runtime-generated fake credentials.

AGENTS.md forbids credentials in test fixtures: every token-shaped string used by the tests is
assembled at runtime from obviously fake material (``fake_token``), never stored as a literal.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
DDSP_SVC_COMMIT = "6f3baa7f264a38b22ab60389719f1f7432c99964"


def fake_token(kind: str) -> str:
    """Token-shaped but obviously fake values (built at runtime, never committed as literals)."""
    filler = "FakeTestValue0123456789"
    tokens = {
        "hf": "hf" + "_" + (filler * 2)[:34],
        "kaggle_new": "KGAT" + "_" + (filler * 2)[:32],
        "kaggle_legacy": "0f" * 16,
        "sk": "sk" + "-" + ("0123456789abcdef" * 2),
        "github": "ghp" + "_" + (filler * 2)[:36],
        "aws": "AKIA" + "FAKE0123456789AB",
        "jwt": "eyJ" + "hbGciOiJIUzI1" + "." + "eyJzdWIiOiJ0ZXN0" + "." + "c2lnbmF0dXJlZmFrZQ",
    }
    return tokens[kind]


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def clean_secret_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove real credentials from the environment so tests are hermetic."""
    for name in list(os.environ):
        upper = name.upper()
        if any(
            word in upper for word in ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "KAGGLE_KEY", "ACCESS_KEY")
        ):
            monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# Synthetic audio
# ---------------------------------------------------------------------------


def harmonic_tone(
    duration: float,
    sr: int,
    f0: float = 220.0,
    *,
    vibrato_semitones: float = 0.3,
    vibrato_hz: float = 5.5,
    n_harmonics: int = 24,
    amplitude: float = 0.3,
    seed: int = 0,
    noise_db: float = -60.0,
) -> np.ndarray:
    """Voice-like harmonic tone with vibrato, spectral tilt, smooth envelope and a noise floor."""
    rng = np.random.default_rng(seed)
    n = round(duration * sr)
    t = np.arange(n) / sr
    f0_curve = f0 * 2.0 ** (vibrato_semitones * np.sin(2 * np.pi * vibrato_hz * t) / 12.0)
    phase = 2 * np.pi * np.cumsum(f0_curve) / sr
    out = np.zeros(n)
    for k in range(1, n_harmonics + 1):
        if k * f0 * 1.05 >= sr / 2:
            break
        formant = (
            1.0
            + 1.5 * np.exp(-((((k * f0) - 800.0) / 300.0) ** 2))
            + np.exp(-((((k * f0) - 2500.0) / 500.0) ** 2))
        )
        out += formant / k * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    ramp = min(n // 4, round(0.03 * sr))
    envelope = np.ones(n)
    if ramp > 0:
        envelope[:ramp] = np.linspace(0, 1, ramp)
        envelope[-ramp:] = np.linspace(1, 0, ramp)
    out = amplitude * out / (np.max(np.abs(out)) + 1e-12) * envelope
    return out + 10 ** (noise_db / 20) * rng.standard_normal(n)


def silence(duration: float, sr: int, *, noise_db: float = -70.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 10 ** (noise_db / 20) * rng.standard_normal(round(duration * sr))


def utterance(sr: int, layout: list[tuple[str, float]], *, f0: float = 220.0, seed: int = 0) -> np.ndarray:
    """Concatenate ('v', seconds) voiced phrases and ('s', seconds) silences."""
    parts = []
    for index, (kind, seconds) in enumerate(layout):
        if kind == "v":
            parts.append(harmonic_tone(seconds, sr, f0 * (1 + 0.05 * (index % 3)), seed=seed + index))
        else:
            parts.append(silence(seconds, sr, seed=seed + 100 + index))
    return np.concatenate(parts)


def write_audio(path: Path, data: np.ndarray, sr: int, subtype: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, data, sr, subtype=subtype)
    return path


@pytest.fixture
def make_audio() -> Callable[..., Path]:
    return write_audio


def ffmpeg_available() -> bool:
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, check=False).returncode == 0
    except OSError:
        return False
