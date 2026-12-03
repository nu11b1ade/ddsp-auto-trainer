"""ddsp-auto-trainer: reproducible, privacy-first DDSP-SVC 6.3 training automation.

Core modules:
    security        secret redaction, private-only policy assertions, path containment,
                    safe archive extraction, static pickle opcode audits for torch checkpoints
    config          strict Pydantic v2 project configuration (configs/projects/<voice>.yaml)
    pretrain        SVCFusion .sf_dlc audit/unpack, official Unit2Wav strict=True compatibility,
                    ContentVec / PC-NSF-HiFiGAN / RMVPE fetch + SHA-256 verification,
                    private Kaggle pretrain dataset staging
    audio_pipeline  deterministic cleaning / resampling / slicing / loudness / QC / split
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("ddsp-auto-trainer")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0+unknown"
