"""Strict Pydantic v2 project configuration (``configs/projects/<voice>.yaml``).

Everything voice-specific lives in the YAML file; code never hardcodes voice names, local
absolute paths or Kaggle usernames. Validation is fail-closed:

* unknown keys are rejected (``extra="forbid"``) so typos cannot silently fall back to defaults;
* credential-like values anywhere in the file are rejected (and never echoed back);
* Kaggle resources are private-only (``kaggle.is_private`` can only be ``true``);
* audio contract: ``sampling_rate == 44100``, 16-bit PCM output, ``min_duration_sec >= 2.5`` and
  ``max_duration_sec >= 2 * min_duration_sec`` (guarantees every voiced span can be partitioned
  into legal slices), training crop ``data.duration <= min_duration_sec - 0.5`` (guards the
  DDSP-SVC ``AudioDataset`` infinite recursion on clips shorter than the crop);
* DDSP-SVC is pinned to the official ``yxlllc/DDSP-SVC`` repo, branch ``6.3``, full commit SHA;
* T4-safe training: ``amp_dtype`` is ``fp16`` or ``fp32`` (``bf16`` is not accepted);
* cloud backend: ``backend`` selects Google Colab (primary, ``colab:``) or Kaggle (standby,
  ``kaggle:``). When omitted it defaults to ``kaggle`` for legacy configs that only define
  ``kaggle:`` and to ``colab`` otherwise. Colab runs are gated by an explicit compute-unit budget.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from ddsp_auto_trainer.security import (
    PathTraversalError,
    SecurityPolicyError,
    assert_no_secrets,
    ensure_within,
    redact,
    scan_for_secrets,
    validate_relative_posix_path,
)

OFFICIAL_DDSP_SVC_REPO = "https://github.com/yxlllc/DDSP-SVC.git"
DDSP_SVC_BRANCH = "6.3"
DDSP_SVC_LOCKED_COMMIT = "6f3baa7f264a38b22ab60389719f1f7432c99964"
REQUIRED_SAMPLING_RATE = 44100
MIN_SLICE_SEC_FLOOR = 2.5
CROP_MARGIN_SEC = 0.5
SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = ("wav", "flac", "mp3", "m4a", "ogg", "opus")
RUNS_DIRNAME = "runs"
MAX_CONFIG_BYTES = 256 * 1024


class ConfigError(ValueError):
    """Invalid project configuration (message is safe to print: no secrets, no input values)."""


class _Strict(BaseModel):
    # hide_input_in_errors: a ValidationError must never echo a (possibly secret) input value.
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )


ProjectName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")]
KaggleSlug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{1,48}[a-z0-9]$")]
GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
LanguageCode = Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}$")]
ValidationSliceCount = Annotated[int, Field(ge=1, le=1000)]


def _check_relative_path(value: str, what: str) -> str:
    try:
        return str(validate_relative_posix_path(value, what=what))
    except PathTraversalError as exc:
        raise ValueError(str(exc)) from None


def _check_input_path(value: str, what: str) -> str:
    if not value or "\x00" in value:
        raise ValueError(f"{what} must be a non-empty path")
    if Path(value).expanduser().is_absolute():
        return value
    return _check_relative_path(value, what)


class ProjectSection(_Strict):
    name: ProjectName
    description: str = Field(default="", max_length=500)


class PathsSection(_Strict):
    #: Raw target-voice corpus. Relative paths are resolved against the repo root; absolute / ``~``
    #: paths are allowed for inputs only.
    raw_audio_dir: str
    #: Fixed singing test set (dry vocals). Optional for data prep, required by evaluation.
    test_singing_dir: str | None = None
    #: All outputs. Must be a relative path under ``runs/`` (gitignored). Default ``runs/<name>``.
    work_dir: str | None = None

    @field_validator("raw_audio_dir")
    @classmethod
    def _raw(cls, value: str) -> str:
        return _check_input_path(value, "paths.raw_audio_dir")

    @field_validator("test_singing_dir")
    @classmethod
    def _test(cls, value: str | None) -> str | None:
        return None if value is None else _check_input_path(value, "paths.test_singing_dir")

    @field_validator("work_dir")
    @classmethod
    def _work(cls, value: str | None) -> str | None:
        if value is None:
            return None
        rel = _check_relative_path(value, "paths.work_dir")
        parts = PurePosixPath(rel).parts
        if parts[0] != RUNS_DIRNAME or len(parts) < 2:
            raise ValueError("paths.work_dir must be a sub-directory of runs/ (outputs are gitignored)")
        return rel


class DDSPSVCSection(_Strict):
    repo_url: str = OFFICIAL_DDSP_SVC_REPO
    branch: Literal["6.3"] = DDSP_SVC_BRANCH
    commit: GitSha = DDSP_SVC_LOCKED_COMMIT

    @field_validator("repo_url")
    @classmethod
    def _official(cls, value: str) -> str:
        normalised = value.rstrip("/")
        if not normalised.endswith(".git"):
            normalised += ".git"
        if normalised != OFFICIAL_DDSP_SVC_REPO:
            raise ValueError(f"ddsp_svc.repo_url must be the official {OFFICIAL_DDSP_SVC_REPO}")
        return normalised


class PretrainSection(_Strict):
    manifest: str = "configs/pretrain_manifest.yaml"
    base_model: str = Field(default="ddsp6.3_6x512_6x1024", pattern=r"^[A-Za-z0-9._-]{1,80}$")

    @field_validator("manifest")
    @classmethod
    def _manifest(cls, value: str) -> str:
        return _check_relative_path(value, "pretrain.manifest")


class AudioSection(_Strict):
    sampling_rate: Literal[44100] = REQUIRED_SAMPLING_RATE
    output_subtype: Literal["PCM_16"] = "PCM_16"
    resample_quality: Literal["HQ", "VHQ"] = "HQ"
    highpass_hz: float = Field(default=40.0, gt=0.0, le=200.0)
    highpass_order: int = Field(default=4, ge=1, le=8)
    silence_threshold_db: float = Field(default=-40.0, ge=-90.0, le=-10.0)
    min_silence_ms: int = Field(default=300, ge=50, le=5000)
    keep_silence_ms: int = Field(default=100, ge=0, le=1000)
    rms_window_ms: float = Field(default=40.0, ge=5.0, le=200.0)
    rms_hop_ms: float = Field(default=10.0, ge=1.0, le=50.0)
    min_duration_sec: float = Field(default=MIN_SLICE_SEC_FLOOR, ge=MIN_SLICE_SEC_FLOOR, le=30.0)
    max_duration_sec: float = Field(default=10.0, gt=0.0, le=60.0)
    max_merge_gap_sec: float = Field(default=1.0, ge=0.0, le=10.0)
    target_lufs: float = Field(default=-18.0, ge=-40.0, le=-6.0)
    peak_ceiling_dbfs: float = Field(default=-1.0, ge=-20.0, le=-0.1)
    extensions: tuple[str, ...] = SUPPORTED_AUDIO_EXTENSIONS

    @field_validator("extensions")
    @classmethod
    def _exts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(sorted({ext.lower().lstrip(".") for ext in value}))
        unknown = sorted(set(cleaned) - set(SUPPORTED_AUDIO_EXTENSIONS))
        if not cleaned or unknown:
            raise ValueError(f"audio.extensions must be a non-empty subset of {SUPPORTED_AUDIO_EXTENSIONS}")
        return cleaned

    @model_validator(mode="after")
    def _ranges(self) -> AudioSection:
        if self.max_duration_sec < 2 * self.min_duration_sec:
            raise ValueError(
                "audio.max_duration_sec must be >= 2 * min_duration_sec so that every long voiced "
                "span can be split into slices inside [min, max]"
            )
        if 2 * self.keep_silence_ms > self.min_silence_ms:
            raise ValueError("audio.keep_silence_ms must be <= min_silence_ms / 2")
        if self.rms_hop_ms > self.rms_window_ms:
            raise ValueError("audio.rms_hop_ms must be <= rms_window_ms")
        return self


class QCSection(_Strict):
    max_clipping_ratio: float = Field(default=0.001, ge=0.0, le=1.0)
    clip_level: float = Field(default=0.999, gt=0.5, le=1.0)
    min_voiced_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    min_peak_dbfs: float = Field(default=-35.0, ge=-90.0, le=0.0)
    f0_floor_hz: float = Field(default=65.0, ge=30.0, le=400.0)
    f0_ceil_hz: float = Field(default=1100.0, ge=200.0, le=2000.0)

    @model_validator(mode="after")
    def _f0(self) -> QCSection:
        if self.f0_floor_hz >= self.f0_ceil_hz:
            raise ValueError("qc.f0_floor_hz must be < qc.f0_ceil_hz")
        return self


class SplitSection(_Strict):
    val_count: ValidationSliceCount | dict[LanguageCode, ValidationSliceCount] = 10
    seed: int = Field(default=1234, ge=0)

    @field_validator("val_count")
    @classmethod
    def _language_counts(cls, value: int | dict[str, int]) -> int | dict[str, int]:
        if isinstance(value, dict) and not 1 <= sum(value.values()) <= 1000:
            raise ValueError("split.val_count language counts must sum to between 1 and 1000")
        return value


class DDSPDataSection(_Strict):
    """DDSP-SVC ``data:`` block (merged over the official ``configs/reflow.yaml`` remotely)."""

    f0_extractor: Literal["rmvpe", "fcpe", "parselmouth", "dio", "harvest", "crepe"] = "rmvpe"
    f0_min: float = Field(default=65.0, ge=30.0, le=400.0)
    f0_max: float = Field(default=1100.0, ge=200.0, le=2000.0)
    duration: float = Field(default=2.0, gt=0.0, le=10.0)
    block_size: Literal[512] = 512
    volume_smooth_size: int = Field(default=1024, ge=64, le=8192)
    encoder: Literal["contentvec768l12tta2x"] = "contentvec768l12tta2x"
    encoder_sample_rate: Literal[16000] = 16000
    encoder_hop_size: Literal[160] = 160
    encoder_out_channels: Literal[768] = 768
    #: Group sources by filename stem (recording-level leakage check) instead of stem+content hash.
    group_by_stem: bool = False

    @model_validator(mode="after")
    def _f0(self) -> DDSPDataSection:
        if self.f0_min >= self.f0_max:
            raise ValueError("data.f0_min must be < data.f0_max")
        return self


class DDSPModelSection(_Strict):
    """DDSP-SVC ``model:`` block; must match the base model (checked by ``pretrain``)."""

    n_aux_layers: int = Field(default=6, ge=1, le=32)
    n_aux_chans: int = Field(default=512, ge=8, le=4096)
    n_layers: int = Field(default=6, ge=1, le=32)
    n_chans: int = Field(default=1024, ge=8, le=8192)
    win_length: Literal[2048] = 2048
    use_norm: bool = True
    use_attention: bool = False
    use_pitch_aug: bool = True
    n_spk: Literal[1] = 1
    t_start: float = Field(default=0.0, ge=0.0, lt=1.0)


class TrainSection(_Strict):
    seed: int = Field(default=1234, ge=0)
    #: Kaggle T4 (sm_75) has no native bf16: only fp16 / fp32 are accepted.
    amp_dtype: Literal["fp16", "fp32"] = "fp16"
    batch_size: int = Field(default=48, ge=1, le=512)
    num_workers: int = Field(default=2, ge=0, le=16)
    cache_all_data: bool = True
    cache_device: Literal["cpu", "cuda"] = "cpu"
    cache_fp16: bool = True
    #: ``preprocess.py --store_dtype`` for training features (units/mel/aug_mel).
    store_dtype: Literal["fp16", "fp32"] = "fp16"
    #: Validation features are stored separately (default fp32) and never inherit ``store_dtype``;
    #: this is independent of ``cache_fp16`` and the training/AMP dtype.
    val_store_dtype: Literal["fp16", "fp32"] = "fp32"
    lr: float = Field(default=0.0002, gt=0.0, le=0.01)
    decay_step: int = Field(default=2500, ge=1)
    gamma: float = Field(default=0.9, gt=0.0, le=1.0)
    weight_decay: float = Field(default=0.1, ge=0.0, le=1.0)
    lambda_ddsp: float = Field(default=1.0, ge=0.0)
    interval_log: int = Field(default=10, ge=1)
    #: Validation interval; ``resume_latest.pt`` (model+optimizer+RNG) is refreshed at the same cadence.
    interval_val: int = Field(default=1000, ge=1)
    max_steps: int = Field(default=20000, ge=1)
    #: Milestone checkpoints (model only, optimizer stripped) evaluated on the fixed singing test set.
    milestones: tuple[int, ...] = (1000, 2000, 4000, 6000, 8000, 10000, 12000, 15000, 20000)
    #: Per-kernel wall-clock budget; Kaggle hard limit is 12 h, keep a tail buffer for inference/output.
    max_wall_minutes: int = Field(default=570, ge=5, le=690)
    #: Kaggle persists about 20 GiB of kernel output. Checkpoints *and* milestone evaluation audio
    #: are accounted in bytes; training fails closed before silently dropping artifacts.
    output_budget_bytes: int = Field(default=20 << 30, ge=1 << 30, le=20 << 30)
    infer_step: int = Field(default=50, ge=1, le=1000)
    infer_method: Literal["euler", "rk4"] = "euler"

    @model_validator(mode="after")
    def _milestones(self) -> TrainSection:
        ms = self.milestones
        if not ms:
            raise ValueError("train.milestones must not be empty (loss alone must never select checkpoints)")
        if any(step <= 0 for step in ms) or any(b <= a for a, b in itertools.pairwise(ms)):
            raise ValueError("train.milestones must be positive and strictly increasing")
        if ms[-1] > self.max_steps:
            raise ValueError("train.milestones must be <= train.max_steps")
        return self


class KaggleSection(_Strict):
    #: Kaggle username owning datasets/kernels. Keep ``null`` in committed configs: it is resolved
    #: at runtime from ``KAGGLE_USERNAME`` (code never hardcodes usernames).
    owner: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,49}$")
    dataset_slug: KaggleSlug
    pretrain_dataset_slug: KaggleSlug = "ddsp63-pretrain-assets"
    kernel_slug_prefix: KaggleSlug
    #: Private-only policy: the only accepted value is the boolean ``true`` (not 1, not "true").
    is_private: StrictBool = True
    accelerator: str = Field(default="NvidiaTeslaT4", pattern=r"^[A-Za-z0-9]{2,40}$")
    enable_internet: bool = True

    @field_validator("is_private")
    @classmethod
    def _private_only(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("kaggle.is_private must be true: Kaggle datasets/kernels are private-only")
        return value


#: GPU accelerators accepted by ``colab new --gpu`` (colab-cli 0.8.0).
COLAB_GPUS: tuple[str, ...] = ("T4", "L4", "G4", "H100", "A100")
COLAB_REMOTE_ROOT_PREFIX = "/content/"
_COLAB_SESSION_PREFIX_RE = r"^[a-z0-9][a-z0-9-]{1,30}[a-z0-9]$"


class ColabCuBudgetConfig(_Strict):
    """Compute-unit (CU) guard rails checked before *every* Colab allocation (fail-closed)."""

    #: Refuse to allocate when the account balance is below this floor.
    min_balance_cu: float = Field(default=5.0, ge=0.0, le=10000.0)
    #: Hard cap for one run (allocation -> release). Required: no implicit unlimited budget.
    max_run_cu: float = Field(gt=0.0, le=10000.0)
    #: Hard cap for the cumulative spend of this project across all runs.
    max_project_cu: float = Field(gt=0.0, le=100000.0)
    #: Pre-allocation cost estimate; replaced by the live ``colab usage`` rate after allocation.
    estimated_rate_cu_per_hr: float = Field(default=5.0, gt=0.0, le=200.0)
    #: Extra allocation attempts per accelerator after a capacity/entitlement refusal.
    max_alloc_retries: int = Field(default=1, ge=0, le=5)
    #: Block allocation while any active or orphaned (``[?]``) session exists.
    fail_on_active_orphans: StrictBool = True
    #: Always ``colab stop`` the session when the managed run exits (success, error or signal).
    auto_stop_on_exit: StrictBool = True

    @model_validator(mode="after")
    def _caps(self) -> ColabCuBudgetConfig:
        if self.max_run_cu > self.max_project_cu:
            raise ValueError("colab.cu_budget.max_run_cu must be <= max_project_cu")
        if self.auto_stop_on_exit is not True:
            raise ValueError(
                "colab.cu_budget.auto_stop_on_exit must be true (sessions are never left running)"
            )
        return self


class ColabConfig(_Strict):
    """Google Colab CLI backend (``colab`` 0.8.0). Credentials never live in this file."""

    auth: Literal["oauth2", "adc"] = "oauth2"
    #: Allocation order; later entries are used only after a capacity/entitlement refusal.
    gpu_priority: tuple[str, ...] = ("L4", "T4")
    #: ``--high-mem`` (Pro/Pro+ only; ignored by Colab for single-shape accelerators such as L4).
    high_mem: StrictBool = False
    #: Session names are ``<session_prefix>-<mode>-<timestamp>``.
    session_prefix: str = Field(default="ddsp", pattern=_COLAB_SESSION_PREFIX_RE)
    #: Remote working root on the Colab VM; must live under ``/content/``.
    remote_root: str = "/content/ddsp"
    #: ``colab upload``/``download`` send one base64 JSON body; larger files are chunked.
    chunk_size_mb: int = Field(default=16, ge=1, le=64)
    #: ``colab exec --timeout`` (seconds without output); ``0`` disables, otherwise >= 60.
    exec_idle_timeout_seconds: int = Field(default=600, ge=0, le=86400)
    #: ``download``: the VM fetches pinned pretrain assets itself; ``upload``: push staged files.
    pretrain_source: Literal["download", "upload"] = "download"
    cu_budget: ColabCuBudgetConfig

    @field_validator("gpu_priority")
    @classmethod
    def _gpus(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("colab.gpu_priority must not be empty")
        unknown = [gpu for gpu in value if gpu not in COLAB_GPUS]
        if unknown:
            raise ValueError(f"colab.gpu_priority entries must be among {list(COLAB_GPUS)}")
        if len(set(value)) != len(value):
            raise ValueError("colab.gpu_priority entries must be unique")
        return tuple(value)

    @field_validator("remote_root")
    @classmethod
    def _remote_root(cls, value: str) -> str:
        if "\x00" in value or "\\" in value:
            raise ValueError("colab.remote_root must be a plain POSIX path")
        path = PurePosixPath(value)
        normalised = path.as_posix().rstrip("/")
        if (
            not path.is_absolute()
            or ".." in path.parts
            or not (normalised + "/").startswith(COLAB_REMOTE_ROOT_PREFIX)
            or normalised + "/" == COLAB_REMOTE_ROOT_PREFIX
            or not re.fullmatch(r"[A-Za-z0-9._/-]+", normalised)
        ):
            raise ValueError("colab.remote_root must be a sub-directory of /content/")
        return normalised

    @field_validator("exec_idle_timeout_seconds")
    @classmethod
    def _idle(cls, value: int) -> int:
        if value != 0 and value < 60:
            raise ValueError("colab.exec_idle_timeout_seconds must be 0 (no limit) or >= 60")
        return value


EVALUATION_DIMENSIONS: tuple[str, ...] = ("timbre", "pitch", "high_note", "naturalness")
#: Frozen dimension weights for the singing-quality composite score (never loss-only ranking).
DEFAULT_DIMENSION_WEIGHTS: dict[str, float] = {
    "timbre": 0.35,
    "pitch": 0.30,
    "high_note": 0.20,
    "naturalness": 0.15,
}
#: Frozen per-metric weights inside each dimension (normalised per available metric).
DEFAULT_METRIC_WEIGHTS: dict[str, dict[str, float]] = {
    "timbre": {"timbre_cosine_similarity": 1.0},
    "pitch": {
        "f0_rmse_cents": 0.30,
        "f0_mae_cents": 0.10,
        "pitch_acc_25c": 0.20,
        "pitch_acc_50c": 0.20,
        "vuv_f1": 0.10,
        "octave_error_rate": 0.10,
    },
    "high_note": {
        "high_f0_rmse_cents": 0.30,
        "high_delta_f0_err_std_cents": 0.15,
        "high_voicing_retention": 0.20,
        "high_hnr_db": 0.20,
        "high_spectral_flatness": 0.15,
    },
    "naturalness": {
        "hnr_db": 0.15,
        "spectral_convergence": 0.15,
        "spectral_flux_diff": 0.10,
        "pre_clip_ratio": 0.05,
        "post_clip_ratio": 0.10,
        "lufs": 0.10,
        "true_peak_dbtp": 0.15,
        "silence_leakage_db": 0.20,
    },
}


def _validate_weight_group(weights: Mapping[str, float], *, what: str) -> None:
    if not weights:
        raise ValueError(f"{what} must not be empty")
    for key, value in weights.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{what}[{key!r}] must be a non-negative number")
    total = float(sum(weights.values()))
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{what} must sum to 1.0 (got {total:.6f})")


class EvaluationSection(_Strict):
    high_note_hz: float = Field(default=440.0, ge=100.0, le=2000.0)
    key_shift: int = Field(default=0, ge=-24, le=24)
    speaker_model: str = Field(
        default="microsoft/wavlm-base-plus-sv", pattern=r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$"
    )
    f0_method: Literal["parselmouth", "rmvpe"] = "parselmouth"
    #: Loudness-matched blind preview target and peak ceiling for ``comparison.html``.
    loudness_match_lufs: float = Field(default=-18.0, ge=-30.0, le=-10.0)
    preview_peak_dbfs: float = Field(default=-1.0, ge=-6.0, le=0.0)
    #: Minimum reference high-note frames before high-note metrics are reported (else explicit N/A).
    min_high_note_frames: int = Field(default=20, ge=1, le=1000)
    #: Frozen composite weights; validated to sum to 1 and to use only known metric names.
    dimension_weights: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_DIMENSION_WEIGHTS))
    metric_weights: dict[str, dict[str, float]] = Field(
        default_factory=lambda: {key: dict(value) for key, value in DEFAULT_METRIC_WEIGHTS.items()}
    )

    @field_validator("dimension_weights")
    @classmethod
    def _dimension_weights(cls, value: dict[str, float]) -> dict[str, float]:
        if set(value) != set(EVALUATION_DIMENSIONS):
            raise ValueError(f"evaluation.dimension_weights must use exactly {list(EVALUATION_DIMENSIONS)}")
        _validate_weight_group(value, what="evaluation.dimension_weights")
        return dict(value)

    @field_validator("metric_weights")
    @classmethod
    def _metric_weights(cls, value: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        if set(value) != set(EVALUATION_DIMENSIONS):
            raise ValueError(f"evaluation.metric_weights must use exactly {list(EVALUATION_DIMENSIONS)}")
        for dimension in EVALUATION_DIMENSIONS:
            group = value[dimension]
            if not isinstance(group, dict):
                raise ValueError(f"evaluation.metric_weights.{dimension} must be a mapping")
            if set(group) != set(DEFAULT_METRIC_WEIGHTS[dimension]):
                raise ValueError(
                    f"evaluation.metric_weights.{dimension} must use exactly "
                    f"{sorted(DEFAULT_METRIC_WEIGHTS[dimension])}"
                )
            _validate_weight_group(group, what=f"evaluation.metric_weights.{dimension}")
        return {key: dict(group) for key, group in value.items()}


class ProjectConfig(_Strict):
    schema_version: Literal[1] = 1
    project: ProjectSection
    paths: PathsSection
    ddsp_svc: DDSPSVCSection = DDSPSVCSection()
    pretrain: PretrainSection = PretrainSection()
    audio: AudioSection = AudioSection()
    qc: QCSection = QCSection()
    split: SplitSection = SplitSection()
    data: DDSPDataSection = DDSPDataSection()
    model: DDSPModelSection = DDSPModelSection()
    train: TrainSection = TrainSection()
    #: Active cloud backend (see module docstring for the backward-compatible default).
    backend: Literal["colab", "kaggle"]
    colab: ColabConfig | None = None
    #: Kaggle standby backend; still required so legacy commands keep working unchanged.
    kaggle: KaggleSection
    evaluation: EvaluationSection = EvaluationSection()

    @model_validator(mode="before")
    @classmethod
    def _no_secrets(cls, data: Any) -> Any:
        findings = scan_for_secrets(data)
        if findings:
            where = ", ".join(sorted({finding.location for finding in findings})[:5])
            raise ValueError(
                f"credential-like value(s) at {where}; secrets must come from environment variables"
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def _default_backend(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and data.get("backend") is None:
            data = dict(data)
            data["backend"] = "colab" if data.get("colab") is not None else "kaggle"
        return data

    @model_validator(mode="after")
    def _cross_checks(self) -> ProjectConfig:
        if self.backend == "colab" and self.colab is None:
            raise ValueError("backend: colab requires a colab: section (including colab.cu_budget)")
        if self.data.duration > self.audio.min_duration_sec - CROP_MARGIN_SEC:
            raise ValueError(
                "data.duration (training crop) must be <= audio.min_duration_sec - "
                f"{CROP_MARGIN_SEC}s: DDSP-SVC AudioDataset recurses forever when every clip is "
                "shorter than the crop"
            )
        return self

    @property
    def work_dir_rel(self) -> str:
        return self.paths.work_dir or f"{RUNS_DIRNAME}/{self.project.name}"

    def fingerprint(self) -> str:
        """SHA-256 of the canonical validated configuration.

        ``backend``/``colab`` are scheduling-only choices: they are deliberately excluded so
        existing ``runs/smoke_test/state.json`` fingerprints match both the Colab and the
        Kaggle standby backend (zero fingerprint breakage across the backend migration).
        """
        payload = self.model_dump(mode="json")
        payload.pop("backend", None)
        payload.pop("colab", None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Loading & resolution
# ---------------------------------------------------------------------------


def _format_validation_error(exc: ValidationError, source: str) -> str:
    lines = [f"invalid project config {source}:"]
    for error in exc.errors(include_input=False, include_url=False, include_context=False):
        location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
        lines.append(f"  - {location}: {error.get('msg', 'invalid value')}")
    return redact("\n".join(lines))


def parse_project_config(data: Mapping[str, Any], *, source: str = "<mapping>") -> ProjectConfig:
    """Validate a mapping; errors are reported without echoing input values (no secret leaks)."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{source}: top level must be a mapping")
    try:
        assert_no_secrets(dict(data), context=source)
    except SecurityPolicyError as exc:
        raise ConfigError(str(exc)) from None
    try:
        return ProjectConfig.model_validate(dict(data))
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc, source)) from None


def load_project_config(path: str | os.PathLike[str]) -> ProjectConfig:
    """Load ``configs/projects/<voice>.yaml`` with ``yaml.safe_load`` and validate it strictly."""
    config_path = Path(path)
    if config_path.suffix.lower() not in (".yaml", ".yml"):
        raise ConfigError(f"{config_path.name}: project configs must be .yaml/.yml files")
    raw = config_path.read_bytes()
    if len(raw) > MAX_CONFIG_BYTES:
        raise ConfigError(f"{config_path.name}: config larger than {MAX_CONFIG_BYTES} bytes")
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{config_path.name}: not valid UTF-8 YAML ({type(exc).__name__})") from None
    return parse_project_config(data if data is not None else {}, source=config_path.name)


def find_repo_root(start: str | os.PathLike[str] | None = None) -> Path:
    """Nearest ancestor (inclusive) containing ``pyproject.toml`` and ``configs/``."""
    current = Path(start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    raise ConfigError("could not locate the repository root (pyproject.toml + configs/)")


@dataclass(frozen=True)
class ResolvedPaths:
    repo_root: Path
    raw_audio_dir: Path
    test_singing_dir: Path | None
    work_dir: Path
    dataset_dir: Path
    pretrain_manifest: Path


def _resolve_input(repo_root: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    return (candidate if candidate.is_absolute() else repo_root / candidate).resolve()


def resolve_paths(config: ProjectConfig, repo_root: str | os.PathLike[str]) -> ResolvedPaths:
    """Absolute paths for a config. Outputs are forced inside ``<repo>/runs/`` (symlinks too)."""
    root = Path(repo_root).resolve()
    runs_root = root / RUNS_DIRNAME
    if runs_root.is_symlink():
        raise PathTraversalError("the runs/ output root must not be a symlink")
    work_rel = PurePosixPath(config.work_dir_rel)
    work_candidate = runs_root / Path(*work_rel.parts[1:])
    if work_candidate.is_symlink():
        raise PathTraversalError("paths.work_dir must not be a symlink")
    work_dir = ensure_within(runs_root, Path(*work_rel.parts[1:]))
    return ResolvedPaths(
        repo_root=root,
        raw_audio_dir=_resolve_input(root, config.paths.raw_audio_dir),
        test_singing_dir=(
            _resolve_input(root, config.paths.test_singing_dir) if config.paths.test_singing_dir else None
        ),
        work_dir=work_dir,
        dataset_dir=work_dir / "dataset",
        pretrain_manifest=ensure_within(root, config.pretrain.manifest),
    )


_KAGGLE_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,49}$")


def resolve_kaggle_owner(kaggle: KaggleSection, environ: Mapping[str, str] | None = None) -> str:
    """Kaggle owner from the config or ``KAGGLE_USERNAME`` (usernames are never hardcoded)."""
    env = os.environ if environ is None else environ
    owner = kaggle.owner or env.get("KAGGLE_USERNAME", "").strip()
    if not owner:
        raise ConfigError(
            "Kaggle owner unknown: set kaggle.owner in the project config or export KAGGLE_USERNAME"
        )
    if not _KAGGLE_OWNER_RE.match(owner):
        raise ConfigError("Kaggle owner is not a valid Kaggle username")
    return owner
