"""Pretrained asset management for DDSP-SVC 6.3.

Pipeline (every step fail-closed):

1. ``load_pretrain_manifest``: pinned sources + SHA-256 (``configs/pretrain_manifest.yaml``).
2. ``download_verified``: https-only, host-allowlisted, size-bounded streaming download with
   SHA-256 verification and atomic rename (no credentials are ever sent).
3. ``load_sf_dlc``: SVCFusion ``.sf_dlc`` = PyTorch zip archive whose pickle holds
   ``{"meta": {...}, "files": {"config.yaml": str, "meta.yaml": str, "model_0.pt": {...}}}``.
   Static pickle opcode audit (whitelisted globals only) -> ``torch.load(weights_only=True)`` of
   the same bytes -> strict structure validation (meta, architecture overrides, ``vec``,
   tensor count, finiteness).
4. ``verify_unit2wav_compat``: instantiate the *official* DDSP-SVC 6.3 ``Unit2Wav`` (pinned,
   clean git checkout) and require ``load_state_dict(strict=True)`` with zero missing / unexpected
   / shape-mismatched keys, matching ``sampling_rate``/``block_size``/``win_length`` buffers, and a
   finite dummy forward pass (``ddsp_loss``, ``reflow_loss``, reflow inference). This matters
   because DDSP-SVC's own ``logger/utils.load_model`` restores with ``strict=False``.
5. ContentVec / PC-NSF-HiFiGAN / RMVPE: fetch, verify, Zip-Slip-safe extraction of pinned members
   to the paths DDSP-SVC expects, per-file SHA-256, pickle audit of every torch checkpoint and a
   vocoder ``config.json`` cross-check against the Unit2Wav mel contract.
6. ``stage_pretrain_dataset``: flat, hash-verified staging directory + private-only
   ``dataset-metadata.json`` for the ``ddsp63-pretrain-assets`` Kaggle dataset.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import importlib
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, BinaryIO, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from ddsp_auto_trainer import __version__
from ddsp_auto_trainer.config import (
    DDSP_SVC_BRANCH,
    DDSP_SVC_LOCKED_COMMIT,
    OFFICIAL_DDSP_SVC_REPO,
    ConfigError,
    ProjectConfig,
)
from ddsp_auto_trainer.security import (
    CheckpointAuditReport,
    IntegrityError,
    PathTraversalError,
    SecurityPolicyError,
    assert_dataset_metadata_file_private,
    assert_dataset_metadata_private,
    assert_no_secrets,
    audit_torch_zip,
    dump_json_safely,
    ensure_within,
    load_json_strict,
    open_exclusive_temp,
    redact,
    safe_extract_tar,
    safe_extract_zip,
    safe_torch_load,
    sha256_file,
    temp_path_for,
    validate_relative_posix_path,
    verify_sha256,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch

log = logging.getLogger(__name__)

ALLOWED_DOWNLOAD_HOSTS = frozenset({"huggingface.co", "github.com"})
REQUIRED_ASSETS = ("contentvec", "nsf_hifigan", "rmvpe")
#: Top-level packages of the DDSP-SVC repository that must resolve to the pinned checkout.
DDSP_SVC_PACKAGES = ("reflow", "ddsp", "nsf_hifigan", "encoder", "logger", "optimizer")
COMPAT_REPORT_NAME = "pretrain_compat_report.json"
STAGING_MANIFEST_NAME = "pretrain_assets_manifest.json"


class PretrainError(RuntimeError):
    """Pretrained asset acquisition / validation failure."""


class CompatibilityError(PretrainError):
    """The base model is not strictly compatible with the official DDSP-SVC 6.3 Unit2Wav."""


# ---------------------------------------------------------------------------
# Manifest schema
# ---------------------------------------------------------------------------

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
ScalarValue = int | float | bool | str


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


def _relative(value: str, what: str) -> str:
    try:
        return str(validate_relative_posix_path(value, what=what))
    except PathTraversalError as exc:
        raise ValueError(str(exc)) from None


def check_download_url(url: str) -> str:
    """https only, allowlisted host, no userinfo / query / fragment (no credentials in URLs)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https":
        raise ValueError(f"download URL must use https: {url!r}")
    if parsed.hostname not in ALLOWED_DOWNLOAD_HOSTS or parsed.port not in (None, 443):
        raise ValueError(f"download host not allowlisted: {parsed.hostname!r}")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("download URL must not carry userinfo, query or fragment")
    return url


class HuggingFaceSource(_Strict):
    kind: Literal["huggingface"]
    repo_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
    revision: GitSha
    filename: str

    @field_validator("filename")
    @classmethod
    def _filename(cls, value: str) -> str:
        return _relative(value, "huggingface filename")

    @property
    def url(self) -> str:
        quoted = urllib.parse.quote(self.filename)
        return check_download_url(f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{quoted}")

    @property
    def download_name(self) -> str:
        return PurePosixPath(self.filename).name


class UrlSource(_Strict):
    kind: Literal["url"]
    url: str
    filename: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,200}$")

    @field_validator("url")
    @classmethod
    def _url(cls, value: str) -> str:
        return check_download_url(value)

    @property
    def download_name(self) -> str:
        return self.filename


Source = Annotated[HuggingFaceSource | UrlSource, Field(discriminator="kind")]


class VocoderMelSpec(_Strict):
    sampling_rate: int = Field(gt=0)
    num_mels: int = Field(gt=0)
    n_fft: int = Field(gt=0)
    win_size: int = Field(gt=0)
    hop_size: int = Field(gt=0)
    fmin: float = Field(ge=0)
    fmax: float = Field(gt=0)


class InstallItem(_Strict):
    member: str | None = None
    dest: str
    sha256: Sha256Hex
    size: int = Field(ge=0)
    torch_checkpoint: bool = False

    @field_validator("member")
    @classmethod
    def _member(cls, value: str | None) -> str | None:
        return None if value is None else _relative(value, "archive member")

    @field_validator("dest")
    @classmethod
    def _dest(cls, value: str) -> str:
        rel = _relative(value, "install destination")
        if PurePosixPath(rel).parts[0] != "pretrain" or len(PurePosixPath(rel).parts) < 3:
            raise ValueError("install destinations must live under pretrain/<component>/")
        return rel


class AssetSpec(_Strict):
    description: str = ""
    source: Source
    sha256: Sha256Hex
    size: int = Field(gt=0)
    sha256_provenance: str = Field(min_length=3)
    license_note: str = ""
    archive: Literal["zip"] | None = None
    install: tuple[InstallItem, ...] = Field(min_length=1)
    vocoder_mel: VocoderMelSpec | None = None

    @model_validator(mode="after")
    def _install_consistency(self) -> AssetSpec:
        dests = [item.dest for item in self.install]
        if len(set(dests)) != len(dests):
            raise ValueError("duplicate install destinations")
        if self.archive is None:
            if len(self.install) != 1 or self.install[0].member is not None:
                raise ValueError("non-archive assets install exactly one file without 'member'")
            item = self.install[0]
            if (item.sha256, item.size) != (self.sha256, self.size):
                raise ValueError("non-archive install item must carry the asset sha256/size")
        elif any(item.member is None for item in self.install):
            raise ValueError("archive install items need 'member'")
        return self


class Unit2WavSpec(_Strict):
    sampling_rate: int
    block_size: int
    win_length: int
    n_unit: int
    n_spk: int
    use_norm: bool
    use_attention: bool
    use_pitch_aug: bool
    out_dims: int
    n_aux_layers: int
    n_aux_chans: int
    n_layers: int
    n_chans: int

    def constructor_args(self) -> tuple[Any, ...]:
        """Positional arguments of the official ``reflow.vocoder.Unit2Wav.__init__``."""
        return (
            self.sampling_rate,
            self.block_size,
            self.win_length,
            self.n_unit,
            self.n_spk,
            self.use_norm,
            self.use_attention,
            self.use_pitch_aug,
            self.out_dims,
            self.n_aux_layers,
            self.n_aux_chans,
            self.n_layers,
            self.n_chans,
        )


class SfDlcExpectation(_Strict):
    meta_version: str
    meta_type: str
    meta_model: str
    vec: str
    model_entry: str = Field(pattern=r"^model_\d+\.pt$")
    n_tensors: int = Field(gt=0)
    config_overrides: dict[str, ScalarValue]
    unit2wav: Unit2WavSpec

    @model_validator(mode="after")
    def _overrides_match(self) -> SfDlcExpectation:
        for key, value in self.config_overrides.items():
            section, _, name = key.partition(".")
            if section == "model" and hasattr(self.unit2wav, name) and getattr(self.unit2wav, name) != value:
                raise ValueError(f"config_overrides[{key!r}] disagrees with unit2wav.{name}")
        return self


class BaseModelSpec(_Strict):
    description: str = ""
    source: Source
    sha256: Sha256Hex
    size: int = Field(gt=0)
    sha256_provenance: str = Field(min_length=3)
    license_note: str = ""
    expected: SfDlcExpectation


class DDSPSVCLock(_Strict):
    repo_url: Literal["https://github.com/yxlllc/DDSP-SVC.git"] = OFFICIAL_DDSP_SVC_REPO
    branch: Literal["6.3"] = DDSP_SVC_BRANCH
    commit: GitSha = DDSP_SVC_LOCKED_COMMIT


class KaggleDatasetSpec(_Strict):
    title: str = Field(min_length=6, max_length=50)
    license: str = Field(pattern=r"^[A-Za-z0-9.-]{2,40}$")


class PretrainManifest(_Strict):
    schema_version: Literal[1]
    ddsp_svc: DDSPSVCLock
    base_models: dict[str, BaseModelSpec] = Field(min_length=1)
    assets: dict[str, AssetSpec]
    kaggle_dataset: KaggleDatasetSpec

    @model_validator(mode="after")
    def _contract(self) -> PretrainManifest:
        names = [*self.base_models, *self.assets]
        bad = [name for name in names if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", name)]
        if bad:
            raise ValueError(f"invalid asset names {bad}")
        missing = [name for name in REQUIRED_ASSETS if name not in self.assets]
        if missing:
            raise ValueError(f"manifest is missing required assets {missing}")
        mel = self.assets["nsf_hifigan"].vocoder_mel
        if mel is None:
            raise ValueError("assets.nsf_hifigan.vocoder_mel is required")
        for name, base in self.base_models.items():
            unit = base.expected.unit2wav
            if (unit.sampling_rate, unit.block_size, unit.out_dims) != (
                mel.sampling_rate,
                mel.hop_size,
                mel.num_mels,
            ):
                raise ValueError(
                    f"base model {name!r} sampling_rate/block_size/out_dims disagree with the vocoder"
                )
        dests = [item.dest for asset in self.assets.values() for item in asset.install]
        if len(set(dests)) != len(dests):
            raise ValueError("two assets install to the same destination")
        return self


def load_pretrain_manifest(path: str | os.PathLike[str]) -> PretrainManifest:
    manifest_path = Path(path)
    try:
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PretrainError(f"{manifest_path.name}: invalid YAML ({type(exc).__name__})") from None
    assert_no_secrets(data, context=manifest_path.name)
    try:
        return PretrainManifest.model_validate(data)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
            for err in exc.errors(include_input=False, include_url=False, include_context=False)
        )
        raise PretrainError(f"{manifest_path.name}: invalid pretrain manifest: {details}") from None


def check_project_against_manifest(config: ProjectConfig, manifest: PretrainManifest) -> BaseModelSpec:
    """Ensure a project config is consistent with the pinned base model / DDSP-SVC lock."""
    problems: list[str] = []
    if config.ddsp_svc.commit != manifest.ddsp_svc.commit:
        problems.append("ddsp_svc.commit differs from the pretrain manifest lock")
    base = manifest.base_models.get(config.pretrain.base_model)
    if base is None:
        raise ConfigError(f"pretrain.base_model {config.pretrain.base_model!r} is not in the manifest")
    unit = base.expected.unit2wav
    pairs = {
        "model.n_aux_layers": (config.model.n_aux_layers, unit.n_aux_layers),
        "model.n_aux_chans": (config.model.n_aux_chans, unit.n_aux_chans),
        "model.n_layers": (config.model.n_layers, unit.n_layers),
        "model.n_chans": (config.model.n_chans, unit.n_chans),
        "model.win_length": (config.model.win_length, unit.win_length),
        "model.use_norm": (config.model.use_norm, unit.use_norm),
        "model.use_attention": (config.model.use_attention, unit.use_attention),
        "model.use_pitch_aug": (config.model.use_pitch_aug, unit.use_pitch_aug),
        "model.n_spk": (config.model.n_spk, unit.n_spk),
        "data.block_size": (config.data.block_size, unit.block_size),
        "data.encoder_out_channels": (config.data.encoder_out_channels, unit.n_unit),
        "data.encoder": (config.data.encoder, base.expected.vec),
        "audio.sampling_rate": (config.audio.sampling_rate, unit.sampling_rate),
    }
    problems.extend(
        f"{key}: config={mine!r} base_model={theirs!r}"
        for key, (mine, theirs) in pairs.items()
        if mine != theirs
    )
    if problems:
        raise ConfigError("project config is incompatible with the base model: " + "; ".join(problems))
    return base


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

Opener = Callable[[str, float], contextlib.AbstractContextManager[BinaryIO]]
_sleep = time.sleep


def _default_opener(url: str, timeout: float) -> contextlib.AbstractContextManager[BinaryIO]:
    # https-only + host allowlist (defense in depth: callers check too). No auth headers, ever.
    checked = check_download_url(url)
    request = urllib.request.Request(checked, headers={"User-Agent": f"ddsp-auto-trainer/{__version__}"})  # noqa: S310
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310


def download_verified(
    url: str,
    dest: str | os.PathLike[str],
    *,
    sha256: str,
    size: int,
    timeout: float = 60.0,
    retries: int = 2,
    opener: Opener | None = None,
) -> Path:
    """Download ``url`` to ``dest`` with size bound + SHA-256 verification + atomic rename.

    An existing ``dest`` that verifies is reused (cache hit). Truncated transfers are retried;
    oversize transfers or hash mismatches are treated as tampering and fail immediately.
    """
    check_download_url(url)
    target = Path(dest)
    if target.is_symlink():
        raise PathTraversalError(f"refusing to download through a symlinked target: {target.name}")
    if target.is_file():
        try:
            verify_sha256(target, sha256, expected_size=size)
            log.info("cache hit %s (sha256 verified)", target.name)
            return target
        except IntegrityError:
            log.warning("cached %s failed verification; downloading again", target.name)
    open_url = opener or _default_opener
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        digest = hashlib.sha256()
        written = 0
        handle, tmp = open_exclusive_temp(target, "wb")
        try:
            with open_url(url, timeout) as response, handle as out:
                while chunk := response.read(1 << 20):
                    written += len(chunk)
                    if written > size:
                        raise IntegrityError(f"{target.name}: download exceeds pinned size {size}")
                    digest.update(chunk)
                    out.write(chunk)
            if written < size:
                raise ConnectionError(f"truncated download ({written}/{size} bytes)")
            if digest.hexdigest() != sha256:
                raise IntegrityError(f"{target.name}: sha256 {digest.hexdigest()} != pinned {sha256}")
            tmp.replace(target)
        except IntegrityError:
            raise
        except (OSError, http.client.HTTPException) as exc:  # URLError/HTTPError/timeouts are OSError
            last_error = exc
            log.warning(
                "download attempt %d/%d for %s failed: %s", attempt + 1, retries + 1, target.name, exc
            )
            if attempt < retries:
                _sleep(min(30.0, 2.0**attempt))
            continue
        finally:
            tmp.unlink(missing_ok=True)
        log.info("downloaded %s (%d bytes, sha256 verified)", target.name, written)
        return target
    raise PretrainError(f"download of {target.name} failed: {redact(str(last_error))}")


def download_path(
    cache_dir: str | os.PathLike[str], name: str, source: HuggingFaceSource | UrlSource
) -> Path:
    return Path(cache_dir) / "downloads" / name / source.download_name


# ---------------------------------------------------------------------------
# Asset installation
# ---------------------------------------------------------------------------


@dataclass
class InstalledAsset:
    name: str
    download_sha256: str
    files: dict[str, Path]
    checkpoint_audits: dict[str, dict[str, Any]] = field(default_factory=dict)


def check_vocoder_config(config_json: str | os.PathLike[str], mel: VocoderMelSpec) -> None:
    data = load_json_strict(config_json)
    mismatches = [
        f"{key}: {data.get(key)!r} != {expected!r}"
        for key, expected in mel.model_dump().items()
        if not isinstance(data.get(key), (int, float)) or float(data[key]) != float(expected)
    ]
    if mismatches:
        raise PretrainError(
            "vocoder config.json does not match the Unit2Wav mel contract: " + "; ".join(mismatches)
        )


def _link_or_copy(src: Path, dest: Path) -> None:
    """Hard-link/copy through a randomized exclusive temp file (never a predictable ``.part``)."""
    candidate = temp_path_for(dest)
    try:
        try:
            os.link(src, candidate)
        except OSError:
            candidate.unlink(missing_ok=True)
            handle, candidate = open_exclusive_temp(dest, "wb")
            try:
                with src.open("rb") as source, handle as output:
                    shutil.copyfileobj(source, output)
            except BaseException:
                candidate.unlink(missing_ok=True)
                raise
        candidate.replace(dest)
    finally:
        candidate.unlink(missing_ok=True)


def install_asset(
    name: str, spec: AssetSpec, archive_or_file: str | os.PathLike[str], install_root: str | os.PathLike[str]
) -> InstalledAsset:
    """Install a verified download under ``install_root`` (``pretrain/...`` layout) and audit it."""
    source = Path(archive_or_file)
    download_sha = verify_sha256(source, spec.sha256, expected_size=spec.size)
    root = Path(install_root)
    files: dict[str, Path] = {}
    if spec.archive == "zip":
        members = {item.member: item.dest for item in spec.install if item.member is not None}
        expected = {item.member: (item.sha256, item.size) for item in spec.install if item.member is not None}
        extracted = safe_extract_zip(source, root, members, expected=expected)
        files = {item.dest: extracted[item.member] for item in spec.install if item.member is not None}
    else:
        item = spec.install[0]
        dest = ensure_within(root, item.dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _link_or_copy(source, dest)
        files[item.dest] = dest
    audits: dict[str, dict[str, Any]] = {}
    for item in spec.install:
        verify_sha256(files[item.dest], item.sha256, expected_size=item.size)
        if item.torch_checkpoint:
            audits[item.dest] = audit_torch_zip(files[item.dest]).to_dict()
    if spec.vocoder_mel is not None:
        config_json = next((path for dest, path in files.items() if dest.endswith("config.json")), None)
        if config_json is None:
            raise PretrainError(f"asset {name!r} declares vocoder_mel but installs no config.json")
        check_vocoder_config(config_json, spec.vocoder_mel)
    return InstalledAsset(name=name, download_sha256=download_sha, files=files, checkpoint_audits=audits)


def fetch_and_install_asset(
    name: str,
    spec: AssetSpec,
    *,
    cache_dir: str | os.PathLike[str],
    install_root: str | os.PathLike[str],
    opener: Opener | None = None,
) -> InstalledAsset:
    downloaded = download_verified(
        spec.source.url,
        download_path(cache_dir, name, spec.source),
        sha256=spec.sha256,
        size=spec.size,
        opener=opener,
    )
    return install_asset(name, spec, downloaded, install_root)


# ---------------------------------------------------------------------------
# .sf_dlc
# ---------------------------------------------------------------------------

_DOTTED_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")


def parse_dotted_yaml(text: Any, *, what: str) -> dict[str, ScalarValue]:
    """Parse the ``.sf_dlc`` ``config.yaml`` overrides (``model.n_chans: 1024`` ...)."""
    if not isinstance(text, str):
        raise PretrainError(f"{what} must be a YAML string")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PretrainError(f"{what} is not valid YAML ({type(exc).__name__})") from None
    if not isinstance(data, dict):
        raise PretrainError(f"{what} must be a mapping")
    for key, value in data.items():
        if not isinstance(key, str) or not _DOTTED_KEY_RE.match(key):
            raise PretrainError(f"{what}: invalid key {key!r}")
        if not isinstance(value, (int, float, bool, str)):
            raise PretrainError(f"{what}: value of {key!r} must be a scalar")
    return dict(data)


@dataclass
class SfDlcBundle:
    source_name: str
    sha256: str
    size: int
    meta: dict[str, Any]
    config_overrides: dict[str, ScalarValue]
    meta_info: dict[str, Any]
    model_entry: str
    global_step: int
    state_dict: Mapping[str, torch.Tensor]
    audit: CheckpointAuditReport
    n_tensors: int
    n_params: int
    state_dict_sha256: str


def validate_sf_dlc_payload(
    obj: Any, expected: SfDlcExpectation
) -> tuple[dict[str, Any], dict[str, ScalarValue], dict[str, Any], str, dict[str, Any]]:
    """Strict structural validation of an unpacked ``.sf_dlc`` payload (no I/O)."""
    import torch

    if not isinstance(obj, dict) or set(obj) != {"meta", "files"}:
        keys = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise PretrainError(f".sf_dlc top level must be exactly {{'meta', 'files'}}, got {keys}")
    meta, files = obj["meta"], obj["files"]
    if not isinstance(meta, dict) or not isinstance(meta.get("attrs"), dict):
        raise PretrainError(".sf_dlc meta must be a mapping with an 'attrs' mapping")
    observed = (meta.get("version"), meta.get("type"), meta["attrs"].get("model"))
    wanted = (expected.meta_version, expected.meta_type, expected.meta_model)
    if observed != wanted:
        raise PretrainError(f".sf_dlc meta (version, type, attrs.model) = {observed} != expected {wanted}")
    if not isinstance(files, dict):
        raise PretrainError(".sf_dlc files must be a mapping")
    entries = sorted(key for key in files if isinstance(key, str) and re.fullmatch(r"model_\d+\.pt", key))
    unknown = sorted(str(key) for key in files if key not in {"config.yaml", "meta.yaml", *entries})
    if unknown:
        raise PretrainError(f".sf_dlc files contains unexpected entries {unknown}")
    if entries != [expected.model_entry]:
        raise PretrainError(f".sf_dlc model entries {entries} != [{expected.model_entry!r}]")
    if "config.yaml" not in files or "meta.yaml" not in files:
        raise PretrainError(".sf_dlc files must contain config.yaml and meta.yaml")
    overrides = parse_dotted_yaml(files["config.yaml"], what=".sf_dlc config.yaml")
    if overrides != dict(expected.config_overrides):
        raise PretrainError(
            f".sf_dlc config.yaml overrides {overrides} != expected {dict(expected.config_overrides)}"
        )
    try:
        meta_info = yaml.safe_load(files["meta.yaml"]) if isinstance(files["meta.yaml"], str) else None
    except yaml.YAMLError:
        meta_info = None
    if not isinstance(meta_info, dict):
        raise PretrainError(".sf_dlc meta.yaml must be a YAML mapping")
    if meta_info.get("vec") != expected.vec:
        raise PretrainError(f".sf_dlc meta.yaml vec {meta_info.get('vec')!r} != {expected.vec!r}")
    checkpoint = files[expected.model_entry]
    if not isinstance(checkpoint, dict) or set(checkpoint) != {"global_step", "model"}:
        keys = sorted(checkpoint) if isinstance(checkpoint, dict) else type(checkpoint).__name__
        raise PretrainError(
            f"{expected.model_entry} must hold exactly {{'global_step', 'model'}}, got {keys}"
        )
    step = checkpoint["global_step"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise PretrainError(f"{expected.model_entry} global_step must be a non-negative int")
    state = checkpoint["model"]
    if not isinstance(state, Mapping):
        raise PretrainError(f"{expected.model_entry} 'model' must be a state_dict mapping")
    bad = [str(k) for k, v in state.items() if not isinstance(k, str) or not isinstance(v, torch.Tensor)]
    if bad:
        raise PretrainError(f"state_dict has non-tensor / non-str entries: {bad[:5]}")
    if len(state) != expected.n_tensors:
        raise PretrainError(f"state_dict has {len(state)} tensors, expected {expected.n_tensors}")
    non_finite = [k for k, v in state.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if non_finite:
        raise PretrainError(f"state_dict has non-finite values in {non_finite[:5]}")
    return meta, overrides, meta_info, expected.model_entry, checkpoint


def state_dict_digest(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over (key, dtype, shape, raw bytes) in key order."""
    import torch

    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8") + b"\0")
        digest.update(f"{tensor.dtype}|{tuple(tensor.shape)}".encode() + b"\0")
        digest.update(tensor.reshape(-1).view(dtype=torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_sf_dlc(
    path: str | os.PathLike[str], spec: BaseModelSpec, *, verify_hash: bool = True
) -> SfDlcBundle:
    """Audit + safely unpack + validate an SVCFusion ``.sf_dlc`` pretrain bundle."""
    result = safe_torch_load(
        path,
        expected_sha256=spec.sha256 if verify_hash else None,
        expected_size=spec.size if verify_hash else None,
    )
    meta, overrides, meta_info, entry, checkpoint = validate_sf_dlc_payload(result.obj, spec.expected)
    state = checkpoint["model"]
    return SfDlcBundle(
        source_name=Path(path).name,
        sha256=result.sha256,
        size=result.size,
        meta=meta,
        config_overrides=overrides,
        meta_info=meta_info,
        model_entry=entry,
        global_step=int(checkpoint["global_step"]),
        state_dict=state,
        audit=result.audit,
        n_tensors=len(state),
        n_params=int(sum(t.numel() for t in state.values())),
        state_dict_sha256=state_dict_digest(state),
    )


@dataclass(frozen=True)
class ExportedCheckpoint:
    path: Path
    sha256: str
    state_dict_sha256: str


def export_model_checkpoint(bundle: SfDlcBundle, out_dir: str | os.PathLike[str]) -> ExportedCheckpoint:
    """Write the standard DDSP-SVC ``model_0.pt`` (``{"global_step", "model"}``) and re-verify it."""
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / bundle.model_entry
    handle, tmp = open_exclusive_temp(target, "wb")
    try:
        with handle:
            torch.save({"global_step": bundle.global_step, "model": dict(bundle.state_dict)}, handle)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    reloaded = safe_torch_load(target)
    if not isinstance(reloaded.obj, dict) or set(reloaded.obj) != {"global_step", "model"}:
        raise PretrainError("exported checkpoint has an unexpected structure")
    digest = state_dict_digest(reloaded.obj["model"])
    if digest != bundle.state_dict_sha256:
        raise PretrainError("exported checkpoint tensors differ from the .sf_dlc payload")
    return ExportedCheckpoint(path=target, sha256=reloaded.sha256, state_dict_sha256=digest)


# ---------------------------------------------------------------------------
# Official DDSP-SVC checkout
# ---------------------------------------------------------------------------


def _git(args: list[str], *, cwd: Path | None = None, timeout: float = 600.0) -> str:
    git = shutil.which("git")
    if git is None:
        raise PretrainError("git is required to fetch/verify the pinned DDSP-SVC checkout")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        completed = subprocess.run(
            [git, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=True
        )
    except subprocess.CalledProcessError as exc:
        raise PretrainError(f"git {args[0]} failed: {redact(exc.stderr.strip())[:500]}") from None
    except subprocess.TimeoutExpired:
        raise PretrainError(f"git {args[0]} timed out") from None
    return completed.stdout.strip()


def verify_ddsp_svc_checkout(root: str | os.PathLike[str], commit: str) -> Path:
    """Require a git checkout whose HEAD is exactly ``commit`` with no modifications *or* untracked
    files. An executable dropped into a reused cache directory must never be importable."""
    checkout = Path(root).resolve()
    if not (checkout / ".git").exists():
        raise CompatibilityError("DDSP-SVC directory is not a git checkout; refusing to trust it")
    head = _git(["-C", str(checkout), "rev-parse", "HEAD"], timeout=60)
    if head != commit:
        raise CompatibilityError(f"DDSP-SVC checkout is at {head}, expected pinned commit {commit}")
    dirty = _git(["-C", str(checkout), "status", "--porcelain", "--untracked-files=no"], timeout=60)
    if dirty:
        raise CompatibilityError("DDSP-SVC checkout has modified tracked files; refusing to trust it")
    untracked = _git(["-C", str(checkout), "status", "--porcelain", "--untracked-files=all"], timeout=60)
    if untracked:
        raise CompatibilityError(
            "DDSP-SVC checkout contains untracked files; refusing to import executable code from it"
        )
    return checkout


def _export_pinned_tree(checkout: Path, commit: str, dest: Path) -> Path:
    """Export exactly the pinned commit tree (``git archive``) into ``dest`` and extract it safely.

    Importing directly from the reusable cache would let an untracked (or later modified) ``.py``
    file execute; the archive is created from the commit object and extracted into a fresh temp dir.
    """
    git = shutil.which("git")
    if git is None:
        raise PretrainError("git is required to export the pinned DDSP-SVC tree")
    archive = dest / "tree.tar"
    command = [git, "-C", str(checkout), "archive", "--format=tar", f"--output={archive}", commit]
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600, check=False)
    except subprocess.TimeoutExpired:
        raise PretrainError("git archive of the pinned DDSP-SVC tree timed out") from None
    except OSError as exc:
        raise PretrainError(f"cannot run git archive ({type(exc).__name__})") from None
    if completed.returncode != 0:
        raise PretrainError(f"git archive failed: {redact(completed.stderr.strip())[:500]}")
    try:
        safe_extract_tar(archive, dest)
    finally:
        archive.unlink(missing_ok=True)
    return dest


def fetch_ddsp_svc(
    dest: str | os.PathLike[str],
    *,
    repo_url: str = OFFICIAL_DDSP_SVC_REPO,
    commit: str = DDSP_SVC_LOCKED_COMMIT,
) -> Path:
    """Shallow-fetch exactly ``commit`` (never a floating branch HEAD) into ``dest``."""
    if repo_url != OFFICIAL_DDSP_SVC_REPO:
        raise PretrainError("only the official yxlllc/DDSP-SVC repository is allowed")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise PretrainError("DDSP-SVC commit must be a full 40-hex SHA")
    target = Path(dest)
    if target.exists() and any(target.iterdir()):
        return verify_ddsp_svc_checkout(target, commit)
    target.mkdir(parents=True, exist_ok=True)
    _git(["-C", str(target), "init", "-q"])
    _git(["-C", str(target), "remote", "add", "origin", repo_url])
    _git(["-C", str(target), "fetch", "-q", "--depth", "1", "origin", commit])
    _git(["-C", str(target), "-c", "advice.detachedHead=false", "checkout", "-q", "--detach", "FETCH_HEAD"])
    return verify_ddsp_svc_checkout(target, commit)


@dataclass(frozen=True)
class OfficialDDSPSVC:
    root: Path
    commit: str
    unit2wav_cls: type
    stft_cls: type


def _module_locations(module: Any) -> list[Path]:
    """Filesystem locations of a module (``__file__``, or ``__path__`` for namespace packages)."""
    location = getattr(module, "__file__", None)
    if location:
        return [Path(location).resolve()]
    try:
        return [Path(entry).resolve() for entry in list(getattr(module, "__path__", None) or [])]
    except Exception:  # pragma: no cover - exotic loaders
        return []


def _is_inside(module: Any, checkout: Path) -> bool:
    locations = _module_locations(module)
    return bool(locations) and all(location.is_relative_to(checkout) for location in locations)


@contextlib.contextmanager
def import_official_ddsp_svc(root: str | os.PathLike[str], *, commit: str) -> Iterator[OfficialDDSPSVC]:
    """Import ``reflow.vocoder.Unit2Wav`` and ``nsf_hifigan.nvSTFT.STFT`` from a clean export of the
    pinned commit (never directly from the reusable git cache directory).

    The checkout is verified (HEAD == commit, no tracked/untracked modifications), then ``git
    archive`` exports exactly the commit tree into a fresh temp directory; only that tree goes on
    ``sys.path``. Already-imported modules of the same names (DDSP-SVC uses namespace packages such
    as ``reflow``) are rejected if they came from elsewhere and purged on exit.
    """
    checkout = verify_ddsp_svc_checkout(root, commit)
    for name in DDSP_SVC_PACKAGES:
        loaded = sys.modules.get(name)
        if loaded is None:
            continue
        if _module_locations(loaded) and not _is_inside(loaded, checkout):
            raise CompatibilityError(
                f"module {name!r} is already imported from elsewhere; cannot isolate DDSP-SVC"
            )
        del sys.modules[name]  # stale leftover of a previous import of this checkout
    with tempfile.TemporaryDirectory(prefix="ddsp-svc-export-") as tmp:
        export_root = _export_pinned_tree(checkout, commit, Path(tmp).resolve())
        # ``git archive`` may contain tracked symlinks; safe_extract_tar rejects them, but keep an
        # explicit guard in case the extractor changes.
        for path in export_root.rglob("*"):
            if path.is_symlink():
                raise CompatibilityError("pinned DDSP-SVC tree contains a symlink; refusing to import")
        root_str = str(export_root)
        sys.path.insert(0, root_str)
        try:
            vocoder_mod = importlib.import_module("reflow.vocoder")
            stft_mod = importlib.import_module("nsf_hifigan.nvSTFT")
            for module in (vocoder_mod, stft_mod):
                if not _is_inside(module, export_root):
                    raise CompatibilityError(
                        f"{module.__name__} did not load from the pinned checkout export"
                    )
            yield OfficialDDSPSVC(export_root, commit, vocoder_mod.Unit2Wav, stft_mod.STFT)
        finally:
            # Collect while the export is still on sys.path (namespace __path__ is computed from it).
            stale = [
                name
                for name, module in list(sys.modules.items())
                if name.split(".", 1)[0] in DDSP_SVC_PACKAGES or _is_inside(module, export_root)
            ]
            with contextlib.suppress(ValueError):
                sys.path.remove(root_str)
            for name in stale:
                sys.modules.pop(name, None)


class MelExtractor:
    """``Vocoder.extract`` equivalent built on the official ``nvSTFT.STFT`` (no vocoder weights)."""

    def __init__(self, stft_cls: type, mel: VocoderMelSpec) -> None:
        self.stft = stft_cls(
            mel.sampling_rate, mel.num_mels, mel.n_fft, mel.win_size, mel.hop_size, mel.fmin, mel.fmax
        )

    def extract(self, audio: torch.Tensor, sample_rate: int = 0, keyshift: float = 0) -> torch.Tensor:
        return self.stft.get_mel(audio, keyshift=keyshift).transpose(1, 2)


# ---------------------------------------------------------------------------
# Unit2Wav strict compatibility
# ---------------------------------------------------------------------------


@dataclass
class KeyCompat:
    n_model_keys: int
    n_checkpoint_keys: int
    n_matched: int
    missing: list[str]
    unexpected: list[str]
    shape_mismatches: list[dict[str, Any]]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.shape_mismatches)


def compare_state_dict(model: torch.nn.Module, state_dict: Mapping[str, torch.Tensor]) -> KeyCompat:
    reference = model.state_dict()
    shared = sorted(set(reference) & set(state_dict))
    mismatches = [
        {"param": key, "model": list(reference[key].shape), "checkpoint": list(state_dict[key].shape)}
        for key in shared
        if tuple(reference[key].shape) != tuple(state_dict[key].shape)
    ]
    return KeyCompat(
        n_model_keys=len(reference),
        n_checkpoint_keys=len(state_dict),
        n_matched=len(shared) - len(mismatches),
        missing=sorted(set(reference) - set(state_dict)),
        unexpected=sorted(set(state_dict) - set(reference)),
        shape_mismatches=mismatches,
    )


def check_config_buffers(state_dict: Mapping[str, torch.Tensor], spec: Unit2WavSpec) -> list[str]:
    """``strict=True`` only checks shapes; the scalar config buffers must also carry the right values."""
    expected = {
        "ddsp_model.sampling_rate": spec.sampling_rate,
        "ddsp_model.block_size": spec.block_size,
        "ddsp_model.win_length": spec.win_length,
    }
    problems = []
    for key, value in expected.items():
        tensor = state_dict.get(key)
        if tensor is None:
            problems.append(f"{key}: missing")
        elif tensor.numel() != 1 or float(tensor.reshape(-1)[0]) != float(value):
            problems.append(f"{key}: {tensor.reshape(-1)[:1].tolist()} != {value}")
    return problems


@dataclass
class ForwardCheck:
    ok: bool
    n_frames: int
    ddsp_loss: float | None = None
    reflow_loss: float | None = None
    infer_mel_shape: list[int] | None = None
    seconds: float = 0.0
    error: str | None = None


def run_forward_check(
    model: torch.nn.Module,
    mel_extractor: Any,
    spec: Unit2WavSpec,
    *,
    n_frames: int = 86,
    seed: int = 0,
    infer_step: int = 2,
) -> ForwardCheck:
    """Dummy training forward (ddsp_loss + reflow_loss) and a short reflow inference on CPU."""
    import torch

    started = time.perf_counter()
    try:
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        frames_per_sec = spec.sampling_rate / spec.block_size
        t = torch.arange(n_frames, dtype=torch.float32) / frames_per_sec
        f0 = (220.0 * 2.0 ** (0.5 * torch.sin(2 * math.pi * 5.0 * t) / 12.0)).view(1, n_frames, 1)
        units = 0.5 * torch.randn(1, n_frames, spec.n_unit, generator=generator)
        volume = torch.full((1, n_frames, 1), 0.1)
        aug_shift = torch.zeros(1, 1, 1)
        f0_audio = torch.repeat_interleave(f0.view(-1), spec.block_size)
        phase = torch.cumsum(2 * math.pi * f0_audio / spec.sampling_rate, dim=0)
        wav = sum(0.1 / k * torch.sin(k * phase) for k in range(1, 11)).unsqueeze(0)
        gt_spec = mel_extractor.extract(wav)
        model.eval()
        with torch.no_grad():
            ddsp_loss, reflow_loss = model(
                units,
                f0,
                volume,
                aug_shift=aug_shift,
                vocoder=mel_extractor,
                gt_spec=gt_spec,
                infer=False,
                t_start=0.0,
            )
            mel = model(
                units, f0, volume, aug_shift=aug_shift, vocoder=mel_extractor, infer=True,
                infer_step=infer_step, method="euler", t_start=0.0, use_tqdm=False,
            )  # fmt: skip
        values = [float(ddsp_loss), float(reflow_loss)]
        finite = all(math.isfinite(v) for v in values) and bool(torch.isfinite(mel).all())
        shape_ok = list(mel.shape) == [1, n_frames, spec.out_dims]
        error = None if finite and shape_ok else f"finite={finite} mel_shape={list(mel.shape)}"
        return ForwardCheck(
            ok=finite and shape_ok,
            n_frames=n_frames,
            ddsp_loss=values[0],
            reflow_loss=values[1],
            infer_mel_shape=list(mel.shape),
            seconds=round(time.perf_counter() - started, 3),
            error=error,
        )
    except Exception as exc:  # report, never crash the verification run
        return ForwardCheck(
            ok=False,
            n_frames=n_frames,
            seconds=round(time.perf_counter() - started, 3),
            error=f"{type(exc).__name__}: {exc}"[:2000],
        )


@dataclass
class CompatResult:
    ok: bool
    n_params: int
    keys: KeyCompat
    buffer_problems: list[str]
    strict_load_ok: bool
    strict_load_error: str | None
    forward: ForwardCheck | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["keys"]["ok"] = self.keys.ok
        return data


def verify_unit2wav_compat(
    state_dict: Mapping[str, torch.Tensor],
    spec: Unit2WavSpec,
    *,
    model_factory: Callable[[], torch.nn.Module],
    mel_extractor: Any | None = None,
    forward: bool = True,
    seed: int = 0,
    n_frames: int = 86,
) -> CompatResult:
    """Strict key/shape/buffer comparison, ``load_state_dict(strict=True)`` and a forward check."""
    import torch

    torch.manual_seed(seed)
    model = model_factory()
    keys = compare_state_dict(model, state_dict)
    buffers = check_config_buffers(state_dict, spec)
    try:
        model.load_state_dict(dict(state_dict), strict=True)
        strict_ok, strict_error = True, None
    except RuntimeError as exc:
        strict_ok, strict_error = False, str(exc)[:4000]
    forward_result: ForwardCheck | None = None
    if forward:
        if mel_extractor is None:
            forward_result = ForwardCheck(ok=False, n_frames=n_frames, error="no mel extractor supplied")
        elif strict_ok:
            forward_result = run_forward_check(model, mel_extractor, spec, n_frames=n_frames, seed=seed)
        else:
            forward_result = ForwardCheck(ok=False, n_frames=n_frames, error="skipped: strict load failed")
    ok = keys.ok and not buffers and strict_ok and forward_result is not None and forward_result.ok
    return CompatResult(
        ok=ok,
        n_params=int(sum(p.numel() for p in model.parameters())),
        keys=keys,
        buffer_problems=buffers,
        strict_load_ok=strict_ok,
        strict_load_error=strict_error,
        forward=forward_result,
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class PreparedPretrain:
    base_model: str
    install_root: Path
    model_checkpoint: ExportedCheckpoint
    assets: dict[str, InstalledAsset]
    report_path: Path
    report: dict[str, Any]


def _runtime_versions() -> dict[str, str]:
    import numpy
    import torch

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "ddsp_auto_trainer": __version__,
    }


def prepare_pretrain_assets(
    manifest: PretrainManifest,
    *,
    base_model: str,
    cache_dir: str | os.PathLike[str],
    install_root: str | os.PathLike[str],
    ddsp_svc_dir: str | os.PathLike[str],
    run_forward: bool = True,
    opener: Opener | None = None,
) -> PreparedPretrain:
    """Fetch + verify every asset, unpack the ``.sf_dlc``, prove strict Unit2Wav compatibility and
    write ``pretrain_compat_report.json``. Raises :class:`CompatibilityError` (after writing the
    report) when anything is incompatible."""
    if base_model not in manifest.base_models:
        raise PretrainError(f"unknown base model {base_model!r}")
    base = manifest.base_models[base_model]
    root = Path(install_root)
    root.mkdir(parents=True, exist_ok=True)
    sf_path = download_verified(
        base.source.url,
        download_path(cache_dir, base_model, base.source),
        sha256=base.sha256,
        size=base.size,
        opener=opener,
    )
    bundle = load_sf_dlc(sf_path, base)
    exported = export_model_checkpoint(bundle, root / "base_model" / base_model)
    assets = {
        name: fetch_and_install_asset(name, spec, cache_dir=cache_dir, install_root=root, opener=opener)
        for name, spec in manifest.assets.items()
    }
    mel_spec = manifest.assets["nsf_hifigan"].vocoder_mel
    assert mel_spec is not None  # guaranteed by PretrainManifest validation
    with import_official_ddsp_svc(ddsp_svc_dir, commit=manifest.ddsp_svc.commit) as official:
        result = verify_unit2wav_compat(
            bundle.state_dict,
            base.expected.unit2wav,
            model_factory=lambda: official.unit2wav_cls(*base.expected.unit2wav.constructor_args()),
            mel_extractor=MelExtractor(official.stft_cls, mel_spec),
            forward=run_forward,
        )
    unit2wav_report = result.to_dict()
    forward = unit2wav_report.get("forward")
    if isinstance(forward, dict):
        # Wall-clock timings are not part of compatibility and would make the hashed
        # compat report / staging manifest differ between otherwise identical runs.
        forward.pop("seconds", None)
    report = {
        "schema_version": 1,
        "ok": result.ok,
        "base_model": {
            "name": base_model,
            "source": base.source.model_dump(),
            "sha256": bundle.sha256,
            "size": bundle.size,
            "meta": bundle.meta,
            "meta_info": bundle.meta_info,
            "config_overrides": bundle.config_overrides,
            "global_step": bundle.global_step,
            "n_tensors": bundle.n_tensors,
            "n_params": bundle.n_params,
            "state_dict_sha256": bundle.state_dict_sha256,
            "pickle_audit": bundle.audit.to_dict(),
            "exported_model": {
                "path": exported.path.relative_to(root).as_posix(),
                "sha256": exported.sha256,
                "state_dict_sha256": exported.state_dict_sha256,
            },
        },
        "unit2wav": {"args": base.expected.unit2wav.model_dump(), **unit2wav_report},
        "ddsp_svc": manifest.ddsp_svc.model_dump(),
        "assets": {
            name: {
                "download_sha256": asset.download_sha256,
                "files": {dest: sha256_file(path) for dest, path in sorted(asset.files.items())},
                "checkpoint_audits": asset.checkpoint_audits,
            }
            for name, asset in sorted(assets.items())
        },
        "runtime": _runtime_versions(),
    }
    report_path = dump_json_safely(report, root / COMPAT_REPORT_NAME)
    if not result.ok:
        raise CompatibilityError(
            f"{base_model} is NOT strictly compatible with DDSP-SVC 6.3 Unit2Wav (see {COMPAT_REPORT_NAME})"
        )
    return PreparedPretrain(base_model, root, exported, assets, report_path, report)


# ---------------------------------------------------------------------------
# Private Kaggle dataset staging
# ---------------------------------------------------------------------------

_KAGGLE_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,49}$")
_KAGGLE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,48}[a-z0-9]$")


def stage_pretrain_dataset(
    prepared: PreparedPretrain,
    manifest: PretrainManifest,
    *,
    out_dir: str | os.PathLike[str],
    owner: str,
    slug: str,
) -> Path:
    """Create a flat, hash-verified staging folder for the *private* pretrain Kaggle dataset.

    Files are flattened (``<asset>__<basename>``) because ``kaggle datasets create`` skips
    sub-directories by default; ``pretrain_assets_manifest.json`` maps every staged file to its
    DDSP-SVC install path + SHA-256 so the remote runner can rebuild and re-verify the layout.
    ``dataset-metadata.json`` carries no visibility key: upload code must never pass -u/--public.
    """
    if not _KAGGLE_OWNER_RE.match(owner):
        raise SecurityPolicyError("invalid Kaggle owner")
    if not _KAGGLE_SLUG_RE.match(slug):
        raise SecurityPolicyError("invalid Kaggle dataset slug")
    if not prepared.report.get("ok"):
        raise CompatibilityError("refusing to stage pretrain assets that failed compatibility checks")
    forward = prepared.report.get("unit2wav", {}).get("forward")
    if not isinstance(forward, dict) or forward.get("ok") is not True:
        raise CompatibilityError(
            "refusing to stage pretrain assets without an affirmative Unit2Wav forward check "
            "(re-run prepare-pretrain without --skip-forward)"
        )
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise PretrainError("staging directory must be empty")
    out.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []

    def stage(src: Path, staged_name: str, install_path: str | None, role: str) -> None:
        if any(entry["name"] == staged_name for entry in entries):
            raise PretrainError(f"staged name collision: {staged_name}")
        dest = ensure_within(out, staged_name)
        _link_or_copy(src, dest)
        entry: dict[str, Any] = {
            "name": staged_name,
            "role": role,
            "sha256": sha256_file(dest),
            "size": dest.stat().st_size,
        }
        if install_path is not None:
            entry["install_path"] = install_path
        entries.append(entry)

    model = prepared.model_checkpoint
    stage(
        model.path,
        f"{prepared.base_model}__{model.path.name}",
        f"pretrain/{model.path.name}",
        "base_model_checkpoint",
    )
    if entries[-1]["sha256"] != model.sha256:
        raise IntegrityError("staged base model differs from the verified export")
    for name, asset in sorted(prepared.assets.items()):
        spec = manifest.assets[name]
        for item in spec.install:
            stage(asset.files[item.dest], f"{name}__{PurePosixPath(item.dest).name}", item.dest, name)
            if entries[-1]["sha256"] != item.sha256:
                raise IntegrityError(f"staged {item.dest} differs from the pinned sha256")
    # The compatibility report is hash-verified as part of the staging manifest, but it is not
    # a DDSP-SVC installable asset: it carries no ``install_path`` and must never become a pin.
    stage(prepared.report_path, COMPAT_REPORT_NAME, None, "compat_report")

    staging_manifest = {
        "schema_version": 1,
        "generated_by": f"ddsp-auto-trainer {__version__}",
        "ddsp_svc": manifest.ddsp_svc.model_dump(),
        "base_model": prepared.base_model,
        "base_model_source_sha256": prepared.report["base_model"]["sha256"],
        "state_dict_sha256": model.state_dict_sha256,
        "licenses": {name: spec.license_note for name, spec in manifest.assets.items()},
        "files": sorted(entries, key=lambda entry: entry["name"]),
    }
    dump_json_safely(staging_manifest, out / STAGING_MANIFEST_NAME)
    metadata = {
        "title": manifest.kaggle_dataset.title,
        "id": f"{owner}/{slug}",
        "licenses": [{"name": manifest.kaggle_dataset.license}],
        "subtitle": "Pinned, hash-verified DDSP-SVC 6.3 pretrain assets",
    }
    assert_dataset_metadata_private(metadata)
    metadata_path = dump_json_safely(metadata, out / "dataset-metadata.json")
    assert_dataset_metadata_file_private(metadata_path)
    return out


# ---------------------------------------------------------------------------
# Colab: in-VM download spec (``colab.pretrain_source: download``)
# ---------------------------------------------------------------------------

COLAB_PRETRAIN_TARGET_DIR = "/content/ddsp_in/pretrain"


def build_colab_download_spec(
    manifest: PretrainManifest,
    *,
    base_model: str,
    staging_manifest: Mapping[str, Any],
    target_dir: str = COLAB_PRETRAIN_TARGET_DIR,
) -> dict[str, Any]:
    """Map every installable entry of the local ``pretrain_assets_manifest.json`` to a pinned URL.

    URLs come from ``pretrain_manifest.yaml`` (``https://huggingface.co/<repo>/resolve/<rev>/<file>``
    for Hugging Face sources, the release URL otherwise). Staged name, install path, SHA-256 and
    size are copied verbatim from the staging manifest so the VM reproduces exactly the files the
    run-spec pins expect; ``remote.common.validate_pretrain_download`` re-checks that remotely.
    """
    if base_model not in manifest.base_models:
        raise PretrainError(f"unknown base model {base_model!r}")
    base = manifest.base_models[base_model]
    entries = staging_manifest.get("files") if isinstance(staging_manifest, Mapping) else None
    if not isinstance(entries, list):
        raise PretrainError("staging manifest has no files list")
    if staging_manifest.get("base_model") != base_model:
        raise PretrainError("staging manifest was built for a different base model")
    by_install = {
        str(entry["install_path"]): entry
        for entry in entries
        if isinstance(entry, Mapping) and "install_path" in entry
    }
    assets: list[dict[str, Any]] = []

    def staged(install_path: str) -> Mapping[str, Any]:
        entry = by_install.pop(install_path, None)
        if entry is None:
            raise PretrainError(f"staging manifest lacks install path {install_path}")
        return entry

    model_entry = base.expected.model_entry
    entry = staged(f"pretrain/{model_entry}")
    assets.append(
        {
            "name": entry["name"],
            "install_path": entry["install_path"],
            "kind": "sf_dlc",
            "url": base.source.url,
            "archive_sha256": base.sha256,
            "archive_size": base.size,
            "model_entry": model_entry,
            "state_dict_sha256": staging_manifest.get("state_dict_sha256"),
            "sha256": entry["sha256"],
            "size": entry["size"],
        }
    )
    for _name, spec in sorted(manifest.assets.items()):
        for item in spec.install:
            entry = staged(item.dest)
            if (entry["sha256"], entry["size"]) != (item.sha256, item.size):
                raise PretrainError(f"staged {item.dest} differs from pretrain_manifest.yaml")
            asset: dict[str, Any] = {
                "name": entry["name"],
                "install_path": item.dest,
                "url": spec.source.url,
                "sha256": item.sha256,
                "size": item.size,
            }
            if spec.archive == "zip":
                asset.update(
                    kind="zip_member",
                    member=item.member,
                    archive_sha256=spec.sha256,
                    archive_size=spec.size,
                )
            else:
                asset["kind"] = "file"
            assets.append(asset)
    if by_install:
        raise PretrainError(f"staging manifest has unmapped install paths: {sorted(by_install)[:3]}")
    return {"schema_version": 1, "target_dir": target_dir, "assets": assets}
