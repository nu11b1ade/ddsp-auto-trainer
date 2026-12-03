"""Security primitives shared by every stage.

* Secret redaction for logs / reports (``redact``, ``RedactingFormatter``, ``configure_logging``)
  and fail-closed secret detection for configs and metadata (``assert_no_secrets``).
* Private-only Kaggle policy assertions (CLI argv, ``kernel-metadata.json``,
  ``dataset-metadata.json``).
* Path containment (``ensure_within``, ``validate_relative_posix_path``) and Zip/Tar-Slip-safe
  extraction (``safe_extract_zip``, ``safe_extract_tar``).
* Integrity helpers (``sha256_file``, ``verify_sha256``).
* Static pickle opcode auditing of PyTorch zip checkpoints (``.pt`` / ``.sf_dlc`` / ``.ckpt``)
  with a strict global whitelist, followed by ``torch.load(weights_only=True)`` on the *same*
  in-memory bytes (``safe_torch_load``).

Nothing in this module imports torch at import time (it is imported lazily).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import pickletools
import re
import secrets
import stat
import tarfile
import zipfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SecurityPolicyError(RuntimeError):
    """Base class for every fail-closed security violation."""


class SecretLeakError(SecurityPolicyError):
    """A credential-like value was found where none is allowed."""


class PrivacyPolicyError(SecurityPolicyError):
    """Something tried to make a Kaggle resource public (or left visibility ambiguous)."""


class PathTraversalError(SecurityPolicyError):
    """A path escapes its allowed root (``..``, absolute path, symlink, Zip Slip...)."""


class UnsafeArchiveError(SecurityPolicyError):
    """An archive is malformed, ambiguous or contains forbidden entries."""


class UnsafePickleError(SecurityPolicyError):
    """A pickle stream contains forbidden opcodes or non-whitelisted globals."""


class IntegrityError(SecurityPolicyError):
    """SHA-256 / size verification failed."""


# ---------------------------------------------------------------------------
# Secret redaction & detection
# ---------------------------------------------------------------------------

REDACTED = "***REDACTED***"

#: Environment variables that always hold credentials (values are redacted wherever they appear).
SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "DEEPSEEK_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_TOKEN",
    "HUGGINGFACEHUB_API_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "WANDB_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GOOGLE_OAUTH_ACCESS_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS_JSON",
    "COLAB_RUNTIME_PROXY_TOKEN",
)

_SENSITIVE_NAME_RE = re.compile(
    r"(?i)^(?:kaggle_key|.*(?:^|_|-)(?:token|secret|password|passwd|api_?key|apikey|access_?key"
    r"|private_?key|client_?secret|cookie|credentials?))$"
)
#: A bare ``key`` field (kaggle.json) is only a credential when its value is credential-shaped;
#: ``{"key": "ddsp_model.unit2ctrl.weight"}`` in a report is not.
_CREDENTIAL_SHAPED_RE = re.compile(r"^[A-Za-z0-9_-]{16,}$")
_MIN_ENV_SECRET_LEN = 8


def is_sensitive_name(name: str) -> bool:
    """True if a variable / mapping key name denotes a credential (``HF_TOKEN``, ``api_key``...)."""
    return name.upper() in SENSITIVE_ENV_VARS or bool(_SENSITIVE_NAME_RE.match(name))


def _is_sensitive_field(key: Any, value: Any) -> bool:
    if not isinstance(key, str) or value in (None, "", [], {}, False):
        return False
    if key.lower() == "key":
        return isinstance(value, str) and bool(_CREDENTIAL_SHAPED_RE.match(value))
    return is_sensitive_name(key)


#: High-confidence credential formats. Used both for redaction and fail-closed detection.
_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    # Google OAuth2 access tokens (``ya29.``) and refresh tokens (``1//``) used by the Colab CLI.
    ("google_oauth_access_token", re.compile(r"\bya29\.[A-Za-z0-9._-]{10,}")),
    ("google_oauth_refresh_token", re.compile(r"(?<![A-Za-z0-9/:])1//[A-Za-z0-9._-]{10,}")),
    ("kaggle_api_token", re.compile(r"\bKGAT_[A-Za-z0-9_-]{16,}")),
    ("sk_api_key", re.compile(r"\bsk-(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{20,}")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")),
    ("aws_access_key_id", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    (
        "private_key_block",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    ),
)

#: Context-dependent credentials: keep the label, redact the value (redaction only).
_CONTEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "sensitive_assignment",
        re.compile(
            r"(?i)\b((?:[A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|APIKEY|ACCESS_KEY|PRIVATE_KEY))"
            r"|KAGGLE_KEY)\b(\s*[=:]\s*)(['\"]?)([^\s'\",;]{4,})"
        ),
        rf"\1\2\3{REDACTED}",
    ),
    (
        "json_credential",
        re.compile(
            r"(?i)(\"(?:key|token|api_key|apikey|access_token|refresh_token|password|secret|client_secret)\""
            r"\s*:\s*\")([^\"]+)(\")"
        ),
        rf"\1{REDACTED}\3",
    ),
    (
        # Colab runtime proxy header / JSON key / assignment (``X-Colab-Runtime-Proxy-Token: v``),
        # including JSON-escaped forms (``\"colab-runtime-proxy-token\":\"v\"``).
        "colab_runtime_proxy_token",
        re.compile(
            r"(?i)((?:x-)?colab[-_]runtime[-_]proxy[-_]token\\?[\"']?\s*[:=]\s*\\?[\"']?)"
            r"([^\s'\",;}]+)"
        ),
        rf"\1{REDACTED}",
    ),
    (
        # URL-encoded query parameters (``colab-runtime-proxy-token%3Dv``).
        "colab_runtime_proxy_token_urlencoded",
        re.compile(r"(?i)(colab[-_]runtime[-_]proxy[-_]token(?:%3[dD]|\\?=))([^&\s'\"<>]+)"),
        rf"\1{REDACTED}",
    ),
    (
        "authorization_header",
        re.compile(r"(?i)\b(authorization\s*[:=]\s*)((?:bearer|basic|token)\s+)?[^\s'\",]+"),
        rf"\1\2{REDACTED}",
    ),
    ("bearer_token", re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), rf"\1{REDACTED}"),
    ("cookie_header", re.compile(r"(?i)\b((?:set-)?cookie\s*[:=]\s*)[^\r\n]+"), rf"\1{REDACTED}"),
    ("url_userinfo", re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@]+@"), rf"\1{REDACTED}@"),
    (
        "url_query_secret",
        re.compile(
            r"(?i)([?&](?:token|access_token|refresh_token|api_key|apikey|key|sig|signature|x-amz-signature"
            r"|x-amz-credential|x-amz-security-token|policy|key-pair-id|password|secret|auth)=)[^&\s#'\"]+"
        ),
        rf"\1{REDACTED}",
    ),
)


def _sensitive_env_values(environ: Mapping[str, str] | None = None) -> list[str]:
    env = os.environ if environ is None else environ
    values = {
        value
        for name, value in env.items()
        if value and len(value) >= _MIN_ENV_SECRET_LEN and is_sensitive_name(name)
    }
    return sorted(values, key=len, reverse=True)


def redact(text: str, *, environ: Mapping[str, str] | None = None) -> str:
    """Return ``text`` with every credential-like substring replaced by ``***REDACTED***``.

    Covers: values of sensitive environment variables (``KAGGLE_KEY``, ``HF_TOKEN``, ...),
    known token formats (HF ``hf_``, Kaggle ``KGAT_``, ``sk-`` API keys, GitHub, AWS, JWT,
    PEM private keys), ``NAME=value`` assignments for sensitive names, kaggle.json style
    ``"key": "..."``, ``Authorization``/``Bearer``/``Cookie`` headers, URL userinfo and
    signed-URL query parameters.
    """
    if not text:
        return text
    out = str(text)
    for value in _sensitive_env_values(environ):
        out = out.replace(value, REDACTED)
    for _name, pattern, replacement in _CONTEXT_RULES:
        out = pattern.sub(replacement, out)
    for _name, pattern in _TOKEN_PATTERNS:
        out = pattern.sub(REDACTED, out)
    return out


def redact_obj(obj: Any, *, environ: Mapping[str, str] | None = None) -> Any:
    """Recursively redact a JSON-like structure (values of sensitive keys are fully replaced)."""
    if isinstance(obj, str):
        return redact(obj, environ=environ)
    if isinstance(obj, Mapping):
        result: dict[Any, Any] = {}
        for key, value in obj.items():
            if _is_sensitive_field(key, value):
                result[key] = REDACTED
            else:
                result[key] = redact_obj(value, environ=environ)
        return result
    if isinstance(obj, (list, tuple)):
        return type(obj)(redact_obj(v, environ=environ) for v in obj)
    return obj


@dataclass(frozen=True)
class SecretFinding:
    """Where a credential-like value was found. Never contains the secret itself."""

    location: str
    rule: str


def find_secrets(
    text: str, *, environ: Mapping[str, str] | None = None, contextual: bool = False
) -> list[str]:
    """Names of the credential rules matching ``text`` (empty list if clean).

    ``contextual=True`` additionally applies exactly the same contextual rules used by
    :func:`redact` (signed URLs, query-parameter tokens, headers, assignments...), so a value
    that would be redacted from a log is also detected by the fail-closed object scan. The
    default stays high-confidence-format only so scanning source code/docs does not flag the
    rule definitions themselves.
    """
    if not text:
        return []
    rules = [name for name, pattern in _TOKEN_PATTERNS if pattern.search(text)]
    if contextual:
        rules.extend(name for name, pattern, _replacement in _CONTEXT_RULES if pattern.search(text))
    env = os.environ if environ is None else environ
    for name, value in env.items():
        if value and len(value) >= _MIN_ENV_SECRET_LEN and is_sensitive_name(name) and value in text:
            rules.append(f"env:{name}")
    return rules


def scan_for_secrets(
    obj: Any,
    *,
    location: str = "$",
    environ: Mapping[str, str] | None = None,
    contextual: bool = True,
) -> list[SecretFinding]:
    """Walk a JSON/YAML-like structure and report credential-like values (fail-closed helper).

    Mapping keys are never echoed raw: a key that itself looks like a credential is redacted in
    the reported location before the error message is built.
    """
    findings: list[SecretFinding] = []
    if isinstance(obj, str):
        findings.extend(
            SecretFinding(location, rule)
            for rule in find_secrets(obj, environ=environ, contextual=contextual)
        )
    elif isinstance(obj, Mapping):
        for index, (key, value) in enumerate(obj.items()):
            label = redact(str(key), environ=environ) if isinstance(key, str) else f"#{index}"
            child = f"{location}.{label}"
            if isinstance(key, str):
                findings.extend(
                    SecretFinding(f"{location}[{label}]", rule)
                    for rule in find_secrets(key, environ=environ, contextual=contextual)
                )
                if _is_sensitive_field(key, value):
                    findings.append(SecretFinding(child, "sensitive_key_with_value"))
            findings.extend(scan_for_secrets(value, location=child, environ=environ, contextual=contextual))
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            findings.extend(
                scan_for_secrets(
                    value, location=f"{location}[{index}]", environ=environ, contextual=contextual
                )
            )
    return findings


def assert_no_secrets(
    obj: Any,
    *,
    context: str,
    environ: Mapping[str, str] | None = None,
    contextual: bool = True,
) -> None:
    """Raise :class:`SecretLeakError` if ``obj`` contains anything credential-like.

    The error message names the location and the rule, never the secret value.
    """
    findings = scan_for_secrets(obj, environ=environ, contextual=contextual)
    if findings:
        where = ", ".join(f"{f.location} ({f.rule})" for f in findings[:5])
        raise SecretLeakError(
            f"{context}: credential-like value detected at {where}. Secrets must only come from "
            "environment variables / the Kaggle CLI credential store and must never be written to "
            "code, configs, metadata, logs or reports."
        )


class RedactingFormatter(logging.Formatter):
    """Formatter that redacts the fully rendered record (message, args and traceback)."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


class RedactingFilter(logging.Filter):
    """Filter that redacts ``record.msg``/``args``/``exc_text`` before any handler sees them."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed %-format; still redact the raw template
            message = str(record.msg)
        record.msg = redact(message)
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


_HANDLER_MARK = "_ddsp_auto_trainer_redacting"


def _attach_redacting_filter(handler: logging.Handler) -> None:
    if not any(isinstance(item, RedactingFilter) for item in handler.filters):
        handler.addFilter(RedactingFilter())


def _redact_existing_handlers() -> None:
    """Attach the redacting filter to every handler already installed on the root/named loggers.

    Third-party libraries (or a host application embedding the CLI) may install handlers before
    :func:`configure_logging` runs; those handlers must not bypass redaction.
    """
    for handler in logging.getLogger().handlers:
        _attach_redacting_filter(handler)
    for logger in logging.Logger.manager.loggerDict.values():
        if isinstance(logger, logging.Logger):
            for handler in logger.handlers:
                _attach_redacting_filter(handler)


def configure_logging(level: int | str = "INFO", stream: IO[str] | None = None) -> logging.Logger:
    """Install a redacting stream handler on the root logger (idempotent).

    The filter is also attached to handlers that already exist on the root logger and on any
    named logger, so pre-existing logging configuration cannot leak credentials.
    """
    root = logging.getLogger()
    _redact_existing_handlers()
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter())
    setattr(handler, _HANDLER_MARK, True)
    root.addHandler(handler)
    root.setLevel(level)
    logging.captureWarnings(True)
    return root


# ---------------------------------------------------------------------------
# Kaggle private-only policy
# ---------------------------------------------------------------------------

_PUBLIC_LONG_OPTION = "--public"
_KERNEL_VISIBILITY_ALIASES = ("isPrivate", "private", "public", "isPublic", "is_public", "visibility")
_DATASET_VISIBILITY_KEYS = (
    "isPrivate",
    "is_private",
    "private",
    "public",
    "isPublic",
    "is_public",
    "visibility",
)


def assert_private_cli_args(argv: Sequence[str]) -> None:
    """Refuse any Kaggle CLI argv that could make a resource public.

    Rejects ``-u``, ``--public``, ``--public=...``, argparse prefix abbreviations
    (``--pu``, ``--publ``...) and clustered short options containing ``u`` (``-qu``).
    Fail-closed: some harmless tokens (e.g. a value starting with ``-u``) are rejected too.
    """
    for raw in argv:
        token = str(raw)
        if token.startswith("--"):
            name = token.split("=", 1)[0].lower()
            if len(name) > 2 and _PUBLIC_LONG_OPTION.startswith(name):
                raise PrivacyPolicyError(
                    f"Kaggle argument {token!r} would publish the resource; Kaggle resources stay private"
                )
        elif token.startswith("-") and len(token) > 1:
            letters = token[1:].split("=", 1)[0]
            if "u" in letters.lower():
                raise PrivacyPolicyError(
                    f"Kaggle argument {token!r} contains -u (--public); datasets/kernels must stay private"
                )


def assert_kernel_metadata_private(metadata: Mapping[str, Any]) -> None:
    """``kernel-metadata.json`` must carry ``"is_private": true`` (a JSON boolean) and no secrets."""
    if not isinstance(metadata, Mapping):
        raise PrivacyPolicyError("kernel metadata must be a JSON object")
    if metadata.get("is_private") is not True:
        raise PrivacyPolicyError(
            'kernel-metadata.json must contain "is_private": true (JSON boolean); refusing to push'
        )
    aliases = [key for key in _KERNEL_VISIBILITY_ALIASES if key in metadata]
    if aliases:
        raise PrivacyPolicyError(f"kernel-metadata.json contains ambiguous visibility keys {aliases}")
    assert_no_secrets(dict(metadata), context="kernel-metadata.json")


def assert_dataset_metadata_private(metadata: Mapping[str, Any]) -> None:
    """``dataset-metadata.json`` must not carry any visibility key (privacy = never pass -u/--public)."""
    if not isinstance(metadata, Mapping):
        raise PrivacyPolicyError("dataset metadata must be a JSON object")
    present = [key for key in _DATASET_VISIBILITY_KEYS if key in metadata]
    if present:
        raise PrivacyPolicyError(
            f"dataset-metadata.json must not contain visibility keys {present}; Kaggle datasets are kept "
            "private by never passing -u/--public"
        )
    assert_no_secrets(dict(metadata), context="dataset-metadata.json")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    duplicates = sorted(key for key, count in Counter(key for key, _ in pairs).items() if count > 1)
    if duplicates:
        # Do not echo the duplicate key names: a key can itself be credential-shaped.
        raise SecurityPolicyError(
            f"{len(duplicates)} duplicate JSON key(s) in metadata (ambiguous JSON object)"
        )
    return dict(pairs)


def _reject_json_constant(name: str) -> Any:
    raise SecurityPolicyError(f"non-standard JSON constant {name!r} is not allowed")


def parse_json_strict_bytes(data: bytes, *, max_bytes: int = 1 << 20, name: str = "JSON") -> Any:
    """Parse already-read bytes rejecting duplicate keys, NaN/Infinity and oversized input.

    Callers that must bind verification and parsing to the *same* bytes (one open/read)
    use this instead of :func:`load_json_strict`, which re-opens the path.
    """
    if len(data) > max_bytes:
        raise SecurityPolicyError(f"{name}: JSON larger than {max_bytes} bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SecurityPolicyError(f"{name}: JSON is not valid UTF-8") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except ValueError as exc:
        raise SecurityPolicyError(f"{name}: invalid JSON: {exc}") from exc


def load_json_strict(path: str | os.PathLike[str], *, max_bytes: int = 1 << 20) -> Any:
    """Parse JSON rejecting duplicate keys, NaN/Infinity and oversized files.

    The size bound is enforced with a stat call and a bounded read (``max_bytes + 1``) so a
    hostile multi-gigabyte file can never be fully allocated just to be rejected.
    """
    target = Path(path)
    try:
        size = target.stat().st_size
    except OSError:
        raise
    if size > max_bytes:
        raise SecurityPolicyError(f"{target.name}: JSON file larger than {max_bytes} bytes")
    with target.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise SecurityPolicyError(f"{target.name}: JSON file larger than {max_bytes} bytes")
    return parse_json_strict_bytes(data, max_bytes=max_bytes, name=target.name)


def assert_kernel_metadata_file_private(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Re-parse ``kernel-metadata.json`` from disk and assert privacy (run right before ``push``)."""
    metadata = load_json_strict(path)
    assert_kernel_metadata_private(metadata)
    return metadata


def assert_dataset_metadata_file_private(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Re-parse ``dataset-metadata.json`` from disk and assert privacy (run right before upload)."""
    metadata = load_json_strict(path)
    assert_dataset_metadata_private(metadata)
    return metadata


# ---------------------------------------------------------------------------
# Symlink-safe temporary files / atomic writes
# ---------------------------------------------------------------------------


def ensure_directory_not_symlink(
    path: str | os.PathLike[str], *, create: bool = False, what: str = "directory"
) -> Path:
    """Return ``path`` after rejecting a symlinked target (and optionally creating it)."""
    target = Path(path)
    if target.is_symlink():
        raise PathTraversalError(f"{what} must not be a symlink: {target.name}")
    if create:
        target.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise PathTraversalError(f"{what} must not be a symlink: {target.name}")
    return target


def temp_path_for(target: str | os.PathLike[str]) -> Path:
    """Return a randomized, not-yet-created temp path beside ``target`` (symlink-checked)."""
    destination = Path(target)
    if destination.is_symlink():
        raise PathTraversalError(f"refusing to write through a symlinked target: {destination.name}")
    parent = ensure_directory_not_symlink(destination.parent, create=True, what="temporary parent")
    return parent / f".{destination.name}.{secrets.token_hex(16)}.tmp"


def open_exclusive_temp(target: str | os.PathLike[str], mode: str = "wb") -> tuple[IO[Any], Path]:
    """Open a randomized ``O_CREAT|O_EXCL|O_NOFOLLOW`` temporary file beside ``target``.

    The destination and its parent are rejected if they are symlinks. The returned file has mode
    ``0600``; callers own it and must either ``os.replace`` it onto the destination or unlink it.
    Random names prevent another process from pre-creating/symlink-attacking a predictable
    ``*.part`` path.
    """
    destination = Path(target)
    if destination.is_symlink():
        raise PathTraversalError(f"refusing to write through a symlinked target: {destination.name}")
    ensure_directory_not_symlink(destination.parent, create=True, what="temporary parent")
    for _attempt in range(16):
        candidate = temp_path_for(destination)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(candidate, flags, 0o600)
        except FileExistsError:
            continue
        try:
            return os.fdopen(descriptor, mode), candidate
        except BaseException:
            os.close(descriptor)
            candidate.unlink(missing_ok=True)
            raise
    raise SecurityPolicyError("could not allocate an exclusive temporary file (name collisions)")


def atomic_write_bytes(target: str | os.PathLike[str], data: bytes, *, fsync: bool = True) -> Path:
    """Write ``data`` through an exclusive temp file and atomically replace ``target``."""
    destination = Path(target)
    handle, tmp = open_exclusive_temp(destination, "wb")
    try:
        with handle:
            handle.write(data)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    return destination


def atomic_write_text(
    target: str | os.PathLike[str], text: str, *, encoding: str = "utf-8", fsync: bool = True
) -> Path:
    destination = Path(target)
    handle, tmp = open_exclusive_temp(destination, "w")
    try:
        with handle:
            handle.write(text)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    return destination


def dump_json_safely(obj: Any, path: str | os.PathLike[str], *, context: str | None = None) -> Path:
    """Secret-check ``obj`` (fail-closed) then write it as stable, sorted JSON atomically."""
    target = Path(path)
    assert_no_secrets(obj, context=context or target.name)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(target, text)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _reject_nul(value: str | os.PathLike[str]) -> None:
    if "\x00" in os.fspath(value):
        raise PathTraversalError("path contains a NUL byte")


def ensure_within(root: str | os.PathLike[str], candidate: str | os.PathLike[str]) -> Path:
    """Resolve ``candidate`` (relative paths are taken relative to ``root``) and require that the
    *resolved* path (symlinks followed) stays inside ``root``. Returns the resolved path."""
    _reject_nul(root)
    _reject_nul(candidate)
    root_resolved = Path(root).resolve()
    cand = Path(candidate)
    full = cand if cand.is_absolute() else root_resolved / cand
    resolved = full.resolve()
    if resolved != root_resolved and not resolved.is_relative_to(root_resolved):
        raise PathTraversalError(
            f"path {os.fspath(candidate)!r} escapes its allowed root {root_resolved.name!r}"
        )
    return resolved


def validate_relative_posix_path(name: str, *, what: str = "path") -> PurePosixPath:
    """Validate an untrusted relative POSIX path (archive member, manifest destination...).

    Rejects empty names, NUL bytes, backslashes, absolute paths, Windows drive letters and any
    ``..`` component. Returns the normalised path (``.`` components dropped).
    """
    if not isinstance(name, str) or not name.strip():
        raise PathTraversalError(f"empty {what}")
    if "\x00" in name:
        raise PathTraversalError(f"{what} contains a NUL byte")
    if "\\" in name:
        raise PathTraversalError(f"{what} {name!r} contains a backslash")
    if name.startswith("/") or _WINDOWS_DRIVE_RE.match(name):
        raise PathTraversalError(f"{what} {name!r} is absolute")
    parts = [part for part in PurePosixPath(name).parts if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise PathTraversalError(f"{what} {name!r} contains '..'")
    if not parts:
        raise PathTraversalError(f"{what} {name!r} is empty after normalisation")
    return PurePosixPath(*parts)


def safe_join(root: str | os.PathLike[str], *parts: str) -> Path:
    """Join untrusted relative components under ``root`` (each validated, result contained)."""
    relative = PurePosixPath(*(validate_relative_posix_path(part) for part in parts))
    return ensure_within(root, Path(*relative.parts))


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def is_sha256_hex(value: Any) -> bool:
    """Return whether ``value`` is a lowercase 64-character hexadecimal SHA-256 digest."""
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str], *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(
    path: str | os.PathLike[str], expected_sha256: str, *, expected_size: int | None = None
) -> str:
    """Verify size (optional) and SHA-256 of a file; raise :class:`IntegrityError` on mismatch."""
    expected = expected_sha256.lower()
    if not is_sha256_hex(expected):
        raise IntegrityError(f"invalid expected sha256 {expected_sha256!r}")
    target = Path(path)
    if expected_size is not None and target.stat().st_size != expected_size:
        raise IntegrityError(f"{target.name}: size {target.stat().st_size} != expected {expected_size} bytes")
    actual = sha256_file(target)
    if actual != expected:
        raise IntegrityError(f"{target.name}: sha256 {actual} != expected {expected}")
    return actual


# ---------------------------------------------------------------------------
# Archives
# ---------------------------------------------------------------------------


def _zip_entry_is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def _validated_infos(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos = zf.infolist()
    counts = Counter(info.filename for info in infos)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise UnsafeArchiveError(f"archive has duplicate entries {duplicates[:5]}")
    for info in infos:
        try:
            validate_relative_posix_path(info.filename, what="archive member")
        except PathTraversalError as exc:
            raise UnsafeArchiveError(str(exc)) from exc
        if _zip_entry_is_symlink(info):
            raise UnsafeArchiveError(f"archive member {info.filename!r} is a symlink")
        if info.flag_bits & 0x1:
            raise UnsafeArchiveError(f"archive member {info.filename!r} is encrypted")
    return infos


def safe_extract_zip(
    zip_path: str | os.PathLike[str],
    dest_root: str | os.PathLike[str],
    members: Mapping[str, str],
    *,
    expected: Mapping[str, tuple[str, int]] | None = None,
    max_total_bytes: int = 4 << 30,
) -> dict[str, Path]:
    """Extract *only* the listed members (``member name -> destination relative path``).

    Every archive entry is validated (no ``..``/absolute names, no symlinks, no encryption, no
    duplicates); destinations are contained in ``dest_root``; sizes are bounded and checked while
    streaming (lying headers / zip bombs); ``expected`` optionally pins ``(sha256, size)`` per
    member. Files are written to randomized exclusive temp files then atomically renamed.
    """
    extracted: dict[str, Path] = {}
    total = 0
    with zipfile.ZipFile(zip_path) as zf:
        index = {info.filename: info for info in _validated_infos(zf)}
        for member, dest_rel in members.items():
            info = index.get(member)
            if info is None:
                raise UnsafeArchiveError(f"archive is missing required member {member!r}")
            if info.is_dir():
                raise UnsafeArchiveError(f"archive member {member!r} is a directory")
            total += info.file_size
            if total > max_total_bytes:
                raise UnsafeArchiveError(f"archive extraction exceeds {max_total_bytes} bytes")
            dest = ensure_within(
                dest_root, Path(*validate_relative_posix_path(dest_rel, what="destination").parts)
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_handle, tmp = open_exclusive_temp(dest, "wb")
            digest = hashlib.sha256()
            written = 0
            try:
                with zf.open(info) as src, tmp_handle as out:
                    while chunk := src.read(1 << 20):
                        written += len(chunk)
                        if written > info.file_size:
                            raise UnsafeArchiveError(f"archive member {member!r} is larger than declared")
                        digest.update(chunk)
                        out.write(chunk)
                if written != info.file_size:
                    raise UnsafeArchiveError(f"archive member {member!r} is truncated")
                if expected is not None and member in expected:
                    want_sha, want_size = expected[member]
                    if written != want_size or digest.hexdigest() != want_sha.lower():
                        raise IntegrityError(
                            f"archive member {member!r}: sha256/size mismatch "
                            f"({digest.hexdigest()}, {written}) != ({want_sha}, {want_size})"
                        )
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            tmp.replace(dest)
            extracted[member] = dest
    return extracted


def _validated_tar_members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    """Index regular-file members by validated relative posix name; reject unsafe entries."""
    members = archive.getmembers()
    counts = Counter(member.name for member in members)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise UnsafeArchiveError(f"archive has duplicate entries {duplicates[:5]}")
    index: dict[str, tarfile.TarInfo] = {}
    canonical: dict[str, str] = {}
    for member in members:
        try:
            name = validate_relative_posix_path(member.name, what="archive member").as_posix()
        except PathTraversalError as exc:
            raise UnsafeArchiveError(str(exc)) from exc
        previous = canonical.get(name)
        if previous is not None:
            raise UnsafeArchiveError(
                f"archive members {previous!r} and {member.name!r} collide after canonicalisation"
            )
        canonical[name] = member.name
        if member.isdir():
            continue
        if member.issym() or member.islnk():
            raise UnsafeArchiveError(f"archive member {member.name!r} is a link")
        if not member.isfile():
            raise UnsafeArchiveError(f"archive member {member.name!r} is not a regular file")
        index[name] = member
    return index


def safe_extract_tar(
    tar_path: str | os.PathLike[str],
    dest_root: str | os.PathLike[str],
    members: Mapping[str, str] | None = None,
    *,
    expected: Mapping[str, tuple[str, int]] | None = None,
    max_total_bytes: int = 4 << 30,
) -> dict[str, Path]:
    """Tar analogue of :func:`safe_extract_zip` (Tar-Slip-safe, streamed, hash-pinned).

    When ``members`` is ``None`` every regular file in the archive is extracted at its archive
    path (used for trusted ``git archive`` exports, still validated against links/traversal).
    """
    extracted: dict[str, Path] = {}
    total = 0
    with tarfile.open(tar_path, "r:*") as archive:
        index = _validated_tar_members(archive)
        selected = {name: name for name in index} if members is None else members
        for member_name, dest_rel in selected.items():
            member = index.get(member_name)
            if member is None:
                raise UnsafeArchiveError(f"archive is missing required member {member_name!r}")
            total += member.size
            if total > max_total_bytes:
                raise UnsafeArchiveError(f"archive extraction exceeds {max_total_bytes} bytes")
            dest = ensure_within(
                dest_root, Path(*validate_relative_posix_path(dest_rel, what="destination").parts)
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_handle, tmp = open_exclusive_temp(dest, "wb")
            digest = hashlib.sha256()
            written = 0
            try:
                source = archive.extractfile(member)
                if source is None:  # pragma: no cover - guarded by isfile() above
                    raise UnsafeArchiveError(f"archive member {member_name!r} has no data")
                with source, tmp_handle as out:
                    while chunk := source.read(1 << 20):
                        written += len(chunk)
                        if written > member.size:
                            raise UnsafeArchiveError(
                                f"archive member {member_name!r} is larger than declared"
                            )
                        digest.update(chunk)
                        out.write(chunk)
                if written != member.size:
                    raise UnsafeArchiveError(f"archive member {member_name!r} is truncated")
                if expected is not None and member_name in expected:
                    want_sha, want_size = expected[member_name]
                    if written != want_size or digest.hexdigest() != want_sha.lower():
                        raise IntegrityError(
                            f"archive member {member_name!r}: sha256/size mismatch "
                            f"({digest.hexdigest()}, {written}) != ({want_sha}, {want_size})"
                        )
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            tmp.replace(dest)
            extracted[member_name] = dest
    return extracted


# ---------------------------------------------------------------------------
# Static pickle opcode audit for PyTorch zip checkpoints
# ---------------------------------------------------------------------------

#: Globals needed to rebuild plain tensors / state dicts. Everything else is rejected.
TORCH_SAFE_GLOBALS: frozenset[str] = frozenset(
    {
        "collections.OrderedDict",
        "torch._utils._rebuild_tensor_v2",
        "torch._utils._rebuild_parameter",
        "torch.FloatStorage",
        "torch.DoubleStorage",
        "torch.HalfStorage",
        "torch.BFloat16Storage",
        "torch.LongStorage",
        "torch.IntStorage",
        "torch.ShortStorage",
        "torch.CharStorage",
        "torch.ByteStorage",
        "torch.BoolStorage",
    }
)

#: Item size in bytes for every whitelisted torch storage type.
TORCH_STORAGE_ITEM_SIZES: dict[str, int] = {
    "torch.FloatStorage": 4,
    "torch.DoubleStorage": 8,
    "torch.HalfStorage": 2,
    "torch.BFloat16Storage": 2,
    "torch.LongStorage": 8,
    "torch.IntStorage": 4,
    "torch.ShortStorage": 2,
    "torch.CharStorage": 1,
    "torch.ByteStorage": 1,
    "torch.BoolStorage": 1,
}

_STRING_OPS = frozenset(
    {"UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "STRING", "BINSTRING", "SHORT_BINSTRING"}
)
_PUT_OPS = frozenset({"PUT", "BINPUT", "LONG_BINPUT"})
_GET_OPS = frozenset({"GET", "BINGET", "LONG_BINGET"})

#: Data-construction opcodes only. INST/OBJ/NEWOBJ/NEWOBJ_EX/EXT*/PERSID/out-of-band buffers
#: (protocol 5) are rejected; GLOBAL/STACK_GLOBAL are checked against the whitelist and REDUCE may
#: only call a whitelisted global.
_ALLOWED_OPCODES = frozenset(
    {
        "PROTO", "FRAME", "STOP", "MARK", "POP", "POP_MARK", "DUP",
        "NONE", "NEWTRUE", "NEWFALSE",
        "INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4",
        "FLOAT", "BINFLOAT",
        "BINBYTES", "SHORT_BINBYTES", "BINBYTES8",
        "EMPTY_LIST", "APPEND", "APPENDS", "LIST",
        "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3",
        "EMPTY_DICT", "DICT", "SETITEM", "SETITEMS",
        "EMPTY_SET", "ADDITEMS", "FROZENSET",
        "MEMOIZE", "GLOBAL", "STACK_GLOBAL", "REDUCE", "BUILD", "BINPERSID",
    }
    | _STRING_OPS
    | _PUT_OPS
    | _GET_OPS
)  # fmt: skip


@dataclass(frozen=True)
class _Str:
    value: str


@dataclass(frozen=True)
class _Global:
    qualname: str


@dataclass(frozen=True)
class _Tuple:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class StorageDeclaration:
    """A ``BINPERSID`` storage declaration (type, archive key, number of elements)."""

    storage_type: str
    key: str
    numel: int


class _Other:
    __slots__ = ()


_OTHER = _Other()


@dataclass(frozen=True)
class PickleAudit:
    """Result of auditing one pickle stream."""

    globals_used: tuple[str, ...]
    opcode_counts: dict[str, int]
    n_persistent_ids: int
    n_bytes: int
    storage_declarations: tuple[StorageDeclaration, ...]


def audit_pickle_bytes(data: bytes, *, allowed_globals: Iterable[str] = TORCH_SAFE_GLOBALS) -> PickleAudit:
    """Statically audit a pickle stream without executing it.

    A symbolic stack machine follows every opcode (including memo PUT/GET and MARK handling) so
    that ``STACK_GLOBAL`` operands are resolved exactly as the real unpickler would resolve them
    (heuristics such as "the last two strings" can be bypassed with POP/memo tricks).
    """
    allowed = frozenset(allowed_globals)
    stack: list[Any] = []
    marks: list[int] = []
    memo: dict[int, Any] = {}
    counts: Counter[str] = Counter()
    used: set[str] = set()
    declarations: list[StorageDeclaration] = []
    n_pid = 0
    stop_pos: int | None = None

    def fail(message: str, pos: int) -> UnsafePickleError:
        return UnsafePickleError(f"pickle offset {pos}: {message}")

    def pop(pos: int) -> Any:
        floor = marks[-1] if marks else 0
        if len(stack) <= floor:
            raise fail("stack underflow", pos)
        return stack.pop()

    def check_global(module: str, attr: str, pos: int) -> _Global:
        qualname = f"{module}.{attr}"
        # Canonical split only: a dotted attribute ("torch" + "_utils.x") resolves through an
        # attribute chain and is rejected even if the joined name is whitelisted.
        if "." in attr or qualname not in allowed:
            raise fail(f"forbidden global {module!r} {attr!r}", pos)
        used.add(qualname)
        return _Global(qualname)

    def persistent_id(value: Any, pos: int) -> StorageDeclaration:
        if not isinstance(value, _Tuple) or len(value.items) != 5:
            raise fail("BINPERSID must reference a 5-tuple storage declaration", pos)
        kind, storage, key, location, numel = value.items
        if not isinstance(kind, _Str) or kind.value != "storage":
            raise fail("BINPERSID kind is not 'storage'", pos)
        if not isinstance(storage, _Global) or storage.qualname not in TORCH_STORAGE_ITEM_SIZES:
            raise fail("BINPERSID storage type is not whitelisted", pos)
        if not isinstance(key, _Str) or not re.fullmatch(r"[0-9]{1,20}", key.value):
            raise fail("BINPERSID storage key is not a decimal string", pos)
        if not isinstance(location, _Str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", location.value):
            raise fail("BINPERSID storage location is invalid", pos)
        if isinstance(numel, bool) or not isinstance(numel, int) or numel < 0:
            raise fail("BINPERSID storage size is invalid", pos)
        return StorageDeclaration(storage.qualname, key.value, numel)

    try:
        for opcode, arg, pos in pickletools.genops(data):
            name = opcode.name
            counts[name] += 1
            if name not in _ALLOWED_OPCODES:
                raise fail(f"forbidden opcode {name}", pos)
            if name == "MARK":
                marks.append(len(stack))
            elif name in _STRING_OPS:
                stack.append(_Str(arg if isinstance(arg, str) else repr(arg)))
            elif name in {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"}:
                stack.append(int(arg))
            elif name == "NEWTRUE":
                stack.append(True)
            elif name == "NEWFALSE":
                stack.append(False)
            elif name == "GLOBAL":
                module, _, attr = str(arg).partition(" ")
                stack.append(check_global(module, attr, pos))
            elif name == "STACK_GLOBAL":
                attr, module = pop(pos), pop(pos)
                if not isinstance(attr, _Str) or not isinstance(module, _Str):
                    raise fail("STACK_GLOBAL operands are not plain strings", pos)
                stack.append(check_global(module.value, attr.value, pos))
            elif name in _PUT_OPS or name == "MEMOIZE":
                floor = marks[-1] if marks else 0
                if len(stack) <= floor:
                    raise fail(f"{name} on empty stack", pos)
                memo[len(memo) if name == "MEMOIZE" else int(arg)] = stack[-1]
            elif name in _GET_OPS:
                if int(arg) not in memo:
                    raise fail(f"{name} of unknown memo index {arg}", pos)
                stack.append(memo[int(arg)])
            elif name == "DUP":
                top = pop(pos)
                stack.extend([top, top])
            elif name == "EMPTY_TUPLE":
                stack.append(_Tuple(()))
            elif name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
                count = int(name[-1])
                items = [pop(pos) for _ in range(count)]
                items.reverse()
                stack.append(_Tuple(tuple(items)))
            elif name == "TUPLE":
                if not marks:
                    raise fail("TUPLE without MARK", pos)
                floor = marks.pop()
                items = tuple(stack[floor:])
                del stack[floor:]
                stack.append(_Tuple(items))
            elif name == "BINPERSID":
                declaration = persistent_id(pop(pos), pos)
                declarations.append(declaration)
                n_pid += 1
                stack.append(_OTHER)
            elif name == "REDUCE":
                pop(pos)  # args tuple
                func = pop(pos)
                if not isinstance(func, _Global):
                    raise fail("REDUCE target is not a whitelisted global", pos)
                stack.append(_OTHER)
            else:
                before = list(opcode.stack_before)
                if pickletools.markobject in before:
                    if not marks:
                        raise fail(f"{name} without MARK", pos)
                    del stack[marks.pop() :]
                    pre = before[: before.index(pickletools.markobject)]
                    for _ in pre:
                        pop(pos)
                else:
                    for _ in before:
                        pop(pos)
                stack.extend(_OTHER for _ in opcode.stack_after)
                if name == "STOP":
                    stop_pos = pos
    except UnsafePickleError:
        raise
    except Exception as exc:  # malformed stream (unknown opcode, truncated data, bad memo...)
        raise UnsafePickleError(f"malformed pickle stream: {exc}") from exc
    if stop_pos is None:
        raise UnsafePickleError("pickle stream has no STOP opcode")
    if stop_pos + 1 != len(data):
        raise UnsafePickleError(f"{len(data) - stop_pos - 1} trailing bytes after STOP")
    return PickleAudit(
        globals_used=tuple(sorted(used)),
        opcode_counts=dict(sorted(counts.items())),
        n_persistent_ids=n_pid,
        n_bytes=len(data),
        storage_declarations=tuple(declarations),
    )


@dataclass(frozen=True)
class CheckpointAuditReport:
    """Static audit summary of a PyTorch zip checkpoint (safe to serialise into reports)."""

    archive_prefix: str
    n_entries: int
    n_storage_records: int
    total_uncompressed_bytes: int
    pickle: PickleAudit

    def to_dict(self) -> dict[str, Any]:
        return {
            "archive_prefix": self.archive_prefix,
            "n_entries": self.n_entries,
            "n_storage_records": self.n_storage_records,
            "total_uncompressed_bytes": self.total_uncompressed_bytes,
            "pickle_globals": list(self.pickle.globals_used),
            "pickle_opcode_counts": self.pickle.opcode_counts,
            "pickle_persistent_ids": self.pickle.n_persistent_ids,
            "pickle_bytes": self.pickle.n_bytes,
        }


def audit_torch_zip(
    source: str | os.PathLike[str] | bytes,
    *,
    allowed_globals: Iterable[str] = TORCH_SAFE_GLOBALS,
    max_pickle_bytes: int = 64 << 20,
    max_total_bytes: int = 8 << 30,
) -> CheckpointAuditReport:
    """Audit a PyTorch *zip* checkpoint (``torch.save`` format) without unpickling it.

    Requirements (fail-closed): valid zip; no duplicate / traversing / symlink / encrypted entries;
    one common top-level prefix; exactly one pickle (``<prefix>/data.pkl``); no TorchScript
    (``code/``, ``constants.pkl``); pickle passes :func:`audit_pickle_bytes`. Legacy (non-zip)
    torch serialisation is rejected.
    """
    stream: IO[bytes] | str | os.PathLike[str] = io.BytesIO(source) if isinstance(source, bytes) else source
    if not zipfile.is_zipfile(stream):
        raise UnsafePickleError("not a PyTorch zip archive (legacy/raw pickle checkpoints are rejected)")
    if isinstance(stream, io.BytesIO):
        stream.seek(0)
    try:
        with zipfile.ZipFile(stream) as zf:
            infos = _validated_infos(zf)
            names = [info.filename for info in infos]
            prefixes = {PurePosixPath(name).parts[0] for name in names}
            if len(prefixes) != 1:
                raise UnsafeArchiveError(
                    f"expected one top-level archive prefix, found {sorted(prefixes)[:5]}"
                )
            prefix = prefixes.pop()
            total = sum(info.file_size for info in infos)
            if total > max_total_bytes:
                raise UnsafeArchiveError(f"checkpoint expands to {total} bytes (> {max_total_bytes})")
            pickles = [name for name in names if name.endswith(".pkl")]
            if pickles != [f"{prefix}/data.pkl"]:
                raise UnsafePickleError(f"expected exactly one '{prefix}/data.pkl', found {pickles}")
            if any(name.startswith(f"{prefix}/code/") for name in names):
                raise UnsafePickleError("TorchScript archives are not accepted (code/ present)")
            info = zf.getinfo(f"{prefix}/data.pkl")
            if info.file_size > max_pickle_bytes:
                raise UnsafePickleError(f"data.pkl is {info.file_size} bytes (> {max_pickle_bytes})")
            audit = audit_pickle_bytes(zf.read(info), allowed_globals=allowed_globals)
            storage_sizes = {entry.filename: entry.file_size for entry in infos}
            declared: dict[str, tuple[str, int]] = {}
            for declaration in audit.storage_declarations:
                entry_name = f"{prefix}/data/{declaration.key}"
                actual = storage_sizes.get(entry_name)
                if actual is None:
                    raise UnsafePickleError(
                        f"pickle declares storage {declaration.key!r} but {entry_name!r} is missing"
                    )
                item_size = TORCH_STORAGE_ITEM_SIZES[declaration.storage_type]
                expected_bytes = declaration.numel * item_size
                if actual != expected_bytes:
                    raise UnsafePickleError(
                        f"storage {entry_name!r} is {actual} bytes but the pickle declares "
                        f"{declaration.numel} x {declaration.storage_type} = {expected_bytes} bytes"
                    )
                previous = declared.get(declaration.key)
                if previous is not None and previous != (declaration.storage_type, declaration.numel):
                    raise UnsafePickleError(
                        f"storage key {declaration.key!r} is declared with conflicting sizes/types"
                    )
                declared[declaration.key] = (declaration.storage_type, declaration.numel)
            n_records = sum(1 for name in names if name.startswith(f"{prefix}/data/"))
    except zipfile.BadZipFile as exc:
        raise UnsafeArchiveError(f"corrupt zip archive: {exc}") from exc
    except UnsafeArchiveError as exc:
        raise UnsafePickleError(str(exc)) from exc
    return CheckpointAuditReport(
        archive_prefix=prefix,
        n_entries=len(names),
        n_storage_records=n_records,
        total_uncompressed_bytes=total,
        pickle=audit,
    )


@dataclass(frozen=True)
class SafeLoadResult:
    obj: Any
    sha256: str
    size: int
    audit: CheckpointAuditReport


def safe_torch_load(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    allowed_globals: Iterable[str] = TORCH_SAFE_GLOBALS,
    max_bytes: int = 8 << 30,
) -> SafeLoadResult:
    """Read the file once, then verify (optional) SHA-256/size, statically audit the pickle and
    ``torch.load(..., weights_only=True)`` the very same in-memory bytes (no TOCTOU window).

    The file size is bounded *before* any bytes are read into memory; symlinked checkpoint paths
    are rejected so a swapped path cannot redirect the read.
    """
    target = Path(path)
    if target.is_symlink():
        raise IntegrityError(f"{target.name}: refusing to load a symlinked checkpoint")
    try:
        stat_result = target.stat()
    except OSError as exc:
        raise IntegrityError(f"{target.name}: cannot stat checkpoint ({type(exc).__name__})") from None
    if stat_result.st_size > max_bytes:
        raise IntegrityError(f"{target.name}: size {stat_result.st_size} exceeds the {max_bytes}-byte limit")
    if expected_size is not None and stat_result.st_size != expected_size:
        raise IntegrityError(f"{target.name}: size {stat_result.st_size} != expected {expected_size}")
    data = target.read_bytes()
    if len(data) != stat_result.st_size:
        raise IntegrityError(f"{target.name}: file size changed while reading")
    digest = sha256_bytes(data)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise IntegrityError(f"{target.name}: sha256 {digest} != expected {expected_sha256}")
    audit = audit_torch_zip(data, allowed_globals=allowed_globals)
    import torch  # lazy: keep `import ddsp_auto_trainer.security` light

    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return SafeLoadResult(obj=obj, sha256=digest, size=len(data), audit=audit)
