"""Thin, fail-closed wrapper around the official Kaggle CLI.

Every server interaction goes through the ``kaggle`` CLI (no private HTTP calls).
The wrapper enforces the project's private-only policy end to end:

* no argv may contain ``-u`` / ``--public`` (checked before every invocation);
* datasets are uploaded from an explicit flat file allowlist staged into a fresh
  directory, with no visibility keys in ``dataset-metadata.json``;
* updating an existing dataset first proves the authenticated owner and the
  server-reported private flag, because ``datasets version`` would otherwise
  silently keep/replace whatever visibility the dataset already has;
* kernel bundles are re-parsed right before ``kernels push`` (literal JSON
  boolean ``is_private: true``) and the pushed kernel is pulled back afterwards
  to verify the *server's* ``is_private`` value;
* invalid dataset/kernel/competition source warnings in the push output are
  treated as failures, never as success;
* the live weekly GPU quota is checked before pushing; the timeout is always
  passed explicitly, while Kaggle's default GPU is left implicit (CLI 2.2.5
  deadlocks a GPU notebook when the default T4 is requested explicitly) and
  ``--accelerator`` is used only for non-default accelerators;
* all captured subprocess output is secret-redacted before it is stored in
  exceptions, logs, or returned objects.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .security import (
    PrivacyPolicyError,
    assert_dataset_metadata_private,
    assert_kernel_metadata_private,
    assert_no_secrets,
    assert_private_cli_args,
    dump_json_safely,
    ensure_within,
    load_json_strict,
    redact,
    sha256_file,
    validate_relative_posix_path,
)

logger = logging.getLogger(__name__)

KAGGLE_CLI_MIN_VERSION = "1.8.3"
#: Kaggle's default GPU, provisioned by ``enable_gpu: true`` alone.
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"
SUPPORTED_ACCELERATORS = (DEFAULT_ACCELERATOR,)
#: Terminal Kaggle kernel statuses.
KERNEL_COMPLETE = "COMPLETE"
KERNEL_ERRORS = ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED")
#: Terminal dataset statuses.
DATASET_READY = "ready"
DATASET_FAILED = "failed"
#: Kaggle can return 403 for a few seconds after ``datasets create`` while the brand-new
#: private dataset is still being indexed. Only first-version readiness waits get this
#: bounded grace; updates to an existing dataset fail closed immediately.
DATASET_CREATE_INDEXING_GRACE_SECONDS = 120.0
#: Kaggle can similarly return transient 403/404 while a brand-new kernel version is indexed.
#: Only a first push gets this bounded metadata-pull retry grace.
KERNEL_CREATE_INDEXING_GRACE_SECONDS = 120.0
KERNEL_CREATE_INDEXING_POLL_SECONDS = 5.0
_DATASETS_LIST_MAX_PAGES = 1000

_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,49}$")
_DATASET_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{5,49}$")
_KERNEL_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{5,99}$")
_VERSION_IN_PUSH_RE = re.compile(r"Kernel version\s+(\d+)\s+successfully pushed")
_URL_IN_PUSH_RE = re.compile(r"https://www\.kaggle\.com/(?:code|kernels)/\S+")
_DATASET_CREATED_RE = re.compile(
    r"private Dataset is being created|Dataset version is being created", re.IGNORECASE
)
_INVALID_SOURCE_PATTERNS = (
    re.compile(r"not valid (?:dataset|competition|kernel) sources", re.IGNORECASE),
    re.compile(r"Kernel push error", re.IGNORECASE),
    re.compile(r"Dataset (?:version )?creation error", re.IGNORECASE),
    re.compile(r"Kernel push error: see previous output", re.IGNORECASE),
)
_STATUS_RE = re.compile(r'has status\s+"?([A-Za-z0-9_.]+)"?')
_FAILURE_MESSAGE_RE = re.compile(r'Failure message:\s*"?([^"\n]+)"?')
_CONFIG_USER_RE = re.compile(r"^-\s*username:\s*(\S+)\s*$", re.MULTILINE)
_NOT_FOUND_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_-])404(?![A-Za-z0-9_-])|\bnot found\b|\bcould not find\b|\bdoes not exist\b)",
    re.I,
)
_AUTH_ERROR_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_-])40[13](?![A-Za-z0-9_-])|\bunauthori[sz]ed\b|\bforbidden\b"
    r"|\bauthentication\b|\bpermission\b)",
    re.I,
)
_TRANSIENT_ERROR_RE = re.compile(
    r"(?:\b429\b|\b50[0-9]\b|\btimed?\s*out\b|\btimeout\b|\bconnection\s+(?:reset|refused|aborted)\b"
    r"|\bnetwork\b|\btemporarily\s+unavailable\b|\brate\s+limit"
    r"|\bunexpected_eof_while_reading\b|\bssleoferror\b"
    r"|\bremotedisconnected\b|\bmaxretryerror\b|\bconnectionerror\b)",
    re.I,
)
#: Any TLS/SSL failure makes a 404-style "not found" unreliable (e.g. a client certificate
#: error can surface as a missing resource). Never treat such an error as confirmation of absence.
_TLS_ERROR_RE = re.compile(
    r"(?:sslerror|sslcertverificationerror|certificate_verify_failed|ssleoferror|\btls\b|\bssl\b)",
    re.I,
)
#: Certificate verification failures must never be retried, even when wrapped in MaxRetryError.
_NON_RETRYABLE_TLS_RE = re.compile(r"(?:sslcertverificationerror|certificate_verify_failed)", re.I)
_HTTP_STATUS_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:http(?:/[0-9.]+)?\s+|status(?:\s+code)?\s*[:=]?\s*)?"
    r"([45][0-9]{2})(?![A-Za-z0-9_-])",
    re.I,
)
_NUMERIC_ID_KEY = "id_no"


def _reject_numeric_id_selector(value: Any, *, where: str) -> None:
    """Kaggle metadata may carry a numeric ``id_no``; forbid it so string refs are authoritative."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key == _NUMERIC_ID_KEY:
                raise KaggleUploadError(f"{where} must not contain a numeric {_NUMERIC_ID_KEY!r} selector")
            _reject_numeric_id_selector(child, where=where)
    elif isinstance(value, list):
        for child in value:
            _reject_numeric_id_selector(child, where=where)


def _snapshot_flat_upload(
    source_dir: str | os.PathLike[str],
    *,
    names: Sequence[str],
    expected_sha256: Mapping[str, str] | None = None,
) -> Path:
    """Copy exactly ``names`` into a fresh private temp dir, hashing each copy immediately.

    The source directory must contain exactly the allowlist (no extras, symlinks or
    directories). Hashing the source immediately before the copy and the destination
    immediately after detects a mutation race and guarantees what gets pushed is what
    was inspected. When ``expected_sha256`` is supplied (the approved staging manifest),
    both the source and the isolated snapshot copy must match those digests.
    """
    source = Path(source_dir)
    expected = set()
    for name in names:
        relative = validate_relative_posix_path(name, what="upload file name").as_posix()
        if "/" in relative:
            raise KaggleUploadError("upload snapshots must be flat files")
        expected.add(relative)
    if expected_sha256 is not None:
        unknown = set(expected_sha256) - expected
        missing = expected - {"dataset-metadata.json"} - set(expected_sha256)
        if unknown or missing:
            raise KaggleUploadError(
                "approved upload digests do not match the allowlist "
                f"(unknown={sorted(unknown)}, missing={sorted(missing)})"
            )
        for name, digest in expected_sha256.items():
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise KaggleUploadError(f"approved upload digest for {name} is not a SHA-256")
    actual = set()
    for entry in source.iterdir():
        if entry.is_symlink():
            raise KaggleUploadError(f"upload staging contains a symlink: {entry.name}")
        if not entry.is_file():
            raise KaggleUploadError(f"upload staging contains a non-file entry: {entry.name}")
        actual.add(entry.name)
    if actual != expected:
        raise KaggleUploadError(
            f"upload staging does not match its explicit allowlist "
            f"(missing={sorted(expected - actual)}, extra={sorted(actual - expected)})"
        )
    snapshot = Path(tempfile.mkdtemp(prefix="ddsp-upload-snapshot-"))
    try:
        for name in sorted(expected):
            src = source / name
            dest = ensure_within(snapshot, name)
            before = sha256_file(src)
            if (
                expected_sha256 is not None
                and name != "dataset-metadata.json"
                and before != expected_sha256[name]
            ):
                raise KaggleUploadError(f"upload file {name} does not match the approved staging digest")
            with src.open("rb") as reader, dest.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=1 << 20)
            after = sha256_file(dest)
            if before != after:
                raise KaggleUploadError(f"upload snapshot for {name} changed while copying")
            if (
                expected_sha256 is not None
                and name != "dataset-metadata.json"
                and after != expected_sha256[name]
            ):
                raise KaggleUploadError(
                    f"isolated upload snapshot for {name} does not match the approved digest"
                )
        return snapshot
    except Exception:
        shutil.rmtree(snapshot, ignore_errors=True)
        raise


def _error_diagnostic(exc: BaseException) -> str:
    """Raw CLI diagnostic when available, otherwise the formatted exception text.

    Formatted Kaggle errors embed the command (including owner/slug), so status-code and
    TLS classification must prefer the redacted CLI output whenever it exists.
    """
    if isinstance(exc, KaggleCliError) and exc.diagnostic is not None:
        return exc.diagnostic
    return str(exc)


def is_confirmed_not_found(exc: BaseException) -> bool:
    """True only for a Kaggle CLI error that is unambiguously a missing resource.

    A bare "not found" inside an auth failure, a TLS/SSL failure, a rate limit, a 5xx
    response or a network timeout is *not* confirmation that ``datasets create`` should run.
    """
    text = _error_diagnostic(exc)
    if _AUTH_ERROR_RE.search(text) or _TLS_ERROR_RE.search(text) or _TRANSIENT_ERROR_RE.search(text):
        return False
    statuses = {int(match.group(1)) for match in _HTTP_STATUS_RE.finditer(text)}
    if statuses - {404}:
        return False
    return bool(_NOT_FOUND_RE.search(text))


def _is_forbidden(exc: BaseException) -> bool:
    """True when the error is an HTTP 403/Forbidden (Kaggle hides private existence)."""
    text = _error_diagnostic(exc)
    if _TLS_ERROR_RE.search(text):
        return False
    if any(int(match.group(1)) == 403 for match in _HTTP_STATUS_RE.finditer(text)):
        return True
    return re.search(r"\bforbidden\b", text, re.IGNORECASE) is not None


def kernel_title_slug(title: str) -> str:
    """The URL slug Kaggle derives from a kernel title (its documented slugification)."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def _is_indexing_pull_error(exc: BaseException) -> bool:
    """True for the transient 403/404s Kaggle emits while indexing a new kernel version."""
    return _is_forbidden(exc) or is_confirmed_not_found(exc)


def _normalize_accelerator(accelerator: str | None) -> str | None:
    """Validate an accelerator and return ``None`` for Kaggle's implicit default GPU.

    Kaggle CLI 2.2.5 deadlocks GPU notebook kernels in ``QUEUED`` when the default T4 is
    requested explicitly via ``--accelerator NvidiaTeslaT4``. ``enable_gpu: true`` alone
    provisions the default 2x Tesla T4, so the flag is emitted only for a non-default
    accelerator.
    """
    if accelerator is None:
        return None
    if not isinstance(accelerator, str):
        raise KaggleError(
            f"unsupported accelerator {accelerator!r}; expected one of {SUPPORTED_ACCELERATORS}"
        )
    value = accelerator.strip()
    if not value or value.casefold() == DEFAULT_ACCELERATOR.casefold():
        return None
    if value not in SUPPORTED_ACCELERATORS:
        raise KaggleError(f"unsupported accelerator {value!r}; expected one of {SUPPORTED_ACCELERATORS}")
    return value


def _validate_machine_shape(metadata: Mapping[str, Any], requested_accelerator: str | None) -> None:
    """Fail closed on a ``machine_shape`` that could override the push's accelerator.

    Kaggle CLI 2.2.5 reads ``machine_shape`` from ``kernel-metadata.json`` whenever
    ``--accelerator`` is absent, so the implicit default push must not carry any shape
    (not even ``NvidiaTeslaT4``, which deadlocks the kernel). A non-default push may omit
    the field because ``--accelerator`` overrides it, but if present it must match exactly.
    """
    shape = metadata.get("machine_shape")
    if shape is None:
        return
    if not isinstance(shape, str):
        raise KaggleUploadError("kernel-metadata.json machine_shape must be a string")
    if requested_accelerator is None:
        if shape != "":
            raise KaggleUploadError(
                "kernel-metadata.json must omit machine_shape when the default accelerator is "
                "implicit; Kaggle CLI reads it even without --accelerator"
            )
        return
    if shape != requested_accelerator:
        raise KaggleUploadError(
            f"kernel-metadata.json machine_shape {shape!r} does not match the requested "
            f"accelerator {requested_accelerator!r}"
        )


def _is_empty_dataset_listing(output: str) -> bool:
    """True only when the *entire* trimmed output is Kaggle's no-results sentence."""
    return output.strip().casefold() == "no datasets found"


def _dataset_list_page_refs(output: str, slug: str) -> list[str]:
    """Parse one CSV page of ``datasets list -v`` and return its ref column values."""
    lines = [line for line in output.splitlines() if line.strip()]
    header_index = None
    for index, line in enumerate(lines):
        columns = [column.strip().lower() for column in line.split(",")]
        if "ref" in columns:
            header_index = index
            break
    if header_index is None:
        raise KaggleCliError(
            f"datasets list -v for {slug!r} did not return a ref column; "
            "cannot determine whether the dataset exists"
        )
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_index:])))
    refs: list[str] = []
    for row in reader:
        normalized = {
            str(key).strip().lower(): (value.strip() if isinstance(value, str) else value)
            for key, value in row.items()
            if key is not None
        }
        ref = normalized.get("ref")
        if not isinstance(ref, str) or not ref:
            raise KaggleCliError(f"datasets list -v for {slug!r} returned a row without a ref")
        refs.append(ref)
    return refs


def _kernel_url_path_matches(url: str, owner: str, slug: str) -> bool:
    """Compare the parsed URL path against Kaggle's two kernel URL forms."""
    path = urlparse(url).path.rstrip("/").casefold()
    expected = f"/{owner}/{slug}".casefold()
    return path in {f"/code{expected}", expected}


Runner = Callable[[Sequence[str], float, Mapping[str, str] | None], tuple[int, str, str]]


class KaggleError(RuntimeError):
    """Base class for Kaggle CLI wrapper failures."""


class KaggleCliError(KaggleError):
    """The Kaggle CLI exited non-zero.

    ``diagnostic`` is the raw (already redacted) CLI output used for transient-error
    classification. Classification must never run on the formatted message, whose kernel
    reference can itself contain words such as ``network``.
    """

    def __init__(self, message: str, *, diagnostic: str | None = None) -> None:
        super().__init__(message)
        self.diagnostic = diagnostic


class KaggleAuthError(KaggleError):
    """The Kaggle CLI is missing or not authenticated."""


class KaggleQuotaError(KaggleError):
    """The weekly GPU quota (or its live reading) does not allow the run."""


class KaggleUploadError(KaggleError):
    """A dataset/kernel upload or its server-side verification failed."""


class KagglePrivacyError(PrivacyPolicyError, KaggleError):
    """A remote resource turned out not to be private, or privacy could not be proven."""


@dataclass(frozen=True)
class CommandResult:
    """Captured, secret-redacted result of one Kaggle CLI invocation."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        return f"{self.stdout}\n{self.stderr}" if self.stderr else self.stdout

    def tail(self, limit: int = 4000) -> str:
        text = self.output.strip()
        return text[-limit:]


@dataclass(frozen=True)
class DatasetRef:
    owner: str
    slug: str

    def __post_init__(self) -> None:
        if not _OWNER_RE.match(self.owner):
            raise KaggleError(f"invalid Kaggle owner {self.owner!r}")
        if not _DATASET_SLUG_RE.match(self.slug):
            raise KaggleError(f"invalid Kaggle dataset slug {self.slug!r}")

    @property
    def ref(self) -> str:
        return f"{self.owner}/{self.slug}"

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.ref


@dataclass(frozen=True)
class KernelRef:
    owner: str
    slug: str

    def __post_init__(self) -> None:
        if not _OWNER_RE.match(self.owner):
            raise KaggleError(f"invalid Kaggle owner {self.owner!r}")
        if not _KERNEL_SLUG_RE.match(self.slug):
            raise KaggleError(f"invalid Kaggle kernel slug {self.slug!r}")

    @property
    def ref(self) -> str:
        return f"{self.owner}/{self.slug}"

    def at_version(self, version: int) -> str:
        return f"{self.ref}/{version}"

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.ref


@dataclass(frozen=True)
class PushResult:
    kernel: KernelRef
    version: int
    url: str | None


@dataclass(frozen=True)
class DatasetInfo:
    ref: DatasetRef
    status: str
    version: int | None


@dataclass(frozen=True)
class QuotaInfo:
    gpu_used_hours: float | None
    gpu_remaining_hours: float | None
    gpu_total_hours: float | None
    refresh_at: str | None

    def require_gpu_seconds(self, seconds: float, *, margin_seconds: float = 600.0) -> None:
        if self.gpu_remaining_hours is None:
            raise KaggleQuotaError("Kaggle reported no GPU quota row; refusing to push a GPU kernel")
        required = (seconds + margin_seconds) / 3600.0
        if self.gpu_remaining_hours + 1e-9 < required:
            raise KaggleQuotaError(
                f"weekly GPU quota too low: {self.gpu_remaining_hours:.2f}h remaining, "
                f"{required:.2f}h required (run + margin)"
            )


def _default_runner(
    argv: Sequence[str], timeout: float, env: Mapping[str, str] | None
) -> tuple[int, str, str]:
    completed = subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
        env=dict(env) if env is not None else None,
    )
    return completed.returncode, completed.stdout, completed.stderr


def _parse_hours(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*h?\s*", value)
    return float(match.group(1)) if match else None


def parse_dataset_ref(ref: str) -> DatasetRef:
    owner, slash, slug = ref.partition("/")
    if not slash or "/" in slug:
        raise KaggleError(f"expected a Kaggle dataset ref owner/slug, got {ref!r}")
    return DatasetRef(owner=owner, slug=slug)


def parse_kernel_ref(ref: str) -> KernelRef:
    owner, slash, slug = ref.partition("/")
    if not slash or "/" in slug:
        raise KaggleError(f"expected a Kaggle kernel ref owner/slug, got {ref!r}")
    return KernelRef(owner=owner, slug=slug)


def parse_quota(payload: Any) -> QuotaInfo:
    """Parse ``kaggle quota --format json`` output (list of resource rows)."""
    if isinstance(payload, Mapping):
        rows = payload.get("rows", payload.get("data"))
        if rows is None and "resource" in payload:
            rows = [payload]
        payload = rows
    if not isinstance(payload, list):
        raise KaggleError("unexpected quota JSON shape")
    gpu: Mapping[str, Any] | None = None
    for row in payload:
        if isinstance(row, Mapping) and str(row.get("resource", "")).upper() == "GPU":
            gpu = row
            break
    if gpu is None:
        return QuotaInfo(None, None, None, None)
    return QuotaInfo(
        gpu_used_hours=_parse_hours(gpu.get("used")),
        gpu_remaining_hours=_parse_hours(gpu.get("remaining")),
        gpu_total_hours=_parse_hours(gpu.get("total")),
        refresh_at=str(gpu.get("refreshAt")) if gpu.get("refreshAt") else None,
    )


def parse_kernel_status(output: str) -> tuple[str, str | None]:
    match = _STATUS_RE.search(output)
    if not match:
        raise KaggleCliError("could not parse kernel status from CLI output")
    status = match.group(1).rsplit(".", 1)[-1].upper()
    failure = _FAILURE_MESSAGE_RE.search(output)
    return status, failure.group(1).strip() if failure else None


class KaggleClient:
    """Official Kaggle CLI wrapper scoped to this project's private workflows."""

    def __init__(
        self,
        *,
        cli: str = "kaggle",
        runner: Runner | None = None,
        command_timeout: float = 1800.0,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._cli = cli
        self._runner = runner or _default_runner
        self._command_timeout = command_timeout
        self._environ = dict(environ) if environ is not None else dict(os.environ)
        self._sleep = sleep
        self._owner: str | None = None

    # -- low-level invocation ---------------------------------------------
    def _run(
        self, args: Sequence[str], *, timeout: float | None = None, allow_failure: bool = False
    ) -> CommandResult:
        argv = [self._cli, *[str(arg) for arg in args]]
        # Defence in depth: the CLI itself would accept -u/--public.
        assert_private_cli_args(argv[1:])
        logger.debug("running: %s", " ".join(argv))
        try:
            returncode, stdout, stderr = self._runner(argv, timeout or self._command_timeout, self._environ)
        except OSError as exc:
            raise KaggleCliError(f"failed to execute the Kaggle CLI ({self._cli!r}): {exc}") from exc
        result = CommandResult(
            argv=tuple(argv),
            returncode=int(returncode),
            stdout=redact(str(stdout), environ=self._environ),
            stderr=redact(str(stderr), environ=self._environ),
        )
        if result.returncode != 0 and not allow_failure:
            raise KaggleCliError(
                f"Kaggle CLI failed ({result.returncode}): {' '.join(result.argv[1:])}\n{result.tail()}",
                diagnostic=result.tail(),
            )
        return result

    def _run_json(self, args: Sequence[str], *, timeout: float | None = None) -> Any:
        result = self._run(args, timeout=timeout)
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise KaggleCliError(f"Kaggle CLI returned non-JSON for {' '.join(args)}") from exc

    # -- authentication ----------------------------------------------------
    def authenticated_owner(self) -> str:
        if self._owner is not None:
            return self._owner
        result = self._run(["config", "view"])
        match = _CONFIG_USER_RE.search(result.stdout)
        if not match or match.group(1) in {"None", "null"}:
            raise KaggleAuthError(
                "could not determine the authenticated Kaggle user; run `kaggle auth login` "
                "or place kaggle.json in ~/.kaggle (never commit it)"
            )
        owner = match.group(1).strip()
        if not _OWNER_RE.match(owner):
            raise KaggleAuthError(f"Kaggle CLI reported an invalid username {owner!r}")
        self._owner = owner
        return owner

    def ensure_owner(self, owner: str) -> None:
        authenticated = self.authenticated_owner()
        if authenticated.lower() != owner.lower():
            raise KagglePrivacyError(
                f"dataset/kernel owner {owner!r} is not the authenticated user {authenticated!r}; "
                "refusing to touch a resource owned by someone else"
            )

    # -- quota -------------------------------------------------------------
    def get_quota(self) -> QuotaInfo:
        payload = self._run_json(["quota", "--format", "json"])
        return parse_quota(payload)

    def ensure_gpu_quota(self, *, timeout_seconds: float, margin_seconds: float = 600.0) -> QuotaInfo:
        quota = self.get_quota()
        quota.require_gpu_seconds(timeout_seconds, margin_seconds=margin_seconds)
        return quota

    # -- datasets ----------------------------------------------------------
    def dataset_status(self, dataset: DatasetRef, *, timeout: float | None = None) -> DatasetInfo:
        payload = self._run_json(
            ["datasets", "status", dataset.ref, "--format", "json(status,current_version_number)"],
            timeout=timeout,
        )
        if not isinstance(payload, Mapping) or "status" not in payload:
            raise KaggleCliError(f"unexpected dataset status payload for {dataset.ref}")
        version = payload.get("current_version_number")
        if version is not None and (not isinstance(version, int) or isinstance(version, bool) or version < 1):
            raise KaggleCliError(f"invalid dataset version number {version!r} for {dataset.ref}")
        return DatasetInfo(ref=dataset, status=str(payload["status"]).lower(), version=version)

    def _list_dataset_refs(self, slug: str) -> list[str]:
        """List every authenticated-owner dataset matching ``slug`` across all CSV pages.

        ``datasets list -m -s <slug> -v`` succeeds even when the owner has no such
        dataset, which makes it the authoritative disambiguator for a 403 from
        ``datasets status`` (Kaggle hides private-dataset existence behind 403).
        Paging continues until Kaggle returns its exact no-results sentence (or an
        empty page); a "No datasets found" substring inside a dataset title must never
        be mistaken for an empty result.
        """
        refs: list[str] = []
        seen_page_signatures: set[tuple[str, ...]] = set()
        for page in range(1, _DATASETS_LIST_MAX_PAGES + 1):
            result = self._run(["datasets", "list", "-m", "-s", slug, "-v", "-p", str(page)])
            output = result.output
            if _is_empty_dataset_listing(output):
                if page == 1:
                    return []
                break
            page_refs = _dataset_list_page_refs(output, slug)
            if not page_refs:
                if page == 1:
                    raise KaggleCliError(f"datasets list -v for {slug!r} returned no ref rows")
                break
            signature = tuple(page_refs)
            if signature in seen_page_signatures:
                # The CLI ignored ``-p`` (or returned a pre-recorded page); stop rather
                # than loop forever. The refs we already collected remain authoritative.
                break
            seen_page_signatures.add(signature)
            refs.extend(page_refs)
        else:
            raise KaggleCliError(f"datasets list -v for {slug!r} exceeded {_DATASETS_LIST_MAX_PAGES} pages")
        if not refs:
            raise KaggleCliError(f"datasets list -v for {slug!r} returned no ref rows")
        return refs

    def dataset_exists(self, dataset: DatasetRef) -> bool:
        """Authoritatively decide whether ``dataset.ref`` exists under the authenticated owner.

        A 403 from ``datasets status`` is ambiguous: Kaggle returns it both for a
        private dataset the caller cannot see and for a missing one. Disambiguate
        with the authenticated owner's dataset listing. If that listing fails, or
        proves the exact ref exists, the original 403 is re-raised: guessing wrong
        would either create a duplicate dataset or version one we cannot inspect
        for privacy.
        """
        try:
            self.dataset_status(dataset)
            return True
        except KaggleCliError as exc:
            if exc.diagnostic is None:
                # A local payload/validation error has no CLI diagnostic. Its formatted
                # message may contain numbers from the ref or payload; never classify it
                # as a 403/404.
                raise
            if is_confirmed_not_found(exc):
                return False
            diagnostic = _error_diagnostic(exc)
            if _TLS_ERROR_RE.search(diagnostic) or _TLS_ERROR_RE.search(str(exc)):
                # A TLS failure can masquerade as a 403/404. Never fall back to listing:
                # an empty listing would incorrectly classify the dataset as absent.
                raise
            if not _is_forbidden(exc):
                raise
            try:
                refs = self._list_dataset_refs(dataset.slug)
            except KaggleCliError:
                raise exc from None
            if dataset.ref.casefold() in {ref.casefold() for ref in refs}:
                raise exc
            return False

    def dataset_metadata(self, dataset: DatasetRef) -> dict[str, Any]:
        """Download and return the server's dataset metadata (never logged)."""
        with tempfile.TemporaryDirectory(prefix="ddsp-kaggle-meta-") as tmp:
            self._run(["datasets", "metadata", dataset.ref, "-p", tmp])
            meta_file = Path(tmp) / "dataset-metadata.json"
            if not meta_file.is_file():
                raise KaggleCliError(f"Kaggle CLI did not download metadata for {dataset.ref}")
            metadata = load_json_strict(meta_file)
            if not isinstance(metadata, dict):
                raise KaggleUploadError(f"server metadata for {dataset.ref} is not a JSON object")
            return metadata

    def ensure_dataset_private(self, dataset: DatasetRef, *, require_owner: bool = True) -> dict[str, Any]:
        """Prove the dataset is owned by the authenticated user and is private server-side."""
        if require_owner:
            self.ensure_owner(dataset.owner)
        metadata = self.dataset_metadata(dataset)
        info = metadata.get("info") if isinstance(metadata.get("info"), dict) else metadata
        if info.get("isPrivate") is not True:
            raise KagglePrivacyError(
                f"dataset {dataset.ref} is not private according to the Kaggle server "
                f"(isPrivate={info.get('isPrivate')!r}); refusing to update or attach it"
            )
        server_id = info.get("id") or info.get("ref")
        if isinstance(server_id, str) and server_id.lower() != dataset.ref.lower():
            raise KagglePrivacyError(f"server metadata id {server_id!r} does not match {dataset.ref!r}")
        owner_user = info.get("ownerUser")
        if not isinstance(owner_user, str) or not owner_user.strip():
            raise KagglePrivacyError(
                f"server metadata for {dataset.ref} has no authoritative ownerUser; "
                "refusing to trust the dataset"
            )
        if owner_user.lower() != dataset.owner.lower():
            raise KagglePrivacyError(
                f"server dataset owner {owner_user!r} does not match authenticated owner {dataset.owner!r}"
            )
        dataset_slug = info.get("datasetSlug")
        if not isinstance(dataset_slug, str) or not dataset_slug.strip():
            raise KagglePrivacyError(
                f"server metadata for {dataset.ref} has no authoritative datasetSlug; "
                "refusing to trust the dataset"
            )
        if dataset_slug.lower() != dataset.slug.lower():
            raise KagglePrivacyError(
                f"server dataset slug {dataset_slug!r} does not match requested slug {dataset.slug!r}"
            )
        return metadata

    def upload_dataset(
        self,
        dataset: DatasetRef,
        staging_dir: str | os.PathLike[str],
        *,
        expected_files: Mapping[str, Mapping[str, Any]],
        existing: bool,
        version_notes: str = "ddsp-auto-trainer update",
        ready_timeout_seconds: float = 1800.0,
        poll_seconds: float = 5.0,
    ) -> int:
        """Create or version a private dataset, then verify privacy server-side.

        The upload boundary comes from the approved staging manifest (``expected_files``),
        never from a live directory listing: exactly those files plus the generated
        ``dataset-metadata.json`` are copied into an isolated snapshot, and every copied
        digest is checked against the approved manifest before the Kaggle CLI runs.

        Returns the exact dataset version number reported by the server.
        """
        staging = Path(staging_dir)
        if not staging.is_dir():
            raise KaggleUploadError(f"staging directory does not exist: {staging}")
        approved: dict[str, str] = {}
        approved_sizes: dict[str, int] = {}
        for name, info in expected_files.items():
            relative = validate_relative_posix_path(name, what="approved upload file").as_posix()
            if "/" in relative or relative == "dataset-metadata.json":
                raise KaggleUploadError("approved upload manifests must list flat data files only")
            if not isinstance(info, Mapping):
                raise KaggleUploadError(f"approved upload entry {relative} must be an object")
            digest = info.get("sha256")
            size = info.get("size_bytes", info.get("size"))
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise KaggleUploadError(f"approved upload entry {relative} has no valid SHA-256")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise KaggleUploadError(f"approved upload entry {relative} has no valid size")
            if relative in approved:
                raise KaggleUploadError(f"approved upload manifest lists {relative} twice")
            approved[relative] = digest
            approved_sizes[relative] = size
        if not approved:
            raise KaggleUploadError("approved upload manifest must not be empty")
        snapshot = _snapshot_flat_upload(
            staging,
            names=[*sorted(approved), "dataset-metadata.json"],
            expected_sha256=approved,
        )
        try:
            for name, expected_size in approved_sizes.items():
                if (snapshot / name).stat().st_size != expected_size:
                    raise KaggleUploadError(
                        f"isolated upload snapshot for {name} does not match the approved size"
                    )
            metadata = self._validate_staged_dataset(dataset, snapshot)
            assert_no_secrets(metadata, context="dataset-metadata.json")
            assert_dataset_metadata_private(metadata)
            expected_version = 1
            if existing:
                self.ensure_owner(dataset.owner)
                current = self.dataset_status(dataset)
                self.ensure_dataset_private(dataset)
                expected_version = (current.version or 1) + 1
                result = self._run(["datasets", "version", "-p", str(snapshot), "-m", version_notes])
            else:
                result = self._run(["datasets", "create", "-p", str(snapshot)])
        finally:
            shutil.rmtree(snapshot, ignore_errors=True)
        if not _DATASET_CREATED_RE.search(result.output):
            raise KaggleUploadError(
                f"dataset {'version' if existing else 'create'} for {dataset.ref} did not report success\n"
                f"{result.tail()}"
            )
        info = self._wait_dataset_ready(dataset, expected_version, ready_timeout_seconds, poll_seconds)
        # Post-upload server-side privacy verification.
        self.ensure_dataset_private(dataset)
        logger.info("dataset %s is private, version %s ready", dataset.ref, info.version)
        return int(info.version or expected_version)

    def _validate_staged_dataset(self, dataset: DatasetRef, staging: Path) -> dict[str, Any]:
        if not staging.is_dir():
            raise KaggleUploadError(f"staging directory does not exist: {staging}")
        meta_file = staging / "dataset-metadata.json"
        if not meta_file.is_file():
            raise KaggleUploadError("staged dataset is missing dataset-metadata.json")
        metadata = load_json_strict(meta_file)
        if not isinstance(metadata, dict):
            raise KaggleUploadError("dataset-metadata.json must be a JSON object")
        _reject_numeric_id_selector(metadata, where="dataset-metadata.json")
        server_id = metadata.get("id")
        if not isinstance(server_id, str) or server_id.lower() != dataset.ref.lower():
            raise KaggleUploadError(f"dataset-metadata.json id {server_id!r} does not match {dataset.ref!r}")
        licenses = metadata.get("licenses")
        if not isinstance(licenses, list) or len(licenses) != 1:
            raise KaggleUploadError("dataset-metadata.json must declare exactly one license")
        for entry in staging.iterdir():
            if entry.is_symlink():
                raise KaggleUploadError(f"staged dataset contains a symlink: {entry.name}")
            if entry.is_dir():
                raise KaggleUploadError(
                    f"staged dataset contains a directory ({entry.name}); "
                    "kaggle datasets create skips sub-directories, stage flat files only"
                )
        return metadata

    def _wait_dataset_ready(
        self, dataset: DatasetRef, expected_version: int, timeout_seconds: float, poll_seconds: float
    ) -> DatasetInfo:
        started = time.monotonic()
        deadline = started + timeout_seconds
        grace_seconds = min(timeout_seconds, DATASET_CREATE_INDEXING_GRACE_SECONDS)
        indexing_deadline = started + grace_seconds
        last_error: Exception | None = None
        last_forbidden: KaggleCliError | None = None
        while True:
            now = time.monotonic()
            if now >= deadline:
                detail = f" (last CLI error: {last_error})" if last_error else ""
                raise KaggleUploadError(
                    f"dataset {dataset.ref} did not become ready at version >= {expected_version}{detail}"
                )
            if last_forbidden is not None and now >= indexing_deadline:
                raise KaggleUploadError(
                    f"dataset {dataset.ref} still returns 403 after the "
                    f"{grace_seconds:.0f}s post-create indexing grace window"
                ) from last_forbidden
            attempt_deadline = deadline
            if expected_version == 1 and now < indexing_deadline:
                attempt_deadline = min(attempt_deadline, indexing_deadline)
            timeout = max(0.001, min(self._command_timeout, attempt_deadline - now))
            try:
                info = self.dataset_status(dataset, timeout=timeout)
                last_forbidden = None
                if info.status == DATASET_FAILED:
                    raise KaggleUploadError(f"dataset {dataset.ref} processing failed server-side")
                if info.status == DATASET_READY and (info.version or 0) >= expected_version:
                    return info
            except KaggleCliError as exc:  # new datasets 404 until the first version exists
                if exc.diagnostic is None:
                    # Parse/validation errors are not transient 403/404 responses.
                    raise
                if is_confirmed_not_found(exc):
                    last_error = exc
                    last_forbidden = None
                elif _is_forbidden(exc) and expected_version == 1:
                    # A freshly created private dataset is briefly indexed: Kaggle returns 403
                    # even to its owner during that window. Retry only for the first version
                    # and only inside the bounded post-create grace window.
                    last_error = exc
                    last_forbidden = exc
                    now = time.monotonic()
                    if now >= indexing_deadline:
                        raise KaggleUploadError(
                            f"dataset {dataset.ref} still returns 403 after the "
                            f"{grace_seconds:.0f}s post-create indexing grace window"
                        ) from exc
                    logger.info("dataset %s is still indexing after create; retrying", dataset.ref)
                else:
                    raise
            now = time.monotonic()
            if now >= deadline:
                detail = f" (last CLI error: {last_error})" if last_error else ""
                raise KaggleUploadError(
                    f"dataset {dataset.ref} did not become ready at version >= {expected_version}{detail}"
                )
            sleep_for = deadline - now
            if expected_version == 1 and now < indexing_deadline:
                sleep_for = min(sleep_for, indexing_deadline - now)
            sleep_for = min(poll_seconds, sleep_for)
            if sleep_for > 0:
                self._sleep(sleep_for)

    # -- kernels -----------------------------------------------------------
    def validate_kernel_bundle(
        self,
        bundle_dir: str | os.PathLike[str],
        *,
        kernel: KernelRef | None = None,
        accelerator: str | None = None,
    ) -> dict[str, Any]:
        bundle = Path(bundle_dir)
        meta_file = bundle / "kernel-metadata.json"
        if not meta_file.is_file():
            raise KaggleUploadError("kernel bundle is missing kernel-metadata.json")
        metadata = load_json_strict(meta_file)
        if not isinstance(metadata, dict):
            raise KaggleUploadError("kernel-metadata.json must be a JSON object")
        _reject_numeric_id_selector(metadata, where="kernel-metadata.json")
        _validate_machine_shape(metadata, _normalize_accelerator(accelerator))
        kernel_id = metadata.get("id")
        if isinstance(kernel_id, str):
            owner, _, slug = kernel_id.partition("/")
        else:
            owner = slug = ""
        if not (_OWNER_RE.fullmatch(owner) and _KERNEL_SLUG_RE.fullmatch(slug)):
            raise KaggleUploadError("kernel-metadata.json must carry an explicit string owner/slug id")
        title = metadata.get("title")
        if not isinstance(title, str) or not 6 <= len(title) <= 50:
            raise KaggleUploadError("kernel-metadata.json title must be a 6-50 character string")
        expected_slug = kernel.slug if kernel is not None else slug
        title_slug = kernel_title_slug(title)
        if title_slug != expected_slug:
            raise KaggleUploadError(
                f"kernel title {title!r} slugifies to {title_slug!r}, not kernel slug "
                f"{expected_slug!r}; Kaggle derives the created URL from the title, not id.slug"
            )
        assert_kernel_metadata_private(metadata)
        code_file = metadata.get("code_file")
        if not isinstance(code_file, str) or not code_file:
            raise KaggleUploadError("kernel-metadata.json must set code_file")
        code_path = ensure_within(bundle, validate_relative_posix_path(code_file).as_posix())
        if not code_path.is_file():
            raise KaggleUploadError(f"kernel code file not found: {code_file}")
        if metadata.get("language") != "python":
            raise KaggleUploadError("kernel language must be 'python'")
        if metadata.get("kernel_type") not in {"script", "notebook"}:
            raise KaggleUploadError("kernel_type must be script or notebook")
        for key in ("dataset_sources", "kernel_sources"):
            sources = metadata.get(key, [])
            if not isinstance(sources, list) or not all(isinstance(item, str) for item in sources):
                raise KaggleUploadError(f"kernel-metadata.json {key} must be a list of strings")
        return metadata

    def push_kernel(
        self,
        bundle_dir: str | os.PathLike[str],
        kernel: KernelRef,
        *,
        timeout_seconds: float,
        accelerator: str | None = None,
        expected_code_sha256: str,
        expected_metadata_sha256: str,
        commands_timeout: float | None = None,
        expected_dataset_versions: Mapping[str, int] | None = None,
    ) -> PushResult:
        """Validate, quota-check, push and server-verify a private kernel run.

        ``expected_code_sha256`` / ``expected_metadata_sha256`` are the digests approved by
        :func:`ddsp_auto_trainer.remote.builder.build_kernel_bundle` immediately after it wrote
        the bundle. They are the upload boundary: the live bundle and the isolated snapshot
        must match them exactly. Re-hashing the staging directory here to *derive* the
        expectations would silently bless a post-build mutation.
        """
        requested_accelerator = _normalize_accelerator(accelerator)
        if timeout_seconds <= 0:
            raise KaggleError("timeout_seconds must be positive")
        for name, digest in (
            ("expected_code_sha256", expected_code_sha256),
            ("expected_metadata_sha256", expected_metadata_sha256),
        ):
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise KaggleUploadError(f"{name} must be a lowercase SHA-256 digest")
        metadata = self.validate_kernel_bundle(bundle_dir, kernel=kernel, accelerator=requested_accelerator)
        code_file = str(metadata["code_file"])
        bundle = Path(bundle_dir)
        if sha256_file(bundle / "kernel-metadata.json") != expected_metadata_sha256:
            raise KaggleUploadError("kernel-metadata.json changed after the bundle was built")
        if sha256_file(ensure_within(bundle_dir, code_file)) != expected_code_sha256:
            raise KaggleUploadError(f"{code_file} changed after the bundle was built")
        self.ensure_owner(kernel.owner)
        server_id = metadata.get("id")
        if isinstance(server_id, str) and server_id.lower() != kernel.ref.lower():
            raise KaggleUploadError(f"kernel-metadata.json id {server_id!r} does not match {kernel.ref!r}")
        # "attach": every dataset source must be ours and private before the push.
        for source in metadata.get("dataset_sources", []):
            dataset_ref = parse_dataset_ref(source)
            self.ensure_dataset_private(dataset_ref)
            if expected_dataset_versions is not None:
                expected = expected_dataset_versions.get(dataset_ref.ref)
                if not isinstance(expected, int):
                    raise KaggleUploadError(f"kernel source {dataset_ref.ref} has no pinned dataset version")
                current = self.dataset_status(dataset_ref)
                if current.version != expected:
                    raise KaggleUploadError(
                        f"dataset {dataset_ref.ref} is at version {current.version}, "
                        f"but the run spec pinned {expected}"
                    )
        self.ensure_gpu_quota(timeout_seconds=timeout_seconds)
        approved = {
            "kernel-metadata.json": expected_metadata_sha256,
            code_file: expected_code_sha256,
        }
        snapshot = _snapshot_flat_upload(
            bundle_dir,
            names=["kernel-metadata.json", code_file],
            expected_sha256=approved,
        )
        try:
            # Re-validate the isolated snapshot itself (identity, literal private flag, code file,
            # source lists) so a post-validation mutation can never reach ``kernels push``.
            snapshot_metadata = self.validate_kernel_bundle(
                snapshot, kernel=kernel, accelerator=requested_accelerator
            )
            if snapshot_metadata != metadata:
                raise KaggleUploadError("kernel-metadata.json changed between validation and snapshot")
            args = [
                "kernels",
                "push",
                "-p",
                str(snapshot),
                "--timeout",
                str(int(timeout_seconds)),
            ]
            if requested_accelerator is not None:
                args.extend(["--accelerator", requested_accelerator])
            result = self._run(args, timeout=commands_timeout or max(self._command_timeout, timeout_seconds))
        finally:
            shutil.rmtree(snapshot, ignore_errors=True)
        output = result.output
        for pattern in _INVALID_SOURCE_PATTERNS:
            if pattern.search(output):
                raise KaggleUploadError(f"Kaggle reported an invalid source / push error:\n{result.tail()}")
        version_match = _VERSION_IN_PUSH_RE.search(output)
        if not version_match:
            raise KaggleUploadError(
                "could not determine the pushed kernel version from CLI output; refusing to treat "
                f"this push as successful\n{result.tail()}"
            )
        url_match = _URL_IN_PUSH_RE.search(output)
        if url_match is None:
            raise KaggleUploadError(
                "could not determine the pushed kernel URL from CLI output; refusing to verify "
                f"an unknown kernel\n{result.tail()}"
            )
        pushed_url = url_match.group(0).rstrip("/")
        if not _kernel_url_path_matches(pushed_url, kernel.owner, kernel.slug):
            raise KaggleUploadError(
                f"Kaggle created the kernel at {pushed_url!r}, whose parsed path is not "
                f"'/code/{kernel.owner}/{kernel.slug}' or '/{kernel.owner}/{kernel.slug}'; "
                "refusing to verify a different kernel (Kaggle derives the URL slug from "
                "the title, not id.slug)"
            )
        version = int(version_match.group(1))
        self.verify_pushed_kernel_private(
            kernel,
            expected_version=version,
            expected_dataset_sources=metadata.get("dataset_sources", []),
        )
        logger.info("kernel %s version %d pushed and verified private", kernel.ref, version)
        return PushResult(kernel=kernel, version=version, url=pushed_url)

    def _deadline_timeout(self, deadline: float | None) -> float:
        """A subprocess timeout capped to the current retry deadline."""
        if deadline is None:
            return self._command_timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise KaggleCliError("Kaggle CLI retry grace window expired before the next attempt")
        return max(0.001, min(self._command_timeout, remaining))

    def _pull_kernel_metadata(
        self,
        kernel: KernelRef,
        expected_version: int | None,
        tmp: Path,
        *,
        deadline: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """One metadata-pull attempt (exact version first, then latest).

        If the exact version pull fails transiently but the latest fallback succeeds without
        a ``versionNumber`` (Kaggle CLI 2.2.5 omits it), the exact-pull error is re-raised so
        the caller can keep retrying inside the v1 indexing grace window instead of aborting.
        Both subprocesses are bounded by ``deadline``.
        """
        meta_file = tmp / "kernel-metadata.json"
        exact_ref = False
        exact_error: KaggleCliError | None = None
        if expected_version is not None:
            try:
                self._run(
                    ["kernels", "pull", kernel.at_version(expected_version), "-m", "-p", str(tmp)],
                    timeout=self._deadline_timeout(deadline),
                )
                exact_ref = meta_file.is_file()
            except KaggleCliError as exc:
                exact_error = exc
        if not exact_ref:
            for child in tmp.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            if deadline is not None and time.monotonic() >= deadline:
                raise exact_error or KaggleCliError(
                    "Kaggle CLI retry grace window expired before the fallback metadata pull"
                )
            self._run(
                ["kernels", "pull", kernel.ref, "-m", "-p", str(tmp)],
                timeout=self._deadline_timeout(deadline),
            )
        if not meta_file.is_file():
            raise KaggleUploadError(f"could not retrieve server metadata for {kernel.ref}")
        metadata = load_json_strict(meta_file)
        if not isinstance(metadata, dict):
            raise KaggleUploadError(f"server metadata for {kernel.ref} is not a JSON object")
        if expected_version is not None and not exact_ref:
            server_version = metadata.get("versionNumber")
            if server_version is None:
                server_version = metadata.get("version_number")
            if (
                expected_version == 1
                and server_version is None
                and exact_error is not None
                and exact_error.diagnostic is not None
                and _is_indexing_pull_error(exact_error)
            ):
                raise exact_error
        return metadata, exact_ref

    def verify_pushed_kernel_private(
        self,
        kernel: KernelRef,
        *,
        expected_version: int | None = None,
        expected_dataset_sources: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Pull the server's kernel metadata (``-m``) and assert identity/privacy/sources.

        When the CLI supports version-qualified metadata pulls, the exact pushed
        ``owner/slug/<version>`` reference is requested first. If that form is unsupported,
        the latest metadata is pulled and its ``versionNumber`` must authoritatively equal the
        pushed version; a missing version field is never silently accepted.

        A brand-new kernel can return transient 403/404 while Kaggle indexes version 1, so
        only that case gets a bounded retry window before the pull fails closed.
        """
        with tempfile.TemporaryDirectory(prefix="ddsp-kaggle-kernel-") as tmp:
            tmp_path = Path(tmp)
            retry_deadline = time.monotonic() + KERNEL_CREATE_INDEXING_GRACE_SECONDS
            last_error: KaggleCliError | None = None
            while True:
                if expected_version == 1 and last_error is not None and time.monotonic() >= retry_deadline:
                    raise last_error
                for child in tmp_path.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                pull_deadline = retry_deadline if expected_version == 1 else None
                try:
                    metadata, exact_ref = self._pull_kernel_metadata(
                        kernel, expected_version, tmp_path, deadline=pull_deadline
                    )
                    break
                except KaggleCliError as exc:
                    if exc.diagnostic is None:
                        # Local retry/deadline or validation errors are not indexing responses.
                        raise
                    if expected_version == 1 and _is_indexing_pull_error(exc):
                        last_error = exc
                        remaining = retry_deadline - time.monotonic()
                        if remaining <= 0:
                            raise
                        logger.info(
                            "kernel %s version 1 is still indexing after push; retrying metadata pull",
                            kernel.ref,
                        )
                        self._sleep(min(KERNEL_CREATE_INDEXING_POLL_SECONDS, remaining))
                        continue
                    raise
            assert_kernel_metadata_private(metadata)
            server_id = metadata.get("id")
            if not isinstance(server_id, str) or server_id.lower() != kernel.ref.lower():
                raise KagglePrivacyError(
                    f"server kernel metadata id {server_id!r} does not match {kernel.ref!r}"
                )
            if expected_version is not None:
                server_version = metadata.get("versionNumber")
                if server_version is None:
                    server_version = metadata.get("version_number")
                if server_version is None:
                    if not exact_ref:
                        raise KaggleUploadError(
                            "server kernel metadata has no versionNumber; cannot verify that the "
                            f"exact pushed version {expected_version} is live"
                        )
                else:
                    try:
                        actual_version = int(server_version)
                    except (TypeError, ValueError) as exc:
                        raise KaggleUploadError(
                            f"server kernel version {server_version!r} is not an integer"
                        ) from exc
                    if actual_version != expected_version:
                        raise KaggleUploadError(
                            f"server kernel version {actual_version} != pushed version {expected_version}"
                        )
            if expected_dataset_sources is not None:
                server_sources = metadata.get("dataset_sources", [])
                if not isinstance(server_sources, list):
                    raise KaggleUploadError("server kernel dataset_sources is not a list")
                if {str(item).lower() for item in server_sources} != {
                    str(item).lower() for item in expected_dataset_sources
                }:
                    raise KaggleUploadError(
                        "server kernel dataset sources do not match the exact pushed sources"
                    )
            return metadata

    def kernel_status(self, kernel: KernelRef, *, timeout: float | None = None) -> tuple[str, str | None]:
        result = self._run(["kernels", "status", kernel.ref], timeout=timeout, allow_failure=True)
        if result.returncode != 0:
            raise KaggleCliError(
                f"kaggle kernels status failed for {kernel.ref}\n{result.tail()}",
                diagnostic=result.tail(),
            )
        return parse_kernel_status(result.output)

    def wait_for_kernel(
        self,
        kernel: KernelRef,
        *,
        timeout_seconds: float,
        poll_seconds: float = 60.0,
    ) -> str:
        """Poll until the kernel reaches a terminal status; COMPLETE is success.

        Every status subprocess is bounded by the remaining deadline. Up to three
        consecutive transient failures (5xx/timeouts/SSL EOF/connection resets) are
        retried within that deadline; a successful poll resets the counter. Auth
        failures, non-transient errors and a fourth consecutive transient failure fail
        closed immediately.
        """
        deadline = time.monotonic() + timeout_seconds
        consecutive_transient = 0

        def timeout_error() -> KaggleError:
            return KaggleError(f"kernel {kernel.ref} did not finish within {timeout_seconds:.0f}s")

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise timeout_error()
            try:
                status, failure = self.kernel_status(kernel, timeout=min(self._command_timeout, remaining))
            except (KaggleCliError, subprocess.TimeoutExpired) as exc:
                if isinstance(exc, subprocess.TimeoutExpired):
                    transient = True
                else:
                    raw_diagnostic = exc.diagnostic if exc.diagnostic is not None else str(exc)
                    # Strip the full owner/slug token before every classification: a ref such
                    # as alice/train-403 must not look like an HTTP status. A bare slug such
                    # as "timeout" stays visible to the transient matcher.
                    diagnostic = re.sub(re.escape(kernel.ref), " ", raw_diagnostic, flags=re.IGNORECASE)
                    statuses = {int(match.group(1)) for match in _HTTP_STATUS_RE.finditer(diagnostic)}
                    transient = (
                        not _AUTH_ERROR_RE.search(diagnostic)
                        and not _NON_RETRYABLE_TLS_RE.search(diagnostic)
                        and 404 not in statuses
                        and bool(_TRANSIENT_ERROR_RE.search(diagnostic))
                    )
                if not transient:
                    raise
                consecutive_transient += 1
                if consecutive_transient > 3:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise timeout_error() from exc
                self._sleep(min(poll_seconds, remaining))
                continue
            now = time.monotonic()
            if now > deadline:
                raise timeout_error()
            consecutive_transient = 0
            if status == KERNEL_COMPLETE:
                return status
            if status in KERNEL_ERRORS:
                detail = f": {failure}" if failure else ""
                raise KaggleError(f"kernel {kernel.ref} ended with status {status}{detail}")
            remaining = deadline - now
            if remaining <= 0:
                raise timeout_error()
            self._sleep(min(poll_seconds, remaining))

    def download_kernel_output(
        self, kernel: KernelRef, version: int, dest_dir: str | os.PathLike[str], *, force: bool = True
    ) -> Path:
        dest = Path(dest_dir)
        if dest.exists() and any(dest.iterdir()):
            raise KaggleUploadError(f"output directory must be empty: {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        args = ["kernels", "output", kernel.at_version(version), "-p", str(dest), "-q"]
        if force:
            args.insert(2, "-o")
        self._run(args, timeout=max(self._command_timeout, 3600.0))
        return dest


# ---------------------------------------------------------------------------
# Dataset upload staging (explicit allowlist)
# ---------------------------------------------------------------------------


def stage_dataset_upload(
    staging_dir: str | os.PathLike[str],
    *,
    dataset: DatasetRef,
    title: str,
    license_name: str,
    files: Mapping[str, str | os.PathLike[str]],
    allowed_files: Sequence[str],
    subtitle: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Copy exactly the allowlisted flat files into a fresh staging directory.

    ``files`` maps staged file names to local sources; the key set must equal
    ``allowed_files`` exactly (no missing, no extra). Symlinks, directories and
    nested names are rejected. A private-by-construction ``dataset-metadata.json``
    (no visibility keys at all) is written last, and every staged copy is
    SHA-256-verified against its source.
    """
    staging = Path(staging_dir)
    if staging.exists() and any(staging.iterdir()):
        raise KaggleUploadError(f"staging directory must be empty: {staging}")
    allowed = [
        validate_relative_posix_path(name, what="staged file name").as_posix() for name in allowed_files
    ]
    if len(set(allowed)) != len(allowed):
        raise KaggleUploadError("allowed_files contains duplicates")
    if any("/" in name for name in allowed):
        raise KaggleUploadError("staged files must be flat (no sub-directories)")
    provided = {validate_relative_posix_path(name, what="staged file name").as_posix() for name in files}
    if provided != set(allowed):
        missing = sorted(set(allowed) - provided)
        extra = sorted(provided - set(allowed))
        raise KaggleUploadError(f"staged file allowlist mismatch (missing={missing}, extra={extra})")
    if not 6 <= len(title) <= 50:
        raise KaggleUploadError("dataset title must be 6-50 characters")
    if subtitle is not None and not 20 <= len(subtitle) <= 80:
        raise KaggleUploadError("dataset subtitle must be 20-80 characters")
    metadata = {
        "title": title,
        "id": dataset.ref,
        "licenses": [{"name": license_name}],
    }
    if subtitle:
        metadata["subtitle"] = subtitle
    if description:
        metadata["description"] = description
    assert_dataset_metadata_private(metadata)

    staging.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Any] = {}
    for name in sorted(allowed):
        source = Path(files[name])
        if source.is_symlink():
            raise KaggleUploadError(f"refusing to upload symlinked file {name}")
        if not source.is_file():
            raise KaggleUploadError(f"upload source is not a regular file: {source}")
        dest = ensure_within(staging, name)
        shutil.copyfile(source, dest)
        if sha256_file(source) != sha256_file(dest):
            raise KaggleUploadError(f"staged copy of {name} does not match its source")
        staged[name] = {"sha256": sha256_file(dest), "size_bytes": dest.stat().st_size}
    dump_json_safely(metadata, staging / "dataset-metadata.json", context="dataset-metadata.json")
    return {"id": dataset.ref, "files": staged, "metadata": metadata}
