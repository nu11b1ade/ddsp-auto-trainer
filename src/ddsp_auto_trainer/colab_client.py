"""Fail-closed wrapper around the Google Colab CLI (``colab`` 0.8.0).

Design rules (every one is enforced in code, not by convention):

* global flags always precede the subcommand: ``colab --auth <mode> --config <sessions> <cmd>``;
  the session state file lives in a gitignored location, is ``chmod 0600`` after every
  invocation and its parent directory is created ``0700``;
* all captured/streamed CLI output is passed through :func:`security.redact`;
* only non-interactive subcommands are used (never ``repl``/``auth``/``drivemount``/``ssh``);
* allocation runs the CU/orphan preflight whenever a budget is given, falls back along
  ``gpu_priority`` *only* on explicit capacity/entitlement refusals (never on authentication
  errors or generic 4xx/timeout), honours ``budget.max_alloc_retries`` and reconciles
  ``colab sessions`` before every retry so a server-side success is never duplicated;
* the whole managed session shares one monotonic wall-clock deadline (budget minus a fixed
  cleanup/transfer margin); ``exec``/``upload``/``download`` are all bounded by it;
* ``colab exec`` exits 0 even when the remote script raises, so success is proven only by a
  downloaded ``colab_exec_result.json`` receipt carrying ``ok: true``, this call's nonce and
  (by default) a ``run_manifest_sha256`` matching the downloaded ``run_manifest.json``;
* ``colab upload``/``download`` send one base64 JSON body, so large files are split into
  deterministic parts inside a private ``/content/.ddsp_xfer_<nonce>/`` staging directory with
  realpath containment, per-part + whole-file SHA-256 checks and atomic reassembly;
* :meth:`ColabClient.managed_session` always stops the VM it allocated (also on SIGINT/SIGTERM,
  shielding the cleanup from a second signal) and proves the release through ``colab sessions``
  and ``colab usage`` instead of trusting an assignment-count heuristic.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Any, Protocol

from .security import (
    SecurityPolicyError,
    atomic_write_text,
    ensure_directory_not_symlink,
    is_sha256_hex,
    load_json_strict,
    redact,
    safe_extract_zip,
    sha256_file,
    validate_relative_posix_path,
)

logger = logging.getLogger(__name__)

COLAB_CLI_MIN_VERSION = (0, 8, 0)
COLAB_GPUS = ("T4", "L4", "G4", "H100", "A100")
SINGLE_SHAPE_GPUS = frozenset({"L4"})
REMOTE_ROOT = "/content/"
RESULT_MARKER = "__DDSP_COLAB_JSON__"
NONCE_ENV = "DDSP_EXEC_NONCE"
MIB = 1 << 20

#: Wall-clock time reserved at the end of a managed session for receipt download + release.
CLEANUP_MARGIN_SECONDS = 120.0

_SESSION_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,62}$")
_REMOTE_PATH_RE = re.compile(r"^/content/[A-Za-z0-9._/-]+$")
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.I)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.I)
_ASSIGNMENTS_RE = re.compile(r"Active assignments:\s*(\d+)", re.I)
_NO_SESSIONS_RE = re.compile(r"No active sessions", re.I)
_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S*)\s*\|\s*Hardware:\s*(?P<hardware>[^|]*?)\s*"
    r"\|\s*Shape:\s*(?P<shape>[^|]*?)\s*\|\s*Variant:\s*(?P<variant>\S+)\s*$"
)
_AUTH_ERROR_RE = re.compile(
    r"(?<![0-9])40[13](?![0-9])|invalid_grant|unauthori[sz]ed|forbidden|\blog\s*in\b|\blogin\b"
    r"|credential|\btoken\b|\bscopes?\b|reauth|permission denied",
    re.I,
)
_PROXY_TOKEN_QUERY_RE = re.compile(r"[?&]colab-runtime-proxy-token=[^\s&'\"<>)]*", re.I)
#: Only explicit accelerator capacity/entitlement refusals justify a GPU fallback. A bare
#: ``400``, ``unavailable`` or timeout is not proof that another accelerator would be accepted.
_REFUSAL_RE = re.compile(
    r"backend rejected accelerator|allocation refused|precondition failed"
    r"|(?:http(?:/[0-9.]+)?|status(?:\s+code)?)\s*[:=]?\s*412(?![0-9])"
    r"|quota or entitlement|\bno quota\b|out of capacity"
    r"|accelerator(?:\s*=\s*[A-Za-z0-9]+)?[^\n]{0,80}?unavailable"
    r"|tun/m/assign[^\n]{0,200}?service\s+unavailable",
    re.I,
)
#: Transient proxy/socket failures seen on live Colab runs. ``_PREPARE_UPLOAD`` can lose a
#: WebSocket reply to ``SSLEOFError`` after ~280 MB was already uploaded; each helper and
#: each 16 MiB chunk is idempotent and SHA-256 verified, so these are safe to retry.
_TRANSIENT_NET_RE = re.compile(
    r"SSLEOFError|SSLError|ConnectionResetError|ConnectionError|RemoteDisconnected|BrokenPipeError"
    r"|ChunkedEncodingError|Max retries exceeded|UNEXPECTED_EOF_WHILE_READING"
    r"|\bConnection was lost\b|WebSocketConnectionClosedException"
    r"|\b(?:502|503|504)\s+Server Error\b",
    re.I,
)
_SESSIONS_FILE_RE = re.compile(r".*colab_sessions.*\.json", re.I)
_STAGE_NAME_RE = re.compile(r"^\.ddsp_xfer_[0-9a-f]{16}$")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
#: Rich traceback box borders/gutters. Source lines inside the box can contain fragments
#: like ``COLAB_XSRF_TOKEN_HEADER`` and frame numbers like ``401``/``403`` that must never
#: participate in auth/refusal classification.
_RICH_BOX_CHARS = "╭╮╰╯│┃┏┓┗┛─━┌┐└┘├┤┬┴┼"
_PY_FRAME_RE = re.compile(r'^\s*File "[^"]*", line \d+(?:, in .+)?$')
_RECORD_START_RE = re.compile(
    r"^(?:\[colab\]|Traceback \(most recent call last\):"
    r"|[A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit|Interrupt)\b)"
)


class ColabError(RuntimeError):
    """Base class; messages are already secret-redacted."""


class ColabCliError(ColabError):
    pass


class ColabSecurityError(ColabError):
    """A local privacy/ownership invariant was violated (symlink, wrong owner, 0600)."""


class ColabAuthError(ColabError):
    """Authentication/authorisation failure: never retried, never triggers GPU fallback."""


class ColabAllocationError(ColabError):
    """Every accelerator in ``gpu_priority`` was refused, or an unowned VM may exist."""

    def __init__(
        self,
        message: str,
        *,
        unresolved_endpoint: str | None = None,
        foreign_endpoint: str | None = None,
    ) -> None:
        super().__init__(message)
        #: Endpoint that appeared during ``colab new`` and belongs to *this* run but could
        #: not be proven released. This is the only endpoint safe for ``recover`` to target.
        self.unresolved_endpoint = unresolved_endpoint
        #: Foreign endpoint seen during reconciliation. Diagnostic only: it must never be
        #: persisted as this reservation's owned endpoint.
        self.foreign_endpoint = foreign_endpoint


class ColabBudgetError(ColabError):
    """CU budget, balance floor or orphan-session gate blocked the run."""


class ColabTransferError(ColabError):
    """Upload/download integrity failure (size, part or whole-file SHA-256 mismatch)."""


class ColabExecError(ColabError):
    """Remote script failed or produced no valid ``ok: true`` receipt."""


class ColabReleaseError(ColabError):
    """The VM could not be proven released: compute units may still be burning."""

    def __init__(self, message: str, *, unresolved_endpoint: str | None = None) -> None:
        super().__init__(message)
        #: Endpoint that may still be billing because release could not be verified.
        self.unresolved_endpoint = unresolved_endpoint


@dataclass(frozen=True)
class ReconcileResult:
    """Attribution of endpoints that appeared around an uncertain ``colab new``.

    ``unresolved`` is only ever *our* owned endpoint (safe for ``recover``); ``foreign``
    is a diagnostic endpoint that must never be persisted as this reservation's VM.
    """

    adopted: ColabAllocation | None = None
    unresolved: str | None = None
    foreign: str | None = None
    #: Verified release proof for an owned endpoint that was torn down while still refusing
    #: adoption (e.g. a pruned ``[?]`` row). It only changes CU settlement, never fallback.
    release_receipt: dict[str, Any] | None = None

    @property
    def blocked(self) -> bool:
        """True when retrying or falling back to another accelerator is unsafe."""
        return self.unresolved is not None or self.foreign is not None


class ColabInterrupted(BaseException):
    """Raised from the SIGINT/SIGTERM handler so ``finally`` blocks release the VM."""


class Runner(Protocol):
    def __call__(
        self, argv: Sequence[str], timeout: float, env: Mapping[str, str] | None
    ) -> tuple[int, str, str]: ...


class StreamRunner(Protocol):
    def __call__(
        self,
        argv: Sequence[str],
        env: Mapping[str, str] | None,
        on_line: Callable[[str], None],
        wall_timeout: float | None,
    ) -> int: ...


def _default_runner(
    argv: Sequence[str], timeout: float, env: Mapping[str, str] | None
) -> tuple[int, str, str]:
    done = subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
        # ``{}`` is an explicit empty environment, NOT "inherit the parent environment".
        env=dict(env) if env is not None else None,
    )
    return done.returncode, done.stdout, done.stderr


def _default_stream_runner(
    argv: Sequence[str],
    env: Mapping[str, str] | None,
    on_line: Callable[[str], None],
    wall_timeout: float | None,
) -> int:
    proc = subprocess.Popen(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=dict(env) if env is not None else None,
    )
    timer = threading.Timer(wall_timeout, proc.kill) if wall_timeout else None
    if timer:
        timer.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            on_line(line.rstrip("\n"))
        return proc.wait()
    finally:
        if timer:
            timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        return f"{self.stdout}\n{self.stderr}" if self.stderr else self.stdout

    def tail(self, limit: int = 2000) -> str:
        return self.output.strip()[-limit:]


@dataclass(frozen=True)
class ColabUsage:
    balance_cu: float
    usage_rate_per_hr: float
    active_assignments: int


@dataclass(frozen=True)
class ColabSessionInfo:
    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str

    @property
    def is_orphan(self) -> bool:
        return self.name == "?"


@dataclass(frozen=True)
class BudgetDecision:
    balance_cu: float
    project_spent_cu: float
    estimated_run_cu: float
    allowed_run_cu: float
    rate_cu_per_hr: float
    max_wall_minutes: float
    capped: bool
    #: Active assignments observed during preflight; release verification must fall back to it.
    active_assignments: int = 0


@dataclass(frozen=True)
class ColabAllocation:
    session: str
    gpu: str
    attempts: tuple[str, ...]
    balance_before: float
    actual_rate_cu_per_hr: float
    effective_max_wall_minutes: float | None
    #: Server assignment endpoint captured right after allocation (release identity).
    endpoint: str | None = None
    #: Monotonic hard deadline started **before** ``colab new`` was invoked.
    session_deadline: float | None = None
    #: Seconds reserved before ``session_deadline`` for receipt download + verified release.
    release_margin_seconds: float = 0.0
    #: Sessions (by endpoint) that already existed at preflight; never stop these.
    baseline_endpoints: frozenset[str] = frozenset()
    baseline_active: int = 0


@dataclass
class ManagedRun:
    """Mutable record of one managed session; ``cu_spent`` is set after release."""

    session: str
    allocation: ColabAllocation | None = None
    balance_after: float | None = None
    cu_spent: float | None = None
    released: bool = False
    endpoint: str | None = None
    #: Work deadline (``session_deadline`` minus the release margin).
    deadline: float | None = None
    session_deadline: float | None = None
    #: Deadline for non-billable cleanup (log export, receipt download, release proof).
    cleanup_deadline: float | None = None
    release_margin_seconds: float = 0.0
    allocated_by_us: bool = False
    baseline_active: int = 0
    baseline_endpoints: frozenset[str] = frozenset()
    unresolved_endpoint: str | None = None
    clock: Callable[[], float] = time.monotonic
    extra: dict[str, Any] = field(default_factory=dict)

    def remaining_seconds(self, now: float | None = None) -> float | None:
        """Monotonic seconds left before the cleanup margin; ``None`` when unbounded."""
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - (self.clock() if now is None else now))

    def remaining_work_seconds(self, now: float | None = None) -> float | None:
        """Alias of :meth:`remaining_seconds` (time still safe to do billable work)."""
        return self.remaining_seconds(now)

    def effective_training_wall_minutes(self, now: float | None = None) -> float | None:
        """Remaining work seconds as minutes, after allocation/setup/upload elapsed time.

        Callers pass this to a *second* bundle build so the remote trainer stops before
        the release margin. It never exceeds the preflight cap because the deadline was
        started before ``colab new``.
        """
        remaining = self.remaining_work_seconds(now)
        return None if remaining is None else remaining / 60.0


def parse_usage(text: str) -> ColabUsage:
    balance, rate, assignments = (r.search(text) for r in (_BALANCE_RE, _RATE_RE, _ASSIGNMENTS_RE))
    if not (balance and rate and assignments):
        raise ColabCliError("could not parse `colab usage` output (balance/rate/assignments missing)")
    return ColabUsage(float(balance.group(1)), float(rate.group(1)), int(assignments.group(1)))


def parse_sessions(text: str) -> list[ColabSessionInfo]:
    sessions: list[ColabSessionInfo] = []
    unparsed: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _SESSION_LINE_RE.match(line)
        if match and match.group("name") != "colab":
            sessions.append(ColabSessionInfo(**{k: v.strip() for k, v in match.groupdict().items()}))
        elif not line.startswith("[colab]"):
            unparsed.append(line)
    if not sessions and not _NO_SESSIONS_RE.search(text):
        # Fail closed: an unrecognised listing must never be read as "no sessions".
        raise ColabCliError("could not parse `colab sessions` output")
    if unparsed and not sessions:
        raise ColabCliError("unexpected lines in `colab sessions` output")
    return sessions


def _diagnostic_text(text: str) -> str:
    """Strip Rich/Python traceback frames before auth/refusal classification.

    ``colab-cli 0.8.0`` renders failures as a Rich traceback box containing the failing
    source line (e.g. ``COLAB_XSRF_TOKEN_HEADER["key"]``) and frame line numbers such as
    ``401``/``403``. Matching those frames used to turn an L4 HTTP 503 ``Service
    Unavailable`` refusal into a ``ColabAuthError`` and block the T4 fallback. Box lines
    and standard ``File "...", line ...`` frame/source pairs are removed; the remaining
    lines are re-joined so a Rich soft-wrapped exception message or URL still matches as
    one diagnostic. Returns the original text if stripping leaves nothing.
    """
    lines: list[str] = []
    skip_source = False
    for raw in text.splitlines():
        line = _ANSI_ESCAPE_RE.sub("", raw).rstrip()
        stripped = line.strip()
        if not stripped or stripped[0] in _RICH_BOX_CHARS:
            skip_source = False
        elif _PY_FRAME_RE.match(line):
            skip_source = True
        elif skip_source and line[:1].isspace():
            # The indented source line that follows a standard ``File ...`` frame.
            skip_source = False
        else:
            skip_source = False
            lines.append(stripped)
    if not lines:
        return text
    merged: list[str] = []
    for line in lines:
        if merged and not _RECORD_START_RE.match(line):
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)
    return "\n".join(merged)


def is_auth_error(text: str) -> bool:
    diagnostic = _PROXY_TOKEN_QUERY_RE.sub(" ", _diagnostic_text(text))
    return bool(_AUTH_ERROR_RE.search(diagnostic))


def is_allocation_refusal(text: str) -> bool:
    return bool(_REFUSAL_RE.search(_diagnostic_text(text))) and not is_auth_error(text)


def _is_gitignored_sessions_location(path: Path) -> bool:
    """The sessions file must be covered by ``.gitignore`` on every code path."""
    path = path.expanduser()
    if _SESSIONS_FILE_RE.fullmatch(path.name):
        return True
    resolved = path.resolve(strict=False)
    if "runs" in resolved.parts:
        return True
    temp = Path(tempfile.gettempdir()).resolve()
    return resolved == temp or temp in resolved.parents


def validate_remote_path(path: str) -> str:
    """Absolute POSIX path strictly under ``/content/`` (no traversal, no exotic characters)."""
    if not isinstance(path, str) or not _REMOTE_PATH_RE.fullmatch(path):
        raise ColabError(f"remote path must be under {REMOTE_ROOT} with [A-Za-z0-9._/-] characters")
    parts = PurePosixPath(path).parts
    if any(part in {"..", "."} for part in parts) or "//" in path or path.endswith("/"):
        raise ColabError("remote path must be a normalised file path under /content/")
    return path


def validate_session_name(name: str) -> str:
    if not isinstance(name, str) or not _SESSION_RE.fullmatch(name):
        raise ColabError("session name must match ^[a-z0-9][a-z0-9-]{2,62}$")
    return name


def _reject_symlink_ancestors(path: Path) -> None:
    """Reject a destination whose own path or any existing ancestor is a symlink."""
    current = path
    while True:
        if current.is_symlink():
            raise ColabTransferError(
                f"download destination must not contain a symlink: {current.name or current}"
            )
        parent = current.parent
        if parent == current:
            return
        current = parent


def _release_margin_seconds(budget_seconds: float) -> float:
    """Reserve a bounded cleanup window before the hard session deadline.

    Proportional for tiny budgets (a 6-minute test budget keeps 72 s, not the full
    120 s), capped at :data:`CLEANUP_MARGIN_SECONDS` for normal runs.
    """
    if budget_seconds <= 0:
        return 0.0
    return min(CLEANUP_MARGIN_SECONDS, max(1.0, budget_seconds / 5.0))


# Remote helper scripts. Arguments are embedded as a JSON literal (no string interpolation of
# paths into code) and every script prints exactly one RESULT_MARKER line. Every path is
# resolved with ``os.path.realpath`` and must stay strictly inside ``/content``; staging
# directories are private ``0700`` siblings of the content root and files are opened
# ``O_CREAT|O_EXCL|O_NOFOLLOW``.
_REMOTE_PRELUDE = f"""import hashlib, json, os, shutil, time, zipfile
ARGS = json.loads(%r)
CONTENT = os.path.realpath("/content")
def _progress_reporter(operation):
    last_report = time.monotonic()
    def report(processed):
        nonlocal last_report
        now = time.monotonic()
        if now - last_report >= 15:
            print("[ddsp-colab]", operation + ":", processed, "bytes", flush=True)
            last_report = now
    return report
def _sha(path, progress=None):
    h = hashlib.sha256()
    processed = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
            if progress is not None:
                processed += len(block)
                progress(processed)
    return h.hexdigest()
def _emit(payload):
    print({RESULT_MARKER!r} + " " + json.dumps(payload, sort_keys=True), flush=True)
def _resolve(path):
    resolved = os.path.realpath(path)
    if resolved != CONTENT and not resolved.startswith(CONTENT + os.sep):
        raise RuntimeError("path escapes /content after resolving symlinks: " + str(path))
    return resolved
def _check_stage(stage):
    resolved = _resolve(stage)
    name = os.path.basename(resolved)
    if os.path.dirname(resolved) != CONTENT or not name.startswith(".ddsp_xfer_"):
        raise RuntimeError("invalid private staging directory")
    return resolved
def _stage(name):
    if not name.startswith(".ddsp_xfer_"):
        raise RuntimeError("invalid staging directory name")
    path = os.path.join(CONTENT, name)
    # A retried helper may find the private directory created by an attempt whose WebSocket
    # reply was dropped. The name carries a fresh 64-bit transfer nonce, so removing exactly
    # that same-named directory is safe and keeps the 0700 + no-symlink guarantees intact.
    if (
        os.path.lexists(path)
        and not os.path.islink(path)
        and os.path.isdir(path)
        and os.path.dirname(os.path.realpath(path)) == CONTENT
    ):
        shutil.rmtree(path)
    os.mkdir(path, 0o700)
    return _check_stage(path)
def _new(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    return os.fdopen(os.open(path, flags, 0o600), "wb")
"""

_PREPARE_UPLOAD = """
stage = None
try:
    target = _resolve(ARGS["target"])
    parent = _resolve(os.path.dirname(target))
    os.makedirs(parent, exist_ok=True)
    _resolve(parent)
    if os.path.islink(ARGS["target"]):
        raise RuntimeError("refusing to overwrite a symlinked target")
    stage = _stage(ARGS["stage_name"])
    _emit({"ok": True, "stage": stage})
except BaseException as exc:
    if stage is not None:
        shutil.rmtree(stage, ignore_errors=True)
    _emit({"ok": False, "error": type(exc).__name__ + ": " + str(exc)})
"""

_FINALIZE_UPLOAD = """
try:
    target = _resolve(ARGS["target"])
    stage = _check_stage(ARGS["stage"])
    if os.path.islink(ARGS["target"]):
        raise RuntimeError("refusing to overwrite a symlinked target")
    tmp = os.path.join(stage, "assembled.tmp")
    h = hashlib.sha256()
    with _new(tmp) as out:
        for part in ARGS["parts"]:
            name = part["name"]
            if len(name) != 9 or not name.startswith("part") or not name[4:].isdigit():
                raise RuntimeError("invalid part name " + str(name))
            path = os.path.join(stage, name)
            if os.path.islink(path) or not os.path.isfile(path):
                raise RuntimeError("missing part " + name)
            if os.path.getsize(path) != part["size"] or _sha(path) != part["sha256"]:
                raise RuntimeError("part checksum mismatch: " + name)
            with open(path, "rb") as src:
                for block in iter(lambda: src.read(1 << 20), b""):
                    h.update(block)
                    out.write(block)
        out.flush()
        os.fsync(out.fileno())
    if h.hexdigest() != ARGS["sha256"] or os.path.getsize(tmp) != ARGS["size"]:
        raise RuntimeError("reassembled file checksum mismatch")
    os.replace(tmp, target)
    _emit({"ok": True, "sha256": _sha(target), "size": os.path.getsize(target)})
except BaseException as exc:
    _emit({"ok": False, "error": type(exc).__name__ + ": " + str(exc)})
finally:
    if ARGS.get("stage"):
        try:
            shutil.rmtree(_check_stage(ARGS["stage"]), ignore_errors=True)
        except BaseException:
            pass
"""

_PREPARE_DOWNLOAD = """
stage = None
try:
    src = _resolve(ARGS["target"])
    if os.path.islink(ARGS["target"]) or not os.path.isfile(src):
        raise RuntimeError("remote file missing or not a regular file")
    size = os.path.getsize(src)
    parts = []
    if size > ARGS["chunk"]:
        stage = _stage(ARGS["stage_name"])
        progress = _progress_reporter("splitting download")
        digest = hashlib.sha256()
        processed = 0
        with open(src, "rb") as f:
            index = 0
            while True:
                block = f.read(ARGS["chunk"])
                if not block:
                    break
                digest.update(block)
                path = os.path.join(stage, "part%05d" % index)
                with _new(path) as out:
                    out.write(block)
                parts.append(
                    {"path": path, "size": len(block), "sha256": hashlib.sha256(block).hexdigest()}
                )
                processed += len(block)
                progress(processed)
                index += 1
        checksum = digest.hexdigest()
    else:
        checksum = _sha(src)
        parts.append({"path": src, "size": size, "sha256": checksum})
    _emit({"ok": True, "size": size, "sha256": checksum, "parts": parts, "stage": stage})
except BaseException as exc:
    if stage is not None:
        shutil.rmtree(stage, ignore_errors=True)
    _emit({"ok": False, "error": type(exc).__name__ + ": " + str(exc)})
"""

_CLEANUP_PARTS = """
try:
    if ARGS.get("stage"):
        shutil.rmtree(_check_stage(ARGS["stage"]), ignore_errors=True)
    for path in ARGS.get("parts", []):
        try:
            os.remove(path)
        except OSError:
            pass
    _emit({"ok": True})
except BaseException as exc:
    _emit({"ok": False, "error": type(exc).__name__ + ": " + str(exc)})
"""

#: Archive a whole output tree under one ASCII-only name. Output files may legitimately carry
#: non-ASCII song names (the Colab CLI path validator only accepts ASCII), so directory
#: downloads go through a zip whose members are SHA-256-verified against run_manifest.json
#: after local extraction. The zip is built inside a private ``0700`` staging directory and
#: both the file count and cumulative uncompressed bytes are checked *before* each member is
#: written, so an oversized tree is rejected without first copying every byte.
_ARCHIVE_TREE = """
archive = None
stage = None
try:
    target = _resolve(ARGS["target"])
    if os.path.islink(ARGS["target"]) or not os.path.isdir(target):
        raise RuntimeError("remote output is not a directory")
    stage = _stage(ARGS["stage_name"])
    archive = os.path.join(stage, "tree.zip")
    max_bytes = int(ARGS["max_bytes"])
    max_files = int(ARGS["max_files"])
    total = 0
    count = 0
    tmp = archive + ".tmp"
    progress = _progress_reporter("packing output")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for root, dirs, files in os.walk(target, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(root, d)))
            for name in sorted(files):
                path = os.path.join(root, name)
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                size = os.path.getsize(path)
                if count + 1 > max_files:
                    raise RuntimeError("output tree exceeds the file-count budget")
                if total + size > max_bytes:
                    raise RuntimeError("output tree exceeds the download size budget")
                rel = os.path.relpath(path, target)
                if rel in (".", "..") or rel.startswith(".." + os.sep) or os.path.isabs(rel):
                    raise RuntimeError("output file escapes its root")
                info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED if name.endswith(".pt") else zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.flag_bits |= 0x800
                written = 0
                with open(path, "rb") as src, zf.open(info, "w", force_zip64=True) as out:
                    for block in iter(lambda: src.read(1 << 20), b""):
                        written += len(block)
                        if total + written > max_bytes:
                            raise RuntimeError("output tree exceeds the download size budget")
                        out.write(block)
                        progress(total + written)
                total += written
                count += 1
    os.replace(tmp, archive)
    _emit(
        {
            "ok": True,
            "stage": stage,
            "archive": archive,
            "sha256": _sha(archive, _progress_reporter("hashing output archive")),
            "size": os.path.getsize(archive),
            "files": count,
            "uncompressed_bytes": total,
        }
    )
except BaseException as exc:
    if stage is not None:
        shutil.rmtree(stage, ignore_errors=True)
    _emit({"ok": False, "error": type(exc).__name__ + ": " + str(exc)})
"""


class ColabClient:
    """Colab CLI wrapper scoped to this project's fail-closed GPU workflows."""

    def __init__(
        self,
        *,
        sessions_file: str | os.PathLike[str],
        auth: str = "oauth2",
        cli: str = "colab",
        chunk_size_mb: int = 16,
        runner: Runner | None = None,
        stream_runner: StreamRunner | None = None,
        sleep: Callable[[float], None] = time.sleep,
        environ: Mapping[str, str] | None = None,
        command_timeout: float = 900.0,
        console: IO[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if auth not in {"oauth2", "adc"}:
            raise ColabError("auth must be 'oauth2' or 'adc'")
        if not 1 <= int(chunk_size_mb) <= 64:
            raise ColabError("chunk_size_mb must be within 1..64")
        self._sessions_file = Path(sessions_file).expanduser()
        self._validate_sessions_file()
        #: Private recovery copy of the session -> endpoint mapping. colab-cli 0.8.0 can
        #: truncate or corrupt ``sessions.json`` on an interrupted write after a listing
        #: probe; this sidecar keeps the only release identity available.
        self._recovery_file = self._sessions_file.with_name(f"{self._sessions_file.name}.recovery.json")
        self._auth = auth
        self._cli = cli
        self._chunk_bytes = int(chunk_size_mb) * MIB
        self._runner = runner or _default_runner
        self._stream_runner = stream_runner or _default_stream_runner
        self._sleep = sleep
        self._environ = dict(os.environ if environ is None else environ)
        self._timeout = command_timeout
        self._console = console if console is not None else sys.stdout
        self._clock = clock
        #: Usage snapshot verified after the most recent successful ``stop_session`` call.
        #: ``managed_session`` settles from this instead of re-querying against an expired
        #: deadline (which would leave an already-released reservation unresolved).
        self.last_verified_usage: ColabUsage | None = None

    # -- invocation ----------------------------------------------------------
    def _validate_sessions_file(self) -> None:
        path = self._sessions_file
        # lstat (never stat/follow) so a symlink cannot hide a FIFO/socket/directory or a
        # file owned by another user between the type/owner check and the CLI invocation.
        try:
            details = path.lstat()
        except FileNotFoundError:
            details = None
        except OSError as exc:
            raise ColabSecurityError(
                f"could not inspect the colab sessions file: {type(exc).__name__}"
            ) from exc
        if details is not None:
            if stat.S_ISLNK(details.st_mode):
                raise ColabSecurityError("colab sessions file must not be a symlink")
            if not stat.S_ISREG(details.st_mode):
                raise ColabSecurityError("colab sessions file must be a regular file")
            getuid = getattr(os, "getuid", None)
            if getuid is not None and details.st_uid != getuid():
                raise ColabSecurityError("colab sessions file must be owned by the current user")
        parent = path.parent
        if parent.exists() and parent.is_symlink():
            raise ColabSecurityError("colab sessions file parent must not be a symlink")
        if not _is_gitignored_sessions_location(path):
            raise ColabError(
                "colab sessions file must be named *colab_sessions*.json, live under runs/, "
                "or under the system temp directory (never a tracked repository path)"
            )

    def _prepare_sessions_dir(self) -> None:
        """Create/keep the sessions directory a private ``0700`` home for CLI history."""
        parent = self._sessions_file.parent
        if parent.is_symlink():
            raise ColabSecurityError("colab sessions file parent must not be a symlink")
        parent.mkdir(parents=True, exist_ok=True)
        if parent.is_symlink():
            raise ColabSecurityError("colab sessions file parent must not be a symlink")
        resolved = parent.resolve()
        shared = {Path(tempfile.gettempdir()).resolve(), Path(resolved.anchor)}
        if resolved not in shared:
            with contextlib.suppress(OSError):
                parent.chmod(0o700)

    def _argv(self, args: Sequence[str]) -> list[str]:
        return [self._cli, "--auth", self._auth, "--config", str(self._sessions_file), *map(str, args)]

    def _protect_sessions_file(self, allow_chmod_failure: bool = False) -> None:
        """Keep the CLI session file private and non-symlinked.

        Privacy/ownership checks always fail closed. Only an ``OSError`` from the
        ``chmod`` itself may be tolerated, and only for emergency reconciliation/cleanup:
        a persistent permission failure must never discard an already-fetched listing or
        ``colab stop`` result while a VM may still be billing.
        """
        try:
            details = self._sessions_file.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISLNK(details.st_mode):
            raise ColabSecurityError("colab sessions file must not be a symlink")
        if not stat.S_ISREG(details.st_mode):
            raise ColabSecurityError("colab sessions file must be a regular file")
        getuid = getattr(os, "getuid", None)
        if getuid is not None and details.st_uid != getuid():
            raise ColabSecurityError("colab sessions file must be owned by the current user")
        if stat.S_IMODE(details.st_mode) == 0o600:
            return
        try:
            self._sessions_file.chmod(0o600)
        except OSError as exc:
            if not allow_chmod_failure:
                raise
            logger.critical(
                "could not restrict colab sessions file to 0600 (%s); continuing emergency "
                "reconciliation/cleanup without discarding the CLI result",
                type(exc).__name__,
            )

    @staticmethod
    def _is_complete_session_entry(session: str, entry: Any) -> bool:
        """Return True only for a complete ``colab-cli`` 0.8.0 ``SessionState`` record.

        ``colab stop`` needs ``name``/``token``/``url``/``endpoint``; a partial record that
        merely carries an endpoint must never be treated as usable (or backed up as ours).
        """
        if not isinstance(entry, Mapping):
            return False
        if entry.get("name") != session:
            return False
        for required in ("name", "token", "url", "endpoint"):
            value = entry.get(required)
            if not isinstance(value, str) or not value.strip():
                return False
        return True

    def _read_local_session_entry(
        self,
        session: str,
        *,
        backup: bool = True,
        expected_endpoint: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the full local sessions-file entry for ``session`` before pruning can erase it.

        ``colab-cli`` 0.8.0 writes the sessions file as ``{session: {"endpoint": ...}}`` and
        ``sync_sessions()`` drops local entries that Google has not (yet) listed. Immediately
        after ``colab new`` that pruning can erase the only local copy of our VM identity, so
        reconciliation captures it first. Missing/unreadable/corrupt/foreign-owned files are
        ignored here; :meth:`_validate_sessions_file` still fails closed on every CLI call.

        ``backup`` persists the mapping to the private recovery sidecar. When a pinned
        ``expected_endpoint`` is supplied, a same-name replacement is never backed up.
        """
        path = self._sessions_file
        # O_NOFOLLOW + fstat closes the lstat/read TOCTOU window: a swapped symlink/FIFO
        # is refused here instead of blocking or reading another file.
        try:
            fd = os.open(
                path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
            )
        except OSError:
            return None
        try:
            details = os.fstat(fd)
            if not stat.S_ISREG(details.st_mode):
                return None
            getuid = getattr(os, "getuid", None)
            if getuid is not None and details.st_uid != getuid():
                return None
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                fd = -1  # fdopen owns the descriptor now
                text = handle.read(1 << 20)
        except (OSError, ValueError):
            return None
        finally:
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
        try:
            payload = json.loads(text)
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        entry = payload.get(session)
        if not isinstance(entry, dict):
            return None
        endpoint = entry.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip():
            return None
        result = dict(entry)
        # Back the identity up before a later probe can truncate the CLI-owned file. A
        # pinned stop only backs up the endpoint it is allowed to touch.
        if backup and (expected_endpoint is None or endpoint.strip() == expected_endpoint):
            self._save_recovery_entry(session, result)
        return result

    def _read_local_session_endpoint(self, session: str, *, backup: bool = True) -> str | None:
        entry = self._read_local_session_entry(session, backup=backup)
        if entry is None:
            return None
        endpoint = entry.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip():
            return None
        return endpoint.strip()

    def _pinned_session_entry(
        self, session: str, expected_endpoint: str, *, allow_backup: bool = True
    ) -> dict[str, Any] | None:
        """Return the complete local/recovery mapping pinned to ``expected_endpoint``.

        Candidates are matched one at a time: a same-name replacement in ``sessions.json``
        must never mask an intact complete backup for the endpoint this run recorded.
        """
        live = self._read_local_session_entry(
            session, backup=allow_backup, expected_endpoint=expected_endpoint
        )
        if self._is_complete_session_entry(session, live) and live["endpoint"].strip() == expected_endpoint:
            return live
        saved = self._load_recovery_entry(session)
        if self._is_complete_session_entry(session, saved) and saved["endpoint"].strip() == expected_endpoint:
            return saved
        return None

    def _load_recovery_payload(self) -> dict[str, Any] | None:
        """Read the private recovery sidecar with the same strict path validation."""
        path = self._recovery_file
        try:
            fd = os.open(
                path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
            )
        except OSError:
            return None
        try:
            details = os.fstat(fd)
            if not stat.S_ISREG(details.st_mode):
                return None
            getuid = getattr(os, "getuid", None)
            if getuid is not None and details.st_uid != getuid():
                return None
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                fd = -1  # fdopen owns the descriptor now
                text = handle.read(1 << 20)
        except (OSError, ValueError):
            return None
        finally:
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
        try:
            payload = json.loads(text)
        except ValueError:
            return None
        return payload if isinstance(payload, dict) else None

    def _load_recovery_entry(self, session: str) -> dict[str, Any] | None:
        """Return the backed-up mapping for ``session`` (survives a truncated sessions file)."""
        payload = self._load_recovery_payload()
        if payload is None:
            return None
        entry = payload.get(session)
        if not isinstance(entry, dict):
            return None
        endpoint = entry.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip():
            return None
        return dict(entry)

    def _atomic_write_private_json(self, path: Path, payload: Mapping[str, Any]) -> bool:
        """Atomically write ``payload`` as a ``0600`` JSON file beside ``path``."""
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                fd = -1  # fdopen owns the descriptor now
                json.dump(dict(payload), handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            Path(temporary).replace(path)
            return True
        finally:
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
            with contextlib.suppress(OSError):
                Path(temporary).unlink()

    def _save_recovery_entry(self, session: str, entry: Mapping[str, Any]) -> bool:
        """Persist a *complete* session record in the private recovery sidecar (``0600``)."""
        try:
            validate_session_name(session)
            if not self._is_complete_session_entry(session, entry):
                # An endpoint-only record cannot drive `colab stop` and must never
                # overwrite a complete backup.
                return False
            endpoint = entry["endpoint"]
            path = self._recovery_file
            parent = path.parent
            if parent.is_symlink() or not parent.is_dir():
                return False
            getuid = getattr(os, "getuid", None)
            parent_details = parent.stat()
            if getuid is not None and parent_details.st_uid != getuid():
                return False
            if stat.S_IMODE(parent_details.st_mode) != 0o700:
                parent.chmod(0o700)
            payload = self._load_recovery_payload() or {}
            existing = payload.get(session)
            existing_endpoint = existing.get("endpoint") if isinstance(existing, dict) else None
            new_endpoint = endpoint.strip()
            if (
                isinstance(existing_endpoint, str)
                and existing_endpoint.strip()
                and existing_endpoint.strip() != new_endpoint
            ):
                # A same-name replacement must never overwrite the owned backup;
                # the first verified endpoint stays pinned until release/reconcile.
                return False
            payload[session] = dict(entry)
            return self._atomic_write_private_json(path, payload)
        except (OSError, ValueError, TypeError, ColabError) as exc:
            logger.debug("could not write the recovery sessions sidecar: %s", exc)
            return False

    def _clear_recovery_entry(self, session: str) -> bool:
        """Forget a backed-up mapping only after release/reconciliation is proven."""
        try:
            validate_session_name(session)
            payload = self._load_recovery_payload()
            if payload is None or session not in payload:
                return True
            del payload[session]
            return self._atomic_write_private_json(self._recovery_file, payload)
        except (OSError, ValueError, TypeError, ColabError) as exc:
            logger.debug("could not clear the recovery sessions sidecar: %s", exc)
            return False

    def _restore_local_session_entry(self, session: str, entry: Mapping[str, Any]) -> bool:
        """Re-insert a pruned local session mapping without ever overwriting an existing one.

        The sessions file and its parent must still be private, regular, current-user-owned
        paths. The write is atomic (same-directory temp file, ``0600``, fsync, replace) so a
        crash can never leave a partial mapping that ``colab stop`` would misread.
        """
        try:
            validate_session_name(session)
            if not self._is_complete_session_entry(session, entry):
                # A partial record cannot authorize `colab stop`; only a complete backup
                # may repair the CLI-owned file.
                return False
            endpoint = entry["endpoint"].strip()
            path = self._sessions_file
            parent = path.parent
            if parent.is_symlink() or not parent.is_dir():
                return False
            getuid = getattr(os, "getuid", None)
            parent_details = parent.stat()
            if getuid is not None and parent_details.st_uid != getuid():
                return False
            if stat.S_IMODE(parent_details.st_mode) != 0o700:
                parent.chmod(0o700)
            payload: dict[str, Any] = {}
            try:
                details = path.lstat()
            except FileNotFoundError:
                details = None
            if details is not None:
                if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
                    return False
                if getuid is not None and details.st_uid != getuid():
                    return False
                try:
                    text = path.read_text(encoding="utf-8")
                    loaded = json.loads(text)
                except OSError:
                    return False
                except (UnicodeDecodeError, ValueError):
                    # colab-cli truncated/corrupted the file on an interrupted write;
                    # rebuild it from the verified mapping instead of losing the VM.
                    loaded = {}
                if isinstance(loaded, dict):
                    payload = loaded
            existing = payload.get(session)
            if self._is_complete_session_entry(session, existing):
                # A same-name replacement is never overwritten.
                return existing["endpoint"].strip() == endpoint
            # An incomplete record (e.g. only ``endpoint``) is repaired from the complete
            # backup, but a different non-blank endpoint still marks a replacement.
            existing_endpoint = existing.get("endpoint") if isinstance(existing, Mapping) else None
            if (
                isinstance(existing_endpoint, str)
                and existing_endpoint.strip()
                and existing_endpoint.strip() != endpoint
            ):
                return False
            payload[session] = dict(entry)
            return self._atomic_write_private_json(path, payload)
        except (OSError, ValueError, TypeError, ColabError) as exc:
            logger.debug("could not restore the local sessions entry: %s", exc)
            return False

    def _scrub_colab_cli_history(self, session_name: str) -> None:
        """Remove colab-cli's raw, unredacted per-session history file (best effort).

        ``colab-cli`` 0.8.0 always appends every command's code and output to
        ``~/.config/colab-cli/history/<session>.jsonl``. We never keep that file: it is
        unlinked only when it is a regular, non-symlink file owned by this user inside
        the expected history directory, and failure can never break VM cleanup.
        """
        try:
            validate_session_name(session_name)
            root = Path.home() / ".config" / "colab-cli" / "history"
            if root.is_symlink():
                return
            path = root / f"{session_name}.jsonl"
            if path.is_symlink() or not path.is_file():
                return
            details = path.lstat()
            if not stat.S_ISREG(details.st_mode) or details.st_uid != os.getuid():
                return
            path.unlink()
        except (OSError, ColabError):
            logger.warning("could not scrub colab-cli history for %s", session_name)

    def _run(
        self,
        args: Sequence[str],
        *,
        timeout: float | None = None,
        check: bool = True,
        deadline: float | None = None,
        allow_timeout: bool = False,
        allow_protect_failure: bool = False,
    ) -> CommandResult:
        if args and args[0] in {"repl", "auth", "drivemount", "ssh", "edit", "pay"}:
            raise ColabError(f"interactive colab subcommand {args[0]!r} is not allowed")
        # Re-validate on every invocation: the sessions file (and its parent) may have
        # been replaced with a symlink between calls.
        self._validate_sessions_file()
        effective_timeout = self._timeout if timeout is None else float(timeout)
        if deadline is not None:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise ColabCliError("session wall-clock deadline expired")
            effective_timeout = min(effective_timeout, remaining)
        argv = self._argv(args)
        self._prepare_sessions_dir()
        try:
            code, out, err = self._runner(argv, effective_timeout, self._environ)
        except subprocess.TimeoutExpired:
            if allow_timeout:
                raise
            raise ColabCliError("colab CLI command timed out") from None
        except OSError as exc:
            raise ColabCliError(f"failed to run the colab CLI: {type(exc).__name__}") from None
        finally:
            self._protect_sessions_file(allow_chmod_failure=allow_protect_failure)
        result = CommandResult(
            tuple(argv),
            int(code),
            redact(str(out), environ=self._environ),
            redact(str(err), environ=self._environ),
        )
        if check and result.returncode != 0:
            message = f"colab {args[0]} failed ({result.returncode}): {result.tail()}"
            raise (ColabAuthError if is_auth_error(result.output) else ColabCliError)(message)
        return result

    def _retry_transient_network(self, action: Callable[[], None], *, deadline: float | None) -> None:
        """Retry one idempotent transfer command across transient proxy/socket failures.

        ``colab upload``/``download`` move one verified chunk per call, so re-sending the
        same request after a proxy disconnect or temporary HTTP failure is safe.
        Authentication failures are never retried and non-transient CLI errors propagate.
        """
        last_error: ColabCliError | None = None
        for attempt in range(3):
            if attempt:
                remaining = None if deadline is None else max(0.0, deadline - self._clock())
                if remaining is not None and remaining <= 0:
                    break
                self._sleep(3.0 if remaining is None else min(3.0, remaining))
            try:
                action()
                return
            except ColabAuthError:
                raise
            except ColabCliError as exc:
                last_error = exc
                text = str(exc)
                if "timed out" not in text.lower() and _TRANSIENT_NET_RE.search(text) is None:
                    raise
        assert last_error is not None
        raise last_error

    # -- read-only queries ---------------------------------------------------
    def version(self) -> tuple[int, int, int]:
        match = _VERSION_RE.search(self._run(["version"]).output)
        if not match:
            raise ColabCliError("could not parse `colab version` output")
        found = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if found < COLAB_CLI_MIN_VERSION:
            raise ColabCliError(f"colab CLI {found} is older than the required {COLAB_CLI_MIN_VERSION}")
        return found

    def usage(
        self,
        *,
        deadline: float | None = None,
        allow_protect_failure: bool = False,
    ) -> ColabUsage:
        return parse_usage(
            self._run(
                ["usage"],
                deadline=deadline,
                allow_protect_failure=allow_protect_failure,
            ).output
        )

    def list_sessions(
        self,
        *,
        deadline: float | None = None,
        allow_protect_failure: bool = False,
    ) -> list[ColabSessionInfo]:
        return parse_sessions(
            self._run(
                ["sessions"],
                deadline=deadline,
                allow_protect_failure=allow_protect_failure,
            ).output
        )

    def status(self, session: str) -> str:
        return self._run(["status", "-s", validate_session_name(session)]).output

    # -- budget --------------------------------------------------------------
    def check_budget_and_orphans(
        self,
        budget: Any,
        *,
        project_spent_cu: float = 0.0,
        planned_wall_minutes: float,
        rate_cu_per_hr: float | None = None,
        min_wall_minutes: float = 10.0,
        usage: ColabUsage | None = None,
    ) -> BudgetDecision:
        """Gate a run before allocation. ``budget`` is a ``ColabCuBudgetConfig``-like object.

        Blocks on active/orphan sessions (``fail_on_active_orphans``), on a balance below
        ``min_balance_cu`` and when the remaining run/project/balance headroom cannot buy
        ``min_wall_minutes``. A longer plan is capped (``capped=True``) to the affordable window.
        """
        if budget.fail_on_active_orphans:
            sessions = self.list_sessions()
            if sessions:
                names = ", ".join(s.name for s in sessions)
                raise ColabBudgetError(f"active/orphan Colab sessions exist ({names}); stop them first")
        usage = usage or self.usage()
        if budget.fail_on_active_orphans and usage.active_assignments > 0:
            raise ColabBudgetError(f"{usage.active_assignments} active Colab assignment(s) still billing")
        if usage.balance_cu < budget.min_balance_cu:
            raise ColabBudgetError(
                f"CU balance {usage.balance_cu:.2f} < min_balance_cu {budget.min_balance_cu:.2f}"
            )
        if project_spent_cu < 0 or planned_wall_minutes <= 0:
            raise ColabBudgetError("project_spent_cu must be >= 0 and planned_wall_minutes > 0")
        if planned_wall_minutes < min_wall_minutes:
            raise ColabBudgetError(
                f"planned wall {planned_wall_minutes:.1f} min is below the minimum usable "
                f"{min_wall_minutes:.1f} min; refusing to allocate a VM"
            )
        rate = float(rate_cu_per_hr or budget.estimated_rate_cu_per_hr)
        if rate <= 0:
            raise ColabBudgetError("CU rate must be positive")
        estimated = rate * planned_wall_minutes / 60.0
        allowed = min(
            budget.max_run_cu,
            budget.max_project_cu - project_spent_cu,
            usage.balance_cu - budget.min_balance_cu,
        )
        affordable_minutes = max(0.0, allowed) / rate * 60.0
        if affordable_minutes < min_wall_minutes:
            raise ColabBudgetError(
                f"CU budget exhausted: spent {project_spent_cu:.2f}/{budget.max_project_cu:.2f} project CU, "
                f"run cap {budget.max_run_cu:.2f}, balance {usage.balance_cu:.2f}; "
                f"only {affordable_minutes:.1f} min affordable at {rate:.2f} CU/h"
            )
        wall = min(float(planned_wall_minutes), affordable_minutes)
        return BudgetDecision(
            balance_cu=usage.balance_cu,
            project_spent_cu=project_spent_cu,
            estimated_run_cu=estimated,
            allowed_run_cu=allowed,
            rate_cu_per_hr=rate,
            max_wall_minutes=wall,
            capped=estimated > allowed,
            active_assignments=usage.active_assignments,
        )

    # -- allocation ----------------------------------------------------------
    def allocate_gpu(
        self,
        session: str,
        gpu_priority: Sequence[str] = ("L4", "T4"),
        high_mem: bool = False,
        max_alloc_retries: int = 1,
        *,
        budget: Any = None,
        project_spent_cu: float = 0.0,
        balance_before: float | None = None,
        planned_wall_minutes: float | None = None,
        min_wall_minutes: float = 10.0,
        decision: BudgetDecision | None = None,
        session_deadline: float | None = None,
        release_margin_seconds: float | None = None,
        on_allocation_intent: Callable[[str, str], None] | None = None,
        on_endpoint: Callable[[str], None] | None = None,
    ) -> ColabAllocation:
        """Allocate ``session``; the budget preflight always runs when a budget is supplied.

        The CLI 0.8.0 gate and the pre-existing-session snapshot run *before* ``colab new``.
        The session deadline starts there too, and every ``new`` call is bounded by the
        remaining time before the release margin, so a hung allocation cannot consume the
        whole budget. Any endpoint that appears during an uncertain, failed or interrupted
        ``colab new`` is reconciled immediately: a named row is adopted (or cleaned up by
        the caller), while an unnamed ``[?]`` endpoint fails closed with
        ``unresolved_endpoint`` set and **no retry and no GPU fallback**.
        """
        validate_session_name(session)
        if not gpu_priority or any(gpu not in COLAB_GPUS for gpu in gpu_priority):
            raise ColabError(f"gpu_priority must be a non-empty subset of {COLAB_GPUS}")
        # P2-1: the version gate runs during preflight, before any billable allocation.
        self.version()
        baseline_active = 0
        if budget is not None:
            if planned_wall_minutes is None:
                raise ColabBudgetError("planned_wall_minutes is required with a CU budget")
            if decision is None:
                decision = self.check_budget_and_orphans(
                    budget,
                    project_spent_cu=project_spent_cu,
                    planned_wall_minutes=planned_wall_minutes,
                    min_wall_minutes=min_wall_minutes,
                )
            retries = max(0, int(budget.max_alloc_retries))
            if balance_before is None:
                # Anchor to the caller's reservation snapshot when provided; the live
                # admission usage is only a fallback identity.
                balance_before = decision.balance_cu
            baseline_active = decision.active_assignments
            budget_seconds = max(0.0, float(decision.max_wall_minutes) * 60.0)
            if session_deadline is None:
                session_deadline = self._clock() + budget_seconds
            if release_margin_seconds is None:
                release_margin_seconds = _release_margin_seconds(budget_seconds)
        else:
            retries = max(0, int(max_alloc_retries))
            if release_margin_seconds is None:
                release_margin_seconds = 0.0

        def work_deadline() -> float | None:
            if session_deadline is None:
                return None
            return session_deadline - max(0.0, float(release_margin_seconds or 0.0))

        baseline = self.list_sessions()
        baseline_endpoints = frozenset(s.endpoint for s in baseline if s.endpoint)
        if any(s.name == session for s in baseline):
            raise ColabError(f"session {session!r} already exists")
        attempts: list[str] = []
        refusals: list[str] = []
        alloc_started_at: float | None = None
        noted_endpoints: set[str] = set()

        def note_endpoint(endpoint: str | None) -> None:
            if not endpoint or endpoint in noted_endpoints:
                return
            if on_endpoint is not None:
                on_endpoint(endpoint)
            noted_endpoints.add(endpoint)

        def reconcile(*, emergency: bool = False) -> ReconcileResult:
            """Attribute newly appearing endpoints to this allocation attempt.

            Returns an adopted allocation when exactly the named session appeared, an
            ``unresolved`` owned endpoint when that VM may still bill, and/or a ``foreign``
            diagnostic endpoint. Any non-empty foreign row blocks retry/fallback even when
            its endpoint is blank. ``colab sessions`` prunes local entries Google has not
            returned yet, so the local sessions.json identity is captured *before* the first
            listing; foreign-only probes are polled (bounded) because our own VM may still be
            spawning behind them.
            """
            reconcile_deadline = (
                None if session_deadline is None else max(session_deadline, self._clock() + 30.0)
            )
            # Only the most recent reconciliation may prove "no VM exists"; a stale
            # post-release usage from an earlier stop must never authorize a settlement.
            self.last_verified_usage = None
            # Capture the endpoint from `colab new`'s local config before `colab sessions`
            # can prune it. If state recording fails while the VM may be billing, release it.
            saved_entry = self._read_local_session_entry(session) or self._load_recovery_entry(session)
            local_endpoint = None
            if saved_entry is not None:
                saved_endpoint = saved_entry.get("endpoint")
                if isinstance(saved_endpoint, str) and saved_endpoint.strip():
                    local_endpoint = saved_endpoint.strip()
            if local_endpoint is not None and local_endpoint in baseline_endpoints:
                local_endpoint = None
                saved_entry = None
            if local_endpoint is not None:
                try:
                    note_endpoint(local_endpoint)
                except BaseException as exc:
                    released = self._stop_quietly(
                        session,
                        expected_endpoint=local_endpoint,
                        baseline_active=baseline_active,
                        baseline_endpoints=baseline_endpoints,
                        deadline=session_deadline,
                    )
                    receipt = (
                        self._release_receipt(
                            gpu=attempts[-1] if attempts else str(gpu_priority[0]),
                            endpoint=local_endpoint,
                            balance_before=balance_before,
                        )
                        if released
                        else None
                    )
                    with contextlib.suppress(AttributeError):
                        if receipt is not None:
                            exc.colab_release_receipt = receipt  # type: ignore[attr-defined]
                        else:
                            exc.unresolved_endpoint = local_endpoint  # type: ignore[attr-defined]
                    raise

            listed: list[Any] = []
            new_rows: list[Any] = []
            owners: list[Any] = []
            foreign: list[Any] = []
            same_name_unusable: list[Any] = []
            seen_foreign: str | None = None
            seen_same_name_unusable = False
            for attempt in range(3):
                remaining = (
                    None if reconcile_deadline is None else max(0.0, reconcile_deadline - self._clock())
                )
                probe_deadline = None
                if remaining is not None:
                    probe_deadline = min(
                        reconcile_deadline,
                        self._clock() + min(10.0, remaining / 3.0),
                    )
                try:
                    listed = self.list_sessions(
                        deadline=probe_deadline,
                        allow_protect_failure=True,
                    )
                except ColabError as exc:
                    if saved_entry is not None and self._read_local_session_entry(session) is None:
                        # The failing probe may still have run sync_sessions() and pruned us.
                        self._restore_local_session_entry(session, saved_entry)
                    if attempt + 1 >= 3:
                        raise ColabAllocationError(
                            "could not reconcile `colab sessions` after an uncertain allocation: "
                            f"{type(exc).__name__}",
                            unresolved_endpoint=local_endpoint,
                        ) from exc
                    pause = 2.0 if remaining is None else min(2.0, remaining)
                    if pause > 0:
                        self._sleep(pause)
                    continue
                if saved_entry is not None and self._read_local_session_entry(session) is None:
                    # colab-cli 0.8.0 prunes local entries Google has not returned yet. Restore
                    # the private mapping *immediately* so the next probe cannot turn our VM
                    # into an unattributable `[?]` row and cleanup can still address it.
                    self._restore_local_session_entry(session, saved_entry)
                new_rows = [s for s in listed if s.endpoint not in baseline_endpoints]
                owners = []
                foreign = []
                same_name_unusable = []
                for row in new_rows:
                    if row.name == session:
                        if (
                            row.endpoint
                            and row.endpoint.strip()
                            and (local_endpoint is None or row.endpoint == local_endpoint)
                        ):
                            owners.append(row)
                        else:
                            # A blank same-name row cannot be adopted; a same-name row
                            # advertising an endpoint other than the one captured locally is
                            # a replacement/foreign VM. Neither may ever be adopted or
                            # stopped as this run's session.
                            same_name_unusable.append(row)
                            if row.endpoint and row.endpoint.strip():
                                foreign.append(row)
                    elif local_endpoint is not None and row.endpoint == local_endpoint:
                        # A pruned/renamed ``[?]`` row matching only the captured endpoint is
                        # not proof of ownership: fail closed below instead of adopting or
                        # stopping it.
                        same_name_unusable.append(row)
                    else:
                        foreign.append(row)
                if same_name_unusable:
                    seen_same_name_unusable = True
                if foreign and seen_foreign is None:
                    seen_foreign = foreign[0].endpoint or "<unidentified endpoint>"
                if owners:
                    break
                # A refusal/timeout can precede server-side visibility of the VM that is
                # still spawning. A foreign-only listing is not proof that our own VM is
                # absent, so keep polling instead of falling back to another GPU.
                if attempt + 1 >= 3:
                    break
                pause = 2.0 if remaining is None else min(2.0, remaining)
                if pause > 0:
                    self._sleep(pause)
            foreign_endpoint = seen_foreign
            pruned_owned = (
                not owners
                and local_endpoint is not None
                and any(row.endpoint == local_endpoint for row in same_name_unusable)
            )
            if pruned_owned:
                # The server still shows our captured endpoint only as a `[?]` row. Restore
                # the pruned private mapping (colab stop needs it) and tear the assignment
                # down, while still refusing adoption and keeping fallback blocked.
                if saved_entry is not None and self._read_local_session_entry(session) is None:
                    self._restore_local_session_entry(session, saved_entry)
                released = self._stop_quietly(
                    session,
                    expected_endpoint=local_endpoint,
                    baseline_active=baseline_active,
                    baseline_endpoints=baseline_endpoints,
                    deadline=session_deadline,
                    allow_pruned_local_match=True,
                )
                receipt = (
                    self._release_receipt(
                        gpu=attempts[-1] if attempts else str(gpu_priority[0]),
                        endpoint=local_endpoint,
                        balance_before=balance_before,
                    )
                    if released
                    else None
                )
                return ReconcileResult(
                    unresolved=local_endpoint,
                    foreign=foreign_endpoint,
                    release_receipt=receipt,
                )
            if not new_rows:
                # An empty listing is not proof that nothing is billing (the CLI may lag or
                # show an assignment without a row). Corroborate before allowing a retry or
                # an accelerator fallback. A captured local endpoint is always preserved, and
                # a foreign/same-name row seen on any earlier probe keeps the fallback blocked.
                try:
                    usage = self.usage(
                        deadline=reconcile_deadline,
                        allow_protect_failure=True,
                    )
                except ColabError:
                    return ReconcileResult(
                        unresolved=local_endpoint or "<unidentified active assignment>",
                        foreign=seen_foreign,
                    )
                if usage.active_assignments > baseline_active:
                    return ReconcileResult(
                        unresolved=local_endpoint or "<unidentified active assignment>",
                        foreign=seen_foreign,
                    )
                if local_endpoint is None and seen_foreign is None and not seen_same_name_unusable:
                    # Positive proof that ``colab new`` created no VM: an empty listing is
                    # corroborated by unchanged active assignments. A clean refusal raised
                    # below may therefore settle as a zero-spend release instead of leaving
                    # a phantom unresolved reservation.
                    self.last_verified_usage = usage
                return ReconcileResult(
                    unresolved=local_endpoint
                    or ("<unidentified owned endpoint>" if seen_same_name_unusable else None),
                    foreign=seen_foreign,
                )
            if owners:
                if len(owners) != 1 or same_name_unusable:
                    # Blank, duplicate, or conflicting same-name/identity rows cannot be
                    # adopted, and a name-only or ambiguous stop could hit another VM: fail
                    # closed without adopting or stopping anything.
                    return ReconcileResult(
                        unresolved=local_endpoint or "<unidentified owned endpoint>",
                        foreign=foreign_endpoint,
                    )
                endpoint = owners[0].endpoint
                if foreign:
                    # Our verified VM is billing too. Persist the *owned* release identity
                    # first (protected by cleanup on write error), then stop it. The foreign
                    # endpoint stays a diagnostic and is never recorded as this VM.
                    owned_label = endpoint
                    try:
                        note_endpoint(endpoint)
                    except BaseException as exc:
                        released = self._stop_quietly(
                            session,
                            expected_endpoint=endpoint,
                            baseline_active=baseline_active,
                            baseline_endpoints=baseline_endpoints,
                            deadline=session_deadline,
                        )
                        receipt = (
                            self._release_receipt(
                                gpu=attempts[-1] if attempts else str(gpu_priority[0]),
                                endpoint=endpoint,
                                balance_before=balance_before,
                            )
                            if released
                            else None
                        )
                        with contextlib.suppress(AttributeError):
                            if receipt is not None:
                                exc.colab_release_receipt = receipt  # type: ignore[attr-defined]
                            else:
                                exc.unresolved_endpoint = owned_label  # type: ignore[attr-defined]
                            exc.foreign_endpoint = foreign_endpoint  # type: ignore[attr-defined]
                        raise
                    released = self._stop_quietly(
                        session,
                        expected_endpoint=endpoint,
                        baseline_active=baseline_active,
                        baseline_endpoints=baseline_endpoints,
                        deadline=session_deadline,
                    )
                    return ReconcileResult(
                        unresolved=None if released else owned_label,
                        foreign=foreign_endpoint,
                    )
                gpu_label = attempts[-1] if attempts else str(gpu_priority[0])
                try:
                    note_endpoint(endpoint)
                except BaseException as exc:
                    # Persisting the release identity failed (e.g. state lock/IO). The VM is
                    # already billing, so release it now instead of leaving it unreconciled.
                    released = self._stop_quietly(
                        session,
                        expected_endpoint=endpoint,
                        baseline_active=baseline_active,
                        baseline_endpoints=baseline_endpoints,
                        deadline=session_deadline,
                    )
                    receipt = (
                        self._release_receipt(
                            gpu=gpu_label,
                            endpoint=endpoint,
                            balance_before=balance_before,
                        )
                        if released
                        else None
                    )
                    with contextlib.suppress(AttributeError):
                        if receipt is not None:
                            exc.colab_release_receipt = receipt  # type: ignore[attr-defined]
                        else:
                            exc.unresolved_endpoint = endpoint  # type: ignore[attr-defined]
                    raise
                return ReconcileResult(
                    adopted=self._post_allocation(
                        session,
                        gpu_label,
                        attempts,
                        budget,
                        project_spent_cu,
                        planned_wall_minutes,
                        endpoint=endpoint,
                        balance_before=balance_before,
                        baseline_active=baseline_active,
                        min_wall_minutes=min_wall_minutes,
                        session_deadline=session_deadline,
                        release_margin_seconds=float(release_margin_seconds or 0.0),
                        baseline_endpoints=baseline_endpoints,
                        alloc_started_at=alloc_started_at,
                        allow_protect_failure=emergency,
                    )
                )
            if same_name_unusable and local_endpoint is None:
                # A blank same-name row was listed; it cannot be adopted or safely stopped.
                return ReconcileResult(unresolved="<unidentified owned endpoint>", foreign=foreign_endpoint)
            # Foreign-only (or a local identity that never surfaced as an owner): block the
            # retry/fallback. Never lose a captured owned endpoint.
            return ReconcileResult(unresolved=local_endpoint, foreign=foreign_endpoint)

        def fail_unresolved(
            endpoint: str | None,
            detail: str,
            *,
            foreign: str | None = None,
        ) -> ColabAllocationError:
            label = endpoint or "<unidentified endpoint>"
            message = (
                f"{detail}; a new Colab assignment ({label}) appeared that this run cannot "
                "prove it owns. Refusing to retry or fall back to another GPU — inspect "
                "`colab sessions` and release it manually before allocating again."
            )
            if foreign is not None:
                message += f" A foreign endpoint ({foreign}) also appeared and was not adopted."
            return ColabAllocationError(
                message,
                unresolved_endpoint=endpoint,
                foreign_endpoint=foreign,
            )

        def blocked_error(outcome: ReconcileResult, detail: str) -> ColabAllocationError | None:
            """Translate a blocked reconciliation into a fail-closed allocation error."""
            if not outcome.blocked:
                return None
            if outcome.unresolved is not None:
                error = fail_unresolved(outcome.unresolved, detail, foreign=outcome.foreign)
            else:
                error = ColabAllocationError(
                    f"{detail}; a foreign Colab assignment ({outcome.foreign}) appeared while this "
                    "run's own VM was released. Refusing to retry or fall back to another GPU — "
                    "inspect `colab sessions` and release it manually before allocating again.",
                    unresolved_endpoint=None,
                    foreign_endpoint=outcome.foreign,
                )
            if outcome.release_receipt is not None:
                error.colab_release_receipt = outcome.release_receipt  # type: ignore[attr-defined]
            return error

        def settle_zero_spend(error: ColabError, gpu: str) -> None:
            """Attach a verified zero-spend release receipt to a clean allocation failure.

            Called only after :func:`reconcile` proved that no VM was created (empty
            corroborated listing + unchanged active assignments), so the CLI can settle
            the failed reservation as released with ``cu_spent=0.0`` instead of charging
            a phantom unresolved allocation.
            """
            receipt = self._release_receipt(gpu=gpu, endpoint=None, balance_before=balance_before)
            if receipt is not None:
                error.colab_release_receipt = receipt  # type: ignore[attr-defined]

        def honor_deferred_signal(caught: list[int], outcome: ReconcileResult) -> None:
            """Release a just-reconciled VM, then re-raise the deferred interrupt."""
            if not caught:
                return
            adopted = outcome.adopted
            receipt = None
            if adopted is not None:
                released = self._stop_quietly(
                    session,
                    expected_endpoint=adopted.endpoint,
                    baseline_active=baseline_active,
                    baseline_endpoints=baseline_endpoints,
                    deadline=session_deadline,
                )
                if released:
                    receipt = self._release_receipt(
                        gpu=adopted.gpu,
                        endpoint=adopted.endpoint,
                        balance_before=adopted.balance_before,
                    )
            exc = KeyboardInterrupt(
                f"received signal {caught[0]} during Colab allocation; the session was released"
            )
            if receipt is not None:
                exc.colab_release_receipt = receipt  # type: ignore[attr-defined]
            elif adopted is not None:
                exc.unresolved_endpoint = adopted.endpoint  # type: ignore[attr-defined]
            elif outcome.unresolved is not None:
                exc.unresolved_endpoint = outcome.unresolved  # type: ignore[attr-defined]
            if outcome.foreign is not None:
                exc.foreign_endpoint = outcome.foreign  # type: ignore[attr-defined]
            if outcome.release_receipt is not None:
                exc.colab_release_receipt = outcome.release_receipt  # type: ignore[attr-defined]
            raise exc

        for gpu in gpu_priority:
            for attempt in range(retries + 1):
                if attempts:
                    with _shield_allocation() as caught:
                        outcome = reconcile(emergency=True)
                        honor_deferred_signal(caught, outcome)
                    if outcome.adopted is not None:
                        return outcome.adopted
                    blocked = blocked_error(outcome, "previous allocation is unresolved")
                    if blocked is not None:
                        raise blocked
                limit = work_deadline()
                if limit is not None and limit - self._clock() <= 0:
                    raise ColabAllocationError(
                        "session work deadline expired before `colab new` (release margin kept)"
                    )
                if alloc_started_at is None:
                    alloc_started_at = self._clock()
                if on_allocation_intent is not None:
                    on_allocation_intent(session, gpu)
                args = ["new", "-s", session, "--gpu", gpu]
                if high_mem and gpu not in SINGLE_SHAPE_GPUS:
                    args.append("--high-mem")
                attempts.append(gpu)
                new_timeout = self._timeout
                if limit is not None:
                    new_timeout = min(new_timeout, max(1.0, limit - self._clock()))
                # A signal between a server-side success and this reconciliation would make
                # the endpoint unknowable (and leave a billable VM). Shield both together.
                with _shield_allocation() as caught:
                    try:
                        result = self._run(args, check=False, allow_timeout=True, timeout=new_timeout)
                    except subprocess.TimeoutExpired:
                        outcome = reconcile(emergency=True)
                        honor_deferred_signal(caught, outcome)
                        if outcome.adopted is not None:
                            return outcome.adopted
                        blocked = blocked_error(outcome, f"{gpu}: `colab new` timed out")
                        if blocked is not None:
                            raise blocked from None
                        # A timeout is ambiguous: the VM may exist even if the listing does
                        # not show it yet. Never retry or fall back to another accelerator.
                        raise ColabAllocationError(
                            f"{gpu}: `colab new` timed out and no new endpoint could be "
                            "attributed; refusing to retry or fall back. Verify `colab sessions` "
                            "before allocating again."
                        ) from None
                    except ColabInterrupted as exc:
                        outcome = reconcile(emergency=True)
                        honor_deferred_signal(caught, outcome)
                        adopted = outcome.adopted
                        if adopted is not None:
                            released = self._stop_quietly(
                                session,
                                expected_endpoint=adopted.endpoint,
                                baseline_active=baseline_active,
                                baseline_endpoints=baseline_endpoints,
                                deadline=session_deadline,
                            )
                            receipt = (
                                self._release_receipt(
                                    gpu=adopted.gpu,
                                    endpoint=adopted.endpoint,
                                    balance_before=adopted.balance_before,
                                )
                                if released
                                else None
                            )
                            if receipt is not None:
                                with contextlib.suppress(AttributeError):
                                    exc.colab_release_receipt = receipt  # type: ignore[attr-defined]
                            elif not released:
                                with contextlib.suppress(AttributeError):
                                    exc.unresolved_endpoint = adopted.endpoint  # type: ignore[attr-defined]
                        elif outcome.unresolved is not None:
                            with contextlib.suppress(AttributeError):
                                exc.unresolved_endpoint = outcome.unresolved  # type: ignore[attr-defined]
                        if outcome.foreign is not None:
                            with contextlib.suppress(AttributeError):
                                exc.foreign_endpoint = outcome.foreign  # type: ignore[attr-defined]
                        if outcome.release_receipt is not None:
                            with contextlib.suppress(AttributeError):
                                exc.colab_release_receipt = outcome.release_receipt  # type: ignore[attr-defined]
                        raise
                    except ColabError as exc:
                        outcome = reconcile(emergency=True)
                        honor_deferred_signal(caught, outcome)
                        if outcome.adopted is not None:
                            return outcome.adopted
                        blocked = blocked_error(outcome, f"{gpu}: `colab new` failed")
                        if blocked is not None:
                            raise blocked from exc
                        raise ColabAllocationError(
                            f"{gpu}: `colab new` failed ambiguously ({type(exc).__name__}); "
                            "refusing to retry or fall back. Verify `colab sessions` before "
                            "allocating again."
                        ) from exc
                    except Exception as exc:
                        # A local error after the server may already have spawned the VM
                        # (for example `_protect_sessions_file()` raising PermissionError)
                        # is ambiguous: reconcile and release before surfacing it, and never
                        # fall back to another GPU.
                        outcome = reconcile(emergency=True)
                        honor_deferred_signal(caught, outcome)
                        adopted = outcome.adopted
                        if adopted is not None:
                            released = self._stop_quietly(
                                session,
                                expected_endpoint=adopted.endpoint,
                                baseline_active=baseline_active,
                                baseline_endpoints=baseline_endpoints,
                                deadline=session_deadline,
                            )
                            receipt = (
                                self._release_receipt(
                                    gpu=adopted.gpu,
                                    endpoint=adopted.endpoint,
                                    balance_before=adopted.balance_before,
                                )
                                if released
                                else None
                            )
                            with contextlib.suppress(AttributeError):
                                if receipt is not None:
                                    exc.colab_release_receipt = receipt  # type: ignore[attr-defined]
                                else:
                                    exc.unresolved_endpoint = adopted.endpoint  # type: ignore[attr-defined]
                        elif outcome.unresolved is not None:
                            with contextlib.suppress(AttributeError):
                                exc.unresolved_endpoint = outcome.unresolved  # type: ignore[attr-defined]
                        if outcome.foreign is not None:
                            with contextlib.suppress(AttributeError):
                                exc.foreign_endpoint = outcome.foreign  # type: ignore[attr-defined]
                        if outcome.release_receipt is not None:
                            with contextlib.suppress(AttributeError):
                                exc.colab_release_receipt = outcome.release_receipt  # type: ignore[attr-defined]
                        raise
                    if result.returncode == 0:
                        outcome = reconcile()
                        honor_deferred_signal(caught, outcome)
                        if outcome.adopted is not None:
                            return outcome.adopted
                        blocked = blocked_error(outcome, "`colab new` reported success")
                        if blocked is not None:
                            raise blocked
                        raise ColabCliError(f"`colab new` reported success but {session!r} is not listed")
                    outcome = reconcile(emergency=True)
                    honor_deferred_signal(caught, outcome)
                    if outcome.adopted is not None:
                        return outcome.adopted
                    blocked = blocked_error(outcome, f"{gpu}: `colab new` failed")
                    if blocked is not None:
                        raise blocked
                    diagnostics = result.output.replace(session, "")
                    if is_auth_error(diagnostics):
                        error = ColabAuthError(
                            f"colab authentication failed (no GPU fallback): {result.tail()}"
                        )
                        settle_zero_spend(error, gpu)
                        raise error
                    if not is_allocation_refusal(diagnostics):
                        error = ColabCliError(f"colab new failed ({result.returncode}): {result.tail()}")
                        settle_zero_spend(error, gpu)
                        raise error
                refusals.append(f"{gpu}: {result.tail(300)}")
                logger.warning("Colab refused %s (attempt %d): %s", gpu, attempt + 1, result.tail(300))
                if attempt < retries:
                    pause = min(60.0, 10.0 * (attempt + 1))
                    if limit is not None:
                        pause = min(pause, max(0.0, limit - self._clock()))
                    if pause > 0:
                        self._sleep(pause)
        error = ColabAllocationError("all accelerators refused: " + " | ".join(refusals))
        settle_zero_spend(error, attempts[-1] if attempts else str(gpu_priority[0]))
        raise error

    def _stop_quietly(
        self,
        session: str,
        *,
        expected_endpoint: str | None,
        baseline_active: int,
        baseline_endpoints: frozenset[str] | None = None,
        deadline: float | None = None,
        allow_pruned_local_match: bool = False,
    ) -> bool:
        """Stop only a VM this run provably created; never disturb a pre-existing session.

        Returns ``True`` only when :meth:`stop_session` proved the release. Ownership is
        checked inside its retrying attempt loop (the redundant single-shot listing probe
        that used to live here could skip the stop on one transient timeout).
        """
        # The post-allocation ``usage()`` call may itself consume the entire session
        # deadline. Cleanup must still get a fresh bounded window: skipping the stop here
        # would leave the VM billing until manual intervention.
        if deadline is not None:
            deadline = max(deadline, self._clock() + 30.0)
        try:
            return bool(
                self.stop_session(
                    session,
                    verify_released=True,
                    expected_endpoint=expected_endpoint,
                    baseline_active=baseline_active,
                    baseline_endpoints=baseline_endpoints,
                    deadline=deadline,
                    allow_protect_failure=True,
                    # Pre-yield cleanup knows the pinned endpoint; a pruned mapping must
                    # not prevent it from tearing that VM down.
                    allow_pruned_local_match=allow_pruned_local_match or bool(expected_endpoint),
                )
            )
        except Exception as exc:
            # Cleanup must never mask the allocation/setup failure that triggered it,
            # including local errors (e.g. chmod PermissionError) on every CLI call.
            logger.error("failed to stop %s after a failed allocation/setup: %s", session, exc)
            return False

    def _release_receipt(
        self,
        *,
        gpu: str,
        endpoint: str | None,
        balance_before: float | None,
    ) -> dict[str, Any] | None:
        """Build a settlement receipt from a verified ``_stop_quietly`` release.

        Only available after :meth:`stop_session` proved the endpoint gone *and* fetched
        a post-release ``usage()``. Callers attach this to the raised exception so the CLI
        can settle a pre-yield failure as released instead of unresolved.
        """
        usage = self.last_verified_usage
        if usage is None:
            return None
        before = usage.balance_cu if balance_before is None else float(balance_before)
        return {
            "released": True,
            "gpu": gpu,
            "endpoint": endpoint,
            "balance_after": usage.balance_cu,
            "cu_spent": max(0.0, before - usage.balance_cu),
            "rate_per_hr": usage.usage_rate_per_hr,
        }

    def _post_allocation(
        self,
        session: str,
        gpu: str,
        attempts: list[str],
        budget: Any,
        project_spent_cu: float,
        planned_wall_minutes: float | None,
        *,
        endpoint: str | None,
        balance_before: float | None,
        baseline_active: int,
        min_wall_minutes: float,
        session_deadline: float | None = None,
        release_margin_seconds: float = 0.0,
        baseline_endpoints: frozenset[str] = frozenset(),
        alloc_started_at: float | None = None,
        allow_protect_failure: bool = False,
    ) -> ColabAllocation:
        try:
            usage = self.usage(
                deadline=session_deadline,
                allow_protect_failure=allow_protect_failure,
            )
        except BaseException as exc:
            # The VM exists and bills CU: stop the one we just created before surfacing the error.
            released = self._stop_quietly(
                session,
                expected_endpoint=endpoint,
                baseline_active=baseline_active,
                baseline_endpoints=baseline_endpoints,
                deadline=session_deadline,
            )
            receipt = self._release_receipt(gpu=gpu, endpoint=endpoint, balance_before=balance_before)
            if released and receipt is not None:
                with contextlib.suppress(AttributeError):
                    exc.colab_release_receipt = receipt  # type: ignore[attr-defined]
            raise
        effective = planned_wall_minutes
        if budget is not None and planned_wall_minutes is not None:
            rate = usage.usage_rate_per_hr if usage.usage_rate_per_hr > 0 else budget.estimated_rate_cu_per_hr
            allowed = min(
                budget.max_run_cu,
                budget.max_project_cu - project_spent_cu,
                usage.balance_cu - budget.min_balance_cu,
            )
            effective = (
                0.0 if rate <= 0 else min(float(planned_wall_minutes), max(0.0, allowed) / rate * 60.0)
            )
            if effective < min_wall_minutes:
                released = self._stop_quietly(
                    session,
                    expected_endpoint=endpoint,
                    baseline_active=baseline_active,
                    baseline_endpoints=baseline_endpoints,
                    deadline=session_deadline,
                )
                error = ColabBudgetError(
                    f"post-allocation CU headroom affords only {effective:.1f} min "
                    f"(< min_wall_minutes {min_wall_minutes:.1f}); the VM was stopped before use"
                )
                receipt = self._release_receipt(gpu=gpu, endpoint=endpoint, balance_before=balance_before)
                if released and receipt is not None:
                    with contextlib.suppress(AttributeError):
                        error.colab_release_receipt = receipt  # type: ignore[attr-defined]
                raise error
            # Tighten only downward: the preflight deadline started before `colab new`.
            # Anchor the live-rate cap to the allocation start, never to *now* after the
            # post-allocation `usage()` call, or slow I/O would silently extend the budget.
            if session_deadline is not None:
                anchor = self._clock() if alloc_started_at is None else alloc_started_at
                tightened = anchor + max(0.0, effective) * 60.0
                session_deadline = min(session_deadline, tightened)
        logger.info("allocated %s on %s (balance %.2f CU)", session, gpu, usage.balance_cu)
        return ColabAllocation(
            session=session,
            gpu=gpu,
            attempts=tuple(attempts),
            balance_before=usage.balance_cu if balance_before is None else balance_before,
            actual_rate_cu_per_hr=usage.usage_rate_per_hr,
            effective_max_wall_minutes=effective,
            endpoint=endpoint,
            session_deadline=session_deadline,
            release_margin_seconds=release_margin_seconds,
            baseline_endpoints=baseline_endpoints,
            baseline_active=baseline_active,
        )

    # -- release -------------------------------------------------------------
    def stop_session(
        self,
        session: str,
        verify_released: bool = True,
        *,
        expected_endpoint: str | None = None,
        baseline_active: int = 0,
        baseline_endpoints: frozenset[str] | None = None,
        attempts: int = 3,
        poll_seconds: float = 5.0,
        deadline: float | None = None,
        allow_protect_failure: bool = False,
        allow_pruned_local_match: bool = False,
    ) -> bool:
        """Stop and *prove* release: the session/endpoint must be gone and assignments must fall.

        ``colab stop`` succeeding is not proof: an orphan row can keep the endpoint billing.
        Release is accepted only when the session name is absent, the expected endpoint is
        absent from every listed row (including ``[?]`` orphans) and ``active_assignments``
        dropped to at most the pre-allocation baseline. When ``baseline_endpoints`` is
        supplied, a session whose endpoint is in that snapshot is never stopped.
        """
        validate_session_name(session)
        self.last_verified_usage = None
        self._scrub_colab_cli_history(session)
        # A pruned `[?]` assignment can only be unassigned through the local sessions file:
        # `colab stop` reads it. Capture the mapping before any listing probe can prune it,
        # but only when it actually belongs to the endpoint this stop is allowed to touch.
        saved_entry = None
        if expected_endpoint is not None and allow_pruned_local_match:
            # Pick the first *complete* candidate matching the recorded endpoint; a
            # same-name replacement in sessions.json must never mask the sidecar backup.
            saved_entry = self._pinned_session_entry(session, expected_endpoint)
        # Compute the emergency window before *any* ownership/listing probe. A slow
        # post-allocation query may already have consumed the caller's deadline, but the
        # release path still gets a fresh bounded stop+verify window.
        effective_deadline = None if deadline is None else max(deadline, self._clock() + 30.0)

        def left() -> float | None:
            return None if effective_deadline is None else max(0.0, effective_deadline - self._clock())

        def bounded(limit: float) -> float | None:
            if effective_deadline is None:
                return None
            return min(effective_deadline, self._clock() + max(0.0, limit))

        def verify_probe(limit: float) -> float | None:
            return bounded(min(limit, (left() or 0.0) / 3.0))

        def restore_pruned_mapping() -> None:
            """Put the private mapping back if a listing probe just pruned it.

            colab-cli 0.8.0 prunes local entries Google did not return on that probe. A
            transient omit followed by a `[?]` reappearance must not destroy the only
            handle `colab stop` has for the assignment; release is not yet verified here.
            """
            if saved_entry is None:
                return
            live_entry = self._read_local_session_entry(session, backup=False)
            if not (
                self._is_complete_session_entry(session, live_entry)
                and live_entry["endpoint"].strip() == expected_endpoint
            ):
                # Missing, partial, or same-name replacement: repair from the complete
                # pinned backup. `_restore_local_session_entry` refuses to overwrite a
                # valid different endpoint, so a replacement stays untouched.
                self._restore_local_session_entry(session, saved_entry)

        last = ""
        try:
            for attempt in range(attempts):
                rows: list[Any] = []
                current: list[Any] = []
                should_stop = True
                pruned_match = False
                # Ownership is confirmed before every attempt (including transient probe
                # failures, which consume an attempt but never suppress the eventual stop).
                # Even an unpinned stop probes the listing: a name-only `colab stop` must
                # never be issued for a session the server does not list.
                try:
                    try:
                        current = self.list_sessions(
                            deadline=verify_probe(10.0),
                            allow_protect_failure=allow_protect_failure,
                        )
                    finally:
                        # The probe may prune the mapping and *then* raise; restore it
                        # before any retry decision or `colab stop` can depend on it.
                        restore_pruned_mapping()
                except ColabError as exc:
                    last = f"ownership probe failed: {type(exc).__name__}"
                    if attempt + 1 < attempts:
                        pause = poll_seconds
                        if effective_deadline is not None:
                            pause = min(pause, max(0.0, effective_deadline - self._clock()))
                        self._sleep(pause)
                        continue
                    raise ColabReleaseError(
                        f"could not confirm ownership of session {session!r} before "
                        f"stopping: {type(exc).__name__}",
                        unresolved_endpoint=expected_endpoint,
                    ) from exc
                rows = [s for s in current if s.name == session]
                baseline = baseline_endpoints or frozenset()
                if expected_endpoint is not None:
                    if len(rows) > 1 or (
                        rows
                        and (
                            not (rows[0].endpoint and rows[0].endpoint.strip())
                            or rows[0].endpoint != expected_endpoint
                        )
                    ):
                        raise ColabReleaseError(
                            f"refusing to stop session {session!r}: conflicting/ambiguous same-name rows",
                            unresolved_endpoint=expected_endpoint,
                        )
                    if rows:
                        if expected_endpoint in baseline:
                            raise ColabReleaseError(
                                f"refusing to stop session {session!r}: the recorded endpoint "
                                "is pre-existing",
                                unresolved_endpoint=expected_endpoint,
                            )
                        should_stop = True
                    elif any(s.endpoint == expected_endpoint for s in current):
                        # Only a complete pinned mapping may authorize `colab stop`; a
                        # replacement or partial record in sessions.json is never used.
                        pinned = self._pinned_session_entry(session, expected_endpoint, allow_backup=False)
                        pruned_match = (
                            allow_pruned_local_match
                            and expected_endpoint not in baseline
                            and pinned is not None
                        )
                        if not pruned_match:
                            raise ColabReleaseError(
                                f"endpoint {expected_endpoint!r} is listed without the expected "
                                f"session name {session!r}; refusing to stop by name",
                                unresolved_endpoint=expected_endpoint,
                            )
                        # The local mapping proves this unnamed row is our pruned session;
                        # `colab stop` can unassign it through that mapping.
                        should_stop = True
                        pruned_match = True
                    else:
                        # The expected VM is already absent: never issue a name-only
                        # stop (it could hit a same-name replacement); prove the
                        # assignment count dropped instead.
                        should_stop = False
                elif baseline_endpoints is not None:  # baseline snapshot without identity
                    if not rows:
                        should_stop = False
                    elif (
                        len(rows) != 1
                        or not (rows[0].endpoint and rows[0].endpoint.strip())
                        or rows[0].endpoint in baseline_endpoints
                    ):
                        raise ColabReleaseError(
                            f"refusing to stop session {session!r}: expected exactly one "
                            "listed row with a non-empty, newly allocated endpoint",
                            unresolved_endpoint=rows[0].endpoint or expected_endpoint,
                        )
                    else:
                        should_stop = True
                else:
                    # No pinned identity at all: a name-only stop is allowed only when the
                    # server lists exactly one row for this name and it carries a non-empty
                    # endpoint. Blank endpoints and duplicate rows are ambiguous.
                    if not rows:
                        should_stop = False
                    elif len(rows) != 1 or not (rows[0].endpoint and rows[0].endpoint.strip()):
                        raise ColabReleaseError(
                            f"refusing an unpinned stop of session {session!r}: expected exactly "
                            "one listed row with a non-empty endpoint",
                            unresolved_endpoint=None,
                        )
                    else:
                        should_stop = True
                if should_stop:
                    if pruned_match:
                        live_entry = self._read_local_session_entry(session, backup=False)
                        if not (
                            self._is_complete_session_entry(session, live_entry)
                            and live_entry["endpoint"].strip() == expected_endpoint
                        ):
                            # The stop is authorized only through a complete local mapping.
                            # Re-read it directly before `colab stop` so a replacement or a
                            # partial record can never be torn down.
                            raise ColabReleaseError(
                                f"refusing to stop session {session!r}: the local sessions file "
                                f"does not hold a complete record for {expected_endpoint!r}",
                                unresolved_endpoint=expected_endpoint,
                            )
                    remaining = left()
                    # Never let one `colab stop` consume the whole cleanup window: leave room
                    # for bounded verification and the next attempt.
                    attempt_timeout = 20.0
                    if remaining is not None:
                        attempt_timeout = min(15.0, remaining / 3.0)
                    try:
                        result = self._run(
                            ["stop", "-s", session],
                            check=False,
                            allow_timeout=True,
                            deadline=effective_deadline,
                            timeout=attempt_timeout,
                            allow_protect_failure=allow_protect_failure,
                        )
                        last = result.tail(300)
                    except subprocess.TimeoutExpired:
                        last = "`colab stop` timed out"
                    except ColabError as exc:
                        last = f"`colab stop` failed: {type(exc).__name__}"
                    if not verify_released:
                        return True
                try:
                    try:
                        sessions = self.list_sessions(
                            deadline=verify_probe(10.0),
                            allow_protect_failure=allow_protect_failure,
                        )
                    finally:
                        # Restore even when the verification listing prunes and raises;
                        # the next ownership probe must still be able to address a `[?]`.
                        restore_pruned_mapping()
                    usage = self.usage(
                        deadline=verify_probe(10.0),
                        allow_protect_failure=allow_protect_failure,
                    )
                except ColabError as exc:
                    last = f"could not verify release: {type(exc).__name__}"
                else:
                    named = [s for s in sessions if s.name == session]
                    endpoint_rows = (
                        [s for s in sessions if expected_endpoint and s.endpoint == expected_endpoint]
                        if expected_endpoint
                        else []
                    )
                    new_unowned = (
                        [s for s in sessions if s.endpoint and s.endpoint not in baseline_endpoints]
                        if expected_endpoint is None and baseline_endpoints is not None
                        else []
                    )
                    if (
                        not named
                        and not endpoint_rows
                        and not new_unowned
                        and usage.active_assignments <= baseline_active
                    ):
                        self.last_verified_usage = usage
                        # Release is proven: the backup identity is no longer needed.
                        self._clear_recovery_entry(session)
                        return True
                    last = (
                        f"stop result: {last}; session listed={bool(named)}, "
                        f"endpoint listed={bool(endpoint_rows)}, "
                        f"new unowned listed={bool(new_unowned)}, "
                        f"assignments={usage.active_assignments} (baseline {baseline_active})"
                    )
                if attempt + 1 < attempts:
                    pause = poll_seconds
                    if effective_deadline is not None:
                        pause = min(pause, max(0.0, effective_deadline - self._clock()))
                    self._sleep(pause)
            raise ColabReleaseError(
                f"session {session!r} could not be verified released: {last}",
                unresolved_endpoint=expected_endpoint,
            )
        finally:
            self._scrub_colab_cli_history(session)

    @contextlib.contextmanager
    def managed_session(
        self,
        session: str,
        *,
        gpu_priority: Sequence[str] = ("L4", "T4"),
        high_mem: bool = False,
        max_alloc_retries: int = 1,
        budget: Any = None,
        project_spent_cu: float = 0.0,
        balance_before: float | None = None,
        planned_wall_minutes: float | None = None,
        on_allocation_intent: Callable[[str, str], None] | None = None,
        on_endpoint: Callable[[str], None] | None = None,
    ) -> Iterator[ManagedRun]:
        """Allocate a GPU, yield a :class:`ManagedRun`, and *always* release + account the VM.

        The single monotonic deadline starts before ``colab new`` (using the preflight
        cap), and the run exposes ``effective_training_wall_minutes()`` so callers can
        subtract allocation/setup/upload time before rebuilding a training spec. A
        SIGINT/SIGTERM while allocating reconciles and releases the VM before re-raising.
        """
        validate_session_name(session)
        run = ManagedRun(session=session, clock=self._clock)
        decision = None
        session_deadline = None
        release_margin = None
        if budget is not None:
            if planned_wall_minutes is None:
                raise ColabBudgetError("planned_wall_minutes is required with a CU budget")
            decision = self.check_budget_and_orphans(
                budget, project_spent_cu=project_spent_cu, planned_wall_minutes=planned_wall_minutes
            )
            run.baseline_active = decision.active_assignments
            run.extra["budget"] = decision
            budget_seconds = max(0.0, float(decision.max_wall_minutes) * 60.0)
            session_deadline = self._clock() + budget_seconds
            release_margin = _release_margin_seconds(budget_seconds)
        previous = _install_signal_handlers()
        try:

            def record_endpoint(endpoint: str) -> None:
                # Reconciliation may discover the VM before `_post_allocation` returns;
                # keep the only release identity available to the caller/finally block.
                if run.endpoint is None:
                    run.endpoint = endpoint
                if on_endpoint is not None:
                    on_endpoint(endpoint)

            run.allocation = self.allocate_gpu(
                session,
                gpu_priority,
                high_mem,
                max_alloc_retries,
                budget=budget,
                project_spent_cu=project_spent_cu,
                balance_before=balance_before,
                planned_wall_minutes=planned_wall_minutes,
                decision=decision,
                session_deadline=session_deadline,
                release_margin_seconds=release_margin,
                on_allocation_intent=on_allocation_intent,
                on_endpoint=record_endpoint,
            )
            run.endpoint = run.allocation.endpoint
            run.session_deadline = run.allocation.session_deadline
            run.cleanup_deadline = run.allocation.session_deadline
            run.release_margin_seconds = run.allocation.release_margin_seconds
            run.baseline_endpoints = run.allocation.baseline_endpoints
            run.allocated_by_us = True
            if run.allocation.session_deadline is not None:
                run.deadline = max(
                    0.0, run.allocation.session_deadline - run.allocation.release_margin_seconds
                )
            yield run
        except BaseException as exc:
            # Before yielding, the caller has no ManagedRun to inspect. Surface the endpoint
            # discovered during reconciliation so the CU reservation is not silently lost —
            # unless a verified release receipt already proves the endpoint is gone.
            receipt = getattr(exc, "colab_release_receipt", None)
            receipt_released = isinstance(receipt, dict) and receipt.get("released") is True
            if (
                run.allocation is None
                and run.endpoint
                and getattr(exc, "unresolved_endpoint", None) is None
                and getattr(exc, "foreign_endpoint", None) is None
                and not receipt_released
            ):
                with contextlib.suppress(AttributeError):
                    exc.unresolved_endpoint = run.endpoint  # type: ignore[attr-defined]
            raise
        finally:
            # A second SIGINT/SIGTERM must not abort the release of a billable VM.
            _shield_signals()
            try:
                if run.allocation is not None:
                    try:
                        run.released = self.stop_session(
                            session,
                            verify_released=True,
                            expected_endpoint=run.endpoint,
                            baseline_active=run.baseline_active,
                            baseline_endpoints=run.baseline_endpoints,
                            deadline=run.session_deadline,
                            allow_protect_failure=True,
                            allow_pruned_local_match=True,
                        )
                    except ColabReleaseError as exc:
                        run.unresolved_endpoint = exc.unresolved_endpoint or run.endpoint
                        raise
                    # `stop_session` already fetched a post-release usage snapshot while
                    # verifying the endpoint is gone. Reuse it: a fresh query against the
                    # now-expired session deadline would fail and wrongly mark a released
                    # reservation unresolved.
                    after = self.last_verified_usage
                    if after is None:
                        try:
                            after = self.usage(
                                deadline=run.session_deadline,
                                allow_protect_failure=True,
                            )
                        except ColabError:
                            # Without a final balance the spend is unknowable; the caller must
                            # settle this reservation as unresolved (conservative charge).
                            run.unresolved_endpoint = run.unresolved_endpoint or run.endpoint
                            raise
                    run.balance_after = after.balance_cu
                    run.cu_spent = max(0.0, run.allocation.balance_before - after.balance_cu)
            finally:
                self._scrub_colab_cli_history(session)
                _restore_signal_handlers(previous)

    # -- file transfer -------------------------------------------------------
    def _remote_python(
        self,
        session: str,
        body: str,
        args: Mapping[str, Any],
        *,
        deadline: float | None = None,
        idle_timeout: float = 45.0,
        wall_timeout: float | None = None,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        """Run an idempotent remote helper script over ``colab exec``.

        ``colab exec --timeout`` bounds the CLI's iopub idle wait. The subprocess wall
        timeout defaults to ``idle_timeout + 30`` seconds. Bulk helpers that emit progress
        can request a longer wall timeout within the managed session deadline.
        An attempt that timed out without emitting
        ``RESULT_MARKER`` is retried (3 s apart, bounded by ``deadline``) because every
        helper script is idempotent. A non-zero exit whose output carries a transient
        proxy/socket failure (:data:`_TRANSIENT_NET_RE`, e.g. ``SSLEOFError``) is retried
        the same way; authentication errors never are.
        """
        source = _REMOTE_PRELUDE % json.dumps(dict(args), sort_keys=True) + body
        idle_seconds = int(max(1, round(idle_timeout)))
        command_timeout = idle_timeout + 30.0 if wall_timeout is None else wall_timeout
        attempts = max(1, int(max_attempts))

        def parse(output: str) -> dict[str, Any] | None:
            found = None
            for line in output.splitlines():
                if line.startswith(RESULT_MARKER + " "):
                    with contextlib.suppress(json.JSONDecodeError):
                        found = json.loads(line[len(RESULT_MARKER) + 1 :])
            return found if isinstance(found, dict) else None

        result: CommandResult | None = None
        timed_out_error: subprocess.TimeoutExpired | None = None
        with tempfile.TemporaryDirectory(prefix="ddsp-colab-") as tmp:
            script = Path(tmp) / "helper.py"
            script.write_text(source, encoding="utf-8")
            argv = ["exec", "-s", session, "-f", str(script), "--timeout", str(idle_seconds)]
            for attempt in range(attempts):
                if attempt:
                    remaining = None if deadline is None else max(0.0, deadline - self._clock())
                    if remaining is not None and remaining <= 0:
                        break
                    pause = 3.0 if remaining is None else min(3.0, remaining)
                    if pause > 0:
                        self._sleep(pause)
                try:
                    result = self._run(
                        argv,
                        timeout=command_timeout,
                        check=False,
                        deadline=deadline,
                        allow_timeout=True,
                    )
                except subprocess.TimeoutExpired as exc:
                    timed_out_error = exc
                    result = None
                    continue
                if parse(result.output) is not None:
                    break
                lowered = result.output.lower()
                timed_out = "timeout waiting for" in lowered or "timed out" in lowered
                transient = (
                    result.returncode != 0
                    and not is_auth_error(result.output)
                    and _TRANSIENT_NET_RE.search(result.output) is not None
                )
                if not timed_out and not transient:
                    break
                if attempt + 1 >= attempts:
                    break
                result = None
        if result is None:
            if timed_out_error is not None:
                raise ColabTransferError(
                    f"colab exec subprocess timed out after {timed_out_error.timeout:g}s"
                ) from timed_out_error
            raise ColabTransferError("colab exec retries ended without a helper result")
        payload = parse(result.output)
        if result.returncode != 0 or payload is None or payload.get("ok") is not True:
            detail = payload.get("error") if payload is not None else result.tail(500)
            raise ColabTransferError(f"remote helper failed: {redact(str(detail))}")
        return payload

    def warmup_kernel(
        self,
        session: str,
        *,
        deadline: float | None = None,
        attempts: int = 4,
        idle_timeout: float = 20.0,
    ) -> None:
        """Boot a brand-new Colab VM's Jupyter kernel before the first real helper.

        A fresh L4 starts its kernel in ``execution_state: starting``; the first
        ``execute()`` can lose its iopub message after the WebSocket attaches. This tiny
        idempotent call retries under a short idle timeout so the kernel finishes booting
        and persists ``kernel_id``/``session_id`` in the CLI's sessions file instead of
        hanging the first upload for minutes.
        """
        validate_session_name(session)
        self._remote_python(
            session,
            '_emit({"ok": True, "ready": True})\n',
            {},
            deadline=deadline,
            idle_timeout=idle_timeout,
            max_attempts=attempts,
        )

    def _new_stage_name(self) -> str:
        return f".ddsp_xfer_{secrets.token_hex(8)}"

    def _checked_stage(self, stage: Any) -> str:
        checked = validate_remote_path(str(stage))
        if not _STAGE_NAME_RE.fullmatch(PurePosixPath(checked).name):
            raise ColabTransferError("remote helper returned an unexpected staging directory")
        return checked

    def _cleanup_deadline(self, deadline: float | None) -> float:
        """Bound one cleanup phase; never let it inherit an independent 900 s timeout."""
        cap = self._clock() + CLEANUP_MARGIN_SECONDS
        return cap if deadline is None else min(deadline, cap)

    def _staging_cleanup_deadline(self, cleanup_deadline: float | None) -> float:
        """Give remote staging cleanup a fresh bounded window after a transfer.

        Chunk/zip staging must still be removed when the transfer consumed its entire work
        deadline, so the window is *not* derived from the expired transfer deadline. A
        caller-supplied cap (the start of the release reserve) still wins, ensuring cleanup
        never pushes the verified endpoint release out of its window.
        """
        window = self._clock() + 10.0
        return window if cleanup_deadline is None else min(window, cleanup_deadline)

    def _upload_part(
        self, session: str, local_part: Path, remote_part: str, *, deadline: float | None
    ) -> None:
        """Upload one chunk, retrying transient TLS/socket failures (same remote path)."""

        def send() -> None:
            self._run(
                ["upload", "-s", session, str(local_part), remote_part],
                timeout=1800.0,
                deadline=deadline,
            )

        self._retry_transient_network(send, deadline=deadline)

    def upload_file(
        self,
        session: str,
        local_path: str | os.PathLike[str],
        remote_path: str,
        *,
        deadline: float | None = None,
        cleanup_deadline: float | None = None,
    ) -> dict[str, Any]:
        """Upload in ``chunk_size_mb`` parts, then verify + atomically reassemble on the VM."""
        validate_session_name(session)
        target = validate_remote_path(remote_path)
        source = Path(local_path)
        if source.is_symlink() or not source.is_file():
            raise ColabTransferError("upload source must be a regular file")
        size = source.stat().st_size
        total_sha = sha256_file(source)
        count = max(1, math.ceil(size / self._chunk_bytes))
        stage_name = self._new_stage_name()
        stage: str | None = None
        parts: list[dict[str, Any]] = []
        try:
            prepared = self._remote_python(
                session,
                _PREPARE_UPLOAD,
                {"target": target, "stage_name": stage_name},
                deadline=deadline,
                idle_timeout=30.0,
            )
            stage = self._checked_stage(prepared.get("stage"))
            with tempfile.TemporaryDirectory(prefix="ddsp-colab-up-") as tmp, source.open("rb") as reader:
                for index in range(count):
                    block = reader.read(self._chunk_bytes)
                    local_part = Path(tmp) / f"part{index:05d}"
                    local_part.write_bytes(block)
                    remote_part = f"{stage}/part{index:05d}"
                    self._upload_part(session, local_part, remote_part, deadline=deadline)
                    parts.append(
                        {
                            "name": f"part{index:05d}",
                            "size": len(block),
                            "sha256": sha256_file(local_part),
                        }
                    )
                    local_part.unlink()
                if reader.read(1):
                    raise ColabTransferError("upload source grew while uploading")
            if sha256_file(source) != total_sha:
                raise ColabTransferError("upload source changed while uploading")
            result = self._remote_python(
                session,
                _FINALIZE_UPLOAD,
                {
                    "target": target,
                    "stage": stage,
                    "parts": parts,
                    "sha256": total_sha,
                    "size": size,
                },
                deadline=deadline,
                idle_timeout=60.0,
            )
        finally:
            if stage is not None:
                with contextlib.suppress(ColabError):
                    self._remote_python(
                        session,
                        _CLEANUP_PARTS,
                        {"stage": stage},
                        deadline=(
                            cleanup_deadline
                            if cleanup_deadline is not None
                            else self._cleanup_deadline(deadline)
                        ),
                        idle_timeout=30.0,
                    )
        if result.get("sha256") != total_sha or result.get("size") != size:
            raise ColabTransferError("remote file does not match the uploaded SHA-256/size")
        return {"remote_path": target, "sha256": total_sha, "size": size, "parts": count}

    def _download_raw(
        self,
        session: str,
        remote_path: str,
        local_path: Path,
        *,
        deadline: float | None = None,
    ) -> None:
        target = validate_remote_path(remote_path)

        def fetch() -> None:
            # A failed attempt may leave a partial file; never let it impersonate a complete one.
            local_path.unlink(missing_ok=True)
            self._run(
                ["download", "-s", session, target, str(local_path)],
                timeout=1800.0,
                deadline=deadline,
            )

        self._retry_transient_network(fetch, deadline=deadline)
        if local_path.is_symlink() or not local_path.is_file():
            raise ColabTransferError("colab download produced no regular file")

    def download_file(
        self,
        session: str,
        remote_path: str,
        local_path: str | os.PathLike[str],
        *,
        deadline: float | None = None,
        cleanup_deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Download (chunked when large) with per-part + total SHA-256 checks; atomic replace."""
        validate_session_name(session)
        if max_bytes is not None and int(max_bytes) <= 0:
            raise ColabTransferError("download size budget must be positive")
        target = validate_remote_path(remote_path)
        dest = Path(local_path)
        ensure_directory_not_symlink(dest.parent)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Derive the chunk staging directory before calling the remote helper: if the exec
        # response is lost after the directory was created, the finally block can still
        # remove it. The helper only creates it for files larger than one chunk.
        chunk_stage_name = self._new_stage_name()
        chunk_stage: str | None = validate_remote_path(f"{REMOTE_ROOT}{chunk_stage_name}")
        manifest: dict[str, Any] = {}
        parts: list[Any] = []
        try:
            manifest = self._remote_python(
                session,
                _PREPARE_DOWNLOAD,
                {"target": target, "chunk": self._chunk_bytes, "stage_name": chunk_stage_name},
                deadline=deadline,
                idle_timeout=60.0,
                wall_timeout=self._timeout,
            )
            listed = manifest.get("parts")
            if not isinstance(listed, list) or not listed:
                raise ColabTransferError("remote download manifest lists no parts")
            parts = listed
            if manifest.get("stage") is not None:
                returned_stage = self._checked_stage(manifest["stage"])
                if returned_stage != chunk_stage:
                    raise ColabTransferError(
                        "remote download helper returned an unexpected staging directory"
                    )
            else:
                chunk_stage = None  # a single-part download uses no staging directory
            manifest_size = manifest.get("size")
            if not isinstance(manifest_size, int) or isinstance(manifest_size, bool) or manifest_size < 0:
                raise ColabTransferError("remote download manifest has an invalid size")
            if max_bytes is not None and manifest_size > int(max_bytes):
                raise ColabTransferError("remote download exceeds the size budget before any part is fetched")
            declared_total = 0
            for part in parts:
                if not isinstance(part, dict):
                    raise ColabTransferError("remote download manifest contains a non-object part")
                part_size = part.get("size")
                if not isinstance(part_size, int) or isinstance(part_size, bool) or part_size < 0:
                    raise ColabTransferError("remote download manifest has an invalid part size")
                declared_total += part_size
                if max_bytes is not None and declared_total > int(max_bytes):
                    raise ColabTransferError(
                        "remote download parts exceed the size budget before any part is fetched"
                    )
                path = str(part.get("path", ""))
                if chunk_stage is not None:
                    if not re.fullmatch(re.escape(chunk_stage) + r"/part\d{5}", path):
                        raise ColabTransferError("remote download manifest names an unexpected part path")
                elif path != target:
                    raise ColabTransferError("remote download manifest names an unexpected part path")
            with tempfile.TemporaryDirectory(prefix="ddsp-colab-down-", dir=dest.parent) as tmp:
                assembled = Path(tmp) / "assembled"
                with assembled.open("xb") as out:
                    for index, part in enumerate(parts):
                        local_part = Path(tmp) / f"part{index:05d}"
                        self._download_raw(session, part["path"], local_part, deadline=deadline)
                        if (
                            local_part.stat().st_size != part["size"]
                            or sha256_file(local_part) != part["sha256"]
                        ):
                            raise ColabTransferError(
                                f"downloaded part {index} failed SHA-256/size verification"
                            )
                        with local_part.open("rb") as src:
                            shutil.copyfileobj(src, out, length=MIB)
                        local_part.unlink()
                    out.flush()
                    os.fsync(out.fileno())
                if (
                    assembled.stat().st_size != manifest["size"]
                    or sha256_file(assembled) != manifest["sha256"]
                ):
                    raise ColabTransferError("reassembled download failed whole-file SHA-256 verification")
                assembled.replace(dest)
        finally:
            if chunk_stage is not None:
                with contextlib.suppress(ColabError):
                    self._remote_python(
                        session,
                        _CLEANUP_PARTS,
                        {"stage": chunk_stage},
                        deadline=self._staging_cleanup_deadline(cleanup_deadline),
                        idle_timeout=30.0,
                    )
        return {
            "local_path": str(dest),
            "sha256": manifest["sha256"],
            "size": manifest["size"],
            "parts": len(parts),
        }

    def download_tree(
        self,
        session: str,
        remote_dir: str,
        local_dir: str | os.PathLike[str],
        *,
        deadline: float | None = None,
        cleanup_deadline: float | None = None,
        max_bytes: int = 20 << 30,
        max_files: int = 20_000,
    ) -> dict[str, Any]:
        """Download and safely extract a whole remote output directory.

        The VM zips the tree under one ASCII-only name inside a private staging directory
        (output files may carry non-ASCII song names), storing PyTorch checkpoints without
        recompressing them and rejecting oversized members before writing them. The archive
        is checked against the byte cap before download, then extracted into a private
        local staging directory that is moved into place atomically. Callers still verify
        every extracted file against the run manifest; this method only guarantees the transfer.
        """
        validate_session_name(session)
        root = validate_remote_path(remote_dir)
        if int(max_bytes) <= 0 or int(max_files) <= 0:
            raise ColabTransferError("download budgets must be positive")
        dest = Path(local_dir)
        _reject_symlink_ancestors(dest)
        parent = dest.parent
        ensure_directory_not_symlink(parent, create=True, what="download directory parent")
        if (dest.exists() or dest.is_symlink()) and (
            dest.is_symlink() or not dest.is_dir() or any(dest.iterdir())
        ):
            raise ColabTransferError("download directory must be empty")
        stage_name = self._new_stage_name()
        # The remote helper creates exactly ``/content/<stage_name>``. Derive the path
        # locally before calling it: if the exec response is lost/times out after the
        # directory was created, the finally block can still remove it.
        stage: str | None = validate_remote_path(f"{REMOTE_ROOT}{stage_name}")
        members: dict[str, str] = {}
        payload: dict[str, Any] = {}
        try:
            payload = self._remote_python(
                session,
                _ARCHIVE_TREE,
                {
                    "target": root,
                    "stage_name": stage_name,
                    "max_bytes": int(max_bytes),
                    "max_files": int(max_files),
                },
                deadline=deadline,
                idle_timeout=60.0,
                wall_timeout=self._timeout,
            )
            returned_stage = self._checked_stage(payload.get("stage"))
            if returned_stage != stage:
                raise ColabTransferError("remote archive helper returned an unexpected staging directory")
            archive_remote = f"{stage}/tree.zip"
            expected_sha = str(payload.get("sha256") or "")
            expected_size = payload.get("size")
            expected_files = payload.get("files")
            if not is_sha256_hex(expected_sha) or not isinstance(expected_size, int):
                raise ColabTransferError("remote archive manifest is invalid")
            if expected_size > int(max_bytes):
                raise ColabTransferError("remote archive exceeds the download size budget")
            if not isinstance(expected_files, int) or expected_files > int(max_files):
                raise ColabTransferError("remote archive exceeds the file-count budget")
            with tempfile.TemporaryDirectory(prefix="ddsp-colab-tree-", dir=parent) as tmp:
                staging = Path(tmp)
                archive_local = staging / "tree.zip"
                if expected_size <= self._chunk_bytes:
                    # A small archive (smoke/manifest/report outputs) needs no chunk staging;
                    # download it directly and let the existing whole-file SHA-256/size check
                    # below cover it, saving one extra iopub roundtrip on a flaky WebSocket.
                    self._download_raw(session, archive_remote, archive_local, deadline=deadline)
                else:
                    self.download_file(
                        session,
                        archive_remote,
                        archive_local,
                        deadline=deadline,
                        cleanup_deadline=cleanup_deadline,
                        max_bytes=int(max_bytes),
                    )
                if (
                    archive_local.stat().st_size != expected_size
                    or sha256_file(archive_local) != expected_sha
                ):
                    raise ColabTransferError("downloaded output archive failed SHA-256 verification")
                with zipfile.ZipFile(archive_local) as zf:
                    names = [info.filename for info in zf.infolist() if not info.is_dir()]
                if not names:
                    raise ColabTransferError("remote output archive contains no files")
                if len(names) > int(max_files):
                    raise ColabTransferError("remote output archive exceeds the file-count budget")
                for member in names:
                    relative = validate_relative_posix_path(
                        member, what="downloaded output member"
                    ).as_posix()
                    if relative in members.values():
                        raise ColabTransferError("remote output archive has duplicate members")
                    members[member] = relative
                extract_dir = staging / "extract"
                extract_dir.mkdir()
                try:
                    safe_extract_zip(
                        archive_local,
                        extract_dir,
                        members,
                        max_total_bytes=int(max_bytes),
                    )
                except SecurityPolicyError as exc:
                    raise ColabTransferError(f"remote output archive is unsafe: {exc}") from exc
                # Publish atomically only after every member verified.
                if dest.exists() or dest.is_symlink():
                    if dest.is_symlink() or not dest.is_dir() or any(dest.iterdir()):
                        raise ColabTransferError("download directory changed during extraction")
                    dest.rmdir()
                extract_dir.replace(dest)
        finally:
            if stage is not None:
                with contextlib.suppress(ColabError):
                    self._remote_python(
                        session,
                        _CLEANUP_PARTS,
                        {"stage": stage},
                        deadline=self._staging_cleanup_deadline(cleanup_deadline),
                        idle_timeout=30.0,
                    )
        return {
            "local_path": str(dest),
            "sha256": payload["sha256"],
            "size": payload["size"],
            "files": len(members),
        }

    # -- execution -----------------------------------------------------------
    def exec_script(
        self,
        session: str,
        script_path: str | os.PathLike[str],
        *,
        idle_timeout_seconds: int,
        log_path: str | os.PathLike[str],
        result_remote_path: str,
        wall_timeout_seconds: float | None = None,
        expected_code_sha256: str | None = None,
        require_manifest: bool = True,
        run_manifest_remote_path: str | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        """Run ``script_path`` remotely, stream redacted output, and require an ``ok: true`` receipt.

        colab-cli 0.8.0 exits 0 even when the remote Python raises, so the exit code alone is
        never trusted: the script must write ``result_remote_path`` containing ``ok: true`` and
        the per-call nonce passed as ``$DDSP_EXEC_NONCE`` (a stale receipt cannot pass). When
        ``require_manifest`` is true the receipt must also carry a 64-hex ``run_manifest_sha256``
        equal to the SHA-256 of the downloaded ``run_manifest.json``. ``expected_code_sha256``
        pins the exact script bytes right before they are executed.
        """
        validate_session_name(session)
        receipt_path = validate_remote_path(result_remote_path)
        script = Path(script_path)
        if not script.is_file():
            raise ColabExecError("exec script does not exist")
        if expected_code_sha256 is not None:
            if not is_sha256_hex(expected_code_sha256):
                raise ColabExecError("expected_code_sha256 must be a 64-character sha256 hex digest")
            actual = sha256_file(script)
            if actual != expected_code_sha256:
                raise ColabExecError(
                    "exec script SHA-256 does not match expected_code_sha256 (script was modified)"
                )
        if idle_timeout_seconds != 0 and idle_timeout_seconds < 60:
            raise ColabExecError("idle_timeout_seconds must be 0 or >= 60")
        wall_timeout = wall_timeout_seconds
        if deadline is not None:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise ColabExecError("session wall-clock deadline expired before exec")
            wall_timeout = remaining if wall_timeout is None else min(wall_timeout, remaining)
        nonce = secrets.token_hex(16)
        argv = self._argv(
            [
                "exec",
                "-s",
                session,
                "-f",
                str(script),
                "--timeout",
                str(int(idle_timeout_seconds)),
                "--env",
                f"{NONCE_ENV}={nonce}",
            ]
        )
        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as log:

            def on_line(line: str) -> None:
                clean = redact(line, environ=self._environ)
                print(clean, file=self._console, flush=True)
                log.write(clean + "\n")
                log.flush()

            try:
                # The streaming runner bypasses ``_run``; revalidate immediately before
                # spawning it so a sessions file/parent swapped for a symlink is rejected.
                self._validate_sessions_file()
                self._prepare_sessions_dir()
                code = self._stream_runner(argv, self._environ, on_line, wall_timeout)
            except OSError as exc:
                raise ColabExecError(f"failed to run colab exec: {type(exc).__name__}") from None
            finally:
                self._protect_sessions_file()
        receipt = self._fetch_receipt(session, receipt_path, deadline=deadline)
        if receipt is None:
            raise ColabExecError(
                f"remote script left no {PurePosixPath(receipt_path).name} receipt (exit {code})"
            )
        if receipt.get("nonce") != nonce:
            raise ColabExecError("exec receipt nonce mismatch (stale receipt from an earlier run)")
        if receipt.get("ok") is not True:
            detail = redact(f"{receipt.get('error')}\n{receipt.get('traceback_tail') or ''}".strip())
            raise ColabExecError(f"remote script failed: {detail}")
        if require_manifest:
            claimed = receipt.get("run_manifest_sha256")
            if not is_sha256_hex(claimed):
                raise ColabExecError("exec receipt has no valid run_manifest_sha256")
            manifest_path = (
                validate_remote_path(run_manifest_remote_path)
                if run_manifest_remote_path is not None
                else str(PurePosixPath(receipt_path).parent / "run_manifest.json")
            )
            try:
                with tempfile.TemporaryDirectory(prefix="ddsp-colab-manifest-") as tmp:
                    local = Path(tmp) / "run_manifest.json"
                    self._download_raw(session, manifest_path, local, deadline=deadline)
                    actual = sha256_file(local)
            except (ColabError, SecurityPolicyError, OSError) as exc:
                raise ColabExecError(f"could not download run_manifest.json: {exc}") from None
            if actual != claimed:
                raise ColabExecError(
                    "downloaded run_manifest.json does not match the receipt run_manifest_sha256"
                )
        if code != 0:
            raise ColabExecError(f"colab exec exited {code} despite an ok receipt")
        return receipt

    def _fetch_receipt(
        self, session: str, remote_path: str, *, deadline: float | None = None
    ) -> dict[str, Any] | None:
        with tempfile.TemporaryDirectory(prefix="ddsp-colab-receipt-") as tmp:
            local = Path(tmp) / "receipt.json"
            try:
                self._download_raw(session, remote_path, local, deadline=deadline)
                payload = load_json_strict(local, max_bytes=1 << 20)
            except (ColabError, SecurityPolicyError, OSError, ValueError):
                return None
        return payload if isinstance(payload, dict) else None

    def export_logs(
        self,
        session: str,
        local_path: str | os.PathLike[str],
        *,
        deadline: float | None = None,
    ) -> Path:
        """``colab log -s <session> -o <file>``; the exported history is redacted before saving."""
        validate_session_name(session)
        dest = Path(local_path)
        if dest.suffix not in {".txt", ".md", ".jsonl", ".ipynb"}:
            raise ColabError("log export path must end in .txt, .md, .jsonl or .ipynb")
        try:
            with tempfile.TemporaryDirectory(prefix="ddsp-colab-log-") as tmp:
                raw = Path(tmp) / f"log{dest.suffix}"
                self._run(["log", "-s", session, "-o", str(raw)], deadline=deadline)
                text = raw.read_text(encoding="utf-8", errors="replace") if raw.is_file() else ""
            dest.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(dest, redact(text, environ=self._environ))
            dest.chmod(0o600)
            return dest
        finally:
            # The CLI's own history file is raw/unredacted; never keep it.
            self._scrub_colab_cli_history(session)


def _raise_interrupt(signum: int, _frame: Any) -> None:
    raise ColabInterrupted(f"received signal {signum}; releasing the Colab session")


def _install_signal_handlers() -> dict[int, Any]:
    if threading.current_thread() is not threading.main_thread():
        return {}
    previous: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.getsignal(sig)
        signal.signal(sig, _raise_interrupt)
    return previous


def _shield_signals() -> None:
    """Ignore further SIGINT/SIGTERM while the billable VM is being released."""
    if threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError, OSError):
            signal.signal(sig, signal.SIG_IGN)


@contextlib.contextmanager
def _shield_allocation() -> Iterator[list[int]]:
    """Defer SIGINT/SIGTERM across ``colab new`` and its post-call reconciliation.

    Interrupting the client between a successful server-side allocation and the
    ``colab sessions`` reconciliation would leave a billable VM with no known endpoint.
    Signals are *recorded* rather than discarded: once reconciliation has captured the
    endpoint, callers stop that VM and re-raise ``KeyboardInterrupt`` before entering the
    billable stage body.
    """
    caught: list[int] = []
    previous = _install_signal_handlers()

    def defer(signum: int, _frame: Any) -> None:
        caught.append(signum)

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, defer)
    try:
        yield caught
    finally:
        _restore_signal_handlers(previous)


def _restore_signal_handlers(previous: Mapping[int, Any]) -> None:
    for sig, handler in previous.items():
        signal.signal(sig, handler)
