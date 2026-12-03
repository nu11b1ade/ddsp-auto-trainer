"""Atomic run-state registry and resume-chain bookkeeping.

The registry lives at ``runs/<project>/state.json`` and is the single source of
truth for which Kaggle datasets/kernels were pushed (with exact server-side
versions), which downloaded artifacts were SHA-256 verified, and which
checkpoint the next resume run must mount.

Hard invariant: the resume chain advances **only** after the checkpoint bytes
on disk match the kernel's output manifest (size + SHA-256). A successful
upload, a push, or a download alone never advances it. Every mutation is
written atomically (unique temp file in the same directory, fsync, ``os.replace``)
and secret-scanned before hitting disk.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import json
import os
import re
import stat
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .security import (
    IntegrityError,
    assert_no_secrets,
    atomic_write_text,
    ensure_directory_not_symlink,
    ensure_within,
    load_json_strict,
    sha256_file,
    validate_relative_posix_path,
    verify_sha256,
)

STATE_SCHEMA_VERSION = 1
STATE_FILENAME = "state.json"
STATE_LOCK_FILENAME = ".state.lock"
MAX_STATE_BYTES = 4 << 20
RESUME_CHECKPOINT_NAME = "resume_latest.pt"

#: Reservation states that still hold CU and must block new allocations until reconciled.
_OPEN_RESERVATION_STATES = frozenset({"pending", "unresolved"})

#: Thread-local registry of lock files already held by this thread, so nested
#: ``state_lock`` / ``RunState.transaction`` / reservation calls cannot self-deadlock.
_HELD_STATE_LOCKS = threading.local()

_KERNEL_ROLES = frozenset({"preprocess", "train", "infer", "smoke"})
_ARTIFACT_ROLES = frozenset({"pretrain", "data", "features", "resume", "checkpoint"})
_LOCAL_ARTIFACT_ROLES = frozenset({"pretrain", "data", "features"})
_SOURCE_BACKENDS = frozenset({"colab", "kaggle"})
_COLAB_SESSION_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,62}$")


class StateError(RuntimeError):
    """Base class for state-registry failures."""


class ResumeChainError(StateError):
    """The resume chain was about to advance on unverified or mismatched data."""


class ArtifactVerificationError(StateError):
    """A downloaded artifact does not match its manifest (size / SHA-256)."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _comparable_state(data: Mapping[str, Any]) -> dict[str, Any]:
    """Registry content for staleness checks (the ``updated_at`` wall clock is not data)."""
    view = copy.deepcopy(dict(data))
    view.pop("updated_at", None)
    return view


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _check_sha256(value: Any, *, what: str) -> str:
    if not _is_sha256(value):
        raise StateError(f"{what}: expected a lowercase hex SHA-256, got {value!r}")
    return value


def _check_int(value: Any, *, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise StateError(f"{what}: expected a non-negative integer, got {value!r}")
    return value


def _check_completed_steps(value: Any) -> int:
    return _check_int(value, what="completed_steps")


def _check_number(value: Any, *, what: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise StateError(f"{what}: expected a non-negative number, got {value!r}")
    return float(value)


def _check_backend(value: Any) -> str:
    if value not in _SOURCE_BACKENDS:
        raise StateError(f"source_backend must be one of {sorted(_SOURCE_BACKENDS)}, got {value!r}")
    return str(value)


@dataclass(frozen=True)
class ArtifactFile:
    """One verified file inside a kernel output directory."""

    path: str
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size_bytes": self.size_bytes}

    @classmethod
    def from_manifest_entry(cls, entry: Mapping[str, Any]) -> ArtifactFile:
        if not isinstance(entry, Mapping):
            raise StateError(f"manifest file entry must be a mapping, got {type(entry).__name__}")
        relative = validate_relative_posix_path(str(entry.get("path", "")), what="manifest file path")
        return cls(
            path=relative.as_posix(),
            sha256=_check_sha256(entry.get("sha256"), what=f"manifest sha256 for {relative.as_posix()}"),
            size_bytes=_check_int(entry.get("size_bytes"), what=f"manifest size for {relative.as_posix()}"),
        )


@dataclass(frozen=True)
class VerifiedOutput:
    """A kernel output tree that passed manifest + on-disk SHA-256 verification."""

    role: str
    kernel_ref: str
    kernel_version: int
    output_dir: str
    manifest_sha256: str
    files: tuple[ArtifactFile, ...]
    global_step: int | None = None
    kind: str = "train"
    #: ``kaggle`` (kernel output) or ``colab`` (downloaded managed-session output).
    source_backend: str = "kaggle"

    def file(self, relative_path: str) -> ArtifactFile:
        wanted = validate_relative_posix_path(relative_path, what="artifact path").as_posix()
        for entry in self.files:
            if entry.path == wanted:
                return entry
        raise StateError(f"{self.kernel_ref}/v{self.kernel_version}: output has no {wanted!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "kind": self.kind,
            "source_backend": self.source_backend,
            "kernel_ref": self.kernel_ref,
            "kernel_version": self.kernel_version,
            "output_dir": self.output_dir,
            "manifest_sha256": self.manifest_sha256,
            "global_step": self.global_step,
            "files": [entry.to_dict() for entry in self.files],
            "verified_at": _utc_now(),
        }


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> Path:
    """Secret-scan then atomically replace ``path`` with stable sorted JSON."""
    assert_no_secrets(data, context=path.name)
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ensure_directory_not_symlink(path.parent, create=True, what="state directory")
    atomic_write_text(path, text)
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        # Directory fsync is not supported on every platform (e.g. macOS EINVAL);
        # os.replace already gives atomic visibility, so durability is best-effort.
        pass
    return path


@contextlib.contextmanager
def state_lock(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Hold an exclusive advisory lock for one project's state registry.

    The lock file lives beside ``state.json`` as a private, non-symlink ``.state.lock``
    (``0600``). It serialises read-modify-write transactions across threads *and*
    processes, so two CLI invocations can never reserve the same run version or drop
    each other's ledger entries. The lock is re-entrant **within the same thread**, so a
    :meth:`RunState.transaction` may call reservation/settlement helpers that lock too;
    a different thread or process still blocks until the outermost holder releases.
    """
    registry = Path(path)
    directory = registry.parent
    ensure_directory_not_symlink(directory, create=True, what="state directory")
    lock_path = directory / STATE_LOCK_FILENAME
    key = str(lock_path.resolve())
    held = getattr(_HELD_STATE_LOCKS, "held", None)
    if held is None:
        held = {}
        _HELD_STATE_LOCKS.held = held
    if key in held:
        descriptor, depth = held[key]
        held[key] = (descriptor, depth + 1)
        try:
            yield lock_path
        finally:
            _descriptor, depth = held[key]
            if depth <= 1:
                held.pop(key, None)
            else:
                held[key] = (_descriptor, depth - 1)
        return
    if lock_path.is_symlink():
        raise StateError("state lock must not be a symlink")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise StateError(f"could not open the state lock: {type(exc).__name__}") from None
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise StateError("state lock must be a regular file")
        with contextlib.suppress(OSError):
            os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        held[key] = (descriptor, 1)
        yield lock_path
    finally:
        held.pop(key, None)
        with contextlib.suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def update_state_atomic(path: str | os.PathLike[str], mutator: Callable[[RunState], Any]) -> Any:
    """Run ``mutator`` on a freshly loaded registry under :func:`state_lock`.

    The registry is reloaded inside the lock, so the mutation always sees the latest
    on-disk ledger; the mutator's return value is passed through. Nested calls to
    :meth:`RunState.reserve_colab_run` / :meth:`RunState.settle_colab_run` that
    acquire the lock themselves are fine because the lock is re-entrant.
    """
    state = RunState.load(path)
    with state.transaction():
        return mutator(state)


class RunState:
    """Mutable in-memory view of one project's ``state.json`` (saved explicitly)."""

    def __init__(self, path: str | os.PathLike[str], data: dict[str, Any]) -> None:
        self._path = Path(path)
        self._data = data
        #: Snapshot of the on-disk view this object was loaded from. Every save verifies
        #: the registry has not changed underneath it, so a stale writer (for example a
        #: long-running Kaggle push) cannot erase a concurrently written Colab reservation.
        self._baseline: dict[str, Any] | None = copy.deepcopy(data)
        #: Non-zero while inside :meth:`transaction` (saves are deferred to one atomic write).
        self._transaction_depth = 0
        self._defer_saves = False

    # -- construction -----------------------------------------------------
    @classmethod
    def create(
        cls,
        path: str | os.PathLike[str],
        *,
        project: str,
        config_fingerprint: str,
        save: bool = True,
    ) -> RunState:
        if not isinstance(project, str) or not project.strip():
            raise StateError("project name must be a non-empty string")
        _check_sha256(config_fingerprint, what="config_fingerprint")
        now = _utc_now()
        state = cls(
            path,
            {
                "schema_version": STATE_SCHEMA_VERSION,
                "project": project,
                "config_fingerprint": config_fingerprint,
                "created_at": now,
                "updated_at": now,
                "kernels": {},
                "datasets": {},
                "outputs": {},
                "resume_chain": {},
                "milestones": [],
                "history": [],
                # Colab backend bookkeeping (absent in pre-Colab state files; created lazily).
                "colab_runs": {},
                "colab_cu_ledger": [],
                "local_artifacts": {},
            },
        )
        # A brand-new registry has no on-disk baseline to compare against yet.
        state._baseline = None
        if save:
            state.save()
        return state

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> RunState:
        target = Path(path)
        if target.is_symlink():
            raise StateError("state registry must not be a symlink")
        if not target.is_file():
            raise StateError(f"state registry not found: {target}")
        data = load_json_strict(target, max_bytes=MAX_STATE_BYTES)
        if not isinstance(data, dict):
            raise StateError("state registry must be a JSON object")
        if data.get("schema_version") != STATE_SCHEMA_VERSION:
            raise StateError(
                f"unsupported state schema_version {data.get('schema_version')!r} "
                f"(expected {STATE_SCHEMA_VERSION})"
            )
        for key in ("project", "config_fingerprint", "kernels", "datasets", "outputs", "resume_chain"):
            if key not in data:
                raise StateError(f"state registry is missing {key!r}")
        if not isinstance(data["kernels"], dict) or not isinstance(data["datasets"], dict):
            raise StateError("state registry kernel/dataset sections must be objects")
        if not isinstance(data["outputs"], dict) or not isinstance(data["resume_chain"], dict):
            raise StateError("state registry output/resume sections must be objects")
        return cls(target, data)

    # -- persistence ------------------------------------------------------
    @property
    def path(self) -> Path:
        return self._path

    @property
    def data(self) -> dict[str, Any]:
        return self._data

    def save(self) -> Path:
        self._data["updated_at"] = _utc_now()
        if self._defer_saves:
            # Inside a transaction the whole working copy is written exactly once, after the
            # mutator returns; intermediate saves would weaken the all-or-nothing publication.
            return self._path
        with state_lock(self._path):
            # A stale in-memory view must never overwrite a newer registry that already
            # contains, for example, a pending Colab CU reservation.
            if self._path.exists():
                disk = RunState.load(self._path)
                if self._baseline is None or _comparable_state(disk.data) != _comparable_state(
                    self._baseline
                ):
                    raise StateError(
                        "state registry changed on disk since it was loaded; refusing to "
                        "overwrite a newer reservation/output with a stale writer"
                    )
            elif self._baseline is not None:
                raise StateError("state registry disappeared after it was loaded; refusing to save")
            written = _atomic_write_json(self._path, self._data)
            self._baseline = copy.deepcopy(self._data)
            return written

    @contextlib.contextmanager
    def transaction(self) -> Iterator[RunState]:
        """Run several mutations as one all-or-nothing ``state.json`` update.

        The registry is reloaded under the advisory lock, a private in-memory copy is
        mutated, and the final copy is written atomically only if the body returns
        normally. If anything raises, the on-disk registry is untouched and this object
        restores its previous in-memory view. Nested reservation/settlement helpers work
        because :func:`state_lock` is re-entrant and :meth:`_locked_update` mutates the
        transaction copy in place instead of reloading from disk.
        """
        if self._transaction_depth:
            raise StateError("state transactions cannot be nested")
        with state_lock(self._path):
            fresh = RunState.load(self._path)
            self._data = copy.deepcopy(fresh._data)
            self._baseline = copy.deepcopy(fresh._data)
            self._transaction_depth = 1
            self._defer_saves = True
            try:
                yield self
            except BaseException:
                self._data = fresh._data
                self._baseline = copy.deepcopy(fresh._data)
                raise
            else:
                self._defer_saves = False
                self.save()
            finally:
                self._transaction_depth = 0
                self._defer_saves = False

    def history(self) -> list[dict[str, Any]]:
        events = self._data.setdefault("history", [])
        return events if isinstance(events, list) else []

    def _append_history(self, event: str, payload: Mapping[str, Any]) -> None:
        self.history().append({"event": event, "at": _utc_now(), **payload})

    def _locked_update(self, mutate: Callable[[], Any]) -> Any:
        """Reload the registry under the advisory lock, mutate, save, and return the result."""
        if self._transaction_depth:
            # The caller already holds the lock and is working on the transaction copy;
            # reloading from disk here would silently discard uncommitted changes.
            return mutate()
        with state_lock(self._path):
            fresh = RunState.load(self._path)
            self._data = fresh._data
            self._baseline = copy.deepcopy(fresh._data)
            return mutate()

    def _ledger(self) -> list[dict[str, Any]]:
        ledger = self._data.setdefault("colab_cu_ledger", [])
        if not isinstance(ledger, list):
            raise StateError("state registry colab_cu_ledger section must be a list")
        return ledger

    def _find_reservation(self, run_version: int) -> dict[str, Any]:
        version = _check_int(run_version, what="run_version")
        for entry in self._ledger():
            if not isinstance(entry, dict):
                raise StateError("colab CU ledger entries must be objects")
            if entry.get("run_version") == version:
                return entry
        raise StateError(f"no Colab reservation with run_version {version} exists")

    def _check_no_open_reservations(self) -> None:
        blocking = [
            entry
            for entry in self._ledger()
            if isinstance(entry, Mapping) and entry.get("status") in _OPEN_RESERVATION_STATES
        ]
        if blocking:
            versions = ", ".join(str(entry.get("run_version")) for entry in blocking)
            sessions = ", ".join(str(entry.get("session")) for entry in blocking)
            raise StateError(
                "unreconciled Colab reservation(s) still hold CU "
                f"(run_version {versions}; session {sessions}); reconcile them with "
                "`recover`/`stop-session` before allocating another GPU"
            )

    # -- Colab run reservations ------------------------------------------
    def reserve_colab_run(
        self,
        *,
        role: str,
        session: str,
        gpu_priority: Sequence[str],
        reserved_cu: float,
        balance_before: float,
        max_project_cu: float | None = None,
    ) -> int:
        """Persist a *pending* reservation before ``colab new`` and return its run version.

        This is the pre-allocation half of the two-phase Colab accounting protocol. It
        refuses to reserve while any earlier reservation is still ``pending`` or
        ``unresolved``: those runs may already be billing and must be reconciled first.
        The global monotonic version is allocated under :func:`state_lock`, so
        concurrent CLI invocations never share a version.
        """
        _check_kernel_role(role)
        if not isinstance(session, str) or not _COLAB_SESSION_RE.fullmatch(session):
            raise StateError(f"invalid Colab session name {session!r}")
        if isinstance(gpu_priority, str) or not gpu_priority:
            raise StateError("gpu_priority must be a non-empty sequence of accelerator names")
        gpus = [str(gpu) for gpu in gpu_priority]
        if any(not gpu.strip() for gpu in gpus):
            raise StateError("gpu_priority entries must be non-empty strings")
        reserved = _check_number(reserved_cu, what="reserved_cu")
        balance = _check_number(balance_before, what="balance_before")
        project_cap = None if max_project_cu is None else _check_number(max_project_cu, what="max_project_cu")

        def mutate() -> int:
            self._check_no_open_reservations()
            # Recompute under the lock: another process may have settled a run since this
            # command loaded its state. Never reserve against a stale spend number.
            fresh_spent = self.total_colab_cu_spent()
            if project_cap is not None and fresh_spent + reserved > project_cap + 1e-9:
                raise StateError(
                    f"CU budget exceeded: fresh project spend {fresh_spent:.2f} + reserved "
                    f"{reserved:.2f} > max_project_cu {project_cap:.2f}"
                )
            version = _check_int(self._data.get("colab_reservation_seq", 0), what="colab_reservation_seq") + 1
            self._data["colab_reservation_seq"] = version
            entry = {
                "run_version": version,
                "session": session,
                "role": role,
                "gpu_priority": gpus,
                "gpu": None,
                "status": "pending",
                "reserved_cu": reserved,
                "project_spent_before": fresh_spent,
                "owner_pid": os.getpid(),
                "balance_before": balance,
                "balance_after": None,
                "cu_spent": 0.0,
                "rate_per_hr": 0.0,
                "duration_sec": 0.0,
                "released": False,
                "ok": False,
                "endpoint": None,
                "reserved_at": _utc_now(),
                "updated_at": _utc_now(),
            }
            self._ledger().append(entry)
            self._append_history(
                "colab_run_reserved",
                {
                    "run_version": version,
                    "role": role,
                    "session": session,
                    "reserved_cu": reserved,
                },
            )
            self.save()
            return version

        return self._locked_update(mutate)

    def record_colab_endpoint(self, reservation_id: int, endpoint: str) -> dict[str, Any]:
        """Persist the verified endpoint of an in-flight reservation.

        ``allocate_gpu`` may discover the VM through the normal ``colab new`` reply or
        through reconciliation; recording it under the state lock lets ``recover`` stop
        *that* endpoint later without ever falling back to a name-only stop.
        """
        version = _check_int(reservation_id, what="reservation_id")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise StateError("endpoint must be a non-empty string")
        if endpoint.strip().startswith("<"):
            raise StateError("endpoint must be a real owned endpoint; sentinel labels cannot be recorded")

        def mutate() -> dict[str, Any]:
            entry = self._find_reservation(version)
            if entry.get("status") not in _OPEN_RESERVATION_STATES:
                raise StateError(f"Colab reservation {version} is already {entry.get('status')!r}")
            existing = entry.get("endpoint")
            if existing is not None and existing != endpoint:
                raise StateError(
                    f"Colab reservation {version} already records a different endpoint; "
                    "refusing to overwrite the release identity"
                )
            entry["endpoint"] = endpoint
            entry["updated_at"] = _utc_now()
            self._append_history(
                "colab_endpoint_recorded",
                {"run_version": version, "endpoint": endpoint},
            )
            self.save()
            return dict(entry)

        return self._locked_update(mutate)

    def settle_colab_run(
        self,
        run_version: int,
        *,
        gpu: str,
        endpoint: str | None,
        duration_sec: float,
        balance_after: float | None,
        cu_spent: float,
        rate_per_hr: float,
        released: bool,
        ok: bool,
        unresolved_reason: str | None = None,
        foreign_endpoint: str | None = None,
    ) -> dict[str, Any]:
        """Settle a reservation after the VM is released (or prove that it is not).

        ``released is True`` together with a live ``balance_after`` is the only proof
        that stops billing: the recorded spend is then recomputed from the balance
        delta. Any failed release, missing final usage, or unnamed orphan leaves the
        entry ``unresolved`` and charges at least ``reserved_cu`` to the project.

        ``endpoint`` must be a real owned endpoint (or ``None``); sentinel labels such as
        ``<unidentified active assignment>`` belong in ``unresolved_reason``. A foreign
        endpoint is stored separately in ``foreign_endpoint`` so a 240-character reason
        truncation can never erase the diagnostic identity.
        """
        if not isinstance(released, bool) or not isinstance(ok, bool):
            raise StateError("released/ok must be booleans")
        if not isinstance(gpu, str) or not gpu.strip():
            raise StateError("gpu must be a non-empty string")
        if endpoint is not None:
            if not isinstance(endpoint, str) or not endpoint.strip():
                raise StateError("endpoint must be a non-empty string or null")
            if endpoint.strip().startswith("<"):
                raise StateError(
                    "endpoint must be a real owned endpoint; sentinel labels belong in unresolved_reason"
                )
        if unresolved_reason is not None and (
            not isinstance(unresolved_reason, str) or not unresolved_reason.strip()
        ):
            raise StateError("unresolved_reason must be a non-empty string or null")
        if foreign_endpoint is not None and (
            not isinstance(foreign_endpoint, str) or not foreign_endpoint.strip()
        ):
            raise StateError("foreign_endpoint must be a non-empty string or null")
        reported = _check_number(cu_spent, what="cu_spent")
        duration = _check_number(duration_sec, what="duration_sec")
        rate = _check_number(rate_per_hr, what="rate_per_hr")
        after = None if balance_after is None else _check_number(balance_after, what="balance_after")

        def mutate() -> dict[str, Any]:
            entry = self._find_reservation(run_version)
            if entry.get("status") not in _OPEN_RESERVATION_STATES:
                raise StateError(f"Colab reservation {run_version} is already {entry.get('status')!r}")
            balance_before = _check_number(entry.get("balance_before"), what="balance_before")
            reserved = _check_number(entry.get("reserved_cu"), what="reserved_cu")
            settlement_released = released
            if settlement_released and after is not None:
                status = "settled"
                spent = max(0.0, balance_before - after)
            else:
                status = "unresolved"
                spent = max(reported, reserved)
            # The release identity is immutable once discovered. A later settlement may
            # arrive with a different (or missing) endpoint — e.g. the managed session lost
            # track of it after capture — and must never overwrite the endpoint `recover`
            # depends on. Sentinel labels are diagnostics, not identities.
            existing = entry.get("endpoint")
            if not isinstance(existing, str) or not existing.strip() or existing.strip().startswith("<"):
                existing = None
            ledger_endpoint = existing if existing is not None else endpoint
            reason = unresolved_reason
            if settlement_released and existing is not None and endpoint is not None and endpoint != existing:
                # Release evidence for B must never clear the allocation gate for recorded A.
                # Treat it as unproven: keep A, charge conservatively and stay unresolved.
                settlement_released = False
                status = "unresolved"
                spent = max(reported, reserved)
                mismatch = (
                    f"release evidence endpoint {endpoint} conflicts with the recorded owned "
                    f"endpoint {existing}; refusing to settle"
                )
                reason = f"{reason} [{mismatch}]" if reason else mismatch
            entry.update(
                {
                    "gpu": gpu,
                    "endpoint": ledger_endpoint,
                    "duration_sec": round(duration, 3),
                    "balance_after": after,
                    "cu_spent": round(spent, 6),
                    "rate_per_hr": rate,
                    "released": settlement_released,
                    "ok": ok,
                    "status": status,
                    "unresolved_reason": reason,
                    "foreign_endpoint": foreign_endpoint,
                    "settled_at": _utc_now(),
                    "updated_at": _utc_now(),
                }
            )
            self._append_history(
                "colab_run_settled",
                {
                    "run_version": run_version,
                    "role": entry.get("role"),
                    "session": entry.get("session"),
                    "status": status,
                    "cu_spent": entry["cu_spent"],
                    "released": settlement_released,
                    "ok": ok,
                },
            )
            self.save()
            return dict(entry)

        return self._locked_update(mutate)

    def unresolved_colab_runs(self) -> list[dict[str, Any]]:
        """Reservations whose VM release could not be proven (they still block allocation)."""
        unresolved: list[dict[str, Any]] = []
        for entry in self._ledger():
            if not isinstance(entry, Mapping):
                raise StateError("colab CU ledger entries must be objects")
            if entry.get("status") == "unresolved":
                unresolved.append(dict(entry))
        return unresolved

    def colab_reservation(self, run_version: int) -> dict[str, Any]:
        """Return a copy of one reservation, including its locked project-spend snapshot."""
        return dict(self._find_reservation(run_version))

    def reconcile_colab_run(
        self,
        run_version: int,
        *,
        note: str,
        balance_after: float | None = None,
    ) -> dict[str, Any]:
        """Mark a pending/unresolved reservation reconciled after an operator verified stop.

        With a live ``balance_after`` the real spend is used; otherwise the conservative
        ``max(cu_spent, reserved_cu)`` is charged. The entry stops blocking new runs.
        """
        if not isinstance(note, str) or not note.strip():
            raise StateError("reconcile note must be a non-empty string")
        after = None if balance_after is None else _check_number(balance_after, what="balance_after")

        def mutate() -> dict[str, Any]:
            entry = self._find_reservation(run_version)
            if entry.get("status") not in _OPEN_RESERVATION_STATES:
                raise StateError(f"Colab reservation {run_version} is already {entry.get('status')!r}")
            balance_before = _check_number(entry.get("balance_before"), what="balance_before")
            reserved = _check_number(entry.get("reserved_cu"), what="reserved_cu")
            reported = _check_number(entry.get("cu_spent", 0.0), what="cu_spent")
            spent = max(0.0, balance_before - after) if after is not None else max(reported, reserved)
            entry.update(
                {
                    "status": "reconciled",
                    "released": True,
                    "balance_after": after,
                    "cu_spent": round(spent, 6),
                    "reconcile_note": note,
                    "reconciled_at": _utc_now(),
                    "updated_at": _utc_now(),
                }
            )
            self._append_history(
                "colab_run_reconciled",
                {
                    "run_version": run_version,
                    "role": entry.get("role"),
                    "session": entry.get("session"),
                    "cu_spent": entry["cu_spent"],
                },
            )
            self.save()
            return dict(entry)

        return self._locked_update(mutate)

    # -- dataset / kernel bookkeeping ------------------------------------
    def record_dataset(
        self,
        role: str,
        *,
        dataset_ref: str,
        version: int,
        is_private: bool,
        manifest_sha256: str | None = None,
    ) -> dict[str, Any]:
        if role not in _ARTIFACT_ROLES:
            raise StateError(f"unknown artifact role {role!r}")
        _validate_kaggle_ref(dataset_ref, kind="dataset")
        _check_int(version, what="dataset version")
        if is_private is not True:
            raise StateError("refusing to record a non-private dataset")
        if manifest_sha256 is not None:
            _check_sha256(manifest_sha256, what="dataset manifest_sha256")
        record = {
            "ref": dataset_ref,
            "version": version,
            "is_private": True,
            "recorded_at": _utc_now(),
        }
        if manifest_sha256 is not None:
            record["manifest_sha256"] = manifest_sha256

        def mutate() -> dict[str, Any]:
            self._data["datasets"][role] = record
            self._append_history("dataset_recorded", {"role": role, **record})
            self.save()
            return record

        return self._locked_update(mutate)

    def record_kernel_push(
        self,
        role: str,
        *,
        kernel_ref: str,
        kernel_version: int,
        dataset_versions: Mapping[str, int] | None = None,
        metadata_sha256: str | None = None,
    ) -> dict[str, Any]:
        _check_kernel_role(role)
        _validate_kaggle_ref(kernel_ref, kind="kernel")
        _check_int(kernel_version, what="kernel version")
        if kernel_version < 1:
            raise StateError("kernel version must be >= 1")
        if metadata_sha256 is not None:
            _check_sha256(metadata_sha256, what="metadata_sha256")
        record = {
            "role": role,
            "ref": kernel_ref,
            "version": kernel_version,
            "dataset_versions": {
                str(key): _check_int(value, what=f"dataset version {key}")
                for key, value in (dataset_versions or {}).items()
            },
            "metadata_sha256": metadata_sha256,
            "pushed_at": _utc_now(),
        }

        def mutate() -> dict[str, Any]:
            self._data["kernels"][role] = record
            self._append_history(
                "kernel_pushed", {"role": role, "ref": kernel_ref, "version": kernel_version}
            )
            self.save()
            return record

        return self._locked_update(mutate)

    # -- Colab backend bookkeeping ---------------------------------------
    def _colab_runs(self) -> dict[str, Any]:
        runs = self._data.setdefault("colab_runs", {})
        if not isinstance(runs, dict):
            raise StateError("state registry colab_runs section must be an object")
        return runs

    def next_colab_run_version(self, role: str) -> int:
        """Return and persist the next monotonic run version for one Colab stage role."""
        _check_kernel_role(role)

        def mutate() -> int:
            runs = self._colab_runs()
            record = runs.get(role)
            if record is None:
                previous = 0
            elif isinstance(record, dict):
                previous = _check_int(record.get("version", 0), what=f"colab run version for {role}")
            else:
                raise StateError(f"colab run record for {role!r} must be an object")
            version = previous + 1
            runs[role] = {
                "role": role,
                "version": version,
                "updated_at": _utc_now(),
            }
            self._append_history("colab_run_version", {"role": role, "version": version})
            self.save()
            return version

        return self._locked_update(mutate)

    def record_colab_cu_usage(
        self,
        *,
        session: str,
        role: str,
        gpu: str,
        duration_sec: float,
        balance_before: float,
        balance_after: float,
        cu_spent: float,
        rate_per_hr: float,
        released: bool,
        endpoint: str | None = None,
        ok: bool = True,
    ) -> dict[str, Any]:
        """Append one managed-session cost record; called even when the stage failed.

        Failed runs still consume CU, so they must count toward ``max_project_cu``. The
        ledger is persisted atomically before the caller handles the stage outcome.
        """
        _check_kernel_role(role)
        if not isinstance(session, str) or not _COLAB_SESSION_RE.fullmatch(session):
            raise StateError(f"invalid Colab session name {session!r}")
        if not isinstance(gpu, str) or not gpu.strip():
            raise StateError("gpu must be a non-empty string")
        if not isinstance(released, bool) or not isinstance(ok, bool):
            raise StateError("released/ok must be booleans")
        if endpoint is not None and (not isinstance(endpoint, str) or not endpoint.strip()):
            raise StateError("endpoint must be a non-empty string or null")

        def mutate() -> dict[str, Any]:
            entry = {
                "session": session,
                "role": role,
                "gpu": gpu,
                "duration_sec": round(_check_number(duration_sec, what="duration_sec"), 3),
                "balance_before": _check_number(balance_before, what="balance_before"),
                "balance_after": _check_number(balance_after, what="balance_after"),
                "cu_spent": _check_number(cu_spent, what="cu_spent"),
                "rate_per_hr": _check_number(rate_per_hr, what="rate_per_hr"),
                "released": released,
                "endpoint": endpoint,
                "ok": ok,
                "recorded_at": _utc_now(),
            }
            self._ledger().append(entry)
            self._append_history(
                "colab_cu_recorded",
                {
                    "session": session,
                    "role": role,
                    "gpu": gpu,
                    "cu_spent": entry["cu_spent"],
                    "released": released,
                    "ok": ok,
                },
            )
            self.save()
            return dict(entry)

        return self._locked_update(mutate)

    def total_colab_cu_spent(self) -> float:
        """Cumulative project CU spend, never undercounting failed or unreleased runs.

        Settled entries (and legacy records without a reservation status) count their
        recorded ``cu_spent``. Pending/unresolved reservations count
        ``max(cu_spent, reserved_cu)`` so a crashed or unprovable release still consumes
        the project budget until an operator reconciles it.
        """
        total = 0.0
        for entry in self._ledger():
            if not isinstance(entry, Mapping):
                raise StateError("colab CU ledger entries must be objects")
            spent = _check_number(entry.get("cu_spent", 0.0), what="ledger cu_spent")
            if entry.get("status") in _OPEN_RESERVATION_STATES:
                reserved = _check_number(entry.get("reserved_cu", 0.0), what="ledger reserved_cu")
                spent = max(spent, reserved)
            total += spent
        return round(total, 6)

    def record_local_artifact(
        self,
        role: str,
        *,
        staging_dir: str | os.PathLike[str],
        manifest_path: str | os.PathLike[str],
        manifest_sha256: str,
        files: Mapping[str, Mapping[str, Any]],
        content_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Register a hash-verified local staging tree for the Colab backend.

        Only ``pretrain``, ``data`` and ``features`` artefacts exist locally (Colab has no
        dataset versions). Every listed file is re-hashed from disk; a mismatch aborts
        before the record is written, so later stages never upload unverified bytes.
        """
        if role not in _LOCAL_ARTIFACT_ROLES:
            raise StateError(f"unknown local artifact role {role!r}")
        root = Path(staging_dir)
        if root.is_symlink() or not root.is_dir():
            raise StateError(f"local artifact staging directory is missing: {root}")
        root = root.resolve()
        _check_sha256(manifest_sha256, what="manifest_sha256")
        manifest = Path(manifest_path)
        if manifest.is_symlink() or not manifest.is_file():
            raise StateError(f"local artifact manifest is missing: {manifest}")
        manifest = manifest.resolve()
        try:
            manifest_relative = manifest.relative_to(root).as_posix()
        except ValueError:
            raise StateError("local artifact manifest must live inside its staging directory") from None
        validate_relative_posix_path(manifest_relative, what="local artifact manifest")
        try:
            verify_sha256(manifest, manifest_sha256)
        except IntegrityError as exc:
            raise StateError(f"local artifact manifest changed: {exc}") from exc
        if not isinstance(files, Mapping) or not files:
            raise StateError("local artifact must list at least one file")
        if content_sha256 is not None:
            _check_sha256(content_sha256, what="content_sha256")
        recorded: list[dict[str, Any]] = []
        for raw_name in sorted(files):
            relative = validate_relative_posix_path(str(raw_name), what="local artifact file").as_posix()
            entry = files[raw_name]
            if not isinstance(entry, Mapping):
                raise StateError(f"local artifact entry {relative!r} must be an object")
            digest = _check_sha256(entry.get("sha256"), what=f"local artifact sha256 for {relative}")
            size_value = entry.get("size_bytes", entry.get("size"))
            size = _check_int(size_value, what=f"local artifact size for {relative}")
            target = ensure_within(root, relative)
            if target.is_symlink() or not target.is_file():
                raise StateError(f"local artifact file is missing: {relative}")
            try:
                verify_sha256(target, digest, expected_size=size)
            except IntegrityError as exc:
                raise StateError(f"local artifact file {relative!r} changed: {exc}") from exc
            recorded.append({"path": relative, "sha256": digest, "size_bytes": size})
        artifacts = self._data.setdefault("local_artifacts", {})
        if not isinstance(artifacts, dict):
            raise StateError("state registry local_artifacts section must be an object")
        record = {
            "role": role,
            "staging_dir": str(root),
            "manifest_path": str(manifest),
            "manifest_sha256": manifest_sha256,
            "content_sha256": content_sha256,
            "files": recorded,
            "recorded_at": _utc_now(),
        }

        def mutate() -> dict[str, Any]:
            fresh_artifacts = self._data.setdefault("local_artifacts", {})
            if not isinstance(fresh_artifacts, dict):
                raise StateError("state registry local_artifacts section must be an object")
            fresh_artifacts[role] = record
            self._append_history(
                "local_artifact_recorded",
                {"role": role, "files": len(recorded), "content_sha256": content_sha256},
            )
            self.save()
            return record

        return self._locked_update(mutate)

    def local_artifact(self, role: str) -> dict[str, Any] | None:
        if role not in _LOCAL_ARTIFACT_ROLES:
            raise StateError(f"unknown local artifact role {role!r}")
        artifacts = self._data.get("local_artifacts", {})
        if not isinstance(artifacts, Mapping):
            raise StateError("state registry local_artifacts section must be an object")
        record = artifacts.get(role)
        return dict(record) if isinstance(record, Mapping) else None

    # -- output verification ---------------------------------------------
    def verify_outputs(
        self,
        *,
        role: str,
        kernel_ref: str,
        kernel_version: int,
        output_dir: str | os.PathLike[str],
        manifest_path: str | os.PathLike[str] | None = None,
        record: bool = True,
        strict_identity: bool = False,
    ) -> VerifiedOutput:
        """Verify a downloaded kernel output tree against its manifest.

        The manifest (``run_manifest.json`` by default) must contain a ``files``
        list of ``{path, sha256, size_bytes}`` entries. Every entry is resolved
        under ``output_dir`` (no traversal, no symlink escape) and re-hashed.
        Nothing is recorded in the registry until the whole tree verifies.

        With ``strict_identity=True`` (used for Colab managed-session downloads) the
        manifest must name the *exact* kernel ref/version and a ``kind`` equal to
        ``role``; legacy manifests without identity fields are rejected.
        """
        _check_kernel_role(role)
        if kernel_ref.startswith("colab/"):
            _validate_colab_ref(kernel_ref)
            source_backend = "colab"
        else:
            _validate_kaggle_ref(kernel_ref, kind="kernel")
            source_backend = "kaggle"
        _check_int(kernel_version, what="kernel version")
        root = Path(output_dir).resolve()
        if not root.is_dir():
            raise ArtifactVerificationError(f"output directory does not exist: {root}")
        manifest_file = ensure_within(root, "run_manifest.json" if manifest_path is None else manifest_path)
        manifest = load_json_strict(manifest_file, max_bytes=MAX_STATE_BYTES)
        if not isinstance(manifest, dict):
            raise ArtifactVerificationError("run manifest must be a JSON object")
        if manifest.get("schema_version") != 1:
            raise ArtifactVerificationError("run manifest schema_version must be 1")
        if manifest.get("kind") not in {"train", "preprocess", "infer", "smoke"}:
            raise ArtifactVerificationError(f"run manifest has invalid kind {manifest.get('kind')!r}")
        if strict_identity:
            if manifest.get("kernel_ref") != kernel_ref:
                raise ArtifactVerificationError(
                    "run manifest kernel_ref does not exactly match the managed session"
                )
            if manifest.get("kernel_version") != kernel_version:
                raise ArtifactVerificationError(
                    "run manifest kernel_version does not exactly match the managed run version"
                )
            if manifest.get("kind") != role:
                raise ArtifactVerificationError(
                    f"run manifest kind {manifest.get('kind')!r} does not match role {role!r}"
                )
        if manifest.get("kernel_ref") not in (None, kernel_ref):
            raise ArtifactVerificationError("run manifest kernel_ref does not match the pushed kernel")
        if manifest.get("kernel_version") not in (None, kernel_version):
            raise ArtifactVerificationError("run manifest kernel_version does not match the pushed version")
        entries = manifest.get("files")
        if not isinstance(entries, list) or not entries:
            raise ArtifactVerificationError("run manifest must list at least one file")
        files: list[ArtifactFile] = []
        seen: set[str] = set()
        for raw in entries:
            artifact = ArtifactFile.from_manifest_entry(raw)
            if artifact.path in seen:
                raise ArtifactVerificationError(f"duplicate manifest entry {artifact.path!r}")
            seen.add(artifact.path)
            target = ensure_within(root, artifact.path)
            if not target.is_file():
                raise ArtifactVerificationError(f"manifest file missing on disk: {artifact.path}")
            try:
                verify_sha256(target, artifact.sha256, expected_size=artifact.size_bytes)
            except IntegrityError as exc:
                raise ArtifactVerificationError(str(exc)) from exc
            files.append(artifact)
        global_step = manifest.get("global_step")
        if global_step is not None:
            _check_int(global_step, what="manifest global_step")
        verified = VerifiedOutput(
            role=role,
            kernel_ref=kernel_ref,
            kernel_version=kernel_version,
            output_dir=str(root),
            manifest_sha256=sha256_file(manifest_file),
            files=tuple(files),
            global_step=global_step,
            kind=str(manifest["kind"]),
            source_backend=source_backend,
        )
        # Verification succeeded; record it only now.
        if record:
            self.record_verified_output(verified)
        return verified

    def _resume_chain_entry(
        self,
        verified: VerifiedOutput,
        *,
        checkpoint_relpath: str = RESUME_CHECKPOINT_NAME,
        completed_steps: int | None = None,
    ) -> dict[str, Any]:
        """Re-hash the resume checkpoint and build the exact chain entry."""
        entry = verified.file(checkpoint_relpath)
        target = ensure_within(verified.output_dir, entry.path)
        try:
            verify_sha256(target, entry.sha256, expected_size=entry.size_bytes)
        except IntegrityError as exc:
            raise ResumeChainError(f"refusing to advance resume chain: {exc}") from exc
        step = verified.global_step
        if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
            raise ResumeChainError("refusing to advance resume chain: global_step must be > 0")
        local_path = str(target.resolve())
        chain = {
            "source_backend": "kaggle",
            "kernel_ref": verified.kernel_ref,
            "kernel_version": verified.kernel_version,
            "checkpoint_path": local_path,
            "local_resume_path": local_path,
            "checkpoint_relpath": entry.path,
            "checkpoint_sha256": entry.sha256,
            "resume_sha256": entry.sha256,
            "checkpoint_size_bytes": entry.size_bytes,
            "manifest_sha256": verified.manifest_sha256,
            "global_step": step,
            "advanced_at": _utc_now(),
        }
        if completed_steps is not None:
            chain["completed_steps"] = _check_completed_steps(completed_steps)
        manifest_path = Path(verified.output_dir) / "run_manifest.json"
        if manifest_path.is_file() and not manifest_path.is_symlink():
            chain["manifest_size_bytes"] = manifest_path.stat().st_size
        resume_dataset = self._data.get("datasets", {}).get("resume")
        if isinstance(resume_dataset, Mapping):
            chain["dataset_ref"] = resume_dataset.get("ref")
            chain["dataset_version"] = resume_dataset.get("version")
        return chain

    def record_verified_output(
        self,
        verified: VerifiedOutput,
        *,
        advance_resume: bool = False,
        record_active: bool = True,
        receipt_context: Mapping[str, Any] | None = None,
        completed_steps: int | None = None,
    ) -> bool:
        """Record a verified output after reloading the latest registry under the lock."""

        def mutate() -> bool:
            return self._record_verified_output_locked(
                verified,
                advance_resume=advance_resume,
                record_active=record_active,
                receipt_context=receipt_context,
                completed_steps=completed_steps,
            )

        return self._locked_update(mutate)

    def _record_verified_output_locked(
        self,
        verified: VerifiedOutput,
        *,
        advance_resume: bool = False,
        record_active: bool = True,
        receipt_context: Mapping[str, Any] | None = None,
        completed_steps: int | None = None,
    ) -> bool:
        """Record ``verified`` as the active output, refusing to regress a train pointer.

        With ``advance_resume``, the active output pointer and the resume chain are written
        together in one atomic ``state.json`` update, so a newly downloaded round can never be
        registered while leaving the resume pointer behind.

        Re-verifying a historical or equal-step ``pull --version`` must remain a read-only
        operation: ``record_active=False`` records the verification in history while leaving
        *both* ``outputs[role]`` and the resume chain untouched, so the two pointers can never
        diverge. An older training round is likewise never allowed to overwrite the pointers
        used by the next ``resume`` command. Returns whether the active pointer moved.

        ``receipt_context`` (smoke outputs only) binds the receipt to the backend, pretrain
        manifest SHA-256 and config fingerprint that produced it; ``verify-smoke`` rejects a
        receipt once any of those no longer matches the active project.
        """
        _check_kernel_role(verified.role)
        if completed_steps is not None:
            completed_steps = _check_completed_steps(completed_steps)
            if verified.role != "train":
                raise StateError("completed_steps is only valid for train outputs")
        if advance_resume and verified.role != "train":
            raise StateError("only a train output can advance the resume chain")
        if advance_resume and not record_active:
            raise StateError("advance_resume and record_active=False are mutually exclusive")
        bound: dict[str, Any] = {}
        if receipt_context is not None:
            if verified.role != "smoke":
                raise StateError("receipt_context is only valid for smoke outputs")
            unexpected = set(receipt_context) - {"backend", "pretrain_manifest_sha256", "config_fingerprint"}
            if unexpected:
                raise StateError(f"unknown smoke receipt context keys: {sorted(unexpected)}")
            backend = _check_backend(receipt_context.get("backend"))
            pretrain_sha = _check_sha256(
                receipt_context.get("pretrain_manifest_sha256"), what="receipt pretrain_manifest_sha256"
            )
            fingerprint = _check_sha256(
                receipt_context.get("config_fingerprint"), what="receipt config_fingerprint"
            )
            bound = {
                "backend": backend,
                "pretrain_manifest_sha256": pretrain_sha,
                "config_fingerprint": fingerprint,
            }
        existing = self._data["outputs"].get(verified.role)
        if verified.role == "train" and isinstance(existing, dict) and not advance_resume:
            previous_step = existing.get("global_step")
            new_step = verified.global_step
            historical = not record_active
            if (
                isinstance(previous_step, int)
                and not isinstance(previous_step, bool)
                and new_step is not None
                and new_step < previous_step
            ):
                historical = True
            if historical:
                self._append_history(
                    "historical_output_verified",
                    {
                        "role": verified.role,
                        "kernel_ref": verified.kernel_ref,
                        "kernel_version": verified.kernel_version,
                        "global_step": new_step,
                        "active_global_step": previous_step,
                        "files": len(verified.files),
                    },
                )
                self.save()
                return False
        if not record_active:
            raise StateError("record_active=False requires an existing active train output")
        chain = (
            self._resume_chain_entry(verified, completed_steps=completed_steps) if advance_resume else None
        )
        record = verified.to_dict()
        record.update(bound)
        if completed_steps is not None:
            record["completed_steps"] = completed_steps
        self._data["outputs"][verified.role] = record
        self._append_history(
            "outputs_verified",
            {
                "role": verified.role,
                "ref": verified.kernel_ref,
                "version": verified.kernel_version,
                "files": len(verified.files),
            },
        )
        if chain is not None:
            self._data["resume_chain"] = chain
            self._append_history(
                "resume_chain_advanced",
                {
                    "kernel_ref": verified.kernel_ref,
                    "kernel_version": verified.kernel_version,
                    "global_step": verified.global_step,
                    "checkpoint_sha256": chain["checkpoint_sha256"],
                },
            )
        self.save()
        return True

    def record_train_output(
        self,
        verified: VerifiedOutput,
        *,
        force_advance: bool = False,
        completed_steps: int | None = None,
        initialized_from: str | None = None,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Record a train output and move both pointers only if it is still newer *under the lock*.

        A stale Kaggle completion (step 30 arriving after step 45) must never roll the
        active output or resume chain back. The comparison and the pointer update happen
        in one locked reload so another writer's newer round cannot be overwritten. A
        resumed round must additionally prove that its pinned optimizer progress
        (``completed_steps``) strictly exceeds the currently recorded chain's — a mutable
        ``training_summary.json`` on disk is never trusted for that baseline.
        """
        if verified.role != "train":
            raise StateError("record_train_output requires a train output")
        if completed_steps is not None:
            completed_steps = _check_completed_steps(completed_steps)
        if initialized_from is not None and initialized_from not in {"pretrain", "resume"}:
            raise StateError(f"initialized_from must be 'pretrain' or 'resume', got {initialized_from!r}")

        def mutate() -> tuple[bool, list[dict[str, Any]]]:
            chain = self.latest_resume()
            active = self._data.get("outputs", {}).get("train")
            reference_steps = [
                int(source.get("global_step") or 0)
                for source in (chain, active)
                if isinstance(source, Mapping)
            ]
            if verified.global_step is None:
                newer = chain is None and not any(step > 0 for step in reference_steps)
            elif chain is None:
                # `verify_outputs(record=True)` may have just recorded this same output as
                # active before the chain exists; the first publication still advances.
                newer = int(verified.global_step) >= max(reference_steps, default=0)
            else:
                newer = int(verified.global_step) > max(reference_steps)
            moved = bool(force_advance or newer)
            if moved:
                if completed_steps is None or completed_steps <= 0:
                    raise StateError(
                        "training output completed zero optimizer updates; refusing to publish "
                        "a no-op checkpoint"
                    )
                if initialized_from == "resume" and not force_advance:
                    baseline = self._pinned_completed_steps(chain=chain, active=active)
                    if baseline is None:
                        raise StateError(
                            "cannot verify that the resumed training round advanced: the pinned "
                            "previous round does not expose completed_steps"
                        )
                    if completed_steps <= baseline:
                        raise StateError(
                            f"training completed_steps {completed_steps} did not strictly increase "
                            f"over the pinned previous round's {baseline}; refusing to publish a "
                            "no-op checkpoint"
                        )
            self._record_verified_output_locked(
                verified,
                advance_resume=moved,
                record_active=moved,
                completed_steps=completed_steps,
            )
            milestones = self._record_milestones_locked(verified)
            return moved, milestones

        return self._locked_update(mutate)

    def _pinned_completed_steps(
        self,
        *,
        chain: Mapping[str, Any] | None = None,
        active: Mapping[str, Any] | None = None,
    ) -> int | None:
        """Pinned optimizer-progress baseline for the resume publication gate.

        The on-disk ``training_summary.json`` is mutable after verification and is never
        consulted. A chain/output that recorded ``completed_steps`` is authoritative; a
        legacy entry without it falls back to its SHA-pinned resume checkpoint.
        """
        for source in (chain, active):
            if not isinstance(source, Mapping):
                continue
            value = source.get("completed_steps")
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
            completed = self._completed_steps_from_pinned_checkpoint(source)
            if completed is not None:
                return completed
        return None

    @staticmethod
    def _completed_steps_from_pinned_checkpoint(source: Mapping[str, Any]) -> int | None:
        try:
            from .remote.train_runner import load_resume_payload
        except Exception:  # pragma: no cover - import failure means "unprovable"
            return None
        output_dir = source.get("output_dir")
        checkpoint = source.get("local_resume_path") or source.get("checkpoint_path")
        digest = source.get("resume_sha256") or source.get("checkpoint_sha256")
        if not isinstance(digest, str):
            files = source.get("files")
            if isinstance(output_dir, str) and isinstance(files, list):
                entry = next(
                    (
                        item
                        for item in files
                        if isinstance(item, Mapping) and item.get("path") == RESUME_CHECKPOINT_NAME
                    ),
                    None,
                )
                if entry is not None:
                    checkpoint = str(Path(output_dir) / RESUME_CHECKPOINT_NAME)
                    digest = entry.get("sha256")
        if not isinstance(checkpoint, str) or not isinstance(digest, str):
            return None
        path = Path(checkpoint)
        try:
            if path.is_symlink() or not path.is_file():
                return None
            if isinstance(output_dir, str):
                root = Path(output_dir).resolve()
                if root not in path.resolve().parents:
                    return None
            verify_sha256(path, digest)
            payload = load_resume_payload(path)
        except Exception:
            return None
        completed = payload.get("completed_steps")
        if isinstance(completed, int) and not isinstance(completed, bool) and completed >= 0:
            return completed
        return None

    # -- resume chain ------------------------------------------------------
    def advance_resume_chain(
        self,
        verified: VerifiedOutput | None = None,
        *,
        checkpoint_relpath: str = RESUME_CHECKPOINT_NAME,
        force: bool = False,
        source_backend: str = "kaggle",
        local_resume_path: str | os.PathLike[str] | None = None,
        resume_sha256: str | None = None,
        global_step: int | None = None,
        output_dir: str | os.PathLike[str] | None = None,
        base_state_dict_sha256: str | None = None,
        gpu_tier: str | None = None,
        session: str | None = None,
        completed_steps: int | None = None,
    ) -> dict[str, Any]:
        """Advance the resume chain under the registry lock (reloading first)."""

        def mutate() -> dict[str, Any]:
            return self._advance_resume_chain_locked(
                verified,
                checkpoint_relpath=checkpoint_relpath,
                force=force,
                source_backend=source_backend,
                local_resume_path=local_resume_path,
                resume_sha256=resume_sha256,
                global_step=global_step,
                output_dir=output_dir,
                base_state_dict_sha256=base_state_dict_sha256,
                gpu_tier=gpu_tier,
                session=session,
                completed_steps=completed_steps,
            )

        return self._locked_update(mutate)

    def _advance_resume_chain_locked(
        self,
        verified: VerifiedOutput | None = None,
        *,
        checkpoint_relpath: str = RESUME_CHECKPOINT_NAME,
        force: bool = False,
        source_backend: str = "kaggle",
        local_resume_path: str | os.PathLike[str] | None = None,
        resume_sha256: str | None = None,
        global_step: int | None = None,
        output_dir: str | os.PathLike[str] | None = None,
        base_state_dict_sha256: str | None = None,
        gpu_tier: str | None = None,
        session: str | None = None,
        completed_steps: int | None = None,
    ) -> dict[str, Any]:
        """Advance the resume chain to ``verified``'s checkpoint after re-hashing it.

        ``force`` is only for an explicit ``pull --advance-resume``: it also replaces the active
        output pointer, which is the only way a deliberate historical rollback can be recorded.

        ``source_backend="colab"`` records a *local* ``resume_latest.pt`` instead of a Kaggle
        kernel-output path, so the next managed session can upload it directly.
        """
        _check_backend(source_backend)
        if completed_steps is not None:
            completed_steps = _check_completed_steps(completed_steps)
        if source_backend == "colab":
            return self._advance_colab_resume_chain(
                verified,
                checkpoint_relpath=checkpoint_relpath,
                force=force,
                local_resume_path=local_resume_path,
                resume_sha256=resume_sha256,
                global_step=global_step,
                output_dir=output_dir,
                base_state_dict_sha256=base_state_dict_sha256,
                gpu_tier=gpu_tier,
                session=session,
                completed_steps=completed_steps,
            )
        if verified is None:
            raise StateError("a Kaggle resume chain advance requires the verified output")
        _check_kernel_role(verified.role)
        recorded = self._data["outputs"].get(verified.role)
        if not isinstance(recorded, dict):
            raise ResumeChainError("verify_outputs must succeed before advancing the resume chain")
        if (recorded.get("kernel_ref"), recorded.get("kernel_version")) != (
            verified.kernel_ref,
            verified.kernel_version,
        ):
            if not force:
                raise ResumeChainError("verified output does not match the recorded output")
            self._data["outputs"][verified.role] = verified.to_dict()
            self._append_history(
                "outputs_force_activated",
                {
                    "role": verified.role,
                    "kernel_ref": verified.kernel_ref,
                    "kernel_version": verified.kernel_version,
                    "global_step": verified.global_step,
                },
            )
        entry = verified.file(checkpoint_relpath)
        target = ensure_within(verified.output_dir, entry.path)
        try:
            verify_sha256(target, entry.sha256, expected_size=entry.size_bytes)
        except IntegrityError as exc:
            raise ResumeChainError(f"refusing to advance resume chain: {exc}") from exc
        previous = self._data.get("resume_chain")
        previous_step = previous.get("global_step") if isinstance(previous, Mapping) else None
        if (
            not force
            and isinstance(previous_step, int)
            and not isinstance(previous_step, bool)
            and isinstance(verified.global_step, int)
            and verified.global_step <= previous_step
        ):
            raise ResumeChainError(
                f"refusing to advance resume chain to an equal or older step "
                f"(step {verified.global_step} <= active step {previous_step}); "
                "use an explicit rollback to override"
            )
        chain = self._resume_chain_entry(
            verified, checkpoint_relpath=checkpoint_relpath, completed_steps=completed_steps
        )
        self._data["resume_chain"] = chain
        self._append_history(
            "resume_chain_advanced",
            {
                "source_backend": "kaggle",
                "kernel_ref": verified.kernel_ref,
                "kernel_version": verified.kernel_version,
                "global_step": verified.global_step,
                "checkpoint_sha256": entry.sha256,
            },
        )
        self.save()
        return chain

    def _advance_colab_resume_chain(
        self,
        verified: VerifiedOutput | None,
        *,
        checkpoint_relpath: str,
        force: bool,
        local_resume_path: str | os.PathLike[str] | None,
        resume_sha256: str | None,
        global_step: int | None,
        output_dir: str | os.PathLike[str] | None,
        base_state_dict_sha256: str | None,
        gpu_tier: str | None,
        session: str | None,
        completed_steps: int | None = None,
    ) -> dict[str, Any]:
        if verified is not None:
            _check_kernel_role(verified.role)
            if verified.role != "train":
                raise StateError("only a train output can advance the resume chain")
            if local_resume_path is None:
                entry = verified.file(checkpoint_relpath)
                local_resume_path = ensure_within(verified.output_dir, entry.path)
                resume_sha256 = entry.sha256
            if output_dir is None:
                output_dir = verified.output_dir
            if global_step is None:
                global_step = verified.global_step
            if session is None and verified.kernel_ref.startswith("colab/"):
                session = verified.kernel_ref.split("/", 1)[1]
            recorded = self._data["outputs"].get("train")
            if (
                isinstance(recorded, Mapping)
                and not force
                and (recorded.get("kernel_ref"), recorded.get("kernel_version"))
                != (verified.kernel_ref, verified.kernel_version)
            ):
                raise ResumeChainError("verified output does not match the recorded output")
        if local_resume_path is None:
            raise StateError("source_backend='colab' requires local_resume_path")
        if resume_sha256 is None:
            raise StateError("source_backend='colab' requires resume_sha256")
        digest = _check_sha256(resume_sha256, what="resume_sha256")
        path = Path(local_resume_path)
        if path.is_symlink() or not path.is_file():
            raise ResumeChainError(f"local resume checkpoint is missing: {path}")
        path = path.resolve()
        try:
            verify_sha256(path, digest)
        except IntegrityError as exc:
            raise ResumeChainError(f"refusing to advance resume chain: {exc}") from exc
        if global_step is None:
            raise StateError("source_backend='colab' requires global_step")
        step = _check_int(global_step, what="global_step")
        if step <= 0:
            raise ResumeChainError("refusing to advance resume chain: global_step must be > 0")
        previous = self._data.get("resume_chain")
        previous_step = previous.get("global_step") if isinstance(previous, Mapping) else None
        if (
            not force
            and isinstance(previous_step, int)
            and not isinstance(previous_step, bool)
            and step <= previous_step
        ):
            raise ResumeChainError(
                f"refusing to advance resume chain to an equal or older step "
                f"(step {step} <= active step {previous_step}); use an explicit rollback to override"
            )
        if output_dir is None:
            output_dir = path.parent
        resolved_output = Path(output_dir)
        if resolved_output.is_symlink() or not resolved_output.is_dir():
            raise ResumeChainError(f"Colab output directory is missing: {resolved_output}")
        resolved_output = resolved_output.resolve()
        if resolved_output not in path.parents:
            raise ResumeChainError("local resume checkpoint must live inside its output directory")
        if base_state_dict_sha256 is not None:
            _check_sha256(base_state_dict_sha256, what="base_state_dict_sha256")
        if gpu_tier is not None and (not isinstance(gpu_tier, str) or not gpu_tier.strip()):
            raise StateError("gpu_tier must be a non-empty string or null")
        if session is not None and not _COLAB_SESSION_RE.fullmatch(session):
            raise StateError(f"invalid Colab session name {session!r}")
        chain: dict[str, Any] = {
            "source_backend": "colab",
            "session": session,
            "checkpoint_path": str(path),
            "local_resume_path": str(path),
            "resume_sha256": digest,
            "checkpoint_sha256": digest,
            "global_step": step,
            "output_dir": str(resolved_output),
            "base_state_dict_sha256": base_state_dict_sha256,
            "gpu_tier": gpu_tier,
            "advanced_at": _utc_now(),
        }
        if completed_steps is not None:
            chain["completed_steps"] = _check_completed_steps(completed_steps)
        manifest_path = resolved_output / "run_manifest.json"
        if verified is not None:
            # Use the digest established when the output tree was verified; re-hashing a
            # file that may have changed after verification would record the wrong identity.
            chain["manifest_sha256"] = verified.manifest_sha256
            if manifest_path.is_file() and not manifest_path.is_symlink():
                chain["manifest_size_bytes"] = manifest_path.stat().st_size
            chain["kernel_ref"] = verified.kernel_ref
            chain["kernel_version"] = verified.kernel_version
        elif manifest_path.is_file() and not manifest_path.is_symlink():
            chain["manifest_sha256"] = sha256_file(manifest_path)
            chain["manifest_size_bytes"] = manifest_path.stat().st_size
        self._data["resume_chain"] = chain
        self._append_history(
            "resume_chain_advanced",
            {
                "source_backend": "colab",
                "session": session,
                "global_step": step,
                "checkpoint_sha256": digest,
            },
        )
        self.save()
        return chain

    def latest_resume(self) -> dict[str, Any] | None:
        chain = self._data.get("resume_chain")
        if not isinstance(chain, dict) or not chain:
            return None
        return dict(chain)

    def record_milestones(
        self, verified: VerifiedOutput, *, pattern_prefix: str = "model_"
    ) -> list[dict[str, Any]]:
        """Record milestones after reloading the latest registry under the lock."""

        def mutate() -> list[dict[str, Any]]:
            return self._record_milestones_locked(verified, pattern_prefix=pattern_prefix)

        return self._locked_update(mutate)

    def _record_milestones_locked(
        self, verified: VerifiedOutput, *, pattern_prefix: str = "model_"
    ) -> list[dict[str, Any]]:
        """Append this run's optimizer-stripped milestone checkpoints (with SHA-256) to history."""
        if verified.role != "train":
            raise StateError("milestones are only recorded for train outputs")
        recorded: list[dict[str, Any]] = []
        existing = self._data.setdefault("milestones", [])
        existing_keys = {
            (
                entry.get("kernel_ref"),
                entry.get("kernel_version"),
                entry.get("path"),
                entry.get("sha256"),
            )
            for entry in existing
            if isinstance(entry, dict)
        }
        for entry in verified.files:
            if entry.path.startswith(pattern_prefix) and entry.path.endswith(".pt"):
                stem = Path(entry.path).stem
                suffix = stem[len(pattern_prefix) :]
                if not suffix.isdigit():
                    raise StateError(f"milestone checkpoint has no numeric step: {entry.path}")
                key = (verified.kernel_ref, verified.kernel_version, entry.path, entry.sha256)
                if key in existing_keys:
                    continue
                existing_keys.add(key)
                recorded.append(
                    {
                        "path": entry.path,
                        "step": int(suffix),
                        "sha256": entry.sha256,
                        "size_bytes": entry.size_bytes,
                        "kernel_ref": verified.kernel_ref,
                        "kernel_version": verified.kernel_version,
                        "source_backend": verified.source_backend,
                        "output_dir": verified.output_dir,
                        "global_step": verified.global_step,
                        "recorded_at": _utc_now(),
                    }
                )
        if recorded:
            existing.extend(recorded)
            self._append_history("milestones_recorded", {"count": len(recorded)})
            self.save()
        return recorded


def _check_kernel_role(role: str) -> None:
    if role not in _KERNEL_ROLES:
        raise StateError(f"unknown kernel role {role!r}")


_KAGGLE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,49}/[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")


def _validate_kaggle_ref(ref: str, *, kind: str) -> str:
    if not isinstance(ref, str) or not _KAGGLE_REF_RE.match(ref):
        raise StateError(f"invalid {kind} reference {ref!r} (expected owner/slug)")
    return ref


def _validate_colab_ref(ref: str) -> str:
    """Colab outputs are keyed ``colab/<session>``; the session name is validated strictly."""
    if not isinstance(ref, str) or not ref.startswith("colab/"):
        raise StateError(f"invalid Colab reference {ref!r} (expected colab/<session>)")
    session = ref.split("/", 1)[1]
    if not _COLAB_SESSION_RE.fullmatch(session):
        raise StateError(f"invalid Colab session in reference {ref!r}")
    return ref


def state_path_for(work_dir: str | os.PathLike[str]) -> Path:
    return Path(work_dir) / STATE_FILENAME


def load_or_create_state(
    work_dir: str | os.PathLike[str],
    *,
    project: str,
    config_fingerprint: str,
) -> RunState:
    """Load the project registry or create it; reject a fingerprint mismatch (different config)."""
    directory = Path(work_dir)
    if directory.is_symlink():
        raise StateError("work_dir must not be a symlink")
    path = state_path_for(directory)
    if path.exists():
        state = RunState.load(path)
        if state.data.get("project") != project:
            raise StateError(
                f"state registry belongs to project {state.data.get('project')!r}, not {project!r}"
            )
        if state.data.get("config_fingerprint") != config_fingerprint:
            raise StateError(
                "project configuration changed since the run registry was created; "
                "start a new work directory or reset the registry deliberately"
            )
        return state
    return RunState.create(path, project=project, config_fingerprint=config_fingerprint)
