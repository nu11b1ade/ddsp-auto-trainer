"""ColabClient tests against a fake ``colab`` CLI that simulates the VM's ``/content`` tree.

Remote helper scripts are executed for real (in a clean ``python -I`` process) with ``/content/``
remapped into ``tmp_path``, so chunked transfer integrity is exercised end to end.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import signal
import stat
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ddsp_auto_trainer import colab_client as cc
from ddsp_auto_trainer.config import ColabCuBudgetConfig

# Token-shaped strings are assembled at runtime so the repository secret scan stays clean.
_YA29 = "ya" + "29." + "Fake" + "Z" * 24
_REFRESH = "1" + "//" + "0g" + "Y" * 24

#: Live Colab proxy symptom: a reply is lost to a TLS EOF in the middle of a transfer.
_SSL_EOF = (
    "SSLError: HTTPSConnectionPool(host='example.invalid', port=443): Max retries exceeded "
    "with url: /api/kernels/abc (Caused by SSLError(SSLEOFError(8, "
    "'[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol')))"
)
_PROXY_CONTENTS_URL = (
    "/api/contents/content/stage/part00015?authuser=0&colab-runtime-proxy-token=***REDACTED***"
)
_SSL_EOF_WITH_PROXY_QUERY = _SSL_EOF.replace("/api/kernels/abc", _PROXY_CONTENTS_URL)


class FakeColab:
    def __init__(self, root: Path, sessions_file: Path, *, auth: str = "oauth2") -> None:
        self.root = root / "vm"
        (self.root / "content").mkdir(parents=True)
        self.sessions_file = sessions_file
        self.auth = auth
        self.sessions: dict[str, str] = {}
        self.orphans = 0
        self.orphan_endpoint = "https://orphan.example"
        self.balance = 100.0
        self.rate = 0.0
        self.rate_when_active = 4.8
        self.spend_on_stop = 1.5
        self.new_responses: dict[str, list[tuple[int, str]]] = {}
        self.new_refusal_but_creates = False
        self.new_timeout_after_create = False
        self.new_timeout_before_create = False
        self.new_error_creates_orphan = False
        self.new_interrupt_after_create = False
        self.new_interrupt_creates_orphan = False
        self.stop_timeouts = 0
        self.stop_works = True
        self.sessions_failures = 0
        self.corrupt_upload_part: int | None = None
        self.corrupt_download_part: int | None = None
        self.version_text = "colab-cli version 0.8.0"
        self.calls: list[list[str]] = []
        self.exec_hook: Callable[[list[str]], None] | None = None

    # path mapping ------------------------------------------------------------
    def local(self, remote: str) -> Path:
        assert remote.startswith("/content/")
        return self.root / remote.lstrip("/")

    def _to_remote_text(self, text: str) -> str:
        return text.replace(str(self.root) + "/content/", "/content/")

    # CLI ---------------------------------------------------------------------
    def __call__(self, argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        assert argv[:5] == ["colab", "--auth", self.auth, "--config", str(self.sessions_file)]
        self.sessions_file.write_text("{}", encoding="utf-8")
        self.sessions_file.chmod(0o644)
        cmd, args = argv[5], argv[6:]
        self.calls.append([cmd, *args])
        handler = getattr(self, f"_cmd_{cmd}")
        return handler(args)

    def _opt(self, args: list[str], flag: str) -> str:
        return args[args.index(flag) + 1]

    def _cmd_version(self, args: list[str]) -> tuple[int, str, str]:
        return 0, self.version_text, ""

    def _cmd_usage(self, args: list[str]) -> tuple[int, str, str]:
        active = len(self.sessions) + self.orphans
        rate = self.rate_when_active if self.sessions else self.rate
        return (
            0,
            f"Current balance: {self.balance:.2f} compute units\nUsage rate: {rate:.2f}/hr\n"
            f"Active assignments: {active}\n",
            "",
        )

    def _cmd_sessions(self, args: list[str]) -> tuple[int, str, str]:
        if self.sessions_failures > 0:
            self.sessions_failures -= 1
            raise subprocess.TimeoutExpired(cmd="colab sessions", timeout=1)
        if not self.sessions and not self.orphans:
            return 0, "[colab] No active sessions found on server.\n", ""
        lines = [
            f"[{name}] https://vm-{name}.example | Hardware: {gpu} | Shape: STANDARD | Variant: GPU"
            for name, gpu in self.sessions.items()
        ]
        lines += [
            f"[?] {self.orphan_endpoint} | Hardware: T4 | Shape: STANDARD | Variant: GPU"
        ] * self.orphans
        return 0, "\n".join(lines) + "\n", ""

    def _cmd_new(self, args: list[str]) -> tuple[int, str, str]:
        name, gpu = self._opt(args, "-s"), self._opt(args, "--gpu")
        queue = self.new_responses.get(gpu)
        if queue:
            code, message = queue.pop(0)
            if code != 0:
                if self.new_refusal_but_creates:
                    self.sessions[name] = gpu  # server-side success lost to the client
                if self.new_error_creates_orphan:
                    self.orphans += 1  # unnamed [?] assignment created before the client error
                return code, "", message
        if self.new_interrupt_creates_orphan:
            self.orphans += 1
            raise cc.ColabInterrupted("simulated SIGINT during `colab new`")
        if self.new_timeout_before_create:
            raise subprocess.TimeoutExpired(cmd="colab new", timeout=1)
        self.sessions[name] = gpu
        if self.new_timeout_after_create:
            raise subprocess.TimeoutExpired(cmd="colab new", timeout=1)
        if self.new_interrupt_after_create:
            raise cc.ColabInterrupted("simulated SIGINT during `colab new`")
        return 0, f"[colab] Session {name} created", ""

    def _cmd_stop(self, args: list[str]) -> tuple[int, str, str]:
        name = self._opt(args, "-s")
        if self.stop_timeouts > 0:
            self.stop_timeouts -= 1
            raise subprocess.TimeoutExpired(cmd="colab stop", timeout=1)
        if self.stop_works and name in self.sessions:
            del self.sessions[name]
            self.balance -= self.spend_on_stop
            return 0, "[colab] stopped", ""
        return (0, "[colab] stop requested", "") if self.stop_works else (1, "", "[colab] stop failed")

    def _cmd_status(self, args: list[str]) -> tuple[int, str, str]:
        return 0, f"session {self._opt(args, '-s')} RUNNING token=" + _YA29, ""

    def _cmd_upload(self, args: list[str]) -> tuple[int, str, str]:
        local, remote = args[-2], args[-1]
        data = Path(local).read_bytes()
        if self.corrupt_upload_part is not None and Path(remote).name == (
            f"part{self.corrupt_upload_part:05d}"
        ):
            data = bytes([data[0] ^ 0xFF]) + data[1:]
        target = self.local(remote)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return 0, "uploaded", ""

    def _cmd_download(self, args: list[str]) -> tuple[int, str, str]:
        remote, local = args[-2], args[-1]
        source = self.local(remote)
        if not source.is_file():
            return 1, "", "[colab] file not found"
        data = source.read_bytes()
        if self.corrupt_download_part is not None and Path(remote).name == (
            f"part{self.corrupt_download_part:05d}"
        ):
            data = data[:-1] + bytes([data[-1] ^ 0xFF])
        Path(local).write_bytes(data)
        return 0, "downloaded", ""

    def _cmd_exec(self, args: list[str]) -> tuple[int, str, str]:
        script = Path(self._opt(args, "-f")).read_text(encoding="utf-8")
        # Map the VM's /content tree into this test's sandbox (both the bare root and children).
        script = script.replace("/content", str(self.root) + "/content")
        done = subprocess.run(
            [sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=120, check=False
        )
        # colab-cli 0.8.0 exits 0 even when the remote code raises.
        return 0, self._to_remote_text(done.stdout), self._to_remote_text(done.stderr)

    def _cmd_log(self, args: list[str]) -> tuple[int, str, str]:
        Path(self._opt(args, "-o")).write_text("ran with Authorization: Bearer abcdefgh12345678\n", "utf-8")
        return 0, "", ""


@pytest.fixture
def fake(tmp_path: Path) -> FakeColab:
    return FakeColab(tmp_path, tmp_path / "state" / "colab_sessions.json")


def make_client(fake: FakeColab, *, runner: Any = None, **kwargs: Any) -> cc.ColabClient:
    sleeps: list[float] = []
    client = cc.ColabClient(
        sessions_file=fake.sessions_file,
        auth=fake.auth,
        runner=fake if runner is None else runner,
        sleep=sleeps.append,
        environ={},
        **kwargs,
    )
    client.sleeps = sleeps  # type: ignore[attr-defined]
    return client


def budget(**overrides: Any) -> ColabCuBudgetConfig:
    values: dict[str, Any] = {"max_run_cu": 10.0, "max_project_cu": 40.0}
    values.update(overrides)
    return ColabCuBudgetConfig(**values)


def session_record(session: str, endpoint: str) -> dict[str, Any]:
    """A complete ``colab-cli`` 0.8.0 ``SessionState`` record."""
    return {
        "name": session,
        "token": "tok",
        "url": "https://runtime.example",
        "endpoint": endpoint,
    }


# --- invocation & parsing ------------------------------------------------------


def test_global_flags_precede_subcommand_and_sessions_file_is_0600(fake: FakeColab) -> None:
    client = make_client(fake)
    assert client.version() == (0, 8, 0)
    assert stat.S_IMODE(fake.sessions_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(fake.sessions_file.parent.stat().st_mode) == 0o700
    adc = FakeColab(fake.root.parent / "adc", fake.root.parent / "adc.json", auth="adc")
    assert make_client(adc).usage().balance_cu == 100.0


def test_old_cli_version_is_rejected(fake: FakeColab) -> None:
    fake.version_text = "0.7.9"
    with pytest.raises(cc.ColabCliError, match="older"):
        make_client(fake).version()


def test_interactive_subcommands_are_refused(fake: FakeColab) -> None:
    client = make_client(fake)
    for cmd in ("repl", "auth", "drivemount", "ssh"):
        with pytest.raises(cc.ColabError, match="interactive"):
            client._run([cmd])
    assert fake.calls == []


def test_parse_usage_and_sessions() -> None:
    usage = cc.parse_usage(
        "Current balance: 200.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"
    )
    assert usage == cc.ColabUsage(200.0, 0.0, 0)
    assert cc.parse_sessions("[colab] No active sessions found on server.") == []
    sessions = cc.parse_sessions(
        "[ddsp-a] https://x | Hardware: L4 | Shape: STANDARD | Variant: GPU\n"
        "[?] https://y | Hardware: T4 | Shape: STANDARD | Variant: GPU\n"
    )
    assert [s.name for s in sessions] == ["ddsp-a", "?"]
    assert sessions[0].hardware == "L4" and sessions[1].is_orphan
    with pytest.raises(cc.ColabCliError):
        cc.parse_usage("Current balance: 1.0 compute units")
    with pytest.raises(cc.ColabCliError):
        cc.parse_sessions("something unexpected")  # never read as "no sessions"


def test_status_output_is_redacted(fake: FakeColab) -> None:
    client = make_client(fake)
    fake.sessions["ddsp-s"] = "L4"
    text = client.status("ddsp-s")
    assert _YA29 not in text and "REDACTED" in text


# --- budget / orphan gate ------------------------------------------------------


def test_budget_blocks_on_active_or_orphan_sessions(fake: FakeColab) -> None:
    client = make_client(fake)
    fake.orphans = 1
    with pytest.raises(cc.ColabBudgetError, match="orphan"):
        client.check_budget_and_orphans(budget(), planned_wall_minutes=60)
    fake.orphans = 0
    fake.sessions["other-run"] = "T4"
    with pytest.raises(cc.ColabBudgetError):
        client.check_budget_and_orphans(budget(), planned_wall_minutes=60)
    decision = client.check_budget_and_orphans(budget(fail_on_active_orphans=False), planned_wall_minutes=60)
    assert decision.max_wall_minutes == 60


def test_budget_blocks_on_low_balance_and_exhausted_project(fake: FakeColab) -> None:
    client = make_client(fake)
    fake.balance = 4.0
    with pytest.raises(cc.ColabBudgetError, match="min_balance_cu"):
        client.check_budget_and_orphans(budget(), planned_wall_minutes=30)
    fake.balance = 100.0
    with pytest.raises(cc.ColabBudgetError, match="exhausted"):
        client.check_budget_and_orphans(budget(), project_spent_cu=39.9, planned_wall_minutes=30)


def test_budget_caps_wall_clock_to_run_and_project_headroom(fake: FakeColab) -> None:
    client = make_client(fake)
    # 5 CU/h estimate, 10 CU run cap -> 120 min affordable.
    decision = client.check_budget_and_orphans(budget(), planned_wall_minutes=570)
    assert decision.capped and decision.max_wall_minutes == pytest.approx(120.0)
    assert decision.estimated_run_cu == pytest.approx(47.5)
    # 36 of 40 project CU spent -> 4 CU -> 48 min.
    decision = client.check_budget_and_orphans(budget(), project_spent_cu=36.0, planned_wall_minutes=570)
    assert decision.max_wall_minutes == pytest.approx(48.0)
    small = client.check_budget_and_orphans(budget(), planned_wall_minutes=30)
    assert not small.capped and small.max_wall_minutes == 30


# --- allocation ----------------------------------------------------------------


def test_l4_refusal_falls_back_to_t4(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [
        (1, "[colab] Allocation refused (precondition failed) 412"),
        (1, "[colab] Backend rejected accelerator L4 (400)"),
    ]
    client = make_client(fake)
    alloc = client.allocate_gpu(
        "ddsp-run", ("L4", "T4"), max_alloc_retries=1, budget=budget(), planned_wall_minutes=600
    )
    assert alloc.gpu == "T4" and alloc.attempts == ("L4", "L4", "T4")
    assert fake.sessions == {"ddsp-run": "T4"}
    assert alloc.balance_before == 100.0 and alloc.actual_rate_cu_per_hr == 4.8
    # live 4.8 CU/h with a 10 CU run cap -> 125 min
    assert alloc.effective_max_wall_minutes == pytest.approx(125.0)
    # Each refused `colab new` is followed by a bounded delayed-visibility poll (3 empty
    # listings -> 2 x 2 s); the retry backoff of 10 s sits between the two L4 attempts,
    # and the T4 attempt polls again before its own `colab new`.
    assert client.sleeps == [2.0, 2.0, 10.0] + [2.0] * 6  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "message",
    [
        "HTTP 401 Unauthorized",
        "403 Forbidden",
        "invalid_grant: token expired",
        "Please login again",
        "Could not find default credentials",
        "insufficient scope for accelerator",
    ],
)
def test_auth_errors_never_fall_back(fake: FakeColab, message: str) -> None:
    fake.new_responses["L4"] = [(1, message)]
    with pytest.raises(cc.ColabAuthError):
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_unknown_failure_does_not_fall_back(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [(1, "segmentation fault in client")]
    with pytest.raises(cc.ColabCliError):
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    assert sum(1 for c in fake.calls if c[0] == "new") == 1


def test_all_refused_raises_allocation_error(fake: FakeColab) -> None:
    refusal = (1, "[colab] Allocation refused: no capacity")
    fake.new_responses = {"L4": [refusal], "T4": [refusal]}
    with pytest.raises(cc.ColabAllocationError):
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=0)
    assert fake.sessions == {}


def test_high_mem_is_not_sent_for_single_shape_l4(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [(1, "quota or entitlement exceeded")]
    make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"), high_mem=True, max_alloc_retries=0)
    news = [c for c in fake.calls if c[0] == "new"]
    assert "--high-mem" not in news[0] and "--high-mem" in news[1]


# --- managed session / release --------------------------------------------------


def test_managed_session_releases_on_error_and_accounts_cu(fake: FakeColab) -> None:
    client = make_client(fake)
    holder: dict[str, cc.ManagedRun] = {}
    session = client.managed_session("ddsp-run", budget=budget(), planned_wall_minutes=60)
    with pytest.raises(RuntimeError, match="boom"), session as run:
        holder["run"] = run
        assert fake.sessions == {"ddsp-run": "L4"}
        raise RuntimeError("boom")
    run = holder["run"]
    assert fake.sessions == {} and run.released
    assert run.cu_spent == pytest.approx(1.5) and run.balance_after == pytest.approx(98.5)


def test_managed_session_restores_a_pruned_mapping_across_an_omit_then_reappear(
    fake: FakeColab,
) -> None:
    """A transient listing omission must not destroy the mapping needed by `colab stop`."""
    client = make_client(fake)
    original_list = client.list_sessions
    original_call = fake.__call__
    in_release = [False]
    stopped = [False]
    probes = [0]
    mapping_at_stop: list[dict[str, Any]] = []

    def list_sessions(*, deadline: float | None = None, allow_protect_failure: bool = False) -> list[Any]:
        if not in_release[0]:
            return original_list(deadline=deadline, allow_protect_failure=allow_protect_failure)
        if stopped[0]:
            return []
        probes[0] += 1
        # colab-cli 0.8.0 prunes the local mapping on every listing probe.
        fake.sessions_file.write_text("{}", encoding="utf-8")
        if probes[0] == 1:
            return []
        return [
            SimpleNamespace(name="?", endpoint="https://vm-ddsp-run.example", hardware="L4", is_orphan=True)
        ]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "stop":
            mapping_at_stop.append(json.loads(fake.sessions_file.read_text(encoding="utf-8")))
        result = original_call(argv, timeout, env)
        if argv[5] == "stop":
            stopped[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    with client.managed_session("ddsp-run", budget=budget(), planned_wall_minutes=60) as run:
        endpoint = run.endpoint
        assert endpoint == "https://vm-ddsp-run.example"
        fake.sessions_file.write_text(
            json.dumps({"ddsp-run": session_record("ddsp-run", endpoint)}), encoding="utf-8"
        )
        in_release[0] = True
    assert run.released is True
    assert client.last_verified_usage is not None
    assert client.last_verified_usage.active_assignments == 0
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]]
    assert mapping_at_stop == [{"ddsp-run": session_record("ddsp-run", endpoint)}]


def test_stop_session_restores_the_mapping_when_the_ownership_probe_prunes_and_raises(
    fake: FakeColab,
) -> None:
    client = make_client(fake)
    endpoint = "https://vm-ddsp-run.example"
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    fake.sessions_file.write_text(
        json.dumps({"ddsp-run": session_record("ddsp-run", endpoint)}), encoding="utf-8"
    )
    probes = [0]
    stopped = [False]
    mapping_at_stop: list[dict[str, Any]] = []

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if stopped[0]:
            return []
        probes[0] += 1
        if probes[0] == 1:
            # Prune the private mapping and then fail the probe itself.
            fake.sessions_file.write_text("{}", encoding="utf-8")
            raise cc.ColabError("transient listing failure")
        return [SimpleNamespace(name="?", endpoint=endpoint, hardware="L4", is_orphan=True)]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "stop":
            mapping_at_stop.append(json.loads(fake.sessions_file.read_text(encoding="utf-8")))
        result = fake(argv, timeout, env)
        if argv[5] == "stop":
            stopped[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    assert client.stop_session("ddsp-run", expected_endpoint=endpoint, allow_pruned_local_match=True)
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]]
    assert mapping_at_stop == [{"ddsp-run": session_record("ddsp-run", endpoint)}]
    assert client.last_verified_usage is not None
    assert client.last_verified_usage.active_assignments == 0


def test_stop_session_recovers_a_truncated_sessions_file_from_the_sidecar(
    fake: FakeColab,
) -> None:
    client = make_client(fake)
    endpoint = "https://vm-truncated.example"
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    assert client._save_recovery_entry("ddsp-run", session_record("ddsp-run", endpoint))
    # An interrupted colab-cli write left a partial JSON document behind.
    fake.sessions_file.write_text(
        '{"ddsp-run": {"name": "ddsp-run", "token": "tok", '
        '"url": "https://runtime.example", "endpoint": "https://vm-tr',
        encoding="utf-8",
    )
    stopped = [False]
    mapping_at_stop: list[dict[str, Any]] = []
    modes_at_stop: list[int] = []

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if stopped[0]:
            return []
        return [SimpleNamespace(name="?", endpoint=endpoint, hardware="L4", is_orphan=True)]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "stop":
            mapping_at_stop.append(json.loads(fake.sessions_file.read_text(encoding="utf-8")))
            modes_at_stop.append(stat.S_IMODE(fake.sessions_file.stat().st_mode))
        result = fake(argv, timeout, env)
        if argv[5] == "stop":
            stopped[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    assert client.stop_session("ddsp-run", expected_endpoint=endpoint, allow_pruned_local_match=True)
    assert mapping_at_stop == [{"ddsp-run": session_record("ddsp-run", endpoint)}]
    assert modes_at_stop == [0o600]
    assert client.last_verified_usage is not None
    assert client.last_verified_usage.active_assignments == 0
    # The backup is cleared only after release is proven.
    assert client._load_recovery_entry("ddsp-run") is None


def test_same_name_replacement_never_overwrites_the_pinned_recovery_endpoint(
    fake: FakeColab,
) -> None:
    client = make_client(fake)
    owned = "https://vm-owned.example"
    replacement = "https://vm-replacement.example"
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    assert client._save_recovery_entry("ddsp-run", session_record("ddsp-run", owned))
    fake.sessions_file.write_text(
        json.dumps({"ddsp-run": session_record("ddsp-run", replacement)}), encoding="utf-8"
    )
    # The local file now advertises a same-name replacement. Reading it (even without a
    # pinned expectation) must never re-pin the sidecar to the replacement endpoint.
    assert client._read_local_session_entry("ddsp-run") == session_record("ddsp-run", replacement)
    assert client._load_recovery_entry("ddsp-run") == session_record("ddsp-run", owned)
    assert client._read_local_session_entry("ddsp-run", expected_endpoint=owned) == session_record(
        "ddsp-run", replacement
    )
    assert client._load_recovery_entry("ddsp-run") == session_record("ddsp-run", owned)


@pytest.mark.parametrize(
    "corrupt_payload",
    [
        b'{"ddsp-run": {"endpoint": "\xff\xfe"}}',
        json.dumps({"ddsp-run": "broken"}).encode("utf-8"),
    ],
    ids=["invalid-utf8", "malformed-entry"],
)
def test_stop_session_repairs_a_corrupt_sessions_file_from_the_pinned_sidecar(
    fake: FakeColab, corrupt_payload: bytes
) -> None:
    client = make_client(fake)
    endpoint = "https://vm-corrupt.example"
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    assert client._save_recovery_entry("ddsp-run", session_record("ddsp-run", endpoint))
    # An interrupted colab-cli write left invalid bytes or a malformed entry behind.
    fake.sessions_file.write_bytes(corrupt_payload)
    stopped = [False]
    mapping_at_stop: list[dict[str, Any]] = []
    modes_at_stop: list[int] = []

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if stopped[0]:
            return []
        return [SimpleNamespace(name="?", endpoint=endpoint, hardware="L4", is_orphan=True)]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "stop":
            mapping_at_stop.append(json.loads(fake.sessions_file.read_text(encoding="utf-8")))
            modes_at_stop.append(stat.S_IMODE(fake.sessions_file.stat().st_mode))
        result = fake(argv, timeout, env)
        if argv[5] == "stop":
            stopped[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    assert client.stop_session("ddsp-run", expected_endpoint=endpoint, allow_pruned_local_match=True)
    # `colab stop` ran against a rebuilt 0600 mapping, not the corrupt file.
    assert mapping_at_stop == [{"ddsp-run": session_record("ddsp-run", endpoint)}]
    assert modes_at_stop == [0o600]
    assert client.last_verified_usage is not None
    assert client.last_verified_usage.active_assignments == 0
    assert client._load_recovery_entry("ddsp-run") is None


def test_stop_session_prefers_the_sidecar_backup_over_a_same_name_replacement(
    fake: FakeColab,
) -> None:
    """A complete sidecar record for A outranks a replacement B in sessions.json."""
    client = make_client(fake)
    owned = "https://vm-owned.example"
    replacement = "https://vm-replacement.example"
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    assert client._save_recovery_entry("ddsp-run", session_record("ddsp-run", owned))
    fake.sessions_file.write_text(
        json.dumps({"ddsp-run": session_record("ddsp-run", replacement)}), encoding="utf-8"
    )
    stopped = [False]
    mapping_at_stop: list[dict[str, Any]] = []
    modes_at_stop: list[int] = []

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if stopped[0]:
            return []
        # The listing prunes the replacement B and shows only our owned endpoint as `[?]`.
        fake.sessions_file.write_text("{}", encoding="utf-8")
        return [SimpleNamespace(name="?", endpoint=owned, hardware="L4", is_orphan=True)]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "stop":
            mapping_at_stop.append(json.loads(fake.sessions_file.read_text(encoding="utf-8")))
            modes_at_stop.append(stat.S_IMODE(fake.sessions_file.stat().st_mode))
        result = fake(argv, timeout, env)
        if argv[5] == "stop":
            stopped[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    assert client.stop_session("ddsp-run", expected_endpoint=owned, allow_pruned_local_match=True)
    # The complete sidecar backup for A was restored (0600) before `colab stop` ran.
    assert mapping_at_stop == [{"ddsp-run": session_record("ddsp-run", owned)}]
    assert modes_at_stop == [0o600]
    assert client.last_verified_usage is not None
    assert client.last_verified_usage.active_assignments == 0
    assert client._load_recovery_entry("ddsp-run") is None


def test_incomplete_local_record_never_overwrites_or_authorizes_without_the_backup(
    fake: FakeColab,
) -> None:
    """An endpoint-only sessions.json entry is repaired from the complete backup first."""
    client = make_client(fake)
    endpoint = "https://vm-owned.example"
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    assert client._save_recovery_entry("ddsp-run", session_record("ddsp-run", endpoint))
    incomplete = {"endpoint": endpoint}
    fake.sessions_file.write_text(json.dumps({"ddsp-run": incomplete}), encoding="utf-8")
    assert not client._is_complete_session_entry("ddsp-run", incomplete)
    # Identity attribution may still read the endpoint during reconcile...
    assert client._read_local_session_endpoint("ddsp-run") == endpoint
    # ...but the partial record neither overwrites the complete backup nor is pinned.
    assert not client._save_recovery_entry("ddsp-run", incomplete)
    assert client._load_recovery_entry("ddsp-run") == session_record("ddsp-run", endpoint)
    stopped = [False]
    mapping_at_stop: list[dict[str, Any]] = []
    modes_at_stop: list[int] = []

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if stopped[0]:
            return []
        return [SimpleNamespace(name="?", endpoint=endpoint, hardware="L4", is_orphan=True)]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "stop":
            mapping_at_stop.append(json.loads(fake.sessions_file.read_text(encoding="utf-8")))
            modes_at_stop.append(stat.S_IMODE(fake.sessions_file.stat().st_mode))
        result = fake(argv, timeout, env)
        if argv[5] == "stop":
            stopped[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    assert client.stop_session("ddsp-run", expected_endpoint=endpoint, allow_pruned_local_match=True)
    # The partial local record was repaired from the complete backup before `colab stop`.
    assert mapping_at_stop == [{"ddsp-run": session_record("ddsp-run", endpoint)}]
    assert modes_at_stop == [0o600]
    assert client.last_verified_usage is not None
    assert client.last_verified_usage.active_assignments == 0
    assert client._load_recovery_entry("ddsp-run") is None


def test_stop_quietly_enables_pruned_match_for_a_pinned_endpoint(fake: FakeColab) -> None:
    client = make_client(fake)
    endpoint = "https://vm-quiet.example"
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    fake.sessions_file.write_text(
        json.dumps({"ddsp-run": session_record("ddsp-run", endpoint)}), encoding="utf-8"
    )
    stopped = [False]

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if stopped[0]:
            return []
        return [SimpleNamespace(name="?", endpoint=endpoint, hardware="L4", is_orphan=True)]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = fake(argv, timeout, env)
        if list(argv)[5] == "stop":
            stopped[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    # Without the pinned-endpoint pruned-match opt-in this returns False (name-only stop
    # for a `[?]` row is refused).
    assert client._stop_quietly("ddsp-run", expected_endpoint=endpoint, baseline_active=0)


def test_managed_session_never_stops_a_session_it_did_not_create(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [(1, "401 unauthorized")]
    with pytest.raises(cc.ColabAuthError), make_client(fake).managed_session("ddsp-run"):
        pass
    # Ownership isolation: an allocation that never returned a session must never trigger a stop
    # (a pre-existing same-name session is not ours to kill).
    assert not any(c[0] == "stop" for c in fake.calls)


def test_managed_session_budget_gate_blocks_before_allocation(fake: FakeColab) -> None:
    fake.orphans = 1
    session = make_client(fake).managed_session("ddsp-run", budget=budget(), planned_wall_minutes=60)
    with pytest.raises(cc.ColabBudgetError), session:
        pass
    assert not any(c[0] == "new" for c in fake.calls)
    assert not any(c[0] == "stop" for c in fake.calls)


def test_unverified_release_raises(fake: FakeColab) -> None:
    client = make_client(fake)
    fake.stop_works = False
    with pytest.raises(cc.ColabReleaseError), client.managed_session("ddsp-run"):
        pass
    assert sum(1 for c in fake.calls if c[0] == "stop") == 3


def test_sigint_inside_managed_session_releases_vm(fake: FakeColab) -> None:
    client = make_client(fake)
    previous = signal.getsignal(signal.SIGINT)
    with pytest.raises(cc.ColabInterrupted), client.managed_session("ddsp-run"):
        os.kill(os.getpid(), signal.SIGINT)
    assert fake.sessions == {}
    assert signal.getsignal(signal.SIGINT) is previous


# --- transfers -------------------------------------------------------------------


@pytest.mark.parametrize("size", [0, 1000, (2 << 20) + 12345])
def test_upload_roundtrip_with_chunking(fake: FakeColab, tmp_path: Path, size: int) -> None:
    fake.sessions["ddsp-run"] = "L4"
    client = make_client(fake, chunk_size_mb=1)
    source = tmp_path / "blob.bin"
    source.write_bytes(os.urandom(size))
    result = client.upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin")
    assert result["parts"] == max(1, -(-size // (1 << 20)))
    remote = fake.local("/content/ddsp_in/blob.bin")
    assert remote.read_bytes() == source.read_bytes()
    assert sorted(p.name for p in remote.parent.iterdir()) == ["blob.bin"]  # parts removed


@pytest.mark.parametrize("first_failure", ["timeout_text", "timeout_expired"])
def test_warmup_kernel_retries_a_cold_kernel_with_a_short_idle_timeout(
    fake: FakeColab, first_failure: str
) -> None:
    original = fake.__call__
    exec_argv: list[list[str]] = []

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "exec":
            exec_argv.append(argv)
            if len(exec_argv) == 1:
                if first_failure == "timeout_expired":
                    raise subprocess.TimeoutExpired(cmd="colab exec", timeout=timeout)
                return 0, "[colab] Timeout waiting for output\n", ""
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner)
    client.warmup_kernel("ddsp-run", idle_timeout=20.0, attempts=4)
    assert len(exec_argv) == 2
    assert [c[c.index("--timeout") + 1] for c in exec_argv] == ["20", "20"]
    assert client.sleeps == [3.0]  # type: ignore[attr-defined]


def test_transfer_helpers_use_bounded_idle_timeouts(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-run"] = "L4"
    client = make_client(fake, chunk_size_mb=1)
    source = tmp_path / "blob.bin"
    source.write_bytes(b"x" * 1000)
    client.upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin")
    remote = fake.root / "content" / "ddsp_out"
    remote.mkdir(parents=True)
    (remote / "run_manifest.json").write_text("{}", encoding="utf-8")
    client.download_tree("ddsp-run", "/content/ddsp_out", tmp_path / "tree")
    exec_timeouts = [c[c.index("--timeout") + 1] for c in fake.calls if c[0] == "exec"]
    # upload: prepare, finalize (assemble), cleanup; tree: archive, cleanup. The small
    # archive is fetched with one direct `download` (no chunk-split prepare roundtrip).
    assert exec_timeouts[:3] == ["30", "60", "30"]
    assert exec_timeouts[3:] == ["60", "30"]
    assert "600" not in exec_timeouts


def test_prepare_download_retries_after_creating_the_stage_but_losing_the_reply(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-run"] = "L4"
    payload = os.urandom((2 << 20) + 7)
    remote = fake.local("/content/ddsp_out/out.bin")
    remote.parent.mkdir(parents=True)
    remote.write_bytes(payload)
    original = fake.__call__
    exec_calls = 0

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        nonlocal exec_calls
        argv = list(argv)
        if argv[5] == "exec":
            exec_calls += 1
            if exec_calls == 1:
                original(argv, timeout, env)  # attempt 1 really creates the private stage
                return 0, "[colab] Timeout waiting for output\n", ""
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner, chunk_size_mb=1)
    dest = tmp_path / "out.bin"
    result = client.download_file("ddsp-run", "/content/ddsp_out/out.bin", dest)
    assert dest.read_bytes() == payload
    assert result["parts"] == 3
    assert exec_calls == 3  # prepare, retried prepare, cleanup
    assert client.sleeps == [3.0]  # type: ignore[attr-defined]
    assert not list((fake.root / "content").glob(".ddsp_xfer_*"))


@pytest.mark.parametrize(
    "error",
    [
        _SSL_EOF,
        "RuntimeError: Connection was lost.",
        "WebSocketConnectionClosedException: Connection is already closed.",
    ],
)
def test_remote_helper_retries_a_transient_disconnect(fake: FakeColab, tmp_path: Path, error: str) -> None:
    fake.sessions["ddsp-run"] = "L4"
    source = tmp_path / "blob.bin"
    source.write_bytes(b"x" * 1000)
    original = fake.__call__
    exec_calls = 0

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        nonlocal exec_calls
        argv = list(argv)
        if argv[5] == "exec":
            exec_calls += 1
            if exec_calls == 1:
                return 1, "", error
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner)
    result = client.upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin")
    assert result["size"] == 1000
    assert fake.local("/content/ddsp_in/blob.bin").read_bytes() == b"x" * 1000
    assert exec_calls == 4  # failed prepare, retried prepare, finalize, cleanup
    assert client.sleeps == [3.0]  # type: ignore[attr-defined]


def test_remote_helper_never_retries_authentication_failures(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-run"] = "L4"
    source = tmp_path / "blob.bin"
    source.write_bytes(b"x" * 1000)
    original = fake.__call__
    exec_calls = 0

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        nonlocal exec_calls
        argv = list(argv)
        if argv[5] == "exec":
            exec_calls += 1
            return 1, "", "HTTP 401 Unauthorized: invalid_grant"
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner)
    with pytest.raises(cc.ColabTransferError, match="remote helper failed"):
        client.upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin")
    assert exec_calls == 1
    assert client.sleeps == []  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "error",
    [
        _SSL_EOF,
        _SSL_EOF_WITH_PROXY_QUERY,
        "[colab] Upload failed: ('Connection aborted.', BrokenPipeError(32, 'Broken pipe'))",
    ],
    ids=["tls-eof", "tls-eof-with-proxy-query", "broken-pipe"],
)
def test_upload_chunk_retries_a_transient_proxy_failure(
    fake: FakeColab, tmp_path: Path, error: str
) -> None:
    fake.sessions["ddsp-run"] = "L4"
    payload = os.urandom((2 << 20) + 7)
    source = tmp_path / "blob.bin"
    source.write_bytes(payload)
    original = fake.__call__
    requested_parts: list[str] = []

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "upload":
            requested_parts.append(Path(argv[-1]).name)
            if len(requested_parts) == 2:
                fake.local(argv[-1]).write_bytes(b"partial")
                return 1, "", error
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner, chunk_size_mb=1)
    result = client.upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin")
    assert result["parts"] == 3
    assert fake.local("/content/ddsp_in/blob.bin").read_bytes() == payload
    assert requested_parts == ["part00000", "part00001", "part00001", "part00002"]
    assert client.sleeps == [3.0]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "error",
    [
        _SSL_EOF,
        "[colab] Download failed: 503 Server Error: Service Unavailable for url: "
        f"https://example.invalid{_PROXY_CONTENTS_URL}",
    ],
    ids=["tls-eof", "http-503"],
)
def test_download_chunk_retries_a_transient_proxy_failure(
    fake: FakeColab, tmp_path: Path, error: str
) -> None:
    fake.sessions["ddsp-run"] = "L4"
    payload = os.urandom((2 << 20) + 7)
    remote = fake.local("/content/ddsp_out/out.bin")
    remote.parent.mkdir(parents=True)
    remote.write_bytes(payload)
    original = fake.__call__
    requested_parts: list[str] = []

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "download":
            requested_parts.append(Path(argv[-2]).name)
            if len(requested_parts) == 2:
                Path(argv[-1]).write_bytes(b"partial")
                return 1, "", error
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner, chunk_size_mb=1)
    dest = tmp_path / "out.bin"
    result = client.download_file("ddsp-run", "/content/ddsp_out/out.bin", dest)
    assert dest.read_bytes() == payload
    assert result["parts"] == 3
    assert requested_parts == ["part00000", "part00001", "part00001", "part00002"]
    assert client.sleeps == [3.0]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "error", ["HTTP 401 Unauthorized: invalid_grant", f"HTTP 403 Forbidden: {_PROXY_CONTENTS_URL}"]
)
def test_transfer_chunks_never_retry_authentication_failures(
    fake: FakeColab, tmp_path: Path, error: str
) -> None:
    fake.sessions["ddsp-run"] = "L4"
    source = tmp_path / "blob.bin"
    source.write_bytes(b"x" * 1000)
    original = fake.__call__
    upload_calls = 0

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        nonlocal upload_calls
        argv = list(argv)
        if argv[5] == "upload":
            upload_calls += 1
            return 1, "", error
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner)
    with pytest.raises(cc.ColabAuthError):
        client.upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin")
    assert upload_calls == 1
    assert client.sleeps == []  # type: ignore[attr-defined]


def test_upload_rejects_corrupt_chunk(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-run"] = "L4"
    fake.corrupt_upload_part = 1
    source = tmp_path / "blob.bin"
    source.write_bytes(os.urandom(3 << 20))
    with pytest.raises(cc.ColabTransferError, match="checksum"):
        make_client(fake, chunk_size_mb=1).upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin")
    assert list(fake.local("/content/ddsp_in/x").parent.iterdir()) == []  # no target, no parts


@pytest.mark.parametrize("size", [10, (2 << 20) + 7])
def test_download_roundtrip_with_chunking(fake: FakeColab, tmp_path: Path, size: int) -> None:
    fake.sessions["ddsp-run"] = "L4"
    remote = fake.local("/content/ddsp_out/out.tar")
    remote.parent.mkdir(parents=True)
    remote.write_bytes(os.urandom(size))
    dest = tmp_path / "local" / "out.tar"
    result = make_client(fake, chunk_size_mb=1).download_file("ddsp-run", "/content/ddsp_out/out.tar", dest)
    assert dest.read_bytes() == remote.read_bytes() and result["sha256"]
    assert sorted(p.name for p in remote.parent.iterdir()) == ["out.tar"]


def test_download_rejects_corrupt_chunk(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-run"] = "L4"
    fake.corrupt_download_part = 0
    remote = fake.local("/content/ddsp_out/out.tar")
    remote.parent.mkdir(parents=True)
    remote.write_bytes(os.urandom((2 << 20) + 1))
    dest = tmp_path / "local" / "out.tar"
    with pytest.raises(cc.ColabTransferError, match="part 0"):
        make_client(fake, chunk_size_mb=1).download_file("ddsp-run", "/content/ddsp_out/out.tar", dest)
    assert not dest.exists()
    assert list((tmp_path / "local").iterdir()) == []
    assert sorted(p.name for p in remote.parent.iterdir()) == ["out.tar"]  # remote parts cleaned


def test_download_missing_remote_file_fails_closed(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-run"] = "L4"
    with pytest.raises(cc.ColabTransferError, match="missing"):
        make_client(fake).download_file("ddsp-run", "/content/nope.bin", tmp_path / "x")


def test_download_cleans_the_chunk_stage_when_the_prepare_response_is_lost(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-run"] = "L4"
    client = make_client(fake)
    helpers: list[tuple[str, dict[str, Any]]] = []

    def remote_python(
        session: str, body: str, args: Any, *, deadline: float | None = None, **_kwargs: Any
    ) -> Any:
        helpers.append((body, dict(args)))
        if body is cc._PREPARE_DOWNLOAD:
            fake.local(f"/content/{args['stage_name']}").mkdir(parents=True)
            raise cc.ColabTransferError("remote helper failed: chunk response lost")
        return {"ok": True}

    client._remote_python = remote_python  # type: ignore[method-assign]
    with pytest.raises(cc.ColabTransferError, match="chunk response lost"):
        client.download_file("ddsp-run", "/content/ddsp_out/out.bin", tmp_path / "out.bin")
    assert len(helpers) == 2
    body, cleanup_args = helpers[1]
    assert body is cc._CLEANUP_PARTS
    assert cleanup_args == {"stage": f"/content/{helpers[0][1]['stage_name']}"}


def test_download_cleans_the_chunk_stage_even_after_the_work_deadline(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-run"] = "L4"
    now = [1000.0]
    client = make_client(fake, clock=lambda: now[0])
    helpers: list[tuple[str, dict[str, Any], float | None]] = []

    def remote_python(
        session: str, body: str, args: Any, *, deadline: float | None = None, **_kwargs: Any
    ) -> Any:
        helpers.append((body, dict(args), deadline))
        if body is cc._PREPARE_DOWNLOAD:
            fake.local(f"/content/{args['stage_name']}").mkdir(parents=True)
            raise cc.ColabTransferError("remote helper failed: chunk response lost")
        return {"ok": True}

    client._remote_python = remote_python  # type: ignore[method-assign]
    with pytest.raises(cc.ColabTransferError, match="chunk response lost"):
        client.download_file(
            "ddsp-run",
            "/content/ddsp_out/out.bin",
            tmp_path / "out.bin",
            deadline=now[0] - 1.0,  # the transfer already exhausted its work window
        )
    assert len(helpers) == 2
    body, cleanup_args, cleanup_deadline = helpers[1]
    assert body is cc._CLEANUP_PARTS
    assert cleanup_args == {"stage": f"/content/{helpers[0][1]['stage_name']}"}
    # A fresh bounded window, not the expired transfer deadline.
    assert cleanup_deadline is not None and cleanup_deadline > now[0]


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/x",
        "/content",
        "/content/",
        "/content/../etc/passwd",
        "/content/a/../../b",
        "content/x",
        "/content//x",
        "/content/a b",
        "/content/x/",
    ],
)
def test_remote_paths_must_stay_under_content(path: str) -> None:
    with pytest.raises(cc.ColabError):
        cc.validate_remote_path(path)


def test_invalid_session_names_are_rejected(fake: FakeColab) -> None:
    with pytest.raises(cc.ColabError):
        make_client(fake).status("Bad Name; rm -rf /")


# --- exec receipts ----------------------------------------------------------------


def _stream(fake: FakeColab, lines: list[str], receipt: Callable[[str], Any] | None, code: int = 0) -> Any:
    def runner(argv: Any, env: Any, on_line: Callable[[str], None], wall: float | None) -> int:
        argv = list(argv)
        assert argv[:6] == ["colab", "--auth", "oauth2", "--config", str(fake.sessions_file), "exec"]
        assert argv[argv.index("--timeout") + 1] == "600"
        nonce = argv[argv.index("--env") + 1].split("=", 1)[1]
        for line in lines:
            on_line(line)
        if receipt is not None:
            target = fake.local("/content/ddsp_out/colab_exec_result.json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(receipt(nonce)), encoding="utf-8")
        return code

    return runner


def _exec(fake: FakeColab, tmp_path: Path, runner: Any, **kwargs: Any) -> dict[str, Any]:
    fake.sessions["ddsp-run"] = "L4"
    script = tmp_path / "colab_entry.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    client = make_client(fake, stream_runner=runner, console=io.StringIO())
    kwargs.setdefault("require_manifest", False)
    return client.exec_script(
        "ddsp-run",
        script,
        idle_timeout_seconds=600,
        log_path=tmp_path / "logs" / "exec.log",
        result_remote_path="/content/ddsp_out/colab_exec_result.json",
        **kwargs,
    )


def test_exec_success_requires_ok_receipt_and_redacts_log(fake: FakeColab, tmp_path: Path) -> None:
    runner = _stream(
        fake,
        ["step 1", f"access {_YA29}", f"refresh {_REFRESH}"],
        lambda nonce: {"ok": True, "mode": "smoke", "nonce": nonce, "run_manifest_sha256": "a" * 64},
    )
    receipt = _exec(fake, tmp_path, runner)
    assert receipt["ok"] is True and receipt["mode"] == "smoke"
    log = (tmp_path / "logs" / "exec.log").read_text(encoding="utf-8")
    assert "step 1" in log and _YA29 not in log and _REFRESH not in log


def test_exec_exit_zero_with_failed_receipt_is_an_error(fake: FakeColab, tmp_path: Path) -> None:
    runner = _stream(
        fake,
        ["Traceback (most recent call last):", "RuntimeError: kaboom"],
        lambda nonce: {"ok": False, "nonce": nonce, "error": "RuntimeError: kaboom", "traceback_tail": "..."},
    )
    with pytest.raises(cc.ColabExecError, match="kaboom"):
        _exec(fake, tmp_path, runner)


def test_exec_exit_zero_without_receipt_is_an_error(fake: FakeColab, tmp_path: Path) -> None:
    with pytest.raises(cc.ColabExecError, match="receipt"):
        _exec(fake, tmp_path, _stream(fake, ["crashed silently"], None))


@pytest.mark.parametrize("ok", ["true", 1, None])
def test_exec_receipt_ok_must_be_literal_true(fake: FakeColab, tmp_path: Path, ok: Any) -> None:
    runner = _stream(fake, [], lambda nonce: {"ok": ok, "nonce": nonce})
    with pytest.raises(cc.ColabExecError):
        _exec(fake, tmp_path, runner)


def test_exec_rejects_stale_receipt(fake: FakeColab, tmp_path: Path) -> None:
    runner = _stream(fake, [], lambda nonce: {"ok": True, "nonce": "0" * 32})
    with pytest.raises(cc.ColabExecError, match="nonce"):
        _exec(fake, tmp_path, runner)


def test_exec_nonzero_exit_fails_even_with_ok_receipt(fake: FakeColab, tmp_path: Path) -> None:
    runner = _stream(fake, [], lambda nonce: {"ok": True, "nonce": nonce}, code=1)
    with pytest.raises(cc.ColabExecError, match="exited 1"):
        _exec(fake, tmp_path, runner)


def test_export_logs_is_redacted(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-run"] = "L4"
    out = make_client(fake).export_logs("ddsp-run", tmp_path / "exported" / "history.txt")
    text = out.read_text(encoding="utf-8")
    assert "abcdefgh12345678" not in text and "REDACTED" in text
    assert fake.calls[-1][:4] == ["log", "-s", "ddsp-run", "-o"]


# --- P0-1: release verification & signal safety ---------------------------------


def test_release_rejected_while_the_target_endpoint_still_lists_as_an_orphan(
    fake: FakeColab,
) -> None:
    """The old ``active_assignments <= len(sessions)`` heuristic accepted this leak."""
    fake.sessions["ddsp-run"] = "L4"
    fake.orphans = 1
    fake.orphan_endpoint = "https://vm-ddsp-run.example"
    client = make_client(fake)
    with pytest.raises(cc.ColabReleaseError, match="without the expected session name"):
        client.stop_session("ddsp-run", expected_endpoint="https://vm-ddsp-run.example", poll_seconds=0)
    assert client.sleeps == [0]  # type: ignore[attr-defined]


def test_release_accepts_an_unrelated_orphan_at_the_preflight_baseline(fake: FakeColab) -> None:
    fake.sessions["ddsp-run"] = "L4"
    fake.orphans = 1  # assigned to a different endpoint, counted in the baseline
    client = make_client(fake)
    assert client.stop_session(
        "ddsp-run",
        expected_endpoint="https://vm-ddsp-run.example",
        baseline_active=1,
        poll_seconds=0,
    )
    assert fake.sessions == {}


def test_stop_timeouts_are_retried_inside_the_loop(fake: FakeColab) -> None:
    fake.sessions["ddsp-run"] = "L4"
    fake.stop_timeouts = 1
    client = make_client(fake)
    assert client.stop_session("ddsp-run", poll_seconds=0)
    assert sum(1 for c in fake.calls if c[0] == "stop") == 2
    assert fake.sessions == {}


def test_stop_timeout_with_advancing_clock_still_retries_and_releases(fake: FakeColab) -> None:
    fake.sessions["ddsp-run"] = "L4"
    now = [1000.0]
    timeouts: list[float] = []
    pending_timeouts = [1]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        if list(argv)[5] == "stop":
            timeouts.append(timeout)
            if pending_timeouts:
                pending_timeouts.pop()
                now[0] += 20.0
                raise subprocess.TimeoutExpired(cmd="colab stop", timeout=timeout)
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner, clock=lambda: now[0])
    assert client.stop_session(
        "ddsp-run",
        expected_endpoint="https://vm-ddsp-run.example",
        baseline_active=1,
        attempts=3,
        poll_seconds=0,
        deadline=1060.0,
    )
    assert len(timeouts) == 2
    # The 60 s cleanup window is sliced per attempt (leaving budget for verification),
    # and a consumed attempt must not make the loop give up on the release proof.
    assert timeouts[0] == pytest.approx(15.0)
    assert timeouts[1] == pytest.approx(40.0 / 3.0)
    assert fake.sessions == {}


def test_second_sigint_during_release_is_ignored(fake: FakeColab) -> None:
    previous = signal.getsignal(signal.SIGINT)
    original_stop, original_usage = fake._cmd_stop, fake._cmd_usage
    state = {"stopped": False, "lagged": False}

    def stop(args: list[str]) -> tuple[int, str, str]:
        result = original_stop(args)
        state["stopped"] = True
        return result

    def usage(args: list[str]) -> tuple[int, str, str]:
        if state["stopped"] and not state["lagged"]:
            state["lagged"] = True
            return 0, "Current balance: 98.50 compute units\nUsage rate: 0.00/hr\nActive assignments: 1\n", ""
        return original_usage(args)

    fake._cmd_stop = stop  # type: ignore[method-assign]
    fake._cmd_usage = usage  # type: ignore[method-assign]

    def sleepy(_seconds: float) -> None:
        os.kill(os.getpid(), signal.SIGINT)  # a panicking operator during cleanup

    client = cc.ColabClient(
        sessions_file=fake.sessions_file, auth=fake.auth, runner=fake, sleep=sleepy, environ={}
    )
    with pytest.raises(cc.ColabInterrupted), client.managed_session("ddsp-run"):
        os.kill(os.getpid(), signal.SIGINT)
    assert fake.sessions == {}
    assert signal.getsignal(signal.SIGINT) is previous


# --- P0-2: unified CU / wall-clock lifetime --------------------------------------


def test_allocate_gpu_with_budget_requires_planned_wall_minutes(fake: FakeColab) -> None:
    with pytest.raises(cc.ColabBudgetError, match="planned_wall_minutes"):
        make_client(fake).allocate_gpu("ddsp-run", budget=budget())
    assert not any(c[0] == "new" for c in fake.calls)


def test_sub_minimum_wall_plan_is_rejected_before_any_allocation(fake: FakeColab) -> None:
    with pytest.raises(cc.ColabBudgetError, match="below the minimum usable"):
        make_client(fake).allocate_gpu("ddsp-run", budget=budget(), planned_wall_minutes=5.0)
    assert not any(c[0] == "new" for c in fake.calls)


def test_post_allocation_budget_collapse_stops_the_vm_before_yield(fake: FakeColab) -> None:
    fake.rate_when_active = 1_000_000.0  # live rate makes the run unaffordable
    client = make_client(fake)
    session = client.managed_session("ddsp-run", budget=budget(), planned_wall_minutes=60)
    with pytest.raises(cc.ColabBudgetError, match="post-allocation"), session:
        raise AssertionError("an unaffordable VM must never be yielded")
    assert fake.sessions == {}
    assert any(c[0] == "stop" for c in fake.calls)


def test_managed_session_exposes_a_monotonic_deadline_with_cleanup_margin(fake: FakeColab) -> None:
    with make_client(fake).managed_session("ddsp-run", budget=budget(), planned_wall_minutes=60) as run:
        remaining = run.remaining_seconds()
        assert remaining is not None and 60 * 60 - 130 <= remaining <= 60 * 60 - 110
        assert run.remaining_seconds(now=run.deadline) == 0.0
    assert run.released and fake.sessions == {}


def test_exec_deadline_caps_the_stream_and_an_expired_deadline_aborts(
    fake: FakeColab, tmp_path: Path
) -> None:
    seen: dict[str, float | None] = {}

    def runner(argv: Any, env: Any, on_line: Callable[[str], None], wall: float | None) -> int:
        seen["wall"] = wall
        nonce = list(argv)[list(argv).index("--env") + 1].split("=", 1)[1]
        receipt = fake.local("/content/ddsp_out/colab_exec_result.json")
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({"ok": True, "nonce": nonce}), encoding="utf-8")
        return 0

    _exec(fake, tmp_path, runner, deadline=time.monotonic() + 30)
    assert seen["wall"] is not None and seen["wall"] <= 30
    with pytest.raises(cc.ColabExecError, match="deadline"):
        _exec(fake, tmp_path, runner, deadline=time.monotonic() - 1)
    assert seen["wall"] <= 30  # the expired call never reached the stream runner


def test_expired_deadline_blocks_upload_before_any_cli_call(fake: FakeColab, tmp_path: Path) -> None:
    source = tmp_path / "blob.bin"
    source.write_bytes(b"data")
    before = len(fake.calls)
    with pytest.raises(cc.ColabError, match="deadline"):
        make_client(fake).upload_file("ddsp-run", source, "/content/blob.bin", deadline=time.monotonic() - 1)
    assert len(fake.calls) == before


# --- P1-1: allocation retry/fallback discipline ----------------------------------


def test_retry_reconciles_a_server_side_success_instead_of_a_duplicate_new(fake: FakeColab) -> None:
    fake.new_refusal_but_creates = True
    fake.new_responses["L4"] = [(1, "Allocation refused (precondition failed) 412")]
    alloc = make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=1)
    assert len([c for c in fake.calls if c[0] == "new"]) == 1
    assert alloc.gpu == "L4" and alloc.attempts == ("L4",)
    assert fake.sessions == {"ddsp-run": "L4"}


def test_new_timeout_reconciles_a_server_side_success(fake: FakeColab) -> None:
    fake.new_timeout_after_create = True
    alloc = make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    assert len([c for c in fake.calls if c[0] == "new"]) == 1
    assert alloc.endpoint == "https://vm-ddsp-run.example"
    assert fake.sessions == {"ddsp-run": "L4"}


def test_ambiguous_new_timeout_never_falls_back_or_retries(fake: FakeColab) -> None:
    fake.new_timeout_before_create = True
    with pytest.raises(cc.ColabAllocationError, match=r"(?i)refusing to retry or fall back"):
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=1)
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_session_name_containing_412_does_not_make_a_tls_error_a_refusal(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [(1, "[ddsp-412-run] TLS handshake failed")]
    with pytest.raises(cc.ColabCliError, match="TLS handshake"):
        make_client(fake).allocate_gpu("ddsp-412-run", ("L4", "T4"))
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-412-run", "--gpu", "L4"]]


def test_live_rate_deadline_is_anchored_to_allocation_start(fake: FakeColab) -> None:
    fake.rate_when_active = 60.0
    now = [1000.0]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        command = list(argv)[5]
        result = original(argv, timeout, env)
        if command == "new":
            now[0] += 80.0  # allocation/setup latency before the post-allocation usage call
        return result

    client = make_client(fake, runner=runner, clock=lambda: now[0])
    allocation = client.allocate_gpu(
        "ddsp-run",
        ("L4",),
        budget=budget(max_run_cu=10.0, max_project_cu=100.0),
        planned_wall_minutes=60,
    )
    # Live rate 60 CU/h -> 10 CU buy exactly 600 s from allocation start (t=1000), not
    # 600 s from the later usage call (which would end at t=1680).
    assert allocation.session_deadline == pytest.approx(1600.0)
    assert fake.sessions == {"ddsp-run": "L4"}


def test_slow_post_allocation_usage_past_the_deadline_settles_from_verified_usage(
    fake: FakeColab,
) -> None:
    fake.rate_when_active = 60.0
    now = [1000.0]
    usage_calls = [0]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        command = list(argv)[5]
        result = original(argv, timeout, env)
        if command == "usage":
            usage_calls[0] += 1
            if usage_calls[0] == 2:  # post-allocation usage is 700 s late
                now[0] += 700.0
        return result

    client = make_client(fake, runner=runner, clock=lambda: now[0])
    with client.managed_session(
        "ddsp-run",
        budget=budget(max_run_cu=10.0, max_project_cu=100.0),
        planned_wall_minutes=10,
    ) as run:
        assert run.session_deadline == pytest.approx(1600.0)
        assert now[0] > run.session_deadline
    # The expired cleanup deadline must never suppress the emergency stop+verify, and the
    # already-verified post-stop usage must settle the reservation instead of a fresh query
    # (which would fail against the expired deadline and leave it unresolved).
    assert [c for c in fake.calls if c[0] == "stop"]
    assert fake.sessions == {} and run.released
    assert run.unresolved_endpoint is None
    assert run.balance_after == pytest.approx(98.5)
    assert run.cu_spent == pytest.approx(1.5)


def test_post_allocation_usage_timeout_past_the_deadline_still_emergency_stops(
    fake: FakeColab,
) -> None:
    now = [1000.0]
    usage_calls = [0]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        command = list(argv)[5]
        if command == "usage":
            usage_calls[0] += 1
            if usage_calls[0] == 2:  # post-allocation usage consumes the whole deadline
                now[0] += 700.0
                raise subprocess.TimeoutExpired(cmd="colab usage", timeout=timeout)
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner, clock=lambda: now[0])
    with pytest.raises(cc.ColabError) as caught:
        client.allocate_gpu(
            "ddsp-run",
            ("L4",),
            budget=budget(max_run_cu=10.0, max_project_cu=100.0),
            planned_wall_minutes=10,
        )
    # `_stop_quietly` must open a fresh bounded window; the expired session deadline must
    # not suppress the stop of a VM that is already billing.
    assert [c for c in fake.calls if c[0] == "stop"]
    assert fake.sessions == {}
    stop_index = next(i for i, call in enumerate(fake.calls) if call[0] == "stop")
    assert any(call[0] in {"sessions", "usage"} for call in fake.calls[stop_index + 1 :])
    # The verified release is carried on the exception so the CLI can settle it as
    # released (actual balance) instead of charging an unresolved reservation.
    receipt = caught.value.colab_release_receipt  # type: ignore[attr-defined]
    assert receipt["released"] is True
    assert receipt["gpu"] == "L4"
    assert receipt["endpoint"] == "https://vm-ddsp-run.example"
    assert receipt["balance_after"] == pytest.approx(98.5)
    assert receipt["cu_spent"] == pytest.approx(1.5)
    assert receipt["rate_per_hr"] == pytest.approx(0.0)


def test_transient_ownership_probe_failure_is_retried_before_stopping(fake: FakeColab) -> None:
    fake.sessions["ddsp-run"] = "L4"
    client = make_client(fake)
    probes = [0]
    real_list = client.list_sessions

    def list_sessions(*, deadline: float | None = None, allow_protect_failure: bool = False) -> list[Any]:
        probes[0] += 1
        if probes[0] == 1:
            raise cc.ColabCliError("transient sessions failure")
        return real_list(deadline=deadline, allow_protect_failure=allow_protect_failure)

    client.list_sessions = list_sessions  # type: ignore[method-assign]
    assert client.stop_session(
        "ddsp-run",
        expected_endpoint="https://vm-ddsp-run.example",
        attempts=3,
        poll_seconds=0,
    )
    assert probes[0] >= 2
    assert [c for c in fake.calls if c[0] == "stop"]
    assert fake.sessions == {}


def test_transient_ownership_timeout_is_retried_before_stopping(fake: FakeColab) -> None:
    fake.sessions["ddsp-run"] = "L4"
    fake.sessions_failures = 1
    client = make_client(fake)
    assert client.stop_session(
        "ddsp-run",
        expected_endpoint="https://vm-ddsp-run.example",
        attempts=3,
        poll_seconds=0,
    )
    assert fake.sessions == {}
    assert [c for c in fake.calls if c[0] == "stop"]


def test_stop_with_an_empty_ownership_listing_never_calls_colab_stop(fake: FakeColab) -> None:
    client = make_client(fake)
    assert client.stop_session(
        "ddsp-run",
        expected_endpoint="https://vm-ddsp-run.example",
        attempts=1,
    )
    # The expected VM is already absent: a name-only `colab stop` could kill a same-name
    # replacement, so release is proven from usage instead.
    assert not [c for c in fake.calls if c[0] == "stop"]
    assert client.last_verified_usage is not None
    assert client.last_verified_usage.active_assignments == 0


def test_baseline_stop_with_an_empty_ownership_listing_never_calls_colab_stop(
    fake: FakeColab,
) -> None:
    client = make_client(fake)
    assert client.stop_session("ddsp-run", baseline_endpoints=frozenset(), attempts=1)
    assert not [c for c in fake.calls if c[0] == "stop"]
    assert client.last_verified_usage is not None


def test_unpinned_stop_with_an_empty_listing_never_calls_colab_stop(fake: FakeColab) -> None:
    client = make_client(fake)
    # With no endpoint/baseline identity at all, the listing itself is still the gate:
    # a name-only `colab stop -s` must not run when the server has no such row.
    assert client.stop_session("ddsp-run", attempts=1)
    assert not [c for c in fake.calls if c[0] == "stop"]
    assert client.last_verified_usage is not None
    assert client.last_verified_usage.active_assignments == 0


def test_unpinned_stop_issues_colab_stop_only_for_a_listed_row(fake: FakeColab) -> None:
    fake.sessions["ddsp-run"] = "L4"
    client = make_client(fake)
    assert client.stop_session("ddsp-run", attempts=1)
    assert fake.sessions == {}
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]]


def test_unpinned_stop_refuses_a_blank_endpoint(fake: FakeColab) -> None:
    client = make_client(fake)
    client.list_sessions = lambda **kwargs: [  # type: ignore[method-assign]
        SimpleNamespace(name="ddsp-run", endpoint="", hardware="L4", is_orphan=False)
    ]
    with pytest.raises(cc.ColabReleaseError, match="non-empty endpoint"):
        client.stop_session("ddsp-run", attempts=1)
    assert not [c for c in fake.calls if c[0] == "stop"]


def test_unpinned_stop_refuses_multiple_rows_for_the_same_name(fake: FakeColab) -> None:
    client = make_client(fake)
    client.list_sessions = lambda **kwargs: [  # type: ignore[method-assign]
        SimpleNamespace(name="ddsp-run", endpoint="https://a.example", hardware="L4", is_orphan=False),
        SimpleNamespace(name="ddsp-run", endpoint="https://b.example", hardware="L4", is_orphan=False),
    ]
    with pytest.raises(cc.ColabReleaseError, match="exactly one listed row"):
        client.stop_session("ddsp-run", attempts=1)
    assert not [c for c in fake.calls if c[0] == "stop"]


def test_reconcile_retries_a_transient_listing_timeout_after_new(fake: FakeColab) -> None:
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        command = list(argv)[5]
        result = original(argv, timeout, env)
        if command == "new":
            fake.sessions_failures = 1  # first post-new listing times out
        return result

    client = make_client(fake, runner=runner)
    allocation = client.allocate_gpu("ddsp-run", ("L4",))
    assert allocation.endpoint == "https://vm-ddsp-run.example"
    assert fake.sessions == {"ddsp-run": "L4"}
    assert client.sleeps == [2.0]  # type: ignore[attr-defined]


def test_reconcile_polls_delayed_visibility_instead_of_falling_back_to_t4(
    fake: FakeColab,
) -> None:
    """A VM that becomes visible two listings after `colab new` must still be adopted."""
    client = make_client(fake)
    pending = [0]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            pending[0] = 2  # the next two reconciliations see an empty listing
        return result

    client._runner = runner  # type: ignore[attr-defined]
    real_list = client.list_sessions

    def list_sessions(*, deadline: float | None = None, allow_protect_failure: bool = False) -> list[Any]:
        if pending[0] > 0:
            pending[0] -= 1
            return []
        return real_list(deadline=deadline, allow_protect_failure=allow_protect_failure)

    client.list_sessions = list_sessions  # type: ignore[method-assign]
    allocation = client.allocate_gpu("ddsp-run", ("L4", "T4"))
    assert allocation.gpu == "L4" and allocation.endpoint == "https://vm-ddsp-run.example"
    # Never issued a second `colab new` on T4 while the L4 endpoint was merely delayed.
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    assert fake.sessions == {"ddsp-run": "L4"}
    assert client.sleeps == [2.0, 2.0]  # type: ignore[attr-defined]


def test_empty_reconcile_listings_with_a_live_assignment_block_t4_fallback(
    fake: FakeColab,
) -> None:
    client = make_client(fake)
    new_calls: list[list[str]] = []
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        if list(argv)[5] == "new":
            new_calls.append(list(argv)[5:])
        return original(argv, timeout, env)

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = lambda **kwargs: []  # type: ignore[method-assign]
    client.usage = lambda **kwargs: cc.ColabUsage(100.0, 4.8, 1)  # type: ignore[method-assign]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=1)
    # Empty listings are not proof of release: a live assignment above the baseline
    # fails closed instead of trying T4.
    assert caught.value.unresolved_endpoint == "<unidentified active assignment>"
    assert caught.value.foreign_endpoint is None
    assert new_calls == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_blank_endpoint_foreign_row_blocks_t4_fallback(fake: FakeColab) -> None:
    client = make_client(fake)
    seen_new = [False]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            seen_new[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = (  # type: ignore[method-assign]
        lambda **kwargs: (
            [SimpleNamespace(name="?", endpoint="", hardware="T4", is_orphan=True)] if seen_new[0] else []
        )
    )
    client.usage = lambda **kwargs: cc.ColabUsage(100.0, 0.0, 0)  # type: ignore[method-assign]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"))
    # A blank-endpoint foreign row is still unresolved, never mistaken for "nothing new".
    assert caught.value.foreign_endpoint == "<unidentified endpoint>"
    assert caught.value.unresolved_endpoint is None
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_reconcile_stops_our_owner_but_never_records_a_foreign_endpoint(
    fake: FakeColab,
) -> None:
    client = make_client(fake)
    original = fake.__call__
    recorded: list[str] = []

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            fake.sessions["other-run"] = "T4"  # appears alongside ours during reconcile
        return result

    client._runner = runner  # type: ignore[attr-defined]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), on_endpoint=recorded.append)
    error = caught.value
    # The foreign endpoint is diagnostic only; the owned VM is the recoverable identity.
    assert error.unresolved_endpoint == "https://vm-ddsp-run.example"
    assert error.foreign_endpoint == "https://vm-other-run.example"
    # Our verified VM was stopped, and its owned endpoint (never the foreign one) was
    # persisted for recover.
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]]
    assert fake.sessions == {"other-run": "T4"}
    assert recorded == ["https://vm-ddsp-run.example"]
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_local_sessions_endpoint_is_captured_before_pruning_and_foreign_probe_polls(
    fake: FakeColab,
) -> None:
    """`colab sessions` prunes local entries; the pre-listing capture must survive it."""
    client = make_client(fake)
    recorded: list[str] = []
    hidden = [0]
    original_call = fake.__call__
    fake.new_responses = {"L4": [(1, "no capacity")]}
    fake.new_refusal_but_creates = True

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original_call(argv, timeout, env)
        if list(argv)[5] == "new":
            # colab-cli records the freshly created endpoint locally; the next
            # `colab sessions` (which also prunes) runs before Google lists it.
            fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
            fake.sessions_file.write_text(
                json.dumps({"ddsp-run": session_record("ddsp-run", "https://vm-ddsp-run.example")}),
                encoding="utf-8",
            )
            fake.sessions["other-run"] = "T4"
            hidden[0] = 1
        return result

    client._runner = runner  # type: ignore[attr-defined]
    real_list = client.list_sessions

    def list_sessions(*, deadline: float | None = None, allow_protect_failure: bool = False) -> list[Any]:
        rows = real_list(deadline=deadline, allow_protect_failure=allow_protect_failure)
        if hidden[0] > 0:
            hidden[0] -= 1
            rows = [row for row in rows if row.name != "ddsp-run"]
        return rows

    client.list_sessions = list_sessions  # type: ignore[method-assign]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), on_endpoint=recorded.append)
    error = caught.value
    # The first post-new probe was foreign-only; the owned row appeared on the second
    # probe and was still stopped/persisted with its captured identity.
    assert error.unresolved_endpoint == "https://vm-ddsp-run.example"
    assert error.foreign_endpoint == "https://vm-other-run.example"
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]]
    assert recorded == ["https://vm-ddsp-run.example"]
    # The fake CLI overwrites the sessions file on every call (like sync_sessions pruning),
    # so the persisted identity proves the capture happened before the first listing.
    assert json.loads(fake.sessions_file.read_text(encoding="utf-8")) == {}
    assert fake.sessions == {"other-run": "T4"}


def test_pruned_orphan_row_matching_the_captured_endpoint_is_never_adopted(fake: FakeColab) -> None:
    """A ``[?]`` row matching only the local endpoint is not proof of session ownership."""
    client = make_client(fake)
    recorded: list[str] = []
    original = fake.__call__
    seen_new = [False]
    fake.new_responses = {"L4": [(1, "no capacity")]}
    fake.new_refusal_but_creates = True

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            seen_new[0] = True
            fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
            fake.sessions_file.write_text(
                json.dumps({"ddsp-run": session_record("ddsp-run", "https://vm-ddsp-run.example")}),
                encoding="utf-8",
            )
        return result

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if not seen_new[0]:
            return []
        return [
            SimpleNamespace(name="?", endpoint="https://vm-ddsp-run.example", hardware="L4", is_orphan=True)
        ]

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    client.usage = lambda **_kwargs: cc.ColabUsage(100.0, 0.0, 1)  # type: ignore[method-assign]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), on_endpoint=recorded.append)
    # Fail closed on the captured identity instead of adopting/running a pruned `[?]`.
    assert caught.value.unresolved_endpoint == "https://vm-ddsp-run.example"
    assert caught.value.foreign_endpoint is None
    assert recorded == ["https://vm-ddsp-run.example"]
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    # A pruned owned endpoint may now be addressed through its restored local mapping.
    # (This fake keeps reporting the orphan, so release cannot be proven and each stop
    # attempt is followed by an unsuccessful verification.)
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]] * 3
    assert getattr(caught.value, "colab_release_receipt", None) is None


def test_pruned_orphan_row_matching_the_captured_endpoint_is_torn_down_when_release_is_proven(
    fake: FakeColab,
) -> None:
    """The restored local mapping lets a pruned ``[?] A`` row be stopped, never adopted."""
    client = make_client(fake)
    recorded: list[str] = []
    original = fake.__call__
    owned = [False]
    stopped_with_mapping: list[dict[str, Any]] = []
    fake.new_responses = {"L4": [(1, "no capacity")]}
    fake.new_refusal_but_creates = True

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        if argv[5] == "stop":
            # `colab stop` reads the private mapping; capture it before the fake's
            # sync_sessions-like pruning clears the file for this call.
            stopped_with_mapping.append(json.loads(fake.sessions_file.read_text(encoding="utf-8")))
        result = original(argv, timeout, env)
        if argv[5] == "new":
            owned[0] = True
            fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
            fake.sessions_file.write_text(
                json.dumps({"ddsp-run": session_record("ddsp-run", "https://vm-ddsp-run.example")}),
                encoding="utf-8",
            )
            # The server shows the fresh assignment only as an unnamed row, and the
            # listing probe below prunes the local mapping (colab-cli 0.8.0).
            fake.sessions.pop("ddsp-run", None)
            fake.orphans = 1
            fake.orphan_endpoint = "https://vm-ddsp-run.example"
        elif argv[5] == "stop":
            owned[0] = False
            fake.orphans = 0
        return result

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if not owned[0]:
            return []
        # `colab sessions` prunes the private mapping on every probe (colab-cli 0.8.0).
        fake.sessions_file.write_text("{}", encoding="utf-8")
        return [
            SimpleNamespace(name="?", endpoint="https://vm-ddsp-run.example", hardware="L4", is_orphan=True)
        ]

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), on_endpoint=recorded.append)
    # The owned endpoint is torn down, but it was never adopted and fallback stays blocked.
    assert caught.value.unresolved_endpoint == "https://vm-ddsp-run.example"
    assert caught.value.foreign_endpoint is None
    receipt = caught.value.colab_release_receipt  # type: ignore[attr-defined]
    assert receipt is not None and receipt["released"] is True
    assert recorded == ["https://vm-ddsp-run.example"]
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]]
    # The private mapping was restored before `colab stop` could read it.
    assert stopped_with_mapping == [{"ddsp-run": session_record("ddsp-run", "https://vm-ddsp-run.example")}]


def test_transient_blank_same_name_row_still_blocks_gpu_fallback(fake: FakeColab) -> None:
    """A blank same-name row on one probe must keep T4 fallback blocked after empty probes."""
    client = make_client(fake)
    fake.new_responses = {"L4": [(1, "no capacity")]}
    original = fake.__call__
    seen_new = [False]
    probes = [0]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            seen_new[0] = True
        return result

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if not seen_new[0]:
            return []
        probes[0] += 1
        if probes[0] == 1:
            return [SimpleNamespace(name="ddsp-run", endpoint="", hardware="L4", is_orphan=False)]
        # Later probes are empty and usage reports 0 assignments; the transient row
        # still proves an owned assignment may exist, so fallback must stay blocked.
        return []

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"))
    assert caught.value.unresolved_endpoint == "<unidentified owned endpoint>"
    assert caught.value.foreign_endpoint is None
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_same_name_replacement_endpoint_is_foreign_and_never_stopped(fake: FakeColab) -> None:
    """A same-name row advertising B != captured A must never be adopted or stopped."""
    client = make_client(fake)
    recorded: list[str] = []
    original = fake.__call__
    seen_new = [False]

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            seen_new[0] = True
            fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
            fake.sessions_file.write_text(
                json.dumps({"ddsp-run": session_record("ddsp-run", "https://vm-a.example")}),
                encoding="utf-8",
            )
        return result

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if not seen_new[0]:
            return []
        return [SimpleNamespace(name="ddsp-run", endpoint="https://vm-b.example", hardware="L4")]

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), on_endpoint=recorded.append)
    error = caught.value
    # The captured identity stays ours; the replacement is a foreign diagnostic.
    assert error.unresolved_endpoint == "https://vm-a.example"
    assert error.foreign_endpoint == "https://vm-b.example"
    assert recorded == ["https://vm-a.example"]
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    assert not [c for c in fake.calls if c[0] == "stop"]


def test_transient_foreign_row_still_blocks_fallback_after_empty_probes(fake: FakeColab) -> None:
    client = make_client(fake)
    seen_new = [False]
    probes = [0]
    original = fake.__call__
    fake.new_responses = {"L4": [(1, "no capacity")]}

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            seen_new[0] = True
        return result

    def list_sessions(**_kwargs: Any) -> list[Any]:
        if not seen_new[0]:
            return []
        probes[0] += 1
        if probes[0] == 1:
            return [SimpleNamespace(name="other-run", endpoint="https://vm-other.example", hardware="T4")]
        return []

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    client.usage = lambda **_kwargs: cc.ColabUsage(100.0, 0.0, 0)  # type: ignore[method-assign]
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"))
    # A foreign row seen on any probe keeps retry/T4 fallback blocked even when the later
    # listings are empty and usage shows no active assignment.
    assert caught.value.unresolved_endpoint is None
    assert caught.value.foreign_endpoint == "https://vm-other.example"
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_sessions_file_fifo_does_not_block_local_endpoint_capture(fake: FakeColab) -> None:
    client = make_client(fake)
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(fake.sessions_file)
    result: list[str | None] = []
    thread = threading.Thread(
        target=lambda: result.append(client._read_local_session_endpoint("ddsp-run")),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result == [None]


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([SimpleNamespace(name="ddsp-run", endpoint="", hardware="L4")], id="blank"),
        pytest.param(
            [
                SimpleNamespace(name="ddsp-run", endpoint="https://vm-a.example", hardware="L4"),
                SimpleNamespace(name="ddsp-run", endpoint="https://vm-b.example", hardware="L4"),
            ],
            id="duplicate",
        ),
    ],
)
def test_adoption_requires_exactly_one_non_blank_owned_row(fake: FakeColab, rows: list[Any]) -> None:
    client = make_client(fake)
    seen_new = [False]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            seen_new[0] = True
        return result

    client._runner = runner  # type: ignore[attr-defined]
    client.list_sessions = (  # type: ignore[method-assign]
        lambda **_kwargs: list(rows) if seen_new[0] else []
    )
    with pytest.raises(cc.ColabAllocationError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"))
    assert caught.value.unresolved_endpoint == "<unidentified owned endpoint>"
    assert caught.value.foreign_endpoint is None
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    assert not [c for c in fake.calls if c[0] == "stop"]


def test_stop_refuses_conflicting_same_name_rows_even_with_the_expected_endpoint(
    fake: FakeColab,
) -> None:
    client = make_client(fake)
    client.list_sessions = lambda **_kwargs: [  # type: ignore[method-assign]
        SimpleNamespace(name="ddsp-run", endpoint="https://vm-expected.example", hardware="L4"),
        SimpleNamespace(name="ddsp-run", endpoint="https://vm-conflict.example", hardware="L4"),
    ]
    with pytest.raises(cc.ColabReleaseError, match="conflicting/ambiguous") as caught:
        client.stop_session(
            "ddsp-run",
            expected_endpoint="https://vm-expected.example",
            poll_seconds=0,
        )
    assert caught.value.unresolved_endpoint == "https://vm-expected.example"
    assert not [c for c in fake.calls if c[0] == "stop"]


def test_baseline_stop_refuses_a_blank_endpoint(fake: FakeColab) -> None:
    client = make_client(fake)
    client.list_sessions = lambda **_kwargs: [  # type: ignore[method-assign]
        SimpleNamespace(name="ddsp-run", endpoint="", hardware="L4")
    ]
    with pytest.raises(cc.ColabReleaseError, match="non-empty, newly allocated endpoint"):
        client.stop_session(
            "ddsp-run",
            baseline_endpoints=frozenset({"https://pre-existing.example"}),
            poll_seconds=0,
        )
    assert not [c for c in fake.calls if c[0] == "stop"]


def test_local_permission_error_after_new_releases_the_vm_without_t4_fallback(
    fake: FakeColab,
) -> None:
    fail_once = [False]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original(argv, timeout, env)
        if list(argv)[5] == "new":
            fail_once[0] = True  # `_protect_sessions_file()` fails once after the VM exists
        return result

    client = make_client(fake, runner=runner)
    real_protect = client._protect_sessions_file

    def protect(allow_chmod_failure: bool = False) -> None:
        if fail_once[0]:
            fail_once[0] = False
            raise PermissionError("sessions file is not writable")
        real_protect(allow_chmod_failure=allow_chmod_failure)

    client._protect_sessions_file = protect  # type: ignore[method-assign]
    with pytest.raises(PermissionError) as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=1)
    # The local error after a successful `colab new` must reconcile + stop the VM and
    # never fall back to a second accelerator.
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]]
    assert fake.sessions == {}
    receipt = caught.value.colab_release_receipt  # type: ignore[attr-defined]
    assert receipt["released"] is True
    assert receipt["endpoint"] == "https://vm-ddsp-run.example"


def test_persistent_chmod_failure_still_reconciles_and_releases_the_vm(
    fake: FakeColab, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail = [False]
    original_call = fake.__call__
    original_chmod = os.chmod

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        result = original_call(argv, timeout, env)
        if list(argv)[5] == "new":
            fail[0] = True  # chmod 0600 starts failing persistently after the VM exists
        return result

    def chmod(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
        if fail[0] and int(mode) == 0o600:
            raise PermissionError("chmod denied")
        original_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", chmod)
    client = make_client(fake, runner=runner)
    with pytest.raises(PermissionError, match="chmod denied") as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=1)
    # The emergency reconcile/stop path still sees listings and issues `colab stop`;
    # the persistent local error never strands the billing VM or triggers T4 fallback.
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    assert [c for c in fake.calls if c[0] == "stop"] == [["stop", "-s", "ddsp-run"]]
    assert fake.sessions == {}
    receipt = caught.value.colab_release_receipt  # type: ignore[attr-defined]
    assert receipt["released"] is True
    assert receipt["endpoint"] == "https://vm-ddsp-run.example"


def test_protect_sessions_file_rejects_a_symlink_even_when_chmod_failures_are_tolerated(
    fake: FakeColab, tmp_path: Path
) -> None:
    client = make_client(fake)
    target = tmp_path / "real_sessions.json"
    target.write_text("{}", encoding="utf-8")
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    fake.sessions_file.symlink_to(target)
    with pytest.raises(cc.ColabSecurityError, match="symlink"):
        client._protect_sessions_file(allow_chmod_failure=True)


def test_endpoint_persistence_failure_stops_the_vm_and_attaches_release_proof(
    fake: FakeColab,
) -> None:
    client = make_client(fake)

    def fail_to_record(_endpoint: str) -> None:
        raise RuntimeError("state ledger is not writable")

    with pytest.raises(RuntimeError, match="state ledger is not writable") as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), on_endpoint=fail_to_record)
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]
    assert fake.sessions == {}
    receipt = caught.value.colab_release_receipt  # type: ignore[attr-defined]
    assert receipt["released"] is True
    assert receipt["endpoint"] == "https://vm-ddsp-run.example"


def test_caller_balance_snapshot_anchors_the_release_receipt(fake: FakeColab) -> None:
    client = make_client(fake)
    # Live admission still sees 100 CU; the caller-reserved snapshot is authoritative for
    # receipts/settlement so `cu_spent` agrees with the persisted ledger.
    allocation = client.allocate_gpu(
        "ddsp-run",
        ("L4",),
        budget=budget(),
        planned_wall_minutes=60,
        balance_before=130.0,
    )
    assert allocation.balance_before == 130.0
    assert client._stop_quietly(
        "ddsp-run",
        expected_endpoint=allocation.endpoint,
        baseline_active=0,
    )
    receipt = client._release_receipt(
        gpu=allocation.gpu,
        endpoint=allocation.endpoint,
        balance_before=allocation.balance_before,
    )
    assert receipt is not None and receipt["released"] is True
    assert fake.balance == pytest.approx(98.5)
    assert receipt["cu_spent"] == pytest.approx(130.0 - 98.5)


def test_tls_traceback_line_412_never_triggers_a_t4_fallback(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [
        (
            1,
            'Traceback (most recent call last):\n  File "alloc.py", line 412, in <module>\n'
            "ssl.SSLError: TLS handshake failed",
        )
    ]
    with pytest.raises(cc.ColabCliError, match="TLS handshake"):
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_sigint_during_reconciliation_stops_the_vm_and_never_enters_the_stage(fake: FakeColab) -> None:
    original = fake.__call__
    created = {"done": False}

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        command = list(argv)[5]
        result = original(argv, timeout, env)
        if command == "new":
            created["done"] = True
        elif command == "sessions" and created["done"]:
            os.kill(os.getpid(), signal.SIGINT)
        return result

    client = make_client(fake, runner=runner)
    entered = False
    with pytest.raises(KeyboardInterrupt), client.managed_session("ddsp-run") as _run:
        entered = True
    assert entered is False
    assert any(c[0] == "stop" for c in fake.calls)
    assert fake.sessions == {}


def test_stop_retry_refuses_a_replacement_endpoint_under_the_same_name(fake: FakeColab) -> None:
    fake.sessions["ddsp-run"] = "L4"
    fake.stop_timeouts = 1
    original = fake.__call__
    stop_calls = [0]
    listing_after_stop: list[bool] = []

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        command = list(argv)[5]
        if command == "stop":
            stop_calls[0] += 1
            listing_after_stop.append(True)
        return original(argv, timeout, env)

    def list_sessions(*, deadline: float | None = None, allow_protect_failure: bool = False) -> list[Any]:
        if listing_after_stop:
            return [SimpleNamespace(name="ddsp-run", endpoint="https://replacement.example", hardware="L4")]
        return [SimpleNamespace(name="ddsp-run", endpoint="https://vm-ddsp-run.example", hardware="L4")]

    client = make_client(fake, runner=runner)
    client.list_sessions = list_sessions  # type: ignore[method-assign]
    with pytest.raises(cc.ColabReleaseError, match="conflicting/ambiguous"):
        client.stop_session(
            "ddsp-run",
            expected_endpoint="https://vm-ddsp-run.example",
            attempts=3,
            poll_seconds=0,
        )
    assert stop_calls == [1]


def test_budget_max_alloc_retries_overrides_the_argument(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [(1, "Allocation refused (precondition failed) 412")]
    alloc = make_client(fake).allocate_gpu(
        "ddsp-run",
        ("L4", "T4"),
        max_alloc_retries=5,
        budget=budget(max_alloc_retries=0),
        planned_wall_minutes=60,
    )
    assert alloc.attempts == ("L4", "T4")


@pytest.mark.parametrize(
    "message",
    ["HTTP 400 Bad Request", "backend unavailable", "rate limited, try later"],
)
def test_generic_errors_never_fall_back_to_another_gpu(fake: FakeColab, message: str) -> None:
    fake.new_responses["L4"] = [(1, message)]
    with pytest.raises(cc.ColabCliError):
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    assert len([c for c in fake.calls if c[0] == "new"]) == 1


def test_explicit_accelerator_unavailable_still_falls_back(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [(1, "accelerator L4 is temporarily unavailable")]
    alloc = make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=0)
    assert alloc.gpu == "T4"


#: Real ``colab-cli 0.8.0`` output: a Rich traceback box whose source gutter carries
#: ``TOKEN``/``401``/``403`` fragments, followed by the actual HTTP 503 exception.
_REAL_RICH_TRACEBACK = (
    "╭──────────────────────────── Traceback (most recent call last) ────────────────────────────╮\n"
    "│ /usr/local/lib/python3.11/dist-packages/colab_cli/client.py:403 in _issue_request          │\n"
    "│                                                                                            │\n"
    "│   401 │   def _issue_request(self, method, url):                                           │\n"
    '│   403 │       headers = {COLAB_XSRF_TOKEN_HEADER["key"]: xsrf_token}                      │\n'
    "│ ❱ 403 │       return self._session.request(method, url, headers=headers)                   │\n"
    "╰────────────────────────────────────────────────────────────────────────────────────────────╯\n"
    "ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign"
    "?nbh=1abcdef234567890&variant=GPU&accelerator=L4: Service Unavailable"
)


def test_real_rich_traceback_503_is_a_refusal_and_falls_back_to_t4(fake: FakeColab) -> None:
    fake.new_responses["L4"] = [(1, _REAL_RICH_TRACEBACK)]
    client = make_client(fake)
    assert cc.is_auth_error(_REAL_RICH_TRACEBACK) is False
    assert cc.is_allocation_refusal(_REAL_RICH_TRACEBACK) is True
    alloc = client.allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=0)
    assert alloc.gpu == "T4"
    assert fake.sessions == {"ddsp-run": "T4"}


def test_clean_zero_assignment_refusals_attach_a_zero_spend_release_receipt(fake: FakeColab) -> None:
    refusal = (1, "[colab] Allocation refused: no capacity")
    fake.new_responses = {"L4": [refusal], "T4": [refusal]}
    with pytest.raises(cc.ColabAllocationError, match="all accelerators refused") as excinfo:
        make_client(fake).allocate_gpu(
            "ddsp-run",
            ("L4", "T4"),
            max_alloc_retries=0,
            budget=budget(max_alloc_retries=0),
            planned_wall_minutes=60,
            balance_before=100.0,
        )
    receipt = excinfo.value.colab_release_receipt  # type: ignore[attr-defined]
    assert receipt is not None
    assert receipt["released"] is True
    assert receipt["endpoint"] is None
    assert receipt["balance_after"] == 100.0
    assert receipt["cu_spent"] == 0.0


def test_post_allocation_usage_failure_stops_the_new_vm(fake: FakeColab) -> None:
    original = fake._cmd_usage

    def flaky(args: list[str]) -> tuple[int, str, str]:
        if fake.sessions:
            return 1, "", "[colab] usage unavailable"
        return original(args)

    fake._cmd_usage = flaky  # type: ignore[method-assign]
    with pytest.raises(cc.ColabCliError):
        make_client(fake).allocate_gpu("ddsp-run")
    assert fake.sessions == {}


# --- P1-2: transfer containment & cleanup ----------------------------------------


def test_remote_helpers_refuse_symlink_escapes_for_download(fake: FakeColab, tmp_path: Path) -> None:
    outside = fake.root.parent / "outside"
    outside.mkdir()
    (outside / "secret.bin").write_bytes(b"x")
    fake.local("/content/link").symlink_to(outside)
    fake.sessions["ddsp-run"] = "L4"
    with pytest.raises(cc.ColabTransferError, match="escapes"):
        make_client(fake).download_file("ddsp-run", "/content/link/secret.bin", tmp_path / "x")


def test_remote_helpers_refuse_symlink_escapes_for_upload(fake: FakeColab, tmp_path: Path) -> None:
    outside = fake.root.parent / "outside"
    outside.mkdir()
    fake.local("/content/link").symlink_to(outside)
    fake.sessions["ddsp-run"] = "L4"
    source = tmp_path / "blob.bin"
    source.write_bytes(b"data")
    with pytest.raises(cc.ColabTransferError, match="escapes"):
        make_client(fake).upload_file("ddsp-run", source, "/content/link/blob.bin")


def test_transfer_staging_directories_are_always_cleaned(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-run"] = "L4"
    fake.corrupt_upload_part = 0
    source = tmp_path / "blob.bin"
    source.write_bytes(os.urandom(2 << 20))
    with pytest.raises(cc.ColabTransferError):
        make_client(fake, chunk_size_mb=1).upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin")
    content_root = fake.local("/content/x").parent
    assert not [p for p in content_root.iterdir() if p.name.startswith(".ddsp_xfer_")]


# --- P1-3: credential / history protection ---------------------------------------


def test_sessions_file_must_live_in_a_gitignored_location() -> None:
    with pytest.raises(cc.ColabError, match="colab_sessions"):
        cc.ColabClient(sessions_file="/opt/ddsp/config.json", runner=lambda *a: (0, "", ""))


def test_sessions_file_symlink_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "colab_sessions.json"
    target.write_text("{}", encoding="utf-8")
    link_dir = tmp_path / "linkdir"
    link_dir.mkdir()
    link = link_dir / "colab_sessions.json"
    link.symlink_to(target)
    with pytest.raises(cc.ColabError, match="symlink"):
        cc.ColabClient(sessions_file=link, runner=lambda *a: (0, "", ""))


def test_sessions_file_wrong_owner_is_rejected_before_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = tmp_path / "colab_sessions.json"
    sessions.write_text("{}", encoding="utf-8")
    calls: list[Any] = []

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        calls.append(argv)
        return 0, "", ""

    client = cc.ColabClient(sessions_file=sessions, runner=runner, environ={})
    actual = os.getuid()
    monkeypatch.setattr(cc.os, "getuid", lambda: actual + 1)
    with pytest.raises(cc.ColabSecurityError, match="owned by the current user"):
        client.list_sessions()
    assert calls == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="mkfifo is unavailable")
def test_sessions_file_fifo_is_rejected_before_both_runners(fake: FakeColab, tmp_path: Path) -> None:
    calls: list[Any] = []
    streamed: list[Any] = []

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        calls.append(argv)
        return 0, "", ""

    def stream_runner(argv: Any, env: Any, on_line: Callable[[str], None], wall: float | None) -> int:
        streamed.append(argv)
        return 0

    client = make_client(fake, runner=runner, stream_runner=stream_runner, console=io.StringIO())
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    fake.sessions_file.unlink(missing_ok=True)
    os.mkfifo(fake.sessions_file, 0o600)
    fake.sessions_file.chmod(0o600)
    with pytest.raises(cc.ColabSecurityError, match="regular file"):
        client.list_sessions()
    script = tmp_path / "colab_entry.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    with pytest.raises(cc.ColabSecurityError, match="regular file"):
        client.exec_script(
            "ddsp-run",
            script,
            idle_timeout_seconds=600,
            log_path=tmp_path / "logs" / "exec.log",
            result_remote_path="/content/ddsp_out/colab_exec_result.json",
            require_manifest=False,
        )
    assert calls == [] and streamed == []


def test_explicit_empty_environ_never_inherits_the_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DDSP_TEST_VISIBLE", "1")
    probe = [
        sys.executable,
        "-I",
        "-c",
        "import os;print(os.environ.get('DDSP_TEST_VISIBLE', ''))",
    ]
    code, out, _ = cc._default_runner(probe, 30, {})
    assert code == 0 and out.strip() == ""
    code, out, _ = cc._default_runner(probe, 30, None)
    assert code == 0 and out.strip() == "1"


def test_export_logs_is_written_private(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-run"] = "L4"
    out = make_client(fake).export_logs("ddsp-run", tmp_path / "exported" / "history.txt")
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


# --- P1-4: exec binding to code hash + run manifest -------------------------------


def _manifest_runner(
    fake: FakeColab, manifest_bytes: bytes, claimed_sha256: str | None = None
) -> Callable[..., int]:
    def runner(argv: Any, env: Any, on_line: Callable[[str], None], wall: float | None) -> int:
        argv = list(argv)
        nonce = argv[argv.index("--env") + 1].split("=", 1)[1]
        manifest = fake.local("/content/ddsp_out/run_manifest.json")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_bytes(manifest_bytes)
        receipt = fake.local("/content/ddsp_out/colab_exec_result.json")
        receipt.write_text(
            json.dumps(
                {
                    "ok": True,
                    "nonce": nonce,
                    "run_manifest_sha256": (
                        hashlib.sha256(manifest_bytes).hexdigest()
                        if claimed_sha256 is None
                        else claimed_sha256
                    ),
                }
            ),
            encoding="utf-8",
        )
        return 0

    return runner


def test_exec_binds_the_receipt_to_the_downloaded_run_manifest(fake: FakeColab, tmp_path: Path) -> None:
    body = b'{"schema_version": 1, "kind": "smoke"}\n'
    receipt = _exec(fake, tmp_path, _manifest_runner(fake, body), require_manifest=True)
    assert receipt["ok"] is True


def test_exec_rejects_a_tampered_run_manifest(fake: FakeColab, tmp_path: Path) -> None:
    body = b'{"schema_version": 1}\n'
    runner = _manifest_runner(fake, b"tampered\n", hashlib.sha256(body).hexdigest())
    with pytest.raises(cc.ColabExecError, match="does not match"):
        _exec(fake, tmp_path, runner, require_manifest=True)


def test_exec_requires_a_valid_run_manifest_sha_in_the_receipt_by_default(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-run"] = "L4"
    script = tmp_path / "entry.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    runner = _stream(fake, [], lambda nonce: {"ok": True, "nonce": nonce})
    client = make_client(fake, stream_runner=runner, console=io.StringIO())
    with pytest.raises(cc.ColabExecError, match="run_manifest_sha256"):
        client.exec_script(
            "ddsp-run",
            script,
            idle_timeout_seconds=600,
            log_path=tmp_path / "logs" / "exec.log",
            result_remote_path="/content/ddsp_out/colab_exec_result.json",
        )


def test_exec_expected_code_sha256_pins_the_script_before_it_runs(fake: FakeColab, tmp_path: Path) -> None:
    runner = _stream(fake, [], lambda nonce: {"ok": True, "nonce": nonce, "run_manifest_sha256": "a" * 64})
    digest = hashlib.sha256(b"print('hi')\n").hexdigest()
    assert _exec(fake, tmp_path, runner, expected_code_sha256=digest)["ok"] is True
    calls = {"n": 0}

    def never(argv: Any, env: Any, on_line: Callable[[str], None], wall: float | None) -> int:
        calls["n"] += 1
        return 0

    with pytest.raises(cc.ColabExecError, match="modified"):
        _exec(fake, tmp_path, never, expected_code_sha256="0" * 64)
    assert calls["n"] == 0


def test_generic_new_error_reconciles_a_server_side_session(fake: FakeColab) -> None:
    fake.new_refusal_but_creates = True
    fake.new_responses["L4"] = [(1, "segmentation fault in client")]
    alloc = make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    assert len([c for c in fake.calls if c[0] == "new"]) == 1
    assert alloc.gpu == "L4" and fake.sessions == {"ddsp-run": "L4"}


def test_streaming_exec_revalidates_the_sessions_file_before_starting_the_runner(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-run"] = "L4"
    invoked: list[bool] = []

    def runner(argv: Any, env: Any, on_line: Callable[[str], None], wall: float | None) -> int:
        invoked.append(True)
        return 0

    client = make_client(fake, stream_runner=runner, console=io.StringIO())
    script = tmp_path / "colab_entry.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    fake.sessions_file.parent.mkdir(parents=True, exist_ok=True)
    fake.sessions_file.unlink(missing_ok=True)
    fake.sessions_file.symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(cc.ColabError, match="symlink"):
        client.exec_script(
            "ddsp-run",
            script,
            idle_timeout_seconds=600,
            log_path=tmp_path / "logs" / "exec.log",
            result_remote_path="/content/ddsp_out/colab_exec_result.json",
            require_manifest=False,
        )
    assert invoked == []


# --- whole-tree downloads -------------------------------------------------------


def test_download_tree_extracts_non_ascii_outputs_and_cleans_up(fake: FakeColab) -> None:
    client = make_client(fake)
    fake.sessions["ddsp-tree"] = "L4"
    remote = fake.root / "content" / "ddsp" / "out"
    (remote / "step_0").mkdir(parents=True)
    (remote / "run_manifest.json").write_text("{}", encoding="utf-8")
    (remote / "step_0" / "中文歌.wav").write_bytes(b"audio-bytes")
    destination = fake.root.parent / "downloaded"
    result = client.download_tree("ddsp-tree", "/content/ddsp/out", destination)
    assert (destination / "run_manifest.json").read_text(encoding="utf-8") == "{}"
    assert (destination / "step_0" / "中文歌.wav").read_bytes() == b"audio-bytes"
    assert result["files"] == 2
    # The transient remote archive is removed after the transfer.
    assert not list((fake.root / "content" / "ddsp").glob(".*.ddsp_download_*.zip"))
    assert not [p for p in destination.parent.iterdir() if p.name.startswith(".ddsp-colab-tree-")]


def test_download_tree_requires_an_empty_local_directory(fake: FakeColab) -> None:
    client = make_client(fake)
    fake.sessions["ddsp-tree"] = "L4"
    remote = fake.root / "content" / "ddsp" / "out"
    remote.mkdir(parents=True)
    (remote / "run_manifest.json").write_text("{}", encoding="utf-8")
    destination = fake.root.parent / "occupied"
    destination.mkdir()
    (destination / "leftover").write_bytes(b"x")
    with pytest.raises(cc.ColabTransferError, match="must be empty"):
        client.download_tree("ddsp-tree", "/content/ddsp/out", destination)


def test_download_tree_cleans_the_remote_stage_when_the_archive_response_is_lost(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    client = make_client(fake)
    helpers: list[tuple[str, dict[str, Any]]] = []

    def remote_python(
        session: str, body: str, args: Any, *, deadline: float | None = None, **_kwargs: Any
    ) -> Any:
        helpers.append((body, dict(args)))
        if body is cc._ARCHIVE_TREE:
            fake.local(f"/content/{args['stage_name']}").mkdir(parents=True)
            raise cc.ColabTransferError("remote helper failed: archive response lost")
        return {"ok": True}

    client._remote_python = remote_python  # type: ignore[method-assign]
    with pytest.raises(cc.ColabTransferError, match="response lost"):
        client.download_tree("ddsp-tree", "/content/ddsp/out", tmp_path / "downloaded")
    assert len(helpers) == 2
    body, cleanup_args = helpers[1]
    assert body is cc._CLEANUP_PARTS
    assert cleanup_args == {"stage": f"/content/{helpers[0][1]['stage_name']}"}


def test_archive_tree_retries_after_creating_the_stage_but_losing_the_reply(
    fake: FakeColab,
) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    remote = fake.root / "content" / "ddsp" / "out"
    remote.mkdir(parents=True)
    (remote / "run_manifest.json").write_text("{}", encoding="utf-8")
    original = fake.__call__
    exec_calls = 0

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        nonlocal exec_calls
        argv = list(argv)
        if argv[5] == "exec":
            exec_calls += 1
            if exec_calls == 1:
                original(argv, timeout, env)  # attempt 1 really creates the stage + archive
                return 0, "[colab] Timeout waiting for output\n", ""
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner)
    destination = fake.root.parent / "downloaded-retried"
    result = client.download_tree("ddsp-tree", "/content/ddsp/out", destination)
    assert result["files"] == 1
    assert (destination / "run_manifest.json").read_text(encoding="utf-8") == "{}"
    assert exec_calls == 3  # archive, retried archive, cleanup
    assert client.sleeps == [3.0]  # type: ignore[attr-defined]
    assert not list((fake.root / "content").glob(".ddsp_xfer_*"))


def test_download_tree_downloads_small_archives_without_a_prepare_roundtrip(
    fake: FakeColab,
) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    remote = fake.root / "content" / "ddsp" / "out"
    remote.mkdir(parents=True)
    (remote / "run_manifest.json").write_text("{}", encoding="utf-8")
    destination = fake.root.parent / "downloaded-small"
    result = make_client(fake).download_tree("ddsp-tree", "/content/ddsp/out", destination)
    assert result["files"] == 1
    assert [call[0] for call in fake.calls] == ["exec", "download", "exec"]


def test_download_tree_allows_active_bulk_helpers_past_the_short_exec_limit(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    content = fake.root / "content"
    remote = fake.local("/content/ddsp/out")
    remote.mkdir(parents=True)
    checkpoint = b"checkpoint" * (1 << 18)
    (remote / "model_20000.pt").write_bytes(checkpoint)
    (remote / "run_manifest.json").write_text("{}", encoding="utf-8")
    bulk_helpers: list[str] = []

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        helper = None
        if argv[5] == "exec":
            script = Path(argv[argv.index("-f") + 1])
            source = script.read_text(encoding="utf-8")
            if "force_zip64=True" in source:
                helper = "pack"
            elif 'f.read(ARGS["chunk"])' in source:
                helper = "split"
            if helper is not None:
                assert argv[argv.index("--timeout") + 1] == "60"
                if timeout <= 100.0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                assert timeout == 120.0
                script.write_text(
                    "import itertools\nfake_clock = itertools.count(step=16)\n"
                    + source.replace("time.monotonic()", "next(fake_clock)"),
                    encoding="utf-8",
                )
        result = fake(argv, timeout, env)
        if helper is not None:
            bulk_helpers.append(helper)
            assert "[ddsp-colab] " in result[1]
            assert cc.RESULT_MARKER in result[1]
            if helper == "pack":
                archive = next(content.glob(".ddsp_xfer_*/tree.zip"))
                with zipfile.ZipFile(archive) as bundle:
                    assert bundle.getinfo("model_20000.pt").compress_type == zipfile.ZIP_STORED
                    assert bundle.getinfo("run_manifest.json").compress_type == zipfile.ZIP_DEFLATED
        return result

    destination = tmp_path / "downloaded"
    client = make_client(fake, runner=runner, chunk_size_mb=1, clock=lambda: 0.0)
    client.download_tree("ddsp-tree", "/content/ddsp/out", destination, deadline=120.0)
    assert bulk_helpers == ["pack", "split"]
    assert (destination / "model_20000.pt").read_bytes() == checkpoint
    assert not list(content.glob(".ddsp_xfer_*"))


def test_download_tree_propagates_the_cleanup_deadline_to_download_file(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    client = make_client(fake, chunk_size_mb=1)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        # Above one chunk so the tree download takes the chunked download_file() path.
        archive.writestr("run_manifest.json", os.urandom((2 << 20) + 1))
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()

    def remote_python(
        session: str, body: str, args: Any, *, deadline: float | None = None, **_kwargs: Any
    ) -> Any:
        if body is cc._ARCHIVE_TREE:
            return {
                "ok": True,
                "stage": f"/content/{args['stage_name']}",
                "sha256": digest,
                "size": len(payload),
                "files": 1,
            }
        return {"ok": True}

    client._remote_python = remote_python  # type: ignore[method-assign]
    captured: dict[str, Any] = {}

    def download_file(
        session: str,
        remote_path: str,
        local_path: Any,
        *,
        deadline: float | None = None,
        cleanup_deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, Any]:
        captured["cleanup_deadline"] = cleanup_deadline
        Path(local_path).write_bytes(payload)
        return {"sha256": digest, "size": len(payload), "parts": 1}

    client.download_file = download_file  # type: ignore[method-assign]
    cleanup_deadline = time.monotonic() + 30.0
    client.download_tree(
        "ddsp-tree",
        "/content/ddsp/out",
        tmp_path / "downloaded",
        cleanup_deadline=cleanup_deadline,
    )
    assert captured["cleanup_deadline"] == cleanup_deadline


def test_download_tree_enforces_the_remote_manifest_size_before_fetching_parts(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    client = make_client(fake)
    helpers: list[str] = []

    def remote_python(
        session: str, body: str, args: Any, *, deadline: float | None = None, **_kwargs: Any
    ) -> Any:
        helpers.append(body)
        if body is cc._ARCHIVE_TREE:
            return {
                "ok": True,
                "stage": f"/content/{args['stage_name']}",
                "sha256": "a" * 64,
                "size": 100,
                "files": 1,
            }
        return {"ok": True}

    client._remote_python = remote_python  # type: ignore[method-assign]
    with pytest.raises(cc.ColabTransferError, match="size budget"):
        client.download_tree("ddsp-tree", "/content/ddsp/out", tmp_path / "downloaded", max_bytes=10)
    assert helpers[-1] is cc._CLEANUP_PARTS
    assert not any(c[0] == "download" for c in fake.calls)
    assert not (tmp_path / "downloaded").exists()


# --- Turn C P0-1: uncertain allocation & unnamed endpoint reconciliation --------


def test_unnamed_orphan_after_refusal_blocks_retry_and_names_the_endpoint(fake: FakeColab) -> None:
    fake.new_error_creates_orphan = True
    fake.new_responses["L4"] = [(1, "Allocation refused (precondition failed) 412")]
    client = make_client(fake)
    with pytest.raises(cc.ColabAllocationError, match=r"unidentified|orphan|assignment") as caught:
        client.allocate_gpu("ddsp-run", ("L4", "T4"), max_alloc_retries=1)
    assert caught.value.foreign_endpoint == "https://orphan.example"
    assert caught.value.unresolved_endpoint is None
    # No retry, no T4 fallback: exactly one `new` for the uncertain attempt.
    assert [c for c in fake.calls if c[0] == "new"] == [["new", "-s", "ddsp-run", "--gpu", "L4"]]


def test_unnamed_orphan_after_generic_error_fails_closed(fake: FakeColab) -> None:
    fake.new_error_creates_orphan = True
    fake.new_responses["L4"] = [(1, "segmentation fault in client")]
    with pytest.raises(cc.ColabAllocationError) as caught:
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    assert caught.value.foreign_endpoint == "https://orphan.example"
    assert caught.value.unresolved_endpoint is None
    assert len([c for c in fake.calls if c[0] == "new"]) == 1


def test_uncertain_allocation_never_stops_pre_existing_sessions(fake: FakeColab) -> None:
    fake.sessions["preexisting"] = "T4"
    fake.new_error_creates_orphan = True
    fake.new_responses["L4"] = [(1, "Allocation refused (precondition failed) 412")]
    with pytest.raises(cc.ColabAllocationError):
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    assert fake.sessions == {"preexisting": "T4"}
    assert not [c for c in fake.calls if c[0] == "stop"]


def test_interrupt_during_new_reconciles_and_stops_the_named_session(fake: FakeColab) -> None:
    fake.new_interrupt_after_create = True
    client = make_client(fake)
    with pytest.raises(cc.ColabInterrupted):
        client.allocate_gpu("ddsp-run", ("L4", "T4"))
    assert fake.sessions == {}
    stops = [c for c in fake.calls if c[0] == "stop"]
    assert len(stops) == 1 and stops[0][:3] == ["stop", "-s", "ddsp-run"]


def test_interrupt_after_an_unnamed_assignment_reports_the_endpoint(fake: FakeColab) -> None:
    fake.new_interrupt_creates_orphan = True
    with pytest.raises(cc.ColabInterrupted) as caught:
        make_client(fake).allocate_gpu("ddsp-run", ("L4", "T4"))
    # The unnamed assignment is a foreign diagnostic, never this run's owned endpoint.
    assert caught.value.foreign_endpoint == "https://orphan.example"  # type: ignore[attr-defined]
    assert not hasattr(caught.value, "unresolved_endpoint")


# --- Turn C P0-2: one deadline started before `colab new` ----------------------


def test_deadline_starts_before_new_and_subtracts_allocation_and_upload_time(
    fake: FakeColab, tmp_path: Path
) -> None:
    now = [1000.0]
    original = fake.__call__
    advanced = {"upload": False}

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        command = list(argv)[5]
        result = original(argv, timeout, env)
        if command == "new":
            now[0] += 80.0
        elif command == "upload" and not advanced["upload"]:
            advanced["upload"] = True
            now[0] += 100.0
        return result

    client = make_client(fake, runner=runner, clock=lambda: now[0])
    with client.managed_session(
        "ddsp-run",
        budget=budget(max_run_cu=100.0, max_project_cu=1000.0),
        planned_wall_minutes=10,
    ) as run:
        # 10 min budget -> 120 s release margin and a 480 s work window from t0.
        assert run.release_margin_seconds == pytest.approx(120.0)
        assert run.session_deadline == pytest.approx(1600.0)
        assert run.deadline == pytest.approx(1480.0)
        source = tmp_path / "blob.bin"
        source.write_bytes(b"payload")
        client.upload_file("ddsp-run", source, "/content/ddsp_in/blob.bin", deadline=run.deadline)
        assert now[0] == pytest.approx(1180.0)  # 80 s allocation + 100 s upload
        # 600 - 120 margin - 180 elapsed = 300 s == 5 min, never the original 10/11.33 min.
        assert run.effective_training_wall_minutes() == pytest.approx(5.0)
        assert run.remaining_work_seconds() == pytest.approx(300.0)
    assert fake.sessions == {} and run.released


def test_new_timeout_is_bounded_by_the_work_deadline(fake: FakeColab, tmp_path: Path) -> None:
    seen: list[float] = []
    now = [1000.0]
    original = fake.__call__

    def runner(argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        if list(argv)[5] == "new":
            seen.append(timeout)
        return original(argv, timeout, env)

    client = make_client(fake, runner=runner, clock=lambda: now[0])
    with client.managed_session(
        "ddsp-run",
        budget=budget(max_run_cu=100.0, max_project_cu=1000.0),
        planned_wall_minutes=10,
    ):
        pass
    assert seen == [pytest.approx(480.0)]  # work deadline, not the default 900 s


# --- Turn C P1-2: tree archive bounds, ZIP64 and symlink-safe destination -------


def test_download_tree_rejects_an_oversized_tree_before_archiving(fake: FakeColab, tmp_path: Path) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    remote = fake.root / "content" / "ddsp" / "out"
    remote.mkdir(parents=True)
    (remote / "run_manifest.json").write_bytes(b"x" * 1024)
    destination = tmp_path / "downloaded"
    with pytest.raises(cc.ColabTransferError, match="size budget"):
        make_client(fake).download_tree("ddsp-tree", "/content/ddsp/out", destination, max_bytes=10)
    assert not destination.exists()
    content_root = fake.root / "content"
    assert not [p for p in content_root.iterdir() if p.name.startswith(".ddsp_xfer_")]


def test_download_tree_rejects_an_oversized_file_count_before_archiving(
    fake: FakeColab, tmp_path: Path
) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    remote = fake.root / "content" / "ddsp" / "out"
    remote.mkdir(parents=True)
    (remote / "a.json").write_bytes(b"a")
    (remote / "b.json").write_bytes(b"b")
    with pytest.raises(cc.ColabTransferError, match="file-count budget"):
        make_client(fake).download_tree(
            "ddsp-tree", "/content/ddsp/out", tmp_path / "downloaded", max_files=1
        )


def test_tree_archive_uses_zip64_and_checks_before_writing() -> None:
    script = cc._ARCHIVE_TREE
    assert "allowZip64=True" in script
    assert "force_zip64=True" in script
    # Bounds are checked before the member is opened for writing.
    assert script.index("output tree exceeds the file-count budget") < script.index("force_zip64=True")


@pytest.mark.parametrize("broken", [False, True])
def test_download_tree_rejects_symlink_destinations(fake: FakeColab, tmp_path: Path, broken: bool) -> None:
    fake.sessions["ddsp-tree"] = "L4"
    if broken:
        destination = tmp_path / "broken"
        destination.symlink_to(tmp_path / "missing")
    else:
        empty = tmp_path / "empty"
        empty.mkdir()
        destination = tmp_path / "link"
        destination.symlink_to(empty)
    with pytest.raises(cc.ColabTransferError, match="symlink"):
        make_client(fake).download_tree("ddsp-tree", "/content/ddsp/out", destination)
    assert destination.is_symlink()  # never replaced or written through


# --- Turn C P1-3: colab-cli history scrubbing -----------------------------------


def _history_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    history = home / ".config" / "colab-cli" / "history"
    history.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    return history


def test_history_scrub_removes_only_the_owned_session_file(
    fake: FakeColab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = _history_dir(tmp_path, monkeypatch)
    victim = history / "ddsp-run.jsonl"
    victim.write_text("raw unredacted code", encoding="utf-8")
    other = history / "other-session.jsonl"
    other.write_text("keep me", encoding="utf-8")
    make_client(fake)._scrub_colab_cli_history("ddsp-run")
    assert not victim.exists()
    assert other.read_text(encoding="utf-8") == "keep me"


def test_history_scrub_refuses_symlinked_history_files(
    fake: FakeColab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = _history_dir(tmp_path, monkeypatch)
    outside = tmp_path / "outside.jsonl"
    outside.write_text("outside", encoding="utf-8")
    link = history / "ddsp-run.jsonl"
    link.symlink_to(outside)
    make_client(fake)._scrub_colab_cli_history("ddsp-run")
    assert link.is_symlink()
    assert outside.read_text(encoding="utf-8") == "outside"


def test_export_logs_and_managed_release_scrub_cli_history(
    fake: FakeColab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = _history_dir(tmp_path, monkeypatch)
    fake.sessions["ddsp-run"] = "L4"
    exported = history / "ddsp-run.jsonl"
    exported.write_text("raw", encoding="utf-8")
    make_client(fake).export_logs("ddsp-run", tmp_path / "logs" / "history.txt")
    assert not exported.exists()
    del fake.sessions["ddsp-run"]

    released = history / "ddsp-run.jsonl"
    released.write_text("raw again", encoding="utf-8")
    with make_client(fake).managed_session("ddsp-run"):
        pass
    assert not released.exists()
