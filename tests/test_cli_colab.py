"""End-to-end mocked Colab CLI workflow for the dual-backend command surface.

The fake client mirrors :class:`ddsp_auto_trainer.colab_client.ColabClient`'s contract
(allocation -> upload -> exec -> tree download -> verified release) without a real VM.
Every GPU stage must allocate exactly one managed session, release it, and append one
CU ledger entry — including failed stages.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import typer

from ddsp_auto_trainer import cli
from ddsp_auto_trainer import state as st
from ddsp_auto_trainer.colab_client import (
    ColabAllocation,
    ColabAllocationError,
    ColabError,
    ColabExecError,
    ColabReleaseError,
    ColabUsage,
)
from ddsp_auto_trainer.config import ColabConfig, ResolvedPaths, load_project_config
from ddsp_auto_trainer.remote import common as remote_common
from ddsp_auto_trainer.security import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC_RE = re.compile(r"^SPEC = json\.loads\((.+)\)$", re.MULTILINE)


def _extract_spec(script: Path) -> dict[str, Any]:
    match = _SPEC_RE.search(script.read_text(encoding="utf-8"))
    assert match, "generated Colab entry has no SPEC assignment"
    return json.loads(ast.literal_eval(match.group(1)))


def session_record(session: str, endpoint: str) -> dict[str, Any]:
    """A complete ``colab-cli`` 0.8.0 ``SessionState`` record for the fake client."""
    return {
        "name": session,
        "token": "tok",
        "url": "https://runtime.example",
        "endpoint": endpoint,
    }


class FakeStageClient:
    """Simulates one managed Colab VM per stage, with a persistent remote ``/content`` tree."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.remote = root / "remote"
        self.sessions: set[str] = set()
        self.allocations = 0
        self.releases = 0
        self.balance = 100.0
        self.rate = 4.0
        self.spend_per_stage = 0.5
        self.budget_calls: list[dict[str, Any]] = []
        self.exec_specs: list[dict[str, Any]] = []
        self.uploads: dict[str, bytes] = {}
        self.resume_checks: list[tuple[str, str, str]] = []
        self.fail_modes: set[str] = set()
        self.bad_base_digest = False
        self.listed_sessions: list[Any] = []
        self.export_deadlines: list[float | None] = []
        self.scrubbed_sessions: list[str] = []
        self.stop_calls: list[tuple[str, str | None]] = []
        self.effective_wall_minutes: float | None = None
        self.balance_before_calls: list[float | None] = []
        self.download_cleanup_deadlines: list[float | None] = []
        #: Mimics the private ``colab`` CLI mapping; ``list_sessions`` prunes entries
        #: Google has not returned, exactly like ``sync_sessions`` does in production.
        self.local_sessions: dict[str, dict[str, Any]] = {}
        #: Private recovery sidecar used when ``sessions.json`` is truncated.
        self.recovery_entries: dict[str, dict[str, Any]] = {}

    # -- paths ---------------------------------------------------------------
    def _local(self, remote_path: str) -> Path:
        assert remote_path.startswith("/")
        return self.remote / remote_path.lstrip("/")

    # -- read-only -----------------------------------------------------------
    def usage(self) -> ColabUsage:
        return ColabUsage(self.balance, self.rate if self.sessions else 0.0, len(self.sessions))

    def list_sessions(self) -> list[Any]:
        listed_names = {getattr(item, "name", "") for item in self.listed_sessions}
        for session in list(self.local_sessions):
            if session not in listed_names:
                del self.local_sessions[session]
        return list(self.listed_sessions)

    @staticmethod
    def _is_complete_session_entry(session: str, entry: Any) -> bool:
        if not isinstance(entry, dict) or entry.get("name") != session:
            return False
        return all(
            isinstance(entry.get(field), str) and entry[field].strip()
            for field in ("name", "token", "url", "endpoint")
        )

    def _read_local_session_entry(
        self,
        session: str,
        *,
        backup: bool = True,
        expected_endpoint: str | None = None,
    ) -> dict[str, Any] | None:
        del backup, expected_endpoint  # the fake sidecar is written explicitly
        entry = self.local_sessions.get(session)
        if not isinstance(entry, dict):
            return None
        endpoint = entry.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip():
            return None
        return dict(entry)

    def _read_local_session_endpoint(self, session: str, *, backup: bool = True) -> str | None:
        entry = self._read_local_session_entry(session, backup=backup)
        return entry["endpoint"].strip() if entry is not None else None

    def _pinned_session_entry(
        self, session: str, expected_endpoint: str, *, allow_backup: bool = True
    ) -> dict[str, Any] | None:
        for candidate in (
            self._read_local_session_entry(session, backup=allow_backup),
            self._load_recovery_entry(session),
        ):
            if (
                self._is_complete_session_entry(session, candidate)
                and candidate["endpoint"].strip() == expected_endpoint
            ):
                return candidate
        return None

    def _restore_local_session_entry(self, session: str, entry: Any) -> bool:
        if not self._is_complete_session_entry(session, entry):
            return False
        existing = self.local_sessions.get(session)
        if self._is_complete_session_entry(session, existing):
            return existing["endpoint"].strip() == entry["endpoint"].strip()
        if isinstance(existing, dict):
            endpoint = existing.get("endpoint")
            if (
                isinstance(endpoint, str)
                and endpoint.strip()
                and endpoint.strip() != entry["endpoint"].strip()
            ):
                return False
        self.local_sessions[session] = dict(entry)
        return True

    def _load_recovery_entry(self, session: str) -> dict[str, Any] | None:
        entry = self.recovery_entries.get(session)
        if not isinstance(entry, dict):
            return None
        endpoint = entry.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip():
            return None
        return dict(entry)

    def _save_recovery_entry(self, session: str, entry: Any) -> bool:
        if not self._is_complete_session_entry(session, entry):
            return False
        existing = self.recovery_entries.get(session)
        if self._is_complete_session_entry(session, existing):
            if existing["endpoint"].strip() != entry["endpoint"].strip():
                return False
        elif isinstance(existing, dict):
            endpoint = existing.get("endpoint")
            if (
                isinstance(endpoint, str)
                and endpoint.strip()
                and endpoint.strip() != entry["endpoint"].strip()
            ):
                return False
        self.recovery_entries[session] = dict(entry)
        return True

    def _clear_recovery_entry(self, session: str) -> bool:
        self.recovery_entries.pop(session, None)
        return True

    def stop_session(
        self,
        session: str,
        verify_released: bool = True,
        *,
        expected_endpoint: str | None = None,
        allow_pruned_local_match: bool = False,
    ) -> bool:
        self.stop_calls.append((session, expected_endpoint))
        if expected_endpoint is not None:
            replacements = [
                item
                for item in self.listed_sessions
                if item.name == session
                and getattr(item, "endpoint", None)
                and item.endpoint != expected_endpoint
            ]
            if replacements:
                raise ColabReleaseError(
                    "refusing to stop a same-name replacement endpoint",
                    unresolved_endpoint=expected_endpoint,
                )
            if allow_pruned_local_match:
                live_entry = self._read_local_session_entry(session)
                if not (
                    self._is_complete_session_entry(session, live_entry)
                    and live_entry["endpoint"].strip() == expected_endpoint
                ):
                    raise ColabReleaseError(
                        "refusing to stop a pruned endpoint without a complete local mapping",
                        unresolved_endpoint=expected_endpoint,
                    )
        self.sessions.discard(session)
        self.recovery_entries.pop(session, None)
        return True

    def _scrub_colab_cli_history(self, session: str) -> None:
        self.scrubbed_sessions.append(session)

    # -- managed session -----------------------------------------------------
    @contextmanager
    def managed_session(
        self,
        session: str,
        *,
        gpu_priority: Any,
        high_mem: bool,
        max_alloc_retries: int,
        budget: Any,
        project_spent_cu: float,
        balance_before: float | None = None,
        planned_wall_minutes: float,
        on_endpoint: Any = None,
    ) -> Iterator[Any]:
        assert session not in self.sessions
        self.balance_before_calls.append(balance_before)
        if "allocate" in self.fail_modes:
            raise ColabAllocationError(
                "simulated allocation failure", unresolved_endpoint="https://vm.example"
            )
        if "pre_yield_receipt" in self.fail_modes:
            # `colab new` succeeded, the post-allocation probe failed, and the client
            # released + verified the VM before re-raising.
            self.allocations += 1
            self.balance -= self.spend_per_stage
            exc = ColabError("post-allocation usage failed after a verified release")
            exc.colab_release_receipt = {  # type: ignore[attr-defined]
                "released": True,
                "gpu": "L4",
                "endpoint": "https://vm.example",
                "balance_after": self.balance,
                "cu_spent": self.spend_per_stage,
                "rate_per_hr": self.rate,
            }
            raise exc
        self.budget_calls.append(
            {
                "session": session,
                "project_spent_cu": project_spent_cu,
                "planned_wall_minutes": planned_wall_minutes,
                "budget": budget,
            }
        )
        self.sessions.add(session)
        self.allocations += 1
        before = self.balance
        run = SimpleNamespace(
            session=session,
            allocation=ColabAllocation(
                session=session,
                gpu="L4",
                attempts=("L4",),
                balance_before=before,
                actual_rate_cu_per_hr=self.rate,
                effective_max_wall_minutes=planned_wall_minutes,
                endpoint="https://vm.example",
            ),
            endpoint="https://vm.example",
            deadline=time.monotonic() + 3600.0,
            cleanup_deadline=time.monotonic() + 600.0,
            balance_after=None,
            cu_spent=None,
            released=False,
        )
        if self.effective_wall_minutes is not None:
            run.effective_training_wall_minutes = lambda: self.effective_wall_minutes
        if on_endpoint is not None:
            on_endpoint("https://vm.example")
        try:
            yield run
        finally:
            self.sessions.discard(session)
            if "release" in self.fail_modes:
                run.released = False
                run.unresolved_endpoint = "https://vm.example"
                raise ColabReleaseError("simulated release failure", unresolved_endpoint="https://vm.example")
            self.releases += 1
            self.balance = before - self.spend_per_stage
            run.balance_after = self.balance
            run.cu_spent = self.spend_per_stage
            run.released = True

    # -- transfer / execution ------------------------------------------------
    def upload_file(
        self, session: str, local_path: str | Path, remote_path: str, *, deadline: float | None = None
    ) -> dict[str, Any]:
        assert session in self.sessions
        data = Path(local_path).read_bytes()
        target = self._local(remote_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.uploads[remote_path] = data
        return {
            "remote_path": remote_path,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "parts": 1,
        }

    def exec_script(
        self,
        session: str,
        script_path: str | Path,
        *,
        idle_timeout_seconds: int,
        log_path: str | Path,
        result_remote_path: str,
        expected_code_sha256: str | None = None,
        deadline: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        assert session in self.sessions
        assert expected_code_sha256 == sha256_file(Path(script_path))
        spec = _extract_spec(Path(script_path))
        self.exec_specs.append(spec)
        if spec["mode"] in self.fail_modes:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("simulated failure\n", encoding="utf-8")
            raise ColabExecError("simulated remote failure")
        resume = spec.get("inputs", {}).get("resume")
        if isinstance(resume, dict):
            uploaded = self._local(resume["path"]) / "resume_latest.pt"
            digest = sha256_file(uploaded)
            if digest != resume["checkpoint_sha256"]:
                raise ColabExecError("uploaded resume checkpoint does not match the spec pin")
            assert (self._local(resume["path"]) / "run_manifest.json").is_file()
            self.resume_checks.append((spec["kernel"]["ref"], digest, str(resume["global_step"])))
        output = self._local(spec["paths"]["output_dir"])
        shutil.rmtree(output, ignore_errors=True)
        output.mkdir(parents=True, exist_ok=True)
        self._write_outputs(spec, output)
        manifest = output / "run_manifest.json"
        self._write_manifest(spec, output, manifest)
        receipt = output / "colab_exec_result.json"
        receipt.write_text(
            json.dumps({"ok": True, "nonce": "fake", "run_manifest_sha256": sha256_file(manifest)}),
            encoding="utf-8",
        )
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("fake exec log\n", encoding="utf-8")
        return {"ok": True, "nonce": "fake", "run_manifest_sha256": sha256_file(manifest)}

    def download_tree(
        self,
        session: str,
        remote_dir: str,
        local_dir: str | Path,
        *,
        deadline: float | None = None,
        cleanup_deadline: float | None = None,
        max_bytes: int = 20 << 30,
    ) -> dict[str, Any]:
        assert session in self.sessions
        self.download_cleanup_deadlines.append(cleanup_deadline)
        source = self._local(remote_dir)
        assert source.is_dir()
        shutil.copytree(source, Path(local_dir), dirs_exist_ok=True)
        return {"files": sum(1 for path in source.rglob("*") if path.is_file())}

    def export_logs(self, session: str, local_path: str | Path, *, deadline: float | None = None) -> Path:
        assert session in self.sessions
        self.export_deadlines.append(deadline)
        destination = Path(local_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("session log\n", encoding="utf-8")
        return destination

    # -- output tree ---------------------------------------------------------
    def _write_outputs(self, spec: dict[str, Any], output: Path) -> None:
        mode = spec["mode"]
        if mode == "smoke":
            (output / "smoke_report.json").write_text(
                json.dumps({"schema_version": 1, "ok": True, "checks": []}), encoding="utf-8"
            )
        elif mode == "preprocess":
            (output / "features.tar").write_bytes(b"features-archive")
            (output / "pitch_aug_dict.json").write_text("{}", encoding="utf-8")
            (output / "preprocess_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "preprocess",
                        "content_sha256": hashlib.sha256(b"feature-content").hexdigest(),
                        "source_dataset_manifest_sha256": spec["inputs"]["data"]["manifest_sha256"],
                        "pretrain_manifest_sha256": spec["pretrain_pins"]["manifest_sha256"],
                        "files": [],
                    }
                ),
                encoding="utf-8",
            )
        elif mode == "train":
            step = int(spec["train"]["max_steps"])
            (output / f"model_{step}.pt").write_bytes(f"step-{step}".encode())
            (output / "resume_latest.pt").write_bytes(f"resume-{step}".encode())
            expected = spec["pretrain_pins"]["base_state_dict_sha256"]
            (output / "training_summary.json").write_text(
                json.dumps(
                    {
                        "global_step": step,
                        "completed_steps": step,
                        "initialized_from": (
                            "resume" if spec.get("inputs", {}).get("resume") else "pretrain"
                        ),
                        "stop_reason": "max_steps",
                        "base_model_verified": True,
                        "base_state_dict_sha256": "0" * 64 if self.bad_base_digest else expected,
                        "gpu_tier": "l4",
                    }
                ),
                encoding="utf-8",
            )
        elif mode == "infer":
            for checkpoint in spec["infer"]["checkpoints"]:
                step = Path(checkpoint).stem.removeprefix("model_")
                directory = output / f"step_{step}"
                directory.mkdir()
                (directory / "song.wav").write_bytes(b"audio")
            (output / "inference_summary.json").write_text("{}", encoding="utf-8")
        else:  # pragma: no cover - the CLI only emits these modes
            raise AssertionError(f"unexpected mode {mode}")

    def _write_manifest(self, spec: dict[str, Any], output: Path, manifest: Path) -> None:
        files = []
        for path in sorted(output.rglob("*")):
            if not path.is_file() or path.name in {"run_manifest.json", "colab_exec_result.json"}:
                continue
            files.append(
                {
                    "path": path.relative_to(output).as_posix(),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
        global_step = None
        if spec["mode"] == "train":
            summary = json.loads((output / "training_summary.json").read_text(encoding="utf-8"))
            global_step = summary["global_step"]
        payload = {
            "schema_version": 1,
            "kind": spec["mode"],
            "kernel_ref": spec["kernel"]["ref"],
            "kernel_version": spec["kernel"]["version"],
            "global_step": global_step,
            "files": files,
        }
        manifest.write_text(json.dumps(payload), encoding="utf-8")


def _make_context(tmp_path: Path, *, pretrain_source: str = "upload") -> tuple[cli.Context, Any]:
    config = load_project_config(REPO_ROOT / "configs" / "projects" / "smoke_test.yaml")
    assert config.colab is not None
    values = config.colab.model_dump()
    values["pretrain_source"] = pretrain_source
    values["cu_budget"] = {**values["cu_budget"], "max_project_cu": 8.0, "max_run_cu": 2.0}
    config = config.model_copy(update={"backend": "colab", "colab": ColabConfig(**values)})
    work = tmp_path / "work"
    paths = ResolvedPaths(
        repo_root=REPO_ROOT,
        raw_audio_dir=tmp_path / "raw",
        test_singing_dir=tmp_path / "test",
        work_dir=work,
        dataset_dir=work / "dataset",
        pretrain_manifest=REPO_ROOT / "configs" / "pretrain_manifest.yaml",
    )
    context = cli.Context(
        config=config,
        paths=paths,
        repo_root=REPO_ROOT,
        config_path=tmp_path / "project.yaml",
    )
    return context, config


def _install_pretrain_mocks(monkeypatch: pytest.MonkeyPatch, context: cli.Context) -> None:
    from ddsp_auto_trainer import pretrain

    pretrain.load_pretrain_manifest(context.paths.pretrain_manifest)
    base_model = context.config.pretrain.base_model
    checkout = context.work_dir / "checkout"
    checkout.mkdir(parents=True, exist_ok=True)
    report_path = context.work_dir / "pretrain_compat_report.json"
    report_path.write_text(json.dumps({"ok": True, "unit2wav": {"forward": {"ok": True}}}), encoding="utf-8")
    prepared = SimpleNamespace(
        report_path=report_path,
        report={"ok": True},
        base_model=base_model,
        model_checkpoint=None,
        assets={},
    )

    def fake_stage(prepared: Any, project_manifest: Any, *, out_dir: Any, owner: str, slug: str) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []

        def add_file(name: str, install_path: str | None, role: str, payload: bytes) -> None:
            target = out / name
            target.write_bytes(payload)
            entry = {
                "name": name,
                "role": role,
                "sha256": sha256_file(target),
                "size": target.stat().st_size,
            }
            if install_path is not None:
                entry["install_path"] = install_path
            entries.append(entry)

        model_entry = project_manifest.base_models[base_model].expected.model_entry
        add_file(
            f"{base_model}__{model_entry}",
            f"pretrain/{model_entry}",
            "base_model_checkpoint",
            b"pretrain-base-checkpoint",
        )
        for asset_name, asset in sorted(project_manifest.assets.items()):
            for item in asset.install:
                add_file(
                    f"{asset_name}__{Path(item.dest).name}",
                    item.dest,
                    asset_name,
                    f"asset:{asset_name}:{item.dest}".encode(),
                )
        add_file(pretrain.COMPAT_REPORT_NAME, None, "compat_report", b'{"ok": true}')
        sidecar = {
            "schema_version": 1,
            "ddsp_svc": project_manifest.ddsp_svc.model_dump(),
            "base_model": base_model,
            "state_dict_sha256": "d" * 64,
            "files": sorted(entries, key=lambda entry: entry["name"]),
        }
        (out / pretrain.STAGING_MANIFEST_NAME).write_text(json.dumps(sidecar), encoding="utf-8")
        return out

    monkeypatch.setattr(pretrain, "fetch_ddsp_svc", lambda *args, **kwargs: checkout)
    monkeypatch.setattr(pretrain, "prepare_pretrain_assets", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(pretrain, "stage_pretrain_dataset", fake_stage)


def _install_dataset_mock(monkeypatch: pytest.MonkeyPatch, context: cli.Context) -> None:
    dataset_dir = context.paths.dataset_dir

    def build_dataset(_config: Any, _paths: Any) -> SimpleNamespace:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        (dataset_dir / "train").mkdir()
        (dataset_dir / "train" / "clip.wav").write_bytes(b"wav")
        (dataset_dir / "test_singing" / "audio").mkdir(parents=True)
        (dataset_dir / "test_singing" / "audio" / "song.wav").write_bytes(b"song")
        manifest = {
            "schema_version": 1,
            "files": [{"path": "train/clip.wav"}],
            "test_singing": [{"path": "test_singing/audio/song.wav"}],
        }
        (dataset_dir / remote_common.DATASET_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        (dataset_dir / "qc_report.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(n_train=1, n_val=0)

    monkeypatch.setattr("ddsp_auto_trainer.audio_pipeline.build_dataset_for_project", build_dataset)


@pytest.fixture
def colab_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[cli.Context, FakeStageClient]:
    context, _config = _make_context(tmp_path)
    fake = FakeStageClient(tmp_path / "fake")
    monkeypatch.setattr(cli, "_load_context", lambda _path: context)
    monkeypatch.setattr(cli, "_colab_client", lambda _context: fake)
    monkeypatch.setattr(
        cli,
        "KaggleClient",
        lambda: (_ for _ in ()).throw(AssertionError("KaggleClient must not be used")),
    )
    _install_pretrain_mocks(monkeypatch, context)
    _install_dataset_mock(monkeypatch, context)
    return context, fake


def _state(context: cli.Context) -> st.RunState:
    return st.load_or_create_state(
        context.work_dir,
        project=context.config.project.name,
        config_fingerprint=context.config.fingerprint(),
    )


def _prepare(context: cli.Context) -> None:
    cli.prepare_pretrain(context.config_path, push=True, skip_forward=True, backend="colab")
    cli.prepare_data(context.config_path, push=True, force=True, backend="colab")


def _assert_released(fake: FakeStageClient, expected_stages: int) -> None:
    assert fake.allocations == expected_stages
    assert fake.releases == expected_stages
    assert fake.sessions == set()


def _train_verified(
    tmp_path: Path,
    *,
    version: int,
    step: int,
    session: str,
    completed_steps: int | None = None,
    initialized_from: str = "pretrain",
) -> st.VerifiedOutput:
    output = tmp_path / "artifacts" / "train" / f"colab_v{version}"
    output.mkdir(parents=True)
    summary = {
        "global_step": step,
        "completed_steps": step if completed_steps is None else completed_steps,
        "initialized_from": initialized_from,
        "stop_reason": "max_steps",
        "base_model_verified": True,
        "base_state_dict_sha256": "c" * 64,
        "gpu_tier": "l4",
    }
    payloads = {
        "resume_latest.pt": f"resume-{version}".encode(),
        f"model_{step}.pt": f"model-{version}".encode(),
        "training_summary.json": json.dumps(summary).encode(),
    }
    for name, data in payloads.items():
        (output / name).write_bytes(data)
    files = {
        name: {"path": name, "sha256": sha256_file(output / name), "size_bytes": len(data)}
        for name, data in payloads.items()
    }
    manifest = {
        "schema_version": 1,
        "kind": "train",
        "kernel_ref": f"colab/{session}",
        "kernel_version": version,
        "global_step": step,
        "files": list(files.values()),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return st.VerifiedOutput(
        role="train",
        kernel_ref=f"colab/{session}",
        kernel_version=version,
        output_dir=str(output),
        manifest_sha256=sha256_file(output / "run_manifest.json"),
        files=tuple(
            st.ArtifactFile(name, str(entry["sha256"]), int(entry["size_bytes"]))
            for name, entry in files.items()
        ),
        global_step=step,
        source_backend="colab",
    )


def test_colab_end_to_end_mocked_pipeline(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    _prepare(context)
    state = _state(context)
    assert state.local_artifact("pretrain") is not None
    assert state.local_artifact("data") is not None

    cli.smoke_test(context.config_path, backend="colab")
    cli.verify_smoke(context.config_path)
    # The managed run's cleanup deadline is threaded into the output download so a slow
    # transfer cannot eat the stop/verify window.
    assert fake.download_cleanup_deadlines and all(
        value is not None for value in fake.download_cleanup_deadlines
    )
    state = _state(context)
    assert state.data["outputs"]["smoke"]["source_backend"] == "colab"
    assert state.data["outputs"]["smoke"]["kernel_ref"].startswith("colab/ddsp63-smoke-smoke-")

    cli.preprocess(context.config_path, backend="colab")
    state = _state(context)
    assert state.local_artifact("features") is not None
    assert state.data["outputs"]["preprocess"]["kind"] == "preprocess"

    cli.train(context.config_path, max_steps=15, backend="colab")
    first = _state(context)
    first_chain = first.latest_resume()
    assert first_chain["source_backend"] == "colab"
    assert first_chain["global_step"] == 15
    assert first_chain["gpu_tier"] == "l4"
    first_checkpoint = Path(first_chain["local_resume_path"])
    assert first_checkpoint.is_file()
    assert sha256_file(first_checkpoint) == first_chain["resume_sha256"]
    assert first.data["outputs"]["train"]["kernel_version"] == 1

    # A *new* state instance (separate command invocation) resumes from the local checkpoint.
    cli.resume(context.config_path, max_steps=30, backend="colab")
    second = _state(context)
    second_chain = second.latest_resume()
    assert second_chain["source_backend"] == "colab"
    assert second_chain["global_step"] == 30
    assert second_chain["kernel_version"] == 2
    assert Path(second_chain["local_resume_path"]).name == "resume_latest.pt"
    assert sha256_file(Path(second_chain["local_resume_path"])) == second_chain["resume_sha256"]
    # The uploaded checkpoint was exactly round one's verified resume_latest.pt.
    assert fake.resume_checks == [
        (
            f"colab/{second_chain['session']}",
            sha256_file(first_checkpoint),
            "15",
        )
    ]

    cli.infer(context.config_path, backend="colab")
    assert fake.exec_specs[-1]["infer"]["checkpoints"] == ["model_15.pt", "model_30.pt"]
    third = _state(context)
    assert third.data["outputs"]["infer"]["source_backend"] == "colab"
    assert third.data["outputs"]["infer"]["kind"] == "infer"
    assert cli._latest_artifact(context, "infer") == Path(third.data["outputs"]["infer"]["output_dir"])

    # Every GPU stage produced exactly one managed allocation and one proven release.
    _assert_released(fake, 5)
    ledger = third.data["colab_cu_ledger"]
    assert [entry["role"] for entry in ledger] == ["smoke", "preprocess", "train", "train", "infer"]
    assert all(entry["released"] is True and entry["ok"] is True for entry in ledger)
    assert third.total_colab_cu_spent() == pytest.approx(2.5)
    assert [call["project_spent_cu"] for call in fake.budget_calls] == [0.0, 0.5, 1.0, 1.5, 2.0]

    # Local run versions are monotonic per stage (train used v1 then v2).
    assert (context.artifacts_root / "train" / "colab_v1").is_dir()
    assert (context.artifacts_root / "train" / "colab_v2").is_dir()
    assert third.data["colab_runs"]["train"]["version"] == 2

    cli.status(context.config_path)
    status_out = capsys.readouterr().out
    assert "backend: colab" in status_out
    assert "colab CU spent: 2.50 / 8.00" in status_out
    assert "smoke receipt: verified ok" in status_out
    assert "backend=colab" in status_out
    assert "step=30" in status_out
    cli.quota(context.config_path, backend="colab")
    quota_out = capsys.readouterr().out
    assert "Colab balance: 97.50 CU" in quota_out
    assert "project CU spent: 2.50 / 8.00" in quota_out
    cli.sessions(context.config_path)
    assert "no active Colab sessions" in capsys.readouterr().out
    cli.stop_session(context.config_path)
    assert "no active Colab sessions belong" in capsys.readouterr().out
    cli.recover(context.config_path, backend="colab")
    assert "no orphaned Colab sessions" in capsys.readouterr().out


def test_colab_failed_stage_still_records_cu_and_releases(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    fake.fail_modes.add("smoke")
    with pytest.raises(ColabExecError, match="simulated remote failure"):
        cli.smoke_test(context.config_path, backend="colab")
    state = _state(context)
    _assert_released(fake, 1)
    assert "smoke" not in state.data["outputs"]
    ledger = state.data["colab_cu_ledger"]
    assert len(ledger) == 1
    assert ledger[0]["role"] == "smoke"
    assert ledger[0]["ok"] is False
    assert ledger[0]["released"] is True
    assert state.total_colab_cu_spent() == pytest.approx(0.5)


def test_pre_yield_verified_release_settles_with_actual_balance(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    fake.fail_modes.add("pre_yield_receipt")
    with pytest.raises(ColabError, match="post-allocation usage failed"):
        cli.smoke_test(context.config_path, backend="colab")
    ledger = _state(context).data["colab_cu_ledger"]
    assert len(ledger) == 1
    entry = ledger[0]
    # The exception carried a release receipt, so the reservation is settled (not
    # unresolved) with the verified post-stop balance.
    assert entry["status"] == "settled"
    assert entry["released"] is True
    assert entry["ok"] is False
    assert entry["gpu"] == "L4"
    assert entry["endpoint"] == "https://vm.example"
    assert entry["balance_after"] == pytest.approx(99.5)
    assert entry["cu_spent"] == pytest.approx(0.5)
    assert fake.allocations == 1


def test_colab_stage_never_publishes_after_a_conflicting_release_endpoint(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    original = fake.managed_session
    recorded_endpoint = "https://vm-recorded.example"
    conflicting_endpoint = "https://vm-conflict.example"

    @contextmanager
    def managed_session(session: str, **kwargs: Any) -> Iterator[Any]:
        on_endpoint = kwargs.pop("on_endpoint", None)
        with original(session, on_endpoint=None, **kwargs) as run:
            # The ledger records A while the managed release evidence claims B.
            run.endpoint = conflicting_endpoint
            if on_endpoint is not None:
                on_endpoint(recorded_endpoint)
            yield run

    fake.managed_session = managed_session  # type: ignore[method-assign]
    with pytest.raises(ColabError, match="settlement did not confirm release"):
        cli.smoke_test(context.config_path, backend="colab")
    state = _state(context)
    entry = state.data["colab_cu_ledger"][0]
    assert entry["endpoint"] == recorded_endpoint
    assert entry["status"] == "unresolved"
    assert entry["released"] is False
    assert "smoke" not in state.data.get("outputs", {})
    # The download stayed in the hidden holding area; nothing was promoted or published.
    assert not (context.artifacts_root / "smoke" / "colab_v1").exists()
    assert (context.work_dir / ".pending_artifacts" / "smoke_colab_v1").is_dir()


def test_colab_stage_rolls_back_promotion_when_the_state_commit_fails(
    colab_env: tuple[cli.Context, FakeStageClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _fake = colab_env
    _prepare(context)
    original_save = st.RunState.save
    failed = [False]

    def flaky_save(self: st.RunState) -> None:
        if (
            getattr(self, "_transaction_depth", 0)
            and not getattr(self, "_defer_saves", False)
            and not failed[0]
        ):
            failed[0] = True
            raise OSError("simulated state commit failure")
        return original_save(self)

    monkeypatch.setattr(st.RunState, "save", flaky_save)
    with pytest.raises(OSError, match="simulated state commit failure"):
        cli.smoke_test(context.config_path, backend="colab")
    assert failed[0]
    state = _state(context)
    entry = state.data["colab_cu_ledger"][0]
    # The transaction rolled back, but the outer handler retried and settled the release.
    assert entry["status"] == "settled"
    assert entry["released"] is True
    # The promoted directory was moved back; the download remains unpublished.
    assert not (context.artifacts_root / "smoke" / "colab_v1").exists()
    assert (context.work_dir / ".pending_artifacts" / "smoke_colab_v1").is_dir()


def test_colab_stage_keeps_promotion_when_interrupted_after_the_commit(
    colab_env: tuple[cli.Context, FakeStageClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _fake = colab_env
    _prepare(context)
    original_save = st.RunState.save
    interrupted = [False]

    def interrupted_save(self: st.RunState) -> None:
        original_save(self)
        if (
            getattr(self, "_transaction_depth", 0)
            and not getattr(self, "_defer_saves", False)
            and not interrupted[0]
        ):
            interrupted[0] = True
            raise KeyboardInterrupt("simulated interrupt after commit")

    monkeypatch.setattr(st.RunState, "save", interrupted_save)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt after commit"):
        cli.smoke_test(context.config_path, backend="colab")
    assert interrupted[0]
    state = _state(context)
    entry = state.data["colab_cu_ledger"][0]
    # state.json committed before the interrupt: keep both the ledger and the artifact.
    assert entry["status"] == "settled"
    assert entry["released"] is True
    assert entry["ok"] is True
    assert state.data["outputs"]["smoke"]["source_backend"] == "colab"
    assert (context.artifacts_root / "smoke" / "colab_v1").is_dir()
    assert not (context.work_dir / ".pending_artifacts" / "smoke_colab_v1").exists()


def test_colab_stage_keeps_promotion_when_the_post_commit_reload_fails(
    colab_env: tuple[cli.Context, FakeStageClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A committed registry entry must never point at a directory the rollback removed."""
    context, _fake = colab_env
    _prepare(context)
    original_save = st.RunState.save
    original_load = cli._load_state
    interrupted = [False]
    reload_failed = [False]

    def interrupted_save(self: st.RunState) -> None:
        original_save(self)
        if (
            getattr(self, "_transaction_depth", 0)
            and not getattr(self, "_defer_saves", False)
            and not interrupted[0]
        ):
            interrupted[0] = True
            raise KeyboardInterrupt("simulated interrupt after the committed save")

    def failing_reload(ctx: cli.Context) -> st.RunState:
        if interrupted[0] and not reload_failed[0]:
            reload_failed[0] = True
            raise OSError("simulated state reload failure")
        return original_load(ctx)

    monkeypatch.setattr(st.RunState, "save", interrupted_save)
    monkeypatch.setattr(cli, "_load_state", failing_reload)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt after the committed save"):
        cli.smoke_test(context.config_path, backend="colab")
    assert interrupted[0] and reload_failed[0]
    final = context.artifacts_root / "smoke" / "colab_v1"
    # The reload failed, so the promotion could not be proven pending: keep it.
    assert final.is_dir()
    assert not (context.work_dir / ".pending_artifacts" / "smoke_colab_v1").exists()
    state = _state(context)
    entry = state.data["colab_cu_ledger"][0]
    assert entry["status"] == "settled"
    assert entry["released"] is True
    # The persisted registry still points at an existing directory.
    output_dir = Path(state.data["outputs"]["smoke"]["output_dir"])
    assert output_dir == final
    assert output_dir.is_dir()


def test_colab_stage_rolls_back_an_uncommitted_rename_when_interrupted(
    colab_env: tuple[cli.Context, FakeStageClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The interrupt lands after the rename but before any promotion flag could be set."""
    context, _fake = colab_env
    _prepare(context)
    original_commit = cli._commit_pending_colab_artifact

    def interrupting_commit(pending: Path, final: Path) -> Path:
        original_commit(pending, final)
        raise KeyboardInterrupt("simulated interrupt immediately after artifact rename")

    monkeypatch.setattr(cli, "_commit_pending_colab_artifact", interrupting_commit)
    with pytest.raises(KeyboardInterrupt, match="immediately after artifact rename"):
        cli.smoke_test(context.config_path, backend="colab")
    state = _state(context)
    entry = state.data["colab_cu_ledger"][0]
    # The locked reload proved the ledger is still pending, so the rename was rolled back
    # before the outer handler retried and settled the release.
    assert entry["status"] == "settled"
    assert entry["released"] is True
    assert "smoke" not in state.data.get("outputs", {})
    assert not (context.artifacts_root / "smoke" / "colab_v1").exists()
    assert (context.work_dir / ".pending_artifacts" / "smoke_colab_v1").is_dir()


def test_colab_train_enforces_base_model_verification(colab_env: tuple[cli.Context, FakeStageClient]) -> None:
    context, fake = colab_env
    _prepare(context)
    cli.smoke_test(context.config_path, backend="colab")
    cli.preprocess(context.config_path, backend="colab")
    fake.bad_base_digest = True
    with pytest.raises(typer.BadParameter, match="base_state_dict_sha256"):
        cli.train(context.config_path, max_steps=15, backend="colab")
    state = _state(context)
    _assert_released(fake, 3)
    assert "train" not in state.data["outputs"]
    assert state.latest_resume() is None
    assert state.data["colab_cu_ledger"][-1]["ok"] is False
    assert state.data["colab_cu_ledger"][-1]["role"] == "train"


def test_colab_training_admission_carves_out_bootstrap_and_retrieval() -> None:
    assert cli._colab_training_runner_wall_minutes(720.0, 10.0) == pytest.approx(8.5)
    with pytest.raises(typer.BadParameter, match="artifact-retrieval reserve"):
        # A 120 s wall cannot buy 60 s of optimizer work after bootstrap + retrieval.
        cli._colab_training_runner_wall_minutes(120.0 / 60.0, 120.0 / 60.0)


def test_colab_train_refuses_a_post_upload_window_below_60s_of_real_work(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    cli.smoke_test(context.config_path, backend="colab")
    cli.preprocess(context.config_path, backend="colab")
    fake.effective_wall_minutes = 2.0
    with pytest.raises(typer.BadParameter, match="artifact-retrieval reserve"):
        cli.train(context.config_path, max_steps=15, backend="colab")
    assert not any(spec["mode"] == "train" for spec in fake.exec_specs)
    ledger = _state(context).data["colab_cu_ledger"]
    assert ledger[-1]["role"] == "train"
    assert ledger[-1]["released"] is True


def test_colab_download_mode_derives_the_vm_download_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ddsp_auto_trainer import pretrain

    context, _config = _make_context(tmp_path, pretrain_source="download")
    _install_pretrain_mocks(monkeypatch, context)
    project_manifest = pretrain.load_pretrain_manifest(context.paths.pretrain_manifest)
    base_model = context.config.pretrain.base_model
    staging = context.staging_root / "colab" / "pretrain"
    staging.mkdir(parents=True)
    compat = staging / pretrain.COMPAT_REPORT_NAME
    compat.write_text('{"ok": true}', encoding="utf-8")
    model_entry = project_manifest.base_models[base_model].expected.model_entry
    entries: list[dict[str, Any]] = [
        {
            "name": f"{base_model}__{model_entry}",
            "role": "base_model_checkpoint",
            "install_path": f"pretrain/{model_entry}",
            "sha256": project_manifest.base_models[base_model].sha256,
            "size": project_manifest.base_models[base_model].size,
        },
        {"name": pretrain.COMPAT_REPORT_NAME, "role": "compat_report"},
    ]
    for asset_name, asset in sorted(project_manifest.assets.items()):
        for item in asset.install:
            entries.append(
                {
                    "name": f"{asset_name}__{Path(item.dest).name}",
                    "role": asset_name,
                    "install_path": item.dest,
                    "sha256": item.sha256,
                    "size": item.size,
                }
            )
    sidecar = staging / pretrain.STAGING_MANIFEST_NAME
    sidecar.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ddsp_svc": project_manifest.ddsp_svc.model_dump(),
                "base_model": base_model,
                "state_dict_sha256": "e" * 64,
                "files": entries,
            }
        ),
        encoding="utf-8",
    )
    state = _state(context)
    state.data["local_artifacts"]["pretrain"] = {
        "role": "pretrain",
        "staging_dir": str(staging.resolve()),
        "manifest_path": str(sidecar.resolve()),
        "manifest_sha256": sha256_file(sidecar),
        "content_sha256": None,
        "files": [
            {
                "path": pretrain.COMPAT_REPORT_NAME,
                "sha256": sha256_file(compat),
                "size_bytes": compat.stat().st_size,
            }
        ],
    }
    state.save()

    spec = cli._colab_spec(context, mode="smoke", run_version=1, session="ddsp63-smoke-smoke-20261202-101010")
    uploads: list[tuple[Path, str]] = []
    pretrain_input, download, manifest_path = cli._colab_pretrain_plan(context, state, spec, uploads)
    assert pretrain_input == {"path": pretrain.COLAB_PRETRAIN_TARGET_DIR}
    assert download is not None
    assert download["target_dir"] == pretrain.COLAB_PRETRAIN_TARGET_DIR
    base_asset = next(asset for asset in download["assets"] if asset["kind"] == "sf_dlc")
    assert base_asset["state_dict_sha256"] == "e" * 64
    assert manifest_path == sidecar
    # Download mode uploads only the sidecar + compatibility report, never the asset blobs.
    assert {remote for _local, remote in uploads} == {
        f"{pretrain.COLAB_PRETRAIN_TARGET_DIR}/{sidecar.name}",
        f"{pretrain.COLAB_PRETRAIN_TARGET_DIR}/{compat.name}",
    }


def test_snapshot_uploads_rejects_a_source_mutated_after_preflight_approval(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.bin"
    source.write_bytes(b"approved-bytes")
    approved = {source.resolve(): (sha256_file(source), source.stat().st_size)}
    source.write_bytes(b"mutated-after-approval")
    with pytest.raises(typer.BadParameter, match="changed after preflight approval"):
        cli._snapshot_uploads([(source, "/content/ddsp_in/input.bin")], tmp_path / "snapshot", approved)


def test_second_preprocess_keeps_the_previous_versioned_feature_tree(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, _fake = colab_env
    _prepare(context)
    cli.preprocess(context.config_path, backend="colab")
    features_root = context.staging_root / "colab" / "features"
    first = features_root / "v1"
    assert (first / "preprocess_manifest.json").is_file()
    marker = first / "operator-note.txt"
    marker.write_bytes(b"keep the previous feature tree")

    cli.preprocess(context.config_path, backend="colab")
    assert (features_root / "v2" / "preprocess_manifest.json").is_file()
    assert marker.read_bytes() == b"keep the previous feature tree"


def test_colab_failed_release_does_not_publish_and_blocks_the_next_run(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    fake.fail_modes.add("release")
    with pytest.raises(ColabReleaseError, match="simulated release failure"):
        cli.smoke_test(context.config_path, backend="colab")
    state = _state(context)
    assert "smoke" not in state.data["outputs"]
    ledger = state.data["colab_cu_ledger"]
    assert len(ledger) == 1
    assert ledger[0]["status"] == "unresolved"
    assert ledger[0]["released"] is False
    assert state.total_colab_cu_spent() >= ledger[0]["reserved_cu"]
    # Unproven release must block any new GPU allocation until it is reconciled.
    fake.fail_modes.clear()
    with pytest.raises(st.StateError, match="unreconciled Colab reservation"):
        cli.smoke_test(context.config_path, backend="colab")
    assert fake.allocations == 1


def test_colab_allocation_failure_settles_the_reservation_conservatively(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    fake.fail_modes.add("allocate")
    with pytest.raises(ColabAllocationError, match="simulated allocation failure"):
        cli.smoke_test(context.config_path, backend="colab")
    state = _state(context)
    assert "smoke" not in state.data["outputs"]
    entry = state.data["colab_cu_ledger"][0]
    assert entry["status"] == "unresolved"
    assert entry["cu_spent"] == pytest.approx(entry["reserved_cu"])
    assert state.total_colab_cu_spent() == pytest.approx(entry["reserved_cu"])
    with pytest.raises(st.StateError, match="unreconciled Colab reservation"):
        cli.smoke_test(context.config_path, backend="colab")
    assert fake.allocations == 0


def test_equal_step_train_output_keeps_both_pointers_aligned(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, _fake = colab_env
    state = _state(context)
    session = "ddsp63-smoke-train-20261202-101010"
    first = _train_verified(context.paths.work_dir, version=1, step=15, session=session)
    state.record_verified_output(first)
    checkpoint = Path(first.output_dir) / "resume_latest.pt"
    state.advance_resume_chain(
        first,
        source_backend="colab",
        local_resume_path=checkpoint,
        resume_sha256=sha256_file(checkpoint),
        global_step=15,
        output_dir=first.output_dir,
        base_state_dict_sha256="c" * 64,
        gpu_tier="l4",
        session=session,
        completed_steps=15,
    )
    active_before = dict(state.data["outputs"]["train"])
    chain_before = dict(state.latest_resume())

    second = _train_verified(context.paths.work_dir, version=2, step=15, session=session)
    cli._publish_colab_train_outputs(
        state,
        second,
        Path(second.output_dir),
        SimpleNamespace(session=session),
        {"step": 15, "completed_steps": 15, "initialized_from": "resume"},
    )
    after = _state(context)
    assert after.data["outputs"]["train"] == active_before
    assert after.latest_resume() == chain_before
    assert any(
        entry["kernel_version"] == 2 and entry["path"] == "model_15.pt" for entry in after.data["milestones"]
    )


def test_colab_train_publication_refuses_zero_update_summaries(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, _fake = colab_env
    state = _state(context)
    session = "ddsp63-smoke-train-20261202-101010"

    fresh_zero = _train_verified(
        context.paths.work_dir, version=1, step=15, session=session, completed_steps=0
    )
    with pytest.raises(typer.BadParameter, match="zero optimizer updates"):
        cli._prepare_colab_train_outputs(
            state,
            fresh_zero,
            Path(fresh_zero.output_dir),
            SimpleNamespace(gpu="L4"),
            expected_base_state_dict_sha256="c" * 64,
        )

    first = _train_verified(context.paths.work_dir, version=2, step=15, session=session)
    state.record_verified_output(first)
    checkpoint = Path(first.output_dir) / "resume_latest.pt"
    state.advance_resume_chain(
        first,
        source_backend="colab",
        local_resume_path=checkpoint,
        resume_sha256=sha256_file(checkpoint),
        global_step=15,
        output_dir=first.output_dir,
        base_state_dict_sha256="c" * 64,
        gpu_tier="l4",
        session=session,
        completed_steps=15,
    )
    resumed_zero = _train_verified(
        context.paths.work_dir,
        version=3,
        step=30,
        session=session,
        completed_steps=15,
        initialized_from="resume",
    )
    with pytest.raises(typer.BadParameter, match="did not strictly increase"):
        cli._prepare_colab_train_outputs(
            state,
            resumed_zero,
            Path(resumed_zero.output_dir),
            SimpleNamespace(gpu="L4"),
            expected_base_state_dict_sha256="c" * 64,
        )


def test_stale_kaggle_completion_cannot_roll_back_a_newer_step(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, _fake = colab_env
    state = _state(context)
    session = "ddsp63-smoke-train-20261202-101010"
    newer = _train_verified(context.paths.work_dir, version=45, step=45, session=session)
    cli._finish_train_outputs(state, newer, Path(newer.output_dir))
    stale = _train_verified(context.paths.work_dir, version=30, step=30, session=session)
    cli._finish_train_outputs(state, stale, Path(stale.output_dir))
    after = _state(context)
    assert after.data["outputs"]["train"]["global_step"] == 45
    assert after.latest_resume()["global_step"] == 45


def test_colab_publication_rechecks_completed_steps_under_the_lock(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, _fake = colab_env
    stale = _state(context)
    session = "ddsp63-smoke-train-20261202-101010"

    # A concurrent writer publishes a newer round while the stage still holds the
    # publication transaction's stale registry snapshot.
    concurrent = _state(context)
    newer = _train_verified(context.paths.work_dir, version=1, step=30, session=session)
    concurrent.record_verified_output(newer, completed_steps=30)
    checkpoint = Path(newer.output_dir) / "resume_latest.pt"
    concurrent.advance_resume_chain(
        newer,
        source_backend="colab",
        local_resume_path=checkpoint,
        resume_sha256=sha256_file(checkpoint),
        global_step=30,
        output_dir=newer.output_dir,
        base_state_dict_sha256="c" * 64,
        gpu_tier="l4",
        session=session,
        completed_steps=30,
    )

    candidate = _train_verified(
        context.paths.work_dir,
        version=2,
        step=40,
        session=session,
        completed_steps=20,
        initialized_from="resume",
    )
    prepared = {
        "step": 40,
        "completed_steps": 20,
        "initialized_from": "resume",
        "resume_sha256": sha256_file(Path(candidate.output_dir) / "resume_latest.pt"),
        "base_state_dict_sha256": "c" * 64,
        "gpu_tier": "l4",
    }
    with pytest.raises(typer.BadParameter, match="did not strictly increase"), stale.transaction():
        cli._publish_colab_train_outputs(
            stale,
            candidate,
            Path(candidate.output_dir),
            SimpleNamespace(session=session),
            prepared,
        )
    after = _state(context)
    assert after.latest_resume()["global_step"] == 30
    assert after.latest_resume()["completed_steps"] == 30
    assert after.data["outputs"]["train"]["kernel_version"] == 1


def test_long_exception_reason_never_clips_the_owned_sentinel(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)

    @contextmanager
    def failing_managed_session(session: str, **_kwargs: Any) -> Iterator[Any]:
        raise ColabAllocationError(
            "x" * 500,
            unresolved_endpoint="<unidentified active assignment>",
            foreign_endpoint="https://vm-foreign.example",
        )
        yield  # pragma: no cover

    fake.managed_session = failing_managed_session  # type: ignore[method-assign]
    with pytest.raises(ColabAllocationError):
        cli.smoke_test(context.config_path, backend="colab")
    entry = _state(context).data["colab_cu_ledger"][-1]
    assert entry["endpoint"] is None
    assert entry["foreign_endpoint"] == "https://vm-foreign.example"
    assert len(entry["unresolved_reason"]) <= 240
    # The 500-character exception must not truncate the only owned-VM identity we have.
    assert entry["unresolved_reason"].startswith(
        "[unresolved owned identity: <unidentified active assignment>]"
    )


def test_kaggle_feature_provenance_requires_the_pinned_staged_manifest(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, _fake = colab_env
    state = _state(context)
    staging = context.staging_root / "kaggle" / "features"
    staging.mkdir(parents=True)
    manifest = staging / "preprocess_manifest.json"
    manifest.write_bytes(b'{"pinned": true}')
    state.record_dataset(
        "features",
        dataset_ref="alice/proj-features",
        version=1,
        is_private=True,
        manifest_sha256=sha256_file(manifest),
    )
    assert cli._feature_provenance_manifest(context, state, backend="kaggle") == manifest
    manifest.write_bytes(b'{"pinned": false}')
    with pytest.raises(typer.BadParameter, match="does not match the pinned"):
        cli._feature_provenance_manifest(context, state, backend="kaggle")


def test_recover_reports_unnamed_sessions_then_reconciles_proven_stops(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    _prepare(context)
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session="ddsp63-smoke-smoke-20261202-101010",
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    # Simulate a reservation left behind by a process that has since exited.
    state.data["colab_cu_ledger"][0]["owner_pid"] = 2_000_000
    state.save()
    fake.listed_sessions = [
        SimpleNamespace(name="?", endpoint="https://vm.example", hardware="L4", is_orphan=True)
    ]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "WARNING: unnamed Colab session" in out.err
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "pending"

    fake.listed_sessions = []
    cli.recover(context.config_path, backend="colab")
    reconciled = _state(context).data["colab_cu_ledger"][0]
    assert reconciled["status"] == "reconciled"
    assert "reconciled Colab run" in capsys.readouterr().out


def test_recover_refuses_a_reservation_owned_by_a_live_process(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    _prepare(context)
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session="ddsp63-smoke-smoke-20261202-101010",
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    assert _state(context).data["colab_cu_ledger"][0]["owner_pid"] == os.getpid()
    fake.listed_sessions = []
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert f"live process {os.getpid()}" in out.err
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "pending"
    cli.recover(context.config_path, backend="colab", force=True)
    out = capsys.readouterr()
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "reconciled"
    assert "reconciled Colab run" in out.out


def test_recover_never_stops_a_live_pid_reservation_by_session_name(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session="ddsp63-smoke-smoke-20261202-101010",
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    fake.listed_sessions = [
        SimpleNamespace(
            name="ddsp63-smoke-smoke-20261202-101010",
            endpoint="https://vm-live.example",
            hardware="L4",
            is_orphan=False,
        )
    ]
    stopped: list[str] = []
    original_stop = fake.stop_session

    def stop_session(
        session: str,
        verify_released: bool = True,
        *,
        expected_endpoint: str | None = None,
    ) -> bool:
        stopped.append(session)
        return original_stop(session, verify_released, expected_endpoint=expected_endpoint)

    fake.stop_session = stop_session  # type: ignore[method-assign]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert stopped == []
    assert "owned by live Colab reservation" in out.err
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "pending"


def test_recover_refuses_unknown_endpoint_reconciliation_when_final_listing_has_orphan(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session="ddsp63-smoke-smoke-20261202-101010",
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    state.data["colab_cu_ledger"][0]["owner_pid"] = 2_000_000  # stale process
    state.save()
    listings = [
        [],
        [
            SimpleNamespace(
                name="?",
                endpoint="https://orphan.example",
                hardware="T4",
                is_orphan=True,
            )
        ],
    ]
    fake.list_sessions = lambda: listings.pop(0)  # type: ignore[method-assign]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "live endpoint/assignment" in out.err
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "pending"


def test_recover_refuses_a_same_name_replacement_without_stopping(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = "https://vm-original.example"
    entry["owner_pid"] = 2_000_000  # crashed process
    state.save()
    fake.listed_sessions = [
        SimpleNamespace(
            name=session,
            endpoint="https://vm-replacement.example",
            hardware="L4",
            is_orphan=False,
        )
    ]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    # Recover must refuse by name: the advertised endpoint is not the one the ledger
    # recorded, so the client is never asked to stop anything.
    assert "same-name replacement" in out.err
    assert fake.stop_calls == []
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "pending"


def test_recover_stops_a_pruned_owned_endpoint_through_its_local_mapping(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    endpoint = "https://vm-pruned.example"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = endpoint
    entry["owner_pid"] = 2_000_000  # crashed process
    state.save()
    fake.local_sessions[session] = session_record(session, endpoint)
    stopped = [False]

    def list_sessions() -> list[Any]:
        if stopped[0]:
            return []
        # The listing prunes the private mapping before returning the unnamed row.
        fake.local_sessions.pop(session, None)
        return [SimpleNamespace(name="?", endpoint=endpoint, hardware="L4", is_orphan=True)]

    original_stop = fake.stop_session

    def stop_session(
        session_name: str,
        verify_released: bool = True,
        *,
        expected_endpoint: str | None = None,
        allow_pruned_local_match: bool = False,
    ) -> bool:
        stopped[0] = True
        return original_stop(
            session_name,
            verify_released,
            expected_endpoint=expected_endpoint,
            allow_pruned_local_match=allow_pruned_local_match,
        )

    fake.list_sessions = list_sessions  # type: ignore[method-assign]
    fake.stop_session = stop_session  # type: ignore[method-assign]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "pruned local mapping" in out.out
    assert fake.stop_calls == [(session, endpoint)]
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "reconciled"


def test_recover_restores_a_mapping_pruned_before_the_endpoint_reappears(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    endpoint = "https://vm-late.example"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = endpoint
    entry["owner_pid"] = 2_000_000  # crashed process
    state.save()
    fake.local_sessions[session] = session_record(session, endpoint)
    stopped = [False]
    calls = [0]

    def list_sessions() -> list[Any]:
        calls[0] += 1
        if stopped[0]:
            return []
        # The probe omits the assignment and prunes the private mapping; the endpoint
        # only reappears as an unnamed row on the final listing.
        fake.local_sessions.pop(session, None)
        if calls[0] == 1:
            return []
        return [SimpleNamespace(name="?", endpoint=endpoint, hardware="L4", is_orphan=True)]

    original_stop = fake.stop_session

    def stop_session(
        session_name: str,
        verify_released: bool = True,
        *,
        expected_endpoint: str | None = None,
        allow_pruned_local_match: bool = False,
    ) -> bool:
        stopped[0] = True
        return original_stop(
            session_name,
            verify_released,
            expected_endpoint=expected_endpoint,
            allow_pruned_local_match=allow_pruned_local_match,
        )

    fake.list_sessions = list_sessions  # type: ignore[method-assign]
    fake.stop_session = stop_session  # type: ignore[method-assign]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "pruned local mapping" in out.out
    assert fake.stop_calls == [(session, endpoint)]
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "reconciled"


def test_recover_restores_mappings_when_the_first_listing_prunes_and_raises(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    endpoint = "https://vm-late-named.example"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = endpoint
    entry["owner_pid"] = 2_000_000  # crashed process
    state.save()
    fake.local_sessions[session] = session_record(session, endpoint)

    def failing_list_sessions() -> list[Any]:
        # The first probe prunes the private mapping and then fails.
        fake.local_sessions.pop(session, None)
        raise ColabError("transient listing failure")

    fake.list_sessions = failing_list_sessions  # type: ignore[method-assign]
    with pytest.raises(ColabError, match="transient listing failure"):
        cli.recover(context.config_path, backend="colab")
    # recover's finally restored the mapping even though the listing raised.
    assert fake.local_sessions == {session: session_record(session, endpoint)}
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "pending"

    # The endpoint now reappears under its own name only on the final listing.
    stopped = [False]
    calls = [0]

    def late_named_list_sessions() -> list[Any]:
        calls[0] += 1
        if stopped[0]:
            return []
        fake.local_sessions.pop(session, None)
        if calls[0] == 1:
            return []
        return [SimpleNamespace(name=session, endpoint=endpoint, hardware="L4", is_orphan=False)]

    original_stop = fake.stop_session

    def stop_session(
        session_name: str,
        verify_released: bool = True,
        *,
        expected_endpoint: str | None = None,
        allow_pruned_local_match: bool = False,
    ) -> bool:
        stopped[0] = True
        return original_stop(
            session_name,
            verify_released,
            expected_endpoint=expected_endpoint,
            allow_pruned_local_match=allow_pruned_local_match,
        )

    fake.list_sessions = late_named_list_sessions  # type: ignore[method-assign]
    fake.stop_session = stop_session  # type: ignore[method-assign]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "pruned local mapping" in out.out
    assert fake.stop_calls == [(session, endpoint)]
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "reconciled"


def test_recover_recovers_a_truncated_sessions_file_from_the_sidecar(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    endpoint = "https://vm-sidecar.example"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = endpoint
    entry["owner_pid"] = 2_000_000  # crashed process
    state.save()
    # sessions.json was truncated by an interrupted colab-cli write; only the private
    # recovery sidecar still holds the mapping.
    fake.recovery_entries[session] = session_record(session, endpoint)
    stopped = [False]
    calls = [0]

    def list_sessions() -> list[Any]:
        calls[0] += 1
        if stopped[0]:
            return []
        fake.local_sessions.pop(session, None)
        if calls[0] == 1:
            return []
        return [SimpleNamespace(name="?", endpoint=endpoint, hardware="L4", is_orphan=True)]

    original_stop = fake.stop_session

    def stop_session(
        session_name: str,
        verify_released: bool = True,
        *,
        expected_endpoint: str | None = None,
        allow_pruned_local_match: bool = False,
    ) -> bool:
        stopped[0] = True
        return original_stop(
            session_name,
            verify_released,
            expected_endpoint=expected_endpoint,
            allow_pruned_local_match=allow_pruned_local_match,
        )

    fake.list_sessions = list_sessions  # type: ignore[method-assign]
    fake.stop_session = stop_session  # type: ignore[method-assign]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "pruned local mapping" in out.out
    assert fake.stop_calls == [(session, endpoint)]
    assert fake.recovery_entries == {}
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "reconciled"


def test_recover_prefers_the_complete_sidecar_backup_over_a_same_name_replacement(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    """sessions.json B must not mask the complete sidecar record for the reserved A."""
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    owned = "https://vm-owned.example"
    replacement = "https://vm-replacement.example"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = owned
    entry["owner_pid"] = 2_000_000  # crashed process
    state.save()
    fake.local_sessions[session] = session_record(session, replacement)
    fake.recovery_entries[session] = session_record(session, owned)
    restored: list[tuple[str, dict[str, Any]]] = []
    original_restore = fake._restore_local_session_entry

    def restore(session_name: str, restored_entry: Any) -> bool:
        restored.append((session_name, dict(restored_entry)))
        return original_restore(session_name, restored_entry)

    fake._restore_local_session_entry = restore  # type: ignore[method-assign]
    stopped = [False]

    def list_sessions() -> list[Any]:
        if stopped[0]:
            return []
        # The listing prunes the replacement B and shows only our owned endpoint as `[?]`.
        fake.local_sessions.pop(session, None)
        return [SimpleNamespace(name="?", endpoint=owned, hardware="L4", is_orphan=True)]

    original_stop = fake.stop_session

    def stop_session(
        session_name: str,
        verify_released: bool = True,
        *,
        expected_endpoint: str | None = None,
        allow_pruned_local_match: bool = False,
    ) -> bool:
        stopped[0] = True
        return original_stop(
            session_name,
            verify_released,
            expected_endpoint=expected_endpoint,
            allow_pruned_local_match=allow_pruned_local_match,
        )

    fake.list_sessions = list_sessions  # type: ignore[method-assign]
    fake.stop_session = stop_session  # type: ignore[method-assign]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "pruned local mapping" in out.out
    # recover restored the complete backup for A, then stopped exactly that endpoint.
    assert restored == [(session, session_record(session, owned))]
    assert fake.stop_calls == [(session, owned)]
    assert fake.recovery_entries == {}
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "reconciled"


def test_recover_refuses_unknown_endpoint_reconciliation_when_session_is_still_listed(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    state.data["colab_cu_ledger"][0]["owner_pid"] = 2_000_000  # crashed process
    state.save()
    listings = [
        [],
        [
            SimpleNamespace(
                name=session,
                endpoint=None,
                hardware="T4",
                is_orphan=False,
            )
        ],
    ]
    fake.list_sessions = lambda: listings.pop(0)  # type: ignore[method-assign]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "live endpoint/assignment" in out.err
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "pending"


def test_recover_refuses_a_prefix_session_without_an_open_reservation(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    fake.listed_sessions = [
        SimpleNamespace(
            name="ddsp63-smoke-smoke-20261202-101010",
            endpoint="https://vm-unregistered.example",
            hardware="L4",
            is_orphan=False,
        )
    ]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "not matched by any open project reservation" in out.err
    assert fake.stop_calls == []


def test_recover_refuses_a_reservation_without_a_recorded_endpoint(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    state.data["colab_cu_ledger"][0]["owner_pid"] = 2_000_000  # crashed process
    state.save()
    fake.listed_sessions = [
        SimpleNamespace(
            name=session,
            endpoint="https://vm-unrecorded.example",
            hardware="L4",
            is_orphan=False,
        )
    ]
    cli.recover(context.config_path, backend="colab")
    out = capsys.readouterr()
    assert "has no recorded endpoint" in out.err
    assert fake.stop_calls == []
    assert _state(context).data["colab_cu_ledger"][0]["status"] == "pending"


def test_stop_session_explicit_refuses_a_blind_stop_when_the_session_is_not_listed(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    fake.listed_sessions = []
    cli.stop_session(context.config_path, session=session)
    out = capsys.readouterr()
    assert "not listed by Colab; refusing a blind name-only stop" in out.err
    assert fake.stop_calls == []
    assert fake.scrubbed_sessions == []


def test_stop_session_explicit_pins_the_listed_endpoint(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    fake.listed_sessions = [
        SimpleNamespace(
            name=session,
            endpoint="https://vm-explicit.example",
            hardware="L4",
            is_orphan=False,
        )
    ]
    cli.stop_session(context.config_path, session=session)
    assert fake.stop_calls == [(session, "https://vm-explicit.example")]
    assert fake.scrubbed_sessions == [session]


def test_stop_session_explicit_refuses_a_blank_endpoint(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    fake.listed_sessions = [SimpleNamespace(name=session, endpoint="  ", hardware="L4", is_orphan=False)]
    cli.stop_session(context.config_path, session=session)
    out = capsys.readouterr()
    assert "no advertised endpoint" in out.err
    assert fake.stop_calls == []


def test_stop_session_explicit_refuses_multiple_matches(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    fake.listed_sessions = [
        SimpleNamespace(name=session, endpoint="https://vm-a.example", hardware="L4", is_orphan=False),
        SimpleNamespace(name=session, endpoint="https://vm-b.example", hardware="L4", is_orphan=False),
    ]
    cli.stop_session(context.config_path, session=session)
    out = capsys.readouterr()
    assert "listed multiple times" in out.err
    assert fake.stop_calls == []


def test_stop_session_sweep_stops_only_the_ledger_recorded_endpoint(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    unregistered = "ddsp63-smoke-smoke-20261202-111111"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = "https://vm-matched.example"
    entry["owner_pid"] = 2_000_000  # crashed process
    state.save()
    fake.listed_sessions = [
        SimpleNamespace(
            name=session,
            endpoint="https://vm-matched.example",
            hardware="L4",
            is_orphan=False,
        ),
        SimpleNamespace(
            name=unregistered,
            endpoint="https://vm-other.example",
            hardware="L4",
            is_orphan=False,
        ),
    ]
    cli.stop_session(context.config_path)
    out = capsys.readouterr()
    assert fake.stop_calls == [(session, "https://vm-matched.example")]
    assert "not matched by any open project reservation" in out.err
    assert unregistered not in fake.scrubbed_sessions
    assert "project CU spent" in out.out


def test_stop_session_sweep_refuses_an_unrecorded_endpoint(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    state.data["colab_cu_ledger"][0]["owner_pid"] = 2_000_000
    state.save()
    fake.listed_sessions = [
        SimpleNamespace(
            name=session,
            endpoint="https://vm-unrecorded.example",
            hardware="L4",
            is_orphan=False,
        )
    ]
    cli.stop_session(context.config_path)
    out = capsys.readouterr()
    assert "has no recorded endpoint" in out.err
    assert fake.stop_calls == []


def test_stop_session_sweep_refuses_a_same_name_replacement(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = "https://vm-original.example"
    entry["owner_pid"] = 2_000_000
    state.save()
    fake.listed_sessions = [
        SimpleNamespace(
            name=session,
            endpoint="https://vm-replacement.example",
            hardware="L4",
            is_orphan=False,
        )
    ]
    cli.stop_session(context.config_path)
    out = capsys.readouterr()
    assert "same-name replacement" in out.err
    assert fake.stop_calls == []


def test_stop_session_sweep_skips_a_live_owned_reservation(
    colab_env: tuple[cli.Context, FakeStageClient], capsys: pytest.CaptureFixture[str]
) -> None:
    context, fake = colab_env
    session = "ddsp63-smoke-smoke-20261202-101010"
    state = _state(context)
    state.reserve_colab_run(
        role="smoke",
        session=session,
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    entry = state.data["colab_cu_ledger"][0]
    entry["endpoint"] = "https://vm-live.example"
    state.save()  # owner_pid is this live test process
    fake.listed_sessions = [
        SimpleNamespace(
            name=session,
            endpoint="https://vm-live.example",
            hardware="L4",
            is_orphan=False,
        )
    ]
    cli.stop_session(context.config_path)
    out = capsys.readouterr()
    assert "owned by live Colab reservation" in out.err
    assert fake.stop_calls == []


def test_colab_stage_passes_the_reserved_balance_snapshot_to_the_client(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    cli.smoke_test(context.config_path, backend="colab")
    entry = _state(context).data["colab_cu_ledger"][-1]
    assert fake.balance_before_calls == [entry["balance_before"]]


def test_foreign_endpoint_is_never_persisted_as_the_owned_ledger_endpoint(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)

    @contextmanager
    def failing_managed_session(session: str, **_kwargs: Any) -> Iterator[Any]:
        raise ColabAllocationError(
            "owned release unverified while a foreign endpoint appeared",
            unresolved_endpoint="https://vm-owned.example",
            foreign_endpoint="https://vm-foreign.example",
        )
        yield  # pragma: no cover

    fake.managed_session = failing_managed_session  # type: ignore[method-assign]
    with pytest.raises(ColabAllocationError):
        cli.smoke_test(context.config_path, backend="colab")
    entry = _state(context).data["colab_cu_ledger"][-1]
    # Settlement must keep the owned VM (recover's target), never the foreign diagnostic.
    assert entry["endpoint"] == "https://vm-owned.example"
    assert entry["status"] == "unresolved"
    assert "https://vm-foreign.example" in entry["unresolved_reason"]
    assert "https://vm-foreign.example" not in entry["endpoint"]


def test_unidentified_owned_labels_and_long_foreign_endpoints_are_settled_separately(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    long_foreign = "https://vm-foreign-" + "x" * 300 + ".example"

    @contextmanager
    def failing_managed_session(session: str, **_kwargs: Any) -> Iterator[Any]:
        raise ColabAllocationError(
            "owned assignment identity is unresolved",
            unresolved_endpoint="<unidentified active assignment>",
            foreign_endpoint=long_foreign,
        )
        yield  # pragma: no cover

    fake.managed_session = failing_managed_session  # type: ignore[method-assign]
    with pytest.raises(ColabAllocationError):
        cli.smoke_test(context.config_path, backend="colab")
    entry = _state(context).data["colab_cu_ledger"][-1]
    # A sentinel is not a release identity: never store it in `endpoint`.
    assert entry["endpoint"] is None
    assert entry["foreign_endpoint"] == long_foreign  # never truncated by the reason limit
    assert len(entry["unresolved_reason"]) <= 240
    assert "<unidentified active assignment>" in entry["unresolved_reason"]


def test_train_and_resume_reject_a_smoke_receipt_from_another_backend(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    cli.smoke_test(context.config_path, backend="colab")
    with pytest.raises(typer.BadParameter, match="produced by backend 'colab'"):
        cli.verify_smoke(context.config_path, backend="kaggle")
    with pytest.raises(typer.BadParameter, match="produced by backend 'colab'"):
        cli.train(context.config_path, max_steps=15, backend="kaggle")
    with pytest.raises(typer.BadParameter, match="produced by backend 'colab'"):
        cli.resume(context.config_path, max_steps=15, backend="kaggle")
    assert fake.allocations == 1


def test_data_rebuilt_after_preprocess_blocks_train_before_allocation(
    colab_env: tuple[cli.Context, FakeStageClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    context, fake = colab_env
    _prepare(context)
    cli.smoke_test(context.config_path, backend="colab")
    cli.preprocess(context.config_path, backend="colab")

    dataset_dir = context.paths.dataset_dir

    def rebuilt(_config: Any, _paths: Any) -> SimpleNamespace:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        (dataset_dir / "train").mkdir(exist_ok=True)
        (dataset_dir / "train" / "clip.wav").write_bytes(b"rebuilt-wav")
        (dataset_dir / "test_singing" / "audio").mkdir(parents=True, exist_ok=True)
        (dataset_dir / "test_singing" / "audio" / "song.wav").write_bytes(b"song")
        manifest = {
            "schema_version": 1,
            "files": [{"path": "train/clip.wav"}],
            "test_singing": [{"path": "test_singing/audio/song.wav"}],
            "rebuilt": True,
        }
        (dataset_dir / remote_common.DATASET_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        (dataset_dir / "qc_report.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(n_train=1, n_val=0)

    monkeypatch.setattr("ddsp_auto_trainer.audio_pipeline.build_dataset_for_project", rebuilt)
    cli.prepare_data(context.config_path, force=True, backend="colab")

    with pytest.raises(typer.BadParameter, match="built from different inputs"):
        cli.train(context.config_path, max_steps=15, backend="colab")
    state = _state(context)
    assert fake.allocations == 2  # smoke + preprocess only; no train GPU was allocated
    assert not any(entry.get("role") == "train" for entry in state.data["colab_cu_ledger"])


def test_timeout_seconds_caps_the_colab_wall_plan(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    cli.smoke_test(context.config_path, backend="colab", timeout_seconds=600)
    assert fake.budget_calls[-1]["planned_wall_minutes"] == pytest.approx(10.0)


def test_timeout_seconds_below_the_minimum_is_rejected_before_allocation(
    colab_env: tuple[cli.Context, FakeStageClient],
) -> None:
    context, fake = colab_env
    _prepare(context)
    with pytest.raises(typer.BadParameter, match="at least 60"):
        cli.smoke_test(context.config_path, backend="colab", timeout_seconds=30)
    with pytest.raises(typer.BadParameter, match="minimum"):
        cli.smoke_test(context.config_path, backend="colab", timeout_seconds=300)
    assert fake.allocations == 0


def test_kaggle_standby_stages_an_active_colab_checkpoint(
    colab_env: tuple[cli.Context, FakeStageClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _fake = colab_env
    _prepare(context)
    cli.smoke_test(context.config_path, backend="colab")
    cli.preprocess(context.config_path, backend="colab")
    cli.train(context.config_path, max_steps=15, backend="colab")
    state = _state(context)
    chain = state.latest_resume()
    assert chain is not None and chain["source_backend"] == "colab"

    for role, ref in (
        ("pretrain", "alice/proj-pretrain"),
        ("data", "alice/proj-data"),
        ("features", "alice/proj-features"),
    ):
        state.record_dataset(role, dataset_ref=ref, version=1, is_private=True)
    kaggle_root = context.staging_root / "kaggle"
    for role, names in {
        "data": ("dataset.zip", remote_common.DATASET_MANIFEST_NAME),
        "features": ("features.tar", "preprocess_manifest.json"),
    }.items():
        staging = kaggle_root / role
        staging.mkdir(parents=True, exist_ok=True)
        for name in names:
            (staging / name).write_bytes(f"{role}:{name}".encode())

    # Pin the feature manifest exactly as `preprocess --push` records it, then mutate the
    # mutable staging copy: `_train_spec` must keep the pinned digest, not re-hash staging.
    features_manifest = kaggle_root / "features" / "preprocess_manifest.json"
    pinned_features = sha256_file(features_manifest)
    state.record_dataset(
        "features",
        dataset_ref="alice/proj-features",
        version=1,
        is_private=True,
        manifest_sha256=pinned_features,
    )
    features_manifest.write_bytes(b'{"mutated_after_pin": true}')

    monkeypatch.setattr(cli, "_owner", lambda _context: "alice")
    monkeypatch.setattr(
        cli,
        "_pretrain_pins",
        lambda _context, backend="kaggle": {
            "manifest_sha256": "a" * 64,
            "base_state_dict_sha256": "b" * 64,
        },
    )
    staged: dict[str, Path] = {}

    def fake_stage(
        _context: cli.Context,
        role: str,
        *,
        files: dict[str, Path],
        allowlist: list[str],
        title: str,
        backend: str = "kaggle",
    ) -> tuple[Path, dict[str, Any]]:
        assert backend == "kaggle"
        staged.update(files)
        return kaggle_root / role, {"files": {}}

    monkeypatch.setattr(cli, "_stage_upload", fake_stage)
    monkeypatch.setattr(cli, "KaggleClient", lambda: SimpleNamespace())
    monkeypatch.setattr(cli, "_publish_dataset", lambda *_args, **_kwargs: 7)
    spec = cli._train_spec(context, state, resume=True, max_steps=30)
    assert spec["inputs"]["resume"]["checkpoint_sha256"] == chain["checkpoint_sha256"]
    assert spec["inputs"]["resume"]["manifest_sha256"] == chain["manifest_sha256"]
    assert spec["inputs"]["resume"]["version"] == 7
    assert staged["resume_latest.pt"] == Path(chain["checkpoint_path"])
    assert staged["run_manifest.json"] == Path(chain["output_dir"]) / "run_manifest.json"
    assert sha256_file(staged["resume_latest.pt"]) == chain["checkpoint_sha256"]
    assert sha256_file(staged["run_manifest.json"]) == chain["manifest_sha256"]
    assert spec["inputs"]["features"]["manifest_sha256"] == pinned_features
