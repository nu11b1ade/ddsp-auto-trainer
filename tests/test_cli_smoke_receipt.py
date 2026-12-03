"""The pipeline gate accepts only the registered, SHA-256 verified smoke receipt."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer

from ddsp_auto_trainer import cli
from ddsp_auto_trainer import state as st
from ddsp_auto_trainer.security import sha256_file

FINGERPRINT = "a" * 64
PRETRAIN_SHA = "c" * 64


def _receipt_state(
    tmp_path: Path,
    *,
    ok: bool = True,
    backend: str = "kaggle",
    pretrain_sha: str = PRETRAIN_SHA,
    fingerprint: str = FINGERPRINT,
    with_context: bool = True,
) -> tuple[st.RunState, Path]:
    output = tmp_path / "smoke"
    output.mkdir()
    report = output / "smoke_report.json"
    report.write_text(json.dumps({"schema_version": 1, "ok": ok, "checks": []}), encoding="utf-8")
    verified = st.VerifiedOutput(
        role="smoke",
        kernel_ref="colab/proj-smoke" if backend == "colab" else "alice/proj-smoke",
        kernel_version=2,
        output_dir=str(output),
        manifest_sha256="b" * 64,
        files=(st.ArtifactFile("smoke_report.json", sha256_file(report), report.stat().st_size),),
        kind="smoke",
        source_backend=backend,
    )
    state = st.RunState.create(tmp_path / "state.json", project="demo", config_fingerprint=FINGERPRINT)
    context = (
        {
            "backend": backend,
            "pretrain_manifest_sha256": pretrain_sha,
            "config_fingerprint": fingerprint,
        }
        if with_context
        else None
    )
    state.record_verified_output(verified, receipt_context=context)
    return state, report


def _invoke(
    monkeypatch: pytest.MonkeyPatch,
    state: st.RunState,
    *,
    backend: str | None = None,
) -> None:
    context = SimpleNamespace(config=SimpleNamespace(backend="kaggle", colab=None))
    monkeypatch.setattr(cli, "_load_context", lambda _path: context)
    monkeypatch.setattr(cli, "_load_state", lambda _context: state)
    monkeypatch.setattr(cli, "_current_pretrain_manifest_sha256", lambda *_args: PRETRAIN_SHA)
    cli.verify_smoke(Path("project.yaml"), backend=backend)


def test_registered_verified_smoke_receipt_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    state, _report = _receipt_state(tmp_path)
    _invoke(monkeypatch, state)
    assert "verified smoke receipt: ok" in capsys.readouterr().out


def test_tampered_smoke_report_fails_the_receipt_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, report = _receipt_state(tmp_path)
    report.write_text(json.dumps({"ok": True, "tampered": True}), encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="no longer matches"):
        _invoke(monkeypatch, state)


def test_missing_smoke_report_fails_the_receipt_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, report = _receipt_state(tmp_path)
    report.unlink()
    with pytest.raises(typer.BadParameter, match="missing"):
        _invoke(monkeypatch, state)


def test_smoke_receipt_must_attest_ok_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, _report = _receipt_state(tmp_path, ok=False)
    with pytest.raises(typer.BadParameter, match="ok != true"):
        _invoke(monkeypatch, state)


def test_verify_smoke_requires_a_registered_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = st.RunState.create(tmp_path / "state.json", project="demo", config_fingerprint=FINGERPRINT)
    with pytest.raises(typer.BadParameter, match="no SHA-256 verified smoke output"):
        _invoke(monkeypatch, state)


def test_smoke_receipt_rejects_a_different_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, _report = _receipt_state(tmp_path, backend="colab")
    with pytest.raises(typer.BadParameter, match="produced by backend 'colab'"):
        _invoke(monkeypatch, state, backend="kaggle")


def test_smoke_receipt_rejects_changed_pretrain_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, _report = _receipt_state(tmp_path, pretrain_sha="d" * 64)
    with pytest.raises(typer.BadParameter, match="different pretrain assets"):
        _invoke(monkeypatch, state)


def test_unbound_legacy_smoke_receipt_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, _report = _receipt_state(tmp_path, with_context=False)
    with pytest.raises(typer.BadParameter, match="not bound to a backend"):
        _invoke(monkeypatch, state)
