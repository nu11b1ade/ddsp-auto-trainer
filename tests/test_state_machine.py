"""Unit tests for the run-state registry and its resume-chain invariants."""

from __future__ import annotations

import json
import stat
from dataclasses import replace
from pathlib import Path

import pytest

from ddsp_auto_trainer import state as st
from ddsp_auto_trainer.security import PathTraversalError, sha256_file

FINGERPRINT = "a" * 64
OTHER_FINGERPRINT = "b" * 64


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _manifest(
    output_dir: Path, *, kernel_ref: str = "alice/proj", version: int = 3, extra: list[str] | None = None
) -> dict:
    paths = ["resume_latest.pt", "run_manifest.json", "model_0.pt", "model_1000.pt", *(extra or [])]
    files = []
    for name in paths:
        if name == "run_manifest.json":
            continue
        target = output_dir / name
        files.append({"path": name, "sha256": sha256_file(target), "size_bytes": target.stat().st_size})
    return {
        "schema_version": 1,
        "kind": "train",
        "kernel_ref": kernel_ref,
        "kernel_version": version,
        "global_step": 1000,
        "files": files,
    }


def _make_outputs(root: Path, *, ref: str = "alice/proj", version: int = 3) -> Path:
    out = root / "outputs"
    out.mkdir()
    _write(out / "resume_latest.pt", b"checkpoint-bytes")
    _write(out / "model_0.pt", b"step-zero")
    _write(out / "model_1000.pt", b"step-thousand")
    manifest = _manifest(out, kernel_ref=ref, version=version)
    (out / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return out


def _new_state(tmp_path: Path) -> st.RunState:
    return st.RunState.create(tmp_path / "state.json", project="demo", config_fingerprint=FINGERPRINT)


def test_create_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    st.RunState.create(path, project="demo", config_fingerprint=FINGERPRINT)
    assert path.is_file()
    loaded = st.RunState.load(path)
    assert loaded.data["project"] == "demo"
    assert loaded.data["config_fingerprint"] == FINGERPRINT
    assert loaded.data["schema_version"] == st.STATE_SCHEMA_VERSION
    assert not list(tmp_path.glob(".state.json.tmp-*"))


def test_load_rejects_wrong_schema(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(st.StateError, match="schema_version"):
        st.RunState.load(path)


def test_load_rejects_missing_sections(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"schema_version": 1, "project": "x"}), encoding="utf-8")
    with pytest.raises(st.StateError, match="missing"):
        st.RunState.load(path)


def test_load_or_create_fingerprint_mismatch(tmp_path: Path) -> None:
    st.load_or_create_state(tmp_path, project="demo", config_fingerprint=FINGERPRINT)
    assert st.load_or_create_state(tmp_path, project="demo", config_fingerprint=FINGERPRINT)
    with pytest.raises(st.StateError, match="configuration changed"):
        st.load_or_create_state(tmp_path, project="demo", config_fingerprint=OTHER_FINGERPRINT)
    with pytest.raises(st.StateError, match="belongs to project"):
        st.load_or_create_state(tmp_path, project="other", config_fingerprint=FINGERPRINT)


def test_record_dataset_requires_private(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    record = state.record_dataset("data", dataset_ref="alice/data", version=2, is_private=True)
    assert record["version"] == 2
    with pytest.raises(st.StateError, match="non-private"):
        state.record_dataset("data", dataset_ref="alice/data", version=3, is_private=False)
    with pytest.raises(st.StateError, match="invalid dataset reference"):
        state.record_dataset("data", dataset_ref="not a ref", version=1, is_private=True)


def test_record_kernel_push_validates_inputs(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    record = state.record_kernel_push("train", kernel_ref="alice/proj-train", kernel_version=4)
    assert record["version"] == 4
    with pytest.raises(st.StateError, match="unknown kernel role"):
        state.record_kernel_push("nope", kernel_ref="alice/proj-train", kernel_version=1)
    with pytest.raises(st.StateError, match="kernel version"):
        state.record_kernel_push("train", kernel_ref="alice/proj-train", kernel_version=0)


def test_verify_outputs_success_records_state(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    verified = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    assert verified.global_step == 1000
    assert len(verified.files) == 3
    assert state.data["outputs"]["train"]["kernel_version"] == 3
    assert any(event["event"] == "outputs_verified" for event in state.data["history"])


def test_verify_outputs_rejects_tampered_file(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    (out / "resume_latest.pt").write_bytes(b"tampered")
    before = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    with pytest.raises(st.ArtifactVerificationError, match=r"size|sha256"):
        state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    after = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert before == after, "a failed verification must not touch the registry"


def test_verify_outputs_rejects_traversal_manifest_entry(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    manifest["files"].append({"path": "../escape.pt", "sha256": "0" * 64, "size_bytes": 1})
    (out / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PathTraversalError):
        state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)


def test_verify_outputs_rejects_symlink_escape(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside")
    (out / "link.pt").symlink_to(outside)
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    manifest["files"].append(
        {"path": "link.pt", "sha256": sha256_file(outside), "size_bytes": outside.stat().st_size}
    )
    (out / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PathTraversalError):
        state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)


def test_verify_outputs_rejects_kernel_mismatch_and_missing_files(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    with pytest.raises(st.ArtifactVerificationError, match="kernel_ref"):
        state.verify_outputs(role="train", kernel_ref="alice/other", kernel_version=3, output_dir=out)
    with pytest.raises(st.ArtifactVerificationError, match="kernel_version"):
        state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=4, output_dir=out)
    (out / "model_0.pt").unlink()
    with pytest.raises(st.ArtifactVerificationError, match="missing on disk"):
        state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)


def test_verify_outputs_rejects_bad_manifest_shapes(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    manifest_path = out / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["kind"] = "unknown"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(st.ArtifactVerificationError, match="kind"):
        state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)

    manifest["kind"] = "train"
    manifest["files"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(st.ArtifactVerificationError, match="at least one file"):
        state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)


def test_advance_resume_chain_requires_verification(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    manifest_file = out / "run_manifest.json"
    # Forge a VerifiedOutput without calling verify_outputs first.
    forged = st.VerifiedOutput(
        role="train",
        kernel_ref="alice/proj",
        kernel_version=3,
        output_dir=str(out),
        manifest_sha256=sha256_file(manifest_file),
        files=(st.ArtifactFile("resume_latest.pt", sha256_file(out / "resume_latest.pt"), 16),),
        global_step=1000,
    )
    with pytest.raises(st.ResumeChainError, match="verify_outputs"):
        state.advance_resume_chain(forged)


def test_advance_resume_chain_success_and_tamper_protection(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    verified = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    chain = state.advance_resume_chain(verified)
    assert chain["kernel_version"] == 3
    assert chain["checkpoint_path"] == str((out / "resume_latest.pt").resolve())
    assert chain["local_resume_path"] == chain["checkpoint_path"]
    assert state.latest_resume() == chain

    # Tampering after verification must block the next advance.
    (out / "resume_latest.pt").write_bytes(b"changed after verification")
    with pytest.raises(st.ResumeChainError, match="refusing to advance"):
        state.advance_resume_chain(verified)


def test_advance_resume_chain_rejects_missing_checkpoint_entry(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    verified = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    with pytest.raises(st.StateError, match=r"no 'other\.pt'"):
        state.advance_resume_chain(verified, checkpoint_relpath="other.pt")


def test_advance_requires_matching_recorded_output(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    forged = st.VerifiedOutput(
        role="train",
        kernel_ref="alice/proj",
        kernel_version=4,
        output_dir=str(out),
        manifest_sha256=sha256_file(out / "run_manifest.json"),
        files=(
            st.ArtifactFile(
                "resume_latest.pt",
                sha256_file(out / "resume_latest.pt"),
                (out / "resume_latest.pt").stat().st_size,
            ),
        ),
        global_step=1000,
    )
    with pytest.raises(st.ResumeChainError, match="does not match"):
        state.advance_resume_chain(forged)


def test_record_milestones(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    verified = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    milestones = state.record_milestones(verified)
    assert {entry["path"] for entry in milestones} == {"model_0.pt", "model_1000.pt"}
    assert all(len(entry["sha256"]) == 64 for entry in milestones)


def test_record_verified_output_never_regresses_train_pointer(tmp_path: Path) -> None:
    import dataclasses

    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    active = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    assert active.global_step == 1000
    older = dataclasses.replace(active, kernel_version=2, global_step=500)
    assert state.record_verified_output(older) is False
    assert state.data["outputs"]["train"]["kernel_version"] == 3
    assert state.data["outputs"]["train"]["global_step"] == 1000
    assert any(event["event"] == "historical_output_verified" for event in state.data["history"])
    # An explicit newer round advances normally.
    newer = dataclasses.replace(active, kernel_version=4, global_step=1500)
    assert state.record_verified_output(newer) is True
    assert state.data["outputs"]["train"]["kernel_version"] == 4


def test_record_milestones_parses_steps_and_deduplicates(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    verified = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    first = state.record_milestones(verified)
    by_path = {entry["path"]: entry for entry in first}
    assert by_path["model_0.pt"]["step"] == 0
    assert by_path["model_1000.pt"]["step"] == 1000
    assert state.record_milestones(verified) == []
    assert len(state.data["milestones"]) == len(first)


def test_state_paths_and_empty_resume(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    assert st.state_path_for(tmp_path) == tmp_path / "state.json"
    assert state.latest_resume() is None
    assert state.path == tmp_path / "state.json"


def test_atomic_save_leaves_no_temp_files(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    for version in range(3):
        state.record_kernel_push("train", kernel_ref="alice/proj-train", kernel_version=version + 1)
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".state.json.tmp-")]
    assert leftovers == []
    loaded = st.RunState.load(tmp_path / "state.json")
    assert loaded.data["kernels"]["train"]["version"] == 3


def test_state_registry_never_contains_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from conftest import fake_token

    token = fake_token("hf")
    monkeypatch.setenv("HF_TOKEN", token)
    state = _new_state(tmp_path)
    with pytest.raises(Exception, match=r"secret|credential"):
        state.data["note"] = token
        state.save()


# ---------------------------------------------------------------------------
# Colab backend bookkeeping (Milestone C2)
# ---------------------------------------------------------------------------


def _colab_verified(
    tmp_path: Path, *, session: str = "ddsp-train-20261202-101010"
) -> tuple[Path, st.VerifiedOutput]:
    out = tmp_path / "artifacts" / "train" / "colab_v1"
    _write(out / "resume_latest.pt", b"colab-checkpoint")
    _write(out / "model_0.pt", b"colab-step-zero")
    _write(out / "training_summary.json", b"{}")
    files = []
    for name in ("resume_latest.pt", "model_0.pt", "training_summary.json"):
        target = out / name
        files.append({"path": name, "sha256": sha256_file(target), "size_bytes": target.stat().st_size})
    manifest = {
        "schema_version": 1,
        "kind": "train",
        "kernel_ref": f"colab/{session}",
        "kernel_version": 1,
        "global_step": 15,
        "files": files,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    verified = st.VerifiedOutput(
        role="train",
        kernel_ref=f"colab/{session}",
        kernel_version=1,
        output_dir=str(out),
        manifest_sha256=sha256_file(out / "run_manifest.json"),
        files=tuple(
            st.ArtifactFile(name, sha256_file(out / name), (out / name).stat().st_size)
            for name in ("resume_latest.pt", "model_0.pt", "training_summary.json")
        ),
        global_step=15,
        kind="train",
        source_backend="colab",
    )
    return out, verified


def test_colab_run_versions_are_monotonic_and_persisted(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    assert state.next_colab_run_version("train") == 1
    assert state.next_colab_run_version("train") == 2
    assert state.next_colab_run_version("smoke") == 1
    reloaded = st.RunState.load(tmp_path / "state.json")
    assert reloaded.next_colab_run_version("train") == 3
    with pytest.raises(st.StateError, match="unknown kernel role"):
        state.next_colab_run_version("resume")


def test_record_colab_cu_usage_counts_failed_runs_too(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    state.record_colab_cu_usage(
        session="ddsp-train-20261202-101010",
        role="train",
        gpu="L4",
        duration_sec=600.0,
        balance_before=100.0,
        balance_after=99.5,
        cu_spent=0.5,
        rate_per_hr=3.0,
        released=True,
        endpoint="https://vm.example",
        ok=False,
    )
    state.record_colab_cu_usage(
        session="ddsp-smoke-20261202-101500",
        role="smoke",
        gpu="T4",
        duration_sec=120.0,
        balance_before=99.5,
        balance_after=99.3,
        cu_spent=0.2,
        rate_per_hr=3.0,
        released=True,
        ok=True,
    )
    assert state.total_colab_cu_spent() == pytest.approx(0.7)
    reloaded = st.RunState.load(tmp_path / "state.json")
    assert reloaded.total_colab_cu_spent() == pytest.approx(0.7)
    assert any(event["event"] == "colab_cu_recorded" for event in reloaded.data["history"])
    with pytest.raises(st.StateError, match="invalid Colab session name"):
        state.record_colab_cu_usage(
            session="Not A Session",
            role="train",
            gpu="L4",
            duration_sec=1.0,
            balance_before=1.0,
            balance_after=1.0,
            cu_spent=0.0,
            rate_per_hr=0.0,
            released=True,
        )


def _write_local_artifact(root: Path, role: str = "data") -> tuple[Path, Path]:
    staging = root / f"{role}_staging"
    staging.mkdir(parents=True)
    for name, payload in (
        ("dataset.zip", b"zip-bytes"),
        ("dataset_manifest.json", b'{"files": []}'),
        ("qc_report.json", b"{}"),
    ):
        _write(staging / name, payload)
    return staging, staging / "dataset_manifest.json"


def test_record_local_artifact_verifies_and_persists(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    staging, manifest = _write_local_artifact(tmp_path)
    files = {
        name: {"sha256": sha256_file(staging / name), "size_bytes": (staging / name).stat().st_size}
        for name in ("dataset.zip", "dataset_manifest.json", "qc_report.json")
    }
    record = state.record_local_artifact(
        "data",
        staging_dir=staging,
        manifest_path=manifest,
        manifest_sha256=sha256_file(manifest),
        files=files,
        content_sha256=files["dataset.zip"]["sha256"],
    )
    assert record["files"] and record["content_sha256"] == files["dataset.zip"]["sha256"]
    reloaded = st.RunState.load(tmp_path / "state.json")
    assert reloaded.local_artifact("data")["staging_dir"] == str(staging.resolve())
    assert reloaded.local_artifact("pretrain") is None
    with pytest.raises(st.StateError, match="unknown local artifact role"):
        state.local_artifact("resume")

    _write(staging / "dataset.zip", b"tampered")
    with pytest.raises(st.StateError, match="changed"):
        state.record_local_artifact(
            "data",
            staging_dir=staging,
            manifest_path=manifest,
            manifest_sha256=sha256_file(manifest),
            files=files,
        )


def test_record_local_artifact_rejects_outside_manifest_and_bad_hash(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    staging, manifest = _write_local_artifact(tmp_path)
    other = tmp_path / "outside.json"
    other.write_bytes(b"{}")
    files = {
        "dataset.zip": {
            "sha256": sha256_file(staging / "dataset.zip"),
            "size_bytes": (staging / "dataset.zip").stat().st_size,
        }
    }
    with pytest.raises(st.StateError, match="inside its staging directory"):
        state.record_local_artifact(
            "data",
            staging_dir=staging,
            manifest_path=other,
            manifest_sha256=sha256_file(other),
            files=files,
        )
    with pytest.raises(st.StateError, match="manifest changed"):
        state.record_local_artifact(
            "data",
            staging_dir=staging,
            manifest_path=manifest,
            manifest_sha256="0" * 64,
            files=files,
        )
    with pytest.raises(st.StateError, match="at least one file"):
        state.record_local_artifact(
            "data",
            staging_dir=staging,
            manifest_path=manifest,
            manifest_sha256=sha256_file(manifest),
            files={},
        )


def test_verify_outputs_accepts_colab_refs_and_tags_the_backend(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path, ref="colab/ddsp-train-20261202-101010")
    verified = state.verify_outputs(
        role="train",
        kernel_ref="colab/ddsp-train-20261202-101010",
        kernel_version=3,
        output_dir=out,
    )
    assert verified.source_backend == "colab"
    assert state.data["outputs"]["train"]["source_backend"] == "colab"
    with pytest.raises(st.StateError, match="invalid Colab session"):
        state.verify_outputs(
            role="train",
            kernel_ref="colab/Not A Session",
            kernel_version=3,
            output_dir=out,
        )


def test_advance_colab_resume_chain_records_local_checkpoint_fields(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out, verified = _colab_verified(tmp_path)
    state.record_verified_output(verified)
    checkpoint = out / "resume_latest.pt"
    digest = sha256_file(checkpoint)
    chain = state.advance_resume_chain(
        verified,
        source_backend="colab",
        local_resume_path=checkpoint,
        resume_sha256=digest,
        global_step=15,
        output_dir=out,
        base_state_dict_sha256="c" * 64,
        gpu_tier="L4",
        session="ddsp-train-20261202-101010",
    )
    assert chain["source_backend"] == "colab"
    assert chain["local_resume_path"] == str(checkpoint.resolve())
    assert chain["resume_sha256"] == digest
    assert chain["checkpoint_sha256"] == digest
    assert chain["global_step"] == 15
    assert chain["output_dir"] == str(out.resolve())
    assert chain["base_state_dict_sha256"] == "c" * 64
    assert chain["gpu_tier"] == "L4"
    reloaded = st.RunState.load(tmp_path / "state.json")
    assert reloaded.latest_resume() == chain

    checkpoint.write_bytes(b"tampered-after-chain")
    with pytest.raises(st.ResumeChainError, match="refusing to advance"):
        state.advance_resume_chain(
            source_backend="colab",
            local_resume_path=checkpoint,
            resume_sha256=digest,
            global_step=16,
            output_dir=out,
        )


def test_colab_chain_records_the_verified_manifest_digest_without_rehashing(
    tmp_path: Path,
) -> None:
    state = _new_state(tmp_path)
    out, verified = _colab_verified(tmp_path)
    state.record_verified_output(verified)
    checkpoint = out / "resume_latest.pt"
    original = verified.manifest_sha256
    (out / "run_manifest.json").write_text('{"mutated": true}', encoding="utf-8")
    chain = state.advance_resume_chain(
        verified,
        source_backend="colab",
        local_resume_path=checkpoint,
        resume_sha256=sha256_file(checkpoint),
        global_step=15,
        output_dir=out,
        base_state_dict_sha256="c" * 64,
        gpu_tier="L4",
        session="ddsp-train-20261202-101010",
    )
    assert chain["manifest_sha256"] == original


def test_advance_colab_resume_chain_requires_local_checkpoint_inside_output(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out, _verified = _colab_verified(tmp_path)
    checkpoint = out / "resume_latest.pt"
    with pytest.raises(st.StateError, match="requires local_resume_path"):
        state.advance_resume_chain(source_backend="colab", global_step=15)
    with pytest.raises(st.StateError, match="requires resume_sha256"):
        state.advance_resume_chain(source_backend="colab", local_resume_path=checkpoint, global_step=15)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside")
    with pytest.raises(st.ResumeChainError, match="inside its output directory"):
        state.advance_resume_chain(
            source_backend="colab",
            local_resume_path=outside,
            resume_sha256=sha256_file(outside),
            global_step=15,
            output_dir=out,
        )
    with pytest.raises(st.StateError, match="source_backend"):
        state.advance_resume_chain(source_backend="aws", local_resume_path=checkpoint)


def test_kaggle_resume_chain_records_backend_and_resume_sha(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    state.record_dataset("resume", dataset_ref="alice/proj-resume", version=4, is_private=True)
    verified = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    chain = state.advance_resume_chain(verified)
    assert chain["source_backend"] == "kaggle"
    assert chain["resume_sha256"] == chain["checkpoint_sha256"]
    assert chain["dataset_ref"] == "alice/proj-resume"
    assert chain["dataset_version"] == 4


def test_record_milestones_keeps_the_verified_output_directory(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out, verified = _colab_verified(tmp_path)
    state.record_verified_output(verified)
    milestones = state.record_milestones(verified)
    assert milestones
    assert all(entry["output_dir"] == str(out) for entry in milestones)
    assert all(entry["source_backend"] == "colab" for entry in milestones)


# --- Turn C: transactional Colab reservations & unresolved CU accounting --------


def _reserve(
    state: st.RunState,
    *,
    role: str = "smoke",
    session: str = "ddsp-smoke-20261202",
    reserved_cu: float = 2.0,
    balance_before: float = 100.0,
) -> int:
    return state.reserve_colab_run(
        role=role,
        session=session,
        gpu_priority=["L4", "T4"],
        reserved_cu=reserved_cu,
        balance_before=balance_before,
    )


def _settle(state: st.RunState, version: int, **overrides: object) -> dict:
    values: dict[str, object] = {
        "gpu": "L4",
        "endpoint": "https://vm.example",
        "duration_sec": 600.0,
        "balance_after": 98.5,
        "cu_spent": 42.0,
        "rate_per_hr": 1.5,
        "released": True,
        "ok": True,
    }
    values.update(overrides)
    return state.settle_colab_run(version, **values)  # type: ignore[arg-type]


def test_state_lock_is_private_and_not_a_symlink(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    with st.state_lock(state.path) as lock_path:
        assert lock_path == state.path.parent / st.STATE_LOCK_FILENAME
        assert lock_path.is_file() and not lock_path.is_symlink()
        assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600
    target = tmp_path / "elsewhere"
    target.write_text("{}", encoding="utf-8")
    lock_path = state.path.parent / st.STATE_LOCK_FILENAME
    lock_path.unlink()
    lock_path.symlink_to(target)
    with pytest.raises(st.StateError, match="symlink"), st.state_lock(state.path):
        pass


def test_reserve_is_pending_and_blocks_a_second_allocation(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    version = _reserve(state)
    assert version == 1
    entry = state.data["colab_cu_ledger"][0]
    assert entry["status"] == "pending"
    assert entry["reserved_cu"] == 2.0 and entry["balance_before"] == 100.0
    # A crashed reservation must never be silently ignored: it may already be billing.
    assert state.total_colab_cu_spent() == 2.0
    with pytest.raises(st.StateError, match="unreconciled"):
        _reserve(state, role="train", session="ddsp-train-20261202")


def test_stale_registry_writer_cannot_erase_a_pending_colab_reservation(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    stale = st.RunState.load(state.path)  # a Kaggle-backend writer that loaded earlier
    version = _reserve(state)
    with pytest.raises(st.StateError, match="changed on disk"):
        stale.save()
    # Reload-under-lock writers merge instead of replacing the newer registry.
    stale.record_dataset("resume", dataset_ref="alice/proj-resume", version=1, is_private=True)
    disk = st.RunState.load(state.path)
    assert disk.data["datasets"]["resume"]["version"] == 1
    reservation = disk.colab_reservation(version)
    assert reservation["status"] == "pending"
    assert disk.total_colab_cu_spent() == 2.0


def test_settled_run_recomputes_spend_from_the_balance_delta(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    version = _reserve(state)
    entry = _settle(state, version)
    assert entry["status"] == "settled" and entry["released"] is True
    assert entry["cu_spent"] == 1.5  # balance delta beats the unverified reported value
    assert state.total_colab_cu_spent() == 1.5
    assert _reserve(state, role="train", session="ddsp-train-20261202") == 2


def test_release_failure_is_unresolved_charges_the_reservation_and_blocks(
    tmp_path: Path,
) -> None:
    state = _new_state(tmp_path)
    version = _reserve(state, reserved_cu=3.0, balance_before=50.0)
    entry = _settle(
        state,
        version,
        released=False,
        balance_after=None,
        cu_spent=0.5,
        ok=False,
        unresolved_reason="orphan [?] endpoint cannot be stopped by name",
    )
    assert entry["status"] == "unresolved"
    assert entry["cu_spent"] == 3.0  # max(reported, reserved), never undercounted
    assert state.total_colab_cu_spent() == 3.0
    unresolved = state.unresolved_colab_runs()
    assert len(unresolved) == 1 and unresolved[0]["run_version"] == version
    with pytest.raises(st.StateError, match="unreconciled"):
        _reserve(state, role="train", session="ddsp-train-20261202")
    reconciled = state.reconcile_colab_run(version, note="operator proved the VM stopped")
    assert reconciled["status"] == "reconciled"
    assert reconciled["cu_spent"] == 3.0
    assert state.unresolved_colab_runs() == []
    # Reconciliation unblocks the next allocation.
    assert _reserve(state, role="train", session="ddsp-train-20261202") == 2


def test_reconcile_with_a_live_balance_records_the_real_spend(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    version = _reserve(state, reserved_cu=5.0, balance_before=80.0)
    _settle(state, version, released=False, balance_after=None, cu_spent=1.0, ok=False)
    entry = state.reconcile_colab_run(version, note="stopped via console", balance_after=79.0)
    assert entry["status"] == "reconciled" and entry["cu_spent"] == 1.0
    assert state.total_colab_cu_spent() == 1.0


def test_settle_rejects_unknown_or_already_settled_versions(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    with pytest.raises(st.StateError, match="no Colab reservation"):
        _settle(state, 99)
    version = _reserve(state)
    _settle(state, version)
    with pytest.raises(st.StateError, match="already"):
        _settle(state, version)


def test_concurrent_reserve_settle_never_loses_versions_or_ledger_entries(
    tmp_path: Path,
) -> None:
    import threading
    import time as clock

    state = _new_state(tmp_path)
    path = state.path
    workers = 8
    errors: list[str] = []
    versions: list[int] = []
    barrier = threading.Barrier(workers)

    def worker(index: int) -> None:
        session = f"ddsp-train-{index:02d}-20261202"
        barrier.wait()
        version = None
        for _ in range(400):
            try:
                local = st.RunState.load(path)
                version = _reserve(
                    local, role="train", session=session, reserved_cu=1.0, balance_before=100.0
                )
                break
            except st.StateError:
                clock.sleep(0.002)
        if version is None:
            errors.append(f"worker {index} could not reserve")
            return
        try:
            local = st.RunState.load(path)
            _settle(local, version, balance_after=99.5, cu_spent=0.5)
        except st.StateError as exc:  # pragma: no cover - surfaced below
            errors.append(f"worker {index} could not settle {version}: {exc}")
            return
        versions.append(version)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors
    assert sorted(versions) == list(range(1, workers + 1))
    final = st.RunState.load(path)
    entries = final.data["colab_cu_ledger"]
    assert len(entries) == workers
    assert sorted(entry["run_version"] for entry in entries) == list(range(1, workers + 1))
    assert {entry["status"] for entry in entries} == {"settled"}
    assert final.total_colab_cu_spent() == pytest.approx(workers * 0.5)


def test_update_state_atomic_serialises_and_persists(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    _reserve(state)
    seen = st.update_state_atomic(state.path, lambda latest: len(latest.data["colab_cu_ledger"]))
    assert seen == 1


def test_colab_endpoint_identity_is_sentinel_free_and_immutable(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    version = _reserve(state)
    with pytest.raises(st.StateError, match="sentinel"):
        state.record_colab_endpoint(version, "<unidentified active assignment>")
    state.record_colab_endpoint(version, "https://vm-a.example")
    with pytest.raises(st.StateError, match="different endpoint"):
        state.record_colab_endpoint(version, "https://vm-b.example")
    assert state.colab_reservation(version)["endpoint"] == "https://vm-a.example"
    # Settlement must never overwrite the captured release identity with a different
    # endpoint, and conflicting release evidence never clears the allocation gate.
    entry = _settle(state, version, endpoint="https://vm-b.example")
    assert entry["endpoint"] == "https://vm-a.example"
    assert entry["status"] == "unresolved"
    assert entry["released"] is False
    assert "conflicts with the recorded owned endpoint" in entry["unresolved_reason"]
    with pytest.raises(st.StateError, match="unreconciled"):
        _reserve(state, role="train", session="ddsp-train-20261202-101010")


def test_settlement_never_erases_the_recorded_endpoint(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    version = _reserve(state)
    state.record_colab_endpoint(version, "https://vm-c.example")
    entry = _settle(state, version, endpoint=None)
    assert entry["endpoint"] == "https://vm-c.example"
    assert entry["status"] == "settled"


def test_resume_publication_requires_pinned_completed_steps_progress(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    first = state.verify_outputs(
        role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out, record=False
    )
    state.record_verified_output(first, completed_steps=15)
    chain = state.advance_resume_chain(first, completed_steps=15)
    assert chain["completed_steps"] == 15
    assert state.data["outputs"]["train"]["completed_steps"] == 15

    no_progress = replace(first, global_step=2000)
    with pytest.raises(st.StateError, match="did not strictly increase"):
        state.record_train_output(no_progress, completed_steps=15, initialized_from="resume")
    assert state.latest_resume()["completed_steps"] == 15
    assert state.data["outputs"]["train"]["completed_steps"] == 15

    advanced = replace(first, global_step=2000)
    moved, _milestones = state.record_train_output(advanced, completed_steps=16, initialized_from="resume")
    assert moved is True
    assert state.latest_resume()["completed_steps"] == 16
    assert state.data["outputs"]["train"]["completed_steps"] == 16


def test_transaction_commits_settlement_and_publication_as_one_update(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    verified = state.verify_outputs(
        role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out, record=False
    )
    version = state.reserve_colab_run(
        role="train",
        session="ddsp-train-20261202-101010",
        gpu_priority=("L4",),
        reserved_cu=2.0,
        balance_before=100.0,
    )
    with pytest.raises(RuntimeError, match="abort"), state.transaction():
        state.settle_colab_run(
            version,
            gpu="L4",
            endpoint="https://vm.example",
            duration_sec=60.0,
            balance_after=99.5,
            cu_spent=0.5,
            rate_per_hr=4.0,
            released=True,
            ok=True,
        )
        state.record_verified_output(verified)
        raise RuntimeError("abort")
    disk = st.RunState.load(tmp_path / "state.json")
    assert disk.data["colab_cu_ledger"][0]["status"] == "pending"
    assert "train" not in disk.data["outputs"]

    with state.transaction():
        state.settle_colab_run(
            version,
            gpu="L4",
            endpoint="https://vm.example",
            duration_sec=60.0,
            balance_after=99.5,
            cu_spent=0.5,
            rate_per_hr=4.0,
            released=True,
            ok=True,
        )
        state.record_verified_output(verified)
    disk = st.RunState.load(tmp_path / "state.json")
    assert disk.data["colab_cu_ledger"][0]["status"] == "settled"
    assert disk.data["outputs"]["train"]["kernel_version"] == 3
    assert disk.total_colab_cu_spent() == pytest.approx(0.5)


def test_advance_resume_chain_refuses_backwards_or_sideways_advances(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    out = _make_outputs(tmp_path)
    verified = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    state.record_verified_output(verified)
    chain = state.advance_resume_chain(verified)
    assert chain["global_step"] == 1000
    with pytest.raises(st.ResumeChainError, match="equal or older"):
        state.advance_resume_chain(verified)


def test_advance_resume_chain_refuses_a_zero_step_checkpoint(tmp_path: Path) -> None:
    state = _new_state(tmp_path)
    root = tmp_path / "zero"
    root.mkdir()
    out = _make_outputs(root)
    manifest_path = out / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["global_step"] = 0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    verified = state.verify_outputs(role="train", kernel_ref="alice/proj", kernel_version=3, output_dir=out)
    state.record_verified_output(verified)
    with pytest.raises(st.ResumeChainError, match="global_step must be > 0"):
        state.advance_resume_chain(verified)
