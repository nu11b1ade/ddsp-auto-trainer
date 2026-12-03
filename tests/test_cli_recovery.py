"""Atomic artifact download & historical-pull pointer protection."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer

from ddsp_auto_trainer import cli
from ddsp_auto_trainer import state as st
from ddsp_auto_trainer.kaggle_client import KernelRef
from ddsp_auto_trainer.remote import common as remote_common
from ddsp_auto_trainer.security import sha256_file

FINGERPRINT = "a" * 64


class FakeClient:
    def __init__(
        self,
        *,
        global_step: int,
        tamper: bool = False,
        missing_manifest: bool = False,
        initialized_from: str = "pretrain",
        completed_steps: int | None = None,
    ) -> None:
        self.global_step = global_step
        self.tamper = tamper
        self.missing_manifest = missing_manifest
        self.initialized_from = initialized_from
        self.completed_steps = global_step if completed_steps is None else completed_steps
        self.download_calls: list[tuple[str, int, Path]] = []

    def download_kernel_output(self, kernel: KernelRef, version: int, dest_dir: str | Path) -> Path:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        self.download_calls.append((kernel.ref, version, dest))
        payload = f"resume-{version}-{self.global_step}".encode()
        (dest / "resume_latest.pt").write_bytes(payload)
        (dest / "model_0.pt").write_bytes(b"baseline")
        names = ["resume_latest.pt", "model_0.pt"]
        if self.global_step != 0:
            # Step 0 is the baseline checkpoint itself; a second name would duplicate the path.
            (dest / f"model_{self.global_step}.pt").write_bytes(b"milestone")
            names.append(f"model_{self.global_step}.pt")
        (dest / "training_summary.json").write_text(
            json.dumps(
                {
                    "global_step": self.global_step,
                    "completed_steps": self.completed_steps,
                    "initialized_from": self.initialized_from,
                    "base_model_verified": True,
                }
            ),
            encoding="utf-8",
        )
        names.append("training_summary.json")
        files = []
        for name in names:
            files.append(
                {
                    "path": name,
                    "sha256": sha256_file(dest / name),
                    "size_bytes": (dest / name).stat().st_size,
                }
            )
        if self.tamper:
            (dest / "resume_latest.pt").write_bytes(b"tampered-after-manifest")
        if not self.missing_manifest:
            manifest = {
                "schema_version": 1,
                "kind": "train",
                "kernel_ref": kernel.ref,
                "kernel_version": version,
                "global_step": self.global_step,
                "files": files,
            }
            (dest / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return dest


def _state(root: Path) -> st.RunState:
    return st.RunState.create(root / "state.json", project="demo", config_fingerprint=FINGERPRINT)


def _kernel() -> KernelRef:
    return KernelRef("alice", "proj-train")


def test_download_is_verified_before_atomic_publish(tmp_path: Path) -> None:
    state = _state(tmp_path)
    artifact = tmp_path / "artifacts" / "train" / "v3"
    client = FakeClient(global_step=1000)
    verified = cli._download_verified_output(
        client, state, role="train", kernel=_kernel(), version=3, artifact=artifact
    )
    assert artifact.is_dir()
    assert verified.output_dir == str(artifact.resolve())
    assert state.data["outputs"]["train"]["kernel_version"] == 3
    assert not list(artifact.parent.glob(".v3.partial-*"))


@pytest.mark.parametrize("failure", ["tamper", "missing_manifest"])
def test_failed_download_never_publishes_a_partial_artifact(tmp_path: Path, failure: str) -> None:
    state = _state(tmp_path)
    artifact = tmp_path / "artifacts" / "train" / "v3"
    client = FakeClient(
        global_step=1000, tamper=failure == "tamper", missing_manifest=failure == "missing_manifest"
    )
    with pytest.raises(Exception, match=r"sha256|size|manifest"):
        cli._download_verified_output(
            client, state, role="train", kernel=_kernel(), version=3, artifact=artifact
        )
    assert not artifact.exists()
    assert not list(artifact.parent.glob(".v3.partial-*"))
    assert "train" not in state.data["outputs"]


def test_historical_pull_does_not_move_active_resume_pointer(tmp_path: Path) -> None:
    state = _state(tmp_path)
    active = tmp_path / "artifacts" / "train" / "v3"
    cli._download_verified_output(
        FakeClient(global_step=1000),
        state,
        role="train",
        kernel=_kernel(),
        version=3,
        artifact=active,
    )
    cli._finish_train_outputs(state, _verify(state, active, version=3, step=1000), active)
    active_step = state.data["outputs"]["train"]["global_step"]
    chain_before = state.latest_resume()

    historical = tmp_path / "artifacts" / "train" / "v2"
    verified = cli._download_verified_output(
        FakeClient(global_step=500),
        state,
        role="train",
        kernel=_kernel(),
        version=2,
        artifact=historical,
    )
    cli._finish_train_outputs(state, verified, historical)
    assert state.data["outputs"]["train"]["global_step"] == active_step == 1000
    assert state.latest_resume() == chain_before
    assert any(event["event"] == "historical_output_verified" for event in state.data["history"])

    cli._finish_train_outputs(state, verified, historical, force_advance=True)
    assert state.latest_resume() is not None
    assert state.latest_resume()["global_step"] == 500


def _verify(state: st.RunState, artifact: Path, *, version: int, step: int) -> st.VerifiedOutput:
    return state.verify_outputs(
        role="train", kernel_ref=_kernel().ref, kernel_version=version, output_dir=artifact
    )


def test_sequential_15_30_45_60_rounds_advance_the_resume_chain(tmp_path: Path) -> None:
    state = _state(tmp_path)
    for version, step in enumerate((15, 30, 45, 60), start=1):
        artifact = tmp_path / "artifacts" / "train" / f"v{version}"
        verified = cli._download_verified_output(
            FakeClient(global_step=step),
            state,
            role="train",
            kernel=_kernel(),
            version=version,
            artifact=artifact,
            record=False,
        )
        cli._finish_train_outputs(state, verified, artifact)
        assert state.data["outputs"]["train"]["global_step"] == step
        chain = state.latest_resume()
        assert chain is not None
        assert chain["global_step"] == step
        assert chain["checkpoint_sha256"] == sha256_file(artifact / "resume_latest.pt")


def test_downloaded_train_layout_has_manifest_and_checkpoint_at_root(tmp_path: Path) -> None:
    out = tmp_path / "downloaded"
    (out / "milestone_audio" / "step_15").mkdir(parents=True)
    (out / "resume_latest.pt").write_bytes(b"resume")
    (out / "model_0.pt").write_bytes(b"baseline")
    (out / "model_15.pt").write_bytes(b"milestone")
    (out / "milestone_audio" / "step_15" / "song.wav").write_bytes(b"audio")
    (out / "training_summary.json").write_text(
        '{"global_step": 15, "completed_steps": 15, "initialized_from": "pretrain"}',
        encoding="utf-8",
    )
    remote_common.write_run_manifest(
        out, kind="train", kernel_ref=_kernel().ref, kernel_version=1, global_step=15
    )
    # Kaggle persists /kaggle/working/* preserving relative paths; the verification anchor and
    # resumable checkpoint must live at the downloaded root, not under an ``output/`` prefix.
    state = _state(tmp_path)
    verified = state.verify_outputs(role="train", kernel_ref=_kernel().ref, kernel_version=1, output_dir=out)
    assert {entry.path for entry in verified.files} == {
        "model_0.pt",
        "model_15.pt",
        "milestone_audio/step_15/song.wav",
        "resume_latest.pt",
        "training_summary.json",
    }
    assert (out / "run_manifest.json").is_file()
    assert not (out / "output").exists()
    cli._finish_train_outputs(state, verified, out)
    assert state.latest_resume()["global_step"] == 15


def test_kaggle_publication_requires_a_hash_pinned_training_summary(tmp_path: Path) -> None:
    state = _state(tmp_path)
    artifact = tmp_path / "artifacts" / "train" / "v1"
    verified = cli._download_verified_output(
        FakeClient(global_step=10),
        state,
        role="train",
        kernel=_kernel(),
        version=1,
        artifact=artifact,
        record=False,
    )
    # A summary that the manifest never hashed must never drive the publication gates.
    unpinned = dataclasses.replace(
        verified,
        files=tuple(item for item in verified.files if item.path != "training_summary.json"),
    )
    with pytest.raises(typer.BadParameter, match=r"missing from the verified run_manifest\.json"):
        cli._finish_train_outputs(state, unpinned, artifact)
    assert "train" not in state.data["outputs"]
    assert state.latest_resume() is None

    # Rewriting the summary after download verification must fail closed on the SHA-256.
    (artifact / "training_summary.json").write_text(
        json.dumps(
            {
                "global_step": 999,
                "completed_steps": 999,
                "initialized_from": "pretrain",
                "base_model_verified": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(typer.BadParameter, match=r"does not match the verified run_manifest\.json"):
        cli._finish_train_outputs(state, verified, artifact)
    assert "train" not in state.data["outputs"]
    assert state.latest_resume() is None


def test_training_summary_is_hashed_and_parsed_from_one_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _state(tmp_path)
    artifact = tmp_path / "artifacts" / "train" / "v1"
    verified = cli._download_verified_output(
        FakeClient(global_step=10),
        state,
        role="train",
        kernel=_kernel(),
        version=1,
        artifact=artifact,
        record=False,
    )
    summary_path = artifact / "training_summary.json"
    real_open = os.open
    opened: list[str] = []

    def counting_open(path, flags, *args, **kwargs):
        opened.append(os.fspath(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(cli.os, "open", counting_open)
    # A second path-based read (sha256_file) must not be part of this gate anymore.
    monkeypatch.setattr(cli, "sha256_file", lambda *_args, **_kwargs: pytest.fail("summary was re-opened"))
    payload = cli._read_training_summary(verified, artifact)
    assert payload["global_step"] == 10
    assert opened.count(str(summary_path)) == 1


def test_training_summary_rejects_an_in_tree_symlink(tmp_path: Path) -> None:
    state = _state(tmp_path)
    artifact = tmp_path / "artifacts" / "train" / "v1"
    verified = cli._download_verified_output(
        FakeClient(global_step=10),
        state,
        role="train",
        kernel=_kernel(),
        version=1,
        artifact=artifact,
        record=False,
    )
    summary = artifact / "training_summary.json"
    target = artifact / "real_summary.json"
    target.write_bytes(summary.read_bytes())
    summary.unlink()
    summary.symlink_to(target)
    with pytest.raises(typer.BadParameter, match="missing or not a regular file"):
        cli._read_training_summary(verified, artifact)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (b'{"global_step": 10, "global_step": 20}', "duplicate JSON key"),
        (b'{"global_step": NaN}', "non-standard JSON constant"),
    ],
)
def test_training_summary_rejects_ambiguous_or_nonstandard_json(
    tmp_path: Path, raw: bytes, match: str
) -> None:
    state = _state(tmp_path)
    artifact = tmp_path / "artifacts" / "train" / "v1"
    verified = cli._download_verified_output(
        FakeClient(global_step=10),
        state,
        role="train",
        kernel=_kernel(),
        version=1,
        artifact=artifact,
        record=False,
    )
    (artifact / "training_summary.json").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    pinned = dataclasses.replace(
        verified,
        files=tuple(
            dataclasses.replace(item, sha256=digest, size_bytes=len(raw))
            if item.path == "training_summary.json"
            else item
            for item in verified.files
        ),
    )
    with pytest.raises(typer.BadParameter, match=match):
        cli._read_training_summary(pinned, artifact)


def test_fresh_zero_update_train_summary_is_not_published(tmp_path: Path) -> None:
    state = _state(tmp_path)
    artifact = tmp_path / "artifacts" / "train" / "v1"
    verified = cli._download_verified_output(
        FakeClient(global_step=10, completed_steps=0),
        state,
        role="train",
        kernel=_kernel(),
        version=1,
        artifact=artifact,
        record=False,
    )
    with pytest.raises(typer.BadParameter, match="zero optimizer updates"):
        cli._finish_train_outputs(state, verified, artifact)
    assert "train" not in state.data["outputs"]
    assert state.latest_resume() is None


def test_resumed_zero_update_train_summary_does_not_advance_the_chain(tmp_path: Path) -> None:
    state = _state(tmp_path)
    first = tmp_path / "artifacts" / "train" / "v1"
    verified1 = cli._download_verified_output(
        FakeClient(global_step=10),
        state,
        role="train",
        kernel=_kernel(),
        version=1,
        artifact=first,
        record=False,
    )
    cli._finish_train_outputs(state, verified1, first)
    chain_before = state.latest_resume()
    second = tmp_path / "artifacts" / "train" / "v2"
    verified2 = cli._download_verified_output(
        FakeClient(global_step=20, completed_steps=10, initialized_from="resume"),
        state,
        role="train",
        kernel=_kernel(),
        version=2,
        artifact=second,
        record=False,
    )
    with pytest.raises(typer.BadParameter, match="did not strictly increase"):
        cli._finish_train_outputs(state, verified2, second)
    assert state.latest_resume() == chain_before
    assert state.data["outputs"]["train"]["kernel_version"] == 1


def test_resume_gate_ignores_a_tampered_prior_summary_on_disk(tmp_path: Path) -> None:
    state = _state(tmp_path)
    first = tmp_path / "artifacts" / "train" / "v1"
    verified1 = cli._download_verified_output(
        FakeClient(global_step=15),
        state,
        role="train",
        kernel=_kernel(),
        version=1,
        artifact=first,
        record=False,
    )
    cli._finish_train_outputs(state, verified1, first)
    assert state.latest_resume()["completed_steps"] == 15
    assert state.data["outputs"]["train"]["completed_steps"] == 15

    # Lower the *prior* summary after verification. The file is mutable and must never
    # become the resume baseline: the pinned chain's completed_steps=15 still rules.
    (first / "training_summary.json").write_text(
        json.dumps(
            {
                "global_step": 15,
                "completed_steps": 0,
                "initialized_from": "pretrain",
                "base_model_verified": True,
            }
        ),
        encoding="utf-8",
    )
    second = tmp_path / "artifacts" / "train" / "v2"
    verified2 = cli._download_verified_output(
        FakeClient(global_step=30, completed_steps=15, initialized_from="resume"),
        state,
        role="train",
        kernel=_kernel(),
        version=2,
        artifact=second,
        record=False,
    )
    with pytest.raises(typer.BadParameter, match="did not strictly increase"):
        cli._finish_train_outputs(state, verified2, second)
    assert state.latest_resume()["global_step"] == 15
    assert state.latest_resume()["completed_steps"] == 15
    assert state.data["outputs"]["train"]["kernel_version"] == 1


def test_expected_dataset_versions_are_keyed_by_dataset_source_not_role() -> None:
    spec = {
        "inputs": {
            "pretrain": {"source": "alice/proj-pretrain", "version": 3},
            "data": {"source": "alice/proj-data", "version": 4},
            "features": {"source": "alice/proj-features", "version": 2},
            "resume": {"source": "alice/proj-resume", "version": 5},
        }
    }
    versions = cli._expected_dataset_versions(spec)
    assert versions == {
        "alice/proj-pretrain": 3,
        "alice/proj-data": 4,
        "alice/proj-features": 2,
        "alice/proj-resume": 5,
    }
    assert not set(versions) & set(spec["inputs"])


def test_expected_dataset_versions_reject_conflicting_pins_for_one_source() -> None:
    spec = {
        "inputs": {
            "data": {"source": "alice/proj-data", "version": 4},
            "audio": {"source": "alice/proj-data", "version": 5},
        }
    }
    with pytest.raises(typer.BadParameter, match="two versions"):
        cli._expected_dataset_versions(spec)


def test_run_kernel_pushes_the_exact_source_keyed_version_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = {
        "inputs": {
            "pretrain": {"source": "alice/proj-pretrain", "version": 3},
            "data": {"source": "alice/proj-data", "version": 4},
            "features": {"source": "alice/proj-features", "version": 2},
            "resume": {"source": "alice/proj-resume", "version": 5},
        }
    }
    expected = {
        "alice/proj-pretrain": 3,
        "alice/proj-data": 4,
        "alice/proj-features": 2,
        "alice/proj-resume": 5,
    }

    class RecordingClient:
        def __init__(self) -> None:
            self.expected: dict[str, int] | None = None
            self.poll_seconds: float | None = None

        def ensure_owner(self, owner: str) -> None:
            assert owner == "alice"

        def push_kernel(self, _bundle: Path, _kernel: KernelRef, **kwargs: object) -> SimpleNamespace:
            received = kwargs["expected_dataset_versions"]
            assert isinstance(received, dict)
            # The client looks versions up by the metadata dataset source; role names must never
            # appear, and every mounted source must be present with its pinned version.
            assert received == expected
            assert not set(received) & set(spec["inputs"])
            self.expected = dict(received)
            assert kwargs["timeout_seconds"] == 60
            assert kwargs["accelerator"] == "NvidiaTeslaT4"
            return SimpleNamespace(version=11)

        def wait_for_kernel(self, _kernel: KernelRef, **kwargs: object) -> str:
            poll_seconds = kwargs["poll_seconds"]
            assert isinstance(poll_seconds, float)
            self.poll_seconds = poll_seconds
            return "COMPLETE"

    client = RecordingClient()
    context = cli.Context(
        config=SimpleNamespace(
            kaggle=SimpleNamespace(
                owner="alice",
                kernel_slug_prefix="proj",
                accelerator="NvidiaTeslaT4",
                enable_internet=False,
            )
        ),
        paths=SimpleNamespace(work_dir=tmp_path / "work"),
        repo_root=tmp_path,
        config_path=tmp_path / "project.yaml",
    )
    monkeypatch.setattr(cli, "KaggleClient", lambda: client)
    built_kwargs: dict[str, object] = {}

    def fake_build(*_args: object, **kwargs: object) -> dict[str, str]:
        built_kwargs.update(kwargs)
        return {"code_sha256": "b" * 64, "metadata_sha256": "a" * 64}

    monkeypatch.setattr(cli, "build_kernel_bundle", fake_build)
    monkeypatch.setattr(
        cli,
        "_download_verified_output",
        lambda *_args, **_kwargs: SimpleNamespace(files=[], output_dir=str(tmp_path)),
    )
    state = _state(tmp_path)
    cli._run_kernel(context, state, role="train", spec=spec, timeout_seconds=60)
    assert client.expected == expected
    assert built_kwargs["accelerator"] == "NvidiaTeslaT4"
    assert client.poll_seconds == 20.0
    assert state.data["kernels"]["train"]["dataset_versions"] == expected


def test_equal_step_output_never_diverges_active_and_resume_pointers(tmp_path: Path) -> None:
    state = _state(tmp_path)
    v4 = tmp_path / "artifacts" / "train" / "v4"
    verified4 = cli._download_verified_output(
        FakeClient(global_step=45),
        state,
        role="train",
        kernel=_kernel(),
        version=4,
        artifact=v4,
        record=False,
    )
    cli._finish_train_outputs(state, verified4, v4)
    assert state.data["outputs"]["train"]["kernel_version"] == 4
    assert state.latest_resume()["kernel_version"] == 4

    v5 = tmp_path / "artifacts" / "train" / "v5"
    verified5 = cli._download_verified_output(
        FakeClient(global_step=45),
        state,
        role="train",
        kernel=_kernel(),
        version=5,
        artifact=v5,
        record=False,
    )
    cli._finish_train_outputs(state, verified5, v5)
    # Default is read-only for an equal-step round: BOTH pointers stay on the previous output.
    active = state.data["outputs"]["train"]
    chain = state.latest_resume()
    assert active["kernel_version"] == 4
    assert active["global_step"] == 45
    assert chain["kernel_version"] == 4
    assert chain["global_step"] == 45
    assert active["kernel_ref"] == chain["kernel_ref"]
    assert any(
        event["event"] == "historical_output_verified" and event["kernel_version"] == 5
        for event in state.data["history"]
    )

    cli._finish_train_outputs(state, verified5, v5, force_advance=True)
    assert state.data["outputs"]["train"]["kernel_version"] == 5
    assert state.latest_resume()["kernel_version"] == 5
    assert state.data["outputs"]["train"]["global_step"] == state.latest_resume()["global_step"] == 45
