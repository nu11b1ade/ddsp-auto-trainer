"""prepare-data --push: staged manifests are part of the approved upload boundary."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ddsp_auto_trainer import cli
from ddsp_auto_trainer import kaggle_client as kc
from ddsp_auto_trainer.remote import common as remote_common


def test_prepare_data_push_approves_manifest_and_dataset_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_dir = tmp_path / "dataset"
    work = tmp_path / "work"
    context = cli.Context(
        config=SimpleNamespace(
            project=SimpleNamespace(name="probe"),
            kaggle=SimpleNamespace(owner="someone", dataset_slug="probe-data"),
        ),
        paths=SimpleNamespace(dataset_dir=dataset_dir, work_dir=work),
        repo_root=tmp_path,
        config_path=tmp_path / "project.yaml",
    )
    state = cli.RunState.create(work / "state.json", project="probe", config_fingerprint="a" * 64)

    def build_dataset(_config: Any, _paths: Any) -> SimpleNamespace:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        (dataset_dir / "clip.wav").write_bytes(b"wav")
        manifest = {"files": [{"path": "clip.wav"}], "test_singing": []}
        (dataset_dir / remote_common.DATASET_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        (dataset_dir / "qc_report.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(n_train=1, n_val=0)

    def create_zip(_source: Path, out_path: Path, *, files: Any = None) -> Path:
        assert list(files) == ["clip.wav"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"zip")
        return out_path

    class BoundaryClient:
        def __init__(self) -> None:
            self.expected: dict[str, dict[str, Any]] | None = None
            self.staging: Path | None = None

        def ensure_owner(self, owner: str) -> None:
            assert owner == "someone"

        def dataset_exists(self, _dataset: Any) -> bool:
            return False

        def upload_dataset(
            self,
            _dataset: Any,
            staging: Path,
            *,
            expected_files: dict[str, dict[str, Any]],
            existing: bool,
            version_notes: str,
        ) -> int:
            assert existing is False and version_notes
            self.expected = dict(expected_files)
            self.staging = Path(staging)
            approved = {name: info["sha256"] for name, info in expected_files.items()}
            snapshot = kc._snapshot_flat_upload(
                self.staging,
                names=[*approved, "dataset-metadata.json"],
                expected_sha256=approved,
            )
            shutil.rmtree(snapshot, ignore_errors=True)
            return 1

    client = BoundaryClient()
    monkeypatch.setattr(cli, "_load_context", lambda _path: context)
    monkeypatch.setattr(cli, "_load_state", lambda _context: state)
    monkeypatch.setattr(cli, "KaggleClient", lambda: client)
    monkeypatch.setattr("ddsp_auto_trainer.audio_pipeline.build_dataset_for_project", build_dataset)
    monkeypatch.setattr(remote_common, "create_deterministic_zip", create_zip)

    cli.prepare_data(Path("project.yaml"), push=True)

    assert client.expected is not None and client.staging is not None
    assert set(client.expected) == {
        "dataset.zip",
        remote_common.DATASET_MANIFEST_NAME,
        "qc_report.json",
    }
    staging_files = {path.name for path in client.staging.iterdir()}
    assert set(client.expected) == staging_files - {"dataset-metadata.json"}
    assert "dataset-metadata.json" in staging_files
    assert state.data["datasets"]["data"]["version"] == 1
