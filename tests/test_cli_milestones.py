"""CLI-level milestone discovery across verified rounds and legacy artifacts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import typer

from ddsp_auto_trainer import cli
from ddsp_auto_trainer.security import sha256_file


def _record(artifact: Path, version: int, step: int, *, step_field: bool = True) -> dict:
    checkpoint = artifact / "train" / f"v{version}" / f"model_{step}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(f"v{version}-step{step}".encode())
    record = {
        "kernel_version": version,
        "path": f"model_{step}.pt",
        "sha256": sha256_file(checkpoint),
    }
    if step_field:
        record["step"] = step
    return record


def _context(root: Path) -> SimpleNamespace:
    return SimpleNamespace(artifacts_root=root / "artifacts")


def _state(records: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(data={"milestones": records})


def test_verified_milestones_collects_all_rounds_and_prefers_newest_version(tmp_path: Path) -> None:
    context = _context(tmp_path)
    records = [
        _record(context.artifacts_root, 1, 0),
        _record(context.artifacts_root, 1, 4),
        _record(context.artifacts_root, 2, 4),
        _record(context.artifacts_root, 2, 8),
    ]
    (context.artifacts_root / "train" / "v1" / "model_0.pt").unlink()
    selected = cli._verified_milestones(context, _state(records))
    assert sorted(selected) == [4, 8]
    assert selected[4] == context.artifacts_root / "train" / "v2" / "model_4.pt"
    assert selected[8] == context.artifacts_root / "train" / "v2" / "model_8.pt"


def test_verified_milestones_infers_step_from_filename(tmp_path: Path) -> None:
    context = _context(tmp_path)
    records = [
        _record(context.artifacts_root, 1, 0, step_field=False),
        _record(context.artifacts_root, 1, 12, step_field=False),
    ]
    selected = cli._verified_milestones(context, _state(records))
    assert sorted(selected) == [12]


def test_verified_milestones_requires_trained_steps_and_matching_hash(tmp_path: Path) -> None:
    context = _context(tmp_path)
    with pytest.raises(typer.BadParameter, match="no verified trained milestone"):
        cli._verified_milestones(context, _state([_record(context.artifacts_root, 1, 0)]))
    records = [_record(context.artifacts_root, 1, 4)]
    path = context.artifacts_root / "train" / "v1" / "model_4.pt"
    path.write_bytes(b"tampered")
    with pytest.raises(typer.BadParameter, match="no longer matches"):
        cli._verified_milestones(context, _state(records))
    path.unlink()
    with pytest.raises(typer.BadParameter, match="not local"):
        cli._verified_milestones(context, _state(records))


def test_explicit_train_dir_selects_only_trained_milestones(tmp_path: Path) -> None:
    context = _context(tmp_path)
    baseline = tmp_path / "model_0.pt"
    baseline.touch()
    with pytest.raises(typer.BadParameter, match="no trained"):
        cli._select_infer_checkpoints(context, _state([]), tmp_path)

    first = tmp_path / "model_200.pt"
    last = tmp_path / "model_1200.pt"
    for path in (last, first, tmp_path / "model_extra.pt", tmp_path / "resume_latest.pt"):
        path.touch()
    assert cli._select_infer_checkpoints(context, _state([]), tmp_path) == ([first, last], [200, 1200])
