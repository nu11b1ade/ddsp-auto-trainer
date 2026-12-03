"""Common remote utilities: deterministic archives, feature validation, bundle generation."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ddsp_auto_trainer.remote import builder, common
from ddsp_auto_trainer.security import PathTraversalError, UnsafeArchiveError, safe_extract_tar


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _notebook_cell_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert len(notebook["cells"]) == 1
    cell = notebook["cells"][0]
    assert cell["cell_type"] == "code"
    assert cell["id"] == builder.NOTEBOOK_CELL_ID
    assert cell["execution_count"] is None
    assert cell["metadata"] == {}
    assert cell["outputs"] == []
    return "".join(cell["source"])


def test_deterministic_zip_is_byte_stable_and_sorted(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "b").mkdir(parents=True)
    (root / "a.txt").write_bytes(b"alpha")
    (root / "b" / "c.txt").write_bytes(b"gamma")
    first = common.create_deterministic_zip(root, tmp_path / "one.zip")
    second = common.create_deterministic_zip(root, tmp_path / "two.zip")
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert archive.namelist() == ["a.txt", "b/c.txt"]
        assert archive.read("b/c.txt") == b"gamma"
    with pytest.raises(PathTraversalError):
        common.create_deterministic_zip(root, tmp_path / "bad.zip", files=["../escape"])


def test_safe_extract_tar_rejects_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "evil.tar"
    with tarfile.open(archive, "w") as handle:
        info = tarfile.TarInfo("../escape.txt")
        payload = b"owned"
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
    with pytest.raises(UnsafeArchiveError):
        safe_extract_tar(archive, tmp_path / "dest", {"../escape.txt": "safe.txt"})


def _dataset_archive(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "dataset"
    (root / "train" / "audio").mkdir(parents=True)
    audio = b"RIFF-not-really"
    (root / "train" / "audio" / "clip.wav").write_bytes(audio)
    manifest = {
        "schema_version": 1,
        "files": [
            {
                "path": "train/audio/clip.wav",
                "sha256": _sha(audio),
                "bytes": len(audio),
            }
        ],
        "test_singing": [],
    }
    manifest_path = tmp_path / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    archive = common.create_deterministic_zip(root, tmp_path / "dataset.zip")
    return archive, manifest_path


def test_extract_dataset_archive_verifies_hash_and_member_set(tmp_path: Path) -> None:
    archive, manifest = _dataset_archive(tmp_path)
    result = common.extract_dataset_archive(
        tmp_path,
        tmp_path / "out",
        expected_archive_sha256=_sha(archive.read_bytes()),
        expected_manifest_sha256=_sha(manifest.read_bytes()),
    )
    assert (Path(result["root"]) / "train/audio/clip.wav").read_bytes() == b"RIFF-not-really"

    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_data["files"][0]["bytes"] = 1
    manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    with pytest.raises(common.ManifestError):
        common.extract_dataset_archive(tmp_path, tmp_path / "bad")


def test_resolve_input_dir_prefers_current_kaggle_mount_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_root = tmp_path / "kaggle-input"
    current = input_root / "datasets" / "alice" / "probe-data"
    legacy = input_root / "probe-data"
    current.mkdir(parents=True)
    legacy.mkdir()
    monkeypatch.setattr(common, "KAGGLE_INPUT_ROOT", input_root)
    spec = {"inputs": {"data": {"source": "alice/probe-data", "slug": "probe-data"}}}
    assert common.resolve_input_dir(spec, "data") == current

    current.rmdir()
    assert common.resolve_input_dir(spec, "data") == legacy

    legacy.rmdir()
    with pytest.raises(common.RemoteError) as error:
        common.resolve_input_dir(spec, "data")
    message = str(error.value)
    assert str(current) in message and str(legacy) in message

    source_only = {"inputs": {"data": {"source": "alice/probe-data"}}}
    current.mkdir(parents=True)
    assert common.resolve_input_dir(source_only, "data") == current

    local = tmp_path / "local-input"
    assert common.resolve_input_dir({"inputs": {"data": {"path": str(local)}}}, "data") == local


def _dataset_unpacked_world(tmp_path: Path) -> tuple[Path, Path, Path, bytes, bytes]:
    mount = tmp_path / "data-mount"
    dataset = mount / "dataset"
    clip = b"RIFF-clip"
    song = b"RIFF-song"
    (dataset / "train" / "audio").mkdir(parents=True)
    (dataset / "test_singing" / "audio").mkdir(parents=True)
    (dataset / "train" / "audio" / "clip.wav").write_bytes(clip)
    (dataset / "test_singing" / "audio" / "song.wav").write_bytes(song)
    (mount / "qc_report.json").write_text("{}", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "files": [
            {
                "path": "train/audio/clip.wav",
                "sha256": _sha(clip),
                "bytes": len(clip),
                "split": "train",
            }
        ],
        "test_singing": [
            {
                "path": "test_singing/audio/song.wav",
                "sha256": _sha(song),
            }
        ],
    }
    manifest_path = mount / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return mount, dataset, manifest_path, clip, song


def test_extract_dataset_from_kaggle_auto_unpacked_directory(tmp_path: Path) -> None:
    mount, _dataset, manifest, clip, song = _dataset_unpacked_world(tmp_path)
    out = tmp_path / "out"
    result = common.extract_dataset_archive(
        mount,
        out,
        expected_manifest_sha256=_sha(manifest.read_bytes()),
    )
    assert result["extraction"] == "auto_unpacked"
    assert result["archive_sha256"] is None
    assert (out / "train/audio/clip.wav").read_bytes() == clip
    assert (out / "test_singing/audio/song.wav").read_bytes() == song


def test_extract_dataset_returns_mount_root_layout(tmp_path: Path) -> None:
    mount, dataset, manifest, clip, song = _dataset_unpacked_world(tmp_path)
    dataset.rename(tmp_path / "unused-nested-dataset")
    (mount / "train" / "audio").mkdir(parents=True)
    (mount / "test_singing" / "audio").mkdir(parents=True)
    (mount / "train" / "audio" / "clip.wav").write_bytes(clip)
    (mount / "test_singing" / "audio" / "song.wav").write_bytes(song)
    result = common.extract_dataset_archive(
        mount,
        tmp_path / "out",
        expected_manifest_sha256=_sha(manifest.read_bytes()),
    )
    assert result["extraction"] == "auto_unpacked"
    assert (tmp_path / "out/train/audio/clip.wav").read_bytes() == clip


@pytest.mark.parametrize("case", ["tampered", "missing", "extra", "nested_sidecar"])
def test_extract_dataset_auto_unpacked_fails_closed(tmp_path: Path, case: str) -> None:
    mount, dataset, manifest, clip, _song = _dataset_unpacked_world(tmp_path)
    if case == "tampered":
        (dataset / "train/audio/clip.wav").write_bytes(b"X" * len(clip))
    elif case == "missing":
        (dataset / "train/audio/clip.wav").unlink()
    elif case == "nested_sidecar":
        (dataset / "qc_report.json").write_text("{}", encoding="utf-8")
    else:
        (dataset / "train/audio/extra.wav").write_bytes(b"extra")
    with pytest.raises(common.ManifestError):
        common.extract_dataset_archive(
            mount,
            tmp_path / "out",
            expected_manifest_sha256=_sha(manifest.read_bytes()),
        )


def test_extract_dataset_verifies_manifest_before_auto_unpack(tmp_path: Path) -> None:
    mount, _dataset, _manifest, _clip, _song = _dataset_unpacked_world(tmp_path)
    with pytest.raises(common.ManifestError):
        common.extract_dataset_archive(
            mount,
            tmp_path / "out",
            expected_manifest_sha256="f" * 64,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("case", ["extra_file", "extra_dir", "symlink_sidecar", "directory_sidecar"])
def test_extract_dataset_auto_unpacked_rejects_unexpected_mount_entries(tmp_path: Path, case: str) -> None:
    mount, _dataset, manifest, _clip, _song = _dataset_unpacked_world(tmp_path)
    if case == "extra_file":
        (mount / "notes.txt").write_text("unexpected", encoding="utf-8")
        expected_message = "unexpected entry beside auto-unpacked input"
    elif case == "extra_dir":
        (mount / "unexpected").mkdir()
        expected_message = "unexpected entry beside auto-unpacked input"
    elif case == "symlink_sidecar":
        (mount / "qc_report.json").unlink()
        (mount / "qc_report.json").symlink_to(manifest)
        expected_message = "sidecar is a symlink"
    else:
        (mount / "qc_report.json").unlink()
        (mount / "qc_report.json").mkdir()
        expected_message = "sidecar is not a regular file"
    with pytest.raises(common.ManifestError, match=expected_message):
        common.extract_dataset_archive(
            mount,
            tmp_path / "out",
            expected_manifest_sha256=_sha(manifest.read_bytes()),
        )


def test_extract_dataset_auto_unpacked_requires_pinned_manifest(tmp_path: Path) -> None:
    mount, _dataset, _manifest, _clip, _song = _dataset_unpacked_world(tmp_path)
    with pytest.raises(common.ManifestError, match="pinned manifest_sha256"):
        common.extract_dataset_archive(mount, tmp_path / "out")


def _features_unpacked_world(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, bytes]]:
    mount = tmp_path / "features-mount"
    features = mount / "features"
    files = {
        "train/units/clip.npy": b"train-units",
        "val/units/clip.npy": b"val-units",
    }
    for relative, payload in files.items():
        path = features / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    manifest = {
        "schema_version": 1,
        "kind": "preprocess",
        "files": [
            {
                "path": relative,
                "sha256": _sha(payload),
                "size_bytes": len(payload),
            }
            for relative, payload in sorted(files.items())
        ],
    }
    manifest_path = mount / "preprocess_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return mount, features, manifest_path, files


def test_extract_dataset_tar_archive_fallback_still_verifies(tmp_path: Path) -> None:
    mount, dataset, manifest, clip, _song = _dataset_unpacked_world(tmp_path)
    archive = common.create_deterministic_tar(dataset, mount / "dataset.tar")
    result = common.extract_dataset_archive(
        mount,
        tmp_path / "out",
        expected_archive_sha256=_sha(archive.read_bytes()),
        expected_manifest_sha256=_sha(manifest.read_bytes()),
    )
    assert result["extraction"] == "archive"
    assert result["archive_format"] == "tar"
    assert (tmp_path / "out/train/audio/clip.wav").read_bytes() == clip


def test_extract_features_from_kaggle_auto_unpacked_directory(tmp_path: Path) -> None:
    mount, _features, manifest, files = _features_unpacked_world(tmp_path)
    out = tmp_path / "out"
    result = common.extract_features_archive(
        mount,
        out,
        expected_manifest_sha256=_sha(manifest.read_bytes()),
    )
    assert result["extraction"] == "auto_unpacked"
    assert result["archive_sha256"] is None
    for relative, payload in files.items():
        assert (out / relative).read_bytes() == payload


@pytest.mark.parametrize("case", ["tampered", "missing", "extra", "nested_sidecar"])
def test_extract_features_auto_unpacked_fails_closed(tmp_path: Path, case: str) -> None:
    mount, features, manifest, files = _features_unpacked_world(tmp_path)
    target = features / "train/units/clip.npy"
    if case == "tampered":
        target.write_bytes(b"X" * len(files["train/units/clip.npy"]))
    elif case == "missing":
        target.unlink()
    elif case == "nested_sidecar":
        (features / "pitch_aug_dict.json").write_text("{}", encoding="utf-8")
    else:
        (features / "train/units/extra.npy").write_bytes(b"extra")
    with pytest.raises(common.ManifestError):
        common.extract_features_archive(
            mount,
            tmp_path / "out",
            expected_manifest_sha256=_sha(manifest.read_bytes()),
        )


@pytest.mark.parametrize("case", ["extra_file", "extra_dir", "symlink_sidecar", "directory_sidecar"])
def test_extract_features_auto_unpacked_rejects_unexpected_mount_entries(tmp_path: Path, case: str) -> None:
    mount, _features, manifest, _files = _features_unpacked_world(tmp_path)
    if case == "extra_file":
        (mount / "notes.txt").write_text("unexpected", encoding="utf-8")
        expected_message = "unexpected entry beside auto-unpacked input"
    elif case == "extra_dir":
        (mount / "unexpected").mkdir()
        expected_message = "unexpected entry beside auto-unpacked input"
    elif case == "symlink_sidecar":
        (mount / "pitch_aug_dict.json").symlink_to(manifest)
        expected_message = "sidecar is a symlink"
    else:
        (mount / "pitch_aug_dict.json").mkdir()
        expected_message = "sidecar is not a regular file"
    with pytest.raises(common.ManifestError, match=expected_message):
        common.extract_features_archive(
            mount,
            tmp_path / "out",
            expected_manifest_sha256=_sha(manifest.read_bytes()),
        )


def test_extract_features_auto_unpacked_requires_pinned_manifest(tmp_path: Path) -> None:
    mount, _features, _manifest, _files = _features_unpacked_world(tmp_path)
    with pytest.raises(common.ManifestError, match="pinned manifest_sha256"):
        common.extract_features_archive(mount, tmp_path / "out")


def test_extract_features_archive_path_still_verifies(tmp_path: Path) -> None:
    mount, features, manifest, files = _features_unpacked_world(tmp_path)
    archive = common.create_deterministic_tar(features, mount / "features.tar")
    result = common.extract_features_archive(
        mount,
        tmp_path / "out",
        expected_archive_sha256=_sha(archive.read_bytes()),
        expected_manifest_sha256=_sha(manifest.read_bytes()),
    )
    assert result["extraction"] == "archive"
    assert result["archive_sha256"] == _sha(archive.read_bytes())
    for relative, payload in files.items():
        assert (tmp_path / "out" / relative).read_bytes() == payload


def test_validate_feature_streams_requires_all_six_and_crop_len(tmp_path: Path) -> None:
    streams = {
        name: np.zeros((12, 3), dtype=np.float32)
        for name in ("units", "mel", "aug_mel", "f0", "volume", "aug_vol")
    }
    lengths = common.validate_feature_streams(streams, crop_len=12, rel_path="x.wav")
    assert lengths["units"] == [12]
    with pytest.raises(common.RemoteError):
        common.validate_feature_streams({**streams, "f0": np.zeros((11, 1))}, crop_len=12, rel_path="x.wav")
    missing = dict(streams)
    missing.pop("aug_vol")
    with pytest.raises(common.RemoteError):
        common.validate_feature_streams(missing, crop_len=12, rel_path="x.wav")


def test_align_feature_streams_truncates_to_upstream_crop_grid() -> None:
    def streams(base: int, mel: int, *, width: int = 2) -> dict[str, np.ndarray]:
        return {
            "units": np.zeros((base, width), dtype=np.float32),
            "mel": np.zeros((mel, 8), dtype=np.float32),
            "aug_mel": np.zeros((mel, 8), dtype=np.float32),
            "f0": np.zeros((base, 1), dtype=np.float32),
            "volume": np.zeros((base, 1), dtype=np.float32),
            "aug_vol": np.zeros((base, 1), dtype=np.float32),
        }

    aligned, lengths = common.align_feature_streams(streams(13, 12), crop_len=12, rel_path="clip.wav")
    assert {name: array.shape[0] for name, array in aligned.items()} == dict.fromkeys(aligned, 12)
    assert lengths["mel"] == [12]
    common.align_feature_streams(streams(12, 12), crop_len=12, rel_path="clip.wav")
    with pytest.raises(common.RemoteError, match=r"0\.\.1"):
        common.align_feature_streams(streams(14, 11), crop_len=12, rel_path="clip.wav")
    with pytest.raises(common.RemoteError, match="crop_len"):
        common.align_feature_streams(streams(11, 11), crop_len=12, rel_path="clip.wav")
    with pytest.raises(common.RemoteError, match="shape"):
        common.align_feature_streams(
            {**streams(12, 12), "mel": np.zeros((12, 8, 1), dtype=np.float32)},
            crop_len=12,
            rel_path="clip.wav",
        )
    with pytest.raises(common.RemoteError, match="non-finite"):
        bad = streams(12, 12)
        bad["f0"][0, 0] = np.inf
        common.align_feature_streams(bad, crop_len=12, rel_path="clip.wav")
    with pytest.raises(common.RemoteError, match="inconsistent"):
        common.align_feature_streams(
            {**streams(12, 12), "f0": np.zeros((13, 1), dtype=np.float32)},
            crop_len=12,
            rel_path="clip.wav",
        )


def test_validate_pretrain_pins_rejects_code_destinations_and_missing_base() -> None:
    base = _spec()["pretrain_pins"]
    for pin in (
        {**base, "manifest_sha256": "not-a-sha"},
        {**base, "ddsp_svc_commit": "0" * 40},
        {
            **base,
            "files": [{**base["files"][0], "install_path": "reflow/config.py"}],
        },
        {
            **base,
            "files": [{**base["files"][0], "install_path": "pretrain/x/evil.py"}],
        },
        {**base, "files": [{**base["files"][0], "role": "asset"}]},
    ):
        with pytest.raises(common.RemoteSpecError):
            common.validate_pretrain_pins(pin, ddsp_commit=base["ddsp_svc_commit"])


def _spec() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "mode": "preprocess",
        "project": "probe",
        "config_fingerprint": "a" * 64,
        "seeds": {"preprocess": 1, "train": 2, "smoke": 3, "infer": 4},
        "ddsp_svc": {
            "repo_url": "https://github.com/yxlllc/DDSP-SVC.git",
            "branch": "6.3",
            "commit": "6f3baa7f264a38b22ab60389719f1f7432c99964",
        },
        "paths": {"work_dir": "/tmp/work", "output_dir": "/tmp/out"},
        "pretrain_pins": {
            "schema_version": 1,
            "manifest_sha256": "d" * 64,
            "ddsp_svc_commit": "6f3baa7f264a38b22ab60389719f1f7432c99964",
            "base_model": "probe",
            "files": [
                {
                    "install_path": "pretrain/probe/model_0.pt",
                    "sha256": "e" * 64,
                    "size": 3,
                    "role": "base_model_checkpoint",
                }
            ],
        },
        "data": {"sampling_rate": 44100, "duration": 2.0},
        "model": {"t_start": 0.0},
        "train": {"batch_size": 1},
        "inputs": {
            "pretrain": {
                "slug": "ddsp63-pretrain-assets",
                "source": "alice/ddsp63-pretrain-assets",
                "version": 1,
            },
            "data": {
                "slug": "probe-data",
                "source": "alice/probe-data",
                "version": 2,
                "archive_sha256": "b" * 64,
                "manifest_sha256": "c" * 64,
            },
        },
    }


def test_builder_embeds_spec_and_private_metadata(tmp_path: Path) -> None:
    spec = _spec()
    bundle_dir = tmp_path / "bundle"
    result = builder.build_kernel_bundle(
        bundle_dir,
        spec=spec,
        kernel_ref="alice/probe-preprocess",
        entry_version="test",
    )
    metadata = json.loads((bundle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_private"] is True
    assert metadata["enable_gpu"] is True
    assert "machine_shape" not in metadata  # default T4 must stay implicit
    assert metadata["kernel_type"] == "notebook"
    assert metadata["code_file"] == builder.BUNDLE_FILENAME == "kaggle_entry.ipynb"
    assert metadata["title"] == "probe-preprocess"  # Kaggle slugifies title, not id.slug
    assert metadata["dataset_sources"] == ["alice/ddsp63-pretrain-assets", "alice/probe-data"]
    assert result["code_sha256"] == _sha((bundle_dir / builder.BUNDLE_FILENAME).read_bytes())
    entry = _notebook_cell_source(bundle_dir / builder.BUNDLE_FILENAME)
    assert "ddsp_auto_trainer.remote.preprocess_runner" in entry
    notebook_text = (bundle_dir / builder.BUNDLE_FILENAME).read_text(encoding="utf-8")
    assert '"is_private":true' not in notebook_text  # metadata only, never in the notebook

    probe = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import json,sys;"
                "nb=json.load(open(sys.argv[1],encoding='utf-8'));"
                "src=''.join(nb['cells'][0]['source']);"
                "ns={'__name__':'bundle'};"
                "exec(compile(src,sys.argv[1],'exec'),ns);"
                "m=sys.modules['ddsp_auto_trainer.remote.common'];"
                "t=sys.modules['ddsp_auto_trainer.remote.train_runner'];"
                "print(json.dumps({'spec':ns['SPEC'],'seed':m.derive_seed(1,'clip'),"
                "'order':t.epoch_order(4,seed=1,epoch=0)}))"
            ),
            str(bundle_dir / builder.BUNDLE_FILENAME),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    result_json = json.loads(probe.stdout)
    embedded = result_json["spec"]
    assert embedded["kernel"]["ref"] == "alice/probe-preprocess"
    assert embedded["mode"] == "preprocess"
    assert result_json["seed"] == common.derive_seed(1, "clip")
    assert result_json["order"]


def test_builder_omits_machine_shape_for_default_gpu(tmp_path: Path) -> None:
    for index, accelerator in enumerate((None, "", "NvidiaTeslaT4", " NvidiaTeslaT4 ")):
        bundle_dir = tmp_path / f"default-{index}"
        builder.build_kernel_bundle(
            bundle_dir,
            spec=_spec(),
            kernel_ref="alice/probe-preprocess",
            accelerator=accelerator,
        )
        metadata = json.loads((bundle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert metadata["enable_gpu"] is True
        assert "machine_shape" not in metadata


def test_builder_emits_machine_shape_only_for_supported_non_default_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder, "SUPPORTED_ACCELERATORS", (builder.DEFAULT_ACCELERATOR, "NvidiaTeslaP100"))
    bundle_dir = tmp_path / "non-default"
    builder.build_kernel_bundle(
        bundle_dir,
        spec=_spec(),
        kernel_ref="alice/probe-preprocess",
        accelerator="NvidiaTeslaP100",
    )
    metadata = json.loads((bundle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["enable_gpu"] is True
    assert metadata["machine_shape"] == "NvidiaTeslaP100"


@pytest.mark.parametrize("accelerator", ["NvidiaTeslaP100", "Nvidia Tesla T4!", "BogusGpu"])
def test_builder_rejects_unsupported_accelerators(tmp_path: Path, accelerator: str) -> None:
    with pytest.raises(builder.BundleError, match="accelerator"):
        builder.build_kernel_bundle(
            tmp_path / "invalid",
            spec=_spec(),
            kernel_ref="alice/probe-preprocess",
            accelerator=accelerator,
        )


def test_builder_rejects_kernel_ref_mismatch_and_missing_pins(tmp_path: Path) -> None:
    spec = _spec()
    spec["kernel"] = {"ref": "alice/other-kernel"}
    with pytest.raises(builder.BundleError):
        builder.build_kernel_bundle(tmp_path / "b", spec=spec, kernel_ref="alice/probe-preprocess")
    bad = _spec()
    bad["inputs"]["data"].pop("archive_sha256")
    with pytest.raises(builder.BundleError):
        builder.validate_run_spec(bad)


def test_builder_requires_data_manifest_pin_for_infer_specs() -> None:
    spec = _spec()
    spec["mode"] = "infer"
    spec["inputs"]["checkpoint"] = {
        "path": "/tmp/checkpoints",
        "version": 1,
        "files": {"model_1000.pt": "e" * 64},
    }
    builder.validate_run_spec(spec)
    spec["inputs"]["data"].pop("manifest_sha256")
    with pytest.raises(builder.BundleError, match=r"inputs\.data\.manifest_sha256"):
        builder.validate_run_spec(spec)


def test_builder_requires_a_notebook_code_file(tmp_path: Path) -> None:
    with pytest.raises(builder.BundleError, match=r"\.ipynb"):
        builder.build_kernel_bundle(
            tmp_path / "b",
            spec=_spec(),
            kernel_ref="alice/probe-preprocess",
            code_file="kaggle_entry.py",
        )


def test_render_notebook_preserves_entry_source_verbatim() -> None:
    source = builder.render_entry(_spec(), entry_version="0.0.0")
    notebook = builder.render_notebook(source)
    assert "".join(notebook["cells"][0]["source"]) == source
    assert notebook["cells"][0]["id"] == builder.NOTEBOOK_CELL_ID
    with pytest.raises(builder.BundleError):
        builder.render_notebook("   \n")


def test_runners_do_not_import_ddsp_svc_modules_before_checkout() -> None:
    """Every ``reflow``/``ddsp`` import must be inside a function (after checkout bootstrap)."""
    import ast

    root = Path(__file__).resolve().parents[1] / "src" / "ddsp_auto_trainer" / "remote"
    for name in ("train_runner.py", "preprocess_runner.py", "infer_runner.py", "smoke_runner.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] in {"reflow", "ddsp"} for alias in node.names), (
                    f"{name} imports a DDSP-SVC module at startup"
                )
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in {"reflow", "ddsp"}, (
                    f"{name} imports a DDSP-SVC module at startup"
                )


def test_runtime_environment_records_dependency_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata

    installed = importlib.metadata.version("torch")
    monkeypatch.setenv("DDSP_LOCKED_PACKAGES", json.dumps({"torch": installed}))
    monkeypatch.setenv("DDSP_REQUIREMENTS_LOCK_SHA256", "f" * 64)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    environment = common.runtime_environment()
    assert environment["dependency_lock_sha256"] == "f" * 64
    assert environment["locked_packages"] == {"torch": installed}
    assert environment["installed_locked_packages"] == {"torch": installed}
    assert environment["kaggle_kernel_run_type"] == "Interactive"
    assert environment["python"] and environment["torch"]


def test_builder_binds_positive_dataset_versions(tmp_path: Path) -> None:
    spec = _spec()
    spec["inputs"]["data"]["version"] = 0
    with pytest.raises(builder.BundleError, match="positive dataset version"):
        builder.build_kernel_bundle(tmp_path / "b", spec=spec, kernel_ref="alice/probe-preprocess")
    spec["inputs"]["data"]["version"] = True
    with pytest.raises(builder.BundleError, match="positive dataset version"):
        builder.build_kernel_bundle(tmp_path / "b2", spec=spec, kernel_ref="alice/probe-preprocess")


def test_builder_rejects_non_private_metadata_written_on_disk(tmp_path: Path) -> None:
    spec = _spec()
    bundle_dir = tmp_path / "bundle"
    builder.build_kernel_bundle(bundle_dir, spec=spec, kernel_ref="alice/probe-preprocess")
    metadata_path = bundle_dir / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["is_private"] = "true"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    from ddsp_auto_trainer.security import PrivacyPolicyError, assert_kernel_metadata_file_private

    with pytest.raises(PrivacyPolicyError):
        assert_kernel_metadata_file_private(metadata_path)


def test_rendered_entry_bootstraps_locked_dependencies_before_embedded_modules() -> None:
    entry = builder.render_entry(_spec(), entry_version="0.0.0")
    bootstrap = (
        entry.index("    _bootstrap_dependencies()")
        if "    _bootstrap_dependencies()" in entry
        else entry.index("_bootstrap_dependencies()")
    )
    sources = entry.index("_module_sources = ")
    execute = entry.index("exec(compile(")
    assert bootstrap < sources < execute
    assert entry.index("_locked_packages()") < bootstrap


def test_project_requirements_put_outputs_on_kaggle_working_and_scratch_outside(
    repo_root: Path,
) -> None:
    from ddsp_auto_trainer import cli
    from ddsp_auto_trainer.config import load_project_config, resolve_paths

    config_path = repo_root / "configs" / "projects" / "smoke_test.yaml"
    config = load_project_config(config_path)
    context = cli.Context(
        config=config,
        paths=resolve_paths(config, repo_root),
        repo_root=repo_root,
        config_path=config_path,
    )
    requirements = cli._requirements(context)
    assert requirements["paths"] == {
        "work_dir": "/tmp/ddsp_work",
        "output_dir": "/kaggle/working",
    }
    assert cli.KAGGLE_WORK_DIR == "/tmp/ddsp_work"
    assert cli.KAGGLE_OUTPUT_DIR == "/kaggle/working"


def test_runtime_compatibility_errors_detect_every_determinism_field() -> None:
    current = {key: f"value-{key}" for key in common.RESUME_RUNTIME_KEYS}
    assert common.runtime_compatibility_errors(current, current=current) == []
    stored = dict(current)
    stored["torch"] = "9.9.9"
    stored["dependency_lock_sha256"] = "c" * 64
    errors = common.runtime_compatibility_errors(stored, current=current)
    assert any(error.startswith("torch:") for error in errors)
    assert any(error.startswith("dependency_lock_sha256:") for error in errors)
    assert common.runtime_compatibility_errors(None, current=current) == [
        "checkpoint has no runtime compatibility snapshot"
    ]


# ---------------------------------------------------------------------------
# Colab in-VM pinned pretrain download
# ---------------------------------------------------------------------------

_HF = "https://huggingface.co/org/repo/resolve/" + "0" * 40
_GH = "https://github.com/org/repo/releases/download/v1"


class _Server:
    """Fake opener: serves pinned bytes per URL and counts requests."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = dict(files)
        self.requests: list[str] = []

    def __call__(self, url: str, timeout: float) -> Any:
        self.requests.append(url)
        return io.BytesIO(self.files[url])


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_fixture(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any], _Server]:
    import torch

    state = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.ones(3)}
    sf_buffer = io.BytesIO()
    torch.save(
        {"meta": {"version": "v1"}, "files": {"model_0.pt": {"global_step": 7, "model": state}}}, sf_buffer
    )
    model_buffer = io.BytesIO()
    torch.save({"global_step": 7, "model": dict(state)}, model_buffer)
    sf_bytes, model_bytes = sf_buffer.getvalue(), model_buffer.getvalue()
    vec = b"contentvec-weights" * 100
    member = b'{"num_mels": 128}'
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        zf.writestr("voc/config.json", member)
        zf.writestr("voc/other.bin", b"ignored")
    zip_bytes = zip_buffer.getvalue()
    urls = {"sf": f"{_HF}/base.sf_dlc", "vec": f"{_HF}/pytorch_model.bin", "zip": f"{_GH}/voc.zip"}
    pins = {
        "files": [
            {"install_path": "pretrain/model_0.pt", "role": "base_model_checkpoint",
             "sha256": _sha(model_bytes), "size": len(model_bytes)},
            {"install_path": "pretrain/contentvec/pytorch_model.bin", "role": "contentvec",
             "sha256": _sha(vec), "size": len(vec)},
            {"install_path": "pretrain/nsf_hifigan/config.json", "role": "nsf_hifigan",
             "sha256": _sha(member), "size": len(member)},
        ]
    }  # fmt: skip
    download = {
        "schema_version": 1,
        "target_dir": str(tmp_path / "ddsp_in" / "pretrain"),
        "assets": [
            {"name": "base__model_0.pt", "install_path": "pretrain/model_0.pt", "kind": "sf_dlc",
             "url": urls["sf"], "archive_sha256": _sha(sf_bytes), "archive_size": len(sf_bytes),
             "model_entry": "model_0.pt", "state_dict_sha256": common.state_dict_digest(state),
             "sha256": _sha(model_bytes), "size": len(model_bytes)},
            {"name": "contentvec__pytorch_model.bin", "install_path": "pretrain/contentvec/pytorch_model.bin",
             "kind": "file", "url": urls["vec"], "sha256": _sha(vec), "size": len(vec)},
            {"name": "nsf_hifigan__config.json", "install_path": "pretrain/nsf_hifigan/config.json",
             "kind": "zip_member", "url": urls["zip"], "member": "voc/config.json",
             "archive_sha256": _sha(zip_bytes), "archive_size": len(zip_bytes),
             "sha256": _sha(member), "size": len(member)},
        ],
    }  # fmt: skip
    server = _Server({urls["sf"]: sf_bytes, urls["vec"]: vec, urls["zip"]: zip_bytes})
    return download, pins, server


def _materialize(download: dict[str, Any], pins: dict[str, Any], server: _Server) -> dict[str, Any]:
    return common.materialize_pretrain_download(
        download, pins=pins, target_dir=download["target_dir"], opener=server, sleep=lambda _s: None
    )


def test_pretrain_download_materializes_verified_flat_layout(tmp_path: Path) -> None:
    download, pins, server = _download_fixture(tmp_path)
    report = _materialize(download, pins, server)
    target = Path(download["target_dir"])
    assert sorted(p.name for p in target.iterdir()) == sorted(a["name"] for a in download["assets"])
    for asset in download["assets"]:
        assert common.sha256_file(target / asset["name"]) == asset["sha256"]
    assert set(report["assets"].values()) == {"downloaded", "extracted"}
    # Second run: everything present + verified -> no network at all.
    server.requests.clear()
    again = _materialize(download, pins, server)
    assert server.requests == [] and set(again["assets"].values()) == {"present"}


def test_tampered_sf_dlc_is_rejected_before_unpacking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    download, pins, server = _download_fixture(tmp_path)
    url = download["assets"][0]["url"]
    data = bytearray(server.files[url])
    data[len(data) // 2] ^= 0xFF  # same size, different bytes
    server.files[url] = bytes(data)

    def never(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("tampered archive must never reach the unpickler")

    monkeypatch.setattr(common, "safe_torch_load", never)
    with pytest.raises(common.DownloadError, match="sha256"):
        _materialize(download, pins, server)
    target = Path(download["target_dir"])
    assert not (target / "base__model_0.pt").exists()
    cache = target.parent / ".ddsp_download_cache"
    assert list(cache.iterdir()) == []  # temp download removed, nothing cached


def test_oversized_or_truncated_downloads_fail(tmp_path: Path) -> None:
    download, pins, server = _download_fixture(tmp_path)
    url = download["assets"][1]["url"]
    server.files[url] += b"extra"
    with pytest.raises(common.DownloadError, match="exceeds"):
        _materialize(download, pins, server)
    server.files[url] = server.files[url][:10]
    with pytest.raises(common.DownloadError, match="truncated"):
        _materialize(download, pins, server)
    assert len(server.requests) >= 4  # truncation is retried; oversize is not


def test_sf_dlc_with_wrong_state_dict_digest_is_rejected(tmp_path: Path) -> None:
    download, pins, server = _download_fixture(tmp_path)
    download["assets"][0]["state_dict_sha256"] = "e" * 64
    with pytest.raises(common.DownloadError, match="state_dict"):
        _materialize(download, pins, server)
    assert not (Path(download["target_dir"]) / "base__model_0.pt").exists()


def test_vm_reserialised_sf_dlc_restores_despite_different_host_container_bytes(
    tmp_path: Path,
) -> None:
    """Cross-version ``torch.save`` container bytes differ, but the pinned state dict does not."""
    import torch

    download, pins, server = _download_fixture(tmp_path)
    asset = download["assets"][0]
    state = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.ones(3)}
    host_buffer = io.BytesIO()
    torch.save({"global_step": 7, "model": state}, host_buffer, pickle_protocol=4)
    host_bytes = host_buffer.getvalue()
    asset["sha256"] = pins["files"][0]["sha256"] = _sha(host_bytes)
    asset["size"] = pins["files"][0]["size"] = len(host_bytes)

    report = _materialize(download, pins, server)
    vm_entry = report["vm_materialized"][asset["name"]]
    target = Path(download["target_dir"])
    materialized = target / asset["name"]
    assert vm_entry["sha256"] == common.sha256_file(materialized)
    assert vm_entry["size"] == materialized.stat().st_size
    assert vm_entry["sha256"] != pins["files"][0]["sha256"]
    assert vm_entry["state_dict_sha256"] == asset["state_dict_sha256"]

    # A second run reuses the VM-written container without touching the network.
    server.requests.clear()
    again = _materialize(download, pins, server)
    assert server.requests == []
    assert again["assets"][asset["name"]] == "present"
    assert again["vm_materialized"][asset["name"]] == vm_entry

    manifest = {
        "schema_version": 1,
        "ddsp_svc": {"commit": "f" * 40},
        "base_model": "probe",
        "state_dict_sha256": asset["state_dict_sha256"],
        "files": [
            {
                "name": item["name"],
                "install_path": item["install_path"],
                "role": "base_model_checkpoint" if item["kind"] == "sf_dlc" else "asset",
                "sha256": item["sha256"],
                "size": item["size"],
            }
            for item in download["assets"]
        ],
    }
    manifest_path = target / common.PRETRAIN_MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pins["manifest_sha256"] = common.sha256_file(manifest_path)
    pins["ddsp_svc_commit"] = "f" * 40
    pins["vm_materialized"] = again["vm_materialized"]
    pins["base_state_dict_sha256"] = asset["state_dict_sha256"]

    checkout = tmp_path / "checkout"
    info = common.restore_pretrain_layout(
        target, checkout, expected_ddsp_svc_commit="f" * 40, expected_pins=pins
    )
    assert info["state_dict_sha256"] == asset["state_dict_sha256"]
    restored = Path(info["base_checkpoint"])
    assert common.sha256_file(restored) == vm_entry["sha256"]
    assert info["base_checkpoint_sha256"] == vm_entry["sha256"]
    restored_state = common.load_weights_only(restored)["model"]
    assert common.state_dict_digest(restored_state) == asset["state_dict_sha256"]
    # Downstream fresh-train verification must byte-check the VM container, not the host pin.
    base_pin = common.base_checkpoint_pin(pins)
    assert base_pin["sha256"] == vm_entry["sha256"]
    assert base_pin["size"] == vm_entry["size"]

    # Matching recorded bytes but corrupted tensors still fail the state-dict gate.
    torch.save({"global_step": 7, "model": dict(state, w=torch.zeros(2, 3))}, materialized)
    corrupted = {
        "sha256": common.sha256_file(materialized),
        "size": materialized.stat().st_size,
        "state_dict_sha256": asset["state_dict_sha256"],
    }
    with pytest.raises(common.ManifestError, match="state_dict"):
        common.restore_pretrain_layout(
            target,
            checkout,
            expected_ddsp_svc_commit="f" * 40,
            expected_pins={**pins, "vm_materialized": {asset["name"]: corrupted}},
        )


@pytest.mark.parametrize(
    ("index", "key", "value"),
    [
        (1, "url", "http://huggingface.co/x"),
        (1, "url", "https://evil.example/x"),
        (1, "url", f"{_HF}/x?token=1"),
        (1, "url", "https://user@huggingface.co/x"),
        (1, "sha256", "0" * 64),  # disagrees with the run-spec pin
        (1, "install_path", "pretrain/other.bin"),
        (1, "name", "../escape"),
        (1, "name", "nested/name"),
        (1, "kind", "tar"),
        (0, "model_entry", "evil.pt"),
        (2, "member", None),
        (2, "archive_sha256", "nope"),
    ],
)
def test_pretrain_download_spec_is_validated_against_pins(
    tmp_path: Path, index: int, key: str, value: Any
) -> None:
    download, pins, _server = _download_fixture(tmp_path)
    download["assets"][index][key] = value
    with pytest.raises((common.DownloadError, common.PathTraversalError)):
        common.validate_pretrain_download(download, pins=pins)


def test_pretrain_download_rejects_duplicate_names(tmp_path: Path) -> None:
    download, pins, _server = _download_fixture(tmp_path)
    download["assets"].append(dict(download["assets"][1]))
    with pytest.raises(common.DownloadError, match="duplicated"):
        common.validate_pretrain_download(download, pins=pins)


@pytest.mark.parametrize(
    ("name", "tier"),
    [
        ("NVIDIA L4", "L4"),
        ("Tesla T4", "T4"),
        ("NVIDIA A100-SXM4-40GB", "A100"),
        ("NVIDIA H100 80GB HBM3", "H100"),
        (None, "cpu"),
        ("NVIDIA RTX 6000", "NVIDIA RTX 6000"),
        ("NVIDIA L40S", "NVIDIA L40S"),
    ],
)
def test_gpu_tier(name: str | None, tier: str) -> None:
    assert common.gpu_tier(name) == tier


def test_base_checkpoint_pin_requires_exactly_one_entry() -> None:
    entry = {"role": "base_model_checkpoint", "sha256": "a" * 64, "size": 1, "install_path": "pretrain/m.pt"}
    assert common.base_checkpoint_pin({"files": [entry]})["sha256"] == "a" * 64
    for files in ([], [entry, entry], [{**entry, "sha256": "bad"}]):
        with pytest.raises(common.ManifestError):
            common.base_checkpoint_pin({"files": files})


# --- trusted download redirects --------------------------------------------------


def test_download_redirects_are_limited_to_trusted_https_hosts() -> None:
    allowed = [
        "https://huggingface.co/x",
        "https://cdn-lfs.huggingface.co/x",
        "https://foo.hf.co/x",
        "https://github.com/x",
        "https://objects.githubusercontent.com/x",
        "https://release-assets.githubusercontent.com/x",
        "https://codeload.github.com/x",
    ]
    assert all(common.is_trusted_download_redirect(url) for url in allowed)
    blocked = [
        "http://huggingface.co/x",
        "https://evil.example/x",
        "https://huggingface.co.evil.example/x",
        "https://user:pass@huggingface.co/x",
        "https://huggingface.co:8443/x",
        None,
    ]
    assert not any(common.is_trusted_download_redirect(url) for url in blocked)


def test_redirect_handler_refuses_untrusted_targets() -> None:
    import urllib.request

    handler = common._TrustedRedirectHandler()
    request = urllib.request.Request("https://huggingface.co/x")
    with pytest.raises(common.DownloadError, match="untrusted"):
        handler.redirect_request(request, None, 302, "Found", {}, "https://evil.example/x")
    followed = handler.redirect_request(request, None, 302, "Found", {}, "https://cdn-lfs.huggingface.co/x")
    assert followed is not None and followed.full_url == "https://cdn-lfs.huggingface.co/x"


# --- pre-allocation staging-sidecar validation ----------------------------------


def _staging_sidecar(
    tmp_path: Path, *, commit: str = "f" * 40
) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    pretrain = tmp_path / "pretrain"
    pretrain.mkdir()
    payload = b"weights"
    (pretrain / "probe__model_0.pt").write_bytes(payload)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "ddsp_svc": {"commit": commit},
        "base_model": "probe",
        "files": [
            {
                "name": "probe__model_0.pt",
                "install_path": "pretrain/probe/model_0.pt",
                "role": "base_model_checkpoint",
                "sha256": _sha(payload),
                "size": len(payload),
            }
        ],
    }
    path = pretrain / common.PRETRAIN_MANIFEST_NAME
    path.write_text(json.dumps(manifest), encoding="utf-8")
    pins = {
        "schema_version": 1,
        "manifest_sha256": common.sha256_file(path),
        "ddsp_svc_commit": commit,
        "base_model": "probe",
        "files": [
            {
                "install_path": "pretrain/probe/model_0.pt",
                "sha256": _sha(payload),
                "size": len(payload),
                "role": "base_model_checkpoint",
            }
        ],
    }
    return pretrain, path, pins, manifest


def test_staging_sidecar_is_validated_against_the_pins(tmp_path: Path) -> None:
    pretrain, path, pins, _manifest = _staging_sidecar(tmp_path)
    for target in (pretrain, path):
        validated = common.validate_pretrain_staging_manifest(
            target, expected_pins=pins, expected_ddsp_svc_commit="f" * 40
        )
        assert validated["base_model"] == "probe"


def test_staging_sidecar_mismatches_fail_closed(tmp_path: Path) -> None:
    pretrain, path, pins, manifest = _staging_sidecar(tmp_path)
    manifest["files"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    # Entry-vs-pin mismatch with a freshly pinned manifest hash.
    with pytest.raises(common.ManifestError, match="differs from pins"):
        common.validate_pretrain_staging_manifest(
            pretrain, expected_pins={**pins, "manifest_sha256": common.sha256_file(path)}
        )
    # Tampered manifest bytes no longer match the original manifest pin.
    with pytest.raises(common.ManifestError, match="differs from its pin"):
        common.validate_pretrain_staging_manifest(pretrain, expected_pins=pins)
    manifest["files"][0]["sha256"] = pins["files"][0]["sha256"]
    manifest["tampered"] = True  # same entries, different manifest bytes -> hash pin mismatch
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(common.ManifestError, match="differs from its pin"):
        common.validate_pretrain_staging_manifest(pretrain, expected_pins=pins)
    with pytest.raises(common.ManifestError, match="different DDSP-SVC commit"):
        common.validate_pretrain_staging_manifest(
            pretrain,
            expected_pins={**pins, "manifest_sha256": common.sha256_file(path)},
            expected_ddsp_svc_commit="a" * 40,
        )


def test_staging_sidecar_requires_a_base_checkpoint(tmp_path: Path) -> None:
    pretrain, path, pins, manifest = _staging_sidecar(tmp_path)
    manifest["files"][0]["role"] = "plain_asset"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    pins["manifest_sha256"] = common.sha256_file(path)
    with pytest.raises(common.ManifestError, match="base_model_checkpoint"):
        common.validate_pretrain_staging_manifest(pretrain, expected_pins=pins)


def test_staging_sidecar_rejects_nested_or_symlinked_manifests(tmp_path: Path) -> None:
    pretrain, path, pins, manifest = _staging_sidecar(tmp_path)
    manifest["files"][0]["name"] = "nested/probe__model_0.pt"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    pins["manifest_sha256"] = common.sha256_file(path)
    with pytest.raises(common.ManifestError, match="nested"):
        common.validate_pretrain_staging_manifest(pretrain, expected_pins=pins)
    link = tmp_path / "link__pretrain_assets_manifest.json"
    link.symlink_to(path)
    with pytest.raises(common.ManifestError, match="symlink"):
        common.validate_pretrain_staging_manifest(link, expected_pins=pins)
