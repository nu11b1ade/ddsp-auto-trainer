"""Clean-process execution of generated Kaggle entry notebooks.

These tests render the real single-cell bundle and execute its cell source with a
fresh Python interpreter. A valid spec must clear the shared fingerprint/pins
validation and fail only at the deliberately empty pretrain input; the historical
startup crashes (40-char fingerprint check, missing entry modules/imports) must not
reappear.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ddsp_auto_trainer.remote import builder, common

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX subprocess test")


def _notebook_cell_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    assert notebook["metadata"]["kernelspec"] == {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    assert len(notebook["cells"]) == 1
    cell = notebook["cells"][0]
    assert cell["cell_type"] == "code"
    assert cell["id"] == "ddsp-runner-cell"
    assert cell["execution_count"] is None
    assert cell["metadata"] == {}
    assert cell["outputs"] == []
    return "".join(cell["source"])


def _fake_checkout(tmp_path: Path) -> tuple[Path, str]:
    checkout = tmp_path / "work" / "DDSP-SVC"
    checkout.mkdir(parents=True)
    for argv in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "config", "user.name", "test"],
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "fake pinned checkout",
        ],
    ):
        subprocess.run(argv, cwd=checkout, check=True, capture_output=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=checkout, check=True, capture_output=True, text=True
    ).stdout.strip()
    return checkout, commit


def _spec(tmp_path: Path, mode: str) -> dict[str, Any]:
    _checkout, commit = _fake_checkout(tmp_path)
    pretrain = tmp_path / "inputs" / "pretrain"
    pretrain.mkdir(parents=True)
    data = tmp_path / "inputs" / "data"
    data.mkdir(parents=True)
    features = tmp_path / "inputs" / "features"
    features.mkdir(parents=True)
    checkpoint = tmp_path / "inputs" / "checkpoint"
    checkpoint.mkdir(parents=True)
    pins = {
        "schema_version": 1,
        "manifest_sha256": "d" * 64,
        "ddsp_svc_commit": commit,
        "base_model": "probe",
        "files": [
            {
                "install_path": "pretrain/probe/model_0.pt",
                "sha256": "e" * 64,
                "size": 3,
                "role": "base_model_checkpoint",
            }
        ],
    }
    spec: dict[str, Any] = {
        "schema_version": 1,
        "mode": mode,
        "project": "probe",
        "config_fingerprint": "a" * 64,
        "seeds": {"preprocess": 1, "train": 2, "infer": 3, "smoke": 4},
        "ddsp_svc": {
            "repo_url": "https://github.com/yxlllc/DDSP-SVC.git",
            "branch": "6.3",
            "commit": commit,
        },
        "paths": {
            "work_dir": str(tmp_path / "work"),
            "output_dir": str(tmp_path / "out"),
        },
        "data": {
            "sampling_rate": 44100,
            "block_size": 512,
            "duration": 2.0,
            "extensions": ["wav"],
        },
        "model": {
            "win_length": 2048,
            "n_spk": 1,
            "use_norm": True,
            "use_attention": False,
            "use_pitch_aug": True,
            "n_aux_layers": 6,
            "n_aux_chans": 512,
            "n_layers": 6,
            "n_chans": 1024,
            "t_start": 0.0,
        },
        "train": {
            "batch_size": 1,
            "max_steps": 1,
            "interval_val": 1,
            "interval_log": 1,
            "milestones": [1],
            "lr": 0.001,
            "decay_step": 1,
            "gamma": 0.9,
            "lambda_ddsp": 1.0,
            "infer_step": 1,
            "infer_method": "euler",
            "amp_dtype": "fp32",
        },
        "pretrain_paths": {
            "encoder_ckpt": "pretrain/contentvec/pytorch_model.bin",
            "vocoder_type": "nsf-hifigan",
            "vocoder_ckpt": "pretrain/nsf_hifigan/model",
        },
        "pretrain_pins": pins,
        "preprocess": {"workers": 1, "device": "cpu"},
        "infer": {"device": "cpu", "infer_step": 1, "method": "euler", "key_shift": 0},
        "inputs": {"pretrain": {"path": str(pretrain), "version": 1}},
    }
    if mode in {"preprocess", "train"}:
        spec["inputs"]["data"] = {
            "path": str(data),
            "version": 1,
            "archive_sha256": "b" * 64,
            "manifest_sha256": "c" * 64,
        }
    if mode == "train":
        spec["inputs"]["features"] = {
            "path": str(features),
            "version": 1,
            "archive_sha256": "b" * 64,
            "manifest_sha256": "c" * 64,
        }
    if mode == "infer":
        spec["inputs"]["checkpoint"] = {
            "path": str(checkpoint),
            "version": 1,
            "files": {"model_0.pt": "f" * 64},
        }
        spec["inputs"]["data"] = {
            "path": str(data),
            "version": 1,
            "archive_sha256": "b" * 64,
            "manifest_sha256": "c" * 64,
        }
    return spec


@pytest.mark.parametrize("mode", ["preprocess", "train", "infer", "smoke"])
def test_generated_entry_executes_in_a_clean_process(tmp_path: Path, mode: str) -> None:
    spec = _spec(tmp_path, mode)
    bundle = tmp_path / "bundle"
    builder.build_kernel_bundle(bundle, spec=spec, kernel_ref=f"alice/probe-{mode}")
    entry = bundle / builder.BUNDLE_FILENAME
    script = _notebook_cell_source(entry)
    assert "config_fingerprint" in script and "a" * 64 in script
    assert "REQUIREMENTS_LOCK =" in script
    assert "DDSP_SKIP_DEP_BOOTSTRAP" in script
    env = {
        **os.environ,
        "DDSP_SKIP_DEP_BOOTSTRAP": "1",
        "PYTHONHASHSEED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import json,sys;"
                "nb=json.load(open(sys.argv[1],encoding='utf-8'));"
                "src=''.join(nb['cells'][0]['source']);"
                "ns={'__name__':'__main__','__file__':sys.argv[1]};"
                "exec(compile(src,sys.argv[1],'exec'),ns)"
            ),
            str(entry),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 1
    # It must get past the shared startup guards and reach mounted-input discovery.
    assert "input file 'pretrain_assets_manifest.json' not found" in output
    assert "config_fingerprint" not in output
    assert "must be a 40-character" not in output
    assert "ModuleNotFoundError" not in output
    assert "Traceback" in output  # the failure is a real runner failure, not silent exit


def test_remote_validator_rejects_40_char_config_fingerprint() -> None:
    from ddsp_auto_trainer.remote import common

    spec = {
        "schema_version": 1,
        "mode": "smoke",
        "project": "probe",
        "config_fingerprint": "a" * 40,
        "seeds": {"smoke": 1},
        "ddsp_svc": {"commit": "f" * 40},
        "pretrain_pins": {
            "schema_version": 1,
            "manifest_sha256": "d" * 64,
            "ddsp_svc_commit": "f" * 40,
            "files": [
                {
                    "install_path": "pretrain/probe/model_0.pt",
                    "sha256": "e" * 64,
                    "size": 1,
                    "role": "base_model_checkpoint",
                }
            ],
        },
    }
    with pytest.raises(common.RemoteSpecError, match="64-character sha256"):
        common.validate_run_spec(spec, expected_mode="smoke")


def test_mounted_manifest_must_match_embedded_pins(tmp_path: Path) -> None:
    """A tampered mounted pretrain manifest is rejected even with valid file hashes."""
    from ddsp_auto_trainer.remote import common

    pretrain_dir = tmp_path / "pretrain"
    pretrain_dir.mkdir()
    payload = b"weights"
    (pretrain_dir / "probe__model_0.pt").write_bytes(payload)
    manifest = {
        "schema_version": 1,
        "ddsp_svc": {"commit": "f" * 40},
        "base_model": "probe",
        "files": [
            {
                "name": "probe__model_0.pt",
                "install_path": "pretrain/probe/model_0.pt",
                "role": "base_model_checkpoint",
                "sha256": "0" * 64,
                "size": len(payload),
            }
        ],
    }
    manifest_path = pretrain_dir / common.PRETRAIN_MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pins = {
        "schema_version": 1,
        "manifest_sha256": common.sha256_file(manifest_path),
        "ddsp_svc_commit": "f" * 40,
        "base_model": "probe",
        "files": [
            {
                "install_path": "pretrain/probe/model_0.pt",
                "sha256": common.sha256_file(pretrain_dir / "probe__model_0.pt"),
                "size": len(payload),
                "role": "base_model_checkpoint",
            }
        ],
    }
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    with pytest.raises(common.ManifestError, match="differs from pins"):
        common.restore_pretrain_layout(
            pretrain_dir,
            checkout,
            expected_ddsp_svc_commit="f" * 40,
            expected_pins=pins,
        )
    # Repairing the manifest hash makes the same tree install into the non-code pretrain/ tree.
    manifest["files"][0]["sha256"] = pins["files"][0]["sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    pins["manifest_sha256"] = common.sha256_file(manifest_path)
    result = common.restore_pretrain_layout(
        pretrain_dir,
        checkout,
        expected_ddsp_svc_commit="f" * 40,
        expected_pins=pins,
    )
    assert Path(result["base_checkpoint"]) == checkout / "pretrain/probe/model_0.pt"


def test_pins_reject_code_tree_destinations(tmp_path: Path) -> None:
    from ddsp_auto_trainer.remote import common

    with pytest.raises(common.ManifestError):
        common._validate_pretrain_destination("reflow/config.py")
    with pytest.raises(common.ManifestError):
        common._validate_pretrain_destination("pretrain/evil.py")


# --- Colab entry (colab-cli 0.8.0 exits 0 even when the remote Python raises) ---------------

_SECRET = "hf_" + "A" * 24
_NONCE = "0123456789abcdef0123456789abcdef"

_STUB_RUNNER = '''
"""Stub preprocess runner used by the colab_entry.py clean-process tests."""

import os
import sys


def main(spec):
    from ddsp_auto_trainer.remote import common

    output_dir = str(spec["paths"]["output_dir"])
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "result.txt"), "w", encoding="utf-8") as stream:
        stream.write(
            "stub result "
            + os.environ.get("DDSP_BOOTSTRAP_ELAPSED_SECONDS", "missing")
        )
    with open(os.path.join(output_dir, "process_start.txt"), "w", encoding="utf-8") as stream:
        stream.write(os.environ.get("DDSP_PROCESS_START_MONOTONIC", "missing"))
    if os.environ.get("STUB_WRITE_MANIFEST") == "1":
        common.write_run_manifest(
            output_dir,
            kind="preprocess",
            kernel_ref="probe",
            kernel_version=None,
            global_step=None,
        )
    if os.environ.get("STUB_FAIL") == "1":
        raise RuntimeError("stub runner exploded with token " + os.environ["STUB_SECRET"])
    if os.environ.get("STUB_DROP_SECURITY_MODULE") == "1":
        # Mirrors import_official_ddsp_svc purging sys.modules before returning.
        del sys.modules["ddsp_auto_trainer.security"]
    return {"stub": True}
'''

_STUB_DRIVER = """
import sys

entry_path, stub_path = sys.argv[1], sys.argv[2]
with open(entry_path, encoding="utf-8") as stream:
    entry_source = stream.read()
namespace = {"__name__": "colab_entry_under_test", "__file__": entry_path}
exec(compile(entry_source, entry_path, "exec"), namespace)
with open(stub_path, encoding="utf-8") as stream:
    stub_source = stream.read()
namespace["MODULE_SOURCES"]["ddsp_auto_trainer.remote.preprocess_runner"] = stub_source
result = namespace["main"]()
print("entry-exit-code", result["exit_code"])
"""


def _colab_env(**overrides: str) -> dict[str, str]:
    env = {
        **os.environ,
        "DDSP_SKIP_DEP_BOOTSTRAP": "1",
        "DDSP_EXEC_NONCE": _NONCE,
        "PYTHONHASHSEED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "STUB_SECRET": _SECRET,
    }
    env.update(overrides)
    return env


def _receipt(tmp_path: Path) -> dict[str, Any]:
    path = tmp_path / "out" / builder.COLAB_RESULT_NAME
    return json.loads(path.read_text(encoding="utf-8"))


def _write_stub_entry(tmp_path: Path) -> tuple[Path, Path]:
    stub = tmp_path / "colab_stub_runner.py"
    stub.write_text(_STUB_RUNNER, encoding="utf-8")
    driver = tmp_path / "colab_stub_driver.py"
    driver.write_text(_STUB_DRIVER, encoding="utf-8")
    return driver, stub


def test_generated_colab_entry_reports_failure_with_nonce_and_redaction(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    bundle = tmp_path / "bundle"
    built = builder.build_colab_bundle(bundle, spec=spec)
    entry = bundle / builder.COLAB_ENTRY_FILENAME
    assert entry.is_file()
    assert built["code_file"] == builder.COLAB_ENTRY_FILENAME
    assert built["code_sha256"] == hashlib.sha256(entry.read_bytes()).hexdigest()
    output = str(spec["paths"]["output_dir"]).rstrip("/")
    assert built["result_remote_path"] == output + "/" + builder.COLAB_RESULT_NAME
    # Stale success artefacts from an earlier exec on this VM must never survive a rerun.
    out = Path(spec["paths"]["output_dir"])
    out.mkdir()
    (out / builder.COLAB_RESULT_NAME).write_text(
        json.dumps({"schema_version": 1, "ok": True, "nonce": "stale"}), encoding="utf-8"
    )
    (out / "run_manifest.json").write_text("{}\n", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-I", str(entry)],
        cwd=tmp_path,
        env=_colab_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    receipt = _receipt(tmp_path)
    assert receipt["schema_version"] == 1
    assert receipt["nonce"] == _NONCE
    assert receipt["mode"] == "preprocess"
    assert receipt["ok"] is False
    assert receipt["exit_code"] == 1
    assert receipt["run_manifest_sha256"] is None
    assert "pretrain_assets_manifest.json" in receipt["error"]
    assert receipt["traceback_tail"]
    # The stale manifest was removed by the entry and never replaced by this failed run.
    assert not (out / "run_manifest.json").exists()


@pytest.mark.parametrize(("write_manifest", "ok"), [("1", True), ("0", False)])
def test_colab_entry_ok_requires_clean_run_and_run_manifest(
    tmp_path: Path, write_manifest: str, ok: bool
) -> None:
    spec = _spec(tmp_path, "preprocess")
    bundle = tmp_path / "bundle"
    builder.build_colab_bundle(bundle, spec=spec)
    driver, stub = _write_stub_entry(tmp_path)
    completed = subprocess.run(
        [sys.executable, "-I", str(driver), str(bundle / builder.COLAB_ENTRY_FILENAME), str(stub)],
        cwd=tmp_path,
        env=_colab_env(STUB_WRITE_MANIFEST=write_manifest),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    receipt = _receipt(tmp_path)
    assert receipt["nonce"] == _NONCE
    assert receipt["ok"] is ok
    if ok:
        manifest = tmp_path / "out" / "run_manifest.json"
        assert receipt["exit_code"] == 0
        assert receipt["run_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
        assert receipt["error"] is None
        assert receipt["traceback_tail"] is None
    else:
        assert receipt["exit_code"] == 1
        assert receipt["run_manifest_sha256"] is None
        assert "run_manifest.json" in receipt["error"]


def test_colab_entry_exports_bootstrap_elapsed_before_the_runner(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    bundle = tmp_path / "bundle"
    builder.build_colab_bundle(bundle, spec=spec)
    driver, stub = _write_stub_entry(tmp_path)
    completed = subprocess.run(
        [sys.executable, "-I", str(driver), str(bundle / builder.COLAB_ENTRY_FILENAME), str(stub)],
        cwd=tmp_path,
        env=_colab_env(STUB_WRITE_MANIFEST="1"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    text = (tmp_path / "out" / "result.txt").read_text(encoding="utf-8")
    assert text.startswith("stub result ")
    elapsed = float(text.removeprefix("stub result "))
    assert 0.0 <= elapsed < 300.0
    # train_runner anchors its absolute wall deadline to this process-start clock, which
    # must exist before any dependency/pretrain bootstrap work.
    process_start = (tmp_path / "out" / "process_start.txt").read_text(encoding="utf-8")
    assert float(process_start) > 0.0


def test_colab_entry_redacts_runner_error_and_keeps_receipt(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    bundle = tmp_path / "bundle"
    builder.build_colab_bundle(bundle, spec=spec)
    driver, stub = _write_stub_entry(tmp_path)
    completed = subprocess.run(
        [sys.executable, "-I", str(driver), str(bundle / builder.COLAB_ENTRY_FILENAME), str(stub)],
        cwd=tmp_path,
        env=_colab_env(STUB_FAIL="1"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    receipt = _receipt(tmp_path)
    assert receipt["nonce"] == _NONCE
    assert receipt["ok"] is False
    assert receipt["exit_code"] == 1
    assert "stub runner exploded" in receipt["error"]
    assert "***REDACTED***" in receipt["error"]
    assert "***REDACTED***" in receipt["traceback_tail"]
    assert _SECRET not in json.dumps(receipt)
    assert _SECRET not in completed.stdout + completed.stderr


def test_colab_entry_redacts_after_the_runner_purges_the_security_module(tmp_path: Path) -> None:
    """A runner that cleans sys.modules (import_official_ddsp_svc) must not break _redact()."""
    spec = _spec(tmp_path, "preprocess")
    bundle = tmp_path / "bundle"
    builder.build_colab_bundle(bundle, spec=spec)
    driver, stub = _write_stub_entry(tmp_path)
    completed = subprocess.run(
        [sys.executable, "-I", str(driver), str(bundle / builder.COLAB_ENTRY_FILENAME), str(stub)],
        cwd=tmp_path,
        env=_colab_env(STUB_WRITE_MANIFEST="1", STUB_DROP_SECURITY_MODULE="1"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    receipt = _receipt(tmp_path)
    assert receipt["ok"] is True
    assert receipt["exit_code"] == 0
    assert "[ddsp-colab] summary:" in completed.stdout
    assert "ModuleNotFoundError" not in completed.stdout + completed.stderr


def test_colab_entry_without_nonce_records_empty_nonce(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    bundle = tmp_path / "bundle"
    builder.build_colab_bundle(bundle, spec=spec)
    driver, stub = _write_stub_entry(tmp_path)
    env = _colab_env(STUB_WRITE_MANIFEST="1")
    env.pop("DDSP_EXEC_NONCE")
    completed = subprocess.run(
        [sys.executable, "-I", str(driver), str(bundle / builder.COLAB_ENTRY_FILENAME), str(stub)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    receipt = _receipt(tmp_path)
    assert receipt["nonce"] == ""
    assert receipt["ok"] is True


def _download_spec(spec: dict[str, Any], payload: bytes = b"abc") -> dict[str, Any]:
    digest = hashlib.sha256(payload).hexdigest()
    pin = spec["pretrain_pins"]["files"][0]
    pin["sha256"] = digest
    pin["size"] = len(payload)
    return {
        "schema_version": 1,
        "target_dir": spec["inputs"]["pretrain"]["path"],
        "assets": [
            {
                "name": "probe__model_0.pt",
                "kind": "file",
                "url": ("https://huggingface.co/SVCFusion/DDSP6.3-Pretrain/resolve/main/probe__model_0.pt"),
                "sha256": digest,
                "size": len(payload),
                "install_path": "pretrain/probe/model_0.pt",
            }
        ],
    }


def _write_pretrain_sidecar(spec: dict[str, Any], payload: bytes = b"abc") -> Path:
    """Write the flat staging sidecar and pin its SHA-256 into the spec, like staging does."""
    pretrain = Path(spec["inputs"]["pretrain"]["path"])
    pretrain.mkdir(parents=True, exist_ok=True)
    pin = spec["pretrain_pins"]["files"][0]
    manifest = {
        "schema_version": 1,
        "ddsp_svc": {"commit": spec["ddsp_svc"]["commit"]},
        "base_model": "probe",
        "files": [
            {
                "name": "probe__model_0.pt",
                "install_path": pin["install_path"],
                "role": "base_model_checkpoint",
                "sha256": pin["sha256"],
                "size": pin["size"],
            }
        ],
    }
    path = pretrain / common.PRETRAIN_MANIFEST_NAME
    path.write_text(json.dumps(manifest), encoding="utf-8")
    spec["pretrain_pins"]["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def test_colab_bundle_embeds_validated_pretrain_download(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    download = _download_spec(spec)
    sidecar = _write_pretrain_sidecar(spec)
    bundle = tmp_path / "bundle"
    built = builder.build_colab_bundle(
        bundle, spec=spec, pretrain_download_spec=download, pretrain_manifest_path=sidecar
    )
    assert built["pretrain_download"] is True
    entry = (bundle / builder.COLAB_ENTRY_FILENAME).read_text(encoding="utf-8")
    assert builder.COLAB_PRETRAIN_DOWNLOAD_KEY in entry
    assert "probe__model_0.pt" in entry
    assert download["assets"][0]["sha256"] in entry


def test_colab_bundle_requires_the_local_pretrain_sidecar_before_allocation(
    tmp_path: Path,
) -> None:
    spec = _spec(tmp_path, "preprocess")
    download = _download_spec(spec)
    with pytest.raises(builder.BundleError, match="pretrain_manifest_path"):
        builder.build_colab_bundle(tmp_path / "bundle", spec=spec, pretrain_download_spec=download)
    assert not (tmp_path / "bundle" / builder.COLAB_ENTRY_FILENAME).exists()


def test_colab_bundle_rejects_a_sidecar_that_does_not_match_the_pins(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    download = _download_spec(spec)
    sidecar = _write_pretrain_sidecar(spec)
    spec["pretrain_pins"]["manifest_sha256"] = "0" * 64  # sidecar no longer matches its pin
    with pytest.raises(builder.BundleError, match="pretrain staging manifest"):
        builder.build_colab_bundle(
            tmp_path / "bundle",
            spec=spec,
            pretrain_download_spec=download,
            pretrain_manifest_path=sidecar,
        )


def test_colab_entry_materializes_pretrain_download_before_runner(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    payload = b"abc"
    download = _download_spec(spec, payload)
    sidecar = _write_pretrain_sidecar(spec, payload)
    pretrain = Path(spec["inputs"]["pretrain"]["path"])
    (pretrain / "probe__model_0.pt").write_bytes(payload)  # pre-seeded and pinned: no network
    bundle = tmp_path / "bundle"
    builder.build_colab_bundle(
        bundle, spec=spec, pretrain_download_spec=download, pretrain_manifest_path=sidecar
    )
    completed = subprocess.run(
        [sys.executable, "-I", str(bundle / builder.COLAB_ENTRY_FILENAME)],
        cwd=tmp_path,
        env=_colab_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 1, output
    assert '"probe__model_0.pt": "present"' in output
    receipt = _receipt(tmp_path)
    assert receipt["ok"] is False
    assert receipt["nonce"] == _NONCE
    # The materialized, pinned pretrain tree got the runner past pretrain restore; it then
    # failed on the deliberately absent data staging manifest.
    assert "dataset_manifest.json" in receipt["error"]


@pytest.mark.parametrize("case", ["sha_mismatch", "bad_host", "target_mismatch", "nested_name"])
def test_colab_bundle_rejects_inconsistent_download_specs(tmp_path: Path, case: str) -> None:
    spec = _spec(tmp_path, "preprocess")
    download = _download_spec(spec)
    if case == "sha_mismatch":
        download["assets"][0]["sha256"] = "0" * 64
    elif case == "bad_host":
        download["assets"][0]["url"] = "https://evil.example/probe__model_0.pt"
    elif case == "target_mismatch":
        download["target_dir"] = str(tmp_path / "elsewhere")
    else:
        download["assets"][0]["name"] = "nested/probe__model_0.pt"
    bundle = tmp_path / "bundle"
    with pytest.raises(builder.BundleError):
        builder.build_colab_bundle(bundle, spec=spec, pretrain_download_spec=download)
    assert not (bundle / builder.COLAB_ENTRY_FILENAME).exists()


def test_colab_bundle_refuses_non_empty_directory(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "leftover.txt").write_text("x", encoding="utf-8")
    with pytest.raises(builder.BundleError, match="not empty"):
        builder.build_colab_bundle(bundle, spec=spec)
    assert not (bundle / builder.COLAB_ENTRY_FILENAME).exists()


def test_path_only_colab_specs_are_accepted_while_kaggle_stays_strict(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    for entry in spec["inputs"].values():
        entry.pop("version", None)
    spec["inputs"]["data"].pop("archive_sha256", None)
    spec["inputs"]["data"].pop("manifest_sha256", None)
    spec["backend"] = "colab"
    builder.validate_run_spec(spec)  # path-only Colab inputs are valid
    built = builder.build_colab_bundle(tmp_path / "bundle", spec=spec)
    assert built["mode"] == "preprocess"
    kaggle = dict(spec)
    kaggle.pop("backend")
    with pytest.raises(builder.BundleError):
        builder.validate_run_spec(kaggle)  # Kaggle still requires version + pinned hashes
    with pytest.raises(builder.BundleError, match="backend: colab"):
        builder.build_colab_bundle(tmp_path / "other", spec={**spec, "backend": "kaggle"})


def test_colab_bundle_stamps_backend_and_compiles_in_a_single_pass(tmp_path: Path) -> None:
    spec = _spec(tmp_path, "preprocess")
    spec["project"] = "@@SOURCES@@"  # placeholder-shaped value must survive rendering intact
    bundle = tmp_path / "bundle"
    builder.build_colab_bundle(bundle, spec=spec)
    entry = (bundle / builder.COLAB_ENTRY_FILENAME).read_text(encoding="utf-8")
    tree = ast.parse(entry)
    assignments = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "SPEC"
    ]
    assert len(assignments) == 1
    call = assignments[0].value
    assert isinstance(call, ast.Call) and isinstance(call.args[0], ast.Constant)
    embedded = json.loads(call.args[0].value)
    assert embedded["backend"] == "colab"
    assert embedded["project"] == "@@SOURCES@@"
