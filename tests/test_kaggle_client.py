"""Unit tests for the fail-closed Kaggle CLI wrapper (private-only policy end to end)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from conftest import fake_token
from ddsp_auto_trainer import kaggle_client as kc
from ddsp_auto_trainer.security import PrivacyPolicyError

BUNDLE_KERNEL = "alice/proj-train"
DATA_DATASET = "alice/proj-data"
PRETRAIN_DATASET = "alice/proj-pretrain"


class ScriptedRunner:
    """FIFO script of expected Kaggle CLI invocations."""

    def __init__(self) -> None:
        self._script: list[tuple[tuple[str, ...], Any]] = []
        self.calls: list[list[str]] = []
        self.envs: list[dict[str, str] | None] = []
        self.timeouts: list[float] = []

    def expect(self, needles: tuple[str, ...], result: Any) -> ScriptedRunner:
        self._script.append((tuple(needles), result))
        return self

    def __call__(self, argv: Any, timeout: float, env: Any) -> tuple[int, str, str]:
        argv = list(argv)
        self.calls.append(argv)
        self.envs.append(dict(env) if env is not None else None)
        self.timeouts.append(timeout)
        for index, (needles, result) in enumerate(self._script):
            if all(needle in argv for needle in needles):
                del self._script[index]
                if callable(result):
                    return result(argv)
                return result
        raise AssertionError(f"unexpected Kaggle CLI invocation: {argv}")

    def commands(self) -> list[str]:
        return [" ".join(call) for call in self.calls]


def _client(runner: ScriptedRunner, *, environ: dict[str, str] | None = None) -> kc.KaggleClient:
    client = kc.KaggleClient(runner=runner, environ={} if environ is None else environ, command_timeout=5)
    client._sleep = lambda _seconds: None  # type: ignore[assignment]
    return client


def _metadata_action(payload: dict[str, Any], filename: str = "dataset-metadata.json"):
    def action(argv: list[str]) -> tuple[int, str, str]:
        target = Path(argv[argv.index("-p") + 1])
        target.mkdir(parents=True, exist_ok=True)
        (target / filename).write_text(json.dumps(payload), encoding="utf-8")
        return 0, "ok", ""

    return action


def _dataset_meta(is_private: Any = True, *, dataset_id: str = DATA_DATASET) -> dict[str, Any]:
    owner, _, slug = dataset_id.partition("/")
    return {
        "id": dataset_id,
        "isPrivate": is_private,
        "title": "demo",
        "ownerUser": owner,
        "datasetSlug": slug,
    }


def _approved_files(staging: Path, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    return {
        name: {"sha256": kc.sha256_file(staging / name), "size_bytes": (staging / name).stat().st_size}
        for name in names
    }


def _quota(remaining: str = "28.00h", total: str = "30.00h") -> tuple[int, str, str]:
    return (
        0,
        json.dumps(
            [
                {"resource": "GPU", "used": "2.00h", "remaining": remaining, "total": total},
                {"resource": "TPU", "used": "0.00h", "remaining": "20.00h", "total": "20.00h"},
            ]
        ),
        "",
    )


def _bundle(tmp_path: Path, *, metadata: dict[str, Any] | None = None, code: str = "print('ok')\n") -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir(parents=True)
    (bundle / "kernel_entry.py").write_text(code, encoding="utf-8")
    meta = {
        "id": BUNDLE_KERNEL,
        "title": "proj-train",
        "code_file": "kernel_entry.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [DATA_DATASET, PRETRAIN_DATASET],
        "kernel_sources": [],
    }
    if metadata is not None:
        meta.update(metadata)
    (bundle / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return bundle


def _push(client: kc.KaggleClient, bundle: Path, **kwargs: Any) -> kc.PushResult:
    """Push with the digests approved when the bundle was built (the real CLI contract)."""
    return client.push_kernel(
        bundle,
        kc.parse_kernel_ref(BUNDLE_KERNEL),
        expected_code_sha256=kc.sha256_file(bundle / "kernel_entry.py"),
        expected_metadata_sha256=kc.sha256_file(bundle / "kernel-metadata.json"),
        **kwargs,
    )


def test_public_flags_are_rejected_before_invocation() -> None:
    runner = ScriptedRunner()
    client = _client(runner)
    for argv in (["datasets", "create", "-u"], ["datasets", "version", "--public"], ["-qu"]):
        with pytest.raises(PrivacyPolicyError):
            client._run(argv)
    assert runner.calls == [], "the runner must never be reached with public flags"


def test_authenticated_owner_and_owner_check() -> None:
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: Alice\n- auth_method: api_key\n", ""))
    client = _client(runner)
    assert client.authenticated_owner() == "Alice"
    client.ensure_owner("alice")
    with pytest.raises(kc.KagglePrivacyError, match="not the authenticated user"):
        client.ensure_owner("bob")


def test_authenticated_owner_rejects_missing_or_invalid_config() -> None:
    for output in ("", "- username: None\n", "- username: bad name!\n"):
        runner = ScriptedRunner()
        runner.expect(("config", "view"), (0, output, ""))
        with pytest.raises(kc.KaggleAuthError):
            _client(runner).authenticated_owner()


def test_cli_failures_are_raised_and_redacted() -> None:
    token = fake_token("kaggle_legacy")
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (1, "", f"error: bad key {token}"))
    client = _client(runner, environ={"KAGGLE_KEY": token})
    with pytest.raises(kc.KaggleCliError) as excinfo:
        client._run(["config", "view"])
    assert token not in str(excinfo.value)
    assert "***REDACTED***" in str(excinfo.value)


def test_success_output_is_redacted() -> None:
    token = fake_token("kaggle_legacy")
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, f"- username: alice\n- key: {token}\n", ""))
    client = _client(runner, environ={"KAGGLE_KEY": token})
    result = client._run(["config", "view"])
    assert token not in result.stdout
    assert "alice" in result.stdout


def test_dataset_status_parses_json_and_rejects_bad_payloads() -> None:
    runner = ScriptedRunner()
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "READY", "current_version_number": 4}), ""),
    )
    info = _client(runner).dataset_status(kc.parse_dataset_ref(DATA_DATASET))
    assert info.status == "ready" and info.version == 4

    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), (0, json.dumps({"status": "ready"}), ""))
    assert _client(runner).dataset_status(kc.parse_dataset_ref(DATA_DATASET)).version is None

    for payload in (
        {},
        {"status": "ready", "current_version_number": 0},
        {"status": "ready", "current_version_number": True},
    ):
        runner = ScriptedRunner()
        runner.expect(("datasets", "status", DATA_DATASET), (0, json.dumps(payload), ""))
        with pytest.raises((kc.KaggleCliError, kc.KaggleUploadError)):
            _client(runner).dataset_status(kc.parse_dataset_ref(DATA_DATASET))


def test_dataset_metadata_and_privacy_verification(tmp_path: Path) -> None:
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    metadata = _client(runner).ensure_dataset_private(kc.parse_dataset_ref(DATA_DATASET))
    assert metadata["isPrivate"] is True


def test_dataset_privacy_verification_fails_closed() -> None:
    for value in (False, "true", 1, None):
        runner = ScriptedRunner()
        runner.expect(("config", "view"), (0, "- username: alice\n", ""))
        runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(value)))
        with pytest.raises(kc.KagglePrivacyError):
            _client(runner).ensure_dataset_private(kc.parse_dataset_ref(DATA_DATASET))


def test_dataset_privacy_verification_unwraps_info_and_checks_id() -> None:
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(
        ("datasets", "metadata", DATA_DATASET),
        _metadata_action(
            {
                "info": {
                    "id": DATA_DATASET,
                    "isPrivate": True,
                    "ownerUser": "alice",
                    "datasetSlug": "proj-data",
                }
            }
        ),
    )
    assert _client(runner).ensure_dataset_private(kc.parse_dataset_ref(DATA_DATASET))

    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(
        ("datasets", "metadata", DATA_DATASET),
        _metadata_action(_dataset_meta(True, dataset_id="alice/other")),
    )
    with pytest.raises(kc.KagglePrivacyError, match="does not match"):
        _client(runner).ensure_dataset_private(kc.parse_dataset_ref(DATA_DATASET))


def test_upload_dataset_create_flow(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(
        ("datasets", "create"), (0, "Your private Dataset is being created. Please check progress at X", "")
    )
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "ready", "current_version_number": 1}), ""),
    )
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    version = _client(runner).upload_dataset(
        kc.parse_dataset_ref(DATA_DATASET),
        staging,
        expected_files=_approved_files(staging, ["clip.wav"]),
        existing=False,
    )
    assert version == 1
    commands = runner.commands()
    assert any("datasets create" in command for command in commands)
    assert not any("--public" in command or " -u" in command for command in commands)


def test_upload_dataset_create_requires_private_confirmation(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    runner = ScriptedRunner()
    runner.expect(("datasets", "create"), (0, "Your Dataset is being created", ""))
    with pytest.raises(kc.KaggleUploadError, match="did not report success"):
        _client(runner).upload_dataset(
            kc.parse_dataset_ref(DATA_DATASET),
            staging,
            expected_files=_approved_files(staging, ["clip.wav"]),
            existing=False,
        )


def test_upload_dataset_version_flow_verifies_before_and_after(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "ready", "current_version_number": 2}), ""),
    )
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    runner.expect(
        ("datasets", "version"), (0, "Dataset version is being created. Please check progress at X", "")
    )
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "ready", "current_version_number": 3}), ""),
    )
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    version = _client(runner).upload_dataset(
        kc.parse_dataset_ref(DATA_DATASET),
        staging,
        expected_files=_approved_files(staging, ["clip.wav"]),
        existing=True,
        version_notes="r2",
    )
    assert version == 3
    version_calls = [call for call in runner.calls if call[1:3] == ["datasets", "version"]]
    assert version_calls and "-m" in version_calls[0] and "-u" not in version_calls[0]


def test_upload_dataset_version_refuses_public_remote(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "ready", "current_version_number": 2}), ""),
    )
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(False)))
    with pytest.raises(kc.KagglePrivacyError):
        _client(runner).upload_dataset(
            kc.parse_dataset_ref(DATA_DATASET),
            staging,
            expected_files=_approved_files(staging, ["clip.wav"]),
            existing=True,
        )
    assert not any(call[1:3] == ["datasets", "version"] for call in runner.calls)


def test_upload_dataset_version_refuses_foreign_owner(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": "bob/data-2", "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    with pytest.raises(kc.KagglePrivacyError):
        _client(runner).upload_dataset(
            kc.parse_dataset_ref("bob/data-2"),
            staging,
            expected_files=_approved_files(staging, ["clip.wav"]),
            existing=True,
        )


def test_validate_staged_dataset_rejects_directories_and_symlinks(tmp_path: Path) -> None:
    client = _client(ScriptedRunner())
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    (staging / "sub").mkdir()
    with pytest.raises(kc.KaggleUploadError, match="directory"):
        client._validate_staged_dataset(dataset, staging)
    (staging / "sub").rmdir()
    (staging / "sub").symlink_to(tmp_path)
    with pytest.raises(kc.KaggleUploadError, match="symlink"):
        client._validate_staged_dataset(dataset, staging)


def test_validate_staged_dataset_rejects_bad_metadata(tmp_path: Path) -> None:
    client = _client(ScriptedRunner())
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    staging = tmp_path / "staging"
    staging.mkdir()
    meta = {"title": "proj data", "id": "alice/other", "licenses": [{"name": "CC0-1.0"}]}
    (staging / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(kc.KaggleUploadError, match="does not match"):
        client._validate_staged_dataset(dataset, staging)
    meta["id"] = DATA_DATASET
    meta["licenses"] = []
    (staging / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(kc.KaggleUploadError, match="license"):
        client._validate_staged_dataset(dataset, staging)


def test_validate_staged_dataset_rejects_numeric_id_selector(tmp_path: Path) -> None:
    client = _client(ScriptedRunner())
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    staging = tmp_path / "staging"
    staging.mkdir()
    meta = {
        "title": "proj data",
        "id": DATA_DATASET,
        "id_no": 12345,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (staging / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(kc.KaggleUploadError, match="id_no"):
        client._validate_staged_dataset(dataset, staging)


def test_kernel_bundle_rejects_numeric_id_selector(tmp_path: Path) -> None:
    client = _client(ScriptedRunner())
    bundle = _bundle(tmp_path, metadata={"id_no": 42})
    with pytest.raises(kc.KaggleUploadError, match="id_no"):
        client.validate_kernel_bundle(bundle)


def test_dataset_privacy_rejects_owner_and_slug_mismatch() -> None:
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    for info in (
        {"id": DATA_DATASET, "isPrivate": True, "ownerUser": "bob", "datasetSlug": "proj-data"},
        {"id": DATA_DATASET, "isPrivate": True, "ownerUser": "alice", "datasetSlug": "other-data"},
    ):
        runner = ScriptedRunner()
        runner.expect(("config", "view"), (0, "- username: alice\n", ""))
        runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(info))
        with pytest.raises(kc.KagglePrivacyError, match="does not match"):
            _client(runner).ensure_dataset_private(dataset)


def test_confirmed_not_found_rejects_auth_and_transient_errors() -> None:
    assert kc.is_confirmed_not_found(kc.KaggleCliError("404 Not Found"))
    assert kc.is_confirmed_not_found(kc.KaggleCliError("dataset does not exist"))
    for text in (
        "401 Unauthorized",
        "403 Forbidden: dataset not found",
        "HTTP 500 not found while querying",
        "connection reset by peer",
    ):
        assert not kc.is_confirmed_not_found(kc.KaggleCliError(text))


def test_wait_dataset_ready_does_not_swallow_auth_or_transient_errors() -> None:
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    for message in ("401 Unauthorized", "connection reset by peer"):
        runner = ScriptedRunner()
        runner.expect(("datasets", "status", DATA_DATASET), (1, "", message))
        with pytest.raises(kc.KaggleCliError):
            _client(runner)._wait_dataset_ready(dataset, 1, timeout_seconds=60, poll_seconds=0)
        assert len(runner.calls) == 1


def test_snapshot_flat_upload_accepts_only_the_allowlist(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_bytes(b"aaa")
    (source / "extra.txt").write_bytes(b"extra")
    with pytest.raises(kc.KaggleUploadError, match="allowlist"):
        kc._snapshot_flat_upload(source, names=["a.txt"])
    (source / "extra.txt").unlink()
    snapshot = kc._snapshot_flat_upload(source, names=["a.txt"])
    try:
        assert snapshot.name.startswith("ddsp-upload-snapshot-")
        assert (snapshot / "a.txt").read_bytes() == b"aaa"
        assert [path.name for path in snapshot.iterdir()] == ["a.txt"]
    finally:
        import shutil

        shutil.rmtree(snapshot, ignore_errors=True)

    source_a = tmp_path / "a.wav"
    source_a.write_bytes(b"aaa")
    source_b = tmp_path / "b.txt"
    source_b.write_bytes(b"bbb")
    staging = tmp_path / "stage"
    result = kc.stage_dataset_upload(
        staging,
        dataset=kc.parse_dataset_ref(DATA_DATASET),
        title="Project data",
        license_name="CC0-1.0",
        files={"a.wav": source_a, "b.txt": source_b},
        allowed_files=["a.wav", "b.txt"],
    )
    assert (staging / "a.wav").read_bytes() == b"aaa"
    assert (staging / "b.txt").read_bytes() == b"bbb"
    metadata = json.loads((staging / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert metadata == {"title": "Project data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}
    assert "isPrivate" not in metadata and "private" not in metadata
    assert set(result["files"]) == {"a.wav", "b.txt"}


def test_stage_dataset_upload_enforces_allowlist(tmp_path: Path) -> None:
    source = tmp_path / "a.wav"
    source.write_bytes(b"aaa")
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    with pytest.raises(kc.KaggleUploadError, match="allowlist mismatch"):
        kc.stage_dataset_upload(
            tmp_path / "s1",
            dataset=dataset,
            title="Project data",
            license_name="CC0-1.0",
            files={"a.wav": source, "extra.wav": source},
            allowed_files=["a.wav"],
        )
    with pytest.raises(kc.KaggleUploadError, match="allowlist mismatch"):
        kc.stage_dataset_upload(
            tmp_path / "s2",
            dataset=dataset,
            title="Project data",
            license_name="CC0-1.0",
            files={"a.wav": source},
            allowed_files=["a.wav", "b.wav"],
        )
    with pytest.raises(kc.KaggleUploadError, match="flat"):
        kc.stage_dataset_upload(
            tmp_path / "s3",
            dataset=dataset,
            title="Project data",
            license_name="CC0-1.0",
            files={"sub/a.wav": source},
            allowed_files=["sub/a.wav"],
        )


def test_stage_dataset_upload_rejects_symlinks_and_nonempty(tmp_path: Path) -> None:
    source = tmp_path / "a.wav"
    source.write_bytes(b"aaa")
    link = tmp_path / "link.wav"
    link.symlink_to(source)
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    with pytest.raises(kc.KaggleUploadError, match="symlinked"):
        kc.stage_dataset_upload(
            tmp_path / "s1",
            dataset=dataset,
            title="Project data",
            license_name="CC0-1.0",
            files={"a.wav": link},
            allowed_files=["a.wav"],
        )
    staging = tmp_path / "nonempty"
    staging.mkdir()
    (staging / "stale.txt").write_text("x", encoding="utf-8")
    with pytest.raises(kc.KaggleUploadError, match="empty"):
        kc.stage_dataset_upload(
            staging,
            dataset=dataset,
            title="Project data",
            license_name="CC0-1.0",
            files={"a.wav": source},
            allowed_files=["a.wav"],
        )


def test_stage_dataset_upload_title_length(tmp_path: Path) -> None:
    source = tmp_path / "a.wav"
    source.write_bytes(b"aaa")
    with pytest.raises(kc.KaggleUploadError, match="title"):
        kc.stage_dataset_upload(
            tmp_path / "s",
            dataset=kc.parse_dataset_ref(DATA_DATASET),
            title="short",
            license_name="CC0-1.0",
            files={"a.wav": source},
            allowed_files=["a.wav"],
        )


def test_kernel_bundle_privacy_validation(tmp_path: Path) -> None:
    client = _client(ScriptedRunner())
    client.validate_kernel_bundle(_bundle(tmp_path / "valid"))
    for index, metadata in enumerate(
        (
            {"is_private": "true"},
            {"is_private": False},
            {"is_private": 1},
            {"is_private": True, "private": True},
            {"is_private": None},
        )
    ):
        bundle = _bundle(tmp_path / f"bad{index}", metadata=metadata)
        with pytest.raises(PrivacyPolicyError):
            client.validate_kernel_bundle(bundle)


def test_kernel_bundle_rejects_bad_code_and_types(tmp_path: Path) -> None:
    client = _client(ScriptedRunner())
    for index, (metadata, fragment) in enumerate(
        (
            ({"code_file": "../escape.py"}, "escapes|contains"),
            ({"language": "r"}, "language"),
            ({"kernel_type": "weird"}, "kernel_type"),
            ({"dataset_sources": "alice/data"}, "dataset_sources"),
        )
    ):
        bundle = _bundle(tmp_path / f"b{index}", metadata=metadata)
        with pytest.raises(Exception, match=fragment):
            client.validate_kernel_bundle(bundle)


def _push_script(
    runner: ScriptedRunner,
    *,
    version_line: str = "Kernel version 7 successfully pushed.  Please check progress at https://www.kaggle.com/code/alice/proj-train",
) -> None:
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    runner.expect(
        ("datasets", "metadata", PRETRAIN_DATASET),
        _metadata_action(_dataset_meta(True, dataset_id=PRETRAIN_DATASET)),
    )
    runner.expect(("quota",), _quota())
    runner.expect(("kernels", "push"), (0, version_line, ""))
    runner.expect(
        ("kernels", "pull"),
        _metadata_action(
            {
                "id": BUNDLE_KERNEL,
                "is_private": True,
                "dataset_sources": [DATA_DATASET, PRETRAIN_DATASET],
                "versionNumber": 7,
            },
            "kernel-metadata.json",
        ),
    )


def test_push_kernel_happy_path_checks_quota_and_verifies_privacy(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    runner = ScriptedRunner()
    _push_script(runner)
    result = _push(
        _client(runner),
        bundle,
        timeout_seconds=3600,
        accelerator="NvidiaTeslaT4",
    )
    assert result.version == 7
    assert result.url == "https://www.kaggle.com/code/alice/proj-train"
    push_calls = [call for call in runner.calls if call[1:3] == ["kernels", "push"]]
    assert push_calls
    argv = push_calls[0]
    assert argv[argv.index("--timeout") + 1] == "3600"
    assert "--accelerator" not in argv
    assert "--public" not in argv and "-u" not in argv


@pytest.mark.parametrize("accelerator", [None, "", "NvidiaTeslaT4", " NvidiaTeslaT4 "])
def test_push_kernel_omits_default_accelerator_flag(tmp_path: Path, accelerator: str | None) -> None:
    runner = ScriptedRunner()
    _push_script(runner)
    _push(
        _client(runner),
        _bundle(tmp_path),
        timeout_seconds=60,
        accelerator=accelerator,
    )
    push_argv = next(call for call in runner.calls if call[1:3] == ["kernels", "push"])
    assert "--accelerator" not in push_argv


def test_push_kernel_passes_explicit_non_default_accelerator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kc, "SUPPORTED_ACCELERATORS", (kc.DEFAULT_ACCELERATOR, "NvidiaTeslaP100"))
    runner = ScriptedRunner()
    _push_script(runner)
    _push(
        _client(runner),
        _bundle(tmp_path),
        timeout_seconds=60,
        accelerator=" NvidiaTeslaP100 ",
    )
    push_argv = next(call for call in runner.calls if call[1:3] == ["kernels", "push"])
    assert push_argv[push_argv.index("--accelerator") + 1] == "NvidiaTeslaP100"


def test_push_kernel_fails_on_invalid_sources(tmp_path: Path) -> None:
    for index, warning in enumerate(
        (
            "The following are not valid dataset sources and could not be added to the kernel: ['x/y']",
            "The following are not valid kernel sources and could not be added to the kernel: ['a/b']",
            "Kernel push error: nope",
        )
    ):
        runner = ScriptedRunner()
        _push_script(runner, version_line=f"{warning}\nKernel version 7 successfully pushed.")
        with pytest.raises(kc.KaggleUploadError):
            _push(
                _client(runner),
                _bundle(tmp_path / f"bad{index}"),
                timeout_seconds=60,
                accelerator="NvidiaTeslaT4",
            )
        assert not any(call[1:3] == ["kernels", "pull"] for call in runner.calls)


def test_push_kernel_requires_version_and_private_server_metadata(tmp_path: Path) -> None:
    runner = ScriptedRunner()
    _push_script(runner, version_line="Kernel pushed somewhere")
    with pytest.raises(kc.KaggleUploadError, match="version"):
        _push(
            _client(runner),
            _bundle(tmp_path / "a"),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )

    runner = ScriptedRunner()
    _push_script(runner)
    runner._script[-1] = (
        ("kernels", "pull"),
        _metadata_action({"id": BUNDLE_KERNEL, "is_private": False}, "kernel-metadata.json"),
    )
    with pytest.raises(PrivacyPolicyError):
        _push(
            _client(runner),
            _bundle(tmp_path / "b"),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )


def test_push_kernel_refuses_low_quota_and_bad_accelerator(tmp_path: Path) -> None:
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    runner.expect(
        ("datasets", "metadata", PRETRAIN_DATASET),
        _metadata_action(_dataset_meta(True, dataset_id=PRETRAIN_DATASET)),
    )
    runner.expect(("quota",), _quota(remaining="0.10h"))
    with pytest.raises(kc.KaggleQuotaError):
        _push(
            _client(runner),
            _bundle(tmp_path / "a"),
            timeout_seconds=3600,
            accelerator="NvidiaTeslaT4",
        )
    assert not any(call[1:3] == ["kernels", "push"] for call in runner.calls)

    with pytest.raises(kc.KaggleError, match="accelerator"):
        _push(
            _client(ScriptedRunner()),
            _bundle(tmp_path / "b"),
            timeout_seconds=60,
            accelerator="NvidiaTeslaP100",
        )


def test_push_kernel_rejects_server_version_and_source_mismatch(tmp_path: Path) -> None:
    runner = ScriptedRunner()
    _push_script(runner)
    runner._script[-1] = (
        ("kernels", "pull"),
        _metadata_action(
            {
                "id": BUNDLE_KERNEL,
                "is_private": True,
                "dataset_sources": [DATA_DATASET, PRETRAIN_DATASET],
                "versionNumber": 8,
            },
            "kernel-metadata.json",
        ),
    )
    with pytest.raises(kc.KaggleUploadError, match="version"):
        _push(
            _client(runner),
            _bundle(tmp_path / "version"),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )

    runner = ScriptedRunner()
    _push_script(runner)
    runner._script[-1] = (
        ("kernels", "pull"),
        _metadata_action(
            {
                "id": BUNDLE_KERNEL,
                "is_private": True,
                "dataset_sources": [DATA_DATASET],
                "versionNumber": 7,
            },
            "kernel-metadata.json",
        ),
    )
    with pytest.raises(kc.KaggleUploadError, match="sources"):
        _push(
            _client(runner),
            _bundle(tmp_path / "sources"),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )


def test_push_kernel_requires_exact_pinned_dataset_versions(tmp_path: Path) -> None:
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    runner.expect(
        ("datasets", "metadata", PRETRAIN_DATASET),
        _metadata_action(_dataset_meta(True, dataset_id=PRETRAIN_DATASET)),
    )
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "ready", "current_version_number": 9}), ""),
    )
    with pytest.raises(kc.KaggleUploadError, match="pinned"):
        _push(
            _client(runner),
            _bundle(tmp_path),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
            expected_dataset_versions={DATA_DATASET: 8, PRETRAIN_DATASET: 2},
        )
    assert not any(call[1:3] == ["kernels", "push"] for call in runner.calls)


def test_push_kernel_snapshot_rejects_extra_bundle_files(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    (bundle / "leak.txt").write_text("not allowlisted", encoding="utf-8")
    runner = ScriptedRunner()
    _push_script(runner)
    with pytest.raises(kc.KaggleUploadError, match="allowlist"):
        _push(
            _client(runner),
            bundle,
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )
    assert not any(call[1:3] == ["kernels", "push"] for call in runner.calls)


@pytest.mark.parametrize("accelerator", [None, "", "NvidiaTeslaT4"])
@pytest.mark.parametrize("machine_shape", ["NvidiaTeslaT4", "NvidiaTeslaP100"])
def test_push_kernel_rejects_machine_shape_for_implicit_default_before_any_cli_call(
    tmp_path: Path, accelerator: str | None, machine_shape: str
) -> None:
    bundle = _bundle(tmp_path, metadata={"machine_shape": machine_shape})
    runner = ScriptedRunner()
    with pytest.raises(kc.KaggleUploadError, match="machine_shape"):
        _push(
            _client(runner),
            bundle,
            timeout_seconds=60,
            accelerator=accelerator,
        )
    assert runner.calls == []


def test_push_kernel_rejects_mismatched_machine_shape_for_non_default_accelerator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        kc,
        "SUPPORTED_ACCELERATORS",
        (kc.DEFAULT_ACCELERATOR, "NvidiaTeslaP100", "TpuV5E8"),
    )
    bundle = _bundle(tmp_path, metadata={"machine_shape": "TpuV5E8"})
    runner = ScriptedRunner()
    with pytest.raises(kc.KaggleUploadError, match="machine_shape"):
        _push(
            _client(runner),
            bundle,
            timeout_seconds=60,
            accelerator="NvidiaTeslaP100",
        )
    assert runner.calls == []


def test_push_kernel_accepts_matching_machine_shape_for_non_default_accelerator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kc, "SUPPORTED_ACCELERATORS", (kc.DEFAULT_ACCELERATOR, "NvidiaTeslaP100"))
    runner = ScriptedRunner()
    _push_script(runner)
    result = _push(
        _client(runner),
        _bundle(tmp_path, metadata={"machine_shape": "NvidiaTeslaP100"}),
        timeout_seconds=60,
        accelerator="NvidiaTeslaP100",
    )
    assert result.version == 7
    push_argv = next(call for call in runner.calls if call[1:3] == ["kernels", "push"])
    assert push_argv[push_argv.index("--accelerator") + 1] == "NvidiaTeslaP100"


def test_push_kernel_snapshot_rejects_machine_shape_before_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def add_default_shape(snapshot: Path) -> None:
        target = snapshot / "kernel-metadata.json"
        metadata = json.loads(target.read_text(encoding="utf-8"))
        metadata["machine_shape"] = "NvidiaTeslaT4"
        target.write_text(json.dumps(metadata), encoding="utf-8")

    _tamper_snapshot(monkeypatch, add_default_shape)
    runner = ScriptedRunner()
    _push_script(runner)
    with pytest.raises(kc.KaggleUploadError, match="machine_shape"):
        _push(
            _client(runner),
            _bundle(tmp_path),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )
    assert not any(call[1:3] == ["kernels", "push"] for call in runner.calls)


def test_kernel_status_and_waiting() -> None:
    runner = ScriptedRunner()
    runner.expect(("kernels", "status"), (0, 'alice/proj-train has status "KernelWorkerStatus.COMPLETE"', ""))
    assert _client(runner).kernel_status(kc.parse_kernel_ref(BUNDLE_KERNEL)) == ("COMPLETE", None)

    runner = ScriptedRunner()
    runner.expect(
        ("kernels", "status"),
        (0, 'alice/proj-train has status "KernelWorkerStatus.ERROR"\nFailure message: "boom"', ""),
    )
    client = _client(runner)
    with pytest.raises(kc.KaggleError, match="ERROR: boom"):
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60)

    runner = ScriptedRunner()
    runner.expect(("kernels", "status"), (0, 'alice/proj-train has status "KernelWorkerStatus.RUNNING"', ""))
    with pytest.raises(kc.KaggleError, match="did not finish"):
        _client(runner).wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=0)


def test_wait_for_kernel_retries_transient_ssl_eof() -> None:
    runner = ScriptedRunner()
    runner.expect(
        ("kernels", "status"),
        (1, "", "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol"),
    )
    runner.expect(
        ("kernels", "status"),
        (0, 'alice/proj-train has status "KernelWorkerStatus.COMPLETE"', ""),
    )
    client = _client(runner)
    assert (
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60, poll_seconds=20)
        == "COMPLETE"
    )
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 2


def test_wait_for_kernel_fails_after_four_consecutive_transient_errors() -> None:
    runner = ScriptedRunner()
    for _ in range(4):
        runner.expect(
            ("kernels", "status"),
            (1, "", "SSLError: [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred"),
        )
    client = _client(runner)
    with pytest.raises(kc.KaggleCliError, match="SSLError"):
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60, poll_seconds=20)
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 4


@pytest.mark.parametrize("error", ["401 Unauthorized", "403 Forbidden"])
def test_wait_for_kernel_fails_immediately_on_auth_error(error: str) -> None:
    runner = ScriptedRunner()
    runner.expect(("kernels", "status"), (1, "", error))
    client = _client(runner)
    with pytest.raises(kc.KaggleCliError, match=r"401|403"):
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60, poll_seconds=20)
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 1


def test_wait_for_kernel_resets_transient_counter_after_successful_poll() -> None:
    runner = ScriptedRunner()
    for _ in range(3):
        runner.expect(
            ("kernels", "status"),
            (1, "", "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred"),
        )
        runner.expect(
            ("kernels", "status"),
            (0, 'alice/proj-train has status "KernelWorkerStatus.RUNNING"', ""),
        )
    runner.expect(
        ("kernels", "status"),
        (1, "", "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred"),
    )
    runner.expect(
        ("kernels", "status"),
        (0, 'alice/proj-train has status "KernelWorkerStatus.COMPLETE"', ""),
    )
    client = _client(runner)
    assert (
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60, poll_seconds=20)
        == "COMPLETE"
    )


def test_wait_for_kernel_never_starts_status_at_or_after_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def runner(argv: Any, _timeout: float, _env: Any) -> tuple[int, str, str]:
        calls.append(list(argv))
        return 0, 'alice/proj-train has status "KernelWorkerStatus.RUNNING"', ""

    monkeypatch.setattr(kc.time, "monotonic", lambda: 0.0)
    client = kc.KaggleClient(runner=runner, environ={}, command_timeout=1000.0)
    with pytest.raises(kc.KaggleError, match="did not finish"):
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=0)
    assert calls == []


def test_wait_for_kernel_caps_status_timeout_and_sleep_by_remaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    timeouts: list[float] = []
    sleeps: list[float] = []

    def runner(_argv: Any, timeout: float, _env: Any) -> tuple[int, str, str]:
        timeouts.append(timeout)
        if len(timeouts) == 1:
            clock[0] += 30
            return 0, 'alice/proj-train has status "KernelWorkerStatus.RUNNING"', ""
        return 0, 'alice/proj-train has status "KernelWorkerStatus.COMPLETE"', ""

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(kc.time, "monotonic", lambda: clock[0])
    client = kc.KaggleClient(runner=runner, environ={}, command_timeout=1000.0)
    client._sleep = sleep
    assert (
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=100, poll_seconds=20)
        == "COMPLETE"
    )
    assert timeouts == pytest.approx([100, 50])
    assert sleeps == pytest.approx([20])


def test_wait_for_kernel_retries_subprocess_timeout() -> None:
    attempts: list[float] = []

    def runner(_argv: Any, timeout: float, _env: Any) -> tuple[int, str, str]:
        attempts.append(timeout)
        if len(attempts) <= 2:
            raise subprocess.TimeoutExpired("kaggle", timeout)
        return 0, 'alice/proj-train has status "KernelWorkerStatus.COMPLETE"', ""

    client = kc.KaggleClient(runner=runner, environ={}, command_timeout=1000.0)
    client._sleep = lambda _seconds: None  # type: ignore[assignment]
    assert (
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=100, poll_seconds=20)
        == "COMPLETE"
    )
    assert len(attempts) == 3


def test_wait_for_kernel_timeout_retry_budget_ends_at_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    attempts: list[float] = []

    def runner(_argv: Any, timeout: float, _env: Any) -> tuple[int, str, str]:
        attempts.append(timeout)
        raise subprocess.TimeoutExpired("kaggle", timeout)

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(kc.time, "monotonic", lambda: clock[0])
    client = kc.KaggleClient(runner=runner, environ={}, command_timeout=1000.0)
    client._sleep = sleep
    with pytest.raises(kc.KaggleError, match="did not finish"):
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=5, poll_seconds=60)
    assert len(attempts) == 1


def test_wait_for_kernel_retries_cli_timeout_diagnostic() -> None:
    runner = ScriptedRunner()
    runner.expect(("kernels", "status"), (1, "", "Command timed out after 5 seconds"))
    runner.expect(
        ("kernels", "status"),
        (0, 'alice/proj-train has status "KernelWorkerStatus.COMPLETE"', ""),
    )
    client = _client(runner)
    assert (
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60, poll_seconds=20)
        == "COMPLETE"
    )
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 2


def test_wait_for_kernel_does_not_retry_404_for_network_named_slug() -> None:
    kernel = kc.parse_kernel_ref("nu11b1ade/network-smoke")
    runner = ScriptedRunner()
    runner.expect(
        ("kernels", "status"),
        (1, "", "404 Not Found: kernel nu11b1ade/network-smoke"),
    )
    client = _client(runner)
    with pytest.raises(kc.KaggleCliError, match="404"):
        client.wait_for_kernel(kernel, timeout_seconds=60, poll_seconds=20)
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 1


def test_wait_for_kernel_retries_503_echoing_train_404() -> None:
    runner = ScriptedRunner()
    runner.expect(
        ("kernels", "status"),
        (1, "", "503 Service Unavailable for train-404"),
    )
    runner.expect(
        ("kernels", "status"),
        (0, 'alice/proj-train has status "KernelWorkerStatus.COMPLETE"', ""),
    )
    client = _client(runner)
    assert (
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60, poll_seconds=20)
        == "COMPLETE"
    )
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 2


@pytest.mark.parametrize("message", ["Connection timed out", "503 Timeout"])
def test_wait_for_kernel_retries_timeout_kernel_slug_diagnostic(message: str) -> None:
    kernel = kc.parse_kernel_ref("alice/timeout")
    runner = ScriptedRunner()
    runner.expect(("kernels", "status"), (1, "", message))
    runner.expect(
        ("kernels", "status"),
        (0, 'alice/timeout has status "KernelWorkerStatus.COMPLETE"', ""),
    )
    client = _client(runner)
    assert client.wait_for_kernel(kernel, timeout_seconds=60, poll_seconds=20) == "COMPLETE"
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 2


def test_wait_for_kernel_strips_ref_before_auth_and_status_checks() -> None:
    kernel = kc.parse_kernel_ref("alice/train-403")
    runner = ScriptedRunner()
    runner.expect(
        ("kernels", "status"),
        (1, "", "503 Service Unavailable for alice/train-403"),
    )
    runner.expect(
        ("kernels", "status"),
        (0, 'alice/train-403 has status "KernelWorkerStatus.COMPLETE"', ""),
    )
    client = _client(runner)
    assert client.wait_for_kernel(kernel, timeout_seconds=60, poll_seconds=20) == "COMPLETE"
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 2


def test_wait_for_kernel_does_not_retry_wrapped_certificate_error() -> None:
    runner = ScriptedRunner()
    runner.expect(
        ("kernels", "status"),
        (
            1,
            "",
            "MaxRetryError: HTTPSConnectionPool Caused by SSLError(SSLCertVerificationError("
            "certificate verify failed))",
        ),
    )
    client = _client(runner)
    with pytest.raises(kc.KaggleCliError, match="SSLCertVerificationError"):
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60, poll_seconds=20)
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 1


def test_wait_for_kernel_rejects_complete_arriving_after_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]

    def runner(_argv: Any, _timeout: float, _env: Any) -> tuple[int, str, str]:
        clock[0] = 11.0
        return 0, 'alice/proj-train has status "KernelWorkerStatus.COMPLETE"', ""

    monkeypatch.setattr(kc.time, "monotonic", lambda: clock[0])
    client = kc.KaggleClient(runner=runner, environ={}, command_timeout=1000.0)
    client._sleep = lambda _seconds: None  # type: ignore[assignment]
    with pytest.raises(kc.KaggleError, match="did not finish"):
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=10, poll_seconds=5)
    assert clock[0] == 11.0


@pytest.mark.parametrize(
    "message",
    [
        "SSLCertVerificationError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed",
        "CERTIFICATE_VERIFY_FAILED",
    ],
)
def test_wait_for_kernel_does_not_retry_tls_certificate_errors(message: str) -> None:
    runner = ScriptedRunner()
    runner.expect(("kernels", "status"), (1, "", message))
    client = _client(runner)
    with pytest.raises(kc.KaggleCliError, match=r"SSL|CERTIFICATE"):
        client.wait_for_kernel(kc.parse_kernel_ref(BUNDLE_KERNEL), timeout_seconds=60, poll_seconds=20)
    assert len([call for call in runner.calls if call[1:3] == ["kernels", "status"]]) == 1


@pytest.mark.parametrize(
    "message",
    [
        "SSLError: [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred",
        "HTTPSConnectionPool: MaxRetryError: RemoteDisconnected('Remote end closed connection')",
        "ConnectionError: connection aborted",
    ],
)
def test_ssl_and_connection_errors_are_transient_but_not_not_found(message: str) -> None:
    exc = kc.KaggleCliError(message)
    assert kc._TRANSIENT_ERROR_RE.search(message)
    assert kc.is_confirmed_not_found(exc) is False


def test_tls_client_certificate_error_is_not_confirmed_not_found() -> None:
    exc = kc.KaggleCliError("SSLError: TLS client certificate not found")
    assert kc._TLS_ERROR_RE.search(str(exc))
    assert kc.is_confirmed_not_found(exc) is False


def test_dataset_exists_fails_closed_on_tls_client_certificate_error() -> None:
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    runner = ScriptedRunner()
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (1, "", "SSLError: TLS client certificate not found"),
    )
    with pytest.raises(kc.KaggleCliError, match="TLS client certificate"):
        _client(runner).dataset_exists(dataset)
    assert len(runner.calls) == 1


@pytest.mark.parametrize(
    "message",
    [
        "SSLError: TLS client certificate not found",
        "SSLCertVerificationError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed",
    ],
)
def test_dataset_exists_probe_403_slug_tls_error_never_lists(message: str) -> None:
    dataset = kc.parse_dataset_ref("alice/probe-403")
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", dataset.ref), (1, "", message))
    with pytest.raises(kc.KaggleCliError):
        _client(runner).dataset_exists(dataset)
    assert len(runner.calls) == 1
    assert not any(call[1:3] == ["datasets", "list"] for call in runner.calls)


@pytest.mark.parametrize("version", ["404", "403"])
def test_dataset_exists_rejects_local_payload_validation_errors(version: str) -> None:
    dataset = kc.parse_dataset_ref("alice/probe-data")
    runner = ScriptedRunner()
    runner.expect(
        ("datasets", "status", dataset.ref),
        (0, json.dumps({"status": "ready", "current_version_number": version}), ""),
    )
    with pytest.raises(kc.KaggleCliError, match="invalid dataset version"):
        _client(runner).dataset_exists(dataset)
    assert len(runner.calls) == 1
    assert not any(call[1:3] == ["datasets", "list"] for call in runner.calls)


@pytest.mark.parametrize(
    "result",
    [
        (1, "", "internal error"),
        (0, "garbage status", ""),
    ],
)
def test_dataset_exists_probe_404_never_returns_false_on_opaque_failures(
    result: tuple[int, str, str],
) -> None:
    dataset = kc.parse_dataset_ref("alice/probe-404")
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", dataset.ref), result)
    with pytest.raises(kc.KaggleCliError):
        _client(runner).dataset_exists(dataset)
    assert len(runner.calls) == 1
    assert not any(call[1:3] == ["datasets", "list"] for call in runner.calls)


def test_kernel_status_rejects_unparseable_output() -> None:
    runner = ScriptedRunner()
    runner.expect(("kernels", "status"), (0, "nothing useful", ""))
    with pytest.raises(kc.KaggleCliError, match="parse"):
        _client(runner).kernel_status(kc.parse_kernel_ref(BUNDLE_KERNEL))


def test_download_kernel_output_requires_empty_dir(tmp_path: Path) -> None:
    runner = ScriptedRunner()
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "old.txt").write_text("x", encoding="utf-8")
    with pytest.raises(kc.KaggleUploadError, match="empty"):
        _client(runner).download_kernel_output(kc.parse_kernel_ref(BUNDLE_KERNEL), 3, dest)
    assert runner.calls == []

    runner = ScriptedRunner()
    runner.expect(("kernels", "output"), (0, "", ""))
    out = tmp_path / "fresh"
    _client(runner).download_kernel_output(kc.parse_kernel_ref(BUNDLE_KERNEL), 3, out)
    call = runner.calls[0]
    assert "alice/proj-train/3" in call and "-o" in call


def test_parse_quota_shapes() -> None:
    parsed = kc.parse_quota(json.loads(_quota()[1]))
    assert parsed.gpu_remaining_hours == 28.0 and parsed.gpu_total_hours == 30.0
    wrapped = kc.parse_quota({"rows": json.loads(_quota()[1])})
    assert wrapped.gpu_remaining_hours == 28.0
    empty = kc.parse_quota([{"resource": "TPU", "remaining": "1h"}])
    assert empty.gpu_remaining_hours is None
    with pytest.raises(kc.KaggleQuotaError, match="no GPU quota"):
        empty.require_gpu_seconds(60)
    with pytest.raises(kc.KaggleError, match="unexpected quota"):
        kc.parse_quota("nope")


def test_quota_require_checks_margin() -> None:
    quota = kc.QuotaInfo(gpu_used_hours=1.0, gpu_remaining_hours=1.0, gpu_total_hours=2.0, refresh_at=None)
    quota.require_gpu_seconds(3000, margin_seconds=600)  # 1h exactly
    with pytest.raises(kc.KaggleQuotaError):
        quota.require_gpu_seconds(3600, margin_seconds=600)


def test_dataset_and_kernel_ref_validation() -> None:
    assert kc.parse_dataset_ref(DATA_DATASET).ref == DATA_DATASET
    assert kc.parse_kernel_ref(BUNDLE_KERNEL).at_version(2) == f"{BUNDLE_KERNEL}/2"
    for bad in ("alice", "alice/data/extra", "/data", "alice//data", "alice/" + "x" * 60):
        with pytest.raises((kc.KaggleError, kc.KagglePrivacyError)):
            kc.parse_dataset_ref(bad)
    with pytest.raises(kc.KaggleError):
        kc.parse_kernel_ref("alice/Bad_Slug")


@pytest.mark.parametrize("field", ["ownerUser", "datasetSlug"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_dataset_privacy_requires_authoritative_server_identity(field: str, value: Any) -> None:
    info: dict[str, Any] = {
        "id": DATA_DATASET,
        "isPrivate": True,
        "ownerUser": "alice",
        "datasetSlug": "proj-data",
    }
    if value is None:
        del info[field]
    else:
        info[field] = value
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(info))
    with pytest.raises(kc.KagglePrivacyError, match=field):
        _client(runner).ensure_dataset_private(kc.parse_dataset_ref(DATA_DATASET))


def _upload_staging(tmp_path: Path) -> Path:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    return staging


def test_upload_dataset_rejects_extra_staging_file_outside_approved_manifest(tmp_path: Path) -> None:
    staging = _upload_staging(tmp_path)
    (staging / "leak.txt").write_text("not approved", encoding="utf-8")
    runner = ScriptedRunner()
    with pytest.raises(kc.KaggleUploadError, match="allowlist"):
        _client(runner).upload_dataset(
            kc.parse_dataset_ref(DATA_DATASET),
            staging,
            expected_files=_approved_files(staging, ["clip.wav"]),
            existing=False,
        )
    assert runner.calls == []


def test_upload_dataset_rejects_file_changed_after_approval(tmp_path: Path) -> None:
    staging = _upload_staging(tmp_path)
    approved = _approved_files(staging, ["clip.wav"])
    (staging / "clip.wav").write_bytes(b"tampered-after-approval")
    runner = ScriptedRunner()
    with pytest.raises(kc.KaggleUploadError, match="approved staging digest"):
        _client(runner).upload_dataset(
            kc.parse_dataset_ref(DATA_DATASET),
            staging,
            expected_files=approved,
            existing=False,
        )
    assert runner.calls == []


def test_upload_dataset_rejects_missing_approved_file(tmp_path: Path) -> None:
    staging = _upload_staging(tmp_path)
    approved = _approved_files(staging, ["clip.wav"])
    approved["missing.wav"] = {"sha256": "0" * 64, "size_bytes": 1}
    with pytest.raises(kc.KaggleUploadError, match="allowlist"):
        _client(ScriptedRunner()).upload_dataset(
            kc.parse_dataset_ref(DATA_DATASET),
            staging,
            expected_files=approved,
            existing=False,
        )


def test_push_kernel_snapshot_binds_the_exact_approved_bundle_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _bundle(tmp_path)
    seen: dict[str, Any] = {}
    original = kc._snapshot_flat_upload

    def spy(source_dir: Any, *, names: Sequence[str], expected_sha256: Any = None) -> Path:
        seen["names"] = list(names)
        seen["digests"] = dict(expected_sha256 or {})
        return original(source_dir, names=names, expected_sha256=expected_sha256)

    monkeypatch.setattr(kc, "_snapshot_flat_upload", spy)
    runner = ScriptedRunner()
    _push_script(runner)
    _push(
        _client(runner),
        bundle,
        timeout_seconds=60,
        accelerator="NvidiaTeslaT4",
    )
    assert seen["names"] == ["kernel-metadata.json", "kernel_entry.py"]
    assert seen["digests"] == {
        "kernel-metadata.json": kc.sha256_file(bundle / "kernel-metadata.json"),
        "kernel_entry.py": kc.sha256_file(bundle / "kernel_entry.py"),
    }


def _tamper_snapshot(monkeypatch: pytest.MonkeyPatch, mutate: Any) -> None:
    original = kc._snapshot_flat_upload

    def wrapped(*args: Any, **kwargs: Any) -> Path:
        snapshot = original(*args, **kwargs)
        mutate(snapshot)
        return snapshot

    monkeypatch.setattr(kc, "_snapshot_flat_upload", wrapped)


def test_push_kernel_revalidates_private_metadata_inside_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def make_public(snapshot: Path) -> None:
        target = snapshot / "kernel-metadata.json"
        metadata = json.loads(target.read_text(encoding="utf-8"))
        metadata["is_private"] = False
        target.write_text(json.dumps(metadata), encoding="utf-8")

    _tamper_snapshot(monkeypatch, make_public)
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    runner.expect(
        ("datasets", "metadata", PRETRAIN_DATASET),
        _metadata_action(_dataset_meta(True, dataset_id=PRETRAIN_DATASET)),
    )
    runner.expect(("quota",), _quota())
    with pytest.raises(PrivacyPolicyError):
        _push(
            _client(runner),
            _bundle(tmp_path),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )
    assert not any(call[1:3] == ["kernels", "push"] for call in runner.calls)


def test_push_kernel_rejects_metadata_mutation_after_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def change_title(snapshot: Path) -> None:
        target = snapshot / "kernel-metadata.json"
        metadata = json.loads(target.read_text(encoding="utf-8"))
        metadata["title"] = "Proj-Train"
        target.write_text(json.dumps(metadata), encoding="utf-8")

    _tamper_snapshot(monkeypatch, change_title)
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    runner.expect(
        ("datasets", "metadata", PRETRAIN_DATASET),
        _metadata_action(_dataset_meta(True, dataset_id=PRETRAIN_DATASET)),
    )
    runner.expect(("quota",), _quota())
    with pytest.raises(kc.KaggleUploadError, match="changed between validation and snapshot"):
        _push(
            _client(runner),
            _bundle(tmp_path),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )
    assert not any(call[1:3] == ["kernels", "push"] for call in runner.calls)


def test_verify_pushed_kernel_accepts_exact_version_metadata_without_version_field() -> None:
    runner = ScriptedRunner()
    runner.expect(
        ("kernels", "pull", f"{BUNDLE_KERNEL}/7"),
        _metadata_action(
            {"id": BUNDLE_KERNEL, "is_private": True, "dataset_sources": []}, "kernel-metadata.json"
        ),
    )
    metadata = _client(runner).verify_pushed_kernel_private(
        kc.parse_kernel_ref(BUNDLE_KERNEL), expected_version=7
    )
    assert metadata["id"] == BUNDLE_KERNEL
    pulls = [call for call in runner.calls if call[1:3] == ["kernels", "pull"]]
    assert len(pulls) == 1
    assert pulls[0][3] == f"{BUNDLE_KERNEL}/7"


def test_verify_pushed_kernel_falls_back_to_latest_and_requires_version_number() -> None:
    runner = ScriptedRunner()
    runner.expect(("kernels", "pull", f"{BUNDLE_KERNEL}/7"), (1, "", "404 Not Found"))
    runner.expect(
        ("kernels", "pull", BUNDLE_KERNEL),
        _metadata_action(
            {
                "id": BUNDLE_KERNEL,
                "is_private": True,
                "dataset_sources": [],
                "versionNumber": 7,
            },
            "kernel-metadata.json",
        ),
    )
    metadata = _client(runner).verify_pushed_kernel_private(
        kc.parse_kernel_ref(BUNDLE_KERNEL), expected_version=7
    )
    assert metadata["versionNumber"] == 7

    runner = ScriptedRunner()
    runner.expect(("kernels", "pull", f"{BUNDLE_KERNEL}/7"), (1, "", "404 Not Found"))
    runner.expect(
        ("kernels", "pull", BUNDLE_KERNEL),
        _metadata_action(
            {"id": BUNDLE_KERNEL, "is_private": True, "dataset_sources": []}, "kernel-metadata.json"
        ),
    )
    with pytest.raises(kc.KaggleUploadError, match="versionNumber"):
        _client(runner).verify_pushed_kernel_private(kc.parse_kernel_ref(BUNDLE_KERNEL), expected_version=7)


@pytest.mark.parametrize("target", ["kernel_entry.py", "kernel-metadata.json"])
def test_push_kernel_rejects_bundle_mutated_after_build(tmp_path: Path, target: str) -> None:
    bundle = _bundle(tmp_path)
    approved_code = kc.sha256_file(bundle / "kernel_entry.py")
    approved_metadata = kc.sha256_file(bundle / "kernel-metadata.json")
    if target == "kernel_entry.py":
        (bundle / target).write_text("print('tampered')\n", encoding="utf-8")
    else:
        metadata = json.loads((bundle / target).read_text(encoding="utf-8"))
        metadata["title"] = "Proj-Train"
        (bundle / target).write_text(json.dumps(metadata), encoding="utf-8")
    runner = ScriptedRunner()
    with pytest.raises(kc.KaggleUploadError, match="changed after the bundle was built"):
        _client(runner).push_kernel(
            bundle,
            kc.parse_kernel_ref(BUNDLE_KERNEL),
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
            expected_code_sha256=approved_code,
            expected_metadata_sha256=approved_metadata,
        )
    assert runner.calls == []


def _dataset_status_ready() -> tuple[int, str, str]:
    return 0, json.dumps({"status": "ready", "current_version_number": 3}), ""


def _dataset_list_csv(*refs: str) -> tuple[int, str, str]:
    rows = ["ref,title"] + [f"{ref},dataset {index}" for index, ref in enumerate(refs)]
    return 0, "\n".join(rows) + "\n", ""


def test_dataset_exists_true_on_successful_status() -> None:
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), _dataset_status_ready())
    assert _client(runner).dataset_exists(kc.parse_dataset_ref(DATA_DATASET)) is True
    assert not any(call[1:3] == ["datasets", "list"] for call in runner.calls)


def test_dataset_exists_false_on_confirmed_404() -> None:
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "404 Not Found"))
    assert _client(runner).dataset_exists(kc.parse_dataset_ref(DATA_DATASET)) is False
    assert not any(call[1:3] == ["datasets", "list"] for call in runner.calls)


def test_dataset_exists_403_absent_confirms_create() -> None:
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"),
        (0, "No datasets found\n", ""),
    )
    assert _client(runner).dataset_exists(kc.parse_dataset_ref(DATA_DATASET)) is False
    list_calls = [call for call in runner.calls if call[1:3] == ["datasets", "list"]]
    assert list_calls == [["kaggle", "datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"]]


def test_dataset_exists_403_present_fails_closed() -> None:
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"),
        _dataset_list_csv(DATA_DATASET),
    )
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "2"),
        (0, "No datasets found\n", ""),
    )
    with pytest.raises(kc.KaggleCliError, match=r"403|Forbidden"):
        _client(runner).dataset_exists(kc.parse_dataset_ref(DATA_DATASET))
    assert not any(call[1:3] in (["datasets", "create"], ["datasets", "version"]) for call in runner.calls)


def test_dataset_exists_403_with_unrelated_listed_ref_is_absent() -> None:
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"),
        _dataset_list_csv("alice/proj-data-copy", "alice/proj-data-2"),
    )
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "2"),
        (0, "No datasets found\n", ""),
    )
    assert _client(runner).dataset_exists(kc.parse_dataset_ref(DATA_DATASET)) is False


def test_dataset_exists_403_with_list_auth_failure_reraises_original_error() -> None:
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v"),
        (1, "", "401 Unauthorized"),
    )
    with pytest.raises(kc.KaggleCliError) as caught:
        _client(runner).dataset_exists(kc.parse_dataset_ref(DATA_DATASET))
    assert "403" in str(caught.value)
    assert "401" not in str(caught.value)


def test_list_dataset_refs_paginates_and_ignores_no_datasets_title_substring() -> None:
    runner = ScriptedRunner()
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"),
        (
            0,
            "ref,title\nalice/proj-data-copy,No datasets found in this title\n",
            "",
        ),
    )
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "2"),
        (0, "ref,title\nalice/proj-data-2,second page\n", ""),
    )
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "3"),
        (0, "No datasets found\n", ""),
    )
    refs = _client(runner)._list_dataset_refs("proj-data")
    assert refs == ["alice/proj-data-copy", "alice/proj-data-2"]
    assert len([call for call in runner.calls if call[1:3] == ["datasets", "list"]]) == 3


def test_list_dataset_refs_does_not_treat_substring_as_empty_listing() -> None:
    runner = ScriptedRunner()
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"),
        (0, "No datasets found in this title\n", ""),
    )
    with pytest.raises(kc.KaggleCliError, match="did not return a ref column"):
        _client(runner)._list_dataset_refs("proj-data")


def test_dataset_exists_compares_refs_case_insensitively() -> None:
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"),
        _dataset_list_csv(DATA_DATASET.upper()),
    )
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "2"),
        (0, "No datasets found\n", ""),
    )
    with pytest.raises(kc.KaggleCliError, match=r"403|Forbidden"):
        _client(runner).dataset_exists(kc.parse_dataset_ref(DATA_DATASET))


def test_publish_dataset_creates_after_403_with_authoritatively_absent_listing(tmp_path: Path) -> None:
    from ddsp_auto_trainer import cli
    from ddsp_auto_trainer import state as st

    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"),
        (0, "No datasets found\n", ""),
    )
    runner.expect(
        ("datasets", "create"),
        (0, "Your private Dataset is being created. Please check progress at X", ""),
    )
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "ready", "current_version_number": 1}), ""),
    )
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))

    state = st.RunState.create(tmp_path / "state.json", project="demo", config_fingerprint="a" * 64)
    version = cli._publish_dataset(
        _client(runner),
        state,
        role="data",
        dataset=kc.parse_dataset_ref(DATA_DATASET),
        staging=staging,
        expected_files=_approved_files(staging, ["clip.wav"]),
        notes="created after authoritative absence",
    )
    assert version == 1
    assert state.data["datasets"]["data"]["version"] == 1
    assert any(call[1:3] == ["datasets", "create"] for call in runner.calls)
    assert not any(call[1:3] == ["datasets", "version"] for call in runner.calls)


@pytest.mark.parametrize(
    "listing",
    [_dataset_list_csv(DATA_DATASET), (1, "", "401 Unauthorized")],
    ids=["present", "list-auth-failure"],
)
def test_publish_dataset_fails_closed_on_ambiguous_403(tmp_path: Path, listing: tuple[int, str, str]) -> None:
    from ddsp_auto_trainer import cli
    from ddsp_auto_trainer import state as st

    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    runner = ScriptedRunner()
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "1"), listing)
    runner.expect(
        ("datasets", "list", "-m", "-s", "proj-data", "-v", "-p", "2"),
        (0, "No datasets found\n", ""),
    )
    state = st.RunState.create(tmp_path / "state.json", project="demo", config_fingerprint="a" * 64)
    with pytest.raises(kc.KaggleCliError, match=r"403|Forbidden"):
        cli._publish_dataset(
            _client(runner),
            state,
            role="data",
            dataset=kc.parse_dataset_ref(DATA_DATASET),
            staging=staging,
            expected_files=_approved_files(staging, ["clip.wav"]),
            notes="must fail closed",
        )
    assert not any(call[1:3] in (["datasets", "create"], ["datasets", "version"]) for call in runner.calls)
    assert "data" not in state.data["datasets"]


def test_wait_dataset_ready_retries_transient_403_after_create() -> None:
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    runner = ScriptedRunner()
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "ready", "current_version_number": 1}), ""),
    )
    info = _client(runner)._wait_dataset_ready(
        dataset, expected_version=1, timeout_seconds=60.0, poll_seconds=1.0
    )
    assert info.version == 1
    assert [call for call in runner.calls if call[1:3] == ["datasets", "status"]]
    assert len([call for call in runner.calls if call[1:3] == ["datasets", "status"]]) == 2


def test_wait_dataset_ready_fails_permanent_403_past_create_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = kc.parse_dataset_ref(DATA_DATASET)
    clock = [0.0]
    calls: list[list[str]] = []
    timeouts: list[float] = []

    def runner(argv: Any, _timeout: float, _env: Any) -> tuple[int, str, str]:
        calls.append(list(argv))
        timeouts.append(_timeout)
        return 1, "", "403 Forbidden"

    monkeypatch.setattr(kc.time, "monotonic", lambda: clock[0])
    client = kc.KaggleClient(runner=runner, environ={}, command_timeout=1000.0)
    client._sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)

    with pytest.raises(kc.KaggleUploadError, match=r"403.*indexing grace"):
        client._wait_dataset_ready(dataset, expected_version=1, timeout_seconds=300.0, poll_seconds=10.0)
    assert clock[0] == kc.DATASET_CREATE_INDEXING_GRACE_SECONDS
    assert len(calls) == 12  # t=0..110; the deadline check blocks the retry at t=120
    assert timeouts == pytest.approx([120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10])


def test_upload_dataset_create_retries_transient_403_before_first_version(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "clip.wav").write_bytes(b"wav")
    (staging / "dataset-metadata.json").write_text(
        json.dumps({"title": "proj data", "id": DATA_DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8",
    )
    runner = ScriptedRunner()
    runner.expect(
        ("datasets", "create"),
        (0, "Your private Dataset is being created. Please check progress at X", ""),
    )
    runner.expect(("datasets", "status", DATA_DATASET), (1, "", "403 Forbidden"))
    runner.expect(
        ("datasets", "status", DATA_DATASET),
        (0, json.dumps({"status": "ready", "current_version_number": 1}), ""),
    )
    runner.expect(("config", "view"), (0, "- username: alice\n", ""))
    runner.expect(("datasets", "metadata", DATA_DATASET), _metadata_action(_dataset_meta(True)))
    version = _client(runner).upload_dataset(
        kc.parse_dataset_ref(DATA_DATASET),
        staging,
        expected_files=_approved_files(staging, ["clip.wav"]),
        existing=False,
    )
    assert version == 1
    assert any(call[1:3] == ["datasets", "create"] for call in runner.calls)


def test_validate_kernel_bundle_rejects_title_that_slugifies_to_another_kernel(
    tmp_path: Path,
) -> None:
    bundle = _bundle(tmp_path)
    metadata = json.loads((bundle / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata["title"] = "smoke test ddsp63 smoke"
    (bundle / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(kc.KaggleUploadError, match="slugifies"):
        _client(ScriptedRunner()).validate_kernel_bundle(bundle, kernel=kc.parse_kernel_ref(BUNDLE_KERNEL))


def test_push_kernel_rejects_url_for_a_different_kernel_slug(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    runner = ScriptedRunner()
    _push_script(
        runner,
        version_line=(
            "Kernel version 7 successfully pushed.  Please check progress at "
            "https://www.kaggle.com/code/alice/smoke-test-ddsp63-smoke"
        ),
    )
    with pytest.raises(kc.KaggleUploadError, match="parsed path"):
        _push(
            _client(runner),
            bundle,
            timeout_seconds=60,
            accelerator="NvidiaTeslaT4",
        )
    assert not any(call[1:3] == ["kernels", "pull"] for call in runner.calls)


def test_pushed_url_verification_uses_parsed_path_not_raw_suffix() -> None:
    kernel = kc.parse_kernel_ref(BUNDLE_KERNEL)
    assert kc._kernel_url_path_matches(
        "https://www.kaggle.com/code/alice/proj-train?next=/code/evil/elsewhere",
        kernel.owner,
        kernel.slug,
    )
    assert kc._kernel_url_path_matches(
        "https://www.kaggle.com/alice/proj-train/",
        kernel.owner,
        kernel.slug,
    )
    assert not kc._kernel_url_path_matches(
        "https://www.kaggle.com/code/evil/elsewhere?redirect=/code/alice/proj-train",
        kernel.owner,
        kernel.slug,
    )
    assert not kc._kernel_url_path_matches(
        "https://www.kaggle.com/kernels/alice/proj-train",
        kernel.owner,
        kernel.slug,
    )


def test_verify_pushed_kernel_retries_transient_403_and_404_for_version_one() -> None:
    kernel = kc.parse_kernel_ref(BUNDLE_KERNEL)
    runner = ScriptedRunner()
    runner.expect(("kernels", "pull", f"{BUNDLE_KERNEL}/1"), (1, "", "403 Forbidden"))
    runner.expect(("kernels", "pull", BUNDLE_KERNEL), (1, "", "404 Not Found"))
    runner.expect(
        ("kernels", "pull", f"{BUNDLE_KERNEL}/1"),
        _metadata_action(
            {
                "id": BUNDLE_KERNEL,
                "is_private": True,
                "dataset_sources": [],
                "versionNumber": 1,
            },
            "kernel-metadata.json",
        ),
    )
    metadata = _client(runner).verify_pushed_kernel_private(kernel, expected_version=1)
    assert metadata["versionNumber"] == 1
    pulls = [call for call in runner.calls if call[1:3] == ["kernels", "pull"]]
    assert len(pulls) == 3


def test_verify_pushed_kernel_retries_when_fallback_metadata_omits_version() -> None:
    kernel = kc.parse_kernel_ref(BUNDLE_KERNEL)
    runner = ScriptedRunner()
    for _attempt in range(2):
        runner.expect(("kernels", "pull", f"{BUNDLE_KERNEL}/1"), (1, "", "403 Forbidden"))
        runner.expect(
            ("kernels", "pull", BUNDLE_KERNEL),
            _metadata_action(
                {
                    "id": BUNDLE_KERNEL,
                    "is_private": True,
                    "dataset_sources": [],
                },
                "kernel-metadata.json",
            ),
        )
    runner.expect(
        ("kernels", "pull", f"{BUNDLE_KERNEL}/1"),
        _metadata_action(
            {
                "id": BUNDLE_KERNEL,
                "is_private": True,
                "dataset_sources": [],
                "versionNumber": 1,
            },
            "kernel-metadata.json",
        ),
    )
    metadata = _client(runner).verify_pushed_kernel_private(kernel, expected_version=1)
    assert metadata["versionNumber"] == 1
    pulls = [call for call in runner.calls if call[1:3] == ["kernels", "pull"]]
    assert len(pulls) == 5


def test_verify_pushed_kernel_v1_deadline_caps_pull_timeouts_and_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel = kc.parse_kernel_ref(BUNDLE_KERNEL)
    clock = [0.0]
    timeouts: list[float] = []

    def runner(_argv: Any, timeout: float, _env: Any) -> tuple[int, str, str]:
        timeouts.append(timeout)
        return 1, "", "403 Forbidden"

    monkeypatch.setattr(kc.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(kc, "KERNEL_CREATE_INDEXING_GRACE_SECONDS", 3.5)
    monkeypatch.setattr(kc, "KERNEL_CREATE_INDEXING_POLL_SECONDS", 10.0)
    client = kc.KaggleClient(runner=runner, environ={}, command_timeout=100.0)
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    client._sleep = sleep
    with pytest.raises(kc.KaggleCliError, match="403"):
        client.verify_pushed_kernel_private(kernel, expected_version=1)
    assert timeouts == pytest.approx([3.5, 3.5])
    assert sleeps == pytest.approx([3.5])
