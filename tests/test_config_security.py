"""Config validation, Kaggle private-only policy, secret redaction and path / archive safety."""

from __future__ import annotations

import copy
import io
import json
import logging
import re
import shutil
import stat
import subprocess
import tarfile
import warnings
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from conftest import REPO_ROOT, fake_token
from ddsp_auto_trainer import config as cfg
from ddsp_auto_trainer import security as sec

# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["hf", "kaggle_new", "sk", "github", "aws", "jwt"])
def test_redact_known_token_formats(kind: str, clean_secret_env: None) -> None:
    token = fake_token(kind)
    text = f"calling api with credential {token} done"
    out = sec.redact(text)
    assert token not in out
    assert sec.REDACTED in out
    assert out.startswith("calling api with credential")
    assert sec.find_secrets(text), "high-confidence rule should detect the token"


def test_redact_values_of_sensitive_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "KAGGLE_KEY": fake_token("kaggle_legacy"),
        "KAGGLE_API_TOKEN": "opaque-kaggle-value-123",
        "DEEPSEEK_API_KEY": "opaque-deepseek-value-456",
        "HF_TOKEN": "opaque-hf-value-789",
        "MY_SERVICE_TOKEN": "custom-service-value-000",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false-but-long-enough")
    text = " | ".join(values.values()) + " | tokenizers=false-but-long-enough"
    out = sec.redact(text)
    for value in values.values():
        assert value not in out
    assert "false-but-long-enough" in out, "non-sensitive env values must not be redacted"
    assert set(sec.find_secrets(text)) >= {f"env:{name}" for name in values}


def test_redact_contextual_credentials(clean_secret_env: None) -> None:
    legacy = fake_token("kaggle_legacy")
    cases = {
        json.dumps({"username": "someone", "key": legacy}): legacy,
        "Authorization: Bearer abcdefghijklmnop.qrstuvwxyz": "abcdefghijklmnop.qrstuvwxyz",
        "authorization=token abcdef1234567890": "abcdef1234567890",
        "Cookie: session=abcdef0123456789; theme=dark": "session=abcdef0123456789",
        "Set-Cookie: sid=zyxwvut9876543210; Path=/": "sid=zyxwvut9876543210",
        "fetch https://alice:supersecretpw@example.org/x": "supersecretpw",
        "GET https://cdn.example.org/f?X-Amz-Signature=deadbeefcafe&ok=1": "deadbeefcafe",
        "export KAGGLE_KEY='opaquevalue1234'": "opaquevalue1234",
        "HF_TOKEN=opaquevalue5678 uv run x": "opaquevalue5678",
        "db_password: hunter2hunter2": "hunter2hunter2",
    }
    for text, secret in cases.items():
        out = sec.redact(text)
        assert secret not in out, text
        assert sec.REDACTED in out, text
    assert "someone" in sec.redact(json.dumps({"username": "someone", "key": legacy}))
    assert "ok=1" in sec.redact("GET https://cdn.example.org/f?X-Amz-Signature=deadbeefcafe&ok=1")
    pem = "-----BEGIN " + "PRIVATE KEY-----\nMIIBVgIBADANBgkq\n-----END " + "PRIVATE KEY-----"
    assert "MIIBVgIBADANBgkq" not in sec.redact(f"key material:\n{pem}\n")


def test_redact_keeps_benign_text(clean_secret_env: None) -> None:
    sha256 = "83cebc670fc759a8946f74e7b18871993807277065a91f7727c0577412d06bab"
    commit = cfg.DDSP_SVC_LOCKED_COMMIT
    text = (
        f"sha256={sha256} commit={commit} max_tokens: 512 task-1234 risk-assessment "
        "path=runs/stella/dataset/train/audio/x_000.wav lr=0.0002 sk-learn"
    )
    assert sec.redact(text) == text
    assert sec.find_secrets(text) == []


def test_redacting_logging_covers_args_and_tracebacks(clean_secret_env: None) -> None:
    token = fake_token("hf")
    stream = io.StringIO()
    root = sec.configure_logging("DEBUG", stream=stream)
    try:
        logging.getLogger("ddsp.test").info("uploading with %s", token)
        try:
            raise RuntimeError(f"remote said: bad credential {fake_token('sk')}")
        except RuntimeError:
            logging.getLogger("ddsp.test").exception("failure")
    finally:
        for handler in list(root.handlers):
            if getattr(handler, "_ddsp_auto_trainer_redacting", False):
                root.removeHandler(handler)
    output = stream.getvalue()
    assert token not in output
    assert fake_token("sk") not in output
    assert output.count(sec.REDACTED) >= 2
    assert "Traceback" in output


def test_configure_logging_is_idempotent() -> None:
    root = sec.configure_logging("INFO", stream=io.StringIO())
    sec.configure_logging("INFO", stream=io.StringIO())
    marked = [h for h in root.handlers if getattr(h, "_ddsp_auto_trainer_redacting", False)]
    assert len(marked) == 1
    root.removeHandler(marked[0])


def test_redact_obj_and_assert_no_secrets(clean_secret_env: None) -> None:
    token = fake_token("hf")
    payload = {
        "api_key": "whatever-value",
        "nested": {"password": "pw-value-123", "note": f"see {token}", "ok": "value"},
        "items": [token, "plain"],
        "key_shift": 2,
    }
    redacted = sec.redact_obj(payload)
    assert redacted["api_key"] == sec.REDACTED
    assert redacted["nested"]["password"] == sec.REDACTED
    assert token not in json.dumps(redacted)
    assert redacted["nested"]["ok"] == "value"
    assert redacted["key_shift"] == 2
    with pytest.raises(sec.SecretLeakError) as info:
        sec.assert_no_secrets(payload, context="report")
    message = str(info.value)
    assert token not in message and "pw-value-123" not in message
    assert "$.api_key" in message or "$.nested" in message
    sec.assert_no_secrets({"title": "clean", "key_shift": 3, "lr": 2e-4}, context="clean")


def test_bare_key_field_is_only_sensitive_when_credential_shaped(clean_secret_env: None) -> None:
    report = {"shape_mismatches": [{"key": "ddsp_model.unit2ctrl.weight", "model": [1, 2]}], "key": "short"}
    sec.assert_no_secrets(report, context="report")
    assert sec.redact_obj(report) == report
    kaggle_json = {"username": "someone", "key": fake_token("kaggle_legacy")}
    with pytest.raises(sec.SecretLeakError):
        sec.assert_no_secrets(kaggle_json, context="kaggle.json")
    assert sec.redact_obj(kaggle_json)["key"] == sec.REDACTED


def test_contextual_credentials_are_detected_by_object_scan(clean_secret_env: None) -> None:
    cases = {
        "GET https://cdn.example.org/f?X-Amz-Signature=deadbeefcafe&ok=1": "url_query_secret",
        "Authorization: Bearer abcdefghijklmnop.qrstuvwxyz": "authorization_header",
        "export HF_TOKEN='opaquevalue5678'": "sensitive_assignment",
    }
    for text, rule in cases.items():
        assert rule in sec.find_secrets(text, contextual=True)
        assert rule not in sec.find_secrets(text), "default repo scan stays format-only"
        with pytest.raises(sec.SecretLeakError) as info:
            sec.assert_no_secrets({"note": text}, context="report")
        assert rule in str(info.value)


def test_secret_error_never_echoes_raw_mapping_keys(clean_secret_env: None) -> None:
    token = fake_token("hf")
    with pytest.raises(sec.SecretLeakError) as info:
        sec.assert_no_secrets({token: "plain value"}, context="report")
    message = str(info.value)
    assert token not in message
    assert sec.REDACTED in message
    findings = sec.scan_for_secrets({token: "plain value"})
    assert findings and all(token not in finding.location for finding in findings)


def test_configure_logging_redacts_pre_existing_handlers(clean_secret_env: None) -> None:
    token = fake_token("hf")
    stream = io.StringIO()
    existing = logging.StreamHandler(stream)
    root = logging.getLogger()
    root.addHandler(existing)
    try:
        sec.configure_logging("INFO", stream=io.StringIO())
        logging.getLogger("ddsp.pre-existing").info("uploading with %s", token)
    finally:
        root.removeHandler(existing)
        for handler in list(root.handlers):
            if getattr(handler, "_ddsp_auto_trainer_redacting", False):
                root.removeHandler(handler)
    output = stream.getvalue()
    assert token not in output
    assert sec.REDACTED in output


def test_symlinked_temp_targets_are_rejected(tmp_path: Path) -> None:
    victim = tmp_path / "victim.json"
    victim.write_text("keep", encoding="utf-8")
    target = tmp_path / "out" / "report.json"
    target.parent.mkdir()
    target.symlink_to(victim)
    with pytest.raises(sec.PathTraversalError, match="symlink"):
        sec.dump_json_safely({"ok": 1}, target)
    assert victim.read_text(encoding="utf-8") == "keep"

    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(real_parent, target_is_directory=True)
    with pytest.raises(sec.PathTraversalError, match="symlink"):
        sec.dump_json_safely({"ok": 1}, linked_parent / "nested.json")
    assert not (real_parent / "nested.json").exists()


def test_dump_json_safely(tmp_path: Path, clean_secret_env: None) -> None:
    target = sec.dump_json_safely({"b": 1, "a": "中文"}, tmp_path / "out" / "x.json")
    assert target.read_text(encoding="utf-8") == '{\n  "a": "中文",\n  "b": 1\n}\n'
    with pytest.raises(sec.SecretLeakError):
        sec.dump_json_safely({"note": fake_token("github")}, tmp_path / "y.json")
    assert not (tmp_path / "y.json").exists()


# ---------------------------------------------------------------------------
# Kaggle private-only policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["kaggle", "datasets", "create", "-p", "dir", "-u"],
        ["kaggle", "datasets", "create", "--public"],
        ["kaggle", "datasets", "create", "--public=true"],
        ["kaggle", "datasets", "create", "--pub"],
        ["kaggle", "datasets", "create", "--publi"],
        ["kaggle", "datasets", "create", "-qu"],
        ["kaggle", "datasets", "create", "-uq"],
        ["kaggle", "datasets", "create", "-U"],
    ],
)
def test_private_cli_args_reject_public_flags(argv: list[str]) -> None:
    with pytest.raises(sec.PrivacyPolicyError):
        sec.assert_private_cli_args(argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["kaggle", "datasets", "create", "-p", "/tmp/stage", "--dir-mode", "zip", "-q"],
        ["kaggle", "datasets", "version", "-p", "stage", "-m", "new data", "-r", "zip"],
        ["kaggle", "kernels", "push", "-p", "kernel", "--accelerator", "NvidiaTeslaT4", "-t", "600"],
        ["kaggle", "datasets", "create", "--path", "stage"],
    ],
)
def test_private_cli_args_allow_normal_usage(argv: list[str]) -> None:
    sec.assert_private_cli_args(argv)


def test_kernel_metadata_must_be_strictly_private(clean_secret_env: None) -> None:
    good = {"id": "owner/kernel", "title": "kernel", "code_file": "run.py", "is_private": True}
    sec.assert_kernel_metadata_private(good)
    for bad in (
        {k: v for k, v in good.items() if k != "is_private"},
        {**good, "is_private": False},
        {**good, "is_private": "true"},
        {**good, "is_private": 1},
        {**good, "isPrivate": True},
        {**good, "public": False},
    ):
        with pytest.raises(sec.PrivacyPolicyError):
            sec.assert_kernel_metadata_private(bad)
    with pytest.raises(sec.SecretLeakError):
        sec.assert_kernel_metadata_private({**good, "title": f"run {fake_token('kaggle_new')}"})


def test_metadata_files_are_reparsed_strictly(tmp_path: Path, clean_secret_env: None) -> None:
    kernel = tmp_path / "kernel-metadata.json"
    kernel.write_text('{"id": "o/k", "is_private": true}', encoding="utf-8")
    assert sec.assert_kernel_metadata_file_private(kernel)["is_private"] is True
    kernel.write_text('{"id": "o/k", "is_private": true, "is_private": false}', encoding="utf-8")
    with pytest.raises(sec.SecurityPolicyError, match="duplicate"):
        sec.assert_kernel_metadata_file_private(kernel)
    kernel.write_text('{"id": "o/k", "is_private": true, "x": NaN}', encoding="utf-8")
    with pytest.raises(sec.SecurityPolicyError):
        sec.assert_kernel_metadata_file_private(kernel)
    dataset = tmp_path / "dataset-metadata.json"
    dataset.write_text(
        json.dumps({"id": "o/d", "title": "t", "licenses": [{"name": "other"}]}), encoding="utf-8"
    )
    sec.assert_dataset_metadata_file_private(dataset)


@pytest.mark.parametrize(
    "key,value", [("isPrivate", False), ("public", True), ("isPrivate", True), ("visibility", "public")]
)
def test_dataset_metadata_rejects_visibility_keys(key: str, value: Any) -> None:
    with pytest.raises(sec.PrivacyPolicyError):
        sec.assert_dataset_metadata_private({"id": "o/d", "title": "t", key: value})


# ---------------------------------------------------------------------------
# Paths & archives
# ---------------------------------------------------------------------------


def test_ensure_within(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "a").mkdir(parents=True)
    assert sec.ensure_within(root, "a/b.txt") == (root / "a" / "b.txt").resolve()
    assert sec.ensure_within(root, root) == root.resolve()
    for bad in ("../x", "a/../../x", str(tmp_path / "elsewhere"), "/etc/passwd"):
        with pytest.raises(sec.PathTraversalError):
            sec.ensure_within(root, bad)
    with pytest.raises(sec.PathTraversalError):
        sec.ensure_within(root, "a\x00b")


def test_ensure_within_follows_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(sec.PathTraversalError):
        sec.ensure_within(root, "link/secret.txt")


@pytest.mark.parametrize("name", ["", "/abs/x", "C:/x", "a/../b", "..", "a\\b", "a\x00b", "./.."])
def test_validate_relative_posix_path_rejects(name: str) -> None:
    with pytest.raises(sec.PathTraversalError):
        sec.validate_relative_posix_path(name)


def test_validate_relative_posix_path_normalises() -> None:
    assert str(sec.validate_relative_posix_path("./a//b/./c.txt")) == "a/b/c.txt"
    assert str(sec.safe_join(Path("/r"), "x", "y.txt")).endswith("x/y.txt")


def _zip(path: Path, entries: dict[str, bytes], *, symlink: str | None = None) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate names on purpose
        with zipfile.ZipFile(path, "w") as zf:
            for name, data in entries.items():
                zf.writestr(name, data)
            if symlink is not None:
                info = zipfile.ZipInfo(symlink)
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(info, "/etc/passwd")
    return path


def test_safe_extract_zip_extracts_only_requested_members(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "a.zip", {"pkg/": b"", "pkg/model.ckpt": b"weights", "pkg/readme.txt": b"hi"})
    expected = {"pkg/model.ckpt": (sec.sha256_bytes(b"weights"), 7)}
    out = sec.safe_extract_zip(
        archive, tmp_path / "dest", {"pkg/model.ckpt": "pretrain/v/model"}, expected=expected
    )
    target = tmp_path / "dest" / "pretrain" / "v" / "model"
    assert out == {"pkg/model.ckpt": target.resolve()}
    assert target.read_bytes() == b"weights"
    assert not (tmp_path / "dest" / "pkg").exists()
    assert not list((tmp_path / "dest").rglob("*.part"))


@pytest.mark.parametrize(
    "entries,symlink",
    [
        ({"ok.txt": b"x", "../evil.txt": b"x"}, None),
        ({"ok.txt": b"x", "/abs/evil.txt": b"x"}, None),
        ({"ok.txt": b"x", "dir\\evil.txt": b"x"}, None),
        ({"ok.txt": b"x"}, "link"),
    ],
)
def test_safe_extract_zip_rejects_malicious_archives(
    tmp_path: Path, entries: dict[str, bytes], symlink: str | None
) -> None:
    archive = _zip(tmp_path / "evil.zip", entries, symlink=symlink)
    with pytest.raises(sec.UnsafeArchiveError):
        sec.safe_extract_zip(archive, tmp_path / "dest", {"ok.txt": "pretrain/x/ok.txt"})
    assert not (tmp_path / "evil.txt").exists()


def test_safe_extract_zip_rejects_duplicates_missing_and_bad_destinations(tmp_path: Path) -> None:
    dup = tmp_path / "dup.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(dup, "w") as zf:
            zf.writestr("a.txt", b"1")
            zf.writestr("a.txt", b"2")
    with pytest.raises(sec.UnsafeArchiveError, match="duplicate"):
        sec.safe_extract_zip(dup, tmp_path / "d1", {"a.txt": "pretrain/x/a.txt"})
    archive = _zip(tmp_path / "ok.zip", {"a.txt": b"abc"})
    with pytest.raises(sec.UnsafeArchiveError, match="missing"):
        sec.safe_extract_zip(archive, tmp_path / "d2", {"b.txt": "pretrain/x/b.txt"})
    with pytest.raises(sec.PathTraversalError):
        sec.safe_extract_zip(archive, tmp_path / "d3", {"a.txt": "../outside.txt"})
    with pytest.raises(sec.UnsafeArchiveError):
        sec.safe_extract_zip(archive, tmp_path / "d4", {"a.txt": "pretrain/x/a.txt"}, max_total_bytes=2)
    with pytest.raises(sec.IntegrityError):
        sec.safe_extract_zip(
            archive, tmp_path / "d5", {"a.txt": "pretrain/x/a.txt"}, expected={"a.txt": ("0" * 64, 3)}
        )
    assert [p for p in (tmp_path / "d5").rglob("*") if p.is_file()] == [], (
        "no partial/unverified file may remain"
    )


def _tar(path: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(path, "w") as handle:
        for info, payload in entries:
            handle.addfile(info, io.BytesIO(payload) if payload is not None else None)
    return path


def test_safe_extract_tar_extracts_a_full_tree_without_temp_leftovers(tmp_path: Path) -> None:
    def entry(name: str, data: bytes) -> tuple[tarfile.TarInfo, bytes]:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mode = 0o644
        return info, data

    archive = _tar(
        tmp_path / "tree.tar",
        [entry("pkg/model.py", b"x = 1\n"), entry("pkg/sub/config.json", b"{}\n")],
    )
    out = sec.safe_extract_tar(archive, tmp_path / "dest")
    assert (tmp_path / "dest" / "pkg" / "model.py").read_bytes() == b"x = 1\n"
    assert (tmp_path / "dest" / "pkg" / "sub" / "config.json").read_bytes() == b"{}\n"
    assert sorted(out) == ["pkg/model.py", "pkg/sub/config.json"]
    assert not list((tmp_path / "dest").rglob("*.tmp")), "exclusive temp files must be renamed away"


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "char_device", "fifo"])
def test_safe_extract_tar_rejects_links_and_special_files(tmp_path: Path, kind: str) -> None:
    info = tarfile.TarInfo("pkg/evil")
    info.size = 0
    info.mode = 0o644
    if kind == "symlink":
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
    elif kind == "hardlink":
        info.type = tarfile.LNKTYPE
        info.linkname = "pkg/model.py"
    elif kind == "char_device":
        info.type = tarfile.CHRTYPE
        info.devmajor, info.devminor = 1, 3
    else:
        info.type = tarfile.FIFOTYPE
    archive = _tar(tmp_path / f"{kind}.tar", [(info, None)])
    with pytest.raises(sec.UnsafeArchiveError):
        sec.safe_extract_tar(archive, tmp_path / f"dest-{kind}")
    assert not (tmp_path / f"dest-{kind}" / "pkg").exists()


def test_safe_extract_tar_rejects_canonical_name_collisions(tmp_path: Path) -> None:
    def entry(name: str, data: bytes) -> tuple[tarfile.TarInfo, bytes]:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mode = 0o644
        return info, data

    archive = _tar(
        tmp_path / "collision.tar",
        [entry("pkg/model.py", b"first"), entry("pkg/./model.py", b"second")],
    )
    with pytest.raises(sec.UnsafeArchiveError, match="collide"):
        sec.safe_extract_tar(archive, tmp_path / "dest")
    assert not (tmp_path / "dest" / "pkg").exists()


def test_load_json_strict_rejects_oversized_file_without_allocating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "big.json"
    target.write_bytes(b'{"a": 1}' + b" " * 4096)
    with pytest.raises(sec.SecurityPolicyError, match="larger"):
        sec.load_json_strict(target, max_bytes=1024)
    # Even if the stat-reported size lies, the bounded read stops at max_bytes + 1.
    real_stat = Path.stat

    def lying_stat(self: Path, *args: object, **kwargs: object) -> object:
        if self == target:
            return type("Stat", (), {"st_size": 10})()
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", lying_stat)
    with pytest.raises(sec.SecurityPolicyError, match="larger"):
        sec.load_json_strict(target, max_bytes=1024)


def test_verify_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"payload")
    digest = sec.sha256_bytes(b"payload")
    assert sec.verify_sha256(path, digest, expected_size=7) == digest
    with pytest.raises(sec.IntegrityError):
        sec.verify_sha256(path, "0" * 64)
    with pytest.raises(sec.IntegrityError):
        sec.verify_sha256(path, digest, expected_size=8)
    with pytest.raises(sec.IntegrityError):
        sec.verify_sha256(path, "not-a-hash")


# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------

PROJECT_CONFIGS = sorted((REPO_ROOT / "configs" / "projects").glob("*.yaml"))


def _template() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "projects" / "template.yaml").read_text(encoding="utf-8"))


def _set(data: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    out = copy.deepcopy(data)
    node = out
    *parents, leaf = dotted.split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value
    return out


def test_project_configs_exist() -> None:
    names = {path.stem for path in PROJECT_CONFIGS}
    assert {"template", "smoke_test"} <= names
    assert len(names) >= 3


def test_kaggle_requirements_lock_is_pinned_and_covers_ddsp_svc_imports(repo_root: Path) -> None:
    in_file = repo_root / "configs" / "kaggle_requirements.in"
    lock_file = repo_root / "configs" / "kaggle_requirements.lock.txt"

    def pins(path: Path) -> dict[str, str]:
        found: dict[str, str] = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith("--"):
                continue
            name, sep, version = line.partition("==")
            assert sep and version, f"unpinned requirement in {path.name}: {raw!r}"
            found[name.lower()] = version.split(";", 1)[0].strip()
        return found

    assert in_file.is_file() and lock_file.is_file()
    locked = pins(lock_file)
    assert set(pins(in_file)) <= set(locked)
    # Import-time deps of the pinned DDSP-SVC 6.3 commit that the Kaggle image
    # does not guarantee (see configs/kaggle_requirements.in).
    for name in ("praat-parselmouth", "torchcrepe", "resampy", "pyworld", "setuptools"):
        assert name in locked, f"{name} missing from the Kaggle lock"
    # pyworld 0.3.5 imports pkg_resources, which setuptools>=82 removed.
    assert int(locked["setuptools"].split(".")[0]) < 82


@pytest.mark.parametrize("path", PROJECT_CONFIGS, ids=lambda p: p.stem)
def test_every_project_config_validates(path: Path, repo_root: Path) -> None:
    project = cfg.load_project_config(path)
    assert project.kaggle.is_private is True
    assert project.kaggle.owner is None, "never commit Kaggle usernames; use KAGGLE_USERNAME"
    assert project.audio.sampling_rate == 44100
    assert project.audio.output_subtype == "PCM_16"
    assert project.audio.min_duration_sec >= 2.5
    assert project.audio.max_duration_sec >= 2 * project.audio.min_duration_sec
    assert project.data.duration <= project.audio.min_duration_sec - 0.5
    assert project.ddsp_svc.commit == cfg.DDSP_SVC_LOCKED_COMMIT
    assert project.train.amp_dtype in {"fp16", "fp32"}
    assert project.data.f0_max >= 1100 and project.model.use_pitch_aug
    resolved = cfg.resolve_paths(project, repo_root)
    assert resolved.work_dir.is_relative_to(repo_root / "runs")
    assert len(project.fingerprint()) == 64


@pytest.mark.parametrize(
    "dotted,value,fragment",
    [
        ("audio.min_duration_sec", 2.0, "audio.min_duration_sec"),
        ("audio.sampling_rate", 48000, "audio.sampling_rate"),
        ("audio.output_subtype", "FLOAT", "audio.output_subtype"),
        ("audio.max_duration_sec", 4.0, "max_duration_sec"),
        ("audio.keep_silence_ms", 200, "keep_silence_ms"),
        ("audio.extensions", ["wav", "exe"], "audio.extensions"),
        ("split.val_count", {}, "split.val_count"),
        ("split.val_count", {"../en": 5}, "split.val_count"),
        ("split.val_count", {"en": 0}, "split.val_count"),
        ("split.val_count", {"en": 501, "ja": 500}, "split.val_count"),
        ("kaggle.is_private", False, "kaggle.is_private"),
        ("kaggle.is_private", "true", "kaggle.is_private"),
        ("kaggle.is_private", 1, "kaggle.is_private"),
        ("kaggle.dataset_slug", "Bad_Slug", "kaggle.dataset_slug"),
        ("kaggle.owner", "bad owner!", "kaggle.owner"),
        ("train.amp_dtype", "bf16", "train.amp_dtype"),
        ("train.milestones", [2000, 1000], "milestones"),
        ("train.milestones", [], "milestones"),
        ("train.milestones", [30000], "milestones"),
        ("train.max_wall_minutes", 720, "train.max_wall_minutes"),
        ("data.duration", 2.4, "data.duration"),
        ("ddsp_svc.commit", "main", "ddsp_svc.commit"),
        ("ddsp_svc.branch", "master", "ddsp_svc.branch"),
        ("ddsp_svc.repo_url", "https://github.com/someone/DDSP-SVC.git", "ddsp_svc.repo_url"),
        ("paths.work_dir", "outputs/x", "paths.work_dir"),
        ("paths.work_dir", "../runs/x", "paths.work_dir"),
        ("paths.work_dir", "/tmp/runs/x", "paths.work_dir"),
        ("paths.work_dir", "runs", "paths.work_dir"),
        ("paths.raw_audio_dir", "data/../../etc", "paths.raw_audio_dir"),
        ("project.name", "Bad Name!", "project.name"),
        ("model.n_spk", 2, "model.n_spk"),
        ("qc.f0_floor_hz", 1200.0, "qc"),
        ("audio.min_duraton_sec", 3.0, "audio.min_duraton_sec"),
        ("unexpected_top_level", 1, "unexpected_top_level"),
    ],
)
def test_invalid_configs_are_rejected(dotted: str, value: Any, fragment: str) -> None:
    with pytest.raises(cfg.ConfigError) as info:
        cfg.parse_project_config(_set(_template(), dotted, value), source="mutated.yaml")
    assert fragment in str(info.value)


def test_config_secrets_are_rejected_without_echo(tmp_path: Path, clean_secret_env: None) -> None:
    token = fake_token("hf")
    for mutated in (
        _set(_template(), "project.description", f"uses {token}"),
        _set(_template(), "kaggle.api_key", "opaque-value-123"),
        _set(_template(), "train.hf_token", token),
    ):
        path = tmp_path / "secret.yaml"
        path.write_text(yaml.safe_dump(mutated), encoding="utf-8")
        with pytest.raises(cfg.ConfigError) as info:
            cfg.load_project_config(path)
        assert token not in str(info.value) and "opaque-value-123" not in str(info.value)
        assert "credential" in str(info.value)


def test_validation_errors_never_echo_input_values() -> None:
    marker = "Very Distinctive Input Value!"  # not a valid project name
    with pytest.raises(cfg.ConfigError) as info:
        cfg.parse_project_config(_set(_template(), "project.name", marker), source="x.yaml")
    assert marker not in str(info.value)
    # Even direct pydantic validation hides inputs (hide_input_in_errors=True).
    with pytest.raises(ValidationError) as raw:
        cfg.ProjectConfig.model_validate(_set(_template(), "project.description", marker * 30))
    assert marker not in str(raw.value)


def test_load_project_config_rejects_bad_files(tmp_path: Path) -> None:
    (tmp_path / "c.json").write_text("{}", encoding="utf-8")
    with pytest.raises(cfg.ConfigError):
        cfg.load_project_config(tmp_path / "c.json")
    (tmp_path / "c.yaml").write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(cfg.ConfigError):
        cfg.load_project_config(tmp_path / "c.yaml")
    (tmp_path / "d.yaml").write_text("a: [unclosed\n", encoding="utf-8")
    with pytest.raises(cfg.ConfigError):
        cfg.load_project_config(tmp_path / "d.yaml")
    (tmp_path / "e.yaml").write_text("!!python/object/apply:os.system ['echo hi']\n", encoding="utf-8")
    with pytest.raises(cfg.ConfigError):
        cfg.load_project_config(tmp_path / "e.yaml")


def test_resolve_paths_contains_outputs(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    project = cfg.parse_project_config(_template())
    resolved = cfg.resolve_paths(project, root)
    assert resolved.work_dir == (root / "runs" / "myvoice").resolve()
    assert resolved.dataset_dir == resolved.work_dir / "dataset"
    assert resolved.raw_audio_dir == (root / "data" / "raw" / "myvoice").resolve()
    assert cfg.find_repo_root(root / "configs") == root.resolve()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / "runs").mkdir()
    (root / "runs" / "myvoice").symlink_to(outside, target_is_directory=True)
    with pytest.raises(sec.PathTraversalError):
        cfg.resolve_paths(project, root)
    with pytest.raises(cfg.ConfigError):
        cfg.find_repo_root(tmp_path)


def test_resolve_paths_rejects_symlinked_runs_root(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    outside = tmp_path / "outside-runs"
    outside.mkdir()
    (root / "runs").symlink_to(outside, target_is_directory=True)
    with pytest.raises(sec.PathTraversalError, match="runs/"):
        cfg.resolve_paths(cfg.parse_project_config(_template()), root)


def test_val_store_dtype_is_explicit_and_independent() -> None:
    project = cfg.parse_project_config(_template())
    assert project.train.store_dtype == "fp16"
    assert project.train.val_store_dtype == "fp32"
    changed = cfg.parse_project_config(_set(_template(), "train.val_store_dtype", "fp16"))
    assert changed.train.val_store_dtype == "fp16"
    assert changed.fingerprint() != project.fingerprint()
    with pytest.raises(cfg.ConfigError):
        cfg.parse_project_config(_set(_template(), "train.val_store_dtype", "bf16"))


def test_cli_owner_falls_back_to_the_authenticated_kaggle_cli(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ddsp_auto_trainer import cli

    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)

    class FakeClient:
        def authenticated_owner(self) -> str:
            return "alice"

    monkeypatch.setattr(cli, "KaggleClient", lambda: FakeClient())
    context = cli._load_context(repo_root / "configs" / "projects" / "template.yaml")
    assert cli._owner(context) == "alice"


def test_resolve_kaggle_owner() -> None:
    project = cfg.parse_project_config(_template())
    with pytest.raises(cfg.ConfigError):
        cfg.resolve_kaggle_owner(project.kaggle, environ={})
    assert cfg.resolve_kaggle_owner(project.kaggle, environ={"KAGGLE_USERNAME": "someone"}) == "someone"
    with pytest.raises(cfg.ConfigError):
        cfg.resolve_kaggle_owner(project.kaggle, environ={"KAGGLE_USERNAME": "bad name"})
    explicit = cfg.parse_project_config(_set(_template(), "kaggle.owner", "configured"))
    assert cfg.resolve_kaggle_owner(explicit.kaggle, environ={"KAGGLE_USERNAME": "env"}) == "configured"


def test_fingerprint_changes_with_content() -> None:
    a = cfg.parse_project_config(_template())
    b = cfg.parse_project_config(_template())
    c = cfg.parse_project_config(_set(_template(), "train.lr", 0.0001))
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()


def test_stella_config_uses_trilingual_validation_and_early_milestones(repo_root: Path) -> None:
    stella = cfg.load_project_config(repo_root / "configs" / "projects" / "stella.yaml")
    assert stella.split.val_count == {"zh": 5, "ja": 4, "en": 5}
    assert stella.train.interval_val == 200
    assert stella.train.milestones == (200, 400, 600, 800, 1000, 1200)
    assert stella.train.max_steps == 1200


def test_fingerprint_matches_the_pre_colab_state_and_ignores_scheduling(
    repo_root: Path,
) -> None:
    """Existing runs/smoke_test/state.json must keep matching across the backend migration."""
    path = repo_root / "configs" / "projects" / "smoke_test.yaml"
    base = cfg.load_project_config(path)
    expected = "2b296c07aba72baa4de048e76ade26f19f684f5e9a69be3a099ee32e023f0f13"
    assert base.fingerprint() == expected
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    kaggle_raw = copy.deepcopy(raw)
    kaggle_raw["backend"] = "kaggle"
    assert cfg.parse_project_config(kaggle_raw).fingerprint() == expected
    budget_raw = copy.deepcopy(raw)
    budget_raw["colab"]["cu_budget"]["max_run_cu"] = 1.0
    assert cfg.parse_project_config(budget_raw).fingerprint() == expected


def test_cli_validate_config(repo_root: Path, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from ddsp_auto_trainer.cli import app

    runner = CliRunner()
    result = runner.invoke(
        app, ["validate-config", str(repo_root / "configs" / "projects" / "template.yaml")]
    )
    assert result.exit_code == 0, result.output
    assert "OK myvoice" in result.output
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(_set(_template(), "kaggle.is_private", False)), encoding="utf-8")
    result = runner.invoke(app, ["validate-config", str(bad)])
    assert result.exit_code == 2
    assert runner.invoke(app, ["version"]).exit_code == 0


def test_cli_validate_config_checks_the_pretrain_manifest(repo_root: Path, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from ddsp_auto_trainer.cli import app

    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    shutil.copy(repo_root / "configs" / "pretrain_manifest.yaml", root / "configs" / "pretrain_manifest.yaml")
    incompatible = root / "configs" / "projects" / "bad.yaml"
    incompatible.parent.mkdir(parents=True)
    data = _set(_template(), "model.n_chans", 8)
    incompatible.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = CliRunner().invoke(app, ["validate-config", str(incompatible)])
    assert result.exit_code == 2
    assert "incompatible" in result.output.lower()


def test_cli_preprocess_spec_uses_val_store_dtype(repo_root: Path) -> None:
    from ddsp_auto_trainer import audio_pipeline
    from ddsp_auto_trainer.cli import _load_context, _requirements
    from ddsp_auto_trainer.remote import common

    context = _load_context(repo_root / "configs" / "projects" / "template.yaml")
    requirements = _requirements(context)
    assert requirements["preprocess"]["store_dtype_train"] == "fp16"
    assert requirements["preprocess"]["store_dtype_val"] == "fp32"
    assert requirements["preprocess"]["workers"] >= 1
    assert requirements["pretrain_paths"]["vocoder_type"] == "nsf-hifigan"
    # The local builder and the remote extractor must agree on the manifest filename.
    assert audio_pipeline.MANIFEST_NAME == common.DATASET_MANIFEST_NAME == "dataset_manifest.json"


# ---------------------------------------------------------------------------
# Repository hygiene (never commit secrets, audio, weights, runs/)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_gitignore_blocks_sensitive_and_large_files(repo_root: Path) -> None:
    ignored = [
        ".env",
        ".env.local",
        "kaggle.json",
        "configs/kaggle.json",
        "access_token",
        ".kaggle/access_token",
        "data/raw/stella/a.wav",
        "x.flac",
        "y.mp3",
        "z.m4a",
        "song.ogg",
        "v.opus",
        "runs/stella/dataset/train/audio/a.wav",
        "runs/anything.txt",
        "model_0.pt",
        "m.ckpt",
        "ddsp6.3_6x512_6x1024.sf_dlc",
        "pytorch_model.bin",
        "pretrain/rmvpe/model.pt",
        ".DS_Store",
        "docs/.DS_Store",
        ".cache/ddsp-svc/x.py",
        "features.tar",
        "rmvpe.zip",
        "colab_sessions.json",
        "colab_sessions.json.recovery.json",
        "state/my_colab_sessions_v2.json",
        ".colab-cli-oauth-config.json",
        "home/.colab-cli-oauth-config.json",
        "application_default_credentials.json",
        ".config/gcloud/application_default_credentials.json",
        ".env.production",
    ]
    tracked = [
        "src/ddsp_auto_trainer/config.py",
        "configs/projects/stella.yaml",
        "tests/conftest.py",
        "uv.lock",
    ]
    for path in ignored:
        result = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=repo_root, check=False)
        assert result.returncode == 0, f"{path} must be gitignored"
    for path in tracked:
        result = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=repo_root, check=False)
        assert result.returncode == 1, f"{path} must NOT be gitignored"


def test_business_code_has_no_hardcoded_voice_paths_or_users(repo_root: Path) -> None:
    pattern = re.compile(r"stella|/Users/|/home/[a-z]|C:\\\\Users", re.IGNORECASE)
    offenders = [
        f"{path.relative_to(repo_root)}:{lineno}"
        for path in sorted((repo_root / "src").rglob("*.py"))
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if pattern.search(line)
    ]
    assert offenders == []


def test_repository_text_files_contain_no_secrets(repo_root: Path) -> None:
    candidates = [repo_root / name for name in ("pyproject.toml", "AGENTS.md", ".gitignore", "uv.lock")]
    for folder in ("configs", "src", "tests", "docs"):
        candidates += [
            p
            for p in (repo_root / folder).rglob("*")
            if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".md", ".txt", ".json", ".toml", ".in"}
        ]
    findings = {
        str(path.relative_to(repo_root)): sec.find_secrets(
            path.read_text(encoding="utf-8", errors="ignore"), environ={}
        )
        for path in candidates
        if path.is_file()
    }
    assert {name: rules for name, rules in findings.items() if rules} == {}


# ---------------------------------------------------------------------------
# Colab backend config + Google/Colab secret redaction
# ---------------------------------------------------------------------------


def _without(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    out = copy.deepcopy(data)
    for key in keys:
        out.pop(key, None)
    return out


def test_backend_defaults_are_backward_compatible() -> None:
    legacy = _without(_template(), "backend", "colab")
    assert cfg.parse_project_config(legacy).backend == "kaggle"
    implicit = _without(_template(), "backend")
    parsed = cfg.parse_project_config(implicit)
    assert parsed.backend == "colab" and parsed.colab is not None
    explicit = _set(_template(), "backend", "kaggle")
    assert cfg.parse_project_config(explicit).backend == "kaggle"
    with pytest.raises(cfg.ConfigError, match="colab"):
        cfg.parse_project_config(_set(legacy, "backend", "colab"))
    with pytest.raises(cfg.ConfigError):
        cfg.parse_project_config(_set(_template(), "backend", "aws"))


def test_repo_configs_use_colab_and_keep_kaggle_standby() -> None:
    expected = {"smoke_test": (2.0, 8.0), "stella": (25.0, 120.0)}
    for path in PROJECT_CONFIGS:
        loaded = cfg.load_project_config(path)
        assert loaded.backend == "colab"
        assert loaded.colab is not None and loaded.kaggle.is_private is True
        assert loaded.colab.gpu_priority == ("L4", "T4")
        assert loaded.colab.remote_root.startswith("/content/")
        budget = loaded.colab.cu_budget
        assert budget.fail_on_active_orphans and budget.auto_stop_on_exit
        if path.stem in expected:
            assert (budget.max_run_cu, budget.max_project_cu) == expected[path.stem]


def test_colab_defaults() -> None:
    colab = cfg.ColabConfig(cu_budget={"max_run_cu": 1.0, "max_project_cu": 2.0})
    assert colab.auth == "oauth2" and colab.gpu_priority == ("L4", "T4") and colab.high_mem is False
    assert colab.chunk_size_mb == 16 and colab.exec_idle_timeout_seconds == 600
    assert colab.pretrain_source == "download"
    budget = colab.cu_budget
    assert budget.min_balance_cu == 5.0 and budget.max_alloc_retries == 1
    with pytest.raises(ValidationError):
        cfg.ColabConfig()  # the CU budget is mandatory


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("colab.auth", "password"),
        ("colab.gpu_priority", []),
        ("colab.gpu_priority", ["L4", "L4"]),
        ("colab.gpu_priority", ["V100"]),
        ("colab.gpu_priority", ["l4"]),
        ("colab.high_mem", "yes"),
        ("colab.remote_root", "/tmp/ddsp"),
        ("colab.remote_root", "/content"),
        ("colab.remote_root", "/content/"),
        ("colab.remote_root", "/content/../etc"),
        ("colab.remote_root", "content/ddsp"),
        ("colab.remote_root", "/content/a b"),
        ("colab.chunk_size_mb", 0),
        ("colab.chunk_size_mb", 65),
        ("colab.exec_idle_timeout_seconds", 30),
        ("colab.exec_idle_timeout_seconds", -1),
        ("colab.pretrain_source", "kaggle"),
        ("colab.session_prefix", "Bad_Prefix"),
        ("colab.unknown_key", 1),
        ("colab.cu_budget.max_run_cu", 0),
        ("colab.cu_budget.max_run_cu", 500.0),
        ("colab.cu_budget.min_balance_cu", -1),
        ("colab.cu_budget.max_alloc_retries", 9),
        ("colab.cu_budget.auto_stop_on_exit", False),
        ("colab.cu_budget.fail_on_active_orphans", "false"),
        ("colab.cu_budget.extra", 1),
    ],
)
def test_invalid_colab_configs_are_rejected(dotted: str, value: Any) -> None:
    with pytest.raises(cfg.ConfigError):
        cfg.parse_project_config(_set(_template(), dotted, value))


@pytest.mark.parametrize("value", [0, 60, 3600])
def test_colab_idle_timeout_accepts_zero_or_at_least_60(value: int) -> None:
    parsed = cfg.parse_project_config(_set(_template(), "colab.exec_idle_timeout_seconds", value))
    assert parsed.colab is not None and parsed.colab.exec_idle_timeout_seconds == value


def test_colab_fail_on_orphans_can_be_relaxed_explicitly() -> None:
    parsed = cfg.parse_project_config(_set(_template(), "colab.cu_budget.fail_on_active_orphans", False))
    assert parsed.colab is not None and parsed.colab.cu_budget.fail_on_active_orphans is False


# Assembled at runtime so the repository secret scan never sees a literal token.
_YA29 = "ya" + "29." + "a0AfH6SMBx" + "Q" * 30
_REFRESH = "1" + "//" + "0gLmN" + "x" * 30
_HF20 = "hf" + "_" + "A1b2C3d4E5f6G7h8I9j0"


@pytest.mark.parametrize(
    "text",
    [
        f"access token {_YA29} expires",
        f"refresh={_REFRESH}",
        f"Authorization header {_YA29}",
        f"hub token {_HF20} ok",
    ],
)
def test_google_oauth_and_short_hf_tokens_are_redacted(text: str, clean_secret_env: None) -> None:
    out = sec.redact(text)
    for token in (_YA29, _REFRESH, _HF20):
        assert token not in out
    assert sec.REDACTED in out
    assert sec.find_secrets(text)


@pytest.mark.parametrize(
    "text",
    [
        "X-Colab-Runtime-Proxy-Token: abc123opaquevalue",
        '{"colab-runtime-proxy-token": "abc123opaquevalue"}',
        "colab_runtime_proxy_token=abc123opaquevalue",
        r"{\"colab-runtime-proxy-token\": \"abc123opaquevalue\"}",
        "https://example.test/api?a=1&colab-runtime-proxy-token=abc123opaquevalue&b=2",
        "colab-runtime-proxy-token%3Dabc123opaquevalue&next=1",
    ],
)
def test_colab_runtime_proxy_token_is_redacted(text: str, clean_secret_env: None) -> None:
    out = sec.redact(text)
    assert "abc123opaquevalue" not in out and sec.REDACTED in out


def test_colab_env_tokens_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "opaque-hf-colab-value")
    monkeypatch.setenv("COLAB_RUNTIME_PROXY_TOKEN", "opaque-proxy-value")
    out = sec.redact("a opaque-hf-colab-value b opaque-proxy-value")
    assert "opaque" not in out


def test_benign_colab_text_is_not_redacted(clean_secret_env: None) -> None:
    text = "[colab] No active sessions found on server. ratio 1//2 path /content/ddsp hf_model pc_nsf_hifigan"
    assert sec.redact(text) == text


def test_google_tokens_in_config_are_rejected(clean_secret_env: None) -> None:
    with pytest.raises(cfg.ConfigError) as excinfo:
        cfg.parse_project_config(_set(_template(), "project.description", f"note {_YA29}"))
    assert _YA29 not in str(excinfo.value)
