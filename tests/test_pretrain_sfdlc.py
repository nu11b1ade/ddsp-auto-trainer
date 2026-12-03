"""``.sf_dlc`` audit/unpack, safe deserialisation, Unit2Wav strict compatibility, asset fetch /
install / staging. Offline by default; ``integration`` tests use the pinned DDSP-SVC checkout and
the real SVCFusion ``.sf_dlc`` when they are present locally (auto-skip otherwise)."""

from __future__ import annotations

import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import textwrap
import zipfile
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from conftest import DDSP_SVC_COMMIT, REPO_ROOT
from ddsp_auto_trainer import cli
from ddsp_auto_trainer import kaggle_client as kc
from ddsp_auto_trainer import pretrain as pt
from ddsp_auto_trainer import security as sec
from ddsp_auto_trainer.config import ConfigError, load_project_config
from ddsp_auto_trainer.remote import builder

OFFICIAL_DIR = Path(os.environ.get("DDSP_SVC_DIR", REPO_ROOT / ".cache" / "ddsp-svc" / DDSP_SVC_COMMIT))
DOWNLOADS = REPO_ROOT / ".cache" / "pretrain" / "downloads"
REAL_SFDLC = DOWNLOADS / "ddsp6.3_6x512_6x1024" / "ddsp6.3_6x512_6x1024.sf_dlc"
HAS_GIT = shutil.which("git") is not None
needs_git = pytest.mark.skipif(not HAS_GIT, reason="git not available")
needs_official = pytest.mark.skipif(
    not (OFFICIAL_DIR / ".git").exists(),
    reason="pinned DDSP-SVC checkout not present (.cache/ddsp-svc/<commit>)",
)

TINY = pt.Unit2WavSpec(
    sampling_rate=44100,
    block_size=512,
    win_length=2048,
    n_unit=16,
    n_spk=1,
    use_norm=True,
    use_attention=False,
    use_pitch_aug=True,
    out_dims=8,
    n_aux_layers=1,
    n_aux_chans=12,
    n_layers=1,
    n_chans=12,
)
TINY_MEL = pt.VocoderMelSpec(
    sampling_rate=44100, num_mels=8, n_fft=2048, win_size=2048, hop_size=512, fmin=40, fmax=16000
)
OVERRIDES = {"model.n_aux_chans": 12, "model.n_aux_layers": 1, "model.n_chans": 12, "model.n_layers": 1}
META = {"version": "v1", "type": "pretrain", "attrs": {"model": "ddsp6.3"}}
META_YAML = "official: true\ntitle: tiny test\nvec: contentvec768l12tta2x\nsize: 1x12 1x12"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class TinyUnit2Wav(torch.nn.Module):
    """Stand-in honouring the official Unit2Wav conventions (ddsp_model.* config buffers)."""

    def __init__(self, spec: pt.Unit2WavSpec = TINY, *, nan: bool = False) -> None:
        super().__init__()
        self.ddsp_model = torch.nn.Module()
        self.ddsp_model.register_buffer("sampling_rate", torch.tensor(spec.sampling_rate))
        self.ddsp_model.register_buffer("block_size", torch.tensor(spec.block_size))
        self.ddsp_model.register_buffer("win_length", torch.tensor(spec.win_length))
        self.ddsp_model.register_buffer("window", torch.hann_window(spec.win_length))
        self.ddsp_model.unit2ctrl = torch.nn.Linear(spec.n_unit, spec.n_aux_chans)
        self.reflow_model = torch.nn.Linear(spec.n_aux_chans, spec.out_dims)
        self.nan = nan

    def forward(self, units, f0, volume, aug_shift=None, vocoder=None, gt_spec=None, infer=True, **kwargs):
        mel = self.reflow_model(torch.tanh(self.ddsp_model.unit2ctrl(units)))
        if self.nan:
            mel = mel * float("nan")
        if not infer:
            return torch.nn.functional.mse_loss(mel, gt_spec), mel.pow(2).mean()
        return mel


class FakeMel:
    def __init__(self, spec: pt.Unit2WavSpec = TINY) -> None:
        self.spec = spec

    def extract(self, audio: torch.Tensor, sample_rate: int = 0, keyshift: float = 0) -> torch.Tensor:
        return torch.zeros(audio.shape[0], audio.shape[-1] // self.spec.block_size, self.spec.out_dims)


def tiny_state_dict(seed: int = 0, spec: pt.Unit2WavSpec = TINY) -> OrderedDict[str, torch.Tensor]:
    torch.manual_seed(seed)
    return OrderedDict(TinyUnit2Wav(spec).state_dict())


def make_payload(state: dict[str, torch.Tensor], **changes: Any) -> dict[str, Any]:
    files: dict[str, Any] = {
        "config.yaml": "".join(f"{k}: {v}\n" for k, v in sorted(OVERRIDES.items())),
        "meta.yaml": META_YAML,
        "model_0.pt": {"global_step": 0, "model": state},
    }
    payload: dict[str, Any] = {"meta": json.loads(json.dumps(META)), "files": files}
    for key, value in changes.items():
        target, _, name = key.partition("__")
        (payload if target == "top" else payload[target])[name] = value
    return payload


def expectation(n_tensors: int, spec: pt.Unit2WavSpec = TINY) -> pt.SfDlcExpectation:
    return pt.SfDlcExpectation(
        meta_version="v1",
        meta_type="pretrain",
        meta_model="ddsp6.3",
        vec="contentvec768l12tta2x",
        model_entry="model_0.pt",
        n_tensors=n_tensors,
        config_overrides=OVERRIDES,
        unit2wav=spec,
    )


def base_spec(path: Path, n_tensors: int) -> pt.BaseModelSpec:
    return pt.BaseModelSpec(
        source=pt.HuggingFaceSource(
            kind="huggingface", repo_id="test/tiny", revision="a" * 40, filename=path.name
        ),
        sha256=sec.sha256_file(path),
        size=path.stat().st_size,
        sha256_provenance="test",
        expected=expectation(n_tensors),
    )


def save_sfdlc(path: Path, payload: Any) -> Path:
    torch.save(payload, path)
    return path


def torch_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


def _s(text: str) -> bytes:
    raw = text.encode()
    return pickle.SHORT_BINUNICODE + bytes([len(raw)]) + raw


class _MakeDirs:
    """Pickles to a call of os.makedirs(marker): proves rejected pickles are never executed."""

    def __init__(self, marker: Path) -> None:
        self.marker = str(marker)

    def __reduce__(self) -> tuple[Any, ...]:
        return (os.makedirs, (self.marker,))


def make_opener(payloads: dict[str, Any], calls: list[str]) -> Callable[[str, float], io.BytesIO]:
    def opener(url: str, timeout: float) -> io.BytesIO:
        calls.append(url)
        payload = payloads[url]
        if isinstance(payload, list):
            payload = payload.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return io.BytesIO(payload)

    return opener


# ---------------------------------------------------------------------------
# Static pickle opcode audit
# ---------------------------------------------------------------------------


def test_audit_accepts_plain_state_dict(tmp_path: Path) -> None:
    path = tmp_path / "sd.pt"
    torch.save(tiny_state_dict(), path)
    report = sec.audit_torch_zip(path)
    assert set(report.pickle.globals_used) <= sec.TORCH_SAFE_GLOBALS
    assert report.n_storage_records == len(tiny_state_dict())
    assert report.to_dict()["pickle_globals"]


def test_malicious_reduce_is_rejected_before_any_execution(tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    path = tmp_path / "evil.pt"
    torch.save({"model": tiny_state_dict(), "payload": _MakeDirs(marker)}, path)
    with pytest.raises(sec.UnsafePickleError, match="forbidden global"):
        sec.audit_torch_zip(path)
    with pytest.raises(sec.UnsafePickleError):
        sec.safe_torch_load(path)
    assert not marker.exists()


@pytest.mark.parametrize(
    "stream",
    [
        # naive "last two strings" scanners see collections.OrderedDict here
        pickle.PROTO
        + b"\x04"
        + _s("os")
        + _s("system")
        + _s("collections")
        + _s("OrderedDict")
        + pickle.POP
        + pickle.POP
        + pickle.STACK_GLOBAL
        + pickle.EMPTY_TUPLE
        + pickle.REDUCE
        + pickle.STOP,
        pickle.PROTO
        + b"\x04"
        + _s("collections")
        + pickle.MEMOIZE
        + _s("OrderedDict")
        + pickle.MEMOIZE
        + _s("os")
        + pickle.MEMOIZE
        + _s("system")
        + pickle.MEMOIZE
        + pickle.POP * 4
        + pickle.BINGET
        + b"\x02"
        + pickle.BINGET
        + b"\x03"
        + pickle.STACK_GLOBAL
        + pickle.EMPTY_TUPLE
        + pickle.REDUCE
        + pickle.STOP,
        pickle.PROTO
        + b"\x04"
        + _s("os")
        + _s("system")
        + pickle.MARK
        + _s("collections")
        + _s("OrderedDict")
        + pickle.POP_MARK
        + pickle.STACK_GLOBAL
        + pickle.STOP,
        pickle.GLOBAL + b"torch\n_utils._rebuild_tensor_v2\n" + pickle.STOP,
        pickle.GLOBAL + b"builtins\neval\n" + pickle.STOP,
    ],
    ids=["pop-trick", "memo-trick", "mark-trick", "dotted-attr", "builtins-eval"],
)
def test_audit_resolves_globals_exactly(stream: bytes) -> None:
    with pytest.raises(sec.UnsafePickleError, match="forbidden global"):
        sec.audit_pickle_bytes(stream)


def test_audit_memo_resolution_accepts_safe_global() -> None:
    stream = (
        pickle.PROTO
        + b"\x04"
        + _s("collections")
        + pickle.MEMOIZE
        + _s("OrderedDict")
        + pickle.MEMOIZE
        + _s("os")
        + pickle.MEMOIZE
        + _s("system")
        + pickle.MEMOIZE
        + pickle.POP * 4
        + pickle.BINGET
        + b"\x00"
        + pickle.BINGET
        + b"\x01"
        + pickle.STACK_GLOBAL
        + pickle.EMPTY_TUPLE
        + pickle.REDUCE
        + pickle.STOP
    )
    assert sec.audit_pickle_bytes(stream).globals_used == ("collections.OrderedDict",)
    assert sec.audit_pickle_bytes(pickle.dumps(OrderedDict(a=1), protocol=2)).globals_used == (
        "collections.OrderedDict",
    )


@pytest.mark.parametrize(
    "stream,message",
    [
        (pickle.MARK + pickle.INST + b"os\nsystem\n" + pickle.STOP, "INST"),
        (pickle.MARK + pickle.GLOBAL + b"collections\nOrderedDict\n" + pickle.OBJ + pickle.STOP, "OBJ"),
        (
            pickle.PROTO
            + b"\x02"
            + pickle.GLOBAL
            + b"collections\nOrderedDict\n"
            + pickle.EMPTY_TUPLE
            + pickle.NEWOBJ
            + pickle.STOP,
            "NEWOBJ",
        ),
        (pickle.PROTO + b"\x02" + pickle.EXT1 + b"\x01" + pickle.STOP, "EXT1"),
        (pickle.PERSID + b"0\n" + pickle.STOP, "PERSID"),
        (pickle.dumps(bytearray(b"x"), protocol=5), "BYTEARRAY8"),
        (
            pickle.PROTO + b"\x02" + pickle.EMPTY_DICT + pickle.EMPTY_TUPLE + pickle.REDUCE + pickle.STOP,
            "REDUCE target",
        ),
        (pickle.dumps({"a": 1}, protocol=2) + b"junk", "trailing"),
        (pickle.dumps({"a": 1}, protocol=2)[:-1], "malformed"),
        (pickle.PROTO + b"\x02" + pickle.BINGET + b"\x05" + pickle.STOP, "unknown memo"),
    ],
)
def test_audit_rejects_forbidden_or_malformed_streams(stream: bytes, message: str) -> None:
    with pytest.raises(sec.UnsafePickleError, match=message):
        sec.audit_pickle_bytes(stream)


def test_audit_rejects_legacy_and_unexpected_archive_layouts(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.pt"
    torch.save(tiny_state_dict(), legacy, _use_new_zipfile_serialization=False)
    with pytest.raises(sec.UnsafePickleError, match="not a PyTorch zip"):
        sec.audit_torch_zip(legacy)
    good_pkl = pickle.dumps(OrderedDict(), protocol=2)
    layouts = {
        "torchscript-constants": {"a/data.pkl": good_pkl, "a/constants.pkl": good_pkl},
        "torchscript-code": {"a/data.pkl": good_pkl, "a/code/m.py": b"print(1)"},
        "two-prefixes": {"a/data.pkl": good_pkl, "b/data/0": b"x"},
        "no-data-pkl": {"a/version": b"3"},
        "traversal": {"a/data.pkl": good_pkl, "a/../../evil": b"x"},
    }
    for name, entries in layouts.items():
        with pytest.raises(sec.UnsafePickleError):
            sec.audit_torch_zip(torch_zip(tmp_path / f"{name}.pt", entries))


# ---------------------------------------------------------------------------
# .sf_dlc unpack & validation
# ---------------------------------------------------------------------------


def test_load_sf_dlc_roundtrip(tmp_path: Path) -> None:
    state = tiny_state_dict()
    path = save_sfdlc(tmp_path / "tiny.sf_dlc", make_payload(state))
    bundle = pt.load_sf_dlc(path, base_spec(path, len(state)))
    assert bundle.meta == META
    assert bundle.config_overrides == OVERRIDES
    assert bundle.meta_info["vec"] == "contentvec768l12tta2x"
    assert bundle.global_step == 0 and bundle.model_entry == "model_0.pt"
    assert bundle.n_tensors == len(state)
    assert bundle.state_dict_sha256 == pt.state_dict_digest(state)
    assert set(bundle.audit.pickle.globals_used) <= sec.TORCH_SAFE_GLOBALS


def test_load_sf_dlc_verifies_pinned_hash_and_size(tmp_path: Path) -> None:
    state = tiny_state_dict()
    path = save_sfdlc(tmp_path / "tiny.sf_dlc", make_payload(state))
    spec = base_spec(path, len(state))
    with pytest.raises(sec.IntegrityError):
        pt.load_sf_dlc(path, spec.model_copy(update={"sha256": "0" * 64}))
    with pytest.raises(sec.IntegrityError):
        pt.load_sf_dlc(path, spec.model_copy(update={"size": spec.size + 1}))


def _bad_payloads() -> dict[str, Callable[[OrderedDict[str, torch.Tensor]], Any]]:
    def nan_state(state: OrderedDict[str, torch.Tensor]) -> Any:
        broken = OrderedDict(state)
        key = next(k for k, v in broken.items() if v.is_floating_point() and v.dim() == 2)
        broken[key] = broken[key].clone().fill_(float("nan"))
        return make_payload(broken)

    return {
        "extra-top-level-key": lambda s: make_payload(s, top__extra=1),
        "wrong-model-type": lambda s: make_payload(s, meta__attrs={"model": "ddsp6.0"}),
        "wrong-meta-type": lambda s: make_payload(s, meta__type="finetune"),
        "wrong-vec": lambda s: make_payload(s, **{"files__meta.yaml": "vec: hubertsoft\n"}),
        "meta-yaml-not-mapping": lambda s: make_payload(s, **{"files__meta.yaml": "- a\n"}),
        "overrides-mismatch": lambda s: make_payload(s, **{"files__config.yaml": "model.n_chans: 512\n"}),
        "overrides-not-string": lambda s: make_payload(s, **{"files__config.yaml": {"model.n_chans": 12}}),
        "overrides-non-scalar": lambda s: make_payload(
            s, **{"files__config.yaml": "model.n_chans: [1, 2]\n"}
        ),
        "unexpected-file": lambda s: make_payload(s, **{"files__evil.py": "import os"}),
        "second-model-entry": lambda s: make_payload(
            s, **{"files__model_1.pt": {"global_step": 1, "model": s}}
        ),
        "missing-model-entry": lambda s: {
            **make_payload(s),
            "files": {"config.yaml": "", "meta.yaml": META_YAML},
        },
        "checkpoint-extra-key": lambda s: make_payload(
            s, **{"files__model_0.pt": {"global_step": 0, "model": s, "optimizer": {}}}
        ),
        "negative-step": lambda s: make_payload(s, **{"files__model_0.pt": {"global_step": -1, "model": s}}),
        "bool-step": lambda s: make_payload(s, **{"files__model_0.pt": {"global_step": True, "model": s}}),
        "non-tensor-value": lambda s: make_payload(OrderedDict([*list(s.items())[:-1], ("x", 1.0)])),
        "wrong-tensor-count": lambda s: make_payload(OrderedDict(list(s.items())[:-1])),
        "nan-tensor": nan_state,
        "not-a-dict": lambda s: [1, 2, 3],
    }


@pytest.mark.parametrize("case", sorted(_bad_payloads()))
def test_sf_dlc_structure_violations_are_rejected(case: str, tmp_path: Path) -> None:
    state = tiny_state_dict()
    payload = _bad_payloads()[case](state)
    with pytest.raises(pt.PretrainError):
        pt.validate_sf_dlc_payload(payload, expectation(len(state)))


def test_parse_dotted_yaml() -> None:
    assert pt.parse_dotted_yaml("model.n_chans: 1024\ndata.f0_max: 1100.0\n", what="x") == {
        "model.n_chans": 1024,
        "data.f0_max": 1100.0,
    }
    for bad in ("1bad.key: 1", "a..b: 1", "a: {b: 1}", "[1, 2]", "a: [unclosed"):
        with pytest.raises(pt.PretrainError):
            pt.parse_dotted_yaml(bad, what="x")


def test_export_model_checkpoint_roundtrip(tmp_path: Path) -> None:
    state = tiny_state_dict()
    path = save_sfdlc(tmp_path / "tiny.sf_dlc", make_payload(state))
    bundle = pt.load_sf_dlc(path, base_spec(path, len(state)))
    exported = pt.export_model_checkpoint(bundle, tmp_path / "exp")
    assert exported.path == tmp_path / "exp" / "model_0.pt"
    loaded = sec.safe_torch_load(exported.path)
    assert set(loaded.obj) == {"global_step", "model"}
    assert loaded.obj["global_step"] == 0
    assert pt.state_dict_digest(loaded.obj["model"]) == bundle.state_dict_sha256 == exported.state_dict_sha256
    assert exported.sha256 == sec.sha256_file(exported.path)


def test_state_dict_digest_is_order_independent_and_value_sensitive() -> None:
    state = tiny_state_dict()
    reordered = OrderedDict(reversed(list(state.items())))
    assert pt.state_dict_digest(state) == pt.state_dict_digest(reordered)
    changed = OrderedDict(state)
    key = next(iter(k for k, v in changed.items() if v.is_floating_point()))
    changed[key] = changed[key].clone() + 1e-3
    assert pt.state_dict_digest(changed) != pt.state_dict_digest(state)


# ---------------------------------------------------------------------------
# Unit2Wav strict compatibility (stand-in model)
# ---------------------------------------------------------------------------


def test_compat_passes_for_matching_weights() -> None:
    result = pt.verify_unit2wav_compat(
        tiny_state_dict(), TINY, model_factory=TinyUnit2Wav, mel_extractor=FakeMel()
    )
    assert result.ok and result.strict_load_ok
    assert result.keys.n_matched == result.keys.n_model_keys == result.keys.n_checkpoint_keys
    assert result.forward is not None and result.forward.ok
    assert result.forward.infer_mel_shape == [1, 86, TINY.out_dims]
    assert result.to_dict()["keys"]["ok"] is True


def test_compat_reports_missing_unexpected_and_shape_mismatches() -> None:
    state = tiny_state_dict()
    missing_key = "reflow_model.bias"
    broken = OrderedDict((k, v) for k, v in state.items() if k != missing_key)
    broken["extra.weight"] = torch.zeros(1)
    broken["ddsp_model.unit2ctrl.weight"] = torch.zeros(TINY.n_aux_chans + 1, TINY.n_unit)
    result = pt.verify_unit2wav_compat(broken, TINY, model_factory=TinyUnit2Wav, mel_extractor=FakeMel())
    assert not result.ok and not result.strict_load_ok
    assert result.keys.missing == [missing_key]
    assert result.keys.unexpected == ["extra.weight"]
    assert [m["param"] for m in result.keys.shape_mismatches] == ["ddsp_model.unit2ctrl.weight"]
    assert result.forward is not None and result.forward.error == "skipped: strict load failed"


def test_compat_detects_config_buffer_values_that_strict_loading_accepts() -> None:
    state = tiny_state_dict()
    state["ddsp_model.sampling_rate"] = torch.tensor(48000)
    result = pt.verify_unit2wav_compat(state, TINY, model_factory=TinyUnit2Wav, mel_extractor=FakeMel())
    assert result.strict_load_ok, "strict=True only checks shapes ..."
    assert not result.ok, "... so the buffer value check must fail the verification"
    assert result.buffer_problems and "sampling_rate" in result.buffer_problems[0]


def test_compat_fails_on_non_finite_forward_and_missing_extractor() -> None:
    nan = pt.verify_unit2wav_compat(
        tiny_state_dict(), TINY, model_factory=lambda: TinyUnit2Wav(nan=True), mel_extractor=FakeMel()
    )
    assert nan.strict_load_ok and not nan.ok
    assert nan.forward is not None and not nan.forward.ok
    no_mel = pt.verify_unit2wav_compat(tiny_state_dict(), TINY, model_factory=TinyUnit2Wav)
    assert not no_mel.ok
    skipped = pt.verify_unit2wav_compat(tiny_state_dict(), TINY, model_factory=TinyUnit2Wav, forward=False)
    assert not skipped.ok and skipped.forward is None, "no forward evidence means not verified"


# ---------------------------------------------------------------------------
# Manifest & project consistency
# ---------------------------------------------------------------------------


def test_pretrain_manifest_is_pinned_and_consistent(repo_root: Path) -> None:
    manifest = pt.load_pretrain_manifest(repo_root / "configs" / "pretrain_manifest.yaml")
    assert manifest.ddsp_svc.commit == DDSP_SVC_COMMIT and manifest.ddsp_svc.branch == "6.3"
    base = manifest.base_models["ddsp6.3_6x512_6x1024"]
    assert isinstance(base.source, pt.HuggingFaceSource)
    assert base.source.repo_id == "SVCFusion/DDSP6.3-Pretrain"
    assert base.source.url.startswith("https://huggingface.co/SVCFusion/DDSP6.3-Pretrain/resolve/")
    unit = base.expected.unit2wav
    assert (unit.n_aux_layers, unit.n_aux_chans, unit.n_layers, unit.n_chans) == (6, 512, 6, 1024)
    assert (unit.n_unit, unit.out_dims, unit.n_spk, unit.block_size, unit.sampling_rate) == (
        768,
        128,
        1,
        512,
        44100,
    )
    assert base.expected.n_tensors == 162
    installs = {item.dest for asset in manifest.assets.values() for item in asset.install}
    assert {
        "pretrain/contentvec/pytorch_model.bin",
        "pretrain/nsf_hifigan/model",
        "pretrain/nsf_hifigan/config.json",
        "pretrain/rmvpe/model.pt",
    } <= installs
    for asset in manifest.assets.values():
        assert asset.source.url.startswith("https://")
    assert manifest.kaggle_dataset.license == "CC-BY-NC-SA-4.0"


def test_check_project_against_manifest(repo_root: Path) -> None:
    manifest = pt.load_pretrain_manifest(repo_root / "configs" / "pretrain_manifest.yaml")
    for path in sorted((repo_root / "configs" / "projects").glob("*.yaml")):
        assert (
            pt.check_project_against_manifest(load_project_config(path), manifest).expected.n_tensors == 162
        )
    project = load_project_config(repo_root / "configs" / "projects" / "template.yaml")
    mismatched = project.model_copy(update={"model": project.model.model_copy(update={"n_chans": 512})})
    with pytest.raises(ConfigError, match=r"model\.n_chans"):
        pt.check_project_against_manifest(mismatched, manifest)


@pytest.mark.parametrize(
    "url",
    [
        "http://huggingface.co/x/y/resolve/main/f",
        "https://evil.example.org/f.zip",
        "https://huggingface.co.evil.org/f",
        "https://user:pw@github.com/f.zip",
        "https://github.com/f.zip?token=abc",
        "https://github.com:8443/f.zip",
        "file:///etc/passwd",
    ],
)
def test_download_urls_are_restricted(url: str) -> None:
    with pytest.raises(ValueError):
        pt.check_download_url(url)


def test_manifest_rejects_traversal_and_inconsistency(tmp_path: Path, repo_root: Path) -> None:
    data = yaml.safe_load((repo_root / "configs" / "pretrain_manifest.yaml").read_text(encoding="utf-8"))
    cases = []
    bad_dest = json.loads(json.dumps(data))
    bad_dest["assets"]["rmvpe"]["install"][0]["dest"] = "pretrain/../../evil.pt"
    cases.append(bad_dest)
    outside = json.loads(json.dumps(data))
    outside["assets"]["rmvpe"]["install"][0]["dest"] = "model.pt"
    cases.append(outside)
    missing = json.loads(json.dumps(data))
    del missing["assets"]["rmvpe"]
    cases.append(missing)
    mel = json.loads(json.dumps(data))
    mel["assets"]["nsf_hifigan"]["vocoder_mel"]["num_mels"] = 80
    cases.append(mel)
    fork = json.loads(json.dumps(data))
    fork["ddsp_svc"]["repo_url"] = "https://github.com/someone/DDSP-SVC.git"
    cases.append(fork)
    for index, case in enumerate(cases):
        path = tmp_path / f"m{index}.yaml"
        path.write_text(yaml.safe_dump(case), encoding="utf-8")
        with pytest.raises(pt.PretrainError):
            pt.load_pretrain_manifest(path)


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

URL = "https://github.com/example/assets/releases/download/v1/asset.zip"


def test_download_verified_and_cache_hit(tmp_path: Path) -> None:
    payload = b"x" * 5000
    calls: list[str] = []
    dest = tmp_path / "cache" / "asset.zip"
    opener = make_opener({URL: payload}, calls)
    digest = sec.sha256_bytes(payload)
    assert pt.download_verified(URL, dest, sha256=digest, size=len(payload), opener=opener) == dest
    assert dest.read_bytes() == payload and calls == [URL]
    pt.download_verified(URL, dest, sha256=digest, size=len(payload), opener=opener)
    assert calls == [URL], "verified cache hit must not download again"
    dest.write_bytes(b"corrupted")
    pt.download_verified(URL, dest, sha256=digest, size=len(payload), opener=opener)
    assert dest.read_bytes() == payload and len(calls) == 2


def test_download_mismatch_and_oversize_fail_closed(tmp_path: Path) -> None:
    calls: list[str] = []
    dest = tmp_path / "asset.zip"
    with pytest.raises(sec.IntegrityError, match="sha256"):
        pt.download_verified(URL, dest, sha256="0" * 64, size=4, opener=make_opener({URL: b"abcd"}, calls))
    with pytest.raises(sec.IntegrityError, match="exceeds"):
        pt.download_verified(
            URL, dest, sha256=sec.sha256_bytes(b"ab"), size=2, opener=make_opener({URL: b"abcd"}, calls)
        )
    assert not dest.exists() and not list(tmp_path.glob("*.part"))
    assert len(calls) == 2, "integrity failures are not retried"


def test_download_retries_transient_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pt, "_sleep", lambda seconds: None)
    payload = b"0123456789"
    calls: list[str] = []
    attempts = [OSError("connection reset"), payload[:4], payload]
    opener = make_opener({URL: attempts}, calls)
    dest = pt.download_verified(
        URL, tmp_path / "a.zip", sha256=sec.sha256_bytes(payload), size=10, opener=opener
    )
    assert dest.read_bytes() == payload and len(calls) == 3
    calls.clear()
    failing = make_opener({URL: [OSError("down")] * 3}, calls)
    with pytest.raises(pt.PretrainError, match="failed"):
        pt.download_verified(URL, tmp_path / "b.zip", sha256="0" * 64, size=10, opener=failing, retries=2)
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# Offline end-to-end: fake official checkout + fake asset server
# ---------------------------------------------------------------------------

FAKE_VOCODER = """
import torch


class Unit2Wav(torch.nn.Module):
    def __init__(self, sampling_rate, block_size, win_length, n_unit, n_spk, use_norm=False,
                 use_attention=False, use_pitch_aug=False, out_dims=128, n_aux_layers=3,
                 n_aux_chans=256, n_layers=6, n_chans=512):
        super().__init__()
        self.ddsp_model = torch.nn.Module()
        self.ddsp_model.register_buffer("sampling_rate", torch.tensor(sampling_rate))
        self.ddsp_model.register_buffer("block_size", torch.tensor(block_size))
        self.ddsp_model.register_buffer("win_length", torch.tensor(win_length))
        self.ddsp_model.unit2ctrl = torch.nn.Linear(n_unit, n_aux_chans)
        self.reflow_model = torch.nn.Linear(n_aux_chans, out_dims)

    def forward(self, units, f0, volume, aug_shift=None, vocoder=None, gt_spec=None, infer=True, **kwargs):
        mel = self.reflow_model(torch.tanh(self.ddsp_model.unit2ctrl(units)))
        if not infer:
            return torch.nn.functional.mse_loss(mel, gt_spec), mel.pow(2).mean()
        return mel
"""

FAKE_STFT = """
import torch


class STFT:
    def __init__(self, sr=22050, n_mels=80, n_fft=1024, win_size=1024, hop_length=256,
                 fmin=20, fmax=11025, clip_val=1e-5):
        self.n_mels, self.hop = n_mels, hop_length

    def get_mel(self, y, keyshift=0, speed=1, center=False):
        return torch.zeros(y.shape[0], self.n_mels, y.shape[-1] // self.hop)
"""


def _git(args: list[str], cwd: Path) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    command = [
        "git",
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        *args,
    ]
    return subprocess.run(
        command, cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def fake_checkout(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "fake-ddsp-svc"
    (root / "reflow").mkdir(parents=True)  # namespace packages, like the real repository
    (root / "nsf_hifigan").mkdir()
    (root / "reflow" / "vocoder.py").write_text(textwrap.dedent(FAKE_VOCODER), encoding="utf-8")
    (root / "nsf_hifigan" / "nvSTFT.py").write_text(textwrap.dedent(FAKE_STFT), encoding="utf-8")
    _git(["init", "-q"], root)
    _git(["add", "."], root)
    _git(["commit", "-q", "-m", "fake"], root)
    return root, _git(["rev-parse", "HEAD"], root)


def _asset_world(
    tmp_path: Path, commit: str, state: dict[str, torch.Tensor]
) -> tuple[Path, dict[str, bytes]]:
    """Build tiny pinned assets, a manifest YAML pointing at them and the fake server payloads."""
    work = tmp_path / "upstream"
    work.mkdir()
    sfdlc = save_sfdlc(work / "tiny.sf_dlc", make_payload(state))
    torch.save(OrderedDict(w=torch.ones(3)), work / "contentvec.bin")
    torch.save({"generator": OrderedDict(w=torch.ones(2))}, work / "model.ckpt")
    torch.save(OrderedDict(w=torch.ones(4)), work / "rmvpe_model.pt")
    vocoder_cfg = json.dumps(TINY_MEL.model_dump()).encode()
    notice = b"CC BY-NC-SA 4.0 test notice"
    hifigan_zip = torch_zip(
        work / "hifigan.zip",
        {
            "voc/": b"",
            "voc/model.ckpt": (work / "model.ckpt").read_bytes(),
            "voc/config.json": vocoder_cfg,
            "voc/NOTICE.txt": notice,
        },
    )
    rmvpe_zip = torch_zip(work / "rmvpe.zip", {"model.pt": (work / "rmvpe_model.pt").read_bytes()})

    def digest(path: Path) -> dict[str, Any]:
        return {"sha256": sec.sha256_file(path), "size": path.stat().st_size}

    def blob(data: bytes) -> dict[str, Any]:
        return {"sha256": sec.sha256_bytes(data), "size": len(data)}

    hf = {"kind": "huggingface", "revision": "b" * 40}
    manifest = {
        "schema_version": 1,
        "ddsp_svc": {"repo_url": pt.OFFICIAL_DDSP_SVC_REPO, "branch": "6.3", "commit": commit},
        "base_models": {
            "tiny": {
                "source": {**hf, "repo_id": "test/tiny", "filename": "tiny.sf_dlc"},
                **digest(sfdlc),
                "sha256_provenance": "test",
                "expected": json.loads(expectation(len(state)).model_dump_json()),
            }
        },
        "assets": {
            "contentvec": {
                "source": {**hf, "repo_id": "test/cv", "filename": "pytorch_model.bin"},
                **digest(work / "contentvec.bin"),
                "sha256_provenance": "test",
                "install": [
                    {
                        "dest": "pretrain/contentvec/pytorch_model.bin",
                        **digest(work / "contentvec.bin"),
                        "torch_checkpoint": True,
                    }
                ],
            },
            "nsf_hifigan": {
                "source": {
                    "kind": "url",
                    "url": "https://github.com/t/v/releases/download/1/hifigan.zip",
                    "filename": "hifigan.zip",
                },
                **digest(hifigan_zip),
                "sha256_provenance": "test",
                "license_note": "CC BY-NC-SA 4.0",
                "archive": "zip",
                "install": [
                    {
                        "member": "voc/model.ckpt",
                        "dest": "pretrain/nsf_hifigan/model",
                        **digest(work / "model.ckpt"),
                        "torch_checkpoint": True,
                    },
                    {
                        "member": "voc/config.json",
                        "dest": "pretrain/nsf_hifigan/config.json",
                        **blob(vocoder_cfg),
                    },
                    {"member": "voc/NOTICE.txt", "dest": "pretrain/nsf_hifigan/NOTICE.txt", **blob(notice)},
                ],
                "vocoder_mel": TINY_MEL.model_dump(),
            },
            "rmvpe": {
                "source": {
                    "kind": "url",
                    "url": "https://github.com/t/r/releases/download/1/rmvpe.zip",
                    "filename": "rmvpe.zip",
                },
                **digest(rmvpe_zip),
                "sha256_provenance": "test",
                "archive": "zip",
                "install": [
                    {
                        "member": "model.pt",
                        "dest": "pretrain/rmvpe/model.pt",
                        **digest(work / "rmvpe_model.pt"),
                        "torch_checkpoint": True,
                    }
                ],
            },
        },
        "kaggle_dataset": {"title": "DDSP-SVC 6.3 pretrain assets (private)", "license": "CC-BY-NC-SA-4.0"},
    }
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    payloads = {
        "https://huggingface.co/test/tiny/resolve/" + "b" * 40 + "/tiny.sf_dlc": sfdlc.read_bytes(),
        "https://huggingface.co/test/cv/resolve/" + "b" * 40 + "/pytorch_model.bin": (
            work / "contentvec.bin"
        ).read_bytes(),
        "https://github.com/t/v/releases/download/1/hifigan.zip": hifigan_zip.read_bytes(),
        "https://github.com/t/r/releases/download/1/rmvpe.zip": rmvpe_zip.read_bytes(),
    }
    return path, payloads


def _fake_model_state(checkout: Path, commit: str, **overrides: int) -> OrderedDict[str, torch.Tensor]:
    spec = TINY.model_copy(update=overrides)
    with pt.import_official_ddsp_svc(checkout, commit=commit) as official:
        torch.manual_seed(0)
        return OrderedDict(official.unit2wav_cls(*spec.constructor_args()).state_dict())


@needs_git
def test_prepare_and_stage_pretrain_offline(tmp_path: Path, fake_checkout: tuple[Path, str]) -> None:
    checkout, commit = fake_checkout
    state = _fake_model_state(checkout, commit)
    manifest_path, payloads = _asset_world(tmp_path, commit, state)
    manifest = pt.load_pretrain_manifest(manifest_path)
    calls: list[str] = []
    prepared = pt.prepare_pretrain_assets(
        manifest,
        base_model="tiny",
        cache_dir=tmp_path / "cache",
        install_root=tmp_path / "install",
        ddsp_svc_dir=checkout,
        opener=make_opener(payloads, calls),
    )
    assert prepared.report["ok"] is True
    assert sorted(calls) == sorted(payloads)
    unit = prepared.report["unit2wav"]
    assert unit["strict_load_ok"] and unit["keys"]["ok"] and unit["forward"]["ok"]
    assert "seconds" not in unit["forward"], "wall-clock timing must not enter the hashed compat report"
    assert unit["keys"]["n_matched"] == len(state)
    install = tmp_path / "install"
    for rel in (
        "pretrain/contentvec/pytorch_model.bin",
        "pretrain/nsf_hifigan/model",
        "pretrain/nsf_hifigan/config.json",
        "pretrain/nsf_hifigan/NOTICE.txt",
        "pretrain/rmvpe/model.pt",
        "base_model/tiny/model_0.pt",
    ):
        assert (install / rel).is_file(), rel
    report = json.loads((install / pt.COMPAT_REPORT_NAME).read_text(encoding="utf-8"))
    assert report["ok"] is True and report["base_model"]["state_dict_sha256"] == pt.state_dict_digest(state)
    assert str(tmp_path) not in json.dumps(report), "reports must not leak local absolute paths"
    assert "reflow" not in sys.modules and str(checkout.resolve()) not in sys.path

    out = pt.stage_pretrain_dataset(
        prepared,
        manifest,
        out_dir=tmp_path / "staging" / "kaggle" / "pretrain",
        owner="someone",
        slug="ddsp63-pretrain-assets",
    )
    staged = json.loads((out / pt.STAGING_MANIFEST_NAME).read_text(encoding="utf-8"))
    names = {entry["name"] for entry in staged["files"]}
    assert {
        "tiny__model_0.pt",
        "contentvec__pytorch_model.bin",
        "nsf_hifigan__model",
        "nsf_hifigan__config.json",
        "nsf_hifigan__NOTICE.txt",
        "rmvpe__model.pt",
        pt.COMPAT_REPORT_NAME,
    } == names
    for entry in staged["files"]:
        assert sec.sha256_file(out / entry["name"]) == entry["sha256"]
    compat_report = next(entry for entry in staged["files"] if entry["name"] == pt.COMPAT_REPORT_NAME)
    assert compat_report["role"] == "compat_report"
    assert "install_path" not in compat_report
    assert all(p.is_file() for p in out.iterdir()), "staging must be flat (kaggle skips sub-directories)"
    metadata = sec.assert_dataset_metadata_file_private(out / "dataset-metadata.json")
    assert metadata["id"] == "someone/ddsp63-pretrain-assets"

    # The CLI must treat the report as manifest content, never as an installable pretrain pin,
    # and every remote mode must accept the resulting spec and render a bundle.
    context = SimpleNamespace(
        paths=SimpleNamespace(pretrain_manifest=manifest_path),
        staging_root=out.parent.parent,
        config=SimpleNamespace(pretrain=SimpleNamespace(base_model="tiny")),
    )
    pins = cli._pretrain_pins(context)
    pinned_paths = {entry["install_path"] for entry in pins["files"]}
    assert pt.COMPAT_REPORT_NAME not in pinned_paths
    assert "pretrain/rmvpe/model.pt" in pinned_paths
    for mode in ("smoke", "preprocess", "train", "infer"):
        bundle_dir = tmp_path / "bundles" / mode
        inputs: dict[str, Any] = {
            "pretrain": {"path": str(tmp_path / "inputs" / "pretrain"), "version": 1},
        }
        if mode in {"preprocess", "train"}:
            inputs["data"] = {
                "path": str(tmp_path / "inputs" / "data"),
                "version": 2,
                "archive_sha256": "b" * 64,
                "manifest_sha256": "c" * 64,
            }
        if mode == "train":
            inputs["features"] = {
                "path": str(tmp_path / "inputs" / "features"),
                "version": 3,
                "archive_sha256": "d" * 64,
                "manifest_sha256": "e" * 64,
            }
        if mode == "infer":
            inputs["audio"] = {
                "path": str(tmp_path / "inputs" / "audio"),
                "version": 5,
            }
            inputs["checkpoint"] = {
                "path": str(tmp_path / "inputs" / "checkpoint"),
                "version": 4,
                "files": {"model_0.pt": "f" * 64},
            }
        spec = {
            "schema_version": 1,
            "mode": mode,
            "project": "probe",
            "config_fingerprint": "a" * 64,
            "seeds": {"preprocess": 1, "train": 2, "infer": 3, "smoke": 4},
            "ddsp_svc": manifest.ddsp_svc.model_dump(mode="json"),
            "paths": {"work_dir": str(tmp_path / "work"), "output_dir": str(tmp_path / "out")},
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
            "inputs": inputs,
        }
        built = builder.build_kernel_bundle(
            bundle_dir,
            spec=spec,
            kernel_ref=f"alice/proj-probe-{mode}",
            entry_version="0",
        )
        assert built["metadata"]["is_private"] is True
        notebook = json.loads((bundle_dir / builder.BUNDLE_FILENAME).read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][0]["source"])
        assert pt.COMPAT_REPORT_NAME not in source
    with pytest.raises(pt.PretrainError, match="empty"):
        pt.stage_pretrain_dataset(
            prepared, manifest, out_dir=out, owner="someone", slug="ddsp63-pretrain-assets"
        )
    for owner, slug in (("bad owner", "ddsp63-pretrain-assets"), ("someone", "Bad_Slug")):
        with pytest.raises(sec.SecurityPolicyError):
            pt.stage_pretrain_dataset(prepared, manifest, out_dir=tmp_path / "s2", owner=owner, slug=slug)


@needs_git
def test_prepare_fails_closed_on_incompatible_weights(
    tmp_path: Path, fake_checkout: tuple[Path, str]
) -> None:
    checkout, commit = fake_checkout
    wrong = _fake_model_state(checkout, commit, n_aux_chans=10)
    manifest_path, payloads = _asset_world(tmp_path, commit, wrong)
    manifest = pt.load_pretrain_manifest(manifest_path)
    with pytest.raises(pt.CompatibilityError):
        pt.prepare_pretrain_assets(
            manifest,
            base_model="tiny",
            cache_dir=tmp_path / "cache",
            install_root=tmp_path / "install",
            ddsp_svc_dir=checkout,
            opener=make_opener(payloads, []),
        )
    report = json.loads((tmp_path / "install" / pt.COMPAT_REPORT_NAME).read_text(encoding="utf-8"))
    assert report["ok"] is False and report["unit2wav"]["keys"]["shape_mismatches"]


@needs_git
def test_install_asset_checks_vocoder_contract(tmp_path: Path, fake_checkout: tuple[Path, str]) -> None:
    _, commit = fake_checkout
    manifest_path, _ = _asset_world(tmp_path, commit, tiny_state_dict())
    manifest = pt.load_pretrain_manifest(manifest_path)
    spec = manifest.assets["nsf_hifigan"]
    archive = tmp_path / "upstream" / "hifigan.zip"
    wrong_mel = spec.model_copy(update={"vocoder_mel": TINY_MEL.model_copy(update={"fmax": 8000})})
    with pytest.raises(pt.PretrainError, match="fmax"):
        pt.install_asset("nsf_hifigan", wrong_mel, archive, tmp_path / "i1")
    installed = pt.install_asset("nsf_hifigan", spec, archive, tmp_path / "i2")
    assert set(installed.checkpoint_audits) == {"pretrain/nsf_hifigan/model"}


@needs_git
def test_checkout_verification(tmp_path: Path, fake_checkout: tuple[Path, str]) -> None:
    checkout, commit = fake_checkout
    assert pt.verify_ddsp_svc_checkout(checkout, commit) == checkout.resolve()
    assert pt.fetch_ddsp_svc(checkout, commit=commit) == checkout.resolve(), (
        "existing pinned checkout is reused"
    )
    with pytest.raises(pt.CompatibilityError, match="expected pinned commit"):
        pt.verify_ddsp_svc_checkout(checkout, "0" * 40)
    (checkout / "reflow" / "vocoder.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(pt.CompatibilityError, match="modified"):
        pt.verify_ddsp_svc_checkout(checkout, commit)
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(pt.CompatibilityError, match="not a git checkout"):
        pt.verify_ddsp_svc_checkout(plain, commit)
    with pytest.raises(pt.PretrainError, match="official"):
        pt.fetch_ddsp_svc(tmp_path / "x", repo_url="https://github.com/someone/DDSP-SVC.git")
    with pytest.raises(pt.PretrainError, match="40-hex"):
        pt.fetch_ddsp_svc(tmp_path / "y", commit="main")


@needs_git
def test_checkout_rejects_and_never_executes_untracked_files(
    tmp_path: Path, fake_checkout: tuple[Path, str]
) -> None:
    checkout, commit = fake_checkout
    marker = tmp_path / "executed"
    # An untracked ``reflow/__init__.py`` would execute when Python imports ``reflow.vocoder``
    # directly from the reusable cache directory. The clean git-archive export must omit it; the
    # checkout verification must reject it before any import is attempted.
    (checkout / "reflow" / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n",
        encoding="utf-8",
    )
    with pytest.raises(pt.CompatibilityError, match="untracked"):
        pt.verify_ddsp_svc_checkout(checkout, commit)
    with (
        pytest.raises(pt.CompatibilityError, match="untracked"),
        pt.import_official_ddsp_svc(checkout, commit=commit),
    ):
        pytest.fail("must not import from a checkout with untracked files")
    assert not marker.exists(), "untracked code must never execute"
    (checkout / "reflow" / "__init__.py").unlink()
    with pt.import_official_ddsp_svc(checkout, commit=commit) as official:
        assert official.unit2wav_cls.__name__ == "Unit2Wav"
    assert not marker.exists()


@needs_git
def test_stage_pretrain_requires_affirmative_forward_evidence(
    tmp_path: Path, fake_checkout: tuple[Path, str]
) -> None:
    checkout, commit = fake_checkout
    state = _fake_model_state(checkout, commit)
    manifest_path, payloads = _asset_world(tmp_path, commit, state)
    manifest = pt.load_pretrain_manifest(manifest_path)
    prepared = pt.prepare_pretrain_assets(
        manifest,
        base_model="tiny",
        cache_dir=tmp_path / "cache",
        install_root=tmp_path / "install",
        ddsp_svc_dir=checkout,
        opener=make_opener(payloads, []),
    )
    assert prepared.report["unit2wav"]["forward"]["ok"] is True
    original = prepared.report["unit2wav"]["forward"]
    prepared.report["unit2wav"]["forward"] = None
    try:
        with pytest.raises(pt.CompatibilityError, match="forward"):
            pt.stage_pretrain_dataset(
                prepared,
                manifest,
                out_dir=tmp_path / "stage-without-forward",
                owner="someone",
                slug="ddsp63-pretrain-assets",
            )
    finally:
        prepared.report["unit2wav"]["forward"] = original


def test_safe_torch_load_bounds_size_before_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": OrderedDict(w=torch.ones(4))}, path)
    read_calls = 0
    original = Path.read_bytes

    def tracking_read_bytes(self: Path) -> bytes:
        nonlocal read_calls
        read_calls += 1
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", tracking_read_bytes)
    with pytest.raises(sec.IntegrityError, match="exceeds"):
        sec.safe_torch_load(path, max_bytes=16)
    assert read_calls == 0, "oversized checkpoints must be rejected before reading bytes"


def test_pickle_audit_rejects_declared_storage_size_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": OrderedDict(w=torch.ones(3, 4))}, path)
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: archive.read(info) for info in archive.infolist()}
    pickle_name = next(name for name in members if name.endswith("/data.pkl"))
    original = members[pickle_name]
    # The storage tuple ends with BININT1 12; change it to 11 without changing byte length and
    # recompress the archive. The JSON storage file still holds 12 float32s (48 bytes).
    changed = bytearray(original)
    needle = b"K\x0c"  # BININT1 12
    assert needle in changed
    index = changed.index(needle)
    changed[index + 1] = 11
    members[pickle_name] = bytes(changed)
    bad = tmp_path / "bad.pt"
    with zipfile.ZipFile(bad, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(sec.UnsafePickleError, match=r"declares|storage"):
        sec.audit_torch_zip(bad)


# ---------------------------------------------------------------------------
# Integration: official DDSP-SVC 6.3 checkout and real SVCFusion pretrain
# ---------------------------------------------------------------------------

REAL_MEL = pt.VocoderMelSpec(
    sampling_rate=44100, num_mels=128, n_fft=2048, win_size=2048, hop_size=512, fmin=40, fmax=16000
)


@pytest.mark.integration
@needs_official
def test_official_unit2wav_tiny_strict_roundtrip() -> None:
    spec = pt.Unit2WavSpec(
        sampling_rate=44100,
        block_size=512,
        win_length=2048,
        n_unit=768,
        n_spk=1,
        use_norm=True,
        use_attention=False,
        use_pitch_aug=True,
        out_dims=128,
        n_aux_layers=1,
        n_aux_chans=32,
        n_layers=1,
        n_chans=32,
    )
    with pt.import_official_ddsp_svc(OFFICIAL_DIR, commit=DDSP_SVC_COMMIT) as official:
        torch.manual_seed(0)
        state = official.unit2wav_cls(*spec.constructor_args()).state_dict()
        mel = pt.MelExtractor(official.stft_cls, REAL_MEL)
        result = pt.verify_unit2wav_compat(
            state,
            spec,
            model_factory=lambda: official.unit2wav_cls(*spec.constructor_args()),
            mel_extractor=mel,
        )
        assert result.ok, result.to_dict()
        assert result.forward is not None and result.forward.ddsp_loss is not None
        wider = spec.model_copy(update={"n_chans": 64})
        bad = pt.verify_unit2wav_compat(
            official.unit2wav_cls(*wider.constructor_args()).state_dict(),
            spec,
            model_factory=lambda: official.unit2wav_cls(*spec.constructor_args()),
            mel_extractor=mel,
        )
        assert not bad.ok and bad.keys.shape_mismatches and not bad.strict_load_ok
    assert "reflow" not in sys.modules
    with pt.import_official_ddsp_svc(OFFICIAL_DIR, commit=DDSP_SVC_COMMIT) as again:
        assert again.unit2wav_cls.__name__ == "Unit2Wav"


@pytest.mark.integration
@needs_official
@pytest.mark.skipif(
    not REAL_SFDLC.is_file(), reason="real .sf_dlc not downloaded (.cache/pretrain/downloads)"
)
def test_real_sfdlc_is_strictly_compatible_with_official_unit2wav(repo_root: Path) -> None:
    manifest = pt.load_pretrain_manifest(repo_root / "configs" / "pretrain_manifest.yaml")
    base = manifest.base_models["ddsp6.3_6x512_6x1024"]
    bundle = pt.load_sf_dlc(REAL_SFDLC, base)
    assert bundle.n_tensors == 162 and bundle.meta["attrs"]["model"] == "ddsp6.3"
    assert set(bundle.audit.pickle.globals_used) == {
        "collections.OrderedDict",
        "torch.FloatStorage",
        "torch.LongStorage",
        "torch._utils._rebuild_tensor_v2",
    }
    unit = base.expected.unit2wav
    with pt.import_official_ddsp_svc(OFFICIAL_DIR, commit=DDSP_SVC_COMMIT) as official:
        result = pt.verify_unit2wav_compat(
            bundle.state_dict,
            unit,
            model_factory=lambda: official.unit2wav_cls(*unit.constructor_args()),
            mel_extractor=pt.MelExtractor(official.stft_cls, REAL_MEL),
        )
    assert result.ok, result.to_dict()
    assert result.keys.n_matched == 162 and not result.buffer_problems
    assert result.forward is not None and result.forward.ok


@pytest.mark.integration
@pytest.mark.parametrize(
    "relpath,member",
    [
        ("contentvec/pytorch_model.bin", None),
        (
            "nsf_hifigan/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.zip",
            "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt",
        ),
        ("rmvpe/rmvpe.zip", "model.pt"),
    ],
)
def test_real_assets_pass_the_static_audit(relpath: str, member: str | None) -> None:
    path = DOWNLOADS / relpath
    if not path.is_file():
        pytest.skip(f"{relpath} not downloaded")
    data = zipfile.ZipFile(path).read(member) if member else path.read_bytes()
    assert set(sec.audit_torch_zip(data).pickle.globals_used) <= sec.TORCH_SAFE_GLOBALS


def test_prepare_pretrain_push_approves_its_own_staging_manifest(
    tmp_path: Path, fake_checkout: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout, commit = fake_checkout
    model_state = _fake_model_state(checkout, commit)
    manifest_path, payloads = _asset_world(tmp_path, commit, model_state)
    manifest = pt.load_pretrain_manifest(manifest_path)
    prepared = pt.prepare_pretrain_assets(
        manifest,
        base_model="tiny",
        cache_dir=tmp_path / "cache",
        install_root=tmp_path / "install",
        ddsp_svc_dir=checkout,
        opener=make_opener(payloads, []),
    )
    work = tmp_path / "work"
    context = cli.Context(
        config=SimpleNamespace(
            project=SimpleNamespace(name="probe"),
            pretrain=SimpleNamespace(base_model="tiny"),
            kaggle=SimpleNamespace(
                owner="someone",
                dataset_slug="probe-data",
                pretrain_dataset_slug="ddsp63-pretrain-assets",
                kernel_slug_prefix="probe",
                accelerator="NvidiaTeslaT4",
            ),
        ),
        paths=SimpleNamespace(pretrain_manifest=manifest_path, work_dir=work),
        repo_root=tmp_path,
        config_path=tmp_path / "project.yaml",
    )
    state = cli.RunState.create(work / "state.json", project="probe", config_fingerprint="a" * 64)

    class BoundaryClient:
        def __init__(self) -> None:
            self.expected: dict[str, Any] | None = None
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
    monkeypatch.setattr(pt, "check_project_against_manifest", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pt, "fetch_ddsp_svc", lambda *_args, **_kwargs: checkout)
    monkeypatch.setattr(pt, "prepare_pretrain_assets", lambda *_args, **_kwargs: prepared)

    cli.prepare_pretrain(Path("project.yaml"), push=True)

    assert client.expected is not None and client.staging is not None
    assert pt.STAGING_MANIFEST_NAME in client.expected
    staging_files = {path.name for path in client.staging.iterdir()}
    assert set(client.expected) == staging_files - {"dataset-metadata.json"}
    assert client.expected[pt.STAGING_MANIFEST_NAME]["sha256"] == sec.sha256_file(
        client.staging / pt.STAGING_MANIFEST_NAME
    )
    assert state.data["datasets"]["pretrain"]["version"] == 1
