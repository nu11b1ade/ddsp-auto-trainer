"""DeepSeek TTS script: official payload, WAV normalization, trusted origin, no redirects."""

from __future__ import annotations

import importlib.util
import io
import json
import struct
import sys
import urllib.error
import wave
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "synthesize_deepseek_tts.py"
_spec = importlib.util.spec_from_file_location("_ddsp_tts_script", SCRIPT)
assert _spec is not None and _spec.loader is not None
tts = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tts
_spec.loader.exec_module(tts)


class _Response:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


class _Opener:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.requests: list[object] = []

    def open(self, request: object, **_kwargs: object) -> _Response:
        self.requests.append(request)
        return _Response(self.body)


def _pcm(frames: int = 8) -> bytes:
    return b"".join(struct.pack("<h", value) for value in range(-frames // 2, frames // 2))


def _streaming_wav(pcm: bytes, placeholder: int = 0xFFFFFFFF) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, 24000, 48000, 2, 16)
    return (
        b"RIFF"
        + struct.pack("<I", placeholder)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", placeholder)
        + pcm
    )


def _assert_valid_wav(data: bytes, pcm: bytes) -> None:
    assert data[0:4] == b"RIFF" and data[8:12] == b"WAVE"
    assert struct.unpack_from("<I", data, 4)[0] == len(data) - 8
    with wave.open(io.BytesIO(data), "rb") as stream:
        assert stream.getnchannels() == 1
        assert stream.getsampwidth() == 2
        assert stream.getframerate() == 24000
        assert stream.readframes(stream.getnframes()) == pcm


def test_validate_endpoint_only_accepts_the_trusted_https_origin() -> None:
    assert tts.DEFAULT_BASE_URL == "https://api.deepseek.com/v1/tools/tts"
    assert tts.validate_endpoint(tts.DEFAULT_BASE_URL) == tts.DEFAULT_BASE_URL
    for url in (
        "http://api.deepseek.com/v1/tools/tts",
        "https://api.deepseek.com.evil.example/v1/tools/tts",
        "https://evil.example/api.deepseek.com",
        "https://user:pass@api.deepseek.com/v1/tools/tts",
        "https://api.deepseek.com:8443/v1/tools/tts",
    ):
        with pytest.raises(SystemExit):
            tts.validate_endpoint(url)


def test_redirect_handler_refuses_to_forward_the_bearer_token() -> None:
    handler = tts._NoRedirect()
    with pytest.raises(RuntimeError, match="redirect"):
        handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example/steal")


def test_http_error_bodies_are_never_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    class Opener:
        def open(self, *_args: object, **_kwargs: object) -> object:
            raise urllib.error.HTTPError(
                tts.DEFAULT_BASE_URL,
                502,
                "secret-vendor-detail",
                None,
                io.BytesIO(b"body-with-secret"),
            )

    monkeypatch.setattr(tts, "_OPENER", Opener())
    with pytest.raises(RuntimeError) as excinfo:
        tts._request_audio(tts.DEFAULT_BASE_URL, "secret-token", {}, 1.0)
    message = str(excinfo.value)
    assert "502" in message
    assert "secret" not in message and "body" not in message


def test_network_errors_are_sanitized(monkeypatch: pytest.MonkeyPatch) -> None:
    class Opener:
        def open(self, *_args: object, **_kwargs: object) -> object:
            raise urllib.error.URLError("connection to internal host failed: secret-token")

    monkeypatch.setattr(tts, "_OPENER", Opener())
    with pytest.raises(RuntimeError) as excinfo:
        tts._request_audio(tts.DEFAULT_BASE_URL, "secret-token", {}, 1.0)
    assert "secret-token" not in str(excinfo.value)


def test_pcm_is_wrapped_into_a_standard_24khz_wav() -> None:
    pcm = _pcm()
    wrapped = tts._wrap_pcm(pcm)
    _assert_valid_wav(wrapped, pcm)


def test_odd_length_pcm_is_rejected_as_truncated() -> None:
    with pytest.raises(RuntimeError, match="truncated 16-bit PCM"):
        tts._normalize_audio(b"\x00\x00\x00", "pcm")


@pytest.mark.parametrize("placeholder", [0, 0xFFFFFFFF])
def test_streamed_wav_placeholder_sizes_are_repaired(placeholder: int) -> None:
    pcm = _pcm()
    repaired = tts._repair_wav(_streaming_wav(pcm, placeholder=placeholder))
    _assert_valid_wav(repaired, pcm)
    assert struct.unpack_from("<I", repaired, repaired.index(b"data") + 4)[0] == len(pcm)


def test_malformed_wav_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="RIFF/WAVE"):
        tts._repair_wav(b"not-a-wave")
    bad = b"RIFF" + struct.pack("<I", 4) + b"WAVE" + b"JUNK" + struct.pack("<I", 0)
    with pytest.raises(RuntimeError, match="without a data chunk"):
        tts._repair_wav(bad)


def test_main_posts_the_official_payload_and_wraps_pcm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pcm = _pcm()
    opener = _Opener(pcm)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key-not-a-real-secret")
    monkeypatch.setattr(tts, "_OPENER", opener)
    out = tmp_path / "out"
    assert tts.main(["--text", "hello", "--voice", "probe", "--out-dir", str(out)]) == 0

    assert len(opener.requests) == 1
    request = opener.requests[0]
    assert request.full_url == tts.DEFAULT_BASE_URL
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer test-key-not-a-real-secret"
    payload = json.loads(request.data)
    assert payload == {
        "text": "hello",
        "voice_id": "probe",
        "format": "pcm",
        "filter_markdown": True,
    }
    files = sorted(path.name for path in out.iterdir())
    assert files == ["001_hello.wav"]
    _assert_valid_wav((out / files[0]).read_bytes(), pcm)


def test_main_repairs_streamed_wav_and_can_disable_markdown_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pcm = _pcm()
    opener = _Opener(_streaming_wav(pcm))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key-not-a-real-secret")
    monkeypatch.setattr(tts, "_OPENER", opener)
    out = tmp_path / "out"
    assert (
        tts.main(
            [
                "--text",
                "hello",
                "--voice",
                "probe",
                "--format",
                "wav",
                "--no-filter-markdown",
                "--out-dir",
                str(out),
            ]
        )
        == 0
    )
    payload = json.loads(opener.requests[0].data)
    assert payload["format"] == "wav"
    assert payload["filter_markdown"] is False
    _assert_valid_wav((out / "001_hello.wav").read_bytes(), pcm)


def test_main_rejects_untrusted_urls_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key-not-a-real-secret")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        tts.main(
            [
                "--text",
                "hello",
                "--voice",
                "probe",
                "--out-dir",
                str(out),
                "--url",
                "https://evil.example/v1/tools/tts",
            ]
        )
    assert not out.exists() or not any(out.iterdir())


def test_main_refuses_a_symlinked_output_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key-not-a-real-secret")
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(SystemExit, match="symlinked"):
        tts.main(["--text", "hello", "--voice", "probe", "--out-dir", str(link)])


def test_text_limit_matches_the_official_maximum() -> None:
    assert tts.MAX_TEXT_CHARS == 10000
