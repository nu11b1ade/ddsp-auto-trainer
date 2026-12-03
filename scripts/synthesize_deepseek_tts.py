#!/usr/bin/env python3
"""Optional DeepSeek TTS corpus generator.

Reads short text items (one per line or via ``--text``) and writes one 24 kHz
mono PCM_16 WAV file per item using the official DeepSeek TTS endpoint
``POST https://api.deepseek.com/v1/tools/tts``.

The endpoint returns either raw 16-bit little-endian mono PCM at 24 kHz
(``format: pcm``) or a streamed ``audio/wav`` response whose RIFF/data chunk
length fields may be placeholders. Both responses are normalized to a standard
RIFF/WAVE file before the atomic write, so downstream ``librosa`` /
``soundfile`` always reads the exact full duration.

Credentials are read **only** from ``DEEPSEEK_API_KEY`` and are never written to
disk, logs, metadata or command-line arguments. The voice name is never
hardcoded: pass ``--voice`` (or ``DEEPSEEK_TTS_VOICE``) explicitly. The target
corpus directory must not be committed (raw audio is gitignored).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

DEFAULT_BASE_URL = "https://api.deepseek.com/v1/tools/tts"
TRUSTED_ORIGIN = "api.deepseek.com"
MAX_TEXT_CHARS = 10000
PCM_SAMPLE_RATE = 24000
PCM_CHANNELS = 1
PCM_SAMPLE_WIDTH = 2
_MAX_PLACEHOLDER_SIZE = 0xFFFFFFFF
_RIFF_HEADER_SIZE = 12
_CHUNK_HEADER_SIZE = 8
_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(value: str, index: int) -> str:
    cleaned = _SAFE_STEM.sub("_", value.strip())[:60].strip("._-")
    return f"{index:03d}_{cleaned or 'line'}"


def _read_items(args: argparse.Namespace) -> list[str]:
    if args.text is not None:
        items = [args.text]
    elif args.text_file is not None:
        items = Path(args.text_file).read_text(encoding="utf-8").splitlines()
    else:
        if sys.stdin.isatty():
            raise SystemExit("provide --text, --text-file, or pipe one sentence per line on stdin")
        items = sys.stdin.read().splitlines()
    items = [item.strip() for item in items if item.strip()]
    if not items:
        raise SystemExit("no non-empty text items")
    for item in items:
        if len(item) > MAX_TEXT_CHARS:
            raise SystemExit(f"text item exceeds {MAX_TEXT_CHARS} characters")
    return items


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would forward the Bearer header to another origin; refuse it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"TTS endpoint attempted an HTTP redirect ({code}); refusing to follow")


_OPENER = urllib.request.build_opener(_NoRedirect)


def validate_endpoint(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        raise SystemExit("the TTS URL must use https://")
    if parts.hostname is None or parts.hostname.lower() != TRUSTED_ORIGIN:
        raise SystemExit(f"the TTS URL host must be exactly {TRUSTED_ORIGIN!r}")
    if parts.username is not None or parts.password is not None:
        raise SystemExit("the TTS URL must not contain credentials")
    if parts.port not in (None, 443):
        raise SystemExit("the TTS URL must use the default HTTPS port")
    return url


def _request_audio(url: str, api_key: str, payload: dict[str, object], timeout: float) -> bytes:
    request = urllib.request.Request(  # noqa: S310 - endpoint origin checked by validate_endpoint
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "audio/*",
            "User-Agent": "ddsp-auto-trainer-tts/1",
        },
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"TTS endpoint returned HTTP {response.status}")
            data = response.read()
    except urllib.error.HTTPError as exc:
        # Never echo the body: it may reflect headers/credentials or vendor internals.
        raise RuntimeError(f"TTS endpoint returned HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, RuntimeError):
            raise reason from None
        raise RuntimeError("TTS endpoint is unreachable") from None
    if not data:
        raise RuntimeError("TTS endpoint returned an empty body")
    return data


def _wrap_pcm(data: bytes) -> bytes:
    """Wrap raw 24 kHz mono 16-bit little-endian PCM in a standard RIFF/WAVE file."""
    if not data:
        raise RuntimeError("TTS endpoint returned an empty PCM body")
    if len(data) % PCM_SAMPLE_WIDTH:
        raise RuntimeError("TTS endpoint returned truncated 16-bit PCM (odd byte count)")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(PCM_CHANNELS)
        stream.setsampwidth(PCM_SAMPLE_WIDTH)
        stream.setframerate(PCM_SAMPLE_RATE)
        stream.writeframes(data)
    return buffer.getvalue()


def _repair_wav(data: bytes) -> bytes:
    """Validate a streamed WAV and repair placeholder RIFF/data chunk sizes."""
    if len(data) < _RIFF_HEADER_SIZE or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise RuntimeError("TTS endpoint did not return a RIFF/WAVE stream")
    repaired = bytearray(data)
    offset = _RIFF_HEADER_SIZE
    data_offset: int | None = None
    data_size = 0
    while offset + _CHUNK_HEADER_SIZE <= len(repaired):
        chunk_id = bytes(repaired[offset : offset + 4])
        declared = struct.unpack_from("<I", repaired, offset + 4)[0]
        payload_offset = offset + _CHUNK_HEADER_SIZE
        remaining = len(repaired) - payload_offset
        if chunk_id == b"data":
            # Streaming responses commonly send 0 or 0xFFFFFFFF and run to EOF.
            if declared in (0, _MAX_PLACEHOLDER_SIZE) or declared > remaining:
                declared = remaining
            data_offset = payload_offset
            data_size = declared
            break
        if declared > remaining:
            raise RuntimeError("TTS endpoint returned a truncated WAV stream")
        offset = payload_offset + declared + (declared & 1)
    if data_offset is None:
        raise RuntimeError("TTS endpoint returned a WAV stream without a data chunk")
    if data_size <= 0:
        raise RuntimeError("TTS endpoint returned a WAV stream with an empty data chunk")
    if data_size % PCM_SAMPLE_WIDTH:
        raise RuntimeError("TTS endpoint returned truncated 16-bit PCM (odd byte count)")
    struct.pack_into("<I", repaired, 4, len(repaired) - 8)
    struct.pack_into("<I", repaired, data_offset - 4, data_size)
    return bytes(repaired)


def _verify_wav(data: bytes) -> None:
    try:
        with wave.open(io.BytesIO(data), "rb") as stream:
            layout = (stream.getnchannels(), stream.getsampwidth(), stream.getframerate())
            frames = stream.getnframes()
    except (wave.Error, EOFError) as exc:
        raise RuntimeError("TTS endpoint returned an unreadable WAV stream") from exc
    if layout != (PCM_CHANNELS, PCM_SAMPLE_WIDTH, PCM_SAMPLE_RATE):
        raise RuntimeError("TTS WAV stream is not 24 kHz mono 16-bit PCM")
    if frames <= 0:
        raise RuntimeError("TTS endpoint returned a WAV stream with no audio frames")


def _normalize_audio(data: bytes, audio_format: str) -> bytes:
    if audio_format == "pcm":
        normalized = _wrap_pcm(data)
    elif audio_format == "wav":
        normalized = _repair_wav(data)
    else:
        raise RuntimeError(f"unsupported TTS response format {audio_format!r}")
    _verify_wav(normalized)
    return normalized


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="A single sentence to synthesize.")
    source.add_argument("--text-file", type=Path, help="UTF-8 file with one sentence per line.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Target raw-audio directory.")
    parser.add_argument(
        "--voice",
        default=os.environ.get("DEEPSEEK_TTS_VOICE", ""),
        help="TTS voice_id (also DEEPSEEK_TTS_VOICE); required.",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("DEEPSEEK_TTS_URL", DEFAULT_BASE_URL),
        help="DeepSeek TTS URL (also DEEPSEEK_TTS_URL); host must be api.deepseek.com.",
    )
    parser.add_argument(
        "--format",
        default="pcm",
        choices=("pcm", "wav"),
        help="Response format to request; output is always a standard WAV file.",
    )
    parser.add_argument(
        "--filter-markdown",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ask the endpoint to strip Markdown (default: enabled).",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing audio files.")
    args = parser.parse_args(argv)

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set; export it in the environment (never commit it)")
    voice = args.voice.strip()
    if not voice:
        raise SystemExit("--voice or DEEPSEEK_TTS_VOICE is required (no voice name is hardcoded)")
    endpoint = validate_endpoint(args.url)
    if args.timeout <= 0:
        raise SystemExit("--timeout must be positive")

    items = _read_items(args)
    requested_out_dir = args.out_dir.expanduser()
    if requested_out_dir.is_symlink():
        raise SystemExit("refusing to write into a symlinked directory")
    out_dir = requested_out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    created = 0
    skipped = 0
    for index, item in enumerate(items, start=1):
        destination = out_dir / f"{_slug(item, index)}.wav"
        if destination.exists() and not args.force:
            skipped += 1
            continue
        payload: dict[str, object] = {
            "text": item,
            "voice_id": voice,
            "format": args.format,
            "filter_markdown": bool(args.filter_markdown),
        }
        audio = _normalize_audio(_request_audio(endpoint, api_key, payload, float(args.timeout)), args.format)
        handle, tmp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".part", dir=out_dir)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(audio)
                stream.flush()
                os.fsync(stream.fileno())
            tmp.replace(destination)
        finally:
            tmp.unlink(missing_ok=True)
        created += 1
        print(f"wrote {destination.name} ({len(audio)} bytes)", file=sys.stderr)
    print(
        f"done: {created} created, {skipped} skipped, {len(items)} text items "
        f"(voice={voice!r}, format={args.format})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
