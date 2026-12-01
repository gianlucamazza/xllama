#!/usr/bin/env python3
"""Live POST /v1/audio/transcriptions contract checks against the Xbox LAN API.

The contract is docs/api-endpoint.md (Audio transcriptions) and ADR 0016. The
script makes its own silence, too-long and malformed uploads; a speech clip
(16 kHz mono PCM16 WAV recommended) comes from --clip, because no speech
recording is kept in the repository. --expect names words the transcript of
that clip must contain, case-insensitively.
"""

import argparse
import io
import json
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

ROUTE = "/v1/audio/transcriptions"


def silence_wav(seconds, rate=16000):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))
    return out.getvalue()


def multipart(fields, file_bytes=None, filename="clip.wav"):
    """(body, content type) of a multipart/form-data form (RFC 7578)."""
    boundary = "xllama-" + uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    if file_bytes is not None:
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'
            ).encode()
            + file_bytes
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("model", help="a transcription model on the console")
    parser.add_argument("--clip", type=Path, required=True, help="a WAV with speech")
    parser.add_argument("--language", default="en")
    parser.add_argument("--expect", nargs="*", default=[], help="words the transcript holds")
    parser.add_argument("--chat-model", help="a downloaded model with another role: 400")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--expect-timeout",
        action="store_true",
        help="asr_budget_ms.txt is set tiny: the speech clip must be 503 transcription_timeout",
    )
    args = parser.parse_args()
    records = []
    failures = []

    def post(name, fields, file_bytes, expected):
        body, content_type = multipart(fields, file_bytes)
        req = urllib.request.Request(
            args.url + ROUTE, data=body, headers={"Content-Type": content_type}
        )
        started = time.monotonic()
        try:
            response = urllib.request.urlopen(req, timeout=180)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            status = response.status
            media = response.headers.get("Content-Type", "")
            raw = response.read().decode("utf-8")
        elapsed = time.monotonic() - started
        records.append(
            {"check": name, "status": status, "content_type": media, "seconds": round(elapsed, 3),
             "body": raw[:400]}
        )
        ok = status == expected
        print(f"  {'ok' if ok else 'FAIL'}: {name}: HTTP {status} ({elapsed:.2f} s)")
        if not ok:
            failures.append(f"{name}: HTTP {status}, expected {expected}: {raw[:200]}")
        return status, media, raw

    def refusal(name, fields, file_bytes, expected, code=None, param=None):
        status, _, raw = post(name, fields, file_bytes, expected)
        if status != expected:
            return
        error = json.loads(raw).get("error", {})
        if code is not None and error.get("code") != code:
            failures.append(f"{name}: code {error.get('code')!r}, expected {code!r}")
        if param is not None and error.get("param") != param:
            failures.append(f"{name}: param {error.get('param')!r}, expected {param!r}")

    with urllib.request.urlopen(args.url + "/health", timeout=30) as response:
        health = json.load(response)
    if health["capabilities"].get("transcriptions") is not True:
        print("  FAIL: /health does not report capabilities.transcriptions")
        return 1
    print("  ok: /health reports capabilities.transcriptions")

    base = {"model": args.model, "language": args.language}
    clip = args.clip.read_bytes()

    if args.expect_timeout:
        _, _, raw = post("speech past a tiny budget", base, clip, 503)
        print(f"     reply: {raw}")
        error = json.loads(raw).get("error", {}) if raw.startswith("{") else {}
        if error.get("code") != "transcription_timeout":
            failures.append(f"tiny budget: code {error.get('code')!r}, expected transcription_timeout")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({"model": args.model, "records": records}, indent=2) + "\n")
        for failure in failures:
            print(f"  FAIL: {failure}")
        return 1 if failures else 0

    _, media, raw = post("speech, json", base, clip, 200)
    text = json.loads(raw).get("text", "") if media.startswith("application/json") else ""
    print(f"     text: {text!r}")
    if not text or text != text.strip():
        failures.append(f"speech, json: text {text!r} is empty or not trimmed")
    missing = [w for w in args.expect if w.lower() not in text.lower()]
    if missing:
        failures.append(f"speech, json: transcript lacks {missing}")

    _, media, raw = post("speech, text", {**base, "response_format": "text"}, clip, 200)
    if not media.startswith("text/plain") or raw != text:
        failures.append(f"speech, text: {media!r} {raw!r} is not the json reply's text")

    _, _, raw = post("silence", base, silence_wav(2.0), 200)
    if json.loads(raw) != {"text": ""}:
        failures.append(f"silence: {raw!r} is not empty text")

    refusal("31 s of audio", base, silence_wav(31.0), 400, "audio_too_long", "file")
    refusal("not a WAV", base, b"OggS" + b"\0" * 64, 415, "unsupported_audio_format", "file")
    refusal("no file", base, None, 400, "invalid_value", "file")
    refusal("no language", {"model": args.model}, clip, 400, "invalid_value", "language")
    refusal("unknown language", {**base, "language": "xx"}, clip, 400, "invalid_value", "language")
    refusal("special token in prompt", {**base, "prompt": "<|en|>"}, clip, 400, "invalid_value",
            "prompt")
    refusal("stream", {**base, "stream": "true"}, clip, 400, "invalid_value", "stream")
    refusal("verbose_json", {**base, "response_format": "verbose_json"}, clip, 400,
            "unsupported_response_format", "response_format")
    refusal("model not on the console", {**base, "model": "no-such-model"}, clip, 404)
    if args.chat_model:
        refusal("model with another role", {**base, "model": args.chat_model}, clip, 400)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model": args.model, "records": records}, indent=2) + "\n")
    for failure in failures:
        print(f"  FAIL: {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
