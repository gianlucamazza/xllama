#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Score an asr-result.json from the asr.flag probe (#555, card H16.6a).

The console reports wall times and text only. Audio durations come from the
WAV files the host uploaded (same order as asr-clip<N>.wav), and references
from an optional JSON list of {"text": ...} in the same order.

RTF per clip is the median over measured runs (run_index >= 1; run 0 is the
warm-up) of (convert_ms + process_ms + generate_ms) / audio duration.
convert_ms (16 kHz conversion and energy check) is absent from results of
probes older than the shared speech-to-text core and then counts as 0. WER uses a plain
normaliser (case, punctuation, a few English honorifics), not Whisper's
EnglishTextNormalizer, so it is an upper bound on the reference WER.

A result whose status is not "ok" is not scored: the output is the error, the
load time and the last memory snapshot, and the exit code is 1.

Usage:
  score-asr-probe.py RESULT.json --clips a.wav b.wav ... [--refs refs.json] [--out scored.json]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import wave
from pathlib import Path

_HONORIFICS = {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint"}


def normalise(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^\w\s']", " ", text)
    words = [w.strip("'") for w in text.split()]
    return [_HONORIFICS.get(w, w) for w in words if w]


def word_errors(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over words (substitutions + insertions + deletions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / float(w.getframerate())


def failure(result: dict) -> dict:
    """Summary of a probe that stopped with an error: no timings to score, but
    load time and the last memory snapshot still say how far it got."""
    mem = result.get("final") or result.get("after_load") or result.get("before_load") or {}
    return {
        "model": result.get("model"),
        "status": result.get("status"),
        "load_ms": result.get("load_ms"),
        "peak_ws_mb": mem.get("peak_ws_mb"),
        "gpu_current_mb": mem.get("gpu_current_mb"),
        "clips_reached": len(result.get("clips", [])),
    }


def score(result: dict, durations: list[float], refs: list[str] | None) -> dict:
    clips = result.get("clips", [])
    if len(clips) != len(durations):
        raise ValueError(f"result has {len(clips)} clips, {len(durations)} WAV files given")
    if refs is not None and len(refs) != len(clips):
        raise ValueError(f"result has {len(clips)} clips, {len(refs)} references given")

    rows, rtfs = [], []
    err_total = ref_total = 0
    for i, (clip, seconds) in enumerate(zip(clips, durations)):
        measured = [r for r in clip["runs"] if r["run_index"] >= 1] or clip["runs"]
        walls = [(r.get("convert_ms", 0.0) + r["process_ms"] + r["generate_ms"]) / 1000.0
                 for r in measured]
        rtf = statistics.median(walls) / seconds if seconds > 0 else float("inf")
        rtfs.append(rtf)
        row = {
            "file": clip["file"],
            "audio_s": round(seconds, 3),
            "measured_runs": len(measured),
            "median_wall_s": round(statistics.median(walls), 3),
            "rtf": round(rtf, 4),
            "text": clip["text"],
        }
        if any("convert_ms" in r for r in measured):
            row["median_convert_ms"] = round(
                statistics.median(r.get("convert_ms", 0.0) for r in measured), 1)
        for key in ("source_seconds", "active_seconds", "has_speech"):
            if key in clip:
                row[key] = clip[key]
        if refs is not None:
            ref_words, hyp_words = normalise(refs[i]), normalise(clip["text"])
            errs = word_errors(ref_words, hyp_words)
            err_total += errs
            ref_total += len(ref_words)
            row["wer"] = round(errs / len(ref_words), 4) if ref_words else None
        rows.append(row)

    out = {
        "model": result.get("model"),
        "status": result.get("status"),
        "load_ms": result.get("load_ms"),
        "peak_ws_mb": (result.get("final") or result.get("after_load") or {}).get("peak_ws_mb"),
        "gpu_current_mb": (result.get("final") or {}).get("gpu_current_mb"),
        "median_rtf": round(statistics.median(rtfs), 4) if rtfs else None,
        "max_rtf": round(max(rtfs), 4) if rtfs else None,
        "clips": rows,
    }
    if refs is not None:
        out["corpus_wer"] = round(err_total / ref_total, 4) if ref_total else None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result", type=Path)
    ap.add_argument("--clips", type=Path, nargs="+", required=True)
    ap.add_argument("--refs", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    result = json.loads(a.result.read_text(encoding="utf-8"))
    ok = result.get("status") == "ok"
    if ok:
        refs = None
        if a.refs:
            refs = [r["text"] for r in json.loads(a.refs.read_text(encoding="utf-8"))]
        scored = score(result, [wav_seconds(p) for p in a.clips], refs)
    else:
        scored = failure(result)
    text = json.dumps(scored, indent=1) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
