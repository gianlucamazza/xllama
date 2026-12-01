#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Cross-pin full-logit gate for one checkpoint, judged against its own noise floor.

A llama.cpp pin bump must not change what a catalogue model computes beyond
float noise. The fixed thresholds (max abs 0.5, NMSE 1e-3) hold that line for
most models, but some amplify a last-bit difference far beyond them: on
Qwen3.5-0.8B a one-ULP change in a gate's softplus, or prefilling one token per
micro-batch on the same pin, moves the logits by about 0.6-0.7 (#741). So the
gate also measures the checkpoint's floor on the baseline pin and judges the
candidate against the higher of the fixed thresholds and that floor. Top-1 must
match and top-k overlap must hold on every row, whatever the floor.

Inputs are `xllama-cli --dump-logits <prefix>.bin --dump-logits-stride 1`
captures (`<prefix>.bin.positions.bin` + `.positions.json`) of the same prompt:

  baseline   the shipping pin, default batch
  reordered  the shipping pin, `--ubatch 1` (the noise-floor arm)
  candidate  the new pin, default batch

Usage: scripts/compare-pin-logits.py BASELINE REORDERED CANDIDATE [--json OUT]
Exit 0 = PASS, 1 = FAIL, 2 = input error.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from logit_comparison import compare_logits, floor_limits, noise_floor

MAX_ABS_DIFF = 0.5
NMSE = 1e-3
TOP_K = 10
TOP_K_MIN = 0.8


def load_rows(prefix: str):
    meta = json.loads(Path(prefix + ".bin.positions.json").read_text(encoding="utf-8"))
    positions, vocab = meta.get("positions"), meta.get("vocab_size")
    if not isinstance(positions, list) or not positions or type(vocab) is not int or vocab <= 0:
        raise ValueError(f"{prefix}: positions sidecar lacks positions or vocab_size")
    rows = np.fromfile(prefix + ".bin.positions.bin", dtype="<f4")
    if rows.size != len(positions) * vocab:
        raise ValueError(f"{prefix}: {rows.size} floats for {len(positions)} x {vocab}")
    rows = rows.reshape(len(positions), vocab)
    if not np.all(np.isfinite(rows)):
        raise ValueError(f"{prefix}: non-finite logits")
    return meta, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("baseline")
    ap.add_argument("reordered")
    ap.add_argument("candidate")
    ap.add_argument("--json", type=Path, help="write the verdict and metrics here")
    args = ap.parse_args()
    try:
        arms = {name: load_rows(getattr(args, name)) for name in ("baseline", "reordered", "candidate")}
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"input error: {e}")
        return 2
    base_meta, base = arms["baseline"]
    for name in ("reordered", "candidate"):
        meta, rows = arms[name]
        if meta.get("prompt") != base_meta.get("prompt") or meta.get("positions") != base_meta.get("positions"):
            print(f"input error: {name} captured a different prompt or positions")
            return 2
        if rows.shape != base.shape:
            print(f"input error: {name} shape {rows.shape} vs baseline {base.shape}")
            return 2

    floor = noise_floor(base, arms["reordered"][1])
    abs_limit, nmse_limit = floor_limits(MAX_ABS_DIFF, NMSE, floor)
    rows = [compare_logits(b, c, TOP_K) for b, c in zip(base, arms["candidate"][1])]
    verdicts = [m.passes(abs_limit, nmse_limit, TOP_K_MIN) for m in rows]
    passed = all(verdicts)
    report = {
        "verdict": "PASS" if passed else "FAIL",
        "fixed": {"max_abs_diff": MAX_ABS_DIFF, "nmse": NMSE, "top_k": TOP_K, "top_k_min": TOP_K_MIN},
        "floor": {"max_abs_diff": floor.max_abs_diff, "nmse": floor.nmse},
        "limits": {"max_abs_diff": abs_limit, "nmse": nmse_limit},
        "floor_raised_limits": abs_limit > MAX_ABS_DIFF or nmse_limit > NMSE,
        "rows": [
            {"position": p, "max_abs_diff": m.max_abs_diff, "nmse": m.nmse,
             "top1_match": m.top1_match, "top_k_overlap": m.top_k_overlap, "pass": v}
            for p, m, v in zip(base_meta["positions"], rows, verdicts)
        ],
    }
    print(f"noise floor (--ubatch 1 on the baseline pin): max abs {floor.max_abs_diff:.6f}, nmse {floor.nmse:.3e}")
    print(f"limits: max abs {abs_limit:.6f}, nmse {nmse_limit:.3e}"
          + (" (raised to the floor)" if report["floor_raised_limits"] else " (fixed)"))
    for r in report["rows"]:
        print(f"  pos {r['position']}: max abs {r['max_abs_diff']:.6f} nmse {r['nmse']:.3e} "
              f"top1 {r['top1_match']} top{TOP_K} {r['top_k_overlap']:.2f} {'ok' if r['pass'] else 'FAIL'}")
    print(report["verdict"])
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
