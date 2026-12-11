#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Validate the three captures and describe every full vocabulary row before the ADR verdict."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from logit_comparison import compare_logits

CONTROL = runpy.run_path(str(ROOT / "scripts/control-parity.py"))
ARMS = ("windows-cpu", "linux-cpu", "windows-warp")
SEGMENT_ARM = "windows-warp-segment"  # v5: the #753 knob on


def arms(decl):
    return ARMS + ((SEGMENT_ARM,) if decl["schema"] == "xllama.control-declaration/v5" else ())


def dispatches_per_call(decl):
    """v3 (the Q4_0 fixture) names its count by kernel; v4 fixtures name it plainly."""
    if decl["schema"] == "xllama.control-declaration/v3":
        return decl["q4_0_dispatches_per_call"]
    return decl["dispatches_per_call"]


def validate_phases(root, arm, decl):
    with (root / arm / "phases.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    prefill, decode = decl["prefill_tokens"], decl["decode_tokens"]
    expected = [(p["id"], phase, start, n) for p in decl["prompts"]
                for phase, start, n in [("prefill", 0, prefill),
                                        *(("decode", prefill + i, 1) for i in range(decode))]]
    observed = [(r["prompt"], r["phase"], int(r["position"]), int(r["tokens"])) for r in records]
    if observed != expected:
        raise ValueError(f"{arm}: missing or reordered model evaluations")
    want = dispatches_per_call(decl)
    for r in records:
        calls, subs, dispatches = (int(r[k]) for k in ("calls", "submissions", "dispatches"))
        flushes = [int(r[k]) for k in ("flush_end", "flush_input", "flush_scratch")]
        # Every submission has one reason, and every call ends with one (#753).
        accounted = sum(flushes) == subs and flushes[0] == calls
        # The segment arm adds GPU dispatches for the small ops it moves off
        # the CPU, so it may exceed the declared knob-off count but never
        # fall below it (mirrors capture.cpp); knob-off keeps exact equality.
        dispatch_ok = dispatches >= want if arm == SEGMENT_ARM else dispatches == want
        ok = ((dispatch_ok and calls > 0 and subs > 0 and accounted)
              if arm.startswith("windows-warp") else (calls, subs, dispatches, *flushes) == (0,) * 6)
        if not ok:
            raise ValueError(f"{arm}: dispatch evidence disagrees with the frozen declaration: {r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("declaration", type=Path)
    args = parser.parse_args()
    root = args.captures
    raw = args.declaration.read_bytes()
    decl = json.loads(raw)
    for arm in arms(decl):
        validate_phases(root, arm, decl)
    n = decl["prefill_tokens"] + decl["decode_tokens"]
    required_positions = list(range(n))
    warp_rows = []
    with (root / "row-metrics.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["prompt", "position", "phase", "arm", "row_sha256", "max_abs", "nmse",
                         "kl_to_windows_cpu", "top1_id", "top1_match", "top10_overlap"])
        for prompt in decl["prompts"]:
            ref = None
            for arm in arms(decl):
                directory = root / arm
                pid = prompt["id"]
                side = json.loads((directory / f"{pid}.bin.positions.json").read_bytes())
                rows, positions = CONTROL["load_positions"](directory, pid, prompt["sha256"])
                if (positions != required_positions or rows.shape != (n, decl["vocab_size"])
                        or side["model"] != decl["model"] or side["backend"] != arm):
                    raise ValueError(f"{arm}/{pid}: incomplete or mislabeled vocabulary rows")
                if ref is None:
                    ref = rows
                kl, _ = CONTROL["position_stats"](ref, rows)
                errors = []
                for i, row in enumerate(rows):
                    m = compare_logits(ref[i], row, 10)
                    errors.append(m)
                    phase = "prefill" if i < decl["prefill_tokens"] else "decode"
                    writer.writerow([pid, i, phase, arm, hashlib.sha256(row.tobytes()).hexdigest(),
                                     m.max_abs_diff, m.nmse, kl[i], int(row.argmax()),
                                     int(m.top1_match), m.top_k_overlap])
                print(f"{pid} {arm} rows={n} sha256={hashlib.sha256(rows.tobytes()).hexdigest()} "
                      f"max_abs={max(m.max_abs_diff for m in errors):.8g} "
                      f"max_nmse={max(m.nmse for m in errors):.8g} mean_kl={np.mean(kl):.8g}")
                if arm == "windows-warp":
                    warp_rows += [(pid, i, m) for i, m in enumerate(errors)]
    if "baseline_report" in decl:
        baseline_report(root, decl, hashlib.sha256(raw).hexdigest(), warp_rows)


def baseline_report(root, decl, decl_sha256, warp_rows):
    """v5: the knob-off WARP arm against windows-cpu, reported and never judged (#753)."""
    threshold = decl["baseline_report"]["flip_abs_threshold"]
    flips = [{"prompt": pid, "position": i, "max_abs": m.max_abs_diff}
             for pid, i, m in warp_rows if m.max_abs_diff > threshold]
    report = {
        "declaration_sha256": decl_sha256,
        "arm": "windows-warp", "against": "windows-cpu", "judged": False,
        "positions": len(warp_rows),
        "top1_agreement": sum(m.top1_match for _, _, m in warp_rows) / len(warp_rows),
        "max_abs": max(m.max_abs_diff for _, _, m in warp_rows),
        "flip_abs_threshold": threshold,
        "flipped_positions": flips,
    }
    (root / "baseline-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"baseline (reported, not judged): top1_agreement={report['top1_agreement']:.4f} "
          f"max_abs={report['max_abs']:.8g} flipped={len(flips)} "
          + " ".join(f"{f['prompt']}@{f['position']}" for f in flips))


if __name__ == "__main__":
    main()
