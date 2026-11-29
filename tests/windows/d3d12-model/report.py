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
    for r in records:
        calls, subs, dispatches = (int(r[k]) for k in ("calls", "submissions", "dispatches"))
        ok = ((dispatches == decl["q4_0_dispatches_per_call"] and calls > 0 and subs > 0)
              if arm == "windows-warp" else (calls, subs, dispatches) == (0, 0, 0))
        if not ok:
            raise ValueError(f"{arm}: dispatch evidence disagrees with the frozen declaration: {r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("declaration", type=Path)
    args = parser.parse_args()
    root = args.captures
    decl = json.loads(args.declaration.read_bytes())
    for arm in ARMS:
        validate_phases(root, arm, decl)
    n = decl["prefill_tokens"] + decl["decode_tokens"]
    required_positions = list(range(n))
    with (root / "row-metrics.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["prompt", "position", "phase", "arm", "row_sha256", "max_abs", "nmse",
                         "kl_to_windows_cpu", "top1_id", "top1_match", "top10_overlap"])
        for prompt in decl["prompts"]:
            ref = None
            for arm in ARMS:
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


if __name__ == "__main__":
    main()
