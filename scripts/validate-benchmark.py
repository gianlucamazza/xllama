#!/usr/bin/env python3
"""Validate a benchmark CSV without rewriting historical evidence."""

import argparse
import csv
import math
from pathlib import Path

CORE = {
    "model", "quant", "backend", "n_ctx", "n_threads", "prompt_tok_s",
    "decode_tok_s", "peak_ws_mb", "load_ms", "gpu_mem_mb", "gpu_budget_mb",
}
V1 = CORE | {"n_prompt_tok", "n_gen_tok", "max_length", "host", "date", "run_index"}
V2 = V1 | {"prefill_ms", "ttft_ms"}
# Inter-token latency percentiles (bench/README.md). Empty when the run
# generated fewer than two tokens: no gap was measured.
V3 = V2 | {"itl_p50_ms", "itl_p95_ms", "itl_p99_ms"}
# D3D12 dispatch and submission totals per phase (#833). Empty when D3D12 did
# not run or the phase was not reached.
D3D12_COUNTS = ("d3d12_prefill_dispatches", "d3d12_prefill_submissions",
                "d3d12_decode_dispatches", "d3d12_decode_submissions")
V4 = V3 | set(D3D12_COUNTS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    with args.csv_file.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if len(fields) != len(reader.fieldnames or ()):
            parser.error("duplicate benchmark fields")
        if not CORE <= fields:
            missing = sorted(CORE - fields)
            parser.error(f"missing benchmark fields: {', '.join(missing)}")
        if V4 <= fields:
            version, expected = 4, V4
        elif V3 <= fields:
            version, expected = 3, V3
        elif V2 <= fields:
            version, expected = 2, V2
        else:
            version, expected = 1, None
        if expected is not None and fields != expected:
            parser.error(f"schema v{version} contains unexpected or missing fields")
        for number, row in enumerate(reader, start=2):
            # Historical campaigns include single-field comment lines, not runs.
            if (row.get("model") or "").startswith("#") and all(
                value is None for field, value in row.items() if field != "model"
            ):
                continue
            if None in row or any(value is None for value in row.values()):
                parser.error(f"row {number} has the wrong field count")
            for field in ("n_ctx", "n_threads", "n_prompt_tok", "n_gen_tok", "max_length", "run_index",
                          *D3D12_COUNTS):
                if row.get(field, ""):
                    try:
                        value = int(row[field])
                    except ValueError:
                        parser.error(f"row {number}: {field} must be a non-negative integer")
                    if value < 0:
                        parser.error(f"row {number}: {field} must be a non-negative integer")
            for field in ("prompt_tok_s", "decode_tok_s", "peak_ws_mb", "load_ms",
                          "gpu_mem_mb", "gpu_budget_mb", "prefill_ms", "ttft_ms",
                          "itl_p50_ms", "itl_p95_ms", "itl_p99_ms"):
                if row.get(field, ""):
                    try:
                        value = float(row[field])
                    except ValueError:
                        parser.error(f"row {number}: {field} must be finite and non-negative")
                    if not math.isfinite(value) or value < 0:
                        parser.error(f"row {number}: {field} must be finite and non-negative")
    print(f"OK schema=v{version} file={args.csv_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
