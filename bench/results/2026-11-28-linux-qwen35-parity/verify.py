#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Check the archived Qwen CPU receipt and print medians for its four measured pairs."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(model, captures):
    receipt = json.loads((HERE / "receipt.json").read_text())
    runs = HERE / "runs.jsonl"
    require(sha256(runs) == receipt["runs_sha256"], "run journal digest differs")
    rows = [json.loads(line) for line in runs.read_text().splitlines()]
    pairs = receipt["measured_pair_order"]
    expected = [("warmup", None, arm, None) for arm in receipt["warmup_order"]]
    expected += [("measured", index, arm, None)
                 for index, order in enumerate(pairs, 1) for arm in order]
    expected += [("diagnostic", None, arm, capture)
                 for capture in ("stride-1", "last") for arm in "AB"]
    observed = [(r["kind"], r.get("pair"), r["arm"], r.get("capture")) for r in rows]
    require(observed == expected, "missing or reordered run")
    for key, text in (("prompt", "raw_utf8"), ("stdout", "utf8")):
        digest = hashlib.sha256(receipt[key][text].encode()).hexdigest()
        require(digest == receipt[key]["sha256"], f"{key} digest differs")
    for row in rows:
        require(row["stdout_sha256"] == receipt["stdout"]["sha256"]
                and row["n_eval"] == receipt["stdout"]["generated_tokens"]
                and row["n_prompt"] == receipt["prompt"]["tokens"], row["id"])
        if captures:
            output = captures / (row["id"] + ".stdout")
            require(sha256(output) == row["stdout_sha256"], f"{output.name} differs")
    if model:
        require(model.stat().st_size == receipt["model"]["bytes"]
                and sha256(model) == receipt["model"]["sha256"], "model differs")
    for item in receipt["parity"]["captures"]:
        require(item["sha256_A"] == item["sha256_B"], item["file_pattern"])
        if captures:
            for arm in "AB":
                path = captures / item["file_pattern"].format(arm=arm)
                require(path.stat().st_size == item["bytes"]
                        and sha256(path) == item[f"sha256_{arm}"], f"{path.name} differs")
    fields = ("cli_load_ms", "prompt_tps", "decode_tps", "process_first_byte_ms",
              "process_wall_ms", "peak_mib")
    for arm in "AB":
        timed = [r for r in rows if r["kind"] == "measured" and r["arm"] == arm]
        print(arm, json.dumps({key: round(median(r[key] for r in timed), 3) for key in fields}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="also check the catalogue GGUF bytes")
    parser.add_argument("--captures", type=Path, help="also check replayed stdout and float32 dumps")
    args = parser.parse_args()
    try:
        verify(args.model, args.captures)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
