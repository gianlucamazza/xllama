# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Compile the three allowed LocalState inputs from existing trusted pins."""

import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[3]
catalogue = json.loads((root / "uwp/models/manifest.json").read_text(encoding="utf-8"))
model, = (m for m in catalogue["models"] if m["name"] == "lfm25-350m")
weight, = (f for f in model["files"] if f["filename"].endswith(".gguf"))
rows = []


def add(profile, directory, entry, size, case=None):
    name = entry["filename"]
    digest = entry["sha256"]
    if not (re.fullmatch(r"[a-zA-Z0-9._-]+\.gguf", name)
            and re.fullmatch("[0-9a-f]{64}", digest) and type(size) is int and size > 0):
        raise ValueError(f"invalid reader probe pin for {profile}")
    path = json.dumps(directory + name)
    tokens = ""
    if case is not None:
        prompt = case["prompt_token_ids"]
        expected = case["teacher_forced_token_ids"][:3]
        if not (0 < len(prompt) <= 64 and len(expected) == 3 and
                all(type(t) is int and 0 <= t < case["vocab_size"] for t in prompt + expected)):
            raise ValueError(f"invalid CPU smoke tokens for {profile}")
        tokens = ", {" + ", ".join(map(str, prompt)) + "}, {" + ", ".join(map(str, expected)) + "}"
    rows.append(f'{{"{profile}", {path}, {{{size}ULL, "{digest}"}}{tokens}}},')


add("350m", "models\\lfm25-350m\\", weight, weight["approx_bytes"])
for profile in ("8b", "24b"):
    declaration = root / f"bench/moe-streaming/parity-preparation-{profile}-v080-t4.json"
    record = json.loads(declaration.read_text(encoding="utf-8"))
    pin = record["checkpoint"]
    case, = (c for c in record["cases"] if c["id"] == "code-en")
    add(profile, "reader-probe\\", pin, pin["bytes"], case)

out = root / "build/reader-candidate/include/reader-pins.inc"
out.write_text("\n".join(rows) + "\n", encoding="ascii")
