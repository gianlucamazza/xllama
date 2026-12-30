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


def add(profile, directory, entry, size):
    name = entry["filename"]
    digest = entry["sha256"]
    if not (re.fullmatch(r"[a-zA-Z0-9._-]+\.gguf", name)
            and re.fullmatch("[0-9a-f]{64}", digest) and type(size) is int and size > 0):
        raise ValueError(f"invalid reader probe pin for {profile}")
    path = json.dumps(directory + name)
    rows.append(f'{{"{profile}", {path}, {{{size}ULL, "{digest}"}}}},')


add("350m", "models\\lfm25-350m\\", weight, weight["approx_bytes"])
for profile in ("8b", "24b"):
    declaration = root / f"bench/moe-streaming/parity-preparation-{profile}-v080-t4.json"
    pin = json.loads(declaration.read_text(encoding="utf-8"))["checkpoint"]
    add(profile, "reader-probe\\", pin, pin["bytes"])

out = root / "build/reader-candidate/include/reader-pins.inc"
out.write_text("\n".join(rows) + "\n", encoding="ascii")
