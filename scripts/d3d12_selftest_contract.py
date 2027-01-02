#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""The d3d12 selftest's contract for the host verifier, read from the C++ sources.

The sources own the values; this module only parses them, so a retune or a new
case in the selftest reaches scripts/verify-d3d12-selftest.py without a second
literal to forget (scripts/lan_api_defaults.py does the same for the LAN API):

  rel_tol                 kD3d12SelftestRelTol              include/xllama/ggml_d3d12.h
  rope_nmse_tol           kD3d12SelftestRopeNmseTol
  decode_min_gbs          kD3d12SelftestDecodeMinGbs
  iq3_xxs_decode_min_gbs  kD3d12SelftestIq3XxsDecodeMinGbs
  speed_ungated           the cases d3d12_selftest_speed_gated excludes
  mul_mat_cases           kSelftestCases[]          src/bridge/ggml_d3d12_selftest.cpp
  get_rows_cases          kSelftestGetRowsCases[]
  rope_cases              kSelftestRopeCases[]       (d3d12-rope.txt)
  prefill_tail_cases      kSelftestPrefillTailCases[] (d3d12-prefill-columns.txt = 4 or 8)
  prefill_c8_cases        kSelftestPrefillC8Cases[] (d3d12-prefill-columns.txt = 8)
  gpu_quant_cases         kSelftestGpuQuantCases[]   (d3d12-gpu-quant.txt)

The case lists are CSV keys, (type, n, k, ncols), in the order the selftest
emits the rows.

Every lookup fails closed: a constant, table or rule that no longer matches is
a RuntimeError naming it, never a default.
"""

import os
import re
from pathlib import Path
from typing import NamedTuple

# XLLAMA_SOURCE_ROOT names the tree when this file runs from a copy outside it
# (the driver tests copy the scripts into a temp directory).
ROOT = Path(os.environ.get("XLLAMA_SOURCE_ROOT") or Path(__file__).resolve().parent.parent)
HEADER = ROOT / "include/xllama/ggml_d3d12.h"
SOURCE = ROOT / "src/bridge/ggml_d3d12_selftest.cpp"

NUMBER = r"([0-9]+(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?)"


class Contract(NamedTuple):
    rel_tol: float
    rope_nmse_tol: float
    decode_min_gbs: float
    iq3_xxs_decode_min_gbs: float
    speed_ungated: tuple  # tuples of (type, n, k): single-column, correctness only
    mul_mat_cases: list  # (type name, n, k, ncols), in the order the selftest runs them
    get_rows_cases: list  # (n, k)
    rope_cases: list  # (type, head_dim, heads, tokens)
    prefill_tail_cases: list  # (type name, n, k, ncols)
    prefill_c8_cases: list  # (type name, n, k, ncols)
    gpu_quant_cases: list  # (type, n, k, ncols)

    def speed_gated(self, typ, n, k, ncols):
        """d3d12_selftest_speed_gated: single-column rows, minus the correctness fixtures."""
        return ncols == 1 and (typ, n, k) not in self.speed_ungated

    def min_gbs(self, typ):
        """d3d12_selftest_decode_min_gbs."""
        return self.iq3_xxs_decode_min_gbs if typ == "iq3_xxs" else self.decode_min_gbs


def _constant(text, name, path):
    match = re.search(rf"\b{name}\s*=\s*{NUMBER}\s*;", text)
    if not match:
        raise RuntimeError(f"{path}: no constant {name}")
    return float(match.group(1))


def _table(text, name, path):
    match = re.search(rf"\b{name}\[\]\s*=\s*\{{(.*?)\n\}};", text, re.S)
    if not match:
        raise RuntimeError(f"{path}: no table {name}[]")
    body = re.sub(r"//[^\n]*", "", match.group(1))
    rows = [r.strip() for r in re.findall(r"\{([^{}]*)\}", body)]
    if not rows or re.sub(r"\{[^{}]*\}|[\s,]", "", body):
        raise RuntimeError(f"{path}: {name}[] is empty or has a row this parser cannot read")
    return rows


def load(header=HEADER, source=SOURCE):
    h, s = Path(header).read_text(encoding="utf-8"), Path(source).read_text(encoding="utf-8")
    term = r'type == "(\w+)" && n == (\d+) && k == (\d+)'
    gate = re.search(
        r"d3d12_selftest_speed_gated\([^)]*\)\s*\{\s*if \(ncols != 1\)\s*return false;\s*"
        r"return !\((.*?)\);\s*\}", h, re.DOTALL)
    parts = re.split(r"\s*\|\|\s*", gate.group(1).strip()) if gate else []
    matches = [re.fullmatch(term, part.removeprefix("(").removesuffix(")")) for part in parts]
    if not matches or not all(matches):
        raise RuntimeError(f"{header}: d3d12_selftest_speed_gated is not the rule this parser knows")
    cases = []
    for row in _table(s, "kSelftestCases", source):
        m = re.fullmatch(r'GGML_TYPE_\w+\s*,\s*"(\w+)"\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', row)
        if not m:
            raise RuntimeError(f"{source}: kSelftestCases[] row not understood: {{{row}}}")
        cases.append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    get_rows = []
    for row in _table(s, "kSelftestGetRowsCases", source):
        m = re.fullmatch(r"(\d+)\s*,\s*(\d+)", row)
        if not m:
            raise RuntimeError(f"{source}: kSelftestGetRowsCases[] row not understood: {{{row}}}")
        get_rows.append((int(m.group(1)), int(m.group(2))))
    rope_modes = {"kD3d12RopeModeNeox": "rope_neox", "kD3d12RopeModeNormal": "rope_norm"}
    rope = []
    for row in _table(s, "kSelftestRopeCases", source):
        m = re.fullmatch(r"(\w+)\s*,\s*(true|false)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*\d+", row)
        if not m or m.group(1) not in rope_modes:
            raise RuntimeError(f"{source}: kSelftestRopeCases[] row not understood: {{{row}}}")
        name = rope_modes[m.group(1)] + ("_staged" if m.group(2) == "true" else "")
        rope.append((name, int(m.group(3)), int(m.group(4)), int(m.group(5))))
    prefill = {}
    for table in ("kSelftestPrefillTailCases", "kSelftestPrefillC8Cases"):
        prefill[table] = []
        for row in _table(s, table, source):
            m = re.fullmatch(r'GGML_TYPE_\w+\s*,\s*"(\w+)"\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', row)
            if not m:
                raise RuntimeError(f"{source}: {table}[] row not understood: {{{row}}}")
            prefill[table].append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    quant = []
    for row in _table(s, "kSelftestGpuQuantCases", source):
        m = re.fullmatch(
            r'GGML_TYPE_\w+\s*,\s*(?:true|false)\s*,\s*"(\w+)"\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', row)
        if not m:
            raise RuntimeError(f"{source}: kSelftestGpuQuantCases[] row not understood: {{{row}}}")
        quant.append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    return Contract(
        rel_tol=_constant(h, "kD3d12SelftestRelTol", header),
        rope_nmse_tol=_constant(h, "kD3d12SelftestRopeNmseTol", header),
        decode_min_gbs=_constant(h, "kD3d12SelftestDecodeMinGbs", header),
        iq3_xxs_decode_min_gbs=_constant(h, "kD3d12SelftestIq3XxsDecodeMinGbs", header),
        speed_ungated=tuple((m.group(1), int(m.group(2)), int(m.group(3))) for m in matches),
        mul_mat_cases=cases,
        get_rows_cases=get_rows,
        rope_cases=rope,
        prefill_tail_cases=prefill["kSelftestPrefillTailCases"],
        prefill_c8_cases=prefill["kSelftestPrefillC8Cases"],
        gpu_quant_cases=quant,
    )


if __name__ == "__main__":
    c = load()
    for field in Contract._fields:
        print(f"{field}={getattr(c, field)}")
