#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Release headline remeasure plan, read from bench/benchmark-summary.json.

The headline rows are the summary rows that carry a ``protocol`` block
(model, ctx, n_predict, gpu_layers). The shared settings and the idle gate
live in the top-level ``headline_protocol``. scripts/bench-headline-remeasure.sh
is the only caller; it never builds a bench-xbox-ort.sh argument itself.

  plan --hardware H --out-dir D   one line per row: <name>\\t<bench-xbox-ort.sh argv>
  gate-config                     "<consecutive> <interval_s> <max_samples> <settle_s>"
  idle-sample < systemperf.json   "<idle|busy> cpu=<n> gpu_max=<pct>"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "bench/benchmark-summary.json"
ROW_KEYS = {"model", "ctx", "n_predict", "gpu_layers"}
COMMON_KEYS = {
    "description",
    "hardware",
    "threads",
    "runs",
    "max_length",
    "ignore_eog",
    "settle_s",
    "idle_gate",
}
GATE_KEYS = {"max_cpu_load", "max_gpu_engine_pct", "consecutive", "interval_s", "max_samples"}
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _int(value, what: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{what} must be an integer >= {minimum}, got {value!r}")
    return value


def _keys(block: dict, expected: set[str], what: str) -> None:
    if not isinstance(block, dict) or set(block) != expected:
        got = sorted(block) if isinstance(block, dict) else block
        raise ValueError(f"{what} keys must be {sorted(expected)}, got {got}")


def common_settings(policy: dict) -> dict:
    common = policy.get("headline_protocol")
    _keys(common, COMMON_KEYS, "headline_protocol")
    if common["hardware"] not in ("xbox-series-s", "xbox-series-x"):
        raise ValueError(f"headline_protocol.hardware is not a console: {common['hardware']!r}")
    _int(common["threads"], "headline_protocol.threads", 1)
    _int(common["runs"], "headline_protocol.runs", 2)
    _int(common["max_length"], "headline_protocol.max_length", -1)
    _int(common["settle_s"], "headline_protocol.settle_s", 0)
    if not isinstance(common["ignore_eog"], bool):
        raise ValueError("headline_protocol.ignore_eog must be a boolean")
    gate = common["idle_gate"]
    _keys(gate, GATE_KEYS, "headline_protocol.idle_gate")
    for key in GATE_KEYS:
        _int(gate[key], f"headline_protocol.idle_gate.{key}", 1 if key != "max_cpu_load" else 0)
    return common


def headline_rows(policy: dict) -> list[tuple[str, dict]]:
    """(name, protocol) per headline row; name is the source CSV stem."""
    rows: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for spec in policy["rows"]:
        proto = spec.get("protocol")
        if proto is None:
            continue
        name = PurePosixPath(spec["source"]).stem
        what = f"protocol of {spec['source']}"
        _keys(proto, ROW_KEYS, what)
        if not NAME_RE.match(name) or not NAME_RE.match(str(proto["model"])):
            raise ValueError(f"{what}: unsafe row or model name")
        if spec["selector"].get("model") != proto["model"]:
            raise ValueError(f"{what}: model {proto['model']!r} differs from the selector")
        _int(proto["ctx"], f"{what}.ctx", 1)
        _int(proto["n_predict"], f"{what}.n_predict", 1)
        _int(proto["gpu_layers"], f"{what}.gpu_layers", 0)
        if name in seen:
            raise ValueError(f"duplicate headline row name: {name}")
        seen.add(name)
        rows.append((name, proto))
    if not rows:
        raise ValueError("no summary row carries a protocol block")
    return rows


def bench_args(common: dict, proto: dict, hardware: str, out_csv: str) -> list[str]:
    """bench-xbox-ort.sh argv (without the script path) for one headline row."""
    args = [
        proto["model"],
        "--hardware",
        hardware,
        "--threads",
        str(common["threads"]),
        "--runs",
        str(common["runs"]),
        "--ctx",
        str(proto["ctx"]),
        "--n-predict",
        str(proto["n_predict"]),
        "--max-length",
        str(common["max_length"]),
    ]
    if common["ignore_eog"]:
        args.append("--ignore-eog")
    if proto["gpu_layers"]:
        args += ["--gpu-layers", str(proto["gpu_layers"])]
    return args + ["--out", out_csv]


def plan(policy: dict, hardware: str, out_dir: str) -> list[tuple[str, list[str]]]:
    common = common_settings(policy)
    if hardware != common["hardware"]:
        raise ValueError(
            f"--hardware {hardware} differs from the headline rows' {common['hardware']}"
        )
    return [
        (name, bench_args(common, proto, hardware, f"{out_dir}/{name}.csv"))
        for name, proto in headline_rows(policy)
    ]


def idle_sample(sample: dict, gate: dict) -> tuple[bool, int, float]:
    """Judge one Device Portal /api/resourcemanager/systemperf sample."""
    cpu = int(sample["CpuLoad"])
    engines = [
        float(value)
        for adapter in sample["GPUData"]["AvailableAdapters"]
        for value in adapter["EnginesUtilization"]
    ]
    if not engines:
        raise ValueError("systemperf sample has no GPU engine readings")
    gpu_max = max(engines)
    idle = cpu <= gate["max_cpu_load"] and gpu_max <= gate["max_gpu_engine_pct"]
    return idle, cpu, round(gpu_max, 1)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", type=Path, default=POLICY)
    sub = parser.add_subparsers(dest="command", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--hardware", required=True)
    p_plan.add_argument("--out-dir", required=True)
    sub.add_parser("gate-config")
    sub.add_parser("idle-sample")
    args = parser.parse_args(argv)
    try:
        policy = json.loads(args.policy.read_text(encoding="utf-8"))
        if args.command == "plan":
            for name, bench in plan(policy, args.hardware, args.out_dir):
                print("\t".join([name, *bench]))
        elif args.command == "gate-config":
            common = common_settings(policy)
            gate = common["idle_gate"]
            print(gate["consecutive"], gate["interval_s"], gate["max_samples"], common["settle_s"])
        else:
            gate = common_settings(policy)["idle_gate"]
            idle, cpu, gpu_max = idle_sample(json.load(sys.stdin), gate)
            print(f"{'idle' if idle else 'busy'} cpu={cpu} gpu_max={gpu_max}")
    except (ValueError, KeyError, TypeError) as exc:
        print(f"headline_remeasure: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
