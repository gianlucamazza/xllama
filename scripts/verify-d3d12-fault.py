#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Verify a d3d12fault-result.json: the console fault probe's receipt (#714).

The pass rule is d3d12_fault_probe_passes in src/bridge/d3d12_fault_probe.cpp.
This file applies the same rule to the recorded fields and requires the same
answer as the receipt's own "pass", so the two cannot drift unnoticed. The
limits are read from the C++ headers, never restated here:

  schema             kD3d12FaultProbeSchema     include/xllama/d3d12_fault_probe.h
  stall_min_ms       kSubmissionWaitLimit       include/xllama/d3d12_submission.h
  stall_max_ms       kD3d12FaultStallMaxMs      include/xllama/d3d12_fault_probe.h
  retire_limit_ms    kD3d12FaultRetireLimitMs   include/xllama/d3d12_fault_probe.h
  pinned             kD3d12FaultPinnedBuffers   include/xllama/d3d12_fault_probe.h
  rel_tol            kD3d12SelftestRelTol       include/xllama/ggml_d3d12.h
  weight_mib_max     kD3d12FaultWeightMibMax    include/xllama/d3d12_fault_probe.h
  checked_rows       kD3d12FaultCheckedRows     include/xllama/d3d12_fault_probe.h

The memory fields are recordings (#882). The rule requires a DXGI local reading
at every stage of a large-weight run and sets no bound on any value; this file
prints the differences a reader compares.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE_HEADER = ROOT / "include/xllama/d3d12_fault_probe.h"
SUBMISSION_HEADER = ROOT / "include/xllama/d3d12_submission.h"
BACKEND_HEADER = ROOT / "include/xllama/ggml_d3d12.h"
FALLBACK_SOURCE = ROOT / "src/bridge/llama_gpu.h"

HARDWARE = ("xbox-series-s", "xbox-series-x")
SNAPSHOT = {"disabled": bool, "pending": bool, "accepted": bool, "unresolved": bool,
            "target": int, "completed": int, "pinned": int, "pinned_bytes": int}
# The memory stages, in the order the probe records them.
STAGES = ("before_init", "after_init", "after_weights", "before_fault", "after_fault",
          "after_teardown", "after_retirement", "after_cpu_request")
MEMORY = {"working_set_mb": int, "gpu_local_available": bool, "gpu_local_usage_mb": int,
          "gpu_local_budget_mb": int}
SCHEMA = {
    "schema_version": int,
    "host": str,
    "app_memory_limit_mb": int,
    "weight": {"mib_requested": int, "rows": int, "k": int, "bytes": int},
    "control": {"ok": bool, "rel_err": (float, type(None)), "rows_checked": int},  # null: not finite
    "blocked": {"status": str, "elapsed_ms": int},
    "after_fault": SNAPSHOT,
    "after_teardown": SNAPSHOT,
    "final": SNAPSHOT,
    "retire_ms": int,
    "device_removed_reason_hresult": int,
    "memory": {stage: MEMORY for stage in STAGES},
    "cpu_request": {"model": str, "success": bool, "tokens": int, "gpu_layers_requested": int,
                    "gpu_layers": int, "error": str},
    "error": str,
    "pass": bool,
    "why": str,
}
# What the probe process logs. The first is the probe's own verdict line
# (uwp/inference-bridge.cpp); the second is the shared load path declining the
# disabled backend (FALLBACK_SOURCE), independent of the receipt.
VERDICT_LINE = re.compile(r"^\[xllama\] d3d12fault: pass=([01]) why=(.*)$", re.M)
FALLBACK_LINE = "[xllama] gguf gpu layers: d3d12 backend unavailable, using the CPU"


def _read_int(path, pattern):
    match = re.search(pattern, path.read_text(encoding="utf-8"))
    if not match:
        raise RuntimeError(f"{path}: no match for {pattern!r}")
    return int(match.group(1))


def _read_float(path, pattern):
    match = re.search(pattern, path.read_text(encoding="utf-8"))
    if not match:
        raise RuntimeError(f"{path}: no match for {pattern!r}")
    return float(match.group(1))


def limits(probe_header=PROBE_HEADER, submission_header=SUBMISSION_HEADER,
           backend_header=BACKEND_HEADER):
    """The rule's numbers, from the headers that own them."""
    text = probe_header.read_text(encoding="utf-8")
    # The lower bound is the backend's wait limit; fail loudly if the header stops deriving it.
    if not re.search(r"kD3d12FaultStallMinMs\s*=\s*std::chrono::milliseconds\("
                     r"d3d12c::kSubmissionWaitLimit\)\.count\(\)\s*;", text):
        raise RuntimeError(f"{probe_header}: kD3d12FaultStallMinMs is not kSubmissionWaitLimit")
    return {
        "schema": _read_int(probe_header, r"kD3d12FaultProbeSchema\s*=\s*(\d+)\s*;"),
        "stall_min_ms": 1000 * _read_int(
            submission_header, r"std::chrono::seconds\s+kSubmissionWaitLimit\s*\{\s*(\d+)\s*\}"),
        "stall_max_ms": _read_int(probe_header, r"kD3d12FaultStallMaxMs\s*=\s*(\d+)\s*;"),
        "retire_limit_ms": _read_int(probe_header, r"kD3d12FaultRetireLimitMs\s*=\s*(\d+)\s*;"),
        "pinned": _read_int(probe_header, r"kD3d12FaultPinnedBuffers\s*=\s*(\d+)\s*;"),
        "rel_tol": _read_float(backend_header,
                               r"double\s+kD3d12SelftestRelTol\s*=\s*([0-9.]+e-?[0-9]+)\s*;"),
        "weight_mib_max": _read_int(probe_header, r"kD3d12FaultWeightMibMax\s*=\s*(\d+)\s*;"),
        "checked_rows": _read_int(probe_header, r"kD3d12FaultCheckedRows\s*=\s*(\d+)\s*;"),
    }


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate receipt field")
    return fields


def check_shape(value, schema, where="receipt"):
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{where} is not an object")
        if set(value) != set(schema):
            odd = sorted(set(value) ^ set(schema))
            raise ValueError(f"{where} fields differ from the schema: {', '.join(odd)}")
        for name, part in schema.items():
            check_shape(value[name], part, f"{where}.{name}" if where != "receipt" else name)
    elif isinstance(schema, tuple):  # a number, or null
        if isinstance(value, bool) or not isinstance(value, (int, float, type(None))):
            raise ValueError(f"{where} is not a number or null")
    elif schema is int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{where} is not a non-negative integer")
    elif not isinstance(value, schema):
        raise ValueError(f"{where} is not a {schema.__name__}")


def why_failed(r, lim):
    """d3d12_fault_probe_passes, condition for condition. None when it passes."""
    fault, teardown, final, cpu = r["after_fault"], r["after_teardown"], r["final"], r["cpu_request"]
    elapsed, rel_err = r["blocked"]["elapsed_ms"], r["control"]["rel_err"]
    weight, mib = r["weight"], r["weight"]["mib_requested"]
    want_rows = min(weight["rows"], lim["checked_rows"])
    missing = [stage for stage in STAGES if not r["memory"][stage]["gpu_local_available"]]
    checks = (
        (not r["error"], f"probe error: {r['error']}"),
        (mib == 0 or weight["bytes"] >= mib << 20,
         f"weight of {weight['bytes']} bytes is below the requested {mib} MiB"),
        (r["control"]["ok"], "control graph failed"),
        (rel_err is not None and rel_err <= lim["rel_tol"],
         "control result exceeds the selftest tolerance"),
        (r["control"]["rows_checked"] == want_rows,
         f"control compared {r['control']['rows_checked']} of {want_rows} rows"),
        (r["blocked"]["status"] == "failed",
         f"blocked graph did not fail: status {r['blocked']['status']}"),
        (elapsed >= lim["stall_min_ms"],
         f"blocked call returned after {elapsed} ms, before the {lim['stall_min_ms']} ms wait limit"),
        (elapsed < lim["stall_max_ms"],
         f"blocked call took {elapsed} ms, limit {lim['stall_max_ms']} ms"),
        (fault["disabled"], "backend not disabled after the fault"),
        (fault["pending"], "submission not pending after the fault"),
        (fault["accepted"], "queue did not accept the marker"),
        (fault["unresolved"], "submission not marked unresolved"),
        (fault["completed"] < fault["target"],
         "fence already at the marker after the fault: the queue was not held"),
        (fault["pinned"] == lim["pinned"],
         f"{fault['pinned']} buffers pinned after the fault, expected {lim['pinned']}"),
        (fault["pinned_bytes"] >= weight["bytes"],
         f"{fault['pinned_bytes']} bytes pinned after the fault, below the {weight['bytes']}-byte weight"),
        (teardown["pinned"] == fault["pinned"],
         f"pinned buffers changed across GGML teardown: {fault['pinned']} then {teardown['pinned']}"),
        (final["pinned"] == 0, f"{final['pinned']} buffers still pinned after the release"),
        (r["retire_ms"] <= lim["retire_limit_ms"],
         f"release took {r['retire_ms']} ms, limit {lim['retire_limit_ms']} ms"),
        (not final["pending"], "submission still pending after the release"),
        (final["target"] == fault["target"] and final["completed"] == final["target"],
         "fence did not reach the stalled marker: the release is not its completion"),
        (final["disabled"], "backend re-enabled after the release"),
        (r["device_removed_reason_hresult"] == 0,
         f"device removed (0x{r['device_removed_reason_hresult']:08x}): "
         "the release is not a late completion"),
        (cpu["gpu_layers_requested"] > 0, "CPU request asked for no GPU layers"),
        (cpu["success"], f"CPU request failed: {cpu['error']}"),
        (cpu["tokens"] >= 1, "CPU request generated no token"),
        (cpu["gpu_layers"] == 0, f"CPU request ran with {cpu['gpu_layers']} GPU layers"),
        (mib == 0 or not missing, f"no DXGI local reading at {(missing or [''])[0]}"),
    )
    return next((why for ok, why in checks if not ok), None)


def verify(receipt, hardware=None, log=None, lim=None, weight_mib=None):
    """Raise ValueError unless the receipt passes. Returns the receipt.

    weight_mib: the size the run asked for (0: the small weight); None checks none."""
    lim = lim or limits()
    check_shape(receipt, SCHEMA)
    if receipt["schema_version"] != lim["schema"]:
        raise ValueError(f"unknown fault receipt schema {receipt['schema_version']}")
    if hardware and receipt["host"] != hardware + "-declared":
        raise ValueError(f"host {receipt['host']!r}, expected '{hardware}-declared'")
    got_mib = receipt["weight"]["mib_requested"]
    if weight_mib is not None and got_mib != weight_mib:
        raise ValueError(f"weight size {got_mib} MiB, expected {weight_mib} MiB")
    why = why_failed(receipt, lim)
    # The device applied the same rule. Disagreement means the two copies drifted.
    if receipt["pass"] != (why is None) or receipt["why"] != (why or ""):
        raise ValueError(f"receipt verdict pass={receipt['pass']} why={receipt['why']!r} "
                         f"disagrees with this verifier ({why or 'pass'})")
    if why is not None:
        raise ValueError(why)
    if log is not None:
        verdicts = VERDICT_LINE.findall(log)
        if verdicts != [("1", "-")]:
            raise ValueError("run log lacks exactly one 'd3d12fault: pass=1 why=-' line")
        if FALLBACK_LINE not in log.splitlines():
            raise ValueError("run log lacks the CPU fallback line of the model load")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--hardware", choices=HARDWARE,
                        help="require this exact operator declaration in the receipt")
    parser.add_argument("--run-log", type=Path, help="console log slice for this run")
    parser.add_argument("--weight-mib", type=int,
                        help="require this weight size in MiB in the receipt (0: the small weight)")
    args = parser.parse_args()
    try:
        if args.hardware and not args.run_log:
            raise ValueError("--hardware requires --run-log")
        log = args.run_log.read_text(errors="replace").replace("\r\n", "\n") if args.run_log else None
        receipt = verify(json.loads(args.receipt.read_text(), object_pairs_hook=unique_fields),
                         args.hardware, log, weight_mib=args.weight_mib)
    except (ValueError, OSError) as exc:
        print(f"GATE=FAIL ({exc})", file=sys.stderr)
        return 1
    fault, weight, memory = receipt["after_fault"], receipt["weight"], receipt["memory"]
    print(f"Hardware declaration matched: {args.hardware}" if args.hardware
          else "Hardware declaration was not requested")
    size = f"{weight['mib_requested']} MiB requested" if weight["mib_requested"] else "small"
    print(f"Weight: {weight['rows']} x {weight['k']} Q4_0, {weight['bytes']} bytes ({size})")
    print(f"Control matched the CPU reference on {receipt['control']['rows_checked']} rows: "
          f"rel_err={receipt['control']['rel_err']:.3g}")
    print(f"Blocked graph failed after {receipt['blocked']['elapsed_ms']} ms; "
          f"{fault['pinned']} buffers ({fault['pinned_bytes']} bytes) held across GGML teardown, "
          f"released {receipt['retire_ms']} ms after the queue")
    print(f"Memory (app_memory_limit_mb={receipt['app_memory_limit_mb']}): "
          "stage, working set MB, DXGI local usage/budget MB")
    for stage in STAGES:
        m = memory[stage]
        gpu = (f"{m['gpu_local_usage_mb']}/{m['gpu_local_budget_mb']}"
               if m["gpu_local_available"] else "unavailable")
        print(f"  {stage}: {m['working_set_mb']}, {gpu}")
    # The differences #882 reads; recordings, not conditions.
    for later, earlier in (("after_init", "before_init"), ("after_weights", "after_init"),
                           ("after_teardown", "after_retirement")):
        a, b = memory[later], memory[earlier]
        gpu = (f"{a['gpu_local_usage_mb'] - b['gpu_local_usage_mb']:+d} MB"
               if a["gpu_local_available"] and b["gpu_local_available"] else "unavailable")
        print(f"  {later} - {earlier}: working set "
              f"{a['working_set_mb'] - b['working_set_mb']:+d} MB, DXGI local {gpu}")
    print(f"CPU request on {receipt['cpu_request']['model']}: "
          f"{receipt['cpu_request']['tokens']} tokens, 0 GPU layers")
    print("GATE=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
