#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Verify a d3d12be-result.csv against the requested console selftest profile."""

import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d3d12_selftest_contract  # noqa: E402

FIELDS = "type n k ncols rel_err gpu_ms packed_gbs ok d3d12_ran host date error".split()
HARDWARE = ("xbox-series-s", "xbox-series-x")
HOST_LABELS = {"xbox-series-s", "xbox-unknown", *(sku + "-declared" for sku in HARDWARE)}
# run_d3d12_selftest's producer contract: the MUL_MAT and GET_ROWS cases, the
# tolerances and the throughput floors are read from the C++ sources
# (d3d12_selftest_contract.py), not repeated here. The CSV type includes the
# operation (bare quant names are MUL_MAT) and, for RoPE, the mode and staged
# variant.
CONTRACT = d3d12_selftest_contract.load()
BIAS = ("add_f32", 129, 0, 2)
# #757: every float equals ggml-cpu ("match=exact") or the DAZ+FTZ reference
# ("match=ftz", the Series S GPU flushes subnormals). "-" is the note of
# packages before the annotation, whose check was exact identity.
BIAS_MATCH = re.compile(r"-|match=(?:exact|ftz)")
CACHE = ("cache_add_q4_0", 1, 256, 1)
CACHE_LOG = "[xllama] d3d12be: activation cache graph cases"
# The opt-in cases come from the contract too: d3d12-rope.txt (in the order the
# selftest emits them), d3d12-prefill-columns.txt = 4 (#778, row and column
# tails of the four-column prefill kernels) and d3d12-gpu-quant.txt (below).
# d3d12-prefill-columns.txt = 8 runs those tails too (its nine-column Q4_0 rows
# then take the eight-column kernel) and adds the eight-column cases. A package
# whose eight-column pipelines failed logs prefill_columns=4, so the 8 profile
# refuses it.
PREFILL_COLUMNS_LOG = "[xllama] d3d12: prefill_columns=4"
PREFILL_COLUMNS_8_LOG = "[xllama] d3d12: prefill_columns=8"
# d3d12-gpu-quant.txt = 1 (ADR 0017): the q8 copy the GPU wrote for a real
# MUL_MAT against the host twin, byte for byte (rel_err is the mismatch
# fraction, so 0), in place and staged.
GPU_QUANT_LOG = "[xllama] d3d12: gpu_quant=1"
# The selftest producer logs the process memory limit; uwp-constraints.md §5
# maps it to the App or Game designation. Throughput floors assume Game
# (store-edition.md D1), so under App only the correctness gates apply.
DESIGNATION_LINE = re.compile(r"^\[xllama\] d3d12be: app_memory_limit_mb=(\d+)$", re.M)
DESIGNATIONS = {1024: "App", 5120: "Game"}
UNAVAILABLE = re.compile(r"^\[xllama\] d3d12: optional (q5_k|iq4_xs|iq3_xxs|q8_0) "
                         r"t(?:64|128) pipeline unavailable: .+ — type stays on CPU$", re.M)


def inventory(unavailable, bias, rope, prefill_columns=False, gpu_quant=False):
    expected = {("get_rows_q6_k", n, k, 6) for n, k in CONTRACT.get_rows_cases}
    expected.update(case for case in CONTRACT.mul_mat_cases if case[0] not in unavailable)
    if bias:
        expected.add(BIAS)
    if rope:
        expected.update(CONTRACT.rope_cases)
    if prefill_columns:
        expected.update(CONTRACT.prefill_tail_cases)
    if prefill_columns == 8:
        expected.update(CONTRACT.prefill_c8_cases)
    if gpu_quant:
        expected.update(CONTRACT.gpu_quant_cases)
    return expected


def designation(log):
    """Return (name, limit_mb) from this run's log, or None if the line is absent."""
    found = DESIGNATION_LINE.findall(log)
    if not found:
        return None
    if len(found) != 1:
        raise ValueError("more than one app_memory_limit_mb line in the run log")
    limit = int(found[0])
    if limit not in DESIGNATIONS:
        raise ValueError(f"app_memory_limit_mb={limit} is neither App (1024) nor Game (5120)")
    return DESIGNATIONS[limit], limit


def verify(stream, log="", bias=False, rope=False, allow_unavailable=False, hardware=None,
           prefill_columns=False, throughput=True, gpu_quant=False, require_q8_0=False):
    # prefill_columns: False, 4 (True, the four-column profile) or 8.
    prefill_columns = 4 if prefill_columns is True else prefill_columns
    if prefill_columns not in (False, 4, 8):
        raise ValueError(f"invalid prefill_columns profile {prefill_columns!r}")
    if hardware is not None and hardware not in HARDWARE:
        raise ValueError(f"invalid hardware declaration {hardware!r}")
    expected_host = hardware + "-declared" if hardware else None
    found_unavailable = set(UNAVAILABLE.findall(log))
    if require_q8_0 and "q8_0" in found_unavailable:
        # The WARP signing profile: a Q8_0 PSO that failed to create (e.g. a
        # DXIL signing rejection) degrades silently to the CPU, so green
        # checks alone never proved the blobs loaded. Console receipts keep
        # accepting the unavailable state via allow_unavailable.
        raise ValueError("q8_0 pipeline unavailable in this run: the WARP profile "
                         "requires the Q8_0 DXIL to load and dispatch")
    unavailable = found_unavailable if allow_unavailable else set()
    if require_q8_0:
        unavailable.discard("q8_0")
    expected = inventory(unavailable, bias, rope, prefill_columns, gpu_quant)
    if bias and CACHE_LOG in log.splitlines():
        expected.add(CACHE)
    mul_mat_types = {case[0] for case in CONTRACT.mul_mat_cases}
    rope_keys = set(CONTRACT.rope_cases)
    reader = csv.DictReader(stream, strict=True)
    if sorted(reader.fieldnames or []) != sorted(FIELDS):
        raise ValueError("missing, duplicate or unexpected CSV column")
    seen = set()
    ordered = []
    for row in reader:
        if None in row or any(not (row[k] or "").strip() for k in FIELDS):
            raise ValueError(f"line {reader.line_num}: incomplete or overlong row")
        host = row["host"]
        if host not in HOST_LABELS:
            raise ValueError(f"line {reader.line_num}: unknown host label {host!r}")
        if expected_host is None:
            expected_host = host  # Unqualified replay still requires one consistent receipt.
        if host != expected_host:
            raise ValueError(f"line {reader.line_num}: host {host!r}, expected {expected_host!r}")
        try:
            timestamp = datetime.strptime(row["date"], "%Y-%m-%dT%H:%M:%SZ")
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: invalid UTC date") from exc
        if timestamp.isoformat(timespec="seconds") + "Z" != row["date"]:
            raise ValueError(f"line {reader.line_num}: noncanonical UTC date")
        typ = row["type"]
        key = (typ, *(int(row[k]) for k in ("n", "k", "ncols")))
        if key not in expected:
            raise ValueError(f"unexpected case {key}")
        if key in seen:
            raise ValueError(f"duplicate case {key}")
        seen.add(key)
        ordered.append(key)
        if row["ok"] != "1" or row["d3d12_ran"] != "1":
            raise ValueError(f"{key}: requires ok=1 and d3d12_ran=1")
        err, ms, gbs = (float(row[k]) for k in ("rel_err", "gpu_ms", "packed_gbs"))
        if not all(math.isfinite(x) and x >= 0 for x in (err, ms, gbs)):
            raise ValueError(f"{key}: invalid metric")
        # RoPE reports NMSE. GET_ROWS compares exactly; the bias ADD per float against
        # ggml-cpu or its DAZ+FTZ reference, with the note naming which (#757).
        if key in rope_keys:
            note = re.fullmatch(r"nmse=(\S+) max_abs=(\S+) bit_identical=[01]", row["error"])
            if not note:
                raise ValueError(f"{key}: missing RoPE comparison")
            nmse, max_abs = map(float, note.groups())
            if nmse != err or not math.isfinite(max_abs) or max_abs < 0:
                raise ValueError(f"{key}: invalid RoPE comparison")
            tolerance = CONTRACT.rope_nmse_tol
        elif key == BIAS:
            if not BIAS_MATCH.fullmatch(row["error"]):
                raise ValueError(f"{key}: {row['error']}")
            tolerance = 0
        else:
            if row["error"] != "-":
                raise ValueError(f"{key}: {row['error']}")
            tolerance = CONTRACT.rel_tol if typ in mul_mat_types else 0
        if err > tolerance:
            raise ValueError(f"{key}: rel_err {err} exceeds {tolerance}")
        if throughput and typ in mul_mat_types and CONTRACT.speed_gated(*key):
            floor = CONTRACT.min_gbs(typ)
            if gbs < floor:
                raise ValueError(f"{key}: packed_gbs {gbs} below {floor}")
    if expected - seen:
        raise ValueError(f"missing cases {sorted(expected - seen)}")
    if bias and (ordered[0] != BIAS or "[xllama] d3d12be: bias ADD cold_scratch=1" not in log.splitlines()
                 or not re.search(r"^\[xllama\] d3d12be: add_f32 .* ok=1 err=(?:-|match=(?:exact|ftz))$", log, re.M)):
        raise ValueError("first cold bias ADD success missing")
    if rope and ([key for key in ordered if key in rope_keys] != CONTRACT.rope_cases
                 or "[xllama] d3d12be: rope cold_scratch=1" not in log.splitlines()):
        raise ValueError("ordered RoPE cases or cold scratch proof missing")
    if prefill_columns == 4 and PREFILL_COLUMNS_LOG not in log.splitlines():
        raise ValueError("four-column prefill pipelines were not created in this run")
    if prefill_columns == 8 and PREFILL_COLUMNS_8_LOG not in log.splitlines():
        raise ValueError("eight-column prefill pipelines were not created in this run")
    if gpu_quant and GPU_QUANT_LOG not in log.splitlines():
        raise ValueError("GPU quantize pipelines were not created in this run")
    return len(seen)


def uint_field(report, key, bits):
    value = report.get(key)
    if key not in report or (value is not None and
                             (type(value) is not int or not 0 <= value < (1 << bits))):
        raise ValueError(f"invalid capability {key}")
    return value


def verify_queue(name, queue, query_frequency):
    if not isinstance(queue, dict) or type(queue.get("created")) is not bool:
        raise ValueError(f"missing {name} queue creation result")
    create_hr = uint_field(queue, "create_hresult", 32)
    if create_hr is None or queue["created"] != (create_hr < (1 << 31)):
        raise ValueError(f"inconsistent {name} queue creation result")
    timestamp_hr = uint_field(queue, "timestamp_frequency_hresult", 32)
    frequency = uint_field(queue, "timestamp_frequency_hz", 64)
    if (timestamp_hr is not None) != (queue["created"] and query_frequency):
        raise ValueError(f"inconsistent {name} queue timestamp query")
    if (frequency is not None) != (timestamp_hr is not None and timestamp_hr < (1 << 31)):
        raise ValueError(f"inconsistent {name} queue timestamp frequency")
    if uint_field(queue, "device_removed_reason_hresult", 32) is None:
        raise ValueError(f"missing {name} queue device-removed reason")


def verify_capabilities(caps):
    """Validate the fields accompanying a successful console GPU selftest.

    Schema 3 (#933): the capture creates nothing on the backend's device, so
    it reports the backend's own DIRECT queue and must not report a COMPUTE or
    COPY queue. Schema 4 adds `shader_model_highest`, the HighestShaderModel the
    runtime returned; `shader_model_through_6_4` must then be it clamped to 6.4. Schema 2 is the recorded receipts: the capture created both
    as temporary queues, and each queue carries GetDeviceRemovedReason read
    right after it; removal, once seen, is sticky. In both, the DIRECT queue
    must report an intact device.
    """
    if (not isinstance(caps, dict) or type(caps.get("schema_version")) is not int
            or caps["schema_version"] not in (2, 3, 4)):
        raise ValueError("unknown D3D12 capability schema")
    probed = ("direct", "compute", "copy") if caps["schema_version"] == 2 else ("direct",)
    if caps["schema_version"] >= 3 and ("compute_queue" in caps or "copy_queue" in caps):
        raise ValueError("a schema 3 receipt must not report a COMPUTE or COPY queue")
    if caps.get("device_created") is not True or caps.get("backend_ready") is not True:
        raise ValueError("selftest requires a created device and a ready backend")
    luid = caps.get("adapter_luid")
    if not isinstance(luid, str) or not re.fullmatch(r"[0-9a-f]{8}:[0-9a-f]{8}", luid):
        raise ValueError("invalid adapter_luid")
    if caps.get("uma") is not True or caps.get("cache_coherent_uma") is not True:
        raise ValueError("ready backend requires cache-coherent UMA")
    for key in ("software_adapter", "wave_ops", "native_16bit_shader_ops",
                "copy_queue_timestamp_queries_supported"):
        if key not in caps or (caps[key] is not None and type(caps[key]) is not bool):
            raise ValueError(f"invalid capability {key}")
    if caps["software_adapter"] is True:
        raise ValueError("software adapter cannot establish a console GPU result")
    for key, allowed in (("feature_level_through_12_1", ("11.0", "11.1", "12.0", "12.1")),
                         ("shader_model_through_6_4", ("5.1", "6.0", "6.1", "6.2", "6.3", "6.4"))):
        if key not in caps or (caps[key] is not None and caps[key] not in allowed):
            raise ValueError(f"invalid capability {key}")
    models = ("5.1",) + tuple(f"6.{minor}" for minor in range(10))
    if caps["schema_version"] >= 4:
        if "shader_model_highest" not in caps or (caps["shader_model_highest"] is not None
                                                  and caps["shader_model_highest"] not in models):
            raise ValueError("invalid capability shader_model_highest")
        raw = caps["shader_model_highest"]
        clamped = None if raw is None else min(raw, "6.4", key=models.index)
        if caps["shader_model_through_6_4"] != clamped:
            raise ValueError("shader_model_through_6_4 is not shader_model_highest clamped to 6.4")
    elif "shader_model_highest" in caps:
        raise ValueError("schema 2 and 3 have no shader_model_highest")
    for key, bits in (("wave_lane_count_min", 32), ("wave_lane_count_max", 32),
                      ("local_budget_bytes", 64), ("local_usage_bytes", 64)):
        uint_field(caps, key, bits)
    for key, allowed in (("resource_binding_tier", (1, 2, 3)), ("resource_heap_tier", (1, 2))):
        tier = uint_field(caps, key, 32)
        if tier is not None and tier not in allowed:
            raise ValueError(f"invalid {key}")
    for group in (("wave_ops", "wave_lane_count_min", "wave_lane_count_max"),
                  ("local_budget_bytes", "local_usage_bytes"), ("resource_binding_tier", "resource_heap_tier")):
        if len({caps[key] is None for key in group}) != 1:
            raise ValueError(f"incomplete capability query {group[0]}")
    if caps["wave_ops"] and not 0 < caps["wave_lane_count_min"] <= caps["wave_lane_count_max"]:
        raise ValueError("invalid wave lane counts")
    root_hr = uint_field(caps, "root_signature_query_hresult", 32)
    if root_hr is None or "root_signature_through_1_1" not in caps:
        raise ValueError("missing root signature query")
    root = caps["root_signature_through_1_1"]
    if root_hr < (1 << 31):
        valid_root = root in ("1.0", "1.1")
    else:
        valid_root = root == "1.0" if root_hr == 0x80070057 else root is None
    if not valid_root:
        raise ValueError("inconsistent root signature result")
    for name in probed:
        verify_queue(name, caps.get(name + "_queue"),
                     name != "copy" or caps["copy_queue_timestamp_queries_supported"] is True)
    removed = [caps[name + "_queue"]["device_removed_reason_hresult"] != 0 for name in probed]
    if removed[0]:
        raise ValueError("device was removed before the capability probes")
    if removed != sorted(removed):
        raise ValueError("inconsistent device-removed reasons")
    if not caps["direct_queue"]["created"] or caps.get("backend_timestamp_resources_ready") is not True:
        raise ValueError("timed selftest requires the direct queue and backend timestamp resources")


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate D3D12 capability field")
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--hardware", choices=HARDWARE,
                        help="require this exact operator declaration in every device-produced row")
    parser.add_argument("--run-log", type=Path, help="console log slice for this run")
    parser.add_argument("--capabilities", type=Path, help="device capability JSON from this run")
    parser.add_argument("--require-bias-add", action="store_true")
    parser.add_argument("--require-activation-cache", action="store_true",
                        help="require the bias profile and its projection/write/projection graph")
    parser.add_argument("--require-rope", action="store_true")
    parser.add_argument("--require-prefill-columns", action="store_true",
                        help="d3d12-prefill-columns.txt = 4: require the four-column tail cases")
    parser.add_argument("--require-prefill-columns-8", action="store_true",
                        help="d3d12-prefill-columns.txt = 8: require those tail cases and the "
                             "eight-column Q4_0 cases")
    parser.add_argument("--require-gpu-quant", action="store_true",
                        help="d3d12-gpu-quant.txt = 1: require the byte-exact GPU quantize rows")
    parser.add_argument("--allow-unavailable-mmv", action="store_true",
                        help="omit optional types whose pipeline initialization failed in this run")
    parser.add_argument("--require-q8-0", action="store_true",
                        help="WARP signing profile: the Q8_0 pipelines must have created and "
                             "their selftest rows executed; q8_0 unavailable fails")
    args = parser.parse_args()
    args.require_bias_add |= args.require_activation_cache
    try:
        if (args.allow_unavailable_mmv or args.require_bias_add or args.require_rope
                or args.require_prefill_columns or args.require_prefill_columns_8
                or args.require_gpu_quant
                or args.require_q8_0 or args.hardware) and not args.run_log:
            raise ValueError("profile requires --run-log")
        if args.require_prefill_columns and args.require_prefill_columns_8:
            raise ValueError("--require-prefill-columns and --require-prefill-columns-8 "
                             "are different runs")
        prefill = 8 if args.require_prefill_columns_8 else 4 if args.require_prefill_columns else False
        log = args.run_log.read_text(errors="replace") if args.run_log else ""
        run = designation(log)
        if args.capabilities:
            verify_capabilities(json.loads(args.capabilities.read_text(), object_pairs_hook=unique_fields))
        if args.require_activation_cache and CACHE_LOG not in log.splitlines():
            raise ValueError("activation cache graph run missing")
        with args.csv.open(newline="") as stream:
            count = verify(stream, log, args.require_bias_add, args.require_rope,
                           args.allow_unavailable_mmv, args.hardware, prefill,
                           throughput=run is None or run[0] == "Game",
                           gpu_quant=args.require_gpu_quant, require_q8_0=args.require_q8_0)
        # A SKU-bound run must state its designation; older receipts replay without it.
        if args.hardware and run is None:
            raise ValueError("run log has no app_memory_limit_mb line; designation unknown")
    except (ValueError, OSError, csv.Error) as exc:
        print(f"GATE=FAIL ({exc})", file=sys.stderr)
        return 1
    print(f"Hardware declaration matched: {args.hardware}" if args.hardware
          else "Hardware declaration was not requested")
    if run is None:
        print("Designation was not recorded")
    else:
        print(f"Designation: {run[0]} (app_memory_limit_mb={run[1]})")
    print(f"Verified {count} distinct selftest cases")
    if run is not None and run[0] == "App":
        # Not a release acceptance: published figures require Game (store-edition.md D1).
        print("Throughput gates not applicable under App\nGATE=CORRECTNESS-PASS")
    else:
        print("GATE=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
