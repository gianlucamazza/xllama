#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Verify archived UA50TRC1 console runs, then replay their route through cache policies.

Both recorded arms (A2, B512) are first reconstructed with fixed-slot LRU and checked against
every recorded counter. Only then may --policy/--slots/--byte-budget/--sweep evaluate other
policies on that route. One archived route is one workload: results are an offline bound on
it, not a held-out comparison or a runtime speed claim.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import moe_cache_policies as policies
import moe_trace as v1

DEFAULT_SLOTS = (1, 2, 8, 32, 128, 512, 1024, 2048, 4096)
MIB = 1024 * 1024
DEFAULT_BYTE_BUDGETS = (16 * MIB, 128 * MIB, 512 * MIB, 1280 * MIB, 4096 * MIB)


def percentile(values, fraction):
    # Nearest rank on the sorted values.
    if not values:
        raise ValueError("no frame with a recorded miss to take Reader percentiles from")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def token_fingerprint(ids):
    # UA50TRC1 stores FNV-1a over little-endian 32-bit token IDs in its footer.
    value = 14695981039346656037
    for token in ids:
        for byte in struct.pack("<i", token):
            value = (value ^ byte) * 1099511628211 & 0xffffffffffffffff
    return value


def reader_phase_times(record, trace, frames):
    # Each prompt token and subsequently fed token has its own synchronous
    # native frame. Reader and acquire times in a frame are cumulative.
    if (record["normal"] is not True or record["generation_complete"] is not True
            or record["threads"] != 1 or record["main_gpu"] != -1 or record["nonfused"] is not True
            or record["timing_includes_reader_wait"] is not True
            or record["hash_load_excluded_from_generation_timing"] is not True):
        raise ValueError("Reader timing requires a normal, serial, nonfused CPU generation")
    max_new, context, threads, max_prompt, pid = struct.unpack_from("<5I", trace, 44)
    prompt = record["prompt_ids"]
    samples = record["generated_samples"]
    if ((max_new, context, threads, pid) != (record["max_new"], record["context_resolved"], 1, record["pid"])
            or not 0 < len(prompt) <= min(128, max_prompt) or not 0 < len(samples) <= min(384, max_new)
            or frames != len(prompt) + len(samples) - 1):
        raise ValueError("Reader timing: trace and output frame bindings differ")
    generated = [sample["id"] for sample in samples]
    token_ids = (token_fingerprint(prompt), token_fingerprint(generated))
    if token_ids != struct.unpack_from("<2Q", trace, v1.FOOTER_OFFSET + 14 * 8):
        raise ValueError("Reader timing: trace and output token histories differ")
    workload = json.dumps([record["template_sha256"], context, max_new, prompt, generated],
                          separators=(",", ":")).encode()

    start, prefilled, end = (record[k] for k in ("start_ns", "prefilled_ns", "end_ns"))
    first_begin, first_end = (samples[0][key] for key in ("sample_begin_ns", "sample_end_ns"))
    last_end = samples[-1]["sample_end_ns"]
    opened, post_sha = record["opening_including_pre_sha_end_ns"], record["post_sha_begin_ns"]
    clocks = (opened, start, prefilled, first_begin, first_end, last_end, end, post_sha,
              record["prefill_ns"], record["ttft_first_sample_ns"])
    if not all(type(value) is int and 0 <= value < 2**63 for value in clocks):
        raise ValueError("invalid native clock value")
    if not (opened <= start < prefilled <= first_begin <= first_end <= last_end <= end <= post_sha
            and prefilled - start == record["prefill_ns"]
            and first_end - start == record["ttft_first_sample_ns"]):
        raise ValueError("invalid native generation interval")
    previous = {"end_ns": start, "acquire_ns": 0, "reader_ns": 0, "misses": 0}
    per_miss = []
    for index in range(frames):
        frame = v1.frame_record(trace, index)
        begin, finish = frame["begin_ns"], frame["end_ns"]
        reader = frame["reader_ns"] - previous["reader_ns"]
        if not (previous["end_ns"] <= begin <= finish <= end and
                0 <= reader <= frame["acquire_ns"] - previous["acquire_ns"] <= finish - begin):
            raise ValueError(f"invalid frame timing at frame {index}")
        if index < len(prompt):
            if finish > prefilled:
                raise ValueError(f"frame {index} crosses prefill end")
            prefill_reader = frame["reader_ns"]
        elif begin < prefilled:
            raise ValueError(f"frame {index} begins before prefill end")
        if frame["misses"] > previous["misses"]:
            per_miss.append(reader / (frame["misses"] - previous["misses"]))
        previous = frame

    footer = v1.footer_counters(trace, v1.TIMING_COUNTERS)
    if (tuple(record["cache_ab"]["counters"][name] for name in v1.TIMING_COUNTERS) != footer
            or (previous["acquire_ns"], previous["reader_ns"], 0) != (footer[0], footer[2], footer[4])):
        raise ValueError("terminal Reader timing differs or clock error recorded")
    return {
        "workload_sha256": hashlib.sha256(workload).hexdigest(),
        "prefill": {"wall_ns": prefilled - start, "reader_ns": prefill_reader},
        "after_prefill": {"wall_ns": end - prefilled, "reader_ns": previous["reader_ns"] - prefill_reader},
        # The trace keeps cumulative Reader time per frame, not per read: these are
        # percentiles of each frame's mean Reader time per miss, in nanoseconds.
        "frame_mean_reader_ns_per_miss": {
            "frames": len(per_miss),
            **{name: percentile(per_miss, q) for name, q in (("p50", .5), ("p95", .95), ("p99", .99))},
        },
    }


def replay_profile(directory, receipt, profile, slots, reader_timing=False):
    run = receipt["runs"][profile]
    record_bytes = (directory / f"{profile}.output.json").read_bytes()
    if hashlib.sha256(record_bytes).hexdigest() != run["output_sha256"]:
        raise ValueError(f"{profile}: output SHA-256 mismatch")
    record = json.loads(record_bytes)
    if record["schema"] != "xllama-cache-ab-output-v1":
        raise ValueError(f"{profile}: unsupported output record")
    capture = record["cache_ab"]
    with (directory / f"{profile}.trace.bin").open("rb") as stream:
        trace = stream.read(v1.FILE_SIZE + 1)
    if len(trace) != v1.FILE_SIZE or trace[:8] != v1.MAGIC:
        raise ValueError(f"{profile}: invalid v1 trace length or magic")
    head = v1.header(trace)
    if (head["version"], head["length"], head["roles"], head["frame_capacity"], head["key_capacity"]) != (
        1, v1.FILE_SIZE, v1.ROLE_COUNT, v1.FRAME_CAPACITY, v1.KEY_CAPACITY
    ):
        raise ValueError(f"{profile}: unsupported trace layout")
    flags, frames, requests = head["flags"], head["frames"], head["requests"]
    status = capture["trace_status"]
    checkpoint_ok = trace[64:96].hex() == receipt["model"]["sha256"]
    if flags != 1 or status != "complete_replayable" or not checkpoint_ok:
        identity = "" if checkpoint_ok else ", checkpoint mismatch"
        raise ValueError(f"{profile}: trace status {status}, flags {flags}{identity}")
    trace_hash = hashlib.sha256(trace).hexdigest()
    if trace_hash != run["trace_sha256"]:
        raise ValueError(f"{profile}: trace SHA-256 mismatch")
    if capture["trace_flags"] != flags or capture["profile"] != profile.upper():
        raise ValueError(f"{profile}: output profile or completion flags disagree")
    if not (head["slots"] == capture["slots"] == run["cache_slots"] == slots):
        raise ValueError(f"{profile}: cache capacity mismatch")
    if not (0 < frames <= v1.FRAME_CAPACITY and frames == capture["decode_count"]
            and requests == frames * v1.REQUESTS_PER_FRAME and requests == capture["key_count"]):
        raise ValueError(f"{profile}: invalid frame or request count")
    for i in range(frames):
        frame = v1.frame_record(trace, i)
        first = i * v1.REQUESTS_PER_FRAME
        if (frame["index"], frame["first"], frame["end"], frame["state"]) != (
                i, first, first + v1.REQUESTS_PER_FRAME, v1.FRAME_COMPLETE):
            raise ValueError(f"{profile}: incomplete or discontinuous frame {i}")

    document = v1.v1_to_v2(trace, run["prompt_tokens"])
    replay = policies.simulate("lru", v1.v2_frames(document), slots, per_frame=True)
    hits, misses = replay["hits"], replay["misses"]
    computed = (requests, replay["requested_bytes"], hits, replay["hit_bytes"], misses,
                replay["evictions"], misses, replay["miss_bytes"], 0)
    footer = v1.footer_counters(trace)
    for name, actual, recorded in zip(v1.COUNTERS, computed, footer):
        if actual != recorded or actual != capture["counters"][name]:
            raise ValueError(f"{profile}: replay disagrees with recorded {name}")
    for i, cumulative in enumerate(replay["per_frame"]):
        frame = v1.frame_record(trace, i)
        if cumulative != (frame["hits"], frame["misses"]):
            raise ValueError(f"{profile}: replay disagrees with recorded hits or misses at frame {i}")
    if (run["route_requests"], run["cache_hits_from_log"], run["reader_logical_bytes_from_log"]) != (
        requests, hits, replay["miss_bytes"]
    ):
        raise ValueError(f"{profile}: summary counters disagree with the replay")

    report = {
        "trace_sha256": trace_hash,
        "route_sha256": v1.v1_route_sha256(trace, requests),
        "frames": frames, "slots": slots,
        **dict(zip(v1.COUNTERS, computed)),
        "request_hit_rate": replay["request_hit_rate"], "byte_hit_rate": replay["byte_hit_rate"],
    }
    if reader_timing:
        report["observed_phase_times"] = reader_phase_times(record, trace, frames)
    return report, document


def evaluate(document, names, slots, byte_budgets, leases, half_life):
    frames = v1.v2_frames(document)
    working = dict(request for frame in frames for request in frame)
    largest = max(role["slice_bytes"] for role in document["roles"])
    results = []
    for mode, budgets in (("slots", slots), ("bytes", byte_budgets)):
        for budget in budgets:
            bounds = policies.upper_bounds(frames, budget, mode, leases)
            for name in names:
                options = {"half_life": half_life} if name == "lfu-decay" else {}
                try:
                    result = policies.simulate(name, frames, budget, mode, leases, **options)
                except policies.PinnedCapacityError as exc:
                    results.append({"policy": name, "mode": mode, "capacity": budget,
                                    "leases": leases, "refused": str(exc)})
                    continue
                result["request_hit_upper_bound"] = bounds["request_hits"]
                result["hit_bytes_upper_bound"] = bounds["hit_bytes"]
                if mode == "bytes":
                    # The runtime sizes every slot for the largest slice (arena padding aside).
                    result["runtime_fixed_slots_at_budget"] = budget // largest
                results.append(result)
    return {
        "scope": "offline replay of one archived route (A2 and B512 share it); not held out",
        "route_sha256": document["route_sha256"],
        "source_route_sha256": document["source"]["route_sha256"],
        "distinct_keys": len(working),
        "working_set_bytes": sum(working.values()),
        "largest_slice_bytes": largest,
        "leases": leases,
        "results": results,
    }


def leases_value(text):
    if text == "frame":
        return text
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("leases must be >= 0 or 'frame'")
    return value


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def print_text(report):
    for profile in ("a2", "b512"):
        arm = report[profile]
        print(f"{profile}: {arm['frames']} frames, {arm['requests']} requests, {arm['hits']} hits, "
              f"{arm['evictions']} evictions, {arm['read_bytes']} logical Reader bytes "
              f"at {arm['slots']} slots; every recorded counter matches")
    evaluation = report.get("policies")
    if not evaluation:
        return
    print(f"\n{evaluation['scope']}; leases={evaluation['leases']}")
    print(f"{'mode':5} {'budget':>12} {'policy':10} {'req hit':>8} {'byte hit':>8} "
          f"{'miss MB/tok':>11} {'evictions':>9} {'req bound':>9}")
    for row in evaluation["results"]:
        if "refused" in row:
            print(f"{row['mode']:5} {row['capacity']:>12} {row['policy']:10} refused: {row['refused']}")
            continue
        bound = row["request_hit_upper_bound"] / row["requests"]
        print(f"{row['mode']:5} {row['capacity']:>12} {row['policy']:10} "
              f"{row['request_hit_rate']:8.4f} {row['byte_hit_rate']:8.4f} "
              f"{row['missed_bytes_per_token'] / 1e6:11.2f} {row['evictions']:9} {bound:9.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="console evidence directory with result.json")
    parser.add_argument("--reader-timing", action="store_true",
                        help="attribute archived synchronous Reader time to prefill and subsequent generation")
    parser.add_argument("--policy", action="append", choices=(*policies.POLICIES, "all"),
                        help="policy to evaluate on the verified route (repeatable; default all)")
    parser.add_argument("--slots", action="append", type=positive, default=[],
                        help="fixed-slot budget to evaluate (repeatable)")
    parser.add_argument("--byte-budget", action="append", type=positive, default=[],
                        help="byte budget to evaluate (repeatable)")
    parser.add_argument("--sweep", action="store_true",
                        help="add the default slot and byte budgets and the working set")
    parser.add_argument("--leases", type=leases_value, default=0,
                        help="earlier requests of a frame still leased during an acquire: an "
                             "integer or 'frame' (default 0, as recorded)")
    parser.add_argument("--half-life", type=positive, default=1024,
                        help="lfu-decay half-life in requests (default 1024)")
    parser.add_argument("--write-v2", type=Path, metavar="DIR",
                        help="write each verified arm as <profile>.route-v2.json in DIR")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args()
    if args.policy and not (args.slots or args.byte_budget or args.sweep):
        parser.error("--policy needs --slots, --byte-budget or --sweep")
    try:
        receipt = json.loads((args.directory / "result.json").read_bytes())
        if receipt["schema"] != "xllama-moe-console-run-v1":
            raise ValueError("unsupported console receipt")
        arms, documents = {}, {}
        for profile, slots in (("a2", 2), ("b512", 512)):
            arms[profile], documents[profile] = replay_profile(
                args.directory, receipt, profile, slots, args.reader_timing)
        if arms["a2"]["route_sha256"] != arms["b512"]["route_sha256"]:
            raise ValueError("profiles have different ordered requests or slice lengths")
        if args.reader_timing and (arms["a2"]["observed_phase_times"]["workload_sha256"] !=
                                   arms["b512"]["observed_phase_times"]["workload_sha256"]):
            raise ValueError("profiles have different timing workloads")
        report = {"checkpoint_sha256": receipt["model"]["sha256"], **arms}
        if args.slots or args.byte_budget or args.sweep:
            names = policies.POLICIES if not args.policy or "all" in args.policy else args.policy
            slots, byte_budgets = list(args.slots), list(args.byte_budget)
            if args.sweep:
                frames = v1.v2_frames(documents["a2"])
                working = dict(request for frame in frames for request in frame)
                slots += [*DEFAULT_SLOTS, len(working)]
                byte_budgets += [*DEFAULT_BYTE_BUDGETS, sum(working.values())]
            report["policies"] = evaluate(documents["a2"], names, sorted(set(slots)),
                                          sorted(set(byte_budgets)), args.leases, args.half_life)
        if args.write_v2:
            args.write_v2.mkdir(parents=True, exist_ok=True)
            for profile, document in documents.items():
                (args.write_v2 / f"{profile}.route-v2.json").write_text(
                    json.dumps(document, separators=(",", ":")) + "\n")
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        parser.exit(2, f"replay refused: {exc}\n")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_text(report)


if __name__ == "__main__":
    main()
