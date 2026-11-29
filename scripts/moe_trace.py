# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""MoE expert route traces: the archived UA50TRC1 v1 layout and the v2 schema.

v1 is the contributor's fixed-size binary trace writer in the project's
evidence/2026-11-16-moe-24b-console tag (patches/0005-ua50-cache-ab-llama.patch).
v2 (`xllama-moe-route-trace-v2`) is the self-describing JSON form documented in
bench/moe-streaming/README.md. This module decodes structure only; binding a
trace to a receipt, model and output record is the caller's job.
"""

import hashlib
import json
import struct

SCHEMA_V2 = "xllama-moe-route-trace-v2"

# v1 layout. All integers are little-endian.
MAGIC = b"UA50TRC1"
FILE_SIZE = 499904
ROLE_COUNT = 114
EXPERT_BITS = 6  # key = role << 6 | expert
FRAME_CAPACITY = 511
REQUESTS_PER_FRAME = ROLE_COUNT * 4
KEY_CAPACITY = FRAME_CAPACITY * REQUESTS_PER_FRAME
SIZES_OFFSET = 128
FRAMES_OFFSET = SIZES_OFFSET + ROLE_COUNT * 8
FRAME_BYTES = 64
KEYS_OFFSET = FRAMES_OFFSET + FRAME_CAPACITY * FRAME_BYTES
FOOTER_OFFSET = KEYS_OFFSET + KEY_CAPACITY * 2
COUNTERS = ("requests", "requested_bytes", "hits", "hit_bytes", "misses", "evictions",
            "read_calls", "read_bytes", "failures")
TIMING_COUNTERS = ("acquire_ns_total", "acquire_ns_max", "reader_ns_total", "reader_ns_max",
                   "clock_errors")
FRAME_COMPLETE = 3


def header(trace):
    """Return the v1 header fields after the magic."""
    names = ("version", "flags", "length", "roles", "frame_capacity", "key_capacity", "frames",
             "requests", "slots")
    return dict(zip(names, struct.unpack_from("<9I", trace, 8)))


def frame_record(trace, index):
    """Return one v1 frame: request range, state and cumulative cache clocks/counters."""
    names = ("index", "first", "end", "state", "begin_ns", "end_ns", "acquire_ns", "reader_ns",
             "hits", "misses")
    return dict(zip(names, struct.unpack_from("<4I6Q", trace, FRAMES_OFFSET + index * FRAME_BYTES)))


def role_sizes(trace):
    return struct.unpack_from(f"<{ROLE_COUNT}Q", trace, SIZES_OFFSET)


def route_keys(trace, requests):
    return struct.unpack_from(f"<{requests}H", trace, KEYS_OFFSET)


def footer_counters(trace, names=COUNTERS):
    offset = FOOTER_OFFSET + (0 if names is COUNTERS else len(COUNTERS) * 8)
    return struct.unpack_from(f"<{len(names)}Q", trace, offset)


def v1_route_sha256(trace, requests):
    """Digest of the slice-length table and the ordered keys (the v1 route identity)."""
    return hashlib.sha256(trace[SIZES_OFFSET:FRAMES_OFFSET] +
                          trace[KEYS_OFFSET:KEYS_OFFSET + 2 * requests]).hexdigest()


def v1_frames(trace):
    """Ordered (key, slice_bytes) requests per frame of a structurally complete v1 trace."""
    head = header(trace)
    sizes = role_sizes(trace)
    keys = route_keys(trace, head["requests"])
    frames = []
    for index in range(head["frames"]):
        record = frame_record(trace, index)
        requests = []
        for key in keys[record["first"]:record["end"]]:
            role = key >> EXPERT_BITS
            if role >= len(sizes) or not sizes[role]:
                raise ValueError(f"invalid expert role {role} or slice length")
            requests.append((key, sizes[role]))
        frames.append(requests)
    return frames


def _v2_route_sha256(roles, frames):
    route = [[role["slice_bytes"] for role in roles], [frame["requests"] for frame in frames]]
    return hashlib.sha256(json.dumps(route, separators=(",", ":")).encode()).hexdigest()


def v1_to_v2(trace, prompt_frames=None):
    """Convert a complete v1 trace to a v2 document.

    `prompt_frames` is the number of prompt tokens. v1 has no phase marker, so without it
    every frame's phase is "unknown". Token IDs and their fingerprints are not copied.
    """
    head = header(trace)
    if trace[:8] != MAGIC or len(trace) != FILE_SIZE or head["version"] != 1:
        raise ValueError("not a UA50TRC1 v1 trace")
    if head["flags"] != 1:
        raise ValueError(f"v1 trace is not complete (flags {head['flags']})")
    if prompt_frames is not None and not 0 < prompt_frames <= head["frames"]:
        raise ValueError("prompt frame count outside the trace")
    sizes = role_sizes(trace)
    keys = route_keys(trace, head["requests"])
    roles = [{"role": role, "layer": None, "tensor": None, "slice_bytes": size}
             for role, size in enumerate(sizes)]
    frames = []
    previous = dict.fromkeys(("end_ns", "acquire_ns", "reader_ns", "hits", "misses"), 0)
    for index in range(head["frames"]):
        record = frame_record(trace, index)
        if record["index"] != index or record["state"] != FRAME_COMPLETE:
            raise ValueError(f"v1 frame {index} is incomplete")
        if prompt_frames is None:
            phase = "unknown"
        else:
            phase = "prefill" if index < prompt_frames else "decode"
        recorded = {"begin_ns": record["begin_ns"], "end_ns": record["end_ns"]}
        for name in ("acquire_ns", "reader_ns", "hits", "misses"):
            recorded[name] = record[name] - previous[name]
        previous = record
        frames.append({
            "phase": phase,
            "requests": [[key >> EXPERT_BITS, key & ((1 << EXPERT_BITS) - 1)]
                         for key in keys[record["first"]:record["end"]]],
            "recorded": recorded,
        })
    counters = dict(zip(COUNTERS, footer_counters(trace)))
    counters.update(zip(TIMING_COUNTERS, footer_counters(trace, TIMING_COUNTERS)))
    return {
        "schema": SCHEMA_V2,
        "source": {"format": "UA50TRC1", "version": 1,
                   "sha256": hashlib.sha256(trace).hexdigest(),
                   "route_sha256": v1_route_sha256(trace, head["requests"])},
        "model": {"sha256": trace[64:96].hex()},
        "complete": True,
        "bounds": {"max_frames": head["frame_capacity"], "max_requests": head["key_capacity"]},
        "recorded_cache": {"policy": "lru", "slots": head["slots"], "counters": counters},
        "roles": roles,
        "frames": frames,
        "route_sha256": _v2_route_sha256(roles, frames),
    }


def v2_frames(document):
    """Validate a v2 document and return (key, slice_bytes) requests per frame.

    Keys are (role, expert) tuples, so v2 does not fix an expert bit width.
    """
    if document.get("schema") != SCHEMA_V2 or document.get("complete") is not True:
        raise ValueError("not a complete xllama-moe-route-trace-v2 document")
    roles = document["roles"]
    if [role["role"] for role in roles] != list(range(len(roles))):
        raise ValueError("v2 roles must be numbered 0..n-1 in order")
    sizes = [role["slice_bytes"] for role in roles]
    if not all(type(size) is int and size > 0 for size in sizes):
        raise ValueError("v2 slice lengths must be positive integers")
    frames = document["frames"]
    bounds = document["bounds"]
    if len(frames) > bounds["max_frames"] or sum(
            len(frame["requests"]) for frame in frames) > bounds["max_requests"]:
        raise ValueError("v2 trace exceeds its declared bounds")
    if _v2_route_sha256(roles, frames) != document["route_sha256"]:
        raise ValueError("v2 route digest mismatch")
    result = []
    for frame in frames:
        if frame["phase"] not in ("prefill", "decode", "unknown"):
            raise ValueError(f"unknown v2 phase {frame['phase']!r}")
        requests = []
        for role, expert in frame["requests"]:
            if not 0 <= role < len(sizes) or type(expert) is not int or expert < 0:
                raise ValueError(f"invalid v2 request {[role, expert]}")
            requests.append(((role, expert), sizes[role]))
        result.append(requests)
    return result
