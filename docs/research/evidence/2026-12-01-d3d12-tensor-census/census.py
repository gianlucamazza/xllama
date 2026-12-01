#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""D3D12 tensor census: which share of a GGUF's weight bytes the d3d12 backend can read.

Reads the GGUF header and tensor index only, with a small pure-Python parser; no
tensor data is read. Block sizes come from gguf-py's GGML_QUANT_SIZES at the pin. For each tensor it records the ggml type, shape and byte size, and
classifies it against the MUL_MAT / GET_ROWS predicates of the d3d12 backend's
placement rules in src/bridge/ggml_d3d12*.cpp (d3d12_mm_supported,
d3d12_get_rows_supported):

  gpu_mul_mat   2-D weight used by MUL_MAT, type has a d3d12 kernel, ne0 % 256 == 0
  gpu_get_rows  token_embd in Q6_K, ne0 % 256 == 0 (tied embedding path)
  cpu_type      2-D matmul weight whose type has no d3d12 kernel
  cpu_shape     2-D matmul weight with a supported type but ne0 % 256 != 0
  cpu_moe       3-D expert tensor (MUL_MAT_ID): no d3d12 support
  cpu_embd      token / per-layer embedding read by GET_ROWS on the CPU
  cpu_small     norms, biases, conv kernels, SSM state params (1-D or small)

The classification is a static upper bound on offload: it does not know the
scheduler's split decisions or n_gpu_layers. Usage:
  d3d12_tensor_census.py --gguf-py <llama.cpp/gguf-py> model.gguf [...] > census.json
Needs only the Python standard library.
"""
import argparse
import importlib.util
import struct
import json
import os
import sys
from collections import defaultdict

# d3d12 placement rules (src/bridge/ggml_d3d12*.cpp): required Q4_0/Q4_K/Q6_K,
# optional Q5_K/IQ4_XS/IQ3_XXS
D3D12_MM_TYPES = {"Q4_0", "Q4_K", "Q6_K", "Q5_K", "IQ4_XS", "IQ3_XXS"}
EMBD_NAMES = ("token_embd.weight", "per_layer_token_embd.weight")


def classify(name, tname, shape):
    # gguf-py shape is ne order: shape[0] = ne0 (row length)
    dims = [int(d) for d in shape]
    ne0 = dims[0]
    if name in EMBD_NAMES:
        if name == "token_embd.weight" and tname == "Q6_K" and ne0 % 256 == 0:
            return "gpu_get_rows"
        return "cpu_embd"
    if len(dims) >= 3 and dims[2] > 1:
        return "cpu_moe"
    if len(dims) == 1 or (len(dims) >= 2 and dims[1] == 1):
        return "cpu_small"
    if any(k in name for k in ("norm", "conv1d", "conv.weight", "ssm_a", "ssm_d", "ssm_dt", "bias")):
        return "cpu_small"
    if tname in D3D12_MM_TYPES:
        return "gpu_mul_mat" if ne0 % 256 == 0 else "cpu_shape"
    return "cpu_type"


_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _read_header(path):
    """Return (metadata: dict of scalar/str values, tensors: [(name, dims, type_id)])."""
    with open(path, "rb") as f:
        def rd(fmt):
            n = struct.calcsize("<" + fmt)
            return struct.unpack("<" + fmt, f.read(n))

        def rstr():
            (n,) = rd("Q")
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                (et,) = rd("I")
                (cnt,) = rd("Q")
                if et == 8:
                    for _ in range(cnt):
                        (n,) = rd("Q")
                        f.seek(n, 1)
                elif et in _SCALAR:
                    f.seek(struct.calcsize("<" + _SCALAR[et]) * cnt, 1)
                else:
                    for _ in range(cnt):
                        rval(et)
                return None
            return rd(_SCALAR[t])[0]

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        (_version,) = rd("I")
        n_tensors, n_kv = rd("QQ")
        meta = {}
        for _ in range(n_kv):
            key = rstr()
            (t,) = rd("I")
            v = rval(t)
            if v is not None:
                meta[key] = v
        tensors = []
        for _ in range(n_tensors):
            name = rstr()
            (nd,) = rd("I")
            dims = list(rd("Q" * nd))
            (tid,) = rd("I")
            rd("Q")  # offset
            tensors.append((name, dims, tid))
    return meta, tensors


def census(path, consts):
    meta, tensors = _read_header(path)
    arch = meta.get("general.architecture")
    names = {t[0] for t in tensors}
    tied = "output.weight" not in names
    rows_ = []
    for name, dims, tid in tensors:
        qt = consts.GGMLQuantizationType(tid)
        blk, tsz = consts.GGML_QUANT_SIZES[qt]
        nel = 1
        for d in dims:
            nel *= d
        rows_.append((name, qt.name, dims, nel // blk * tsz))
    by_class = defaultdict(int)
    by_type = defaultdict(int)
    rows = []
    total = 0
    for name, tname, dims, n in rows_:
        c = classify(name, tname, dims)
        by_class[c] += n
        by_type[tname] += n
        total += n
        rows.append((name, tname, c, n))
    # matmul-reachable bytes = what a token's decode reads through MUL_MAT (+ tied lm_head)
    decode_read = sum(n for (_, _, c, n) in rows if c in ("gpu_mul_mat", "cpu_type", "cpu_shape"))
    if tied:
        decode_read += sum(n for (nm, _, _, n) in rows if nm == "token_embd.weight")
    gpu_read = by_class["gpu_mul_mat"] + (by_class["gpu_get_rows"] if tied else 0)
    cpu_types = defaultdict(int)
    for (_, tn, c, n) in rows:
        if c == "cpu_type":
            cpu_types[tn] += n
    return {
        "file": os.path.basename(path),
        "bytes": os.path.getsize(path),
        "architecture": arch,
        "tied_embedding": tied,
        "tensor_bytes": total,
        "by_type_bytes": dict(sorted(by_type.items(), key=lambda kv: -kv[1])),
        "by_class_bytes": dict(sorted(by_class.items())),
        "cpu_type_bytes_by_type": dict(sorted(cpu_types.items(), key=lambda kv: -kv[1])),
        "dense_matmul_bytes": decode_read,
        "d3d12_readable_bytes": gpu_read,
        "d3d12_share_of_dense_matmul": round(gpu_read / decode_read, 4) if decode_read else None,
        "moe_expert_bytes": by_class["cpu_moe"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location(
        "gguf_constants", os.path.join(a.gguf_py, "gguf", "constants.py"))
    consts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(consts)

    out = [census(p, consts) for p in a.models]
    json.dump(out, sys.stdout, indent=1, sort_keys=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
