#!/usr/bin/env python3
"""Generate single-op ONNX repro models for the #111 DML kernel investigation.

The #91 root cause is the DML lowering of (Skip)SimplifiedLayerNormalization:
both funnel into DML_OPERATOR_MEAN_VARIANCE_NORMALIZATION2 with UseMean=false
(onnxruntime/core/providers/dml/.../DmlOperatorLayerNormalization.cpp), the
"RMSNorm" MVN2 configuration. This script emits minimal models that exercise
exactly that path — plus a non-simplified LayerNormalization control that uses
the same MVN2 op with UseMean=true (expected correct):

    simplified  -> one SimplifiedLayerNormalization node (default domain)
    skip        -> one com.microsoft.SkipSimplifiedLayerNormalization node
    layernorm   -> one LayerNormalization node (control)

#884 adds the Whisper decoder's cross-attention: one com.microsoft
MultiHeadAttention node, fp16, query [1, tokens, 512] against an encoder
key/value of 1500 frames, 8 heads of 64 (openai/whisper-base). The DML kernel
(DmlOperatorMultiHeadAttention.cpp, unchanged since 2024) reads a 4D key as a
*past* key, so these variants separate the layouts:

    mha-cross-bnsh          key/value [1, 8, 1500, 64], no past, no present
                            outputs: what the GenAI 0.14.1 builder emits
    mha-cross-bnsh-present  the same, also asking for present key/value
    mha-cross-bsd           key/value [1, 1500, 512] (control: the 3D path)

All three compute the same attention, so the reference is shared.

Each variant writes <out>/<name>/repro.onnx plus repro-input.bin (fp32 payload,
inputs concatenated in model input order — the on-device runner contract, see
uwp/op-repro.cpp) and repro-expected.bin (fp32 reference computed here in
float64 then rounded, for host-side sanity only; the on-device verdict compares
the device's own CPU vs DML runs).

Usage:
    make-op-repro.py [-o build/op-repro] [--hidden 960] [--tokens 8] [--seed 91]
                     [--variants simplified,skip,...]
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

EPS = 9.999999747378752e-06  # the decoder's epsilon, bit-exact


def rms_ref(x, gamma):
    x64 = x.astype(np.float64)
    ms = (x64 * x64).mean(axis=-1, keepdims=True)
    return (x64 / np.sqrt(ms + EPS) * gamma.astype(np.float64)).astype(np.float32)


def ln_ref(x, gamma, beta):
    x64 = x.astype(np.float64)
    mu = x64.mean(axis=-1, keepdims=True)
    var = ((x64 - mu) ** 2).mean(axis=-1, keepdims=True)
    return (
        (x64 - mu) / np.sqrt(var + EPS) * gamma.astype(np.float64)
        + beta.astype(np.float64)
    ).astype(np.float32)


MHA_HEADS = 8
MHA_HEAD_SIZE = 64
MHA_KV_LEN = 1500
MHA_SCALE = 0.125
MHA_VARIANTS = ("mha-cross-bnsh", "mha-cross-bnsh-present", "mha-cross-bsd")
NORM_VARIANTS = ("simplified", "skip", "layernorm")


def mha_ref(q, k_bnsh, v_bnsh):
    b, t, _ = q.shape
    q4 = q.astype(np.float64).reshape(b, t, MHA_HEADS, MHA_HEAD_SIZE).transpose(0, 2, 1, 3)
    scores = q4 @ k_bnsh.astype(np.float64).transpose(0, 1, 3, 2) * MHA_SCALE
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    out = probs @ v_bnsh.astype(np.float64)
    return out.transpose(0, 2, 1, 3).reshape(b, t, MHA_HEADS * MHA_HEAD_SIZE).astype(np.float32)


def fp16_values(rng, shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float16).astype(np.float32)


def build_mha(variant, tokens, rng):
    """Return (node, inputs, outputs, payload, expected) for a cross-attention variant."""
    hidden = MHA_HEADS * MHA_HEAD_SIZE
    q = fp16_values(rng, [1, tokens, hidden])
    k_bnsh = fp16_values(rng, [1, MHA_HEADS, MHA_KV_LEN, MHA_HEAD_SIZE])
    v_bnsh = fp16_values(rng, [1, MHA_HEADS, MHA_KV_LEN, MHA_HEAD_SIZE])
    expected = mha_ref(q, k_bnsh, v_bnsh)
    if variant == "mha-cross-bsd":
        k = k_bnsh.transpose(0, 2, 1, 3).reshape(1, MHA_KV_LEN, hidden)
        v = v_bnsh.transpose(0, 2, 1, 3).reshape(1, MHA_KV_LEN, hidden)
    else:
        k, v = k_bnsh, v_bnsh
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT16, list(x.shape))
        for name, x in (("query", q), ("key", k), ("value", v))
    ]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT16, list(expected.shape))]
    node_outputs = ["y"]
    if variant == "mha-cross-bnsh-present":
        # No declared shape: let each EP report what it produces.
        outputs += [
            helper.make_tensor_value_info(name, TensorProto.FLOAT16, None)
            for name in ("present_key", "present_value")
        ]
        node_outputs += ["present_key", "present_value"]
    node = helper.make_node(
        "MultiHeadAttention",
        ["query", "key", "value"],
        node_outputs,
        domain="com.microsoft",
        num_heads=MHA_HEADS,
        scale=MHA_SCALE,
        unidirectional=0,
    )
    return node, inputs, outputs, [q, k, v], expected


def build(variant, hidden, tokens, rng, out_dir, scale=2.0):
    shape = [1, tokens, hidden]
    gamma = (
        rng.standard_normal(hidden).astype(np.float16).astype(np.float32) * 0.5 + 1.0
    )
    x = (rng.standard_normal(shape).astype(np.float16).astype(np.float32)) * scale

    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT16, shape)]
    inits = [numpy_helper.from_array(gamma.astype(np.float16), "gamma")]
    payload = [x]

    if variant in MHA_VARIANTS:
        node, inputs, outputs, payload, expected = build_mha(variant, tokens, rng)
        inits = []
    elif variant == "simplified":
        node = helper.make_node(
            "SimplifiedLayerNormalization",
            ["x", "gamma"],
            ["y"],
            axis=-1,
            epsilon=EPS,
            stash_type=1,
        )
        expected = rms_ref(x, gamma)
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT16, shape)]
    elif variant == "skip":
        skip = (rng.standard_normal(shape).astype(np.float16).astype(np.float32)) * scale
        payload.append(skip)
        inputs.append(helper.make_tensor_value_info("skip", TensorProto.FLOAT16, shape))
        node = helper.make_node(
            "SkipSimplifiedLayerNormalization",
            ["x", "skip", "gamma"],
            ["y", "", "", "sum"],
            domain="com.microsoft",
            epsilon=EPS,
        )
        expected = rms_ref(x + skip, gamma)
        outputs = [
            helper.make_tensor_value_info("y", TensorProto.FLOAT16, shape),
            helper.make_tensor_value_info("sum", TensorProto.FLOAT16, shape),
        ]
    elif variant == "layernorm":
        beta = rng.standard_normal(hidden).astype(np.float16).astype(np.float32) * 0.1
        inits.append(numpy_helper.from_array(beta.astype(np.float16), "beta"))
        node = helper.make_node(
            "LayerNormalization", ["x", "gamma", "beta"], ["y"], axis=-1, epsilon=EPS
        )
        expected = ln_ref(x, gamma, beta)
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT16, shape)]
    else:
        raise ValueError(variant)

    graph = helper.make_graph([node], f"oprepro_{variant}", inputs, outputs, inits)
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8

    d = out_dir / variant
    d.mkdir(parents=True, exist_ok=True)
    onnx.save(model, d / "repro.onnx")
    np.concatenate([p.reshape(-1) for p in payload]).astype(np.float32).tofile(
        d / "repro-input.bin"
    )
    expected.reshape(-1).astype(np.float32).tofile(d / "repro-expected.bin")
    print(
        f"{variant}: repro.onnx + input ({sum(p.size for p in payload)} f32) "
        f"+ expected ({expected.size} f32) -> {d}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", type=Path, default=Path("build/op-repro"))
    ap.add_argument("--hidden", type=int, default=960)
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--seed", type=int, default=91)
    ap.add_argument("--scale", type=float, default=2.0,
                    help="input magnitude; ~30+ makes sum(x^2) overflow fp16 (65504)")
    ap.add_argument("--variants", default=",".join(NORM_VARIANTS + MHA_VARIANTS),
                    help="comma-separated variants to write (default: all)")
    args = ap.parse_args()

    variants = [v for v in args.variants.split(",") if v]
    unknown = set(variants) - set(NORM_VARIANTS + MHA_VARIANTS)
    if unknown:
        ap.error(f"unknown variants: {', '.join(sorted(unknown))}")
    rng = np.random.default_rng(args.seed)
    for variant in variants:
        build(variant, args.hidden, args.tokens, rng, args.out, scale=args.scale)


if __name__ == "__main__":
    main()
