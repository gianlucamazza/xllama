#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Materialize a pinned first-party fixture model (CPU smoke, WARP logits, WARP segment) and verify its bytes."""

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "llama.cpp" / "gguf-py"))
from gguf import GGMLQuantizationType, GGUFWriter, quantize

SHA256 = "ea5812a29a3260b9d489fadb272e1dddedadaf291d5fcf839b944ee440311881"
WARP_SHA256 = "efbbe32b14f746118b94dc3f5ea92102b949c808cfacca845ce52b1316645433"
SEGMENT_SHA256 = "d6732e5eac24fd7b5bb62ce5a6368a9d11689886e9b06cb6c120da0807f81fb1"
TOKENS = ["<unk>", "<s>", "</s>", *"abcdefghijklmnop"]


def write_model(path, *, warp_logits=False):
    writer = GGUFWriter(path, "llama")
    width, hidden = (256, 512) if warp_logits else (32, 64)
    writer.add_name("xllama WARP logit control" if warp_logits else "xllama CPU smoke (synthetic weights)")
    writer.add_context_length(128)
    writer.add_embedding_length(width)
    writer.add_block_count(1)
    writer.add_feed_forward_length(hidden)
    writer.add_head_count(8 if warp_logits else 1)
    writer.add_rope_dimension_count(32)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_tokenizer_model("llama")
    writer.add_token_list(TOKENS)
    writer.add_token_scores([0.0] * len(TOKENS))
    writer.add_token_types([2, 3, 3] + [1] * (len(TOKENS) - 3))
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_add_bos_token(True)
    writer.add_add_space_prefix(False)
    rng = np.random.Generator(np.random.PCG64(431))
    shapes = {
        "token_embd": (len(TOKENS), width),
        "blk.0.attn_norm": (width,),
        "blk.0.attn_q": (width, width),
        "blk.0.attn_k": (width, width),
        "blk.0.attn_v": (width, width),
        "blk.0.attn_output": (width, width),
        "blk.0.ffn_norm": (width,),
        "blk.0.ffn_gate": (hidden, width),
        "blk.0.ffn_up": (hidden, width),
        "blk.0.ffn_down": (width, hidden),
        "output_norm": (width,),
        "output": (len(TOKENS), width),
    }
    for name, shape in shapes.items():
        weight = rng.integers(-16, 17, shape).astype(np.float32) / (256 if warp_logits else 64)
        if len(shape) == 1:
            weight += 1
        if name == "output":
            weight[:3] = 0  # Keep special tokens out of the greedy transcript.
        if warp_logits and name in ("blk.0.ffn_gate", "output"):
            qtype = GGMLQuantizationType.Q4_0
            writer.add_tensor(name + ".weight", quantize(weight, qtype), raw_dtype=qtype)
        else:
            writer.add_tensor(name + ".weight", weight)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

# K-quant block bytes for 256 weights. gguf-py cannot quantize K types, and
# the segment fixture does not need quantization: any bytes in the scale and
# quant fields form a valid block, so the blocks are drawn at random with a
# fixed small d.
BLOCK_BYTES = {GGMLQuantizationType.Q4_K: 144, GGMLQuantizationType.Q6_K: 210}


def write_segment_model(path):
    """Qwen2-shaped WARP fixture for the #753 layer segment: two layers, GQA,
    q/k/v biases, neox RoPE (the qwen2 architecture), Q4_K projections and FFN,
    Q6_K ffn_down and output, as in Qwen2.5-Coder-3B Q4_K_M. Norm and bias
    vectors and the embedding are F32."""
    width, hidden, heads, kv_heads, layers = 256, 512, 8, 2, 2
    kv = width // heads * kv_heads
    writer = GGUFWriter(path, "qwen2")
    writer.add_name("xllama WARP segment control")
    writer.add_context_length(128)
    writer.add_embedding_length(width)
    writer.add_block_count(layers)
    writer.add_feed_forward_length(hidden)
    writer.add_head_count(heads)
    writer.add_head_count_kv(kv_heads)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_tokenizer_model("llama")
    writer.add_token_list(TOKENS)
    writer.add_token_scores([0.0] * len(TOKENS))
    writer.add_token_types([2, 3, 3] + [1] * (len(TOKENS) - 3))
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_add_bos_token(True)
    writer.add_add_space_prefix(False)
    rng = np.random.Generator(np.random.PCG64(753))
    q4k, q6k = GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q6_K
    tensors = [("token_embd.weight", (len(TOKENS), width), None)]
    for i in range(layers):
        b = f"blk.{i}."
        tensors += [
            (b + "attn_norm.weight", (width,), None),
            (b + "attn_q.weight", (width, width), q4k),
            (b + "attn_q.bias", (width,), None),
            (b + "attn_k.weight", (kv, width), q4k),
            (b + "attn_k.bias", (kv,), None),
            (b + "attn_v.weight", (kv, width), q4k),
            (b + "attn_v.bias", (kv,), None),
            (b + "attn_output.weight", (width, width), q4k),
            (b + "ffn_norm.weight", (width,), None),
            (b + "ffn_gate.weight", (hidden, width), q4k),
            (b + "ffn_up.weight", (hidden, width), q4k),
            (b + "ffn_down.weight", (width, hidden), q6k),
        ]
    tensors += [("output_norm.weight", (width,), None), ("output.weight", (len(TOKENS), width), q6k)]
    for name, shape, qtype in tensors:
        if qtype is None:
            weight = rng.integers(-16, 17, shape).astype(np.float32) / 256
            if name.endswith("norm.weight"):
                weight += 1
            writer.add_tensor(name, weight)
            continue
        blocks = rng.integers(0, 256, (shape[0], shape[1] // 256, BLOCK_BYTES[qtype]), dtype=np.uint8)
        if qtype == q4k:  # d, dmin (f16) then 12 bytes of 6-bit scales/mins and 128 of nibbles
            blocks[:, :, 0:4] = np.frombuffer(np.array([2**-14, 2**-14], "<f2").tobytes(), np.uint8)
        else:  # Q6_K: 128 low nibbles, 64 high bits, 16 int8 scales, then d (f16)
            blocks[:, :, 208:210] = np.frombuffer(np.array([2**-16], "<f2").tobytes(), np.uint8)
        if name == "output.weight":
            blocks[:3] = 0  # zero rows (d = 0): keep special tokens out of the greedy transcript
        writer.add_tensor(name, blocks.reshape(shape[0], -1), raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def verify(path, expected=SHA256):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"fixture {path}: expected sha256 {expected}, got {digest}")
    label = {SHA256: "CPU", WARP_SHA256: "WARP", SEGMENT_SHA256: "WARP segment"}[expected]
    print(f"{label} fixture {path} sha256={digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--warp-logits", action="store_true", help="generate the 256-wide Q4_0 Windows reference model")
    kind.add_argument("--warp-segment", action="store_true",
                      help="generate the two-layer Qwen2-shaped K-quant model for the #753 segment")
    args = parser.parse_args()
    expected = SEGMENT_SHA256 if args.warp_segment else WARP_SHA256 if args.warp_logits else SHA256
    path = args.model
    if path.exists():
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "model.gguf"
        if args.warp_segment:
            write_segment_model(staged)
        else:
            write_model(staged, warp_logits=args.warp_logits)
        verify(staged, expected)
        staged.replace(path)


if __name__ == "__main__":
    main()
