#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Materialize the pinned first-party CPU smoke or WARP logit model and verify its bytes."""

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


def verify(path, expected=SHA256):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"CPU fixture {path}: expected sha256 {expected}, got {digest}")
    label = "CPU" if expected == SHA256 else "WARP"
    print(f"{label} fixture {path} sha256={digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--warp-logits", action="store_true", help="generate the 256-wide Q4_0 Windows reference model")
    args = parser.parse_args()
    expected = WARP_SHA256 if args.warp_logits else SHA256
    path = args.model
    if path.exists():
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "model.gguf"
        write_model(staged, warp_logits=args.warp_logits)
        verify(staged, expected)
        staged.replace(path)


if __name__ == "__main__":
    main()
