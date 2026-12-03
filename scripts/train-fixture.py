#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Materialize the pinned first-party training fixture GGUF and verify its bytes.

A two-block llama with synthetic f32 weights and a byte-fallback SPM vocabulary
(every UTF-8 string tokenizes) plus the ChatML control tokens, so the on-device
training engine can run its whole pipeline in CI: prepare, train, retention,
export, reload and generate. It is not a language model; the tests that use it
check mechanics (frozen bytes, finite losses, a loss that falls on a learnable
corpus), not quality.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "llama.cpp" / "gguf-py"))
from gguf import GGUFWriter  # noqa: E402

SHA256 = "0e8a689009347e43768810d8891fe457caaf5cee26f00cee32cb31fbce3fe9e6"

SPECIAL = ["<unk>", "<s>", "</s>"]
CONTROL = ["<|im_start|>", "<|im_end|>"]
BYTES = [f"<0x{b:02X}>" for b in range(256)]
TOKENS = SPECIAL + CONTROL + BYTES
# llama.cpp token types: 1 normal, 2 unknown, 3 control, 6 byte.
TYPES = [2, 3, 3] + [3] * len(CONTROL) + [6] * len(BYTES)

WIDTH, HIDDEN, BLOCKS, HEADS, CONTEXT = 64, 128, 2, 2, 256


def write_model(path):
    writer = GGUFWriter(path, "llama")
    writer.add_name("xllama training fixture (synthetic weights)")
    writer.add_context_length(CONTEXT)
    writer.add_embedding_length(WIDTH)
    writer.add_block_count(BLOCKS)
    writer.add_feed_forward_length(HIDDEN)
    writer.add_head_count(HEADS)
    writer.add_head_count_kv(HEADS)
    writer.add_rope_dimension_count(WIDTH // HEADS)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_tokenizer_model("llama")
    writer.add_token_list(TOKENS)
    writer.add_token_scores([0.0] * len(TOKENS))
    writer.add_token_types(TYPES)
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_add_bos_token(True)
    writer.add_add_space_prefix(False)
    rng = np.random.Generator(np.random.PCG64(1076))
    shapes = {"token_embd": (len(TOKENS), WIDTH)}
    for b in range(BLOCKS):
        shapes.update(
            {
                f"blk.{b}.attn_norm": (WIDTH,),
                f"blk.{b}.attn_q": (WIDTH, WIDTH),
                f"blk.{b}.attn_k": (WIDTH, WIDTH),
                f"blk.{b}.attn_v": (WIDTH, WIDTH),
                f"blk.{b}.attn_output": (WIDTH, WIDTH),
                f"blk.{b}.ffn_norm": (WIDTH,),
                f"blk.{b}.ffn_gate": (HIDDEN, WIDTH),
                f"blk.{b}.ffn_up": (HIDDEN, WIDTH),
                f"blk.{b}.ffn_down": (WIDTH, HIDDEN),
            }
        )
    shapes.update({"output_norm": (WIDTH,), "output": (len(TOKENS), WIDTH)})
    for name, shape in shapes.items():
        # Small integer grid / 64: exact in f32 and in every float format.
        weight = rng.integers(-8, 9, shape).astype(np.float32) / 64
        if len(shape) == 1:
            weight += 1
        writer.add_tensor(name + ".weight", weight)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def verify(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"training fixture {path}: expected sha256 {SHA256}, got {digest}")
    print(f"training fixture {path} sha256={digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    path = args.model
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "model.gguf"
        write_model(staged)
        verify(staged)
        staged.replace(path)


if __name__ == "__main__":
    main()
