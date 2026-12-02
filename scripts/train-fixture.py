#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Materialize the pinned first-party training fixture GGUFs and verify their bytes.

--arch llama (default): a two-block llama with synthetic f32 weights and a
byte-fallback SPM vocabulary (every UTF-8 string tokenizes) plus the ChatML
control tokens, so the on-device training engine can run its whole pipeline in
CI: prepare, train, retention, export, reload and generate.

--arch lfm2: the same vocabulary in a two-block LFM2 hybrid (block 0 a short
convolution, block 1 attention), the layout of the in-app LFM2.5 models, so CI
can check how the engine treats an architecture it cannot train.

Neither is a language model; the tests that use them check mechanics (frozen
bytes, finite losses, a loss that falls on a learnable corpus, a refusal), not
quality.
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

SHA256 = {
    "llama": "0e8a689009347e43768810d8891fe457caaf5cee26f00cee32cb31fbce3fe9e6",
    "lfm2": "71403eced1660812a3b28c37d6c65e4d6655a8ee79644b13e35abcc3bc6a2f75",
}

SPECIAL = ["<unk>", "<s>", "</s>"]
CONTROL = ["<|im_start|>", "<|im_end|>"]
BYTES = [f"<0x{b:02X}>" for b in range(256)]
TOKENS = SPECIAL + CONTROL + BYTES
# llama.cpp token types: 1 normal, 2 unknown, 3 control, 6 byte.
TYPES = [2, 3, 3] + [3] * len(CONTROL) + [6] * len(BYTES)

WIDTH, HIDDEN, BLOCKS, HEADS, CONTEXT = 64, 128, 2, 2, 256
CONV_CACHE = 3  # LFM2 short-convolution length


def add_vocabulary(writer):
    writer.add_tokenizer_model("llama")
    writer.add_token_list(TOKENS)
    writer.add_token_scores([0.0] * len(TOKENS))
    writer.add_token_types(TYPES)
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_add_bos_token(True)
    writer.add_add_space_prefix(False)


def add_tensors(writer, shapes, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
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


def write_lfm2(path):
    writer = GGUFWriter(path, "lfm2")
    writer.add_name("xllama LFM2 training fixture (synthetic weights)")
    writer.add_context_length(CONTEXT)
    writer.add_embedding_length(WIDTH)
    writer.add_block_count(BLOCKS)
    writer.add_feed_forward_length(HIDDEN)
    writer.add_head_count(HEADS)
    writer.add_head_count_kv([0, HEADS])  # 0: block 0 is a short convolution
    writer.add_rope_dimension_count(WIDTH // HEADS)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_shortconv_l_cache(CONV_CACHE)
    add_vocabulary(writer)
    shapes = {"token_embd": (len(TOKENS), WIDTH), "token_embd_norm": (WIDTH,)}
    for b in range(BLOCKS):
        shapes.update(
            {
                f"blk.{b}.attn_norm": (WIDTH,),
                f"blk.{b}.ffn_norm": (WIDTH,),
                f"blk.{b}.ffn_gate": (HIDDEN, WIDTH),
                f"blk.{b}.ffn_up": (HIDDEN, WIDTH),
                f"blk.{b}.ffn_down": (WIDTH, HIDDEN),
            }
        )
    shapes.update(
        {
            "blk.0.shortconv.conv": (WIDTH, CONV_CACHE),
            "blk.0.shortconv.in_proj": (3 * WIDTH, WIDTH),
            "blk.0.shortconv.out_proj": (WIDTH, WIDTH),
            "blk.1.attn_q_norm": (WIDTH // HEADS,),
            "blk.1.attn_k_norm": (WIDTH // HEADS,),
            "blk.1.attn_q": (WIDTH, WIDTH),
            "blk.1.attn_k": (WIDTH, WIDTH),
            "blk.1.attn_v": (WIDTH, WIDTH),
            "blk.1.attn_output": (WIDTH, WIDTH),
        }
    )
    add_tensors(writer, shapes, 1077)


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
    add_vocabulary(writer)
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
    add_tensors(writer, shapes, 1076)


WRITERS = {"llama": write_model, "lfm2": write_lfm2}


def verify(path, arch):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[arch]:
        raise ValueError(
            f"training fixture {path} ({arch}): expected sha256 {SHA256[arch]}, got {digest}"
        )
    print(f"training fixture {path} ({arch}) sha256={digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--arch", choices=sorted(WRITERS), default="llama")
    args = parser.parse_args()
    path = args.model
    if path.exists():
        verify(path, args.arch)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "model.gguf"
        WRITERS[args.arch](staged)
        verify(staged, args.arch)
        staged.replace(path)


if __name__ == "__main__":
    main()
