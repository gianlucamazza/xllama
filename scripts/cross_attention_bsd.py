#!/usr/bin/env python3
"""Feed MultiHeadAttention cross-attention 3D key/value for the DML EP (#884).

The ORT GenAI 0.14.1 builder exports the Whisper decoder's cross-attention as
com.microsoft.MultiHeadAttention with key/value taken straight from the
encoder's cross cache, in BNSH layout [batch, num_heads, frames, head_size],
and no past inputs. The ORT DML kernel (DmlOperatorMultiHeadAttention.cpp,
ORT 1.24.4) reads any 4D key as a *past* key and gives DirectML no key, which
fails session creation with 80070057 on Series S. The same attention with
key/value in the 3D [batch, frames, num_heads * head_size] layout runs and
matches the CPU EP (scripts/make-op-repro.py mha-cross-bnsh vs mha-cross-bsd).

This rewrite inserts, for each such node, Transpose(perm 0,2,1,3) and
Reshape([0, 0, -1]) on key and value. The graph inputs and outputs do not
change, so GenAI's cross cache keeps its BNSH layout. Any other
MultiHeadAttention node (3D key, past inputs, packed layouts) is left as is.

Usage:
    cross_attention_bsd.py MODEL_DIR_OR_ONNX [-o OUT.onnx]

With a directory, rewrites MODEL_DIR/decoder.onnx in place. External data
stays where it is: only the graph changes, and no initializer is added.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np

MSFT_DOMAIN = "com.microsoft"
RESHAPE_3D = "cross_attention_bsd/shape_bsd"


def _rank(model, name):
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if vi.name == name and vi.type.tensor_type.HasField("shape"):
            return len(vi.type.tensor_type.shape.dim)
    return None


def cross_attention_nodes(model):
    """MultiHeadAttention nodes with 4D key and value and no past inputs."""
    found = []
    for node in model.graph.node:
        if node.op_type != "MultiHeadAttention" or node.domain != MSFT_DOMAIN:
            continue
        ins = list(node.input) + [""] * (8 - len(node.input))
        key, value, past_key, past_value = ins[1], ins[2], ins[6], ins[7]
        if not key or not value or past_key or past_value:
            continue
        if _rank(model, key) == 4 and _rank(model, value) == 4:
            found.append(node)
    return found


def rewrite(model):
    """Rewrite in place; return the number of rewritten nodes."""
    nodes = cross_attention_nodes(model)
    if not nodes:
        return 0
    graph = model.graph
    if not any(init.name == RESHAPE_3D for init in graph.initializer):
        graph.initializer.append(
            numpy_helper.from_array(np.array([0, 0, -1], dtype=np.int64), RESHAPE_3D)
        )
    relaid = {}
    new_nodes = []
    for node in graph.node:
        if node in nodes:
            for slot in (1, 2):
                source = node.input[slot]
                if source not in relaid:
                    stem = f"{node.name or node.output[0]}/{'key' if slot == 1 else 'value'}_bsd"
                    transposed = f"{stem}/transposed"
                    flat = f"{stem}/output"
                    new_nodes.append(
                        helper.make_node("Transpose", [source], [transposed], name=f"{stem}/Transpose",
                                         perm=[0, 2, 1, 3])
                    )
                    new_nodes.append(
                        helper.make_node("Reshape", [transposed, RESHAPE_3D], [flat],
                                         name=f"{stem}/Reshape")
                    )
                    relaid[source] = flat
                node.input[slot] = relaid[source]
        new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    return len(nodes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="decoder.onnx, or a GenAI export directory")
    parser.add_argument("-o", "--output", type=Path, help="output path (default: in place)")
    args = parser.parse_args(argv)
    source = args.model / "decoder.onnx" if args.model.is_dir() else args.model
    if not source.is_file():
        print(f"error: {source} not found", file=sys.stderr)
        return 1
    # Graph only: external data stays in its file, referenced by the same location.
    model = onnx.load(str(source), load_external_data=False)
    count = rewrite(model)
    if count == 0:
        print(f"error: no 4D cross-attention MultiHeadAttention in {source}", file=sys.stderr)
        return 1
    out = args.output or source
    if out.resolve().parent != source.resolve().parent and any(
        init.data_location == TensorProto.EXTERNAL for init in model.graph.initializer
    ):
        print("error: an export with external data must be rewritten in its own directory",
              file=sys.stderr)
        return 1
    onnx.save(model, str(out))
    print(f"{out}: {count} cross-attention nodes take 3D key/value")
    return 0


if __name__ == "__main__":
    sys.exit(main())
