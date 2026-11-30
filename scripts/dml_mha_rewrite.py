#!/usr/bin/env python3
"""Rewrite com.microsoft.MultiHeadAttention nodes the ORT DML kernel gets wrong (#884).

The ORT 1.24.4 DML kernel (DmlOperatorMultiHeadAttention.cpp, unchanged
upstream since 2024) has two gaps that the GenAI 0.14.1 Whisper decoder hits.
Both were reproduced on Series S with scripts/make-op-repro.py and the
oprepro.flag runner:

1. **4D cross-attention key/value.** The builder feeds cross-attention
   key/value straight from the encoder's BNSH cross cache,
   [batch, num_heads, frames, head_size], with no past inputs. The kernel
   reads any 4D key as a *past* key, gives DirectML no key, and session
   creation fails with 80070057. The fix inserts Transpose(perm 0,2,1,3) and
   Reshape([0, 0, -1]) so the node reads [batch, frames, num_heads * head_size],
   a layout the kernel runs and that matches the CPU EP.

2. **unidirectional=1 is ignored.** The kernel never reads the attribute and
   DirectML's MHA has no causal flag, so multi-token self-attention (the
   decoder prefill) runs non-causally. The fix gives each such node an
   explicit causal attention_bias [batch, num_heads, S, P + S]: 0 where the
   key position is at or before the query's absolute position P + i, -10000
   (the kernel's own mask fill value) after it. S is the query length and P
   the past length, both read from the node's own inputs at run time. The
   node then has unidirectional=0, so every EP applies the same mask.

The graph's inputs and outputs do not change, so GenAI's caches keep their
layout. Nodes that need neither rewrite are left as is.

Usage:
    dml_mha_rewrite.py MODEL_DIR_OR_ONNX [-o OUT.onnx]

With a directory, rewrites MODEL_DIR/decoder.onnx in place. External data
stays where it is: only the graph changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MSFT_DOMAIN = "com.microsoft"
PREFIX = "dml_mha_rewrite"
MASK_FILL = -10000.0
SHAPE_3D = f"{PREFIX}/shape_bsd"
ZERO = f"{PREFIX}/zero"
ONE = f"{PREFIX}/one"
ZERO_1D = f"{PREFIX}/zero_1d"
ONE_1D = f"{PREFIX}/one_1d"
TWO_1D = f"{PREFIX}/two_1d"


def _value_info(model, name):
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if vi.name == name:
            return vi
    return None


def _rank(model, name):
    vi = _value_info(model, name)
    if vi is None or not vi.type.tensor_type.HasField("shape"):
        return None
    return len(vi.type.tensor_type.shape.dim)


def _inputs(node):
    return list(node.input) + [""] * (8 - len(node.input))


def _attr(node, name, default=0):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def _mha_nodes(model):
    """(index, node) of every com.microsoft.MultiHeadAttention node."""
    return [(i, n) for i, n in enumerate(model.graph.node)
            if n.op_type == "MultiHeadAttention" and n.domain == MSFT_DOMAIN]


def cross_attention_nodes(model):
    """Indices of MultiHeadAttention nodes with 4D key and value and no past inputs."""
    found = []
    for index, node in _mha_nodes(model):
        ins = _inputs(node)
        if not ins[1] or not ins[2] or ins[6] or ins[7]:
            continue
        if _rank(model, ins[1]) == 4 and _rank(model, ins[2]) == 4:
            found.append(index)
    return found


def causal_nodes(model):
    """Indices of unidirectional=1 nodes with 3D query/key/value and no bias or mask."""
    found = []
    for index, node in _mha_nodes(model):
        ins = _inputs(node)
        if _attr(node, "unidirectional") != 1 or ins[3] or ins[4] or ins[5]:
            continue
        if all(name and _rank(model, name) == 3 for name in ins[:3]):
            found.append(index)
    return found


def _add_initializer(graph, name, value):
    if not any(init.name == name for init in graph.initializer):
        graph.initializer.append(numpy_helper.from_array(value, name))
    return name


def _shared_initializers(graph):
    _add_initializer(graph, SHAPE_3D, np.array([0, 0, -1], dtype=np.int64))
    _add_initializer(graph, ZERO, np.array(0, dtype=np.int64))
    _add_initializer(graph, ONE, np.array(1, dtype=np.int64))
    _add_initializer(graph, ZERO_1D, np.array([0], dtype=np.int64))
    _add_initializer(graph, ONE_1D, np.array([1], dtype=np.int64))
    _add_initializer(graph, TWO_1D, np.array([2], dtype=np.int64))


def _causal_bias(graph, node, stem, elem_type):
    """Nodes computing the [B, N, S, P+S] causal bias for one MHA node, and its name."""
    ins = _inputs(node)
    heads = _add_initializer(graph, f"{PREFIX}/heads_{_attr(node, 'num_heads')}",
                             np.array([_attr(node, "num_heads")], dtype=np.int64))
    fill = _add_initializer(graph, f"{PREFIX}/fill_{elem_type}",
                            np.array(MASK_FILL, dtype=helper.tensor_dtype_to_np_dtype(elem_type)))

    def out(name):
        return f"{stem}/{name}"

    def make(op, inputs, output, **attrs):
        return helper.make_node(op, inputs, [out(output)], name=out(output), **attrs)

    nodes = [
        make("Shape", [ins[0]], "q_shape"),
        make("Slice", [out("q_shape"), ZERO_1D, ONE_1D], "batch_1d"),
        make("Slice", [out("q_shape"), ONE_1D, TWO_1D], "seq_1d"),
        make("Squeeze", [out("seq_1d")], "seq"),
    ]
    past = ZERO
    if ins[6]:
        nodes += [
            make("Shape", [ins[6]], "past_shape"),
            make("Slice", [out("past_shape"), TWO_1D, f"{PREFIX}/three_1d"], "past_1d"),
            make("Squeeze", [out("past_1d")], "past"),
        ]
        _add_initializer(graph, f"{PREFIX}/three_1d", np.array([3], dtype=np.int64))
        past = out("past")
    nodes += [
        make("Add", [past, out("seq")], "total"),
        # Absolute position of each query row, and of each key column.
        make("Range", [past, out("total"), ONE], "rows"),
        make("Range", [ZERO, out("total"), ONE], "cols"),
        make("Unsqueeze", [out("rows"), ONE_1D], "rows_2d"),
        make("Unsqueeze", [out("cols"), ZERO_1D], "cols_2d"),
        make("Greater", [out("cols_2d"), out("rows_2d")], "future"),
        make("Cast", [out("future")], "future_t", to=elem_type),
        make("Mul", [out("future_t"), fill], "bias_2d"),
        make("Unsqueeze", [out("total"), ZERO_1D], "total_1d"),
        make("Concat", [out("batch_1d"), heads, out("seq_1d"), out("total_1d")], "bias_shape", axis=0),
        make("Expand", [out("bias_2d"), out("bias_shape")], "bias"),
    ]
    return nodes, out("bias")


def rewrite(model):
    """Rewrite in place; return (cross-attention nodes, causal nodes) rewritten."""
    cross = set(cross_attention_nodes(model))
    causal = set(causal_nodes(model))
    if not cross and not causal:
        return 0, 0
    graph = model.graph
    _shared_initializers(graph)
    relaid = {}
    new_nodes = []
    for index, node in enumerate(graph.node):
        stem = f"{PREFIX}/{node.name or node.output[0]}"
        if index in cross:
            for slot, label in ((1, "key"), (2, "value")):
                source = node.input[slot]
                if source not in relaid:
                    base = f"{stem}/{label}_bsd"
                    new_nodes.append(helper.make_node(
                        "Transpose", [source], [f"{base}/transposed"], name=f"{base}/Transpose",
                        perm=[0, 2, 1, 3]))
                    new_nodes.append(helper.make_node(
                        "Reshape", [f"{base}/transposed", SHAPE_3D], [f"{base}/output"],
                        name=f"{base}/Reshape"))
                    relaid[source] = f"{base}/output"
                node.input[slot] = relaid[source]
        if index in causal:
            vi = _value_info(model, node.input[0])
            elem_type = vi.type.tensor_type.elem_type if vi is not None else TensorProto.FLOAT16
            bias_nodes, bias = _causal_bias(graph, node, f"{stem}/causal", elem_type)
            new_nodes.extend(bias_nodes)
            while len(node.input) < 6:
                node.input.append("")
            node.input[5] = bias
            for a in node.attribute:
                if a.name == "unidirectional":
                    a.i = 0
        new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    return len(cross), len(causal)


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
    cross, causal = rewrite(model)
    if cross == 0 and causal == 0:
        print(f"error: no MultiHeadAttention node to rewrite in {source}", file=sys.stderr)
        return 1
    out = args.output or source
    if out.resolve().parent != source.resolve().parent and any(
        init.data_location == TensorProto.EXTERNAL for init in model.graph.initializer
    ):
        print("error: an export with external data must be rewritten in its own directory",
              file=sys.stderr)
        return 1
    onnx.save(model, str(out))
    print(f"{out}: {cross} cross-attention nodes take 3D key/value, "
          f"{causal} self-attention nodes take an explicit causal bias")
    return 0


if __name__ == "__main__":
    sys.exit(main())
