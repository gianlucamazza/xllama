#!/usr/bin/env python3
"""Make an fp16 decoder emit fp32 logits (#884).

ORT GenAI 0.14.1 converts fp16 logits to fp32 itself. On DirectML it does so
through byte-range copies and a GPU readback sized in bytes: the prefill copy
of the last position starts at position * vocab * 2 bytes, and the readback
is vocab * 2 bytes long. With an odd vocabulary (Whisper: 51865) neither is a
multiple of 4. On Series S, the fp16 Whisper decoder then transcribes wrongly:
a wrong first token, and an early `<|30.00|>`, the last vocabulary id. The
same graph with fp32 logits transcribes correctly on the same GPU.

This rewrite renames the decoder's fp16 `logits` output to an internal tensor
and adds one Cast to fp32 under the original name, so GenAI takes its fp32
path. Nothing else in the graph changes.

Usage:
    fp32_logits.py MODEL_DIR_OR_ONNX [--name logits] [-o OUT.onnx]

With a directory, rewrites MODEL_DIR/decoder.onnx in place. External data
stays where it is: only the graph changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

INTERNAL_SUFFIX = "/fp16"


def rewrite(model, name="logits"):
    """Rewrite in place; return True if the output was fp16 and is now fp32."""
    graph = model.graph
    output = next((o for o in graph.output if o.name == name), None)
    if output is None or output.type.tensor_type.elem_type != TensorProto.FLOAT16:
        return False
    internal = name + INTERNAL_SUFFIX
    for node in graph.node:
        for i, produced in enumerate(node.output):
            if produced == name:
                node.output[i] = internal
        for i, consumed in enumerate(node.input):
            if consumed == name:
                node.input[i] = internal
    graph.node.append(helper.make_node("Cast", [internal], [name], name=f"{name}/to_fp32",
                                       to=TensorProto.FLOAT))
    output.type.tensor_type.elem_type = TensorProto.FLOAT
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="decoder.onnx, or a GenAI export directory")
    parser.add_argument("--name", default="logits", help="graph output to convert (default: logits)")
    parser.add_argument("-o", "--output", type=Path, help="output path (default: in place)")
    args = parser.parse_args(argv)
    source = args.model / "decoder.onnx" if args.model.is_dir() else args.model
    if not source.is_file():
        print(f"error: {source} not found", file=sys.stderr)
        return 1
    model = onnx.load(str(source), load_external_data=False)
    if not rewrite(model, args.name):
        print(f"error: {source} has no fp16 output named {args.name}", file=sys.stderr)
        return 1
    out = args.output or source
    if out.resolve().parent != source.resolve().parent and any(
        init.data_location == TensorProto.EXTERNAL for init in model.graph.initializer
    ):
        print("error: an export with external data must be rewritten in its own directory",
              file=sys.stderr)
        return 1
    onnx.save(model, str(out))
    print(f"{out}: output {args.name} is fp32")
    return 0


if __name__ == "__main__":
    sys.exit(main())
