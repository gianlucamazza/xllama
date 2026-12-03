#!/usr/bin/env python3
"""Move the weights of every ONNX graph in a model directory to external data.

The inverse of merge_onnx_external_data.py, for a catalogue entry that ships
external data (#893; the manifest lists its `.onnx.data` pins). With external data, ORT 1.24.4 maps the `.onnx.data` file
and uses the mapping as the CPU tensor, so a weight that is read sparsely
(the token-embedding Gather table) is only resident where it is touched. A
merged graph is parsed into the heap and every initializer is copied into
an ORT buffer, so the whole table stays resident
(docs/uwp-constraints.md §8).

Each `<graph>.onnx` with inline initializers of at least THRESHOLD bytes is
rewritten in place; those tensors move to `<graph>.onnx.data`, each at a
4096-byte aligned offset. Tensor bytes are copied unchanged, and the result
is reloaded and compared with the source before the directory is touched.

Usage: python scripts/split_onnx_external_data.py <model_dir>
"""

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import onnx
from onnx.external_data_helper import load_external_data_for_model, set_external_data

THRESHOLD = 1024
ALIGN = 4096


def inline_weights(model):
    return [t for t in model.graph.initializer if t.data_location != onnx.TensorProto.EXTERNAL]


def split_graph(onnx_path):
    """Split one graph in place. Returns the data file name, or None if nothing moved."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        print(f"{onnx_path.name} already uses external data, left alone")
        return None
    source = {t.name: hashlib.sha256(t.raw_data).digest() for t in inline_weights(model)}
    data_name = onnx_path.name + ".data"
    moved = 0
    with tempfile.TemporaryDirectory(dir=onnx_path.parent) as tmp:
        tmp_dir = Path(tmp)
        with open(tmp_dir / data_name, "wb") as data:
            offset = 0
            for tensor in inline_weights(model):
                raw = tensor.raw_data
                if len(raw) < THRESHOLD:
                    if tensor.ByteSize() >= THRESHOLD and not raw:
                        raise SystemExit(f"ERROR: {tensor.name} is large but has no raw_data")
                    continue
                pad = (-offset) % ALIGN
                data.write(b"\0" * pad)
                offset += pad
                data.write(raw)
                set_external_data(tensor, data_name, offset=offset, length=len(raw))
                tensor.ClearField("raw_data")
                tensor.data_location = onnx.TensorProto.EXTERNAL
                offset += len(raw)
                moved += 1
        if not moved:
            return None
        onnx.save_model(model, str(tmp_dir / onnx_path.name))
        del model
        check = onnx.load(str(tmp_dir / onnx_path.name), load_external_data=False)
        load_external_data_for_model(check, str(tmp_dir))
        for tensor in check.graph.initializer:
            if hashlib.sha256(tensor.raw_data).digest() != source[tensor.name]:
                raise SystemExit(f"ERROR: {tensor.name} changed while splitting {onnx_path.name}")
        os.replace(tmp_dir / data_name, onnx_path.parent / data_name)
        os.replace(tmp_dir / onnx_path.name, onnx_path)
    print(f"Split {onnx_path.name} -> {data_name} ({moved} tensors)")
    return data_name


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(f"Usage: {sys.argv[0]} <model_dir>", file=sys.stderr)
        return 1
    graphs = sorted(Path(argv[0]).glob("*.onnx"))
    if not graphs:
        print(f"ERROR: no .onnx file in {argv[0]}", file=sys.stderr)
        return 1
    split = [name for name in (split_graph(g) for g in graphs) if name]
    if not split:
        print("Nothing to split.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
