#!/usr/bin/env python3
"""Merge external data into every ONNX graph of a model directory.

ORT Runtime 1.24.4 calls weakly_canonical() in ValidateExternalDataPath()
when loading a model that has external data files. On Xbox AppContainer,
MSVC STL's weakly_canonical walks path segments from root and fails at
Q:/Users/UserMgr0 (inaccessible intermediate segment). Embedding all
weights in each .onnx prevents that code path from being reached.

A GenAI export may hold several graphs: model.onnx for a decoder-only LLM,
encoder.onnx and decoder.onnx for Whisper. Each .onnx that references
external data is rewritten self-contained, and the data files it referenced
are removed. A merged graph must stay under the 2 GB protobuf limit
(docs/uwp-constraints.md §8).

Usage: python scripts/merge_onnx_external_data.py <model_dir>
"""

import os
import sys
from pathlib import Path

import onnx
from onnx.external_data_helper import load_external_data_for_model

PROTOBUF_LIMIT = 2 * 1024 * 1024 * 1024


def external_locations(model):
    """The external data files a graph references, relative to its directory."""
    locations = set()
    for tensor in model.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            for entry in tensor.external_data:
                if entry.key == "location":
                    locations.add(entry.value)
    return locations


def merge_graph(onnx_path):
    """Merge one graph in place. Returns the files removed (empty if none)."""
    model_dir = onnx_path.parent
    model = onnx.load(str(onnx_path), load_external_data=False)
    locations = external_locations(model)
    if not locations:
        return []
    missing = [name for name in sorted(locations) if not (model_dir / name).is_file()]
    if missing:
        raise SystemExit(f"ERROR: {onnx_path.name} references missing data: {', '.join(missing)}")
    print(f"Merging {onnx_path.name} <- {', '.join(sorted(locations))}")
    load_external_data_for_model(model, str(model_dir))
    if model.ByteSize() >= PROTOBUF_LIMIT:
        raise SystemExit(f"ERROR: {onnx_path.name} would exceed the 2 GB protobuf limit")
    onnx.save_model(model, str(onnx_path), save_as_external_data=False)
    removed = []
    for name in sorted(locations):
        (model_dir / name).unlink()
        removed.append(name)
    return removed


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(f"Usage: {sys.argv[0]} <model_dir>", file=sys.stderr)
        return 1
    model_dir = Path(argv[0])
    graphs = sorted(model_dir.glob("*.onnx"))
    if not graphs:
        print(f"ERROR: no .onnx file in {model_dir}", file=sys.stderr)
        return 1
    merged = [g for g in graphs if merge_graph(g)]
    if not merged:
        print("No external data referenced, nothing to merge.")
        return 0
    size_mb = sum(os.path.getsize(g) for g in graphs) // 1024 // 1024
    print(f"Done. Self-contained graphs: {', '.join(g.name for g in merged)}; total {size_mb} MB")
    if size_mb > 600:
        print(
            f"WARNING: merged size {size_mb} MB exceeds the Xbox UWP disk budget (<600 MB).",
            file=sys.stderr,
        )
        print("         See docs/model-selection.md and docs/uwp-constraints.md §9.", file=sys.stderr)
    elif size_mb > 400:
        print(
            f"NOTE: merged size {size_mb} MB is in the borderline disk-budget zone (400–600 MB).",
            file=sys.stderr,
        )
        print("      Deploy may succeed on Series S but free space will be tight.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
