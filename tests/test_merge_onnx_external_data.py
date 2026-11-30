#!/usr/bin/env python3
"""Tests for scripts/merge_onnx_external_data.py (needs the pinned onnx)."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "merge_onnx_external_data", ROOT / "scripts" / "merge_onnx_external_data.py"
)
merge = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(merge)


def save_graph(path, values, data_name=None):
    """A one-initializer Identity graph, optionally with external data."""
    weight = numpy_helper.from_array(values, name="w")
    node = helper.make_node("Identity", ["w"], ["y"])
    graph = helper.make_graph([node], path.stem, [], [helper.make_tensor_value_info(
        "y", TensorProto.FLOAT, list(values.shape))], [weight])
    model = helper.make_model(graph)
    if data_name:
        onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=data_name, size_threshold=0)
    else:
        onnx.save_model(model, str(path))


def weight(path):
    model = onnx.load(str(path))
    return numpy_helper.to_array(model.graph.initializer[0])


class MergeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_every_graph_of_an_encoder_decoder_export_is_merged(self):
        enc = np.arange(64, dtype=np.float32)
        dec = np.arange(128, dtype=np.float32) * 2
        save_graph(self.dir / "encoder.onnx", enc, "encoder.onnx.data")
        save_graph(self.dir / "decoder.onnx", dec, "decoder.onnx.data")
        self.assertEqual(merge.main([str(self.dir)]), 0)
        self.assertFalse((self.dir / "encoder.onnx.data").exists())
        self.assertFalse((self.dir / "decoder.onnx.data").exists())
        for name, values in (("encoder.onnx", enc), ("decoder.onnx", dec)):
            model = onnx.load(str(self.dir / name), load_external_data=False)
            self.assertEqual(merge.external_locations(model), set())
            np.testing.assert_array_equal(weight(self.dir / name), values)
        # A second run finds nothing to merge and changes nothing.
        before = (self.dir / "decoder.onnx").read_bytes()
        self.assertEqual(merge.main([str(self.dir)]), 0)
        self.assertEqual((self.dir / "decoder.onnx").read_bytes(), before)

    def test_single_model_onnx_keeps_working(self):
        values = np.ones(32, dtype=np.float32)
        save_graph(self.dir / "model.onnx", values, "model.onnx.data")
        self.assertEqual(merge.main([str(self.dir)]), 0)
        self.assertFalse((self.dir / "model.onnx.data").exists())
        np.testing.assert_array_equal(weight(self.dir / "model.onnx"), values)

    def test_self_contained_graph_is_left_alone(self):
        save_graph(self.dir / "model.onnx", np.zeros(4, dtype=np.float32))
        before = (self.dir / "model.onnx").read_bytes()
        self.assertEqual(merge.main([str(self.dir)]), 0)
        self.assertEqual((self.dir / "model.onnx").read_bytes(), before)

    def test_missing_data_file_is_an_error(self):
        save_graph(self.dir / "encoder.onnx", np.zeros(8, dtype=np.float32), "encoder.onnx.data")
        (self.dir / "encoder.onnx.data").unlink()
        with self.assertRaisesRegex(SystemExit, "references missing data"):
            merge.main([str(self.dir)])

    def test_directory_without_graphs_is_an_error(self):
        self.assertEqual(merge.main([str(self.dir)]), 1)


if __name__ == "__main__":
    sys.exit(unittest.main())
