#!/usr/bin/env python3
"""Tests for scripts/split_onnx_external_data.py (needs the pinned onnx)."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split = load_script("split_onnx_external_data")
merge = load_script("merge_onnx_external_data")


def save_graph(path, big, small):
    """A two-initializer graph: one above the split threshold, one below."""
    inits = [numpy_helper.from_array(big, name="big"), numpy_helper.from_array(small, name="small")]
    nodes = [helper.make_node("Identity", ["big"], ["y"]), helper.make_node("Identity", ["small"], ["z"])]
    outputs = [
        helper.make_tensor_value_info("y", TensorProto.FLOAT, list(big.shape)),
        helper.make_tensor_value_info("z", TensorProto.FLOAT, list(small.shape)),
    ]
    onnx.save_model(helper.make_model(helper.make_graph(nodes, path.stem, [], outputs, inits)), str(path))


def tensors(path):
    model = onnx.load(str(path))
    return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}


def locations(path):
    model = onnx.load(str(path), load_external_data=False)
    out = {}
    for t in model.graph.initializer:
        info = {e.key: e.value for e in t.external_data}
        out[t.name] = (info.get("location"), int(info.get("offset", 0))) if info else None
    return out


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.big = np.arange(1024, dtype=np.float32)
        self.small = np.ones(4, dtype=np.float32)

    def test_every_graph_of_an_encoder_decoder_export_is_split(self):
        save_graph(self.dir / "encoder.onnx", self.big, self.small)
        save_graph(self.dir / "decoder.onnx", self.big * 2, self.small)
        self.assertEqual(split.main([str(self.dir)]), 0)
        for name, scale in (("encoder.onnx", 1), ("decoder.onnx", 2)):
            where = locations(self.dir / name)
            self.assertEqual(where["big"], (name + ".data", 0))
            self.assertIsNone(where["small"])
            got = tensors(self.dir / name)
            np.testing.assert_array_equal(got["big"], self.big * scale)
            np.testing.assert_array_equal(got["small"], self.small)

    def test_weights_start_on_a_page_boundary(self):
        save_graph(self.dir / "model.onnx", self.big, self.small)
        model = onnx.load(str(self.dir / "model.onnx"))
        model.graph.initializer.append(numpy_helper.from_array(self.big[:300], name="second"))
        onnx.save_model(model, str(self.dir / "model.onnx"))
        self.assertEqual(split.main([str(self.dir)]), 0)
        where = locations(self.dir / "model.onnx")
        self.assertEqual(where["second"], ("model.onnx.data", split.ALIGN))
        np.testing.assert_array_equal(tensors(self.dir / "model.onnx")["second"], self.big[:300])

    def test_split_then_merge_restores_the_weights(self):
        save_graph(self.dir / "model.onnx", self.big, self.small)
        self.assertEqual(split.main([str(self.dir)]), 0)
        self.assertEqual(merge.main([str(self.dir)]), 0)
        self.assertFalse((self.dir / "model.onnx.data").exists())
        got = tensors(self.dir / "model.onnx")
        np.testing.assert_array_equal(got["big"], self.big)
        np.testing.assert_array_equal(got["small"], self.small)

    def test_a_graph_already_on_external_data_is_left_alone(self):
        save_graph(self.dir / "model.onnx", self.big, self.small)
        self.assertEqual(split.main([str(self.dir)]), 0)
        before = [(self.dir / n).read_bytes() for n in ("model.onnx", "model.onnx.data")]
        self.assertEqual(split.main([str(self.dir)]), 0)
        after = [(self.dir / n).read_bytes() for n in ("model.onnx", "model.onnx.data")]
        self.assertEqual(before, after)

    def test_empty_directory_is_an_error(self):
        self.assertEqual(split.main([str(self.dir)]), 1)


if __name__ == "__main__":
    unittest.main()
