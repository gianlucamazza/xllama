#!/usr/bin/env python3
"""Tests for scripts/dml_mha_rewrite.py and scripts/fp32_logits.py (#884; needs the pinned onnx).

onnxruntime is optional: with it, the rewritten MultiHeadAttention must give
the same output as the original on the CPU EP.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bsd = _load("dml_mha_rewrite")
fp32_logits = _load("fp32_logits")

try:
    import onnxruntime
except ImportError:  # CI installs onnx only
    onnxruntime = None

HEADS, HEAD_SIZE, FRAMES, TOKENS = 2, 4, 6, 3
HIDDEN = HEADS * HEAD_SIZE


def mha_model(cross=True, self_attention=True):
    """A decoder-shaped graph: optional self-attention with past, then cross-attention."""
    f16 = TensorProto.FLOAT16
    inputs = [helper.make_tensor_value_info("query", f16, ["batch", "seq", HIDDEN])]
    nodes, outputs = [], []
    if self_attention:
        inputs += [
            helper.make_tensor_value_info(name, f16, ["batch", HEADS, "past", HEAD_SIZE])
            for name in ("past_key_self", "past_value_self")
        ]
        nodes.append(helper.make_node(
            "MultiHeadAttention",
            ["query", "query", "query", "", "", "", "past_key_self", "past_value_self"],
            ["self_out", "present_key_self", "present_value_self"],
            name="self_attn", domain="com.microsoft", num_heads=HEADS, unidirectional=1))
        outputs += [helper.make_tensor_value_info("self_out", f16, ["batch", "seq", HIDDEN])]
    if cross:
        inputs += [
            helper.make_tensor_value_info(name, f16, ["batch", HEADS, FRAMES, HEAD_SIZE])
            for name in ("past_key_cross", "past_value_cross")
        ]
        nodes.append(helper.make_node(
            "MultiHeadAttention", ["query", "past_key_cross", "past_value_cross"], ["cross_out"],
            name="cross_attn", domain="com.microsoft", num_heads=HEADS, scale=0.5,
            unidirectional=0))
        outputs += [helper.make_tensor_value_info("cross_out", f16, ["batch", "seq", HIDDEN])]
    graph = helper.make_graph(nodes, "decoder", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[
        helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 8
    return model


def cross_node(model):
    return next(n for n in model.graph.node if n.name == "cross_attn")


class DmlMhaRewriteTests(unittest.TestCase):
    def test_rewrites_only_the_4d_cross_attention(self):
        model = mha_model()
        self.assertEqual(bsd.rewrite(model), (1, 1))
        self_attn = next(n for n in model.graph.node if n.name == "self_attn")
        self.assertEqual(list(self_attn.input)[:3], ["query"] * 3)
        cross = cross_node(model)
        self.assertNotEqual(cross.input[1], "past_key_cross")
        self.assertNotEqual(cross.input[2], "past_value_cross")
        ops = [n.op_type for n in model.graph.node]
        self.assertEqual(ops.count("Transpose"), 2)
        self.assertEqual(ops.count("Reshape"), 2)
        # Producers come before the node that reads them.
        produced = set(i.name for i in model.graph.input) | {i.name for i in model.graph.initializer}
        for node in model.graph.node:
            for name in node.input:
                self.assertTrue(not name or name in produced, f"{node.name} reads {name} too early")
            produced.update(node.output)
        onnx.checker.check_model(model)

    def test_graph_io_unchanged(self):
        before = mha_model()
        after = mha_model()
        bsd.rewrite(after)
        self.assertEqual([i.name for i in before.graph.input], [i.name for i in after.graph.input])
        self.assertEqual([o.name for o in before.graph.output], [o.name for o in after.graph.output])

    def test_idempotent(self):
        model = mha_model()
        self.assertEqual(bsd.rewrite(model), (1, 1))
        self.assertEqual(bsd.rewrite(model), (0, 0))

    def test_nothing_to_rewrite(self):
        model = mha_model(cross=False, self_attention=False)
        self.assertEqual(bsd.rewrite(model), (0, 0))
        self.assertNotIn("Transpose", [n.op_type for n in model.graph.node])

    def test_relayout_is_bsd(self):
        """The tensors the cross-attention now reads are key/value as [B, frames, heads*size]."""
        model = mha_model(self_attention=False)
        bsd.rewrite(model)
        cross = cross_node(model)
        relayout = helper.make_graph(
            [n for n in model.graph.node if n.op_type in ("Transpose", "Reshape")],
            "relayout",
            [i for i in model.graph.input if i.name != "query"],
            [helper.make_tensor_value_info(name, TensorProto.FLOAT16, None)
             for name in cross.input[1:3]],
            list(model.graph.initializer))
        rng = np.random.default_rng(884)
        key = rng.standard_normal((1, HEADS, FRAMES, HEAD_SIZE)).astype(np.float16)
        value = rng.standard_normal((1, HEADS, FRAMES, HEAD_SIZE)).astype(np.float16)
        k3, v3 = ReferenceEvaluator(helper.make_model(relayout)).run(
            None, {"past_key_cross": key, "past_value_cross": value})
        np.testing.assert_array_equal(k3, key.transpose(0, 2, 1, 3).reshape(1, FRAMES, HIDDEN))
        np.testing.assert_array_equal(v3, value.transpose(0, 2, 1, 3).reshape(1, FRAMES, HIDDEN))

    def test_cli_rewrites_a_directory_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx.save(mha_model(), str(Path(tmp) / "decoder.onnx"))
            self.assertEqual(bsd.main([tmp]), 0)
            self.assertEqual(bsd.rewrite(onnx.load(str(Path(tmp) / "decoder.onnx"))), (0, 0))
            self.assertEqual(bsd.main([tmp]), 1)  # nothing left to rewrite

    @unittest.skipIf(onnxruntime is None, "onnxruntime not installed")
    def test_same_attention_on_the_cpu_ep(self):
        original = mha_model(self_attention=False)
        rewritten = mha_model(self_attention=False)
        bsd.rewrite(rewritten)
        rng = np.random.default_rng(885)
        feeds = {
            "query": rng.standard_normal((1, TOKENS, HIDDEN)).astype(np.float16),
            "past_key_cross": rng.standard_normal((1, HEADS, FRAMES, HEAD_SIZE)).astype(np.float16),
            "past_value_cross": rng.standard_normal((1, HEADS, FRAMES, HEAD_SIZE)).astype(np.float16),
        }
        outs = [
            onnxruntime.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
            .run(None, feeds)[0]
            for m in (original, rewritten)
        ]
        np.testing.assert_allclose(outs[0].astype(np.float32), outs[1].astype(np.float32), atol=1e-3)

    def _bias(self, model, query, past_key):
        """Evaluate the causal-bias subgraph of the rewritten self-attention."""
        self_attn = next(n for n in model.graph.node if n.name == "self_attn")
        bias = self_attn.input[5]
        nodes = [n for n in model.graph.node if n.name.startswith("dml_mha_rewrite/self_attn/causal/")]
        graph = helper.make_graph(
            nodes, "bias",
            [i for i in model.graph.input if i.name in ("query", "past_key_self")],
            [helper.make_tensor_value_info(bias, TensorProto.FLOAT16, None)],
            list(model.graph.initializer))
        return ReferenceEvaluator(helper.make_model(graph, opset_imports=[
            helper.make_opsetid("", 17)])).run(None, {"query": query, "past_key_self": past_key})[0]

    def test_self_attention_gets_an_explicit_causal_bias(self):
        model = mha_model(cross=False)
        self.assertEqual(bsd.rewrite(model), (0, 1))
        self_attn = next(n for n in model.graph.node if n.name == "self_attn")
        self.assertEqual(next(a.i for a in self_attn.attribute if a.name == "unidirectional"), 0)
        onnx.checker.check_model(model)
        for past, seq in ((0, 3), (2, 3), (5, 1)):
            query = np.zeros((1, seq, HIDDEN), np.float16)
            past_key = np.zeros((1, HEADS, past, HEAD_SIZE), np.float16)
            bias = self._bias(model, query, past_key)
            self.assertEqual(bias.shape, (1, HEADS, seq, past + seq))
            rows = np.arange(past, past + seq)[:, None]
            cols = np.arange(past + seq)[None, :]
            expected = np.where(cols > rows, np.float16(bsd.MASK_FILL), np.float16(0))
            for head in range(HEADS):
                np.testing.assert_array_equal(bias[0, head], expected)

    def test_fp32_logits(self):
        f16 = TensorProto.FLOAT16
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["logits"])], "decoder",
            [helper.make_tensor_value_info("x", f16, [1, 2, 5])],
            [helper.make_tensor_value_info("logits", f16, [1, 2, 5])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        self.assertTrue(fp32_logits.rewrite(model))
        self.assertEqual(model.graph.output[0].name, "logits")
        self.assertEqual(model.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        onnx.checker.check_model(model)
        x = np.arange(10, dtype=np.float16).reshape(1, 2, 5) / 3
        (out,) = ReferenceEvaluator(model).run(None, {"x": x})
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, x.astype(np.float32))
        self.assertFalse(fp32_logits.rewrite(model))  # already fp32

    @unittest.skipIf(onnxruntime is None, "onnxruntime not installed")
    def test_causal_bias_matches_unidirectional_on_the_cpu_ep(self):
        original = mha_model(cross=False)
        rewritten = mha_model(cross=False)
        bsd.rewrite(rewritten)
        rng = np.random.default_rng(886)
        for past in (0, 2):
            feeds = {
                "query": rng.standard_normal((1, TOKENS, HIDDEN)).astype(np.float16),
                "past_key_self": rng.standard_normal((1, HEADS, past, HEAD_SIZE)).astype(np.float16),
                "past_value_self": rng.standard_normal((1, HEADS, past, HEAD_SIZE)).astype(np.float16),
            }
            outs = [
                onnxruntime.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
                .run(None, feeds)
                for m in (original, rewritten)
            ]
            for a, b in zip(*outs):
                np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), atol=2e-3)


if __name__ == "__main__":
    unittest.main()
