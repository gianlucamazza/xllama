#!/usr/bin/env python3
"""Tests for generate-benchmark-summary.py: the standard-benchmark section
(#597), the bench protocol of a model summary row (#862), and the backend,
catalogue and run facts the chart page takes from each row."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "generate_benchmark_summary", ROOT / "scripts/generate-benchmark-summary.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

SHA = "a" * 64
POLICY = {
    "standard": {
        "models": {"m1": {"label": "Model One", "gguf": "m1.gguf", "gguf_sha256": SHA}},
        "loglikelihood": {"source": "ll.jsonl", "tasks": ["hellaswag", "mmlu"]},
        "generative": {"tasks": ["ifeval", "gsm8k"], "sources": ["gen.jsonl"]},
    }
}


def ll_row(task, acc=50.0, chance=25.0, model="m1.gguf", sha=SHA):
    return {"model": model, "model_sha256": sha, "task": task, "acc": acc, "stderr": 2.0,
            "chance": chance, "hardware": "linux-host-declared"}


def gen_rows(task, n=2, partial=False, items=None):
    rows = [{"type": "item", "task": task, "key": i, "pass": i == 0} for i in range(
        n if items is None else items)]
    rows.append({"type": "summary", "task": task, "model": "m1", "partial": partial,
                 "n_items": n, "passed": 1, "acc": 50.0, "stderr": 35.36, "errors": 0,
                 "length_stops": 0, "instruction_acc": 75.0, "endpoint": "host",
                 "hardware": "linux-host-declared"})
    return rows


class StandardSummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = MODULE.RESULTS
        MODULE.RESULTS = Path(self.tmp.name)

    def tearDown(self):
        MODULE.RESULTS = self.saved
        self.tmp.cleanup()

    def write(self, name, rows):
        with (MODULE.RESULTS / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

    def good(self):
        self.write("ll.jsonl", [ll_row("hellaswag"), ll_row("mmlu", acc=30.0)])
        self.write("gen.jsonl", gen_rows("ifeval") + gen_rows("gsm8k"))

    def test_renders_both_tables(self):
        self.good()
        text = MODULE.standard_markdown(MODULE.resolve_standard(POLICY))
        self.assertIn("| Model One | 50.0 ± 2.0 | 30.0 ± 2.0 | linux-host-declared |", text)
        self.assertIn("| _chance_ | 25 | 25 | |", text)
        self.assertIn("| 1/2 ± 35.4 | 75.0 % | 1/2 ± 35.4 | 0 | `gen` |", text)
        self.assertTrue(text.startswith(MODULE.STD_BEGIN) and text.endswith(MODULE.STD_END))

    def test_missing_or_duplicate_task_fails(self):
        self.write("ll.jsonl", [ll_row("hellaswag")])
        self.write("gen.jsonl", gen_rows("ifeval") + gen_rows("gsm8k"))
        with self.assertRaisesRegex(ValueError, "missing"):
            MODULE.resolve_standard(POLICY)
        self.write("ll.jsonl", [ll_row("hellaswag"), ll_row("mmlu"), ll_row("mmlu")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            MODULE.resolve_standard(POLICY)

    def test_unpinned_model_fails(self):
        self.good()
        self.write("ll.jsonl", [ll_row("hellaswag", sha="b" * 64), ll_row("mmlu")])
        with self.assertRaisesRegex(ValueError, "sha256"):
            MODULE.resolve_standard(POLICY)
        self.write("ll.jsonl", [ll_row("hellaswag"), ll_row("mmlu"), ll_row("mmlu", model="x")])
        with self.assertRaisesRegex(ValueError, "undeclared GGUF"):
            MODULE.resolve_standard(POLICY)

    def test_partial_or_short_generative_run_fails(self):
        self.good()
        self.write("gen.jsonl", gen_rows("ifeval", partial=True) + gen_rows("gsm8k"))
        with self.assertRaisesRegex(ValueError, "partial"):
            MODULE.resolve_standard(POLICY)
        self.write("gen.jsonl", gen_rows("ifeval", items=1) + gen_rows("gsm8k"))
        with self.assertRaisesRegex(ValueError, "items"):
            MODULE.resolve_standard(POLICY)
        self.write("gen.jsonl", gen_rows("ifeval"))
        with self.assertRaisesRegex(ValueError, "must hold"):
            MODULE.resolve_standard(POLICY)

    def test_unknown_chance_prints_dash(self):
        self.good()
        self.write("ll.jsonl", [ll_row("hellaswag", chance=None), ll_row("mmlu")])
        policy = copy.deepcopy(POLICY)
        text = MODULE.standard_markdown(MODULE.resolve_standard(policy))
        self.assertIn("| _chance_ | — | 25 | |", text)

    def test_committed_policy_keeps_h9_as_the_gate(self):
        policy = json.loads((ROOT / "bench/benchmark-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(policy["quality"]["source"], "2026-09-30-h9-rescore.jsonl")
        self.assertIn("standard", policy)
        self.assertNotIn(policy["quality"]["source"], policy["standard"]["generative"]["sources"])


CSV_HEADER = "model,quant,backend,n_threads,prompt_tok_s,decode_tok_s,peak_ws_mb,load_ms,host,date,run_index"
OLD_HOST = "xbox-series-s-declared-t6-noeog"
NEW_HOST = "xbox-series-s-declared-t6-noeog-proto2"


class BenchProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = MODULE.RESULTS
        MODULE.RESULTS = Path(self.tmp.name)

    def tearDown(self):
        MODULE.RESULTS = self.saved
        self.tmp.cleanup()

    def resolve(self, hosts, selector=None):
        lines = [CSV_HEADER] + [
            f"m1,Q4_0,cpu,6,400.0,{20 + index}.0,900,1000,{host},2026-12-01T00:00:00Z,{index + 1}"
            for index, host in enumerate(hosts)
        ]
        (MODULE.RESULTS / "run.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        spec = {"label": "Model One", "params": "1B", "source": "run.csv",
                "selector": selector or {"model": "m1"}, "backend_key": "llama",
                "backend_label": "llama.cpp CPU · t6"}
        return MODULE.resolve_rows({"rows": [spec]})

    def test_protocol_is_read_from_the_host_tag(self):
        self.assertEqual(MODULE.bench_protocol({"host": OLD_HOST}), 1)
        self.assertEqual(MODULE.bench_protocol({"host": NEW_HOST}), 2)
        self.assertEqual(MODULE.bench_protocol({"host": "xbox-series-s-declared-proto2-stall"}), 2)
        self.assertEqual(MODULE.bench_protocol({}), 1)

    def test_protocol_1_rows_render_as_before(self):
        rows = self.resolve([OLD_HOST] * 3)
        self.assertEqual(rows[0]["bench_protocol"], 1)
        self.assertIn("| llama.cpp CPU · t6 |", MODULE.markdown_table(rows))

    def test_protocol_2_rows_are_labelled(self):
        rows = self.resolve([NEW_HOST] * 3)
        self.assertEqual(rows[0]["bench_protocol"], 2)
        self.assertIn("| llama.cpp CPU · t6 · protocol 2 |", MODULE.markdown_table(rows))

    def test_one_selector_cannot_mix_protocols(self):
        with self.assertRaisesRegex(ValueError, r"bench protocols \[1, 2\]"):
            self.resolve([OLD_HOST, OLD_HOST, NEW_HOST, NEW_HOST])
        rows = self.resolve([OLD_HOST, OLD_HOST, NEW_HOST, NEW_HOST],
                            selector={"model": "m1", "host": NEW_HOST})
        self.assertEqual((rows[0]["bench_protocol"], rows[0]["spread"][2]), (2, 2))


CATALOGUE = {"models": [
    {"name": "m1", "kind": "gguf", "files": [
        {"filename": "LICENSE", "approx_bytes": 1024},
        {"filename": "Model-One-Q4_0.gguf", "approx_bytes": 3 * 2**20}]},
    {"name": "ort1", "files": [{"filename": "model.onnx", "approx_bytes": 2**20}]},
]}


class ChartRowTests(unittest.TestCase):
    """The chart drew GPU rows as llama.cpp CPU, repeated a row's note, and
    hand-wrote a card's date and catalogue role: every fact now comes from data."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = MODULE.RESULTS
        MODULE.RESULTS = Path(self.tmp.name)

    def tearDown(self):
        MODULE.RESULTS = self.saved
        self.tmp.cleanup()

    def resolve(self, backend="cpu", quant="Q4_0", date="2026-12-01T00:00:00Z", runs=3, **spec):
        lines = [CSV_HEADER] + [
            f"m1,{quant},{backend},6,400.0,{20 + i}.0,900,1000,{OLD_HOST},{date},{i + 1}"
            for i in range(runs)
        ]
        (MODULE.RESULTS / "run.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        row = {"label": "Model One", "params": "1B", "source": "run.csv",
               "selector": {"model": "m1"}, "backend_key": "llama",
               "backend_label": "llama.cpp CPU · t6", **spec}
        return MODULE.resolve_rows({"rows": [row]}, CATALOGUE)

    def test_backend_key_must_match_the_csv_backend(self):
        with self.assertRaisesRegex(ValueError, "backend_key llama does not match CSV backend 'd3d12'"):
            self.resolve(backend="d3d12")
        with self.assertRaisesRegex(ValueError, "backend_key d3d12 does not match CSV backend 'cpu'"):
            self.resolve(backend_key="d3d12")
        with self.assertRaisesRegex(ValueError, "unknown backend_key 'gpu'"):
            self.resolve(backend_key="gpu")
        self.assertEqual(self.resolve(backend="d3d12", backend_key="d3d12")[0]["backend_key"], "d3d12")

    def test_dml_rows_before_the_label_fix_may_say_cpu(self):
        rows = self.resolve(backend="ort-genai-cpu", backend_key="dml", date="2026-07-07T00:00:00Z")
        self.assertEqual(rows[0]["backend_key"], "dml")
        with self.assertRaisesRegex(ValueError, "does not match CSV backend 'ort-genai-cpu'"):
            self.resolve(backend="ort-genai-cpu", backend_key="dml")

    def test_catalogue_entry_must_be_the_measured_quant(self):
        self.assertEqual(self.resolve(catalogue="m1")[0]["catalogue_entry"], {"id": "m1", "mib": 3})
        self.assertIsNone(self.resolve()[0]["catalogue_entry"])
        with self.assertRaisesRegex(ValueError, "CSV quant Q4_K_M is not catalogue m1"):
            self.resolve(quant="Q4_K_M", catalogue="m1")
        with self.assertRaisesRegex(ValueError, "catalogue 'm9' is not in the manifest"):
            self.resolve(catalogue="m9")

    def test_note_appears_once_in_the_chart_and_in_the_table_label(self):
        rows = self.resolve(label_note="tested, not shipping")
        self.assertIn("| Model One (tested, not shipping) |", MODULE.markdown_table(rows))
        chart = MODULE.js_data(rows, [], {"speedup": 2.0}, [])
        self.assertIn('"model": "Model One"', chart)
        self.assertIn('"note": "tested, not shipping"', chart)

    def test_chart_names_backends_dates_and_runs_from_the_rows(self):
        rows = self.resolve(backend="d3d12", backend_key="d3d12")
        rows += self.resolve(date="2026-07-01T00:00:00Z", runs=1)
        chart = MODULE.js_data(rows, [], {"speedup": 2.0}, [])
        self.assertIn('"name": "llama.cpp D3D12 GPU"', chart)
        self.assertIn('"name": "llama.cpp CPU"', chart)
        self.assertNotIn("ORT", chart)
        self.assertIn('{"oldest": "2026-07-01", "latest": "2026-12-01", "on_latest": 1}', chart)
        self.assertIn('"runs": 3', chart)
        self.assertIn('"runs": 1', chart)

    def test_spotlight_card_needs_exactly_one_row(self):
        rows = self.resolve(catalogue="m1")
        card = {"catalogue": "m1", "quant": "Q4_0", "note": "n"}
        self.assertEqual(MODULE.resolve_spotlight({"spotlight": {"cards": [card]}}, rows)[0]["src"], "run")
        with self.assertRaisesRegex(ValueError, "spotlight m1 Q4_K_M: 0 summary rows match"):
            MODULE.resolve_spotlight({"spotlight": {"cards": [{**card, "quant": "Q4_K_M"}]}}, rows)

    def test_kv_reuse_names_its_run(self):
        (MODULE.RESULTS / "kv.csv").write_text(
            "model,speedup,date\na,4.0,2026-07-08T00:00:00Z\nb,19.5,2026-07-16T00:00:00Z\n",
            encoding="utf-8")
        self.assertEqual(MODULE.max_kv_reuse({"kv_reuse_sources": ["kv.csv"]}),
                         {"speedup": 19.5, "model": "b", "date": "2026-07-16", "src": "kv"})


if __name__ == "__main__":
    unittest.main()
