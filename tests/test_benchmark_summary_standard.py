#!/usr/bin/env python3
"""Tests for generate-benchmark-summary.py: the standard-benchmark section
(#597) and the bench protocol of a model summary row (#862)."""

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
        self.assertEqual(MODULE._chart_row(rows[0])["backend"], "llama.cpp CPU · t6 · protocol 2")

    def test_one_selector_cannot_mix_protocols(self):
        with self.assertRaisesRegex(ValueError, r"bench protocols \[1, 2\]"):
            self.resolve([OLD_HOST, OLD_HOST, NEW_HOST, NEW_HOST])
        rows = self.resolve([OLD_HOST, OLD_HOST, NEW_HOST, NEW_HOST],
                            selector={"model": "m1", "host": NEW_HOST})
        self.assertEqual((rows[0]["bench_protocol"], rows[0]["spread"][2]), (2, 2))


class ChartRowTests(unittest.TestCase):
    """What the chart is told about a row: its backend series, spread and gaps."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = MODULE.RESULTS
        MODULE.RESULTS = Path(self.tmp.name)

    def tearDown(self):
        MODULE.RESULTS = self.saved
        self.tmp.cleanup()

    def resolve(self, lines, **spec):
        (MODULE.RESULTS / "run.csv").write_text(
            "\n".join([CSV_HEADER] + lines) + "\n", encoding="utf-8"
        )
        spec = {"label": "Model One", "params": "1B", "source": "run.csv",
                "selector": {"model": "m1"}, "backend_key": "llama",
                "backend_label": "llama.cpp CPU · t6", **spec}
        return MODULE.resolve_rows({"rows": [spec]})

    @staticmethod
    def line(backend="cpu", prefill="400.0", decode="20.0", run_index=""):
        return f"m1,Q4_0,{backend},6,{prefill},{decode},900,1000,{OLD_HOST},2026-12-01T00:00:00Z,{run_index}"

    def test_d3d12_run_needs_the_d3d12_key(self):
        with self.assertRaisesRegex(ValueError, "disagrees with the CSV backend"):
            self.resolve([self.line(backend="d3d12")])
        with self.assertRaisesRegex(ValueError, "disagrees with the CSV backend"):
            self.resolve([self.line()], backend_key="d3d12")
        rows = self.resolve([self.line(backend="d3d12")], backend_key="d3d12")
        self.assertEqual(MODULE._chart_row(rows[0])["be"], "d3d12")

    def test_unknown_backend_key_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown backend_key 'gpu'"):
            self.resolve([self.line()], backend_key="gpu")

    def test_untimed_prefill_is_not_published_as_zero(self):
        rows = self.resolve([self.line(prefill="0.00")])
        self.assertIsNone(rows[0]["prefill"])
        self.assertIsNone(MODULE._chart_row(rows[0])["prefill"])
        self.assertIn("| — | **20.0** |", MODULE.markdown_table(rows))

    def test_chart_row_carries_the_spread(self):
        single = MODULE._chart_row(self.resolve([self.line()])[0])
        self.assertEqual((single["lo"], single["hi"], single["n"]), (20.0, 20.0, 1))
        repeats = [self.line(decode=d, run_index=i) for i, d in ((1, "19.0"), (2, "20.0"), (3, "22.0"))]
        row = MODULE._chart_row(self.resolve(repeats)[0])
        self.assertEqual((row["decode"], row["lo"], row["hi"], row["n"]), (20.0, 19.0, 22.0, 3))
        self.assertEqual(row["backend"], "llama.cpp CPU · t6")

    def test_tag_repeating_the_label_is_dropped(self):
        rows = self.resolve([self.line()], label="Model One (benchmark only)", tag="benchmark only")
        self.assertNotIn("tag", MODULE._chart_row(rows[0]))
        rows = self.resolve([self.line()], tag="coding")
        self.assertEqual(MODULE._chart_row(rows[0])["tag"], "coding")

    def test_catalogue_entry_must_be_the_measured_quant(self):
        catalogue = {"models": [{"name": "m1", "kind": "gguf", "files": [
            {"filename": "LICENSE", "approx_bytes": 1024},
            {"filename": "Model-One-Q4_0.gguf", "approx_bytes": 3 * 2**20}]}]}
        (MODULE.RESULTS / "run.csv").write_text(f"{CSV_HEADER}\n{self.line()}\n", encoding="utf-8")
        spec = {"label": "Model One", "params": "1B", "source": "run.csv",
                "selector": {"model": "m1"}, "backend_key": "llama", "backend_label": "CPU"}
        rows = MODULE.resolve_rows({"rows": [{**spec, "catalogue": "m1"}]}, catalogue)
        self.assertEqual(MODULE._chart_row(rows[0])["catalogue"], {"id": "m1", "mib": 3})
        self.assertIsNone(MODULE.resolve_rows({"rows": [spec]}, catalogue)[0]["catalogue_entry"])
        with self.assertRaisesRegex(ValueError, "catalogue 'm9' is not in the manifest"):
            MODULE.resolve_rows({"rows": [{**spec, "catalogue": "m9"}]}, catalogue)
        catalogue["models"][0]["files"][1]["filename"] = "Model-One-Q4_K_M.gguf"
        with self.assertRaisesRegex(ValueError, "CSV quant Q4_0 is not catalogue m1"):
            MODULE.resolve_rows({"rows": [{**spec, "catalogue": "m1"}]}, catalogue)

    def test_spotlight_card_needs_exactly_one_row(self):
        rows = self.resolve([self.line()])
        rows[0]["catalogue_entry"] = {"id": "m1", "mib": 3}
        card = {"catalogue": "m1", "quant": "Q4_0", "note": "n"}
        self.assertEqual(MODULE.resolve_spotlight({"spotlight": {"cards": [card]}}, rows)[0]["src"], "run")
        with self.assertRaisesRegex(ValueError, "spotlight m1 Q4_K_M: 0 summary rows match"):
            MODULE.resolve_spotlight({"spotlight": {"cards": [{**card, "quant": "Q4_K_M"}]}}, rows)

    def test_chart_states_the_run_dates_and_the_kv_run(self):
        rows = self.resolve([self.line()])
        old = self.resolve([self.line().replace("2026-12-01", "2026-07-01")])
        kv = [{"label": "a", "speedup": 4.0, "date": "2026-07-08"},
              {"label": "b", "speedup": 19.5, "date": "2026-07-16"}]
        chart = MODULE.js_data(rows + old, [], kv, [])
        self.assertIn('{"oldest": "2026-07-01", "latest": "2026-12-01", "on_latest": 1}', chart)
        self.assertIn('{"speedup": 19.5, "label": "b", "date": "2026-07-16"}', chart)

    def test_committed_chart_names_every_backend_key(self):
        chart = (ROOT / "docs/benchmarks-charts.html").read_text(encoding="utf-8")
        for key in MODULE.BACKEND_KEYS:
            self.assertRegex(chart, rf"\n    {key}:\s+\{{ name:")


KV_HEADER = "model,prefill1_ms,n_p1,prefill2_reuse_ms,n_p2_reuse,prefill2_cold_ms,n_p2_cold,speedup,date"


class DerivedTableTests(unittest.TestCase):
    """KV reuse and diffusion: the published table is the CSV row, nothing typed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = MODULE.RESULTS
        MODULE.RESULTS = Path(self.tmp.name)
        (MODULE.RESULTS / "kv.csv").write_text(
            f"{KV_HEADER}\nm1,150.1,32,103.7,22,505.2,114,4.87,2026-07-08T08:36:00Z\n"
            "m2,90.0,30,50.0,10,1000.0,200,20.00,2026-07-16T22:43:17Z\n",
            encoding="utf-8",
        )
        (MODULE.RESULTS / "diffuse.csv").write_text(
            "model,steps,seed,te_ms,unet_ms,unet_ms_per_step,vae_ms,total_ms,resolution,date\n"
            "sd,1,42,1006.6,3328.9,3328.9,2556.1,6891.6,512x512,2026-07-08T10:52:04Z\n",
            encoding="utf-8",
        )

    def tearDown(self):
        MODULE.RESULTS = self.saved
        self.tmp.cleanup()

    @staticmethod
    def kv(*models):
        return {"kv_reuse": [{"label": f"Backend · {m}", "source": "kv.csv", "model": m} for m in models]}

    def test_kv_table_is_the_csv_rows(self):
        rows = MODULE.resolve_kv_reuse(self.kv("m1", "m2"))
        text = MODULE.kv_reuse_markdown(rows)
        self.assertIn("| Backend · m1 (`kv`) | 103.7 (22 tok) | 505.2 (114 tok) | **4.87×** |", text)
        self.assertEqual(max(row["speedup"] for row in rows), 20.0)
        # The chart's headline names the run it came from.
        best = max(rows, key=lambda row: row["speedup"])
        self.assertEqual((best["label"], best["date"]), ("Backend · m2", "2026-07-16"))

    def test_undeclared_kv_row_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"not declared in the policy: \['m2'\]"):
            MODULE.resolve_kv_reuse(self.kv("m1"))

    def test_missing_kv_row_is_refused(self):
        with self.assertRaisesRegex(ValueError, "expected one m3 row"):
            MODULE.resolve_kv_reuse(self.kv("m1", "m2", "m3"))

    def test_diffusion_table_is_the_csv_row(self):
        text = MODULE.diffusion_markdown({"diffusion": {"source": "diffuse.csv", "model": "sd"}})
        self.assertIn("`diffuse.csv`, 512×512, 1 step:", text)
        self.assertIn("| UNet (1 step) | 3328.9 |", text)
        self.assertIn("| **Total** | **6891.6** |", text)

    def test_committed_tables_are_generated(self):
        text = (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
        for marker in (MODULE.KV_BEGIN, MODULE.KV_END, MODULE.DIFF_BEGIN, MODULE.DIFF_END):
            self.assertEqual(text.count(marker), 1, marker)


if __name__ == "__main__":
    unittest.main()
