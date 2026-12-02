#!/usr/bin/env python3
"""Tests for scripts/eval-embedding-retrieval.py — spec, prefixes, tasks, metrics (#522)."""

import copy
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "eval_embedding_retrieval", ROOT / "scripts/eval-embedding-retrieval.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class SpecTests(unittest.TestCase):
    def setUp(self):
        self.spec = MODULE.load_spec()

    def test_repo_spec_is_valid(self):
        self.assertEqual(self.spec["k"], 10)
        self.assertEqual(self.spec["max_input_tokens"], 512)
        self.assertEqual(set(self.spec["tasks"]), {"scifact", "belebele-ita"})

    def test_catalogue_models_match_manifest_pins(self):
        manifest = json.loads((ROOT / "uwp/models/manifest.json").read_text(encoding="utf-8"))
        files = {e["name"]: e["files"][0] for e in manifest["models"] if e.get("role") == "embedding"}
        for name, model in self.spec["models"].items():
            if model["status"] != "catalogue":
                continue
            self.assertIn(name, files)
            self.assertEqual(model["file"], files[name]["filename"])
            self.assertEqual(model["sha256"], files[name]["sha256"])

    def test_server_args_match_the_input_limit(self):
        args = self.spec["server_args"]
        n = str(self.spec["max_input_tokens"])
        for flag in ("-c", "-b", "-ub"):
            self.assertEqual(args[args.index(flag) + 1], n)

    def test_rejects_unknown_profile_and_bad_layout(self):
        bad = copy.deepcopy(self.spec)
        bad["models"]["embed-bge-m3"]["profile"] = "nope"
        with self.assertRaises(MODULE.EvalError):
            MODULE.validate_spec(bad)
        bad = copy.deepcopy(self.spec)
        bad["tasks"]["scifact"]["layout"] = "csv"
        with self.assertRaises(MODULE.EvalError):
            MODULE.validate_spec(bad)
        bad = copy.deepcopy(self.spec)
        bad["profiles"]["nomic-v2"]["query"] = "search_query: "
        with self.assertRaises(MODULE.EvalError):
            MODULE.validate_spec(bad)


class FormatTests(unittest.TestCase):
    def setUp(self):
        self.p = MODULE.load_spec()["profiles"]

    def test_nomic_prefixes(self):
        self.assertEqual(MODULE.format_query(self.p["nomic-v2"], " why? "), "search_query: why?")
        self.assertEqual(
            MODULE.format_document(self.p["nomic-v2"], "T", "body"), "search_document: T body"
        )
        self.assertEqual(
            MODULE.format_document(self.p["nomic-v2"], "", "body"), "search_document: body"
        )

    def test_bge_has_no_instruction(self):
        self.assertEqual(MODULE.format_query(self.p["bge-m3"], "q"), "q")
        self.assertEqual(MODULE.format_document(self.p["bge-m3"], "T", "b"), "T b")

    def test_embeddinggemma_prompts(self):
        g = self.p["embeddinggemma-2"]
        self.assertEqual(MODULE.format_query(g, "q"), "task: search result | query: q")
        self.assertEqual(MODULE.format_document(g, "T", "b"), "title: T | text: b")
        self.assertEqual(MODULE.format_document(g, "", "b"), "title: none | text: b")


class TaskTests(unittest.TestCase):
    def test_parse_qrels_skips_header(self):
        q = MODULE.parse_qrels(["query-id\tcorpus-id\tscore", "1\td1\t1", "1\td2\t2", "2\td3\t0"])
        self.assertEqual(q, {"1": {"d1": 1, "d2": 2}, "2": {"d3": 0}})
        with self.assertRaises(MODULE.EvalError):
            MODULE.parse_qrels(["1\td1"])

    def test_belebele_dedups_passages(self):
        rows = [
            {"flores_passage": "A", "question": "q0"},
            {"flores_passage": "B", "question": "q1"},
            {"flores_passage": "A", "question": "q2"},
        ]
        corpus, queries, qrels = MODULE.belebele_task(rows)
        self.assertEqual(list(corpus), ["p0", "p1"])
        self.assertEqual(queries, {"q0": "q0", "q1": "q1", "q2": "q2"})
        self.assertEqual(qrels["q2"], {"p0": 1})

    def test_sample_corpus_keeps_relevant_docs_and_order(self):
        corpus = {f"d{i}": {"title": "", "text": str(i)} for i in range(10)}
        qrels = {"q": {"d7": 1, "d3": 0, "missing": 1}}
        sub = MODULE.sample_corpus(corpus, qrels, 4, 42)
        self.assertEqual(len(sub), 4)
        self.assertIn("d7", sub)
        self.assertEqual(list(sub), [d for d in corpus if d in sub])
        self.assertEqual(sub, MODULE.sample_corpus(corpus, qrels, 4, 42))
        with self.assertRaises(MODULE.EvalError):
            MODULE.sample_corpus(corpus, {"q": {"d1": 1, "d2": 1}}, 1, 42)
        self.assertEqual(MODULE.ids_sha256(["b", "a"]), MODULE.ids_sha256(["a", "b"]))

    def test_corpus_sample_needs_size_equal_to_n_docs(self):
        bad = MODULE.load_spec()
        bad["tasks"]["scifact"]["corpus_sample"]["size"] = 999
        with self.assertRaises(MODULE.EvalError):
            MODULE.validate_spec(bad)

    def test_load_task_checks_pinned_counts(self):
        spec = MODULE.load_spec()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            rows = [{"flores_passage": "A", "question": "q"}]
            path = cache / spec["datasets"]["belebele-ita"]["file"]
            path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            spec["datasets"]["belebele-ita"]["sha256"] = MODULE.sha256_file(path)
            with self.assertRaises(MODULE.EvalError):
                MODULE.load_task(spec, "belebele-ita", cache)
            spec["tasks"]["belebele-ita"].update(n_queries=1, n_docs=1)
            corpus, queries, _ = MODULE.load_task(spec, "belebele-ita", cache)
            self.assertEqual((len(corpus), len(queries)), (1, 1))


class MetricTests(unittest.TestCase):
    def test_ndcg_perfect_and_graded(self):
        rels = {"a": 2, "b": 1}
        self.assertAlmostEqual(MODULE.ndcg_at_k(["a", "b", "c"], rels, 10), 1.0)
        swapped = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
        self.assertAlmostEqual(MODULE.ndcg_at_k(["b", "a"], rels, 10), swapped)
        self.assertEqual(MODULE.ndcg_at_k(["x"], rels, 10), 0.0)
        self.assertEqual(MODULE.ndcg_at_k(["a"], {"a": 0}, 10), 0.0)

    def test_ndcg_cuts_at_k(self):
        self.assertEqual(MODULE.ndcg_at_k(["x", "a"], {"a": 1}, 1), 0.0)

    def test_recall(self):
        rels = {"a": 1, "b": 2, "c": 0}
        self.assertEqual(MODULE.recall_at_k(["a", "c", "x"], rels, 10), 0.5)
        self.assertEqual(MODULE.recall_at_k(["x", "a"], rels, 1), 0.0)

    def test_paired_bootstrap_is_deterministic(self):
        a, b = [1.0, 0.5, 0.0, 1.0], [0.5, 0.5, 0.0, 0.0]
        r1 = MODULE.paired_bootstrap(a, b, rounds=200)
        r2 = MODULE.paired_bootstrap(a, b, rounds=200)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["delta"], 0.375)
        self.assertLessEqual(r1["ci_low"], r1["delta"])
        self.assertGreaterEqual(r1["ci_high"], r1["delta"])
        same = MODULE.paired_bootstrap(a, a, rounds=50)
        self.assertEqual((same["ci_low"], same["ci_high"]), (0.0, 0.0))
        with self.assertRaises(MODULE.EvalError):
            MODULE.paired_bootstrap([1.0], [])

    def test_recorded_command_drops_directories(self):
        cmd = ["nice", "-n", "15", "/x/bin/llama-server", "-m", "/y/m.gguf", "-t", "4"]
        self.assertEqual(
            MODULE.recorded_command(cmd),
            ["nice", "-n", "15", "llama-server", "-m", "m.gguf", "-t", "4"],
        )


if __name__ == "__main__":
    unittest.main()
