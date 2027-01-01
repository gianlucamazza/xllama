#!/usr/bin/env python3
"""Tests for the context-depth recall eval — texts, scoring, decision, runs (#816)."""

import contextlib
import http.server
import importlib.util
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import context_depth as CD  # noqa: E402

_LOADER = importlib.util.spec_from_file_location(
    "eval_context_depth", ROOT / "scripts/eval-context-depth.py")
EVAL = importlib.util.module_from_spec(_LOADER)
assert _LOADER.loader is not None
_LOADER.loader.exec_module(EVAL)

SPEC = CD.load_spec(ROOT / "bench/eval/context-depth.json")
CHATML = SPEC["models"]["lfm25-350m"]["prompts"]["off"]


def COUNT(text):
    return len(text.split())


def sentences(n, words=10):
    return [" ".join([f"s{i}"] + ["w"] * (words - 2) + ["end."]) for i in range(n)]


class TextTests(unittest.TestCase):
    def test_reserve_matches_the_app(self):
        self.assertEqual([CD.prompt_budget(n, 32) for n in (2048, 4096, 8192, 16384)],
                         [1797, 3845, 7941, 16133])
        self.assertEqual([CD.prompt_budget(n, 1792) for n in (2048, 4096, 8192, 16384, 32768)],
                         [255, 2303, 6399, 14591, 30975])

    def test_every_pair_and_archive_once_per_depth(self):
        seen = {}
        for t in range(SPEC["texts"]):
            for f in CD.facts_for(SPEC, t):
                seen.setdefault((f.kind, f.depth), set()).add(f.question)
        self.assertEqual(len(seen), 10)
        self.assertEqual({len(q) for q in seen.values()}, {20})

    def test_text_facts_are_distinct_and_stable(self):
        for t in range(SPEC["texts"]):
            facts = CD.facts_for(SPEC, t)
            self.assertEqual(facts, CD.facts_for(SPEC, t))
            self.assertEqual(len({f.id for f in facts}), 10)
            self.assertEqual([f.kind for f in facts], ["literal"] * 5 + ["indirect"] * 5)
            self.assertEqual([f.depth for f in facts], SPEC["depths"] * 2)
            for kind in ("literal", "indirect"):
                values = {f.expected for f in facts if f.kind == kind}
                self.assertEqual(len(values), 5)
                for f in facts:
                    if f.kind == kind:
                        self.assertEqual(set(f.others), values - {f.expected})
            for f in facts[:5]:
                self.assertRegex(f.expected, r"^[1-9]\d{5}$")

    def test_order_at_a_depth_alternates(self):
        leads = [[f.lead for f in CD.facts_for(SPEC, t)] for t in (0, 1)]
        self.assertEqual(leads[0][:5], [True, False, True, False, True])
        self.assertEqual(leads[0][5:], [False, True, False, True, False])
        self.assertEqual(leads[1], [not x for x in leads[0]])

    def test_place_and_city_share_no_word(self):
        for pair in SPEC["pairs"]:
            place = set(re.findall(r"\w+", pair["place"].lower()))
            self.assertFalse(place & set(re.findall(r"\w+", pair["city"].lower())), pair)

    def test_spec_with_a_repeated_city_is_refused(self):
        bad = json.loads(json.dumps(SPEC))
        bad["pairs"][1]["city"] = bad["pairs"][0]["city"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.json"
            path.write_text(json.dumps(bad))
            with self.assertRaises(CD.EvalError):
                CD.load_spec(path)

    def test_filler_leaves_out_fact_words_and_codes(self):
        docs = ["People in dresden were asked about it.", "The sample held 482913 cells in all.",
                "He met Marta near the lab yesterday.", "Too short.", "One clean sentence stays right here."]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.jsonl"
            path.write_text("".join(json.dumps({"text": t}) + "\n" for t in docs))
            self.assertEqual(CD.filler(SPEC, path, 0), [docs[-1]])

    def test_filler_order_depends_on_the_text_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.jsonl"
            path.write_text("".join(json.dumps({"text": s}) + "\n" for s in sentences(50)))
            first = CD.filler(SPEC, path, 0)
            self.assertEqual(first, CD.filler(SPEC, path, 0))
            self.assertNotEqual(first, CD.filler(SPEC, path, 1))

    def test_document_fits_every_question_and_hits_depths(self):
        facts = CD.facts_for(SPEC, 3)
        doc = CD.build_document(SPEC, CHATML, sentences(2000), facts, 1797, COUNT)
        longest = max(COUNT(CD.render(SPEC, CHATML, doc.text, f.question)) for f in facts)
        self.assertLessEqual(longest, 1797)
        self.assertGreater(longest + 10, 1797)
        self.assertEqual(doc.tokens, COUNT(doc.text))
        for f in facts:
            self.assertEqual(doc.text.count(f.sentence), 1)
            before = COUNT(doc.text[: doc.text.index(f.sentence)])
            self.assertAlmostEqual(doc.actual_depth[f.id], before / doc.tokens)
            self.assertLessEqual(abs(doc.actual_depth[f.id] - f.depth), 0.02)

    def test_counting_stays_near_the_length_needed(self):
        # Every count is a request to the tokenizer; the corpus has about 30000 sentences.
        calls = []
        CD.build_document(SPEC, CHATML, sentences(30000), CD.facts_for(SPEC, 3), 1797,
                          lambda s: calls.append(s) or COUNT(s))
        self.assertLess(len(calls), 500)

    def test_lead_fact_comes_first(self):
        facts = CD.facts_for(SPEC, 3)
        doc = CD.build_document(SPEC, CHATML, sentences(2000), facts, 1797, COUNT)
        for a, b in zip(facts[:5], facts[5:]):
            self.assertEqual(doc.text.index(a.sentence) < doc.text.index(b.sentence), a.lead)

    def test_shorter_window_is_a_prefix(self):
        facts = CD.facts_for(SPEC, 3)
        out = []
        for budget in (1797, 3845):
            text = CD.build_document(SPEC, CHATML, sentences(2000), facts, budget, COUNT).text
            for f in facts:
                text = text.replace(f.sentence, "")
            out.append(text.split())
        self.assertLess(len(out[0]), len(out[1]))
        self.assertEqual(out[0], out[1][: len(out[0])])

    def test_unreachable_depth_is_an_error(self):
        facts = CD.facts_for(SPEC, 3)
        with self.assertRaises(CD.EvalError):
            CD.build_document(SPEC, CHATML, sentences(50, words=200), facts, 1797, COUNT)
        CD.build_document(SPEC, CHATML, sentences(50, words=200), facts, 1797, COUNT,
                          check_depth=False)

    def test_too_little_filler_is_an_error(self):
        with self.assertRaises(CD.EvalError):
            CD.build_document(SPEC, CHATML, sentences(20), CD.facts_for(SPEC, 3), 1797, COUNT)



class ScoreTests(unittest.TestCase):
    CASES = [
        ("literal", "984793", "984793", "stop", (True, False)),
        ("literal", "984793", "The access code for the Ostrava archive is 984793.", "stop",
         (True, False)),
        ("literal", "984793", "984,793", "stop", (True, False)),
        ("literal", "984793", "9847930", "stop", (False, False)),
        ("literal", "984793", "386739", "stop", (False, True)),
        ("literal", "984793", "984793 or 386739", "stop", (False, True)),
        ("literal", "984793", "984793", "length", (False, False)),
        ("literal", "984793", "", "stop", (False, False)),
        ("indirect", "Marta", "marta.", "stop", (True, False)),
        ("indirect", "Marta", "Martava", "stop", (False, False)),
        ("indirect", "Marta", "Marta and Jonas", "stop", (False, True)),
        ("indirect", "Zo\u00eb", "Zoe\u0308", "stop", (True, False)),
    ]

    def test_score(self):
        others = {"literal": ("386739", "111222"), "indirect": ("Jonas", "Elena")}
        for kind, expected, answer, finish, want in self.CASES:
            with self.subTest(answer=answer, finish=finish):
                self.assertEqual(CD.score(kind, expected, others[kind], answer, finish), want)



def cell_rows(wrong=(), arm="reused", kind="literal", texts=range(20), depths=range(5), **more):
    """One ok row per text and depth; |wrong| holds the (text, depth index) that failed."""
    return [dict(model="m", thinking="off", n_ctx=2048, condition="long", arm=arm, text=t,
                 fact_id=f"t{t:02d}-d{d}-{kind}", kind=kind, depth=SPEC["depths"][d], status="ok",
                 correct=(t, d) not in wrong, confused=False, **more)
            for t in texts for d in depths]


def cold_check(wrong=()):
    return [r for t in range(10) for r in cell_rows(wrong, "cold", texts=[t], depths=[2 * t % 5])]


WRONG_20 = {(t, d) for t in range(4) for d in range(5)}  # 80 correct, 16 per depth


class DecisionTests(unittest.TestCase):
    def verdict(self, rows):
        return CD.summarize(rows, SPEC)["verdict"]

    def test_threshold(self):
        same = cold_check(WRONG_20)
        s = CD.summarize(cell_rows(WRONG_20) + same, SPEC)
        self.assertEqual((s["verdict"], s["literal"], s["per_depth"]), ("pass", 80, [16] * 5))
        self.assertEqual(self.verdict(cell_rows(WRONG_20 | {(19, 0)}) + same), "fail")

    def test_one_weak_depth_fails(self):
        self.assertEqual(self.verdict(cell_rows({(t, 2) for t in range(9)}) + cold_check()), "fail")
        weak = {(t, 2) for t in range(8)}
        self.assertEqual(self.verdict(cell_rows(weak) + cold_check(weak)), "pass")

    def test_missing_answer_is_incomplete(self):
        rows = cell_rows()
        rows[7].update(status="error", correct=False)
        self.assertEqual(self.verdict(rows + cold_check()), "incomplete")
        self.assertEqual(self.verdict(cell_rows()[1:] + cold_check()), "incomplete")
        self.assertEqual(self.verdict([]), "incomplete")

    def test_error_then_ok_counts_once(self):
        rows = cell_rows()
        failed = dict(rows[7], status="error", correct=False)
        s = CD.summarize([failed] + rows + cold_check(), SPEC)
        self.assertEqual((s["verdict"], s["literal"]), ("pass", 100))

    def test_cold_check(self):
        s = CD.summarize(cell_rows() + cold_check({(3, 1)}), SPEC)
        self.assertEqual((s["verdict"], s["cold_changed"]), ("needs-cold", 1))
        self.assertEqual(self.verdict(cell_rows() + cold_check()[:9]), "incomplete")

    def test_an_interrupted_cold_run_does_not_replace_the_check(self):
        first_texts = cell_rows(arm="cold", texts=range(4))
        self.assertEqual(self.verdict(cell_rows() + first_texts), "incomplete")

    def test_cold_check_schedule_is_balanced(self):
        facts = [CD.sampled_fact(SPEC, t) for t in range(20)]
        self.assertEqual(len({f.question for f in facts}), 20)
        for part, times in ((facts[:10], 2), (facts, 4)):
            self.assertEqual(sorted(f.depth for f in part), sorted(SPEC["depths"] * times))

    def test_full_cold_score_replaces_the_reused_one(self):
        nineteen = WRONG_20 - {(0, 0)}
        s = CD.summarize(cell_rows() + cell_rows(nineteen, "cold"), SPEC)
        self.assertEqual((s["verdict"], s["literal"]), ("pass", 81))
        rows = cell_rows() + cell_rows(WRONG_20 | {(19, 0)}, "cold")
        self.assertEqual(self.verdict(rows), "fail")

    def test_failing_cell_stays_failed(self):
        rows = cell_rows(WRONG_20 | {(19, 0)}) + cold_check()
        self.assertEqual(self.verdict(rows), "fail")

    def test_served_rows_need_no_cold_check(self):
        self.assertEqual(self.verdict(cell_rows(arm="served")), "pass")

    def test_indirect_never_blocks(self):
        everything = {(t, d) for t in range(20) for d in range(5)}
        s = CD.summarize(cell_rows() + cold_check() + cell_rows(everything, kind="indirect"), SPEC)
        self.assertEqual((s["verdict"], s["indirect"]), ("pass", {"correct": 0, "asked": 100}))

    def test_controls_are_reported_and_do_not_decide(self):
        short = [dict(r, condition="short", correct=False, confused=True) for r in cell_rows()]
        s = CD.summarize(cell_rows() + cold_check() + short, SPEC)
        self.assertEqual(s["verdict"], "pass")
        self.assertEqual(s["controls"]["short"]["literal"],
                         {"correct": 0, "confused": 100, "asked": 100})
        self.assertEqual(s["confused"], 0)

    def test_useful_context_needs_every_smaller_window(self):
        def useful(*verdicts):
            windows = [2048, 4096, 8192]
            return CD.useful_context({w: {"verdict": v} for w, v in zip(windows, verdicts)}, windows)
        self.assertEqual(useful("pass", "fail", "pass"), 2048)
        self.assertEqual(useful("pass", "pass", "pass"), 8192)
        self.assertIsNone(useful("fail", "pass", "pass"))
        self.assertEqual(useful("pass", "needs-cold", "pass"), 2048)
        self.assertEqual(useful("pass", "incomplete", "pass"), 2048)
        self.assertEqual(useful("pass"), 2048)

    def test_bootstrap_is_seeded_and_resamples_texts(self):
        mixed = [(5, 5)] * 10 + [(0, 5)] * 10
        low, high = CD.bootstrap_interval(mixed, 1)
        self.assertEqual((low, high), CD.bootstrap_interval(mixed, 1))
        self.assertGreater(high - low, 0.3)
        self.assertEqual(CD.bootstrap_interval([(5, 5)] * 20, 1), (1.0, 1.0))



class Stub:
    """llama-server and the console LAN API, counting one token per word."""

    def __init__(self):
        self.n_ctx, self.model = 2048, "lfm25-350m"
        self.requests, self.tokens = [], []
        self.answer = lambda prompt: "nothing"
        self.fail = 0  # answer this many questions with HTTP 500
        self.reuse, self.cold_reuse, self.extra_tokens = True, False, 0
        self.resident = None  # another model took the console: (id, n_ctx)
        self.cut = 0  # stop this many replies halfway
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, body, status=200):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                if outer.cut and self.path == "/completion":
                    outer.cut -= 1
                    data = data[:10]
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/props":
                    return self.send({"default_generation_settings": {"n_ctx": outer.n_ctx},
                                      "build_info": "stub"})
                if self.path == "/v1/models":
                    return self.send({"data": [{"id": outer.model, "n_ctx": outer.n_ctx}]})
                if self.path == "/api/ps":
                    name, n_ctx = outer.resident or (outer.model, outer.n_ctx)
                    return self.send({"models": [{"model": name, "context_length": n_ctx}]})
                self.send({"status": "ok"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    return self.send({"tokens": body["content"].split()})
                outer.requests.append(body)
                outer.tokens.append(self.headers.get("Authorization"))
                question = body.get("n_predict") != 0 and body.get("max_tokens") != EVAL.WARMUP_TOKENS
                if question and outer.fail:
                    outer.fail -= 1
                    return self.send({"error": "no"}, 500)
                if self.path == "/completion":
                    n = COUNT(body["prompt"]) + outer.extra_tokens
                    reuse = outer.reuse if body["cache_prompt"] else outer.cold_reuse
                    cached = n - 5 if reuse and question else 0
                    return self.send({"content": outer.answer(body["prompt"]), "stop_type": "eos",
                                      "tokens_predicted": 3,
                                      "timings": {"prompt_n": n - cached, "cache_n": cached}})
                prompt = CHATML["head"] + body["messages"][1]["content"] + CHATML["tail"]
                self.send({"choices": [{"finish_reason": "stop",
                                        "message": {"content": outer.answer(prompt)}}],
                           "usage": {"prompt_tokens": COUNT(prompt), "completion_tokens": 3,
                                     "prompt_tokens_details": {"cached_tokens": 9}}})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        root = Path(cls.shared.name)
        cls.corpus = root / "corpus.jsonl"
        cls.corpus.write_text("".join(json.dumps({"text": s}) + "\n" for s in sentences(2000)))
        cls.gguf = root / "m.gguf"
        cls.gguf.write_bytes(b"weights")
        cls.full = root / "long.jsonl"
        cls.build(cls.full)

    @classmethod
    def build(cls, out, **more):
        args = dict(model="lfm25-350m", thinking="off", n_ctx=2048, condition="long")
        EVAL.build_fixture(SPEC, cls.corpus, cls.gguf, count=COUNT, out=out, **{**args, **more})

    def setUp(self):
        self.stub = Stub()
        self.addCleanup(self.stub.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.out = self.dir / "rows.jsonl"

    def fixture(self, texts, source=None):
        lines = (source or self.full).read_text().splitlines(keepends=True)
        path = self.dir / "fixture.jsonl"
        path.write_text(lines[0] + "".join(lines[1 + t] for t in texts))
        return path

    def run_host(self, fixture, cold="check", gguf=None):
        EVAL.run_host(SPEC, fixture, gguf or self.gguf, self.stub.url, "test-host", self.out,
                      cold=cold, server_args=["-x"])
        return self.rows()

    def run_api(self, fixture):
        EVAL.run_api(SPEC, fixture, self.stub.url, "test-console", self.out)
        return self.rows()

    def rows(self):
        return [json.loads(line) for line in self.out.read_text().splitlines()]

    def test_run_primes_then_asks_in_order(self):
        rows = self.run_host(self.fixture([12]))
        prime, *asked = self.stub.requests
        self.assertEqual(prime["n_predict"], 0)
        self.assertNotIn("Question:", prime["prompt"])
        self.assertEqual(len(asked), 10)
        for fact, body, row in zip(CD.facts_for(SPEC, 12), asked, rows):
            self.assertTrue(body["prompt"].startswith(prime["prompt"]))
            self.assertIn(fact.question, body["prompt"])
            self.assertEqual((body["cache_prompt"], body["temperature"], body["n_predict"]),
                             (True, 0, 32))
            self.assertEqual((body["samplers"], body["repeat_penalty"], body["mirostat"]),
                             (["temperature"], 1.0, 0))
            self.assertEqual((row["fact_id"], row["arm"], row["status"]), (fact.id, "reused", "ok"))
            self.assertEqual(row["cached_tokens"], row["prompt_tokens"] - 5)
            self.assertEqual(row["hardware"], "test-host")

    def test_right_answers_score(self):
        codes = {f.question: f.expected for f in CD.facts_for(SPEC, 12)}
        self.stub.answer = lambda p: next((c for q, c in codes.items() if q in p), "")
        self.assertTrue(all(r["correct"] for r in self.run_host(self.fixture([12]))))

    def test_cold_check_covers_ten_texts_two_per_depth(self):
        cold = [r for r in self.run_host(self.fixture(range(20))) if r["arm"] == "cold"]
        self.assertEqual([r["text"] for r in cold], list(range(10)))
        self.assertEqual(sorted(r["depth"] for r in cold), sorted(SPEC["depths"] * 2))
        self.assertEqual({r["kind"] for r in cold}, {"literal"})
        self.assertEqual({r["cached_tokens"] for r in cold}, {0})

    def test_cold_all_adds_every_literal_question(self):
        fixture = self.fixture([0, 12])
        self.run_host(fixture)
        rows = self.run_host(fixture, cold="all")
        self.assertEqual(len([r for r in rows if r["arm"] == "cold"]), 10)
        self.assertEqual(len([r for r in rows if r["arm"] == "reused"]), 20)

    def test_reused_question_without_reuse_is_an_error_row(self):
        self.stub.reuse = False
        rows = self.run_host(self.fixture([12]))
        self.assertEqual({(r["arm"], r["status"]) for r in rows}, {("reused", "error")})

    def test_cold_question_with_reuse_is_an_error_row(self):
        self.stub.cold_reuse = True
        cold = [r for r in self.run_host(self.fixture([0])) if r["arm"] == "cold"]
        self.assertEqual([(r["status"], r["attempt"]) for r in cold],
                         [("error", 1), ("error", 2), ("error", 3)])

    def test_failure_is_retried_twice_then_recorded(self):
        self.stub.fail = 3
        rows = self.run_host(self.fixture([12]))
        self.assertEqual([(r["status"], r["attempt"]) for r in rows[:4]],
                         [("error", 1), ("error", 2), ("error", 3), ("ok", 1)])
        self.assertEqual(len({r["fact_id"] for r in rows[:3]}), 1)

    def test_failure_then_success_keeps_both_attempts(self):
        self.stub.fail = 1
        rows = self.run_host(self.fixture([12]))
        self.assertEqual([(r["status"], r["attempt"]) for r in rows[:2]], [("error", 1), ("ok", 2)])
        self.assertEqual(len(rows), 11)

    def test_a_reply_cut_by_the_connection_is_retried(self):
        self.stub.cut = 1
        rows = self.run_host(self.fixture([12]))
        self.assertEqual([(r["status"], r["attempt"]) for r in rows[:2]], [("error", 1), ("ok", 2)])

    def test_an_answer_that_is_not_text_is_retried(self):
        answers = iter([123456])
        # The warm-up asks nothing, so it must not use up the bad answer.
        self.stub.answer = lambda p: next(answers, "nothing") if "Question:" in p else "Hi."
        rows = self.run_api(self.fixture([12]))
        self.assertEqual([(r["status"], r["attempt"]) for r in rows[:2]], [("error", 1), ("ok", 2)])

    def test_sigterm_stops_the_server_too(self):
        pid_file = self.dir / "pid"
        server = self.dir / "server"
        server.write_text(f"#!/bin/sh\necho $$ > {pid_file}.tmp\nmv {pid_file}.tmp {pid_file}\n"
                          "exec sleep 60\n")
        server.chmod(0o755)
        run = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts/eval-context-depth.py"), "run", "--fixture",
             str(self.full), "--gguf", str(self.gguf), "--server", str(server), "--hardware",
             "test-host", "--out", str(self.out)])
        self.addCleanup(run.wait)
        self.addCleanup(run.kill)
        deadline = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        pid = int(pid_file.read_text())
        run.send_signal(signal.SIGTERM)
        self.assertEqual(run.wait(timeout=30), 143)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        self.fail("the server outlived the run")

    def test_a_dead_server_stops_the_run(self):
        self.stub.close()
        self.addCleanup(setattr, self.stub, "close", lambda: None)
        with self.assertRaises(CD.EvalError):
            self.run_host(self.fixture([12]))

    def test_smaller_effective_window_stops_the_run(self):
        self.stub.n_ctx = 1024
        with self.assertRaisesRegex(CD.EvalError, "1024"):
            self.run_host(self.fixture([12]))
        self.assertEqual(self.stub.requests, [])

    def test_prompt_token_mismatch_stops_the_run(self):
        self.stub.extra_tokens = 1
        with self.assertRaisesRegex(CD.EvalError, "tokens"):
            self.run_host(self.fixture([12]))

    def test_resume_skips_done_rows_and_drops_a_partial_line(self):
        fixture = self.fixture([12])
        lines = [json.dumps(r) + "\n" for r in self.run_host(fixture)]
        self.out.write_text("".join(lines[:4]) + lines[4][:30])
        self.stub.requests.clear()
        rows = self.run_host(fixture)
        self.assertEqual(len(self.stub.requests), 1 + 6)
        self.assertEqual([r["fact_id"] for r in rows], [f.id for f in CD.facts_for(SPEC, 12)])

    def test_resume_refuses_another_fixture_or_model(self):
        self.run_host(self.fixture([12]))
        with self.assertRaises(CD.EvalError):
            self.run_host(self.fixture([13]))
        other = self.dir / "other.gguf"
        other.write_bytes(b"others")
        with self.assertRaises(CD.EvalError):
            self.run_host(self.fixture([12]), gguf=other)

    def test_api_run_sends_literal_only_without_priming(self):
        rows = self.run_api(self.fixture([12]))
        warmup, *asked = self.stub.requests
        self.assertEqual(warmup["max_tokens"], EVAL.WARMUP_TOKENS)
        self.assertEqual(len(asked), 5)
        self.assertEqual([m["role"] for m in asked[0]["messages"]], ["system", "user"])
        self.assertEqual((asked[0]["temperature"], asked[0]["max_tokens"]), (0, 32))
        self.assertEqual({(r["arm"], r["kind"], r["cached_tokens"]) for r in rows},
                         {("served", "literal", 9)})

    def test_api_window_must_match(self):
        self.stub.n_ctx = 4096
        with self.assertRaisesRegex(CD.EvalError, "4096"):
            self.run_api(self.fixture([12]))

    def test_api_run_needs_the_model_resident(self):
        # /v1/models would still report the catalogue window of a model that is not loaded.
        self.stub.resident = ("lfm3-1.7b", 2048)
        with self.assertRaisesRegex(CD.EvalError, "lfm3-1.7b"):
            self.run_api(self.fixture([12]))

    def test_api_token_is_sent_and_never_written(self):
        printed = io.StringIO()
        with mock.patch.dict(os.environ, {"XLLAMA_API_TOKEN": "s3cret"}), \
                contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            self.run_api(self.fixture([12]))
        self.assertEqual(set(self.stub.tokens), {"Bearer s3cret"})
        self.assertNotIn("s3cret", self.out.read_text() + printed.getvalue())

    def test_unclosed_reasoning_scores_wrong(self):
        source = self.dir / "think.jsonl"
        self.build(source, model="lfm3-1.7b", thinking="on", n_ctx=4096)
        self.stub.n_ctx = 4096
        codes = {f.question: f.expected for f in CD.facts_for(SPEC, 12)}
        find = lambda p: next((c for q, c in codes.items() if q in p), "")  # noqa: E731
        self.stub.answer = lambda p: "the answer is " + find(p)
        rows = self.run_host(self.fixture([12], source))
        self.assertFalse(any(r["correct"] for r in rows))
        self.out.unlink()
        self.stub.answer = lambda p: "hm</think>" + find(p)
        self.assertTrue(all(r["correct"] for r in self.run_host(self.fixture([12], source))))

    def test_build_controls(self):
        for condition, documents, questions in (("short", 20, 10), ("absent", 200, 1),
                                                ("single", 20, 1)):
            out = self.dir / f"{condition}.jsonl"
            self.build(out, condition=condition)
            _, docs = EVAL.load_fixture(SPEC, out)
            self.assertEqual({len(d["questions"]) for d in docs}, {questions}, condition)
            self.assertEqual(len(docs), documents)
            for doc in docs:
                facts = {f.id: f for f in CD.facts_for(SPEC, doc["text"])}
                if condition == "single":
                    q = facts[doc["questions"][0]["id"]]
                    self.assertEqual(q, CD.sampled_fact(SPEC, doc["text"]))
                    self.assertEqual(doc["questions"][0]["others"], [])
                    self.assertIn(q.sentence, doc["document"])
                    self.assertEqual(sum(f.sentence in doc["document"] for f in facts.values()), 1)
                elif condition == "absent":
                    q = facts[doc["questions"][0]["id"]]
                    self.assertNotIn(q.sentence, doc["document"])
                    self.assertIn(q.neutral, doc["document"])
                    self.assertEqual(sum(f.sentence in doc["document"] for f in facts.values()), 9)
                if condition != "single":
                    self.assertLessEqual(doc["questions"][0]["prompt_tokens"], SPEC["short_tokens"])

    def report(self, *paths):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = EVAL.main(["report", *map(str, paths)])
        return code, out.getvalue()

    def test_report(self):
        by_text = {}
        for t in range(20):
            for f in CD.facts_for(SPEC, t):
                by_text[f.sentence, f.question] = f.expected
        self.stub.answer = lambda p: next(
            (c for (s, q), c in by_text.items() if s in p and q in p), "")
        self.run_host(self.full)
        code, text = self.report(self.out)
        self.assertEqual(code, 0)
        self.assertRegex(text, r"\| 2048 .*\| 100/100 .*\| pass ")
        self.assertIn("Useful context: 2048", text)

    def test_report_leaves_out_a_partial_last_line(self):
        self.run_host(self.fixture([12]))
        _, want = self.report(self.out)
        whole = self.out.read_bytes()
        self.out.write_bytes(whole + whole[:30])
        self.assertEqual(self.report(self.out), (0, want))
        self.assertEqual(self.out.read_bytes(), whole + whole[:30])
        self.out.write_bytes(whole[:30] + b"\n" + whole)
        with self.assertRaises(json.JSONDecodeError):
            self.report(self.out)

    def test_build_refuses_a_file_the_catalogue_does_not_pin(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = EVAL.main(["build", "--model", "lfm25-350m", "--gguf", str(self.gguf), "--server",
                              "/nonexistent", "--n-ctx", "2048", "--out", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn("catalogue", err.getvalue())

    def test_report_refuses_two_model_files(self):
        self.run_host(self.fixture([12]))
        first = self.dir / "first.jsonl"
        rows = [dict(r, n_ctx=4096, gguf_sha256="0" * 64, fixture_sha256="1" * 64)
                for r in self.rows()]
        first.write_text("".join(json.dumps(r) + "\n" for r in rows))
        code, text = self.report(first, self.out)
        self.assertEqual(code, 2)
        self.assertIn("model file", text)

    def test_report_refuses_mixed_fixtures(self):
        self.run_host(self.fixture([12]))
        first = self.dir / "first.jsonl"
        self.out.rename(first)
        self.run_host(self.fixture([13]))
        code, text = self.report(first, self.out)
        self.assertEqual(code, 2)
        self.assertIn("fixture", text)


if __name__ == "__main__":
    unittest.main()
