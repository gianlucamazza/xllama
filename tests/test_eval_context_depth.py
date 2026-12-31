#!/usr/bin/env python3
"""Tests for the context-depth recall eval — texts, scoring, decision, runs (#816)."""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import context_depth as CD  # noqa: E402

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
    return [r for t in range(10) for r in cell_rows(wrong, "cold", texts=[t], depths=[t % 5])]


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
        s = CD.summarize(cell_rows() + cold_check({(3, 3)}), SPEC)
        self.assertEqual((s["verdict"], s["cold_changed"]), ("needs-cold", 1))
        self.assertEqual(self.verdict(cell_rows() + cold_check()[:9]), "incomplete")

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


if __name__ == "__main__":
    unittest.main()
