#!/usr/bin/env python3
"""Tests for scripts/generate-readme-charts.py (needs matplotlib)."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("readme_charts", ROOT / "scripts/generate-readme-charts.py")
CHARTS = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CHARTS)


class FakeGen:
    """Stands in for generate-benchmark-summary.py: resolve_rows returns fixed rows."""

    def __init__(self, rows):
        self.rows = rows

    def resolve_rows(self, policy, catalogue):
        return self.rows


def row(source, hosts, catalogue=True):
    return {
        "source": source,
        "hosts": hosts,
        "catalogue_entry": {"id": "m"} if catalogue else None,
    }


class HeldRowsTest(unittest.TestCase):
    def test_is_held_matches_series_x_spellings(self):
        for text in ("series-x-2026-11-13.csv", "Xbox-Series-X", "seriesx", "series_x"):
            self.assertTrue(CHARTS.is_held(text), text)
        for text in ("xbox-series-s", "xbox-series-s-declared", "2026-11-30-v1120-remeasure/x.csv"):
            self.assertFalse(CHARTS.is_held(text), text)

    def test_summary_rows_refuses_series_x_rows(self):
        rows = [
            row("2026-11-30-run/a.csv", {"xbox-series-s"}),
            row("series-x-2026-11-13.csv", {"xbox-series-s"}),
            row("2026-11-16-run/b.csv", {"xbox-series-x"}),
            row("2026-11-30-run/c.csv", {"xbox-series-s"}, catalogue=False),
        ]
        kept, held, _ = CHARTS.summary_rows(FakeGen(rows), ROOT)
        self.assertEqual([r["source"] for r in kept], ["2026-11-30-run/a.csv"])
        self.assertEqual(
            sorted(r["source"] for r in held), ["2026-11-16-run/b.csv", "series-x-2026-11-13.csv"]
        )

    def test_context_sweeps_refuse_series_x_campaigns(self):
        notes = "# sweep\n\n{console} (`{tag}`, operator-declared), package **1.0.0.1000**.\n"
        cells = (
            "cell,model,n_ctx,target_tokens,load_status,prompt_status,prompt_tokens,"
            "first_content_ms,done_ms,max_private_ws_mb,detail\n"
            "m-2048-1500,m,2048,1500,200,200,1500,,100,500,\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for camp, console, tag in (
                ("2026-01-01-s", "Series S", "xbox-series-s"),
                ("2026-01-02-x", "Series S", "xbox-series-x"),
                ("2026-01-03-series-x-sweep", "Series S", "xbox-series-s"),
            ):
                d = repo / "bench/results" / camp
                d.mkdir(parents=True)
                (d / "README.md").write_text(notes.format(console=console, tag=tag), encoding="utf-8")
                (d / "cells.csv").write_text(cells, encoding="utf-8")
            got = CHARTS.context_sweeps(repo, ["2026-01-01-s", "2026-01-02-x", "2026-01-03-series-x-sweep"])
        self.assertEqual([c["campaign"] for c in got], ["2026-01-01-s"])
        self.assertEqual(got[0]["build"], "1.0.0.1000")

    def test_context_sweep_without_build_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            d = repo / "bench/results/2026-01-01-s"
            d.mkdir(parents=True)
            (d / "README.md").write_text("# no build stated\n", encoding="utf-8")
            (d / "cells.csv").write_text("cell\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                CHARTS.context_sweeps(repo, ["2026-01-01-s"])


class OutputTest(unittest.TestCase):
    def test_render_is_deterministic(self):
        first = CHARTS.render(ROOT, None)
        second = CHARTS.render(ROOT, None)
        self.assertEqual(set(first), set(CHARTS.SVG_OUTPUTS) | {"README.md", "docs/benchmarks.md"})
        self.assertEqual(first, second)
        for rel in CHARTS.SVG_OUTPUTS:
            self.assertNotIn("<dc:date>", first[rel], rel)
            self.assertNotIn("Series X", first[rel], rel)
            self.assertNotIn("series-x", first[rel].lower(), rel)

    def test_policy_lists_no_series_x_sweep(self):
        policy = json.loads((ROOT / "bench/benchmark-summary.json").read_text(encoding="utf-8"))
        for camp in policy["readme"]["context_sweeps"]:
            self.assertFalse(CHARTS.is_held(camp), camp)

    def test_readme_shows_the_policy_models_and_benchmarks_all(self):
        policy = json.loads((ROOT / "bench/benchmark-summary.json").read_text(encoding="utf-8"))["readme"]
        out = CHARTS.render(ROOT, None)
        rows = lambda text, marker: [
            line for line in text.split(f"BEGIN GENERATED {marker}")[1].split("END GENERATED")[0].splitlines()
            if line.startswith("| ") and "`" in line
        ]
        readme = rows(out["README.md"], "README MATRIX")
        self.assertEqual(len(readme), len(policy["models"]))
        for name in policy["models"]:
            self.assertEqual(sum(f"`{name}`" in line for line in readme), 1, name)
        self.assertGreater(len(rows(out["docs/benchmarks.md"], "FULL MODEL MATRIX")), len(readme))

    def test_splice_needs_exactly_one_block(self):
        with self.assertRaises(SystemExit):
            CHARTS.splice("no markers", "README MATRIX", "x", "README.md")
        text = "a\n<!-- BEGIN GENERATED README MATRIX -->\nold\n<!-- END GENERATED README MATRIX -->\nb\n"
        block = "<!-- BEGIN GENERATED README MATRIX -->\nnew\n<!-- END GENERATED README MATRIX -->\n"
        self.assertEqual(
            CHARTS.splice(text, "README MATRIX", block, "README.md"),
            "a\n<!-- BEGIN GENERATED README MATRIX -->\nnew\n<!-- END GENERATED README MATRIX -->\nb\n",
        )


if __name__ == "__main__":
    unittest.main()


class SameOutputTest(unittest.TestCase):
    SVG = '<path d="M 82.8 297.998438 \nL 82.8 20.798437 \n" style="stroke-width: 0.8"/>'

    def test_a_float_tie_in_the_sixth_decimal_is_the_same_svg(self):
        # The #1258 case: one layout wrote ...437, another ...438.
        other = self.SVG.replace("20.798437", "20.798438")
        self.assertTrue(CHARTS.same_output("docs/media/x.svg", self.SVG, other))

    def test_a_real_change_is_not(self):
        self.assertFalse(CHARTS.same_output("docs/media/x.svg", self.SVG, self.SVG.replace("20.798437", "20.8")))
        self.assertFalse(CHARTS.same_output("docs/media/x.svg", self.SVG, self.SVG.replace("0.8", "1.8")))
        self.assertFalse(CHARTS.same_output("docs/media/x.svg", self.SVG, self.SVG.replace("stroke", "fill")))
        self.assertFalse(CHARTS.same_output("docs/media/x.svg", self.SVG, self.SVG + "<g/>"))

    def test_markdown_must_match_exactly(self):
        self.assertFalse(CHARTS.same_output("README.md", "| 20.798437 |", "| 20.798438 |"))
