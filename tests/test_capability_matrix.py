#!/usr/bin/env python3
"""Tests for the uwp-constraints §15 capability matrix check in scripts/check-coherence.py."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(COHERENCE)

HEADER = "| Area | Capability | Nominal spec | Exposed by API | App / Game | Measured |\n| --- | --- | --- | --- | --- | --- |\n"
PEAKS = "#14d--hardware-peaks-roofline-denominators"
S_ROWS = [
    "| CPU | Cores | 8 cores ([src](other.md#source)) | NOT_MEASURED — `probe` | "
    "App: NOT_MEASURED — `probe` · Game: 6 ([run](../bench/results/run.csv)) | NOT_APPLICABLE — a count |",
    f"| Peaks | GPU read | NOT_APPLICABLE | NOT_APPLICABLE | "
    f"App: NOT_APPLICABLE · Game: NOT_APPLICABLE | `gpu_read_measured` in [§14d]({PEAKS}) |",
    "| Storage | Sequential read | 2.4 GB/s ([src](other.md#source)) | NOT_APPLICABLE | "
    "App: NOT_APPLICABLE · Game: NOT_APPLICABLE | NOT_MEASURED — [why](other.md) |",
]
BASE = "research/gpu-acceleration-baseline.md#platform-evidence-boundary"
X_ROWS = [
    f"| CPU | Cores | 8 cores ([spec]({BASE})) | NOT_MEASURED — `probe` | "
    "App: NOT_MEASURED — `probe` · Game: NOT_MEASURED — `probe` | NOT_APPLICABLE |",
    f"| Peaks | GPU read | NOT_APPLICABLE | NOT_APPLICABLE | "
    f"App: NOT_APPLICABLE · Game: NOT_APPLICABLE | NOT_MEASURED — null in [§14d]({PEAKS}) |",
    "| Storage | Sequential read | NOT_APPLICABLE | NOT_APPLICABLE | "
    "App: NOT_APPLICABLE · Game: NOT_APPLICABLE | NOT_MEASURED — `scripts/bench-diskbw.sh` |",
]


def doc(s_rows=S_ROWS, x_rows=X_ROWS):
    return (
        "# UWP\n\n### §14d — Hardware peaks (roofline denominators)\n\n"
        f"{COHERENCE.CAPABILITY_BEGIN}\n\n### §15a — Xbox Series S\n\n{HEADER}"
        + "\n".join(s_rows)
        + f"\n\n### §15b — Xbox Series X\n\n{HEADER}"
        + "\n".join(x_rows)
        + f"\n\n{COHERENCE.CAPABILITY_END}\n"
    )


def run_check(text):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "docs").mkdir()
        (root / "docs/other.md").write_text("# Other\n\n## Source\n", encoding="utf-8")
        (root / "docs/research/evidence").mkdir(parents=True)
        (root / "docs/research/evidence/receipt.json").write_text("{}", encoding="utf-8")
        (root / "docs/research/gpu-acceleration-baseline.md").write_text(
            "# Baseline\n\n## Platform evidence boundary\n", encoding="utf-8"
        )
        (root / "bench/results").mkdir(parents=True)
        (root / "bench/results/run.csv").write_text("x\n", encoding="utf-8")
        (root / "docs/uwp-constraints.md").write_text(text, encoding="utf-8")
        errors, oks = [], []
        COHERENCE.check_capability_matrix(errors.append, oks.append, root)
        return errors, oks


def replace_row(rows, index, old, new):
    rows = list(rows)
    assert old in rows[index], (old, rows[index])
    rows[index] = rows[index].replace(old, new)
    return rows


class CapabilityMatrix(unittest.TestCase):
    def assert_fails(self, text, needle):
        errors, oks = run_check(text)
        self.assertEqual(oks, [])
        self.assertTrue(any(needle in e for e in errors), errors)

    def test_repo_matrix_passes(self):
        errors, oks = [], []
        COHERENCE.check_capability_matrix(errors.append, oks.append)
        self.assertEqual(errors, [])
        self.assertEqual(len(oks), 1)

    def test_valid_fixture_passes_and_counts(self):
        errors, oks = run_check(doc())
        self.assertEqual(errors, [])
        self.assertIn("Xbox Series S 4 linked values", oks[0])

    def test_value_without_link_fails(self):
        rows = replace_row(S_ROWS, 0, "Game: 6 ([run](../bench/results/run.csv))", "Game: 6")
        self.assert_fails(doc(s_rows=rows), "must link")

    def test_not_measured_needs_its_probe(self):
        rows = replace_row(S_ROWS, 0, "NOT_MEASURED — `probe` |", "NOT_MEASURED |")
        self.assert_fails(doc(s_rows=rows), "would fill it")

    def test_raw_rate_outside_storage_fails(self):
        rows = replace_row(
            S_ROWS, 1, f"`gpu_read_measured` in [§14d]({PEAKS})", f"143 GB/s ([§14d]({PEAKS}))"
        )
        self.assert_fails(doc(s_rows=rows), "bench/hardware-peaks.json")

    def test_peaks_value_must_link_14d(self):
        rows = replace_row(S_ROWS, 1, f"[§14d]({PEAKS})", "[src](other.md)")
        self.assert_fails(doc(s_rows=rows), "must link §14d")

    def test_broken_anchor_and_missing_file_fail(self):
        rows = replace_row(S_ROWS, 0, "other.md#source", "other.md#nowhere")
        self.assert_fails(doc(s_rows=rows), "missing heading")
        rows = replace_row(S_ROWS, 0, "other.md#source", "gone.md")
        self.assert_fails(doc(s_rows=rows), "missing file")

    def test_outside_link_fails(self):
        rows = replace_row(S_ROWS, 0, "other.md#source", "https://example.com/spec")
        self.assert_fails(doc(s_rows=rows), "outside the repo")

    def test_app_game_cell_needs_both_halves(self):
        rows = replace_row(S_ROWS, 0, "App: NOT_MEASURED — `probe` · ", "")
        self.assert_fails(doc(s_rows=rows), "App: … · Game: …")

    def test_unmeasured_sku_holds_no_measurement(self):
        rows = replace_row(X_ROWS, 0, "Game: NOT_MEASURED — `probe`", "Game: 6 ([src](other.md))")
        self.assert_fails(doc(x_rows=rows), "no project receipt")

    def test_app_game_value_must_link_a_receipt(self):
        rows = replace_row(S_ROWS, 0, "([run](../bench/results/run.csv))", "([src](other.md))")
        self.assert_fails(doc(s_rows=rows), "must link its receipt")

    def test_unmeasured_sku_nominal_cannot_cite_run_evidence(self):
        # Bypass 1: a Nominal value pointing at an external operator's receipt.
        for target in ("../bench/results/run.csv", "research/evidence/receipt.json"):
            rows = replace_row(X_ROWS, 0, f"([spec]({BASE}))", f"([log]({target}))")
            self.assert_fails(doc(x_rows=rows), "must not link run evidence")

    def test_unmeasured_sku_nominal_cites_only_spec_sources(self):
        rows = replace_row(X_ROWS, 0, f"([spec]({BASE}))", "([src](other.md#source))")
        self.assert_fails(doc(x_rows=rows), "retail-spec sources")

    def test_unmeasured_sku_not_measured_carries_no_figure(self):
        # Bypass 2: an external value smuggled into the NOT_MEASURED text.
        for smuggled in (
            "NOT_MEASURED — an operator saw 6 cores; `probe`",
            "NOT_MEASURED — `exclusive_cpus=6`",
            "NOT_MEASURED — `5120`",
        ):
            rows = replace_row(X_ROWS, 0, "NOT_MEASURED — `probe` |", smuggled + " |")
            self.assert_fails(doc(x_rows=rows), "not a figure or log value")
        rows = replace_row(X_ROWS, 0, "NOT_MEASURED — `probe` |", "NOT_MEASURED — [6 cores](other.md) |")
        self.assert_fails(doc(x_rows=rows), "not a figure or log value")

    def test_unmeasured_sku_keeps_section_labels_and_commands(self):
        rows = replace_row(
            X_ROWS, 0, "NOT_MEASURED — `probe` |",
            f"NOT_MEASURED — `scripts/bench-d3d12-selftest.sh --capabilities` ([§14d]({PEAKS})) |",
        )
        errors, _ = run_check(doc(x_rows=rows))
        self.assertEqual(errors, [])

    def test_rate_units_are_case_insensitive_and_wide(self):
        for rate in ("143 GiB/s", "5 MB/s", "7 MiB/s", "12 Gbps", "3 Gb/s", "8 TFLOP/s",
                     "4 tflops", "16 TOPS", "2 gb/s", "9 Gbit/s"):
            self.assertTrue(COHERENCE.CAPABILITY_RAW_RATE.search(rate), rate)
            rows = replace_row(S_ROWS, 0, "8 cores", f"8 cores at {rate}")
            self.assert_fails(doc(s_rows=rows), "bench/hardware-peaks.json")
        for text in ("D3D12 queues", "16-bit ops", "cs_6_4", "2 MiB read"):
            self.assertIsNone(COHERENCE.CAPABILITY_RAW_RATE.search(text), text)

    def test_sku_tables_must_list_the_same_rows(self):
        self.assert_fails(doc(x_rows=X_ROWS[:2]), "rows differ")

    def test_missing_block_or_table_fails(self):
        self.assert_fails("# UWP\n", "no capability matrix block")
        text = doc().replace("### §15b — Xbox Series X", "### §15b — Other")
        self.assert_fails(text, "names no known SKU")

    def test_links_resolve_through_the_shared_anchor_helper(self):
        self.assertIs(COHERENCE.bench_roofline.heading_anchors.__module__, "bench_roofline")
        self.assertFalse(hasattr(COHERENCE, "github_heading_slugs"))
        slugs = COHERENCE.bench_roofline.heading_anchors(
            "## 7. GPU Memory Pool — Detail\n## [A](x.md)\n## A\n```\n## Fenced\n```\n"
        )
        self.assertEqual(slugs, {"7-gpu-memory-pool--detail", "a", "a-1"})

if __name__ == "__main__":
    unittest.main()
