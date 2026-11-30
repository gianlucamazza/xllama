#!/usr/bin/env python3
"""Tests for check-coherence.py: heading anchors and the bench/results layout."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COHERENCE)


class Tree(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, files: dict[str, str]) -> list[str]:
        for rel, text in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return sorted(files)


class DocAnchorTests(Tree):
    def run_check(self, files):
        errors, oks = [], []
        COHERENCE.check_doc_anchors(errors.append, oks.append, self.root, self.write(files))
        return errors, oks

    def test_existing_headings_resolve(self):
        errors, oks = self.run_check({
            "docs/a.md": "[x](b.md#gpu-decode--known-hardware) [y](#local) [z](b.md#pinned)\n\n## Local\n",
            "docs/b.md": "## GPU decode — known hardware\n\n<a id=\"pinned\"></a>\n",
        })
        self.assertEqual(errors, [])
        self.assertIn("3 Markdown links", oks[0])

    def test_renamed_heading_is_reported(self):
        errors, _ = self.run_check({
            "docs/a.md": "[x](b.md#old-name)\n",
            "docs/b.md": "## New name\n",
        })
        self.assertEqual(errors, ["link to a heading that does not exist: docs/a.md: b.md#old-name"])

    def test_code_and_other_targets_are_not_links(self):
        errors, _ = self.run_check({
            "docs/a.md": "`[x](b.md#nope)` [w](https://example.com/#frag) [s](../src/x.cpp#L3)\n"
                         "```\n[x](b.md#nope)\n```\n",
            "docs/b.md": "# B\n",
            "src/x.cpp": "",
        })
        self.assertEqual(errors, [])


class EvidenceLayoutTests(Tree):
    def setUp(self):
        super().setUp()
        self.saved = (COHERENCE.EVIDENCE_WITHOUT_README, COHERENCE.EVIDENCE_UNREFERENCED)
        COHERENCE.EVIDENCE_WITHOUT_README = frozenset({"old-campaign"})
        COHERENCE.EVIDENCE_UNREFERENCED = frozenset({"old-orphan.csv"})

    def tearDown(self):
        COHERENCE.EVIDENCE_WITHOUT_README, COHERENCE.EVIDENCE_UNREFERENCED = self.saved
        super().tearDown()

    BASE = {
        "bench/results/2026-12-01-run.csv": "model\n",
        "bench/results/2026-12-02-campaign/README.md": "# Campaign\n",
        "bench/results/2026-12-02-campaign/runs.csv": "model\n",
        "bench/results/2026-12-03-h9-cpu.jsonl": "{}\n",
        "bench/results/2026-12-03-h9-gpu.jsonl": "{}\n",
        "bench/results/old-campaign/runs.csv": "model\n",
        "bench/results/old-orphan.csv": "model\n",
        "docs/benchmarks.md": "`2026-12-01-run`, [campaign](../bench/results/2026-12-02-campaign/README.md),\n"
                              "`results/2026-12-03-h9-{cpu,gpu}.jsonl`, `old-campaign/runs`\n",
    }

    def run_check(self, files):
        errors, oks = [], []
        COHERENCE.check_evidence_layout(errors.append, oks.append, self.root, self.write(files))
        return errors, oks

    def test_documented_layout_passes(self):
        errors, oks = self.run_check(self.BASE)
        self.assertEqual(errors, [])
        self.assertIn("6 entries, 2 campaigns", oks[0])

    def test_new_campaign_needs_a_readme(self):
        errors, _ = self.run_check({**self.BASE, "bench/results/2026-12-04-new/runs.csv": "m\n",
                                    "docs/x.md": "`2026-12-04-new`\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("2026-12-04-new has no README.md", errors[0])

    def test_new_entry_needs_a_reference_outside_itself(self):
        errors, _ = self.run_check({
            **self.BASE,
            "bench/results/2026-12-05-solo/README.md": "# 2026-12-05-solo\n",
            "bench/results/2026-12-05-solo/runs.csv": "m\n",
            "bench/results/2026-12-01-run-extra.csv": "m\n",
        })
        self.assertEqual(len(errors), 2)
        self.assertIn("2026-12-01-run-extra.csv is named by no doc", errors[0])
        self.assertIn("2026-12-05-solo is named by no doc", errors[1])

    def test_exemptions_only_shrink(self):
        files = {**self.BASE, "bench/results/old-campaign/README.md": "# Old\n",
                 "docs/y.md": "`old-orphan`\n"}
        errors, _ = self.run_check(files)
        self.assertEqual(len(errors), 2)
        self.assertTrue(all("no longer needs its legacy exemption" in e for e in errors))

    def test_committed_exemptions_name_real_entries(self):
        for name in COHERENCE.EVIDENCE_WITHOUT_README | COHERENCE.EVIDENCE_UNREFERENCED:
            self.assertFalse(name.startswith("2026-12"), name)


if __name__ == "__main__":
    unittest.main()
