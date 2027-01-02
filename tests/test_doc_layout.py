#!/usr/bin/env python3
"""Tests for check-coherence.py: heading anchors and the bench/results layout."""

import importlib.util
import subprocess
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


class DocGraphTests(Tree):
    def check_tree(self, files, extra=None):
        self.write(files)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        self.write(extra or {})
        errors, oks = [], []
        paths = COHERENCE.check_links(errors.append, oks.append, self.root)
        COHERENCE.check_docs_reachable(paths, errors.append, oks.append, self.root)
        return errors, oks

    def test_scratch_readme_cannot_hide_a_tracked_page(self):
        errors, _ = self.check_tree({
            "docs/README.md": "[guide](guide/)",
            "docs/guide/a.markdown": "[index](../README.md)",
            "vendor/README.md": "[broken](missing.md)",
        }, {"docs/guide/README.md": "[broken](missing.md)"})
        self.assertEqual(errors, [])

    def test_untracked_page_cannot_make_an_orphan_reachable(self):
        errors, _ = self.check_tree({
            "docs/README.md": "[guide](guide/)",
            "docs/orphan.md": "# Alone",
        }, {"docs/guide/temp.md": "[hidden](../orphan.md)"})
        self.assertTrue(any("docs/orphan.md is not reachable" in e for e in errors))

    def test_link_in_code_is_not_navigation(self):
        errors, _ = self.check_tree({
            "docs/README.md": "`[example](alone.md)` [bad](missing.md)",
            "docs/alone.md": "# Alone",
        })
        self.assertTrue(any("broken links" in e and "missing.md" in e for e in errors))
        self.assertTrue(any("docs/alone.md is not reachable" in e for e in errors))

    def test_link_after_a_multi_backtick_span_is_navigation(self):
        errors, _ = self.check_tree({
            "docs/README.md": "Use `` ` `` [guide](guide.md) `command`. ``[code](alone.md)``",
            "docs/guide.md": "# Guide",
            "docs/alone.md": "# Alone",
        })
        self.assertEqual(len(errors), 1)
        self.assertIn("docs/alone.md is not reachable", errors[0])

    def test_empty_tree_does_not_report_link_success(self):
        errors, oks = self.check_tree({})
        self.assertTrue(any("no tracked Markdown" in e for e in errors))
        self.assertFalse(any("relative links OK" in msg for msg in oks))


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
    BASE = {
        "bench/results/2026-12-01-run.csv": "model\n",
        "bench/results/2026-12-02-campaign/README.md": "# Campaign\n",
        "bench/results/2026-12-02-campaign/runs.csv": "model\n",
        "bench/results/2026-12-03-h9-cpu.jsonl": "{}\n",
        "bench/results/2026-12-03-h9-gpu.jsonl": "{}\n",
        "bench/results/profiles/.gitkeep": "",
        "docs/benchmarks.md": "`2026-12-01-run`, [campaign](../bench/results/2026-12-02-campaign/README.md),\n"
                              "`results/2026-12-03-h9-{cpu,gpu}.jsonl`\n",
    }

    def run_check(self, files):
        errors, oks = [], []
        COHERENCE.check_evidence_layout(errors.append, oks.append, self.root, self.write(files))
        return errors, oks

    def test_documented_layout_passes(self):
        errors, oks = self.run_check(self.BASE)
        self.assertEqual(errors, [])
        self.assertIn("4 entries, 1 campaigns", oks[0])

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

    def test_committed_tree_has_no_exemption_list(self):
        self.assertFalse(hasattr(COHERENCE, "EVIDENCE_UNREFERENCED"))


if __name__ == "__main__":
    unittest.main()
