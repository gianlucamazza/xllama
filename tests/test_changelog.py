#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/changelog.py: unreleased entries live in changelog.d/, one file per change."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("changelog", ROOT / "scripts/changelog.py")
changelog = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(changelog)

HEAD = "# Changelog\n\nIntro.\n\n---\n\n"
UNRELEASED = "## [Unreleased]\n\n" + changelog.UNRELEASED_NOTE + "\n\n"
OLD = "## [1.2.0]\n\n- **An old entry.** Text.\n"


class ChangelogTests(unittest.TestCase):
    def tree(self, text, fragments):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "CHANGELOG.md").write_text(text)
        (root / "changelog.d").mkdir()
        for name, body in fragments.items():
            (root / "changelog.d" / name).write_text(body)
        return root

    def test_the_repository_passes(self):
        self.assertEqual(changelog.check(ROOT), [])

    def test_an_entry_written_under_unreleased_is_refused_with_the_way_out(self):
        root = self.tree(HEAD + "## [Unreleased]\n\n- **Direct.** Text.\n\n" + OLD, {})
        errors = changelog.check(root)
        self.assertEqual(len(errors), 1)
        self.assertIn("changelog.d/", errors[0])
        self.assertIn("Direct", errors[0])

    def test_fragment_rules(self):
        good = {"a.md": "- **One.** Text.\n", "b.md": "- **Two.** Text\n  wrapped.\n- **Three.** T.\n"}
        self.assertEqual(changelog.check(self.tree(HEAD + UNRELEASED + OLD, good)), [])
        for name, body, word in (("empty.md", "\n", "empty"),
                                 ("prose.md", "Just a paragraph.\n", "list entry"),
                                 ("head.md", "## A heading\n\n- **X.** T.\n", "list entry"),
                                 ("notes.txt", "- **X.** T.\n", ".md")):
            with self.subTest(name=name):
                errors = changelog.check(self.tree(HEAD + UNRELEASED + OLD, {name: body}))
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(word, errors[0])

    def test_a_missing_unreleased_section_is_an_error(self):
        self.assertTrue(changelog.check(self.tree(HEAD + OLD, {})))

    def test_release_moves_the_fragments_into_a_version_section(self):
        root = self.tree(HEAD + UNRELEASED + OLD,
                         {"b-second.md": "- **Two.** T.\n", "a-first.md": "- **One.** T.\n"})
        changelog.release(root, "1.3.0", notes="docs/releases/v1.3.0.md")
        text = (root / "CHANGELOG.md").read_text()
        self.assertEqual(text, HEAD + UNRELEASED +
                         "## [1.3.0]\n\nUser-facing notes: [docs/releases/v1.3.0.md](docs/releases/v1.3.0.md).\n\n"
                         "- **One.** T.\n- **Two.** T.\n\n" + OLD)
        self.assertEqual(list((root / "changelog.d").iterdir()), [])
        self.assertEqual(changelog.check(root), [])

    def test_release_refuses_an_existing_version_and_an_empty_set(self):
        root = self.tree(HEAD + UNRELEASED + OLD, {"a.md": "- **One.** T.\n"})
        with self.assertRaises(SystemExit):
            changelog.release(root, "1.2.0")
        with self.assertRaises(SystemExit):
            changelog.release(self.tree(HEAD + UNRELEASED + OLD, {}), "1.3.0")

    def test_unreleased_text_is_the_fragments_in_name_order(self):
        root = self.tree(HEAD + UNRELEASED + OLD, {"b.md": "- **Two.** T.\n", "a.md": "- **One.** T.\n"})
        self.assertEqual(changelog.unreleased(root), "- **One.** T.\n- **Two.** T.\n")


if __name__ == "__main__":
    unittest.main()
