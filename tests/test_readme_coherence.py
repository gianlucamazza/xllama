#!/usr/bin/env python3
"""Tests for the README checks in scripts/check-coherence.py."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(COHERENCE)

HEADER = "| Project | Pull request | What it does | Status |\n| --- | --- | --- | --- |\n"
ROWS = [
    "| onnxruntime-genai | [#1](https://github.com/microsoft/onnxruntime-genai/pull/1) | Fix | Merged |",
    "| onnxruntime | [#2](https://github.com/microsoft/onnxruntime/pull/2) | Fix | Open |",
]
REPORTED = "\n## Reported\n\n" + HEADER + "| onnxruntime | [#3](https://github.com/microsoft/onnxruntime/issues/3) | Bug | Closed |\n"


def run(check, root: Path, *args):
    errors: list[str] = []
    goods: list[str] = []
    check(*args, errors.append, goods.append, root=root)
    return errors, goods


class UpstreamTableTest(unittest.TestCase):
    def write(self, root: Path, readme_rows, owner_rows) -> None:
        (root / "docs").mkdir()
        (root / "README.md").write_text(
            "# x\n\n## Upstream contributions\n\nIntro.\n\n" + HEADER + "\n".join(readme_rows) + "\n\nAfter.\n",
            encoding="utf-8",
        )
        (root / "docs/upstream.md").write_text(
            "# Upstream\n\n" + HEADER + "\n".join(owner_rows) + "\n" + REPORTED,
            encoding="utf-8",
        )

    def test_identical_tables_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, ROWS, ROWS)
            errors, goods = run(COHERENCE.check_upstream_table, root)
            self.assertEqual(errors, [])
            self.assertIn("2 PRs", goods[0])

    def test_column_padding_is_ignored(self):
        padded = [r.replace(" | ", "   |   ") for r in ROWS]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, padded, ROWS)
            errors, _ = run(COHERENCE.check_upstream_table, root)
            self.assertEqual(errors, [])

    def test_status_drift_fails(self):
        drifted = [ROWS[0], ROWS[1].replace("Open", "Merged")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, drifted, ROWS)
            errors, _ = run(COHERENCE.check_upstream_table, root)
            self.assertEqual(len(errors), 1)
            self.assertIn("differs", errors[0])

    def test_row_of_another_project_is_compared(self):
        extra = "| llama.cpp | [#9](https://github.com/ggml-org/llama.cpp/pull/9) | Fix | Open |"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, ROWS, ROWS + [extra])
            errors, _ = run(COHERENCE.check_upstream_table, root)
            self.assertEqual(len(errors), 1)

    def test_missing_row_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, ROWS[:1], ROWS)
            errors, _ = run(COHERENCE.check_upstream_table, root)
            self.assertEqual(len(errors), 1)


class ReleaseNotesLinkTest(unittest.TestCase):
    def write(self, root: Path, readme: str, notes=("1.12.0",)) -> None:
        (root / "docs/releases").mkdir(parents=True)
        for v in notes:
            (root / f"docs/releases/v{v}.md").write_text("# notes\n", encoding="utf-8")
        (root / "README.md").write_text(readme, encoding="utf-8")

    def test_current_version_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, "[v1.12.0](docs/releases/v1.12.0.md)\n")
            errors, _ = run(COHERENCE.check_readme_release_notes, root, "1.12.0")
            self.assertEqual(errors, [])

    def test_stale_version_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, "[v1.12.0](docs/releases/v1.12.0.md)\n", notes=("1.12.0", "1.13.0"))
            errors, _ = run(COHERENCE.check_readme_release_notes, root, "1.13.0")
            self.assertEqual(len(errors), 1)
            self.assertIn("docs/releases/v1.13.0.md", errors[0])

    def test_missing_link_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, "no link\n")
            errors, _ = run(COHERENCE.check_readme_release_notes, root, "1.12.0")
            self.assertEqual(len(errors), 1)

    def test_path_in_inline_code_is_not_a_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, "See `docs/releases/v1.12.0.md`.\n")
            errors, _ = run(COHERENCE.check_readme_release_notes, root, "1.12.0")
            self.assertEqual(len(errors), 1)

    def test_missing_notes_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, "[v1.12.0](docs/releases/v1.12.0.md)\n", notes=())
            errors, _ = run(COHERENCE.check_readme_release_notes, root, "1.12.0")
            self.assertEqual(len(errors), 1)
            self.assertIn("does not exist", errors[0])


if __name__ == "__main__":
    unittest.main()
