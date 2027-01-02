#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""check-coherence.py: Store column, editions Store list, and no README
default model."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_coherence", ROOT / "scripts/check-coherence.py"
)
COHERENCE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(COHERENCE)

MANIFEST = {
    "models": [
        {"name": "lfm25-230m", "store": True},
        {"name": "lfm25-350m", "store": True},
        {"name": "gemma3-270m"},
    ]
}

MATRIX = """# matrix
| Model | Catalogue | Store | Evidence |
| --- | --- | --- | --- |
| LFM2.5-230M | `lfm25-230m` | yes | x |
| LFM2.5-350M | `lfm25-350m` | yes | x |
| Gemma-3-270M | `gemma3-270m` | — | x |
"""

EDITIONS = """# editions
| Feature | Store edition | Developer Mode |
| --- | --- | --- |
| Catalogue | Entries with `"store": true` only: `lfm25-230m` and `lfm25-350m` | whole |
"""

README_OK = "# xllama\nLFM2.5-350M is recommended.\n"


def cat_from(manifest: dict) -> dict:
    return {e["name"]: e for e in manifest["models"]}


class Tree(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.errors: list[str] = []
        self.oks: list[str] = []

    def tearDown(self):
        self.tmp.cleanup()

    def write(
        self,
        *,
        manifest: dict | None = None,
        matrix: str | None = None,
        editions: str | None = None,
        readme: str | None = None,
    ) -> None:
        files = {
            "uwp/models/manifest.json": json.dumps(manifest or MANIFEST),
            "docs/model-matrix.md": MATRIX if matrix is None else matrix,
            "docs/editions.md": EDITIONS if editions is None else editions,
            "README.md": README_OK if readme is None else readme,
        }
        for rel, text in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def run_check(self):
        cat = cat_from(json.loads((self.root / "uwp/models/manifest.json").read_text()))
        COHERENCE.check_store_edition_facts(
            cat, self.errors.append, self.oks.append, self.root
        )


class StoreColumnTests(Tree):
    def test_aligned_tree_passes(self):
        self.write()
        self.run_check()
        self.assertEqual(self.errors, [])
        self.assertTrue(any("Store column matches" in m for m in self.oks), self.oks)
        self.assertTrue(any("Store catalogue matches" in m for m in self.oks), self.oks)
        self.assertTrue(any("does not call any model a default" in m for m in self.oks), self.oks)

    def test_extra_store_model_in_matrix_fails(self):
        self.write(matrix=MATRIX.replace("`gemma3-270m` | —", "`gemma3-270m` | yes"))
        self.run_check()
        self.assertTrue(
            any(
                "model-matrix.md Store column extra Store model(s): gemma3-270m" in m
                for m in self.errors
            ),
            self.errors,
        )

    def test_missing_store_model_in_matrix_fails(self):
        self.write(matrix=MATRIX.replace("`lfm25-230m` | yes", "`lfm25-230m` | —"))
        self.run_check()
        self.assertTrue(
            any(
                "model-matrix.md Store column missing Store model(s): lfm25-230m" in m
                for m in self.errors
            ),
            self.errors,
        )

    def test_malformed_catalogue_id_on_store_yes_row_fails(self):
        # Store yes with a backticked id that has no hyphen must not be
        # dropped: the valid Store rows still match the manifest, so the set
        # comparison would pass without a row error.
        self.write(matrix=MATRIX.replace("`gemma3-270m` | —", "`lfm25` | yes"))
        self.run_check()
        self.assertTrue(
            any(
                "Store yes row Gemma-3-270M" in m and "no catalogue id" in m and "`lfm25`" in m
                for m in self.errors
            ),
            self.errors,
        )


class EditionsStoreListTests(Tree):
    def test_extra_store_model_in_editions_fails(self):
        self.write(
            editions=EDITIONS.replace(
                "`lfm25-230m` and `lfm25-350m`",
                "`lfm25-230m`, `lfm25-350m` and `gemma3-270m`",
            )
        )
        self.run_check()
        self.assertTrue(
            any(
                "editions.md Store catalogue extra Store model(s): gemma3-270m" in m
                for m in self.errors
            ),
            self.errors,
        )

    def test_missing_store_model_in_editions_fails(self):
        self.write(editions=EDITIONS.replace("`lfm25-230m` and `lfm25-350m`", "`lfm25-350m`"))
        self.run_check()
        self.assertTrue(
            any(
                "editions.md Store catalogue missing Store model(s): lfm25-230m" in m
                for m in self.errors
            ),
            self.errors,
        )

    def test_unknown_id_in_editions_list_fails(self):
        self.write(
            editions=EDITIONS.replace(
                "`lfm25-230m` and `lfm25-350m`",
                "`lfm25-230m`, `lfm25-350m` and `lfm25-999m`",
            )
        )
        self.run_check()
        self.assertTrue(
            any(
                "editions.md Store catalogue extra Store model(s): lfm25-999m" in m
                for m in self.errors
            ),
            self.errors,
        )

    def test_kind_in_editions_explanation_is_not_a_store_model(self):
        self.write(
            editions=EDITIONS.replace(
                "`lfm25-230m` and `lfm25-350m`",
                '`lfm25-230m` and `lfm25-350m` ([`uwp/models/manifest.json`](x)). '
                "After load, kind `ort-genai`",
            )
        )
        self.run_check()
        self.assertEqual(self.errors, [])


class ReadmeDefaultModelTests(Tree):
    def test_default_model_in_readme_fails(self):
        self.write(readme="# xllama\nThe default model is LFM2.5-350M.\n")
        self.run_check()
        self.assertTrue(
            any('README.md says "default model"' in m for m in self.errors),
            self.errors,
        )


class CurrentTreeTests(unittest.TestCase):
    def test_current_tree_passes(self):
        errors: list[str] = []
        oks: list[str] = []
        manifest = json.loads((ROOT / "uwp/models/manifest.json").read_text(encoding="utf-8"))
        cat = {e["name"]: e for e in manifest["models"]}
        COHERENCE.check_store_edition_facts(cat, errors.append, oks.append, ROOT)
        self.assertEqual(errors, [])
        self.assertTrue(any("Store column matches" in m for m in oks), oks)
        self.assertTrue(any("Store catalogue matches" in m for m in oks), oks)
        self.assertTrue(any("does not call any model a default" in m for m in oks), oks)


class LicenceMatrix(unittest.TestCase):
    """Every catalogue id has a licence row; prose mentions do not count."""

    def run_check(self, doc: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "docs/store-edition.md").write_text(doc, encoding="utf-8")
            errors, oks = [], []
            COHERENCE.check_licence_matrix({"a-1": {}, "b-2": {}}, errors.append, oks.append, root)
            return errors, oks

    def test_rows_cover_the_catalogue(self):
        errors, oks = self.run_check("## Model licence matrix\n\n| `a-1` / `b-2` | MIT |\n\n## Next\n")
        self.assertEqual(errors, [])
        self.assertEqual(len(oks), 1)

    def test_an_id_without_a_row_fails(self):
        errors, _ = self.run_check(
            "## Model licence matrix\n\n| `a-1` | see `b-2` |\n\nb: `b-2`\n\n## Next\n\n| `b-2` | x |\n"
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("b-2", errors[0])

    def test_a_missing_matrix_fails(self):
        self.assertEqual(len(self.run_check("# nothing\n")[0]), 1)


if __name__ == "__main__":
    unittest.main()
