#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""check-coherence.py: an evidence bundle must not borrow code from tests/ or scripts/."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COHERENCE)


class EvidenceSelfContainedTest(unittest.TestCase):
    def run_check(self, files):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in ("tests", "scripts", *COHERENCE.EVIDENCE_ROOTS):
                (root / relative).mkdir(parents=True)
            (root / "tests/queue_double.h").write_text("// double\n", encoding="utf-8")
            (root / "tests/extractor.py").write_text("def cut(): pass\n", encoding="utf-8")
            (root / "scripts/logit_tools.py").write_text("def compare(): pass\n", encoding="utf-8")
            for relative, text in files.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            errors, oks = [], []
            COHERENCE.check_evidence_self_contained(errors.append, oks.append, root)
            return errors, oks

    def test_borrowed_python_module_is_reported(self):
        bundle = "docs/research/evidence/2026-01-01-case/replay.py"
        errors, _ = self.run_check({bundle: "import json\nfrom extractor import cut\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn(f"{bundle}:2 imports extractor from tests/", errors[0])
        errors, _ = self.run_check({"bench/results/2026-01-01-x/run.py": "import logit_tools\n"})
        self.assertIn("imports logit_tools from scripts/", errors[0])

    def test_borrowed_header_is_reported(self):
        bundle = "docs/audit/2026-01-01/replay.cpp"
        errors, _ = self.run_check({bundle: "#include <vector>\n#include \"queue_double.h\"\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn(f"{bundle}:2 includes queue_double.h from tests/", errors[0])

    def test_a_copy_beside_the_evidence_satisfies_the_rule(self):
        directory = "docs/research/evidence/2026-01-01-case"
        errors, oks = self.run_check({
            f"{directory}/replay.py": "from extractor import cut\n",
            f"{directory}/extractor.py": "def cut(): pass\n",
            f"{directory}/replay.cpp": "#include \"queue_double.h\"\n",
            f"{directory}/queue_double.h": "// frozen\n",
        })
        self.assertEqual(errors, [])
        self.assertIn("4 files", oks[0])

    def test_repository_evidence_passes(self):
        errors, oks = [], []
        COHERENCE.check_evidence_self_contained(errors.append, oks.append, ROOT)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
