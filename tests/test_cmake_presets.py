#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""CMakePresets.json: a build preset never asks for unbounded parallelism.

`"jobs": 0` in a build preset makes `cmake --build --preset` run
`make -f Makefile -j`, with no limit (seen with CMake 3.22 and 3.31). The
minimum-CMake CI step builds through a preset, and on the llama.cpp v0.8.0
tree the unbounded compile ran the 16 GB runner out of memory (#741).
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(COHERENCE)


def run(presets: dict):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "CMakePresets.json").write_text(json.dumps(presets), encoding="utf-8")
        errors: list[str] = []
        goods: list[str] = []
        COHERENCE.check_build_preset_jobs(errors.append, goods.append, root=root)
        return errors, goods


class BuildPresetJobsTest(unittest.TestCase):
    def test_the_repository_presets_are_bounded(self):
        errors: list[str] = []
        COHERENCE.check_build_preset_jobs(errors.append, lambda _: None)
        self.assertEqual(errors, [])

    def test_zero_jobs_is_refused(self):
        errors, _ = run({"buildPresets": [{"name": "a", "configurePreset": "a", "jobs": 0}]})
        self.assertEqual(len(errors), 1)
        self.assertIn("a", errors[0])
        self.assertIn("unbounded", errors[0])

    def test_no_jobs_and_a_positive_count_pass(self):
        errors, goods = run({"buildPresets": [{"name": "a", "configurePreset": "a"},
                                              {"name": "b", "configurePreset": "b", "jobs": 4}]})
        self.assertEqual(errors, [])
        self.assertEqual(len(goods), 1)


if __name__ == "__main__":
    unittest.main()
