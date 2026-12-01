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


class PythonTestsRunInCiTest(unittest.TestCase):
    """Every tests/test_*.py is in tests/python-tests.txt, in a group a workflow
    runs, or registered with ctest; otherwise it never runs.

    Two modules existed for weeks without a CI step (found 1 December 2026).
    The list is one file with a module per line since #1023.
    """

    RUN = "run: python3 scripts/run-python-tests.py "

    def run_check(self, tests, groups, workflows, cmake=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            (root / ".github/workflows").mkdir(parents=True)
            for name in tests:
                (root / "tests" / name).write_text("", encoding="utf-8")
            if groups is not None:
                (root / "tests/python-tests.txt").write_text(groups, encoding="utf-8")
            if cmake is not None:
                (root / "tests/CMakeLists.txt").write_text(cmake, encoding="utf-8")
            for name, text in workflows.items():
                (root / ".github/workflows" / name).write_text(text, encoding="utf-8")
            errors: list[str] = []
            goods: list[str] = []
            COHERENCE.check_python_tests_in_ci(errors.append, goods.append, root=root)
            return errors, goods

    def test_the_repository_runs_every_python_test_module(self):
        errors: list[str] = []
        COHERENCE.check_python_tests_in_ci(errors.append, lambda _: None)
        self.assertEqual(errors, [])

    def test_all_listed_and_run_passes(self):
        errors, goods = self.run_check(
            ["test_a.py", "test_b.py"],
            "tests/test_a.py one\ntests/test_b.py one two\n",
            {"one.yml": "x\n", "two.yml": f"  {self.RUN}one\n  {self.RUN}two\n"})
        self.assertEqual(errors, [])
        self.assertEqual(len(goods), 1)

    def test_a_module_missing_from_the_list_is_an_error(self):
        errors, _ = self.run_check(
            ["test_a.py", "test_b.py"], "tests/test_a.py one\n", {"ci.yml": self.RUN + "one\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("tests/test_b.py", errors[0])

    def test_a_listed_module_that_does_not_exist_is_an_error(self):
        errors, _ = self.run_check(
            ["test_a.py"], "tests/test_a.py one\ntests/test_gone.py one\n",
            {"ci.yml": self.RUN + "one\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("tests/test_gone.py", errors[0])

    def test_a_group_no_workflow_runs_is_an_error(self):
        errors, _ = self.run_check(
            ["test_a.py"], "tests/test_a.py one orphan\n", {"ci.yml": self.RUN + "one\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("orphan", errors[0])

    def test_a_group_whose_name_only_contains_another_does_not_count(self):
        errors, _ = self.run_check(
            ["test_a.py"], "tests/test_a.py one\n", {"ci.yml": self.RUN + "one-more\n"})
        self.assertEqual(len(errors), 2)  # `one` is not run; `one-more` is not a group

    def test_a_workflow_that_names_an_unknown_group_is_an_error(self):
        errors, _ = self.run_check(
            ["test_a.py"], "tests/test_a.py one\n", {"ci.yml": f"{self.RUN}one\n{self.RUN}typo\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("typo", errors[0])

    def test_a_workflow_with_its_own_module_list_is_an_error(self):
        # A second list is what made every new module a merge conflict.
        errors, _ = self.run_check(
            ["test_a.py"], "tests/test_a.py one\n",
            {"ci.yml": self.RUN + "one\nrun: python3 -m unittest tests/test_a.py\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("ci.yml", errors[0])

    def test_a_malformed_list_is_an_error(self):
        errors, _ = self.run_check(
            ["test_a.py", "test_b.py"], "tests/test_b.py one\ntests/test_a.py one\n",
            {"ci.yml": self.RUN + "one\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("sorted", errors[0])

    def test_a_module_registered_with_ctest_counts(self):
        errors, _ = self.run_check(
            ["test_a.py"], "", {},
            cmake="COMMAND ${Python3_EXECUTABLE} -m unittest tests/test_a.py\n")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
