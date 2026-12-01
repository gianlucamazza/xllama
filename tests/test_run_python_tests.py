#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/run-python-tests.py: the group file is the one list of Python test
modules (#1023), and a group runs exactly the modules that name it."""

import importlib.util
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run-python-tests.py"

spec = importlib.util.spec_from_file_location("run_python_tests", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def parse(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "python-tests.txt"
        path.write_text(textwrap.dedent(text))
        return runner.load_groups(path)


class GroupFile(unittest.TestCase):
    def test_a_module_belongs_to_every_group_on_its_line(self):
        groups = parse(
            """\
            # comment

            tests/test_a.py  one two
            tests/test_b.py  two
            """
        )
        self.assertEqual(groups, {"one": ["tests/test_a.py"], "two": ["tests/test_a.py", "tests/test_b.py"]})

    def test_a_line_without_a_group_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line 1.*no group"):
            parse("tests/test_a.py\n")

    def test_a_module_listed_twice_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line 2.*listed twice"):
            parse("tests/test_a.py one\ntests/test_a.py two\n")

    def test_lines_out_of_order_are_refused(self):
        # Sorted lines put two pull requests' additions on different lines.
        with self.assertRaisesRegex(ValueError, "line 2.*sorted"):
            parse("tests/test_b.py one\ntests/test_a.py one\n")

    def test_a_path_that_is_not_a_test_module_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line 1.*tests/test_"):
            parse("scripts/thing.py one\n")


class Requirements(unittest.TestCase):
    def test_requires_lines_are_not_modules_and_name_the_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "python-tests.txt"
            path.write_text("@requires two numpy onnx\ntests/test_a.py one two\n")
            self.assertEqual(runner.load_groups(path), {"one": ["tests/test_a.py"], "two": ["tests/test_a.py"]})
            self.assertEqual(runner.load_requirements(path), {"two": ["numpy", "onnx"]})

    def test_a_requires_line_without_a_package_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "python-tests.txt"
            path.write_text("@requires two\n")
            with self.assertRaisesRegex(ValueError, "line 1"):
                runner.load_requirements(path)

    def test_the_real_file_marks_the_groups_ci_installs_packages_for(self):
        self.assertEqual(
            sorted(runner.load_requirements(ROOT / "tests" / "python-tests.txt")),
            ["numeric", "onnx-tools", "readme-charts"])


class CommandLine(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args], cwd=ROOT, capture_output=True, text=True
        )

    def test_list_prints_the_modules_of_a_group(self):
        r = self.run_script("--list", "ci-scope")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ["tests/test_ci_change_scope.py"])

    def test_an_unknown_group_fails_and_names_the_groups(self):
        r = self.run_script("--list", "no-such-group")
        self.assertEqual(r.returncode, 2)
        self.assertIn("no-such-group", r.stderr)
        self.assertIn("ci-scope", r.stderr)

    def test_no_group_is_an_error_not_an_empty_pass(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 2)

    def test_a_group_runs_its_modules(self):
        # Not this module's own group: that run would start this test again.
        own = "tests/" + Path(__file__).name
        self.assertNotIn(own, runner.load_groups(ROOT / "tests" / "python-tests.txt")["ci-scope"])
        r = self.run_script("ci-scope")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stderr, r"Ran \d+ tests")

    def test_the_real_file_lists_only_modules_that_exist(self):
        for group, modules in runner.load_groups(ROOT / "tests" / "python-tests.txt").items():
            for module in modules:
                self.assertTrue((ROOT / module).is_file(), f"{group}: {module}")


if __name__ == "__main__":
    unittest.main()
