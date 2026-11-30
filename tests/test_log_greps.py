#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""check-coherence.py: a script's console-log grep must match text the sources write."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COHERENCE)

SOURCE = """
log_output("[xllama] KV reuse failed, retrying with full prefill\\n");
snprintf(b, sizeof(b), "[xllama] prompt budget: %d tok exact, dropped %d old turn(s)\\n", n, d);
log_output("[autopilot] rate label=" + label + " appended preference sample\\n");
std::printf("SPEC_STATS n_drafted=%d n_accept=%d\\n", a, b);
"""


class LogGrepTest(unittest.TestCase):
    def run_check(self, script):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("src", "uwp", "include", "scripts"):
                (root / name).mkdir()
            (root / "uwp/page.cpp").write_text(SOURCE, encoding="utf-8")
            (root / "scripts/gate.sh").write_text(script, encoding="utf-8")
            errors, oks = [], []
            COHERENCE.check_log_greps(errors.append, oks.append, root)
            return errors, oks

    def test_literal_the_sources_write_passes(self):
        errors, oks = self.run_check("if grep -aq 'retrying with full prefill' \"$log\"; then\n")
        self.assertEqual(errors, [])
        self.assertIn("1 literals", oks[0])

    def test_reworded_log_line_is_reported_with_its_location(self):
        errors, _ = self.run_check("\nif grep -aq 'retrying with a full prefill' \"$log\"; then\n")
        self.assertEqual(len(errors), 1)
        self.assertIn("scripts/gate.sh:2", errors[0])
        self.assertIn("retrying with a full prefill", errors[0])

    def test_every_alternative_must_exist(self):
        dead = "context trimmed \\(estimate\\): dropped"
        errors, _ = self.run_check(
            f"grep -aqE '{dead}|prompt budget: .* dropped [1-9]' \"$log\"\n")
        self.assertEqual(len(errors), 1)
        self.assertIn("context trimmed (estimate): dropped", errors[0])
        errors, _ = self.run_check(
            "grep -aq 'retrying with full prefill\\|no such line anywhere' \"${LOG}\"\n")
        self.assertEqual(len(errors), 1)
        self.assertIn("no such line anywhere", errors[0])

    def test_regex_operators_are_not_part_of_the_literal(self):
        errors, oks = self.run_check(
            "grep -oP 'n_drafted\\s*=\\s*\\K[0-9]+' \"$log\"\n"
            "grep -aqE 'prompt budget: .* dropped [1-9]' \"$log\"\n")
        self.assertEqual(errors, [])
        self.assertIn("2 literals", oks[0])  # " dropped " is under eight characters

    def test_runtime_marker_and_other_files_are_skipped(self):
        errors, oks = self.run_check(
            "grep -aq 'rate label=like appended preference sample' \"$log\" # log-grep: runtime\n"
            "grep -q 'some text in a csv file' \"$csv\"\n")
        self.assertEqual(errors, [])
        self.assertIn("0 literals", oks[0])


if __name__ == "__main__":
    unittest.main()
