#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""check-coherence.py: docs/sdk/ must restate the structs and functions the headers declare."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COHERENCE)

HEADER = """
namespace xllama {
struct Job {
    int steps = 1; // trailing comment
    std::vector<std::string> filter;
    struct Nested {
        int ignored = 0;
    };
    bool valid() const {
        int local = 0;
        return local == 0;
    }
};
class Engine {
  public:
    virtual int run(const Job& job,
                    std::string* err = nullptr) = 0;
    virtual ~Engine() = default;

  private:
    int hidden_ = 0;
};
int run_job(const Job& job);
}
"""


class SdkReferenceTest(unittest.TestCase):
    def run_check(self, doc):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "include/xllama").mkdir(parents=True)
            (root / "docs/sdk").mkdir(parents=True)
            (root / "include/xllama/job.h").write_text(HEADER, encoding="utf-8")
            (root / "docs/sdk/job.md").write_text(doc, encoding="utf-8")
            errors, oks = [], []
            COHERENCE.check_sdk_reference(errors.append, oks.append, root)
            return errors, oks

    def test_matching_reference_passes(self):
        errors, oks = self.run_check(
            "```cpp\nstruct Job {\n    int steps = 1;\n    std::vector<std::string> filter;\n};\n"
            "class Engine {\n    virtual int run(const Job& job, std::string* err = nullptr) = 0;\n};\n"
            "int run_job(const Job& job);\n```\n")
        self.assertEqual(errors, [])
        self.assertIn("3 structs and functions", oks[0])

    def test_member_missing_from_the_doc_is_reported(self):
        errors, _ = self.run_check("```cpp\nstruct Job {\n    int steps = 1;\n};\n```\n")
        self.assertEqual(len(errors), 1)
        self.assertIn("Job members differ", errors[0])
        self.assertIn("'filter'", errors[0])

    def test_member_the_header_lost_is_reported(self):
        errors, _ = self.run_check(
            "```cpp\nstruct Job {\n    int steps = 1;\n    std::vector<std::string> filter;\n"
            "    int epochs = 1;\n};\n```\n")
        self.assertEqual(len(errors), 1)
        self.assertIn("not in the header ['epochs']", errors[0])

    def test_virtual_function_missing_from_the_doc_is_reported(self):
        errors, _ = self.run_check("```cpp\nclass Engine {\n};\n```\n")
        self.assertEqual(len(errors), 1)
        self.assertIn("Engine virtual functions differ", errors[0])

    def test_unknown_function_and_struct_are_reported(self):
        errors, _ = self.run_check("```cpp\nstruct Gone {\n};\nint run_gone(int n);\n```\n")
        self.assertEqual(len(errors), 2)
        self.assertIn("struct Gone", errors[0])
        self.assertIn("run_gone()", errors[1])

    def test_example_main_is_not_a_declaration(self):
        errors, _ = self.run_check("```cpp\nint main() {\n    return run_job({});\n}\n```\n")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
