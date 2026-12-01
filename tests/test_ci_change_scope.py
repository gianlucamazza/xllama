"""The CI fast path runs a reduced job only for documentation-only changes."""

import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ci_change_scope", ROOT / "scripts/ci-change-scope.py")
scope = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scope)


class DocsOnlyTests(unittest.TestCase):
    def test_documentation_and_evidence_qualify(self):
        self.assertTrue(scope.docs_only([
            "README.md", "CHANGELOG.md", "docs/api-endpoint.md", "docs/screenshots/x.png",
            "bench/results/2026-11-27-v1110-remeasure/README.md",
            "bench/results/2026-11-27-v1110-remeasure/lfm25-350m.csv",
            "paper/README.md", "training/README.md",
        ]))

    def test_any_code_or_build_input_forces_a_full_run(self):
        for path in ("src/bridge/session.cpp", "include/xllama/session.h",
                     "scripts/validate-api.sh", ".github/workflows/build-linux.yml",
                     "CMakeLists.txt", "uwp/models/manifest.json", "uwp/README.md",
                     "LICENSES/onnxruntime-LICENSE", "llama.cpp", "patches/0001-x.patch",
                     "tests/test_session.cpp", "vendor/onnxruntime-patched/README.md"):
            with self.subTest(path=path):
                self.assertFalse(scope.docs_only(["docs/a.md", path]))

    def test_empty_change_set_is_not_docs_only(self):
        self.assertFalse(scope.docs_only([]))
        self.assertFalse(scope.docs_only([""]))

    def test_git_failure_falls_back_to_a_full_run(self):
        err = subprocess.CalledProcessError(128, ["git", "diff"])
        with mock.patch.object(scope.subprocess, "run", side_effect=err), \
             mock.patch("builtins.print") as printed:
            self.assertEqual(scope.main(["--base", "deadbeef"]), 0)
        printed.assert_any_call("docs_only=false")

    def test_a_file_renamed_into_docs_is_not_docs_only(self):
        # git diff reports a rename under its new path only; moving code into
        # docs/ must still count as a change to the code path.
        def git(*args):
            subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
                           check=True, capture_output=True)

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as repo:
            try:
                os.chdir(repo)
                git("init", "-q")
                os.makedirs("src/bridge")
                Path("src/bridge/x.cpp").write_text("int x = 1;\n" * 20)
                git("add", "-A")
                git("commit", "-q", "-m", "base")
                os.makedirs("docs")
                git("mv", "src/bridge/x.cpp", "docs/x.cpp")
                git("commit", "-q", "-m", "move")
                self.assertIn("src/bridge/x.cpp", scope.changed_paths("HEAD^1"))
                with mock.patch("builtins.print") as printed:
                    self.assertEqual(scope.main(["--base", "HEAD^1"]), 0)
                printed.assert_any_call("docs_only=false")
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
