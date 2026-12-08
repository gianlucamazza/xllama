"""The CI fast path runs a reduced job only for documentation-only changes, and
the per-job path filters start a job only when its own inputs change."""

import importlib.util
import io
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


FILTERS = """
# comment
[one]
src/bridge/ggml_d3d12*
tests/windows/d3d12-bias/**

[two]
llama.cpp  # the submodule pointer
"""


class FilterTests(unittest.TestCase):
    def test_patterns_follow_github_path_globs(self):
        star = scope.pattern_regex("src/bridge/ggml_d3d12*")
        self.assertTrue(star.match("src/bridge/ggml_d3d12.cpp"))
        self.assertTrue(star.match("src/bridge/ggml_d3d12_queue.h"))
        self.assertFalse(star.match("src/bridge/ggml_d3d12/x.cpp"))
        self.assertFalse(star.match("xsrc/bridge/ggml_d3d12.cpp"))
        deep = scope.pattern_regex("tests/windows/d3d12-bias/**")
        self.assertTrue(deep.match("tests/windows/d3d12-bias/a/b.cpp"))
        exact = scope.pattern_regex("llama.cpp")
        self.assertTrue(exact.match("llama.cpp"))
        self.assertFalse(exact.match("llamaXcpp"))
        self.assertFalse(exact.match("llama.cpp/ggml/x.c"))

    def test_unsupported_operators_are_refused(self):
        for pat in ("a?b", "!docs/**", "src/[ab].c", "a+", ""):
            with self.subTest(pat=pat):
                with self.assertRaises(ValueError):
                    scope.pattern_regex(pat)

    def test_each_section_matches_only_its_own_paths(self):
        filters = scope.parse_filters(FILTERS)
        self.assertEqual(list(filters), ["one", "two"])
        self.assertEqual(scope.match_filters(filters, ["tests/windows/d3d12-bias/x.cpp"]),
                         {"one": True, "two": False})
        self.assertEqual(scope.match_filters(filters, ["llama.cpp", "docs/a.md"]),
                         {"one": False, "two": True})
        self.assertEqual(scope.match_filters(filters, []), {"one": False, "two": False})

    def test_malformed_filters_are_refused(self):
        for text in ("src/x\n[one]\nsrc/y", "[one]\n", "[one]\na\n[one]\nb", "[One]\na", ""):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    scope.parse_filters(text)

    def run_main(self, argv, stdin=FILTERS):
        with mock.patch("sys.stdin", io.StringIO(stdin)), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            rc = scope.main(argv)
        return rc, out.getvalue().splitlines()

    def test_a_manual_run_starts_every_job(self):
        self.assertEqual(self.run_main(["--filters", "-"]), (0, ["one=true", "two=true"]))

    def test_git_failure_starts_every_job(self):
        err = subprocess.CalledProcessError(128, ["git", "diff"])
        with mock.patch.object(scope.subprocess, "run", side_effect=err):
            self.assertEqual(self.run_main(["--filters", "-", "--base", "x"]),
                             (0, ["one=true", "two=true"]))

    def test_a_malformed_file_fails_the_job(self):
        rc, out = self.run_main(["--filters", "-"], stdin="[one]\n")
        self.assertEqual((rc, out), (2, []))


class D3d12WarpWorkflowTests(unittest.TestCase):
    """d3d12-warp.yml: the trigger's paths are the union of the job filters."""

    TEXT = (ROOT / ".github/workflows/d3d12-warp.yml").read_text(encoding="utf-8")

    def filters(self):
        body = self.TEXT.split("<<'FILTERS'\n", 1)[1].split("\n          FILTERS\n", 1)[0]
        return scope.parse_filters(body)

    def trigger_paths(self):
        block = self.TEXT.split("  pull_request:\n    paths:\n", 1)[1].split("\n  workflow_dispatch:", 1)[0]
        return [line.strip().removeprefix("- ").strip('"') for line in block.splitlines()]

    def test_trigger_paths_are_the_union_of_the_filters(self):
        filters = self.filters()
        union = set().union(*filters.values()) | {"scripts/ci-change-scope.py"}
        paths = self.trigger_paths()
        self.assertEqual(len(paths), len(set(paths)), "a trigger path is listed twice")
        self.assertEqual(set(paths), union)

    def test_every_filter_gates_a_job_and_editing_the_workflow_runs_all(self):
        for name, patterns in self.filters().items():
            with self.subTest(filter=name):
                self.assertIn(".github/workflows/d3d12-warp.yml", patterns)
                self.assertIn(f"{name}: ${{{{ steps.scope.outputs.{name} }}}}", self.TEXT)
                self.assertIn(f"if: needs.changes.outputs.{name} == 'true'", self.TEXT)

    def test_the_segment_gate_inputs_start_the_model_job(self):
        # The callback and the product check live outside tests/windows/d3d12-model/;
        # omitting them from [model] would skip the v5 gate on a change that is only
        # those files. tests/windows/d3d12-model/** still covers the fixture itself.
        filters = self.filters()
        for path in ("src/bridge/tensor_capture_eval.cpp", "src/bridge/tensor_capture_eval.h",
                     "include/xllama/tensor_capture.h",
                     "scripts/check-matmul-reference.py",
                     "tests/windows/d3d12-model/declaration-segment-gate.json",
                     "tests/windows/d3d12-model/capture.cpp"):
            with self.subTest(path=path):
                self.assertTrue(scope.match_filters(filters, [path])["model"],
                                f"{path} must start the model job")


if __name__ == "__main__":
    unittest.main()
