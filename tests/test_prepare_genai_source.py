"""Exercise the Git operations the GenAI vendor rebuild uses, without compiling GenAI."""

import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_genai_source as genai  # noqa: E402
import vendor_source  # noqa: E402

PACKAGE_ID = "Microsoft.ML.OnnxRuntimeGenAI.DirectML"


def git_commit(source, message):
    subprocess.check_call(
        ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.org",
         "commit", "-qm", message],
        cwd=source,
    )


class GenAiRebuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source"
        self.source.mkdir()
        self.git("init", "--quiet")
        self.file = self.source / "dml_helpers.cpp"
        self.file.write_text("before\n")
        (self.source / "unrelated").write_text("original\n")
        self.git("add", ".")
        git_commit(self.source, "base")
        self.pin = self.git("rev-parse", "HEAD").decode().strip()
        self.file.write_text("after\n")
        self.patch = Path(tmp.name) / "change.patch"
        self.patch.write_bytes(self.git("diff"))
        self.git("restore", "--", "dml_helpers.cpp")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.source)

    def prepare(self):
        return vendor_source.prepare(self.source, self.pin, self.patch, "GenAI")

    def test_apply_and_verify_reused_checkout(self):
        tree = self.prepare()
        self.assertEqual(self.file.read_text(), "after\n")
        self.assertEqual(self.prepare(), tree)
        (self.source / "unrelated").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "differs from both"):
            self.prepare()
        self.assertEqual((self.source / "unrelated").read_text(), "changed\n")

    def test_refuse_wrong_base_and_untracked_inputs_before_applying(self):
        with self.assertRaisesRegex(ValueError, "rebuild requires"):
            vendor_source.prepare(self.source, "0" * 40, self.patch, "GenAI")
        (self.source / "untracked").touch()
        with self.assertRaisesRegex(ValueError, "untracked"):
            self.prepare()
        self.assertEqual(self.file.read_text(), "before\n")

    def test_refuse_committed_local_change_on_top_of_pin(self):
        # A mirror (or a reused checkout) whose HEAD is not the pin is refused
        # even when its tree differs only slightly.
        (self.source / "unrelated").write_text("mirror edit\n")
        self.git("add", "unrelated")
        git_commit(self.source, "mirror edit")
        with self.assertRaisesRegex(ValueError, "rebuild requires"):
            self.prepare()

    def test_refuse_hidden_edits_and_ignored_output(self):
        self.prepare()
        for flag in ("--assume-unchanged", "--skip-worktree"):
            self.git("update-index", flag, "unrelated")
            (self.source / "unrelated").write_text("hidden\n")
            with self.assertRaisesRegex(ValueError, "assume-unchanged or skip-worktree"):
                self.prepare()
            self.git("update-index", flag.replace("--", "--no-"), "unrelated")
            self.git("restore", "--", "unrelated")
        (self.source / ".gitignore").write_text("build/\n")
        self.git("add", ".gitignore")
        git_commit(self.source, "ignore build")
        self.pin = self.git("rev-parse", "HEAD").decode().strip()
        self.git("restore", "--", "dml_helpers.cpp")
        (self.source / "build").mkdir()
        (self.source / "build" / "stale.obj").write_text("old\n")
        with self.assertRaisesRegex(ValueError, "ignored files"):
            self.prepare()

    def test_refuse_staged_change(self):
        (self.source / "unrelated").write_text("staged\n")
        self.git("add", "unrelated")
        with self.assertRaises(subprocess.CalledProcessError):
            self.prepare()

    def ordered_patches(self):
        """A second patch that only applies on top of the first."""
        self.git("apply", "--index", str(self.patch))
        self.file.write_text("after\nsecond\n")
        second = self.patch.with_name("second.patch")
        second.write_bytes(self.git("diff"))  # work tree against the first patch
        self.git("reset", "--quiet", "--hard", self.pin)
        return [self.patch, second]

    def test_ordered_patches_apply_in_sequence(self):
        patches = self.ordered_patches()
        tree = vendor_source.prepare(self.source, self.pin, patches, "GenAI")
        self.assertEqual(self.file.read_text(), "after\nsecond\n")
        # A reused, fully patched checkout verifies without reapplying.
        self.assertEqual(vendor_source.prepare(self.source, self.pin, patches, "GenAI"), tree)
        # The reverse order does not apply: the list order is part of the review.
        self.git("checkout", "--", ".")
        with self.assertRaises(subprocess.CalledProcessError):
            vendor_source.prepare(self.source, self.pin, patches[::-1], "GenAI")

    def test_partially_patched_checkout_is_refused(self):
        patches = self.ordered_patches()
        self.git("apply", str(patches[0]))
        with self.assertRaisesRegex(ValueError, "differs from both"):
            vendor_source.prepare(self.source, self.pin, patches, "GenAI")

    def test_empty_patch_list_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least one reviewed patch"):
            vendor_source.prepare(self.source, self.pin, [], "GenAI")


class GenAiDependencyTests(unittest.TestCase):
    """Mirrored dependencies are fetched at the commit the GenAI tree pins."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.dep = root / "ext"
        self.dep.mkdir()
        self.run_git(self.dep, "init", "--quiet")
        (self.dep / "CMakeLists.txt").write_text("project(ext)\n")
        self.run_git(self.dep, "add", ".")
        git_commit(self.dep, "ext")
        self.dep_pin = self.run_git(self.dep, "rev-parse", "HEAD").strip()
        self.source = root / "genai"
        (self.source / "cmake").mkdir(parents=True)
        self.deps_dir = root / "deps"
        self.mirrors = {"onnxruntime_extensions": self.dep.as_uri()}

    @staticmethod
    def run_git(cwd, *args):
        return subprocess.check_output(["git", *args], cwd=cwd).decode()

    def write_deps(self, pin):
        (self.source / "cmake" / "deps.txt").write_text(
            "#Name;Url;SHA1\n"
            "pybind11;https://example.org/pybind11.zip;f780292da9db273c8ef06ccf5fd4b623624143e9\n"
            f"onnxruntime_extensions;https://github.com/microsoft/onnxruntime-extensions.git;{pin}\n"
        )

    def fetch(self):
        return genai.fetch_dependencies(self.source, self.deps_dir, self.mirrors)

    def test_fetches_the_pinned_commit_and_points_fetchcontent_at_it(self):
        self.write_deps(self.dep_pin)
        args = self.fetch()
        checkout = self.deps_dir / "onnxruntime_extensions"
        self.assertEqual(args, [
            f"-DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME_EXTENSIONS={checkout.resolve().as_posix()}"])
        self.assertEqual(self.run_git(checkout, "rev-parse", "HEAD").strip(), self.dep_pin)
        self.assertEqual(self.run_git(checkout, "config", "core.autocrlf").strip(), "false")
        # A reused, untouched checkout verifies again without fetching.
        self.assertEqual(self.fetch(), args)

    def test_mirror_without_the_pinned_commit_is_refused(self):
        self.write_deps("1" * 40)
        with self.assertRaises(subprocess.CalledProcessError):
            self.fetch()

    def test_edited_checkout_is_refused(self):
        self.write_deps(self.dep_pin)
        self.fetch()
        (self.deps_dir / "onnxruntime_extensions" / "CMakeLists.txt").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "differs from the pinned tree"):
            self.fetch()

    def test_missing_or_malformed_pin_is_refused(self):
        (self.source / "cmake" / "deps.txt").write_text("#Name;Url;SHA1\n")
        with self.assertRaisesRegex(ValueError, "no commit pin"):
            self.fetch()
        self.write_deps("not-a-sha")
        with self.assertRaisesRegex(ValueError, "no commit pin"):
            self.fetch()

    def test_mirrors_have_one_home(self):
        # The rebuild script asks the module; it never names a mirror itself.
        ps1 = (ROOT / "scripts/vendor-genai-dml-patch.ps1").read_text(encoding="utf-8")
        self.assertIn("--dependencies", ps1)
        for url in genai.DEP_MIRRORS.values():
            self.assertNotIn(url, ps1)


class GenAiPinTests(unittest.TestCase):
    def test_pin_matches_packages_config_version(self):
        packages = ET.parse(ROOT / "uwp/packages.config")
        package = packages.find(f".//package[@id='{PACKAGE_ID}']")
        self.assertEqual(package.attrib["version"], genai.VERSION)
        self.assertEqual(genai.BRANCH, f"rel-{genai.VERSION}")
        self.assertRegex(genai.PIN, r"^[0-9a-f]{40}$")

    def test_pin_has_one_home(self):
        # The PowerShell lane reads the pin from prepare_genai_source.py; it
        # must not carry its own copy of a commit ID.
        ps1 = (ROOT / "scripts/vendor-genai-dml-patch.ps1").read_text(encoding="utf-8")
        self.assertNotRegex(ps1, r"[0-9a-f]{40}")
        self.assertIn("prepare_genai_source.py", ps1)
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/prepare_genai_source.py"), "--pin"]
        )
        self.assertEqual(out.decode().strip(), genai.PIN)
        # The licence provenance records the same revision.
        sources = (ROOT / "LICENSES/SOURCES.md").read_text(encoding="utf-8")
        self.assertIn(genai.PIN, sources)

    def test_reviewed_patches_touch_only_their_dml_files(self):
        expected = {
            "onnxruntime-genai-2280-dml-fallback.patch": ["src/dml/dml_helpers.cpp"],
            "onnxruntime-genai-2300-dml-graph-capture-opt-out.patch": [
                "src/config.cpp", "src/dml/session_options.cpp", "src/models/kv_cache.cpp"],
        }
        self.assertEqual([patch.name for patch in genai.PATCHES], list(expected))
        for patch in genai.PATCHES:
            with self.subTest(patch=patch.name):
                stat = subprocess.check_output(
                    ["git", "apply", "--numstat", str(patch)], cwd=ROOT
                ).decode()
                self.assertEqual([line.split("\t")[2] for line in stat.splitlines()],
                                 expected[patch.name])

    def test_cli_lists_patches_in_order(self):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/prepare_genai_source.py"), "--patches"]
        ).decode().split()
        self.assertEqual([Path(line) for line in out], list(genai.PATCHES))

    def test_vendor_patches_are_byte_exact_on_every_checkout(self):
        # A Windows checkout with core.autocrlf=true turned the patches CRLF and
        # `git apply` refused them against the LF upstream blobs (#859).
        patches = sorted((ROOT / "patches").glob("onnxruntime-*.patch"))
        self.assertTrue(patches)
        for patch in patches:
            with self.subTest(patch=patch.name):
                attr = subprocess.check_output(
                    ["git", "check-attr", "text", "--", f"patches/{patch.name}"], cwd=ROOT
                ).decode()
                self.assertTrue(attr.strip().endswith("text: unset"), attr)
                self.assertNotIn(b"\r\n", patch.read_bytes())

    def test_cli_refuses_other_version(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/prepare_genai_source.py"), ".", "0.0.0"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No reviewed GenAI overlay", result.stderr)

    @unittest.skipUnless(os.environ.get("XLLAMA_ONLINE_NUSPEC") == "1",
                         "set XLLAMA_ONLINE_NUSPEC=1 to re-read the nuspec from nuget.org")
    def test_pin_equals_official_nuspec_commit(self):
        lower = PACKAGE_ID.lower()
        url = (f"https://api.nuget.org/v3-flatcontainer/{lower}/{genai.VERSION}/"
               f"{lower}.{genai.VERSION}.nupkg")
        with urllib.request.urlopen(url, timeout=60) as response:
            nupkg = zipfile.ZipFile(io.BytesIO(response.read()))
        nuspec = nupkg.read(f"{PACKAGE_ID}.nuspec").decode("utf-8-sig")
        # 0.14.1 has no <repository commit=...>; the release pipeline records
        # the source in <releaseNotes>.
        notes = ET.fromstring(nuspec).find(".//{*}releaseNotes").text
        self.assertIn(f"refs/heads/{genai.BRANCH}", notes)
        self.assertEqual(re.search(r"Commit:\s*([0-9a-f]{40})", notes).group(1), genai.PIN)


if __name__ == "__main__":
    unittest.main()
