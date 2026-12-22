#!/usr/bin/env python3
"""Tests for scripts/check-private-details.py: private LAN addresses and home paths."""

from __future__ import annotations

import importlib.util
import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check-private-details.py"
SPEC = importlib.util.spec_from_file_location("check_private_details", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def kinds(text: str) -> list[str]:
    return [kind for _, kind in MODULE.find_hits(text)]


class PrivateAddressTests(unittest.TestCase):
    def test_rfc1918_ranges_are_reported(self) -> None:
        for address in (
            "10.0.0.1", "10.255.255.254", "172.16.0.1", "172.31.255.1",
            "192.168.0.1", "192.168.255.254",
        ):
            with self.subTest(address=address):
                self.assertEqual(kinds(f"console at http://{address}:11434/v1"), ["private-address"])

    def test_addresses_outside_rfc1918_pass(self) -> None:
        for address in (
            "172.15.0.1", "172.32.0.1", "192.167.1.1", "192.169.1.1", "11.0.0.1",
            "8.8.8.8", "127.0.0.1", "169.254.1.1",
        ):
            with self.subTest(address=address):
                self.assertEqual(kinds(f"host {address}"), [])

    def test_rfc5737_documentation_ranges_pass(self) -> None:
        for address in ("192.0.2.20", "198.51.100.7", "203.0.113.9"):
            with self.subTest(address=address):
                self.assertEqual(kinds(f"http://{address}:8080"), [])

    def test_version_strings_and_longer_dotted_numbers_pass(self) -> None:
        for text in ("10.0.26100.1000", "version 10.0.19041", "1.10.0.0.1", "v192.168.1.1", "10.0.0.256"):
            with self.subTest(text=text):
                self.assertEqual(kinds(text), [])

    def test_address_at_line_end_and_before_punctuation(self) -> None:
        self.assertEqual(kinds("ip=192.168.1.5"), ["private-address"])
        self.assertEqual(kinds("see 192.168.1.5."), ["private-address"])
        self.assertEqual(kinds("(10.1.2.3)"), ["private-address"])

    def test_placeholders_pass(self) -> None:
        self.assertEqual(kinds("Console: <console-ip>, host <lan-host>, path <home>/.cache"), [])


class HomePathTests(unittest.TestCase):
    def test_home_paths_are_reported(self) -> None:
        for path in (
            "/home/alice/.cache/x",
            "/Users/bob/Library",
            r"C:\Users\carol\AppData",
            r"c:\\Users\\dave\\AppData",
            "C:/Users/erin/Documents",
        ):
            with self.subTest(path=path):
                self.assertEqual(kinds(f"Wrote {path}"), ["home-path"])

    def test_placeholder_users_and_placeholders_pass(self) -> None:
        for path in (
            "/home/user/model.gguf", "/home/Someone/proj", "/Users/SomeUser/x",
            r"C:\Users\Username\x", "<home>/.cache/x", "<tmp>/out", "~/.cache/x",
            "/home/<user>/x", r"C:\Users\<user>\x", "/home/$USER/x",
        ):
            with self.subTest(path=path):
                self.assertEqual(kinds(path), [])

    def test_other_drives_and_non_home_paths_pass(self) -> None:
        for path in (r"Q:\Users\UserMgr0\AppData", "/usr/home/", "/var/Users", "/srv/data/x"):
            with self.subTest(path=path):
                self.assertEqual(kinds(path), [])

    def test_line_numbers_and_one_report_per_kind(self) -> None:
        text = "ok\n/home/alice/a /home/bob/b 192.168.1.2 10.0.0.9\nok\n"
        self.assertEqual(
            MODULE.find_hits(text), [(2, "home-path"), (2, "private-address")]
        )


class AllowlistTests(unittest.TestCase):
    def test_every_allowlist_entry_has_a_reason_and_exists(self) -> None:
        self.assertLessEqual(len(MODULE.ALLOWED_FILES), 10, "keep the allowlist small")
        for path, reason in MODULE.ALLOWED_FILES.items():
            with self.subTest(path=path):
                self.assertTrue(reason.strip())
                self.assertTrue((ROOT / path).is_file(), f"{path} is allowlisted but missing")

    def test_documentation_networks_are_the_rfc5737_ranges(self) -> None:
        self.assertEqual(
            sorted(str(n) for n in MODULE.DOCUMENTATION_NETWORKS),
            ["192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24"],
        )


class TrackedTreeTests(unittest.TestCase):
    """Run the check on a throw-away git repository, as CI runs it on the tree."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self._git("init", "-q")

    def _git(self, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            check=True, capture_output=True,
        )

    def _write(self, rel: str, data: bytes | str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data.encode() if isinstance(data, str) else data)
        # -f: a developer's global gitignore may list *.log.
        self._git("add", "-f", rel)

    def _run(self) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = MODULE.main(["--root", str(self.root)])
        return code, out.getvalue(), err.getvalue()

    def test_clean_tree_passes(self) -> None:
        self._write("a.log", "Console: <console-ip>\nWrote <home>/.cache/x\n192.0.2.4\n")
        code, out, _ = self._run()
        self.assertEqual(code, 0)
        self.assertIn("ok", out)

    def test_hits_fail_and_the_report_does_not_repeat_the_value(self) -> None:
        self._write("bench/r.log", "line one\nConsole 192.168.7.8 up\n")
        self._write("docs/p.md", "see /home/zed/work/x\n")
        code, out, err = self._run()
        self.assertEqual(code, 1)
        self.assertIn("bench/r.log:2: private-address", out)
        self.assertIn("docs/p.md:1: home-path", out)
        for secret in ("192.168.7.8", "zed"):
            self.assertNotIn(secret, out + err)
        self.assertIn("2 private detail(s) in 2 file(s)", err)

    def test_binary_files_and_untracked_files_are_skipped(self) -> None:
        self._write("blob.bin", b"\0\0 192.168.1.1 /home/zed/x")
        (self.root / "untracked.txt").write_text("192.168.1.1\n")
        code, _, _ = self._run()
        self.assertEqual(code, 0)

    def test_allowlisted_file_is_skipped_and_others_are_not(self) -> None:
        self._write("tests/fixture.txt", "10.1.2.3\n")
        self._write("other.txt", "10.1.2.3\n")
        found = MODULE.check(self.root, allowed={"tests/fixture.txt": "test"})
        self.assertEqual(found, [("other.txt", 1, "private-address")])

    def test_not_a_git_repository_is_a_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as plain:
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = MODULE.main(["--root", plain])
            self.assertEqual(code, 2)


class RepositoryTests(unittest.TestCase):
    def test_this_repository_is_clean(self) -> None:
        self.assertEqual(MODULE.check(ROOT), [])


if __name__ == "__main__":
    unittest.main()
