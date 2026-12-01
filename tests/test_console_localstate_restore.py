#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/console-localstate-restore.sh: a console driver puts back the
LocalState files it overwrites or deletes (#1042). The console is a directory
($REMOTE); deploy.sh is a stub acting on it."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts" / "console-localstate-restore.sh"

DEPLOY = """#!/usr/bin/env bash
echo "$*" >>"$CALLS"
case "$1" in
list-localstate)
    [[ "${BROKEN_LISTING:-0}" == 0 ]] || { echo "<html>"; exit 0; }
    items=""
    for f in "$REMOTE"/*; do
        [[ -e "$f" ]] || continue
        items="${items:+$items,}{\\"Name\\":\\"$(basename "$f")\\"}"
    done
    echo "{\\"Items\\":[$items]}" ;;
fetch-file)
    [[ "${BROKEN_FETCH:-}" != "$3" ]] || exit 22
    [[ -e "$REMOTE/$3" ]] || exit 22
    cp "$REMOTE/$3" "$4" ;;
upload-file)
    [[ "${BROKEN_UPLOAD:-0}" == 0 ]] || exit 1
    cp "$2" "$REMOTE/$(basename "$2")" ;;
delete-file) rm -f "${REMOTE:?}/${3:?}" ;;
*) exit 2 ;;
esac
"""


class LocalStateRestore(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.remote = self.tmp / "LocalState"
        self.remote.mkdir()
        self.deploy = self.tmp / "deploy.sh"
        self.deploy.write_text(DEPLOY)
        self.deploy.chmod(0o755)
        (self.tmp / "work").mkdir()

    def run_driver(self, body, **env):
        script = self.tmp / "driver.sh"
        script.write_text(
            "#!/usr/bin/env bash\nset -uo pipefail\n"
            f'source "{HELPER}"\n'
            f'D="{self.deploy}"; W="{self.tmp / "work"}"; R="{self.remote}"\n' + body
        )
        return subprocess.run(
            ["bash", str(script)],
            env=dict(os.environ, REMOTE=str(self.remote), CALLS=str(self.tmp / "calls"), **env),
            capture_output=True,
            text=True,
            timeout=30,
        )

    def names(self):
        return sorted(p.name for p in self.remote.iterdir())

    def test_an_overwritten_file_gets_its_bytes_back(self):
        (self.remote / "model.txt").write_bytes(b"lfm25-350m")
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" model.txt\n'
            'printf smollm2 >"$R/model.txt"\n'
            "localstate_restore\n"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.remote / "model.txt").read_bytes(), b"lfm25-350m")

    def test_a_deleted_file_comes_back(self):
        (self.remote / "api.flag").write_bytes(b"enabled")
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" api.flag\nrm "$R/api.flag"\nlocalstate_restore\n'
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.remote / "api.flag").read_bytes(), b"enabled")

    def test_a_file_that_was_absent_is_removed_again(self):
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" prompt.txt bench_ctx.txt\n'
            'printf x >"$R/prompt.txt"\n'
            "localstate_restore\n"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.names(), [])

    def test_several_calls_add_up_and_the_first_reading_wins(self):
        (self.remote / "model.txt").write_bytes(b"original")
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" model.txt\n'
            'printf changed >"$R/model.txt"\n'
            'localstate_remember "$D" pfn "$W" model.txt prompt.txt\n'
            'printf p >"$R/prompt.txt"\n'
            "localstate_restore\n"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.names(), ["model.txt"])
        self.assertEqual((self.remote / "model.txt").read_bytes(), b"original")

    def test_an_unreadable_listing_leaves_the_files_alone(self):
        # "Could not see it" is not "absent": deleting on that would remove a
        # file the driver never knew was there.
        (self.remote / "api.flag").write_bytes(b"enabled")
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" api.flag model.txt\n'
            'printf x >"$R/model.txt"\n'
            "localstate_restore\n",
            BROKEN_LISTING="1",
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.names(), ["api.flag", "model.txt"])
        self.assertIn("api.flag", r.stderr)

    def test_a_copy_that_cannot_be_fetched_is_reported_not_deleted(self):
        (self.remote / "model.txt").write_bytes(b"original")
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" model.txt\n'
            'printf changed >"$R/model.txt"\n'
            "localstate_restore\n",
            BROKEN_FETCH="model.txt",
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual((self.remote / "model.txt").read_bytes(), b"changed")
        self.assertIn("model.txt", r.stderr)

    def test_a_failed_upload_is_reported(self):
        (self.remote / "model.txt").write_bytes(b"original")
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" model.txt\nlocalstate_restore\n', BROKEN_UPLOAD="1"
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("model.txt", r.stderr)

    def test_a_name_with_a_path_in_it_is_refused(self):
        r = self.run_driver('localstate_remember "$D" pfn "$W" "../x" || echo refused\n')
        self.assertIn("refused", r.stdout)

    def test_restore_is_safe_to_call_twice_and_before_any_remember(self):
        r = self.run_driver("localstate_restore\nlocalstate_restore\n")
        self.assertEqual(r.returncode, 0, r.stderr)


class DriverCoverage(unittest.TestCase):
    """A driver that deletes api.flag or writes model.txt puts it back."""

    # Drivers with their own save and restore, or whose job is to set the file.
    OWN_RESTORE = {
        "measure-nctx-sweep.sh": "saves and restores model.txt and api.flag itself",
        "validate-api.sh": "the LAN gate: it sets api.flag and model.txt for the run (#1042)",
    }
    DELETES_API = re.compile(
        r"(?:delete_file|remove|delete_from_localstate|delete-file)\b[^\n]*api\.flag"
        r"|for \w+ in[^\n]*\bapi\.flag")
    WRITES_MODEL = re.compile(
        r"(?:upload\w*|put_text|upload-file)\b[^\n]*(?<![\w-])model\.txt"
        r"|for \w+ in[^\n]*(?<![\w-])model\.txt")

    def remembered(self, text):
        return " ".join(re.findall(r"localstate_remember[^\n]*(?:\\\n[^\n]*)*", text))

    def test_every_driver_that_changes_them_remembers_them(self):
        checked = 0
        for path in sorted((ROOT / "scripts").glob("*.sh")):
            text = path.read_text()
            if path.name in self.OWN_RESTORE or path.name == HELPER.name:
                continue
            for pattern, name in ((self.DELETES_API, "api.flag"), (self.WRITES_MODEL, "model.txt")):
                if pattern.search(text):
                    checked += 1
                    with self.subTest(script=path.name, file=name):
                        self.assertIn("console-localstate-restore.sh", text)
                        self.assertIn(name, self.remembered(text))
                        self.assertIn("localstate_restore", text)
        self.assertGreaterEqual(checked, 5)

    def test_the_exceptions_still_exist(self):
        for name in self.OWN_RESTORE:
            self.assertTrue((ROOT / "scripts" / name).is_file(), name)

    def test_no_driver_deletes_api_flag_without_remembering_it(self):
        for path in sorted((ROOT / "scripts").glob("*.sh")):
            text = path.read_text()
            if path.name in self.OWN_RESTORE or not self.DELETES_API.search(text):
                continue
            with self.subTest(script=path.name):
                self.assertIn("api.flag", self.remembered(text))


if __name__ == "__main__":
    unittest.main()
