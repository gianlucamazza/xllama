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

DEPLOY = r"""#!/usr/bin/env bash
echo "$*" >>"$CALLS"
# <dir> under $REMOTE for a LocalState subfolder argument (backslashes).
at() { local d="${1:-}"; echo "$REMOTE${d:+/${d//\\//}}"; }
case "$1" in
list-localstate)
    [[ "${BROKEN_LISTING:-0}" == 0 ]] || { echo "<html>"; exit 0; }
    items=""
    for f in "$(at "${3:-}")"/*; do
        [[ -e "$f" ]] || continue
        items="${items:+$items,}{\"Name\":\"$(basename "$f")\"}"
    done
    echo "{\"Items\":[$items]}" ;;
fetch-file)
    [[ "${BROKEN_FETCH:-}" != "$3" ]] || exit 22
    [[ -f "$(at "${5:-}")/$3" ]] || exit 22
    cp "$(at "${5:-}")/$3" "$4" ;;
upload-file)
    [[ "${BROKEN_UPLOAD:-0}" == 0 ]] || exit 1
    mkdir -p "$(at "${4:-}")"
    cp "$2" "$(at "${4:-}")/${5:-$(basename "$2")}" ;;
delete-file)
    [[ "${BROKEN_DELETE:-0}" == 0 ]] || exit 1
    target="$(at "${4:-}")/${3:?}"
    # WDP_DELETE=1: Device Portal DELETE of a missing file is HTTP 404 and
    # deploy.sh uses curl --fail (exit 22). rm -f would hide that.
    if [[ "${WDP_DELETE:-0}" == 1 && ! -f "$target" ]]; then
        exit 22
    fi
    rm -f "$target" ;;
start-app | stop-app) ;;
*) exit 2 ;;
esac
"""


class StubConsole:
    """A console directory and a deploy.sh stub acting on it."""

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


class LocalStateRestore(StubConsole, unittest.TestCase):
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

    def test_a_failed_delete_of_an_absent_file_is_reported(self):
        # Absent before the run, created by the driver, then delete-file fails:
        # the probe-created file must stay unrestored and the restore must fail.
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" prompt.txt\n'
            'printf x >"$R/prompt.txt"\n'
            "localstate_restore\n",
            BROKEN_DELETE="1",
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual((self.remote / "prompt.txt").read_bytes(), b"x")
        self.assertIn("prompt.txt", r.stderr)

    def test_an_already_absent_file_is_restored_when_delete_is_not_found(self):
        # framing: the file was absent and the run did not create it. WDP
        # DELETE of a missing file is 404; that is already-gone, not a failure.
        r = self.run_driver(
            'localstate_remember "$D" pfn "$W" prompt.txt\nlocalstate_restore\n',
            WDP_DELETE="1",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.names(), [])

    def test_a_name_with_a_path_in_it_is_refused(self):
        r = self.run_driver('localstate_remember "$D" pfn "$W" "../x" || echo refused\n')
        self.assertIn("refused", r.stdout)

    def test_a_file_in_a_subfolder_gets_its_bytes_back(self):
        # #1112: the owner's preference samples live in training\samples.jsonl.
        (self.remote / "training").mkdir()
        (self.remote / "training/samples.jsonl").write_bytes(b'{"label":"like"}\n')
        (self.remote / "model.txt").write_bytes(b"lfm25-350m")
        r = self.run_driver(
            "localstate_remember \"$D\" pfn \"$W\" 'training\\samples.jsonl' model.txt\n"
            'printf \'{"label":"test"}\\n\' >>"$R/training/samples.jsonl"\n'
            'printf other >"$R/model.txt"\n'
            "localstate_restore\n"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.remote / "training/samples.jsonl").read_bytes(), b'{"label":"like"}\n')
        self.assertEqual((self.remote / "model.txt").read_bytes(), b"lfm25-350m")
        self.assertEqual(self.names(), ["model.txt", "training"])

    def test_a_subfolder_file_that_was_absent_is_removed_again(self):
        (self.remote / "training").mkdir()
        (self.remote / "training/base-f16.gguf").write_bytes(b"base")
        r = self.run_driver(
            "localstate_remember \"$D\" pfn \"$W\" 'training\\samples.jsonl'\n"
            'printf x >"$R/training/samples.jsonl"\n'
            "localstate_restore\n"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(sorted(p.name for p in (self.remote / "training").iterdir()),
                         ["base-f16.gguf"])

    def test_a_missing_subfolder_reads_as_absent(self):
        r = self.run_driver(
            "localstate_remember \"$D\" pfn \"$W\" 'training\\samples.jsonl'\n"
            'mkdir -p "$R/training"; printf x >"$R/training/samples.jsonl"\n'
            "localstate_restore\n"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.remote / "training/samples.jsonl").exists())

    def test_a_path_that_climbs_out_is_refused(self):
        for name in ("training\\..\\x", "..", "\\x", "training\\", "training/x"):
            with self.subTest(name=name):
                r = self.run_driver(f"localstate_remember \"$D\" pfn \"$W\" '{name}' || echo refused\n")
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
        # Join continuation lines first: a greedy line match would swallow the
        # trailing backslash and miss the names on the next line.
        return " ".join(re.findall(r"localstate_remember[^\n]*", text.replace("\\\n", " ")))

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

    def test_a_driver_that_posts_preferences_puts_the_samples_back(self):
        # POST /v1/preferences appends to the owner's training\samples.jsonl;
        # the driver must save it before the run and restore it on exit.
        posting = []
        for path in sorted((ROOT / "scripts").glob("*.sh")):
            text = path.read_text()
            if "/v1/preferences" not in text:
                continue
            posting.append(path.name)
            with self.subTest(script=path.name):
                self.assertIn("console-localstate-restore.sh", text)
                self.assertIn("training\\samples.jsonl", self.remembered(text))
                self.assertIn("localstate_restore", text)
        self.assertIn("validate-api.sh", posting)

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


def handler(script, name):
    text = (ROOT / "scripts" / script).read_text()
    start = text.index(name + "() {")
    return text[start:text.index("\n}\n", start) + 3]


def validate_api_on_exit_trap():
    """The EXIT trap validate-api.sh installs for on_exit, or '' if none."""
    text = (ROOT / "scripts" / "validate-api.sh").read_text()
    m = re.search(r"^trap\s+.*on_exit.*\s+EXIT\s*$", text, re.M)
    return m.group(0) if m else ""


def validate_api_remember_case():
    """The prefs/framing/all snapshot case from validate-api.sh."""
    text = (ROOT / "scripts" / "validate-api.sh").read_text()
    needle = "prefs | framing | all)"
    i = text.index(needle)
    start = text.rfind("\ncase ", 0, i) + 1
    return text[start : text.index("\nesac\n", i) + len("\nesac\n")]


class DriverExitRestores(StubConsole, unittest.TestCase):
    """The exit handlers of the drivers that touch the owner's files (#1112)
    run against the stub console: the files come back, or the copies stay."""

    def run_exit(self, script, fn, names, change, **env):
        work = self.tmp / "work"
        body = (
            f'TMPDIR_LOCAL="{work}"; WORK="{work}"; DEPLOY="$D"; PFN=pfn\n'
            f'SCRIPT_DIR="{ROOT / "scripts"}"\n'
            'source "$SCRIPT_DIR/console-temp-chats.sh"\n'
            "PRESERVE_TMPDIR=0; SETTINGS_SAVED=x; APP_LAUNCHED=1\n"
            "stop_app() { :; }\nwdp_curl_auth_cleanup() { :; }\n"
            + handler(script, fn)
            + f"\ntrap '{fn} \"$?\"' EXIT\n"
            + f'localstate_remember "$D" pfn "$W" {names}\n' + change + "exit 0\n"
        )
        return self.run_driver(body, **env), work

    def test_training_exit_puts_samples_back(self):
        (self.remote / "training").mkdir()
        (self.remote / "training/samples.jsonl").write_bytes(b"owner\n")
        change = 'printf "test\\n" >>"$R/training/samples.jsonl"\n'
        r, work = self.run_exit("validate-console-training.sh", "training_exit",
                                "'training\\samples.jsonl'", change)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.remote / "training/samples.jsonl").read_bytes(), b"owner\n")
        self.assertFalse(work.exists())

    def test_training_exit_keeps_the_copy_when_the_restore_fails(self):
        (self.remote / "training").mkdir()
        (self.remote / "training/samples.jsonl").write_bytes(b"owner\n")
        r, work = self.run_exit("validate-console-training.sh", "training_exit",
                                "'training\\samples.jsonl'", "", BROKEN_UPLOAD="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue((work / "localstate-original/training/samples.jsonl").is_file())

    def test_capture_exits_put_the_owner_files_back(self):
        for script, fn in (("capture-store-screenshots.sh", "screenshots_exit"),
                           ("capture-demo-video.sh", "demo_exit")):
            with self.subTest(script=script):
                for p in self.remote.iterdir():
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
                (self.tmp / "work").mkdir(exist_ok=True)
                (self.remote / "settings.json").write_bytes(b'{"model":"owner"}')
                (self.remote / "prompt.txt").write_bytes(b"owner prompt")
                change = ('printf "{}" >"$R/settings.json"\nprintf p >"$R/prompt.txt"\n'
                          'printf start >"$R/diffuse-progress.txt"\n')
                r, work = self.run_exit(script, fn,
                                        "settings.json prompt.txt diffuse-progress.txt", change)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.names(), ["prompt.txt", "settings.json"])
                self.assertEqual((self.remote / "settings.json").read_bytes(), b'{"model":"owner"}')
                self.assertEqual((self.remote / "prompt.txt").read_bytes(), b"owner prompt")
                self.assertFalse(work.exists())
                self.assertIn("start-app", (self.tmp / "calls").read_text())


class ValidateApiExitRestores(StubConsole, unittest.TestCase):
    """validate-api.sh on_exit against the stub console (#1151)."""

    def run_validate_api_exit(self, mode, change, **env):
        work = self.tmp / "work"
        work.mkdir(exist_ok=True)
        probed = self.tmp / "probed"
        probed.unlink(missing_ok=True)
        body = (
            f'TMPDIR_LOCAL="{work}"; DEPLOY="$D"; PFN=pfn\n'
            "wdp_curl_auth_cleanup() { :; }\n"
            + handler("validate-api.sh", "on_exit")
            + "\n"
            + validate_api_on_exit_trap()
            + f"\nset -- {mode}\n"
            + validate_api_remember_case()
            + change
            + f'printf probed >"{probed}"\n'
            + "exit 0\n"
        )
        return self.run_driver(body, **env), work, probed

    def test_validate_api_exit_puts_samples_back(self):
        # Restore runs on EXIT: removing the on_exit EXIT trap from the script
        # leaves the probe line in place and this assertion fails.
        (self.remote / "training").mkdir()
        (self.remote / "training/samples.jsonl").write_bytes(b"owner\n")
        change = 'printf "probe\\n" >>"$R/training/samples.jsonl"\n'
        r, work, _ = self.run_validate_api_exit("prefs", change)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.remote / "training/samples.jsonl").read_bytes(), b"owner\n")
        self.assertFalse(work.exists())

    def test_validate_api_unknown_snapshot_does_not_probe(self):
        for mode in ("prefs", "framing", "all"):
            with self.subTest(mode=mode):
                for p in list(self.remote.iterdir()):
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
                r, work, probed = self.run_validate_api_exit(mode, "", BROKEN_LISTING="1")
                self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertFalse(probed.exists(), r.stdout + r.stderr)
                self.assertNotIn("its copy is in", r.stderr)
                self.assertFalse((work / "localstate-original/training/samples.jsonl").is_file())

    def test_validate_api_absent_file_failed_delete_exits_nonzero(self):
        change = 'mkdir -p "$R/training"\nprintf probe >"$R/training/samples.jsonl"\n'
        r, _, _ = self.run_validate_api_exit("prefs", change, BROKEN_DELETE="1")
        self.assertNotEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.remote / "training/samples.jsonl").read_bytes(), b"probe")

    def test_validate_api_framing_already_absent_file_exits_zero(self):
        # framing does not create samples.jsonl when the POSTs are refused.
        r, _, probed = self.run_validate_api_exit("framing", "", WDP_DELETE="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(probed.exists())
        self.assertFalse((self.remote / "training/samples.jsonl").exists())


class AutopilotOwnerFiles(unittest.TestCase):
    """A driver whose autopilot run writes an owner's file puts it back (#1112).

    The ops are read from the driver itself, or for capture-demo-video.sh from
    the demo scripts it uploads."""

    SETTINGS_OPS = {"set_model", "set_sampling", "set_system_prompt", "set_routing",
                    "set_kv_reuse", "set_taesd"}
    OP_FILES = {
        # mainpage-image.cpp and diffuse.cpp. diffuse-result.csv is left out: it is
        # the measurement log the taesd gate reads back.
        "generate_image": ("prompt.txt", "diffuse-progress.txt", "diffuse-out.png",
                           "diffuse-out.png.done"),
        "rate": ("training\\samples.jsonl",),  # SubmitFeedback
        **{op: ("settings.json",) for op in SETTINGS_OPS},
    }
    # Drivers that save and restore settings.json themselves.
    OWN_SETTINGS = {
        "validate-console.sh": "backup_user_settings / restore_user_settings (#645)",
        "validate-console-training.sh": "run_autopilot puts settings.json back after each run",
    }

    @staticmethod
    def ops(path):
        if path.name == "capture-demo-video.sh":
            texts = [p.read_text() for p in sorted((ROOT / "demo").glob("*.json"))]
        else:
            texts = [path.read_text()]
        return {op for text in texts for op in re.findall(r'"op":\s*"(\w+)"', text)}

    def test_every_driver_remembers_what_its_run_writes(self):
        checked = 0
        for path in sorted((ROOT / "scripts").glob("*.sh")):
            text = path.read_text()
            remembered = DriverCoverage().remembered(text)
            for op in sorted(self.ops(path)):
                for name in self.OP_FILES.get(op, ()):
                    if name == "settings.json" and path.name in self.OWN_SETTINGS:
                        continue
                    checked += 1
                    with self.subTest(script=path.name, op=op, file=name):
                        self.assertIn("console-localstate-restore.sh", text)
                        self.assertIn(name, remembered)
                        self.assertIn("localstate_restore", text)
        self.assertGreaterEqual(checked, 6)

    def test_the_settings_exceptions_still_restore(self):
        for name in self.OWN_SETTINGS:
            self.assertIn("settings.json", (ROOT / "scripts" / name).read_text(), name)


if __name__ == "__main__":
    unittest.main()
