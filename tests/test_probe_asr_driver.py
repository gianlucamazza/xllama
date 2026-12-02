#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/probe-asr.sh against a stub console ($REMOTE = LocalState).

--raw-out keeps the receipt and its marker as the device wrote them (#1044):
without it the driver deletes both and keeps only a re-serialised JSON.

The driver leaves the console as it found it (#1084): the app running again if
it was, the knob files it replaced put back, and nothing of its own left behind,
on a timeout too."""

import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A receipt whose bytes a JSON round trip would change: CR LF, key order, spacing.
RECEIPT = b'{"schema":1,  "status":"ok", "model":"asr-probe",\r\n "clips":[{"file":"asr-clip0.wav","text":"hi","runs":[{"run_index":0,"process_ms":1.0,"generate_ms":2.0}]}]}\r\n'
MARKER = b"ok"

# The app: a launch with asr.flag consumes it, writes the receipt and exits.
DEPLOY = """#!/usr/bin/env bash
case "$1" in
pfn) echo "Pkg_1.0.0.0_x64__test" ;;
get-log) ;;
is-running) [[ -e "$STARTED" ]] ;;
stop-app) rm -f "$STARTED" ;;
list-localstate)
    items=""
    for f in "$REMOTE"/*; do
        [[ -f "$f" ]] || continue
        items="${items:+$items,}{\\"Name\\":\\"$(basename "$f")\\"}"
    done
    echo "{\\"Items\\":[$items]}" ;;
start-app)
    if [[ -e "$REMOTE/asr.flag" ]]; then
        rm -f "$REMOTE/asr.flag" "$STARTED"
        cp "$REMOTE/asr_model.txt" "$SEEN_MODEL"
        if [[ "${PROBE_HANGS:-0}" == 0 ]]; then
            cp "$RECEIPT_SRC" "$REMOTE/asr-result.json"
            printf 'ok' >"$REMOTE/asr-result.json.done"
        fi
    else
        touch "$STARTED"
    fi ;;
upload-file) cp "$2" "$REMOTE/$5" ;;
delete-file) rm -f "$REMOTE/$3" ;;
fetch-file) [[ -e "$REMOTE/$3" ]] && cp "$REMOTE/$3" "$4" ;;
*) exit 2 ;;
esac
"""


class ProbeAsrDriver(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        scripts = self.tmp / "scripts"
        scripts.mkdir()
        for name in ("probe-asr.sh", "score-asr-probe.py", "console-app-state.sh",
                     "console-localstate-restore.sh", "lan-api-defaults.sh"):  # fmt: skip
            shutil.copy(ROOT / "scripts" / name, scripts / name)
        (scripts / "deploy.sh").write_text(DEPLOY)
        (scripts / "deploy.sh").chmod(0o755)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        (self.bin / "sleep").write_text("#!/usr/bin/env bash\nexit 0\n")
        (self.bin / "sleep").chmod(0o755)
        self.remote = self.tmp / "LocalState"
        self.remote.mkdir()
        self.started = self.tmp / "started"
        (self.tmp / "receipt").write_bytes(RECEIPT)
        (self.tmp / "xbox-env").write_text("XBOX_IP=console.test\n")
        with wave.open(str(self.tmp / "clip.wav"), "wb") as clip:  # the scorer reads it
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(16000)
            clip.writeframes(b"\0\0" * 160)

    def run_probe(self, *extra, **more_env):
        env = dict(
            os.environ,
            PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            REMOTE=str(self.remote),
            RECEIPT_SRC=str(self.tmp / "receipt"),
            XBOX_ENV=str(self.tmp / "xbox-env"),
            STARTED=str(self.started),
            SEEN_MODEL=str(self.tmp / "seen-model"),
            **more_env,
        )
        return subprocess.run(
            ["bash", str(self.tmp / "scripts" / "probe-asr.sh"), "--model-id", "whisper-test",
             "--skip-model-upload", "--out", str(self.tmp / "out.json"),
             "--clips", str(self.tmp / "clip.wav"), *extra],
            env=env, capture_output=True, text=True, timeout=60,
        )  # fmt: skip

    def test_raw_out_holds_the_device_bytes(self):
        raw = self.tmp / "raw"
        r = self.run_probe("--raw-out", str(raw))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((raw / "asr-result.json").read_bytes(), RECEIPT)
        self.assertEqual((raw / "asr-result.json.done").read_bytes(), MARKER)
        # The labelled copy is still written, and the device is cleaned as before.
        self.assertIn('"model": "whisper-test"', (self.tmp / "out.json").read_text())
        self.assertEqual(sorted(p.name for p in self.remote.iterdir()), [])

    def test_without_the_option_nothing_raw_is_written(self):
        r = self.run_probe()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse((self.tmp / "raw").exists())


    def names(self):
        return sorted(p.name for p in self.remote.iterdir())

    def test_the_app_runs_again_and_the_knobs_are_put_back(self):
        self.started.touch()  # the app is running before the driver
        (self.remote / "asr_model.txt").write_text("whisper-of-the-operator")
        (self.remote / "asr_hint.txt").write_text("their hint")
        (self.remote / "model.txt").write_text("lfm25-350m")
        r = self.run_probe()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # The probe ran this driver's model, not the operator's.
        self.assertEqual((self.tmp / "seen-model").read_text(), "whisper-test")
        self.assertEqual(self.names(), ["asr_hint.txt", "asr_model.txt", "model.txt"])
        self.assertEqual((self.remote / "asr_model.txt").read_text(), "whisper-of-the-operator")
        self.assertEqual((self.remote / "asr_hint.txt").read_text(), "their hint")
        self.assertTrue(self.started.exists(), "the app was running and must run again")

    def test_an_app_that_was_stopped_stays_stopped(self):
        r = self.run_probe()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(self.started.exists())

    def test_a_timeout_cleans_up_and_restores_too(self):
        self.started.touch()
        (self.remote / "asr_runs.txt").write_text("7")
        r = self.run_probe("--timeout", "1", PROBE_HANGS="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("timeout waiting for asr-result.json.done", r.stderr)
        self.assertEqual(self.names(), ["asr_runs.txt"])
        self.assertEqual((self.remote / "asr_runs.txt").read_text(), "7")
        self.assertTrue(self.started.exists())


if __name__ == "__main__":
    unittest.main()
