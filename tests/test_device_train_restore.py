#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""The device-train mode of scripts/validate-console-training.sh puts back what
it replaced (#1084): LocalState\\training\\dataset.jsonl and job.json as they
were, a base model it uploaded removed again, train.flag gone, and the app
started again if it was running.

The two functions are taken out of the script and run against stubs that log
every call; $STATE_<name> is what the console held before."""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "validate-console-training.sh"


def extract_fn(text, name):
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", text, re.S | re.M)
    if not match:
        raise AssertionError(f"{name} not found in {SCRIPT.name}")
    return match.group(0)


STUBS = r"""
set -uo pipefail
declare -A DEVICE_TRAIN_BEFORE=()
DEVICE_TRAIN_ACTIVE=0
DEPLOY=deploy PFN=pkg
log() { echo "$*" >>"$CALLS"; }
remote_file_state() { local v="STATE_${3//[.-]/_}"; echo "${!v}"; }
fetch_file() { log "fetch $3/$1"; printf 'old %s' "$1" >"$2"; }
upload_file() { log "upload $2/$3 <- $(cat "$1")"; return "${UPLOAD_RC:-0}"; }
delete_file() { log "delete ${2:-.}/$1"; }
console_app_state_capture() { log "capture"; }
console_app_state_restore() { log "app-restore"; return "${APP_RC:-0}"; }
"""


class DeviceTrainRestore(unittest.TestCase):
    def run_fns(self, body, **env):
        text = SCRIPT.read_text()
        script = (
            STUBS
            + extract_fn(text, "device_train_remember")
            + extract_fn(text, "device_train_restore")
            + body
        )
        with tempfile.TemporaryDirectory() as tmp:
            calls = Path(tmp) / "calls"
            calls.touch()
            full = dict(os.environ, CALLS=str(calls), TMPDIR_LOCAL=tmp, **env)
            r = subprocess.run(["bash", "-c", script], env=full, capture_output=True, text=True)
            return r, calls.read_text().splitlines()

    def test_files_that_were_there_are_put_back(self):
        r, calls = self.run_fns(
            "device_train_remember; device_train_restore; echo rc=$?",
            STATE_base_f16_gguf="present",
            STATE_dataset_jsonl="present",
            STATE_job_json="present",
        )
        self.assertIn("rc=0", r.stdout, r.stderr)
        self.assertEqual(
            calls,
            [
                "capture",
                "fetch training/dataset.jsonl",
                "fetch training/job.json",
                "delete ./train.flag",
                "upload training/dataset.jsonl <- old dataset.jsonl",
                "upload training/job.json <- old job.json",
                "app-restore",
            ],
        )

    def test_files_that_were_absent_are_removed_base_model_included(self):
        r, calls = self.run_fns(
            "device_train_remember; device_train_restore; echo rc=$?",
            STATE_base_f16_gguf="absent",
            STATE_dataset_jsonl="absent",
            STATE_job_json="absent",
        )
        self.assertIn("rc=0", r.stdout, r.stderr)
        self.assertEqual(
            calls,
            [
                "capture",
                "delete ./train.flag",
                "delete training/dataset.jsonl",
                "delete training/job.json",
                "delete training/base-f16.gguf",
                "app-restore",
            ],
        )

    def test_an_unreadable_listing_deletes_nothing_and_fails(self):
        r, calls = self.run_fns(
            "device_train_remember; device_train_restore; echo rc=$?",
            STATE_base_f16_gguf="unknown",
            STATE_dataset_jsonl="unknown",
            STATE_job_json="present",
        )
        self.assertIn("rc=1", r.stdout, r.stderr)
        self.assertNotIn("delete training/dataset.jsonl", calls)
        self.assertNotIn("delete training/base-f16.gguf", calls)
        self.assertIn("dataset.jsonl", r.stderr)
        self.assertIn("app-restore", calls)

    def test_restore_runs_once_and_not_without_a_run(self):
        r, calls = self.run_fns("device_train_restore; echo rc=$?")
        self.assertIn("rc=0", r.stdout, r.stderr)
        self.assertEqual(calls, [])
        r, calls = self.run_fns(
            "device_train_remember; device_train_restore; device_train_restore; echo rc=$?",
            STATE_base_f16_gguf="present",
            STATE_dataset_jsonl="absent",
            STATE_job_json="absent",
        )
        self.assertEqual(calls.count("app-restore"), 1)

    def test_a_failed_app_start_fails_the_restore(self):
        r, _ = self.run_fns(
            "device_train_remember; device_train_restore; echo rc=$?",
            STATE_base_f16_gguf="present",
            STATE_dataset_jsonl="absent",
            STATE_job_json="absent",
            APP_RC="1",
        )
        self.assertIn("rc=1", r.stdout, r.stderr)

    def test_the_mode_and_the_exit_trap_both_restore(self):
        text = SCRIPT.read_text()
        self.assertIn("device_train_restore", extract_fn(text, "validate_device_train"))
        self.assertIn("device_train_restore", extract_fn(text, "training_exit"))


if __name__ == "__main__":
    unittest.main()
