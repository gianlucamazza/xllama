#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/console-app-state.sh: a headless driver leaves the app as it found it."""

import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts" / "console-app-state.sh"

DEPLOY = """#!/usr/bin/env bash
echo "$*" >>"$CALLS"
case "$1" in
is-running)
    n=$(($(cat "$RCOUNT" 2>/dev/null || echo 0) + 1))
    echo "$n" >"$RCOUNT"
    # RUNNING_FOR: a headless process still exiting for the first N checks.
    [[ "${RUNNING:-1}" == 1 ]] || ((n <= ${RUNNING_FOR:-0})) ;;
list-localstate) echo "{\\"Items\\":[${ITEMS:-}]}" ;;
start-app) [[ "${FAIL_START:-0}" == 0 ]] ;;
stop-app) ;;
*) exit 2 ;;
esac
"""

# Answers /health only from the Nth call on.
CURL = """#!/usr/bin/env bash
echo "curl $*" >>"$CALLS"
n=$(($(cat "$COUNT" 2>/dev/null || echo 0) + 1))
echo "$n" >"$COUNT"
((n >= ${HEALTH_AFTER:-1})) || exit 7
echo '{"status":"ok"}'
"""

DRIVER = """#!/usr/bin/env bash
set -euo pipefail
source "$HELPER"
console_app_state_capture "$DEPLOY_BIN" package
cleanup() { echo cleanup >>"$CALLS"; }
trap 'console_app_state_finish "$?" cleanup' EXIT
"$DEPLOY_BIN" stop-app package
exit "${DRIVER_RC:-0}"
"""

API_FLAG = '{"Name":"api.flag"}'


class ConsoleAppStateTests(unittest.TestCase):
    def run_driver(self, **env):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name, body in (("deploy.sh", DEPLOY), ("curl", CURL), ("driver.sh", DRIVER)):
                (work / name).write_text(textwrap.dedent(body))
                (work / name).chmod(0o755)
            (work / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (work / "sleep").chmod(0o755)
            calls = work / "calls"
            calls.touch()
            result = subprocess.run(
                [str(work / "driver.sh")], capture_output=True, text=True,
                env=dict(os.environ, PATH=f"{work}:{os.environ['PATH']}", HELPER=str(HELPER),
                         DEPLOY_BIN=str(work / "deploy.sh"), CALLS=str(calls),
                         COUNT=str(work / "count"), RCOUNT=str(work / "rcount"),
                         XBOX_IP="192.0.2.1", API_PORT="11434",
                         **{"CONSOLE_APP_HEALTH_TIMEOUT_S": "20", **{k: str(v) for k, v in env.items()}}))
            return result, calls.read_text().splitlines()

    def test_running_app_with_the_api_is_started_again_and_waited_for(self):
        result, calls = self.run_driver(ITEMS=API_FLAG, HEALTH_AFTER=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls.count("start-app package"), 1)
        self.assertEqual(sum(c.startswith("curl ") for c in calls), 3)
        self.assertIn("http://192.0.2.1:11434/health", " ".join(calls))
        self.assertLess(calls.index("stop-app package"), calls.index("start-app package"))
        # The driver's own cleanup runs first, the restore last.
        self.assertLess(calls.index("cleanup"), calls.index("start-app package"))

    def test_running_app_without_the_api_is_started_and_not_polled(self):
        result, calls = self.run_driver(ITEMS="")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls.count("start-app package"), 1)
        self.assertFalse(any(c.startswith("curl ") for c in calls))

    def test_an_app_that_was_not_running_stays_stopped(self):
        result, calls = self.run_driver(RUNNING=0, ITEMS=API_FLAG)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("start-app package", calls)

    def test_a_failed_driver_still_restores_and_keeps_its_status(self):
        result, calls = self.run_driver(ITEMS=API_FLAG, DRIVER_RC=3)
        self.assertEqual(result.returncode, 3)
        self.assertEqual(calls.count("start-app package"), 1)

    def test_a_restore_that_fails_fails_a_successful_driver(self):
        for env, text in (({"FAIL_START": 1}, "could not start"),
                          ({"ITEMS": API_FLAG, "HEALTH_AFTER": 10**6, "CONSOLE_APP_HEALTH_TIMEOUT_S": 1},
                           "did not answer")):
            with self.subTest(env=env):
                result, _ = self.run_driver(**env)
                self.assertEqual(result.returncode, 1)
                self.assertIn(text, result.stderr)
        # A driver that already failed keeps its own status.
        result, _ = self.run_driver(FAIL_START=1, DRIVER_RC=5)
        self.assertEqual(result.returncode, 5)


ENSURE = """#!/usr/bin/env bash
source "$HELPER"
console_app_ensure_running "$DEPLOY_BIN" package
"""


class EnsureRunningTests(ConsoleAppStateTests):
    """The end-of-slot step: the app is running and, with the API on, answers."""

    def run_ensure(self, **env):
        global DRIVER
        saved = DRIVER
        DRIVER = ENSURE
        try:
            return self.run_driver(**env)
        finally:
            DRIVER = saved

    def test_a_headless_process_still_exiting_is_waited_for_then_the_app_is_started(self):
        # The probe's process is still alive at the first checks, then exits.
        result, calls = self.run_ensure(RUNNING=0, RUNNING_FOR=2, ITEMS="")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls.count("start-app package"), 1)
        self.assertGreaterEqual(calls.count("is-running package"), 3)
        self.assertLess(max(i for i, c in enumerate(calls) if c == "is-running package"),
                        calls.index("start-app package"))

    def test_with_the_api_on_it_waits_for_health_after_the_start(self):
        result, calls = self.run_ensure(RUNNING=0, RUNNING_FOR=1, ITEMS=API_FLAG, HEALTH_AFTER=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls.count("start-app package"), 1)
        self.assertLess(calls.index("start-app package"),
                        max(i for i, c in enumerate(calls) if c.startswith("curl ")))

    def test_an_app_that_already_answers_is_left_alone(self):
        result, calls = self.run_ensure(ITEMS=API_FLAG, HEALTH_AFTER=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("start-app package", calls)
        self.assertNotIn("is-running package", calls)

    def test_a_failed_start_or_no_answer_fails(self):
        for env, text in (({"RUNNING": 0, "FAIL_START": 1}, "could not start"),
                          ({"RUNNING": 0, "ITEMS": API_FLAG, "HEALTH_AFTER": 10**6,
                            "CONSOLE_APP_HEALTH_TIMEOUT_S": 1}, "did not answer")):
            with self.subTest(env=env):
                result, _ = self.run_ensure(**env)
                self.assertEqual(result.returncode, 1)
                self.assertIn(text, result.stderr)


class DriverCoverageTests(unittest.TestCase):
    def test_every_driver_that_runs_a_headless_flag_restores_the_app(self):
        """A flag-driven run replaces the UI process. A new driver that forgets
        the helper leaves the console on Dev Home, which is how this was found."""
        uploads = [p for p in sorted((ROOT / "scripts").glob("bench-*.sh"))
                   if re.search(r"\b[\w-]+\.flag\b", p.read_text())
                   and re.search(r"start-app|restart_app|taskmanager/app", p.read_text())]
        self.assertGreaterEqual(len(uploads), 9)
        for path in uploads:
            text = path.read_text()
            with self.subTest(driver=path.name):
                self.assertIn("console-app-state.sh", text)
                self.assertIn("console_app_state_capture", text)
                self.assertRegex(text, r"trap 'console_app_state_finish \"\$\?\"")


if __name__ == "__main__":
    unittest.main()
