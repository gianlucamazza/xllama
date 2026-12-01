#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""One home for stopping and starting the app on the console (#964).

scripts/deploy.sh owns the Device Portal task-manager requests: the stop takes
the package full name base64-encoded, and a raw name is refused with HTTP 400
while the app keeps running (measured on a Series S, 1 December 2026). No other
script builds that request.
"""

import base64
import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

# A Device Portal that answers the task-manager requests as the console does.
CURL = """#!/usr/bin/env bash
printf '%s\\n' "$*" >>"$CALLS"
method=GET
url=""
want_code=0
prev=""
for a in "$@"; do
    [[ "$prev" == -X ]] && method="$a"
    [[ "$a" == -w ]] && want_code=1
    [[ "$a" == http* ]] && url="$a"
    prev="$a"
done
code=200
body=""
if [[ "$url" == *taskmanager/app\\?package=* && "$method" == DELETE ]]; then
    case "${STOP_ANSWER:-ok}" in
    ok) ;;
    not-running) code=400; body='{"ErrorMessage":"Failed to terminate the application."}' ;;
    refused) code=400; body='{"ErrorMessage":"Failed to decode expected base64 encoded parameter: package"}' ;;
    esac
elif [[ "$url" == *taskmanager/app\\?appid=* && "${START_ANSWER:-ok}" != ok ]]; then
    code=400
    body='{"ErrorMessage":"Failed to launch the application."}'
fi
printf '%s' "$body"
((want_code)) && printf '\\n%s' "$code"
exit 0
"""

PFN = "GianlucaMazza.xllama_1.12.0.1_x64__pj67f1fcj4n14"


class RestartAppTests(unittest.TestCase):
    def run_deploy(self, *args, **env):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "curl").write_text(textwrap.dedent(CURL))
            (work / "curl").chmod(0o755)
            (work / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (work / "sleep").chmod(0o755)
            calls = work / "calls"
            calls.touch()
            result = subprocess.run(
                [str(SCRIPTS / "deploy.sh"), *args], capture_output=True, text=True, cwd=work,
                timeout=60,
                env=dict(os.environ, PATH=f"{work}:{os.environ['PATH']}", CALLS=str(calls),
                         TMPDIR=str(work), XBOX_IP="192.0.2.1", XBOX_USER="u", XBOX_PASS="p",
                         **env))
            return result, calls.read_text().splitlines()

    @staticmethod
    def stops(calls):
        return [c for c in calls if "taskmanager/app?package=" in c]

    @staticmethod
    def starts(calls):
        return [c for c in calls if "taskmanager/app?appid=" in c]

    def test_restart_stops_with_the_encoded_name_and_then_starts(self):
        result, calls = self.run_deploy("restart-app", PFN)
        self.assertEqual(result.returncode, 0, result.stderr)
        stops, starts = self.stops(calls), self.starts(calls)
        self.assertEqual((len(stops), len(starts)), (1, 1))
        encoded = base64.b64encode(PFN.encode()).decode()
        self.assertIn(f"package={encoded}", stops[0])
        self.assertNotIn(f"package={PFN}", stops[0])
        self.assertLess(calls.index(stops[0]), calls.index(starts[0]))

    def test_an_app_that_was_not_running_is_started(self):
        result, calls = self.run_deploy("restart-app", PFN, STOP_ANSWER="not-running")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.starts(calls)), 1)

    def test_a_refused_stop_fails_and_sends_no_start(self):
        result, calls = self.run_deploy("restart-app", PFN, STOP_ANSWER="refused")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stop-app rejected", result.stderr)
        self.assertEqual(self.starts(calls), [])

    def test_a_failed_start_fails(self):
        result, _ = self.run_deploy("restart-app", PFN, START_ANSWER="refused")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("start-app returned HTTP 400", result.stderr)


class SingleHomeTests(unittest.TestCase):
    def test_no_other_script_builds_a_task_manager_request(self):
        offenders = sorted(
            path.name for path in SCRIPTS.iterdir()
            if path.is_file() and path.name != "deploy.sh"
            and "api/taskmanager/app" in path.read_text(encoding="utf-8", errors="replace"))
        self.assertEqual(offenders, [], "stop and start the app through scripts/deploy.sh")

    def test_no_script_silences_the_message_of_a_stop_it_tolerates(self):
        # A cleanup may go on after a failed stop (`|| true`), but deploy.sh's
        # message on stderr must stay visible: silenced and ignored together is
        # how the refused stop went unnoticed.
        pattern = re.compile(r"(stop-app|restart-app)[^\n]*2>(&1|/dev/null)[^\n]*\|\|\s*true")
        offenders = sorted(
            path.name for path in SCRIPTS.glob("*.sh")
            if pattern.search(path.read_text(encoding="utf-8", errors="replace")))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
