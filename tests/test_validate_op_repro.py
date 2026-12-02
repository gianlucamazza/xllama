#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/validate-op-repro.sh leaves LocalState and the app as it found them
(#1084): its repro files are removed on every exit and an app that was running
runs again. RAW_RECEIPT_DIR keeps each variant's repro.done as fetched.

The console is a directory ($REMOTE = LocalState). curl is the stub of
test_validate_logit_parity.py; deploy.sh is a stub whose headless launch
reports $DEVICE_SAYS in repro.done, or nothing when it is empty."""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_validate_logit_parity import CURL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

DEPLOY = """#!/usr/bin/env bash
case "$1" in
pfn) echo "Pkg_1.0.0.0_x64__test" ;;
is-running) [[ -e "$STARTED" ]] ;;
list-localstate)
    items=""
    for f in "$REMOTE"/*; do
        [[ -e "$f" ]] || continue
        items="${items:+$items,}{\\"Name\\":\\"$(basename "$f")\\"}"
    done
    echo "{\\"Items\\":[$items]}" ;;
stop-app) rm -f "$STARTED" ;;
start-app | restart-app)
    if [[ -e "$REMOTE/oprepro.flag" ]]; then
        rm -f "$REMOTE/oprepro.flag" "$STARTED"
        [[ -z "$DEVICE_SAYS" ]] || printf '%s' "$DEVICE_SAYS" >"$REMOTE/repro.done"
    else
        touch "$STARTED"
    fi ;;
*) exit 2 ;;
esac
"""


class ValidateOpRepro(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        scripts = self.tmp / "scripts"
        scripts.mkdir()
        for name in ("validate-op-repro.sh", "console-app-state.sh", "lan-api-defaults.sh"):
            shutil.copy(SCRIPTS / name, scripts / name)
        (scripts / "wdp-curl-auth.sh").write_text(
            textwrap.dedent(
                """\
                wdp_base_url() { echo "https://console.test:11443"; }
                wdp_setup_curl_auth() { CURL_AUTH=(-s); }
                wdp_curl_auth_cleanup() { :; }
                """
            )
        )
        self._tool(scripts / "deploy.sh", DEPLOY)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self._tool(self.bin / "curl", CURL)
        self._tool(self.bin / "sleep", "#!/usr/bin/env bash\nexit 0\n")
        self.remote = self.tmp / "LocalState"
        self.remote.mkdir()
        self.repro = self.tmp / "op-repro"
        (self.repro / "layernorm").mkdir(parents=True)
        (self.repro / "layernorm" / "repro.onnx").write_bytes(b"onnx")
        (self.repro / "layernorm" / "repro-input.bin").write_bytes(b"\0" * 8)
        self.started = self.tmp / "started"
        self.started.touch()  # the app is running before the driver

    def _tool(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def run_driver(self, device_says, **env):
        full = dict(
            os.environ,
            PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            REMOTE=str(self.remote),
            CALLS=str(self.tmp / "calls"),
            STARTED=str(self.started),
            DEVICE_SAYS=device_says,
            XBOX_IP="console.test",
            XBOX_USER="u",
            XBOX_PASS="p",
            API_PORT="11434",
            CONSOLE_APP_HEALTH_TIMEOUT_S="4",
            **env,
        )
        return subprocess.run(
            ["bash", str(self.tmp / "scripts" / "validate-op-repro.sh"), str(self.repro)],
            env=full,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def names(self):
        return sorted(p.name for p in self.remote.iterdir())

    def test_a_device_error_leaves_nothing_behind_and_the_app_running(self):
        (self.remote / "api.flag").write_text("enabled")
        (self.remote / "model.txt").write_text("lfm25-350m")
        r = self.run_driver("error:kernel refused")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("device reported: error:kernel refused", r.stdout)
        self.assertEqual(self.names(), ["api.flag", "model.txt"])
        self.assertTrue(self.started.exists(), "the app was running and must run again")

    def test_a_marker_that_never_appears_restores_too(self):
        r = self.run_driver("")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("repro.done never appeared", r.stdout)
        self.assertEqual(self.names(), [])
        self.assertTrue(self.started.exists())

    def test_an_app_that_was_stopped_stays_stopped(self):
        self.started.unlink()
        r = self.run_driver("error:x")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.names(), [])
        self.assertFalse(self.started.exists())

    def test_raw_receipt_dir_keeps_each_variants_marker(self):
        raw = self.tmp / "raw"
        r = self.run_driver("error:kernel refused", RAW_RECEIPT_DIR=str(raw))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual((raw / "layernorm-repro.done").read_bytes(), b"error:kernel refused")


if __name__ == "__main__":
    unittest.main()
