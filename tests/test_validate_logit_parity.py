#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/validate-logit-parity.sh leaves LocalState as it found it (#1042):
api.flag is not deleted, model.txt and prompt.txt are put back (or removed when
they were absent), its own dump files are removed, and the app is started again.

The console is a directory ($REMOTE = LocalState). curl and deploy.sh are stubs
that act on it; the comparison is a stub that returns $COMPARE_RC."""

import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

# The Device Portal file API and /health, as far as the script uses them.
CURL = """#!/usr/bin/env python3
import os, shutil, sys, urllib.parse
from pathlib import Path
remote = Path(os.environ["REMOTE"])
args = sys.argv[1:]
method, out, upload, url, write_code = "GET", None, None, None, False
i = 0
while i < len(args):
    a = args[i]
    if a == "-X":
        method = args[i + 1]; i += 2
    elif a == "-o":
        out = args[i + 1]; i += 2
    elif a == "-F":
        upload = args[i + 1].split("@", 1)[1].split(";", 1)[0]; method = "POST"; i += 2
    elif a == "-w":
        write_code = True; i += 2
    elif a in ("-H", "-D", "--max-time", "--connect-timeout"):
        i += 2
    elif a.startswith("-"):
        i += 1
    else:
        url = a; i += 1
if url is None:
    sys.exit(2)
if url.endswith("/health"):
    sys.exit(0 if (remote / "api.flag").exists() and Path(os.environ["STARTED"]).exists() else 7)
query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
name = (query.get("filename") or [None])[0]
code = "200"
if method == "POST":
    shutil.copy(upload, remote / Path(upload).name)
elif method == "DELETE":
    with open(os.environ["CALLS"], "a") as f:
        f.write("DELETE " + str(name) + "\\n")
    (remote / name).unlink(missing_ok=True)
elif name is None:
    print("Set-Cookie: CSRF-Token=t; path=/")
elif (remote / name).exists():
    if out:
        shutil.copy(remote / name, out)
else:
    code = "404"
if write_code:
    sys.stdout.write(code)
"""

# The app: a launch with logits.flag consumes it and writes the dump.
DEPLOY = """#!/usr/bin/env bash
echo "$*" >>"$CALLS"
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
fetch-file) [[ -e "$REMOTE/$3" ]] || exit 22; cp "$REMOTE/$3" "$4" ;;
upload-file) cp "$2" "$REMOTE/$(basename "$2")" ;;
delete-file) rm -f "${REMOTE:?}/${3:?}" ;;
stop-app) rm -f "$STARTED" ;;
start-app | restart-app)
    if [[ -e "$REMOTE/logits.flag" ]]; then
        rm -f "$REMOTE/logits.flag" "$STARTED"
        cp "$REMOTE/model.txt" "$SEEN_MODEL"
        if [[ "${DUMP_FAILS:-0}" == 0 ]]; then
            printf 'bin' >"$REMOTE/logits.bin"
            printf '{}' >"$REMOTE/logits.bin.json"
            printf 'ok' >"$REMOTE/logits.done"
        else
            printf 'fail' >"$REMOTE/logits.done"
        fi
    else
        touch "$STARTED"
    fi ;;
*) exit 2 ;;
esac
"""


class ValidateLogitParity(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        scripts = self.tmp / "scripts"
        scripts.mkdir()
        for name in (
            "validate-logit-parity.sh",
            "console-app-state.sh",
            "console-localstate-restore.sh",
        ):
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
        (scripts / "compare-logits.py").write_text(
            'import os, sys\nsys.exit(int(os.environ.get("COMPARE_RC", "0")))\n'
        )
        self._tool(scripts / "deploy.sh", DEPLOY)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self._tool(self.bin / "curl", CURL)
        self._tool(self.bin / "sleep", "#!/usr/bin/env bash\nexit 0\n")
        self.remote = self.tmp / "LocalState"
        self.remote.mkdir()
        self.golden = self.tmp / "golden.bin"
        self.golden.write_bytes(b"golden")
        Path(str(self.golden) + ".json").write_text('{"prompt": "The capital of France is"}')
        self.started = self.tmp / "started"
        self.started.touch()  # the app is running before the driver

    def _tool(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def run_driver(self, **env):
        full = dict(
            os.environ,
            PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            REMOTE=str(self.remote),
            CALLS=str(self.tmp / "calls"),
            STARTED=str(self.started),
            SEEN_MODEL=str(self.tmp / "seen-model"),
            XBOX_IP="console.test",
            XBOX_USER="u",
            XBOX_PASS="p",
            API_PORT="11434",  # given, so the helper does not read the headers
            CONSOLE_APP_HEALTH_TIMEOUT_S="4",
            **env,
        )
        full.pop("MODEL", None)
        return subprocess.run(
            ["bash", str(self.tmp / "scripts" / "validate-logit-parity.sh"), str(self.golden)],
            env=full,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def names(self):
        return sorted(p.name for p in self.remote.iterdir())

    def test_api_flag_model_and_prompt_survive_a_pass(self):
        (self.remote / "api.flag").write_text("enabled")
        (self.remote / "model.txt").write_text("lfm25-350m")
        (self.remote / "prompt.txt").write_text("the operator's prompt")
        r = self.run_driver()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("logit-parity: PASS", r.stdout)
        # The device ran the parity model, not the operator's.
        self.assertEqual((self.tmp / "seen-model").read_text(), "smollm2-360m-cpu-int4")
        self.assertEqual(self.names(), ["api.flag", "model.txt", "prompt.txt"])
        self.assertEqual((self.remote / "api.flag").read_text(), "enabled")
        self.assertEqual((self.remote / "model.txt").read_text(), "lfm25-350m")
        self.assertEqual((self.remote / "prompt.txt").read_text(), "the operator's prompt")
        self.assertNotIn("DELETE api.flag", (self.tmp / "calls").read_text())
        self.assertTrue(self.started.exists(), "the app was running and must run again")

    def test_files_that_were_absent_are_removed_again(self):
        r = self.run_driver()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.names(), [])
        self.assertTrue(self.started.exists())

    def test_a_failed_comparison_still_restores(self):
        (self.remote / "api.flag").write_text("enabled")
        (self.remote / "model.txt").write_text("lfm25-350m")
        r = self.run_driver(COMPARE_RC="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("logit-parity: FAIL", r.stdout)
        self.assertEqual(self.names(), ["api.flag", "model.txt"])
        self.assertEqual((self.remote / "model.txt").read_text(), "lfm25-350m")
        self.assertTrue(self.started.exists())

    def test_a_failed_dump_still_restores(self):
        (self.remote / "api.flag").write_text("enabled")
        (self.remote / "model.txt").write_text("lfm25-350m")
        r = self.run_driver(DUMP_FAILS="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.names(), ["api.flag", "model.txt"])
        self.assertTrue(self.started.exists())

    def test_raw_receipt_dir_keeps_the_marker_bytes(self):
        # The driver removes logits.done from the device; RAW_RECEIPT_DIR is the
        # only place its bytes survive (#1044).
        raw = self.tmp / "raw"
        r = self.run_driver(RAW_RECEIPT_DIR=str(raw))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((raw / "logits.done").read_bytes(), b"ok")
        self.assertEqual(self.names(), [])

    def test_an_app_that_was_stopped_stays_stopped(self):
        self.started.unlink()
        r = self.run_driver()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(self.started.exists())


if __name__ == "__main__":
    unittest.main()
