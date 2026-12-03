#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/console-headless-run.sh: stale artifacts, the bounded wait, no-clobber
writes (#930), and the curl time limit of scripts/deploy.sh."""

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
HELPER = SCRIPTS / "console-headless-run.sh"
APP_STATE = SCRIPTS / "console-app-state.sh"
REAL_SLEEP = shutil.which("sleep")

# The console: $REMOTE is LocalState. The completion marker appears on the
# DONE_AFTER-th poll for it.
DEPLOY = """#!/usr/bin/env bash
echo "$*" >>"$CALLS"
case "$1" in
is-running) exit 1 ;;
list-localstate)
    [[ "${BROKEN_LISTING:-0}" == 0 ]] || { echo "<html>"; exit 0; }
    items=""
    for f in "$REMOTE"/*; do
        [[ -e "$f" ]] || continue
        items="${items:+$items,}{\\"Name\\":\\"$(basename "$f")\\"}"
    done
    echo "{\\"Items\\":[$items]}" ;;
delete-file) [[ "${STUCK:-}" == "$3" ]] || rm -f "${REMOTE:?}/${3:?}" ;;
start-app) touch "$STARTED" ;;
fetch-file)
    [[ "${HANG_FETCH:-0}" == 0 ]] || exec "$REAL_SLEEP" 30
    if [[ "$3" == *.done && -e "$STARTED" ]]; then
        n=$(($(cat "$COUNT" 2>/dev/null || echo 0) + 1))
        echo "$n" >"$COUNT"
        if ((n >= ${DONE_AFTER:-1})); then echo done >"$REMOTE/$3"; fi
    fi
    [[ -e "$REMOTE/$3" ]] || exit 22
    cp "$REMOTE/$3" "$4" ;;
get-log) echo "first log line"; echo "last log line" ;;
stop-app)
    if [[ -e "$STARTED" ]]; then
        [[ "${HANG_STOP:-0}" == 0 ]] || exec "$REAL_SLEEP" 30
        [[ "${FAIL_STOP:-0}" == 0 ]] || exit 1
    fi ;;
*) exit 2 ;;
esac
"""

DRIVER = """#!/usr/bin/env bash
set -euo pipefail
source "$APP_STATE"
source "$HELPER"
console_app_state_capture "$DEPLOY_BIN" package
trap 'console_app_state_finish "$?"' EXIT
"$DEPLOY_BIN" stop-app package
console_headless_clear "probe result or completion marker" probe-result.csv probe-result.csv.done
echo "log_present=$CONSOLE_HEADLESS_LOG_PRESENT"
"$DEPLOY_BIN" start-app package
echo result >"$REMOTE/probe-result.csv"
console_headless_wait probe-result.csv.done "$WORK/done" "${TIMEOUT_S:-5}" 1 ${CONTEXT:+"$CONTEXT"}
echo "marker=$(cat "$WORK/done")"
"$DEPLOY_BIN" fetch-file package probe-result.csv "$WORK/r.csv"
console_headless_write "${FORCE:-0}" "$OUT" <"$WORK/r.csv"
echo "Wrote $OUT"
"""


class Run:
    def __init__(self, result, calls, out, seconds):
        self.returncode, self.stdout, self.stderr = result.returncode, result.stdout, result.stderr
        self.calls, self.out, self.seconds = calls, out, seconds


class ConsoleHeadlessRunTests(unittest.TestCase):
    def run_driver(self, remote=(), out=None, **env):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name, body in (("deploy.sh", DEPLOY), ("driver.sh", DRIVER)):
                (work / name).write_text(textwrap.dedent(body))
                (work / name).chmod(0o755)
            (work / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (work / "sleep").chmod(0o755)
            (work / "remote").mkdir()
            for name in remote:
                (work / "remote" / name).write_text("previous run\n")
            calls, out_file = work / "calls", work / "out.csv"
            calls.touch()
            if out is not None:
                out_file.write_text(out)
            started = time.monotonic()
            result = subprocess.run(
                [str(work / "driver.sh")], capture_output=True, text=True, timeout=60,
                env=dict(os.environ, PATH=f"{work}:{os.environ['PATH']}", HELPER=str(HELPER),
                         APP_STATE=str(APP_STATE), DEPLOY_BIN=str(work / "deploy.sh"),
                         CALLS=str(calls), COUNT=str(work / "count"), REMOTE=str(work / "remote"),
                         STARTED=str(work / "started"), WORK=str(work), OUT=str(out_file),
                         REAL_SLEEP=REAL_SLEEP, XBOX_IP="192.0.2.1",
                         **{k: str(v) for k, v in env.items()}))
            return Run(result, calls.read_text().splitlines(),
                       out_file.read_text() if out_file.exists() else None,
                       time.monotonic() - started)

    def test_marker_that_appears_is_fetched_and_the_artifact_written(self):
        run = self.run_driver(DONE_AFTER=3)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Waiting for probe-result.csv.done (timeout 5s) ...", run.stdout)
        self.assertIn("marker=done", run.stdout)
        self.assertIn("log_present=0", run.stdout)
        self.assertEqual(run.out, "result\n")
        self.assertEqual(sum(c.startswith("fetch-file package probe-result.csv.done") for c in run.calls), 3)
        # Only the driver's own stop: a run that completed is not stopped again.
        self.assertEqual(run.calls.count("stop-app package"), 1)
        self.assertNotIn("get-log", run.calls)
        deletes = [i for i, c in enumerate(run.calls) if c.startswith("delete-file")]
        self.assertEqual([run.calls[i].split()[-1] for i in deletes],
                         ["probe-result.csv", "probe-result.csv.done"])
        self.assertLess(max(deletes), run.calls.index("start-app package"))

    def test_timeout_prints_the_log_tail_stops_the_app_and_fails(self):
        run = self.run_driver(DONE_AFTER=10**9, TIMEOUT_S=1)
        self.assertEqual(run.returncode, 1)
        self.assertIn("timeout waiting for probe-result.csv.done\n", run.stderr)
        self.assertIn("last log line", run.stdout)
        self.assertIsNone(run.out)
        # The driver's stop before the launch, and the helper's after the timeout.
        self.assertEqual(run.calls.count("stop-app package"), 2)
        self.assertEqual(run.calls[-2:], ["get-log package", "stop-app package"])
        self.assertNotIn("could not stop", run.stderr)

    def test_timeout_message_names_the_context(self):
        run = self.run_driver(DONE_AFTER=10**9, TIMEOUT_S=1, CONTEXT="sequence copy-first")
        self.assertEqual(run.returncode, 1)
        self.assertIn("timeout waiting for probe-result.csv.done (sequence copy-first)\n", run.stderr)

    def test_fetch_that_hangs_is_cut_at_the_deadline(self):
        run = self.run_driver(HANG_FETCH=1, TIMEOUT_S=2)
        self.assertEqual(run.returncode, 1)
        self.assertIn("timeout waiting for probe-result.csv.done", run.stderr)
        # The stub's fetch sleeps 30 s; the deadline is 2 s.
        self.assertLess(run.seconds, 15)
        self.assertEqual(run.calls.count("stop-app package"), 2)
        self.assertEqual(sum(c.startswith("fetch-file") for c in run.calls), 1)

    def test_stop_that_fails_or_hangs_after_the_timeout_is_reported(self):
        for env in ({"FAIL_STOP": 1}, {"HANG_STOP": 1, "CONSOLE_HEADLESS_GRACE_S": 1}):
            with self.subTest(env=env):
                run = self.run_driver(DONE_AFTER=10**9, TIMEOUT_S=1, **env)
                self.assertEqual(run.returncode, 1)
                self.assertIn("could not stop the app after the timeout; stop it by hand", run.stderr)
                self.assertLess(run.seconds, 15)

    def test_stale_marker_is_deleted_before_the_launch(self):
        run = self.run_driver(remote=("probe-result.csv.done", "probe-result.csv", "xllama.log"),
                              DONE_AFTER=2)
        self.assertEqual(run.returncode, 0, run.stderr)
        # The wait did not end on the previous run's marker.
        self.assertIn("marker=done", run.stdout)
        self.assertNotIn("previous run", run.stdout)
        self.assertEqual(run.out, "result\n")
        self.assertIn("log_present=1", run.stdout)

    def test_stale_artifact_that_cannot_be_deleted_aborts_before_the_launch(self):
        for name in ("probe-result.csv.done", "probe-result.csv"):
            with self.subTest(stuck=name):
                run = self.run_driver(remote=(name,), STUCK=name)
                self.assertEqual(run.returncode, 1)
                self.assertIn("stale probe result or completion marker", run.stderr)
                self.assertIn(name, run.stderr)
                self.assertNotIn("start-app package", run.calls)
                self.assertFalse(any(c.startswith("fetch-file") for c in run.calls))
                self.assertIsNone(run.out)

    def test_listing_that_cannot_be_read_aborts_before_the_launch(self):
        run = self.run_driver(BROKEN_LISTING=1)
        self.assertEqual(run.returncode, 1)
        self.assertIn("could not list LocalState", run.stderr)
        self.assertNotIn("start-app package", run.calls)

    def test_existing_artifact_is_replaced_only_with_force(self):
        run = self.run_driver(out="recorded\n")
        self.assertEqual(run.returncode, 1)
        self.assertIn("refusing to replace", run.stderr)
        self.assertIn("Pass --force", run.stderr)
        self.assertEqual(run.out, "recorded\n")
        self.assertNotIn("Wrote", run.stdout)
        run = self.run_driver(out="recorded\n", FORCE=1)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.out, "result\n")


class DriverCoverageTests(unittest.TestCase):
    def test_every_driver_that_waits_on_a_marker_uses_the_helper(self):
        """A driver with its own wait loop is how a timeout left the headless app
        running in every driver but one (#930)."""
        drivers = [p for p in sorted(SCRIPTS.glob("bench-*.sh"))
                   if re.search(r"\.done\b", p.read_text())]
        self.assertGreaterEqual(len(drivers), 10)
        for path in drivers:
            text = path.read_text()
            with self.subTest(driver=path.name):
                self.assertIn('source "${SCRIPT_DIR}/console-headless-run.sh"', text)
                # Stale artifacts are cleared and checked before each launch.
                self.assertRegex(text, r"(?m)^\s*console_headless_clear ")
                # The shared wait, or a loop of the helper's bounded fetch that
                # stops the app through the helper.
                if not re.search(r"\bconsole_headless_wait ", text):
                    self.assertRegex(text, r"\bconsole_headless_fetch ")
                    self.assertRegex(text, r"\bconsole_headless_stop\b")
                # No marker is polled outside the helper.
                self.assertNotRegex(text, r"fetch-file[^\n]*\.done")
                self.assertNotRegex(text, r"filename=[\w.-]*\.done")

    def test_drivers_with_a_force_rule_write_no_clobber(self):
        for name in ("bench-d3d12-selftest.sh", "bench-d3d12-fault.sh", "bench-d3d12-queues.sh",
                     "bench-gpustep.sh"):
            text = (SCRIPTS / name).read_text()
            with self.subTest(driver=name):
                self.assertIn("--force", text)
                self.assertRegex(text, r'console_headless_write "\$FORCE" ')
                self.assertNotIn("noclobber", text)


# A console for the real drivers. $REMOTE is LocalState; a launch consumes each
# flag there and writes its result and marker. Sourced by both stubs below.
CONSOLE = """
launch() {
    echo launch >>"$CALLS"
    local flag name result
    for flag in "${REMOTE:?}"/*.flag; do
        [[ -e "$flag" ]] || continue
        name=$(basename "$flag" .flag)
        [[ "$name" != api ]] || continue # the app does not consume api.flag
        cp "$flag" "$REMOTE/../seen-$name.flag" # what the app read from it
        rm -f "$flag"
        result="$name-result.csv"
        if [[ "$name" == bench && -e "$REMOTE/bench_turns.txt" ]]; then result=bench-kv-result.csv; fi
        [[ "${HANG:-}" != "$name" ]] || continue
        if [[ "${STALL:-}" == "$name" ]]; then echo stalled >"$REMOTE/inference-stall.txt"; continue; fi
        cp "$RESULTS/$result" "$REMOTE/$result"
        # A process that was killed leaves its rows and no marker.
        [[ "${KILLED:-}" != "$name" ]] || continue
        echo done >"$REMOTE/$result.done"
    done
}
"""

SIM_DEPLOY = """#!/usr/bin/env bash
source "$(dirname "$0")/console-sim.sh"
case "$1" in
pfn) echo package; exit 0 ;;
esac
echo "deploy $*" >>"$CALLS"
case "$1" in
is-running) exit 1 ;;
list-localstate)
    items=""
    for f in "$REMOTE"/*; do
        [[ -e "$f" ]] || continue
        items="${items:+$items,}{\\"Name\\":\\"$(basename "$f")\\"}"
    done
    echo "{\\"Items\\":[$items]}" ;;
upload-file) cp "$2" "$REMOTE/${5:-$(basename "$2")}" ;;
delete-file) [[ "${STUCK:-}" == "$3" ]] || rm -f "${REMOTE:?}/${3:?}" ;;
start-app) launch ;;
restart-app) launch ;;
stop-app) ;;
fetch-file) [[ -e "$REMOTE/$3" ]] || exit 22; cp "$REMOTE/$3" "$4" ;;
get-log) echo "last log line" ;;
*) exit 2 ;;
esac
"""

# The Device Portal calls the drivers make with their own curl.
SIM_CURL = """#!/usr/bin/env bash
source "$(dirname "$0")/console-sim.sh"
method=GET out="" url="" form="" status=0
while (($#)); do
    case "$1" in
    -X) method="$2"; shift ;;
    -o) out="$2"; shift ;;
    -F) form="$2"; method=POST; shift ;;
    -d) method=POST; shift ;;
    -w) status=1; shift ;;
    -H | -K | -D | --connect-timeout | --max-time) shift ;;
    http*) url="$1" ;;
    esac
    shift
done
name=$(sed -n 's/.*[?&]filename=\\([^&]*\\).*/\\1/p' <<<"$url")
case "$method $url" in
"POST "*/filesystem/apps/file\\?*)
    src="${form#file=@}"
    src="${src%%;*}"
    as=$(sed -n 's/.*;filename=\\([^;]*\\).*/\\1/p' <<<"$form")
    if [[ "$url" != *models* ]]; then cp "$src" "$REMOTE/${as:-$(basename "$src")}"; fi ;;
"GET "*/filesystem/apps/file\\?*)
    if [[ -e "$REMOTE/$name" ]]; then
        if [[ -n "$out" ]]; then cp "$REMOTE/$name" "$out"; else cat "$REMOTE/$name"; fi
    else
        exit 22
    fi ;;
"DELETE "*/filesystem/apps/file\\?*) rm -f "${REMOTE:?}/${name:?}" ;;
*/taskmanager/app\\?*)
    # Stop and start belong to deploy.sh (#964); a driver must not build them.
    echo "task-manager request outside deploy.sh: $url" >&2
    exit 2 ;;
esac
if ((status)); then printf '\\n200'; fi
exit 0
"""

BENCH_HEADER = ("model,quant,backend,n_ctx,n_threads,prompt_tok_s,decode_tok_s,peak_ws_mb,load_ms,"
                "gpu_mem_mb,gpu_budget_mb,n_prompt_tok,n_gen_tok,max_length,host,date,run_index,"
                "prefill_ms,ttft_ms,itl_p50_ms,itl_p95_ms,itl_p99_ms,d3d12_prefill_dispatches,"
                "d3d12_prefill_submissions,d3d12_decode_dispatches,d3d12_decode_submissions")
BENCH_ROW = ("fixture-model,q4,cpu,4096,0,100.0,10.0,500,1000,0,0,512,64,576,"
             "xbox-series-s-declared,2026-01-01T00:00:00Z,1,5000.0,5100.0,90,95,99,0,0,0,0")
RESULTS = {
    "gpubw-result.csv": "pattern,gbs\nseq,40.0\n",
    "gpugemv-result.csv": "n,k,gbs\n1,2,3.0\n",
    "gpustep-result.csv": "mode,tok_s\r\nheadless,10.0\r\n",
    "gpustep-inproc-result.csv": "mode,tok_s\r\ninproc,9.0\r\n",
    "diskbw-result.csv": "pattern,threads,unbuffered,read_gbs_first\nrnd,1,0,2.0\n",
    "ramceil-result.csv": "committed_mb,ws_mb,avail_mb,a,b,ok\n128,130,5000,0,0,1\n256,260,4800,0,0,1\n",
    "bench-kv-result.csv": "model,prefill1_ms\nfixture-model,12.0\n",
    "bench-result.csv": BENCH_HEADER + "\n" + BENCH_ROW + "\n",
}
GPUSTEP_ARTIFACT = "mode,tok_s\nheadless,10.0\ninproc,9.0\n"
STALE = "left by the previous run\n"


class DriverRun:
    def __init__(self, result, calls, out, remote):
        self.returncode, self.stdout, self.stderr = result.returncode, result.stdout, result.stderr
        self.calls, self.out, self.remote = calls, out, remote

    def count(self, call):
        return sum(c == call for c in self.calls)


class DriverSmokeTests(unittest.TestCase):
    """Each driver against a stub console: the run, a marker left by the run
    before it, and a marker that never arrives. No console is involved."""

    def run_driver(self, name, *args, stale=(), out=None, timeout_s=None, operator=None, **env):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            for helper in ("console-app-state.sh", "console-headless-run.sh",
                           "console-localstate-restore.sh", "wdp-curl-auth.sh",
                           "wdp-file-upload.sh", "lan-api-defaults.sh", "bench_run_status.py"):
                shutil.copy(SCRIPTS / helper, scripts)
            header = Path(tmp) / "include/xllama/inference_params.h"
            header.parent.mkdir(parents=True)
            shutil.copy(ROOT / "include/xllama/inference_params.h", header)
            text = (SCRIPTS / name).read_text()
            if timeout_s is not None:
                # The copy's wait is shortened; nothing else differs from the driver.
                text, n = re.subn(r"(?m)^(TIMEOUT_S|WAIT_S)=\d+$", rf"\g<1>={timeout_s}", text)
                self.assertEqual(n, 1, name)
            (scripts / name).write_text(text)
            for stub, body in (("console-sim.sh", CONSOLE), ("deploy.sh", SIM_DEPLOY),
                               ("curl", SIM_CURL)):
                (scripts / stub).write_text(textwrap.dedent(body))
            for stub in ("sleep", "column", "xllama-cli"):
                (scripts / stub).write_text("#!/bin/sh\nexit 0\n")
            for path in scripts.iterdir():
                path.chmod(0o755)
            remote, results = Path(tmp) / "remote", Path(tmp) / "results"
            remote.mkdir()
            results.mkdir()
            (remote / "xllama.log").write_text("log\n")
            for result, body in RESULTS.items():
                (results / result).write_bytes(body.encode())
            for stale_name in stale:
                (remote / stale_name).write_text(STALE)
            # What the console's user had in LocalState before the driver ran.
            for operator_name, operator_text in (operator or {}).items():
                (remote / operator_name).write_text(operator_text)
            (Path(tmp) / "prompt.txt").write_text("prompt\n")
            calls, out_file = Path(tmp) / "calls", Path(tmp) / "out.csv"
            calls.touch()
            if out is not None:
                out_file.write_text(out)
            result = subprocess.run(
                [str(scripts / name), *[a.replace("@", tmp) for a in args]],
                capture_output=True, text=True, timeout=120, cwd=tmp,
                env=dict({k: v for k, v in os.environ.items()
                          if k not in ("WDP_CURL_MAX_TIME", "XLLAMA_EXPECTED_PFN", "API_PORT")},
                         PATH=f"{scripts}:{os.environ['PATH']}", XBOX_ENV="/dev/null",
                         XBOX_IP="192.0.2.1", XBOX_USER="u", XBOX_PASS="p", TMPDIR=tmp,
                         CALLS=str(calls), REMOTE=str(remote), RESULTS=str(results),
                         XLLAMA_CLI=str(scripts / "xllama-cli"),
                         **{"XLLAMA_BENCH_HARDWARE": "", **{k: str(v) for k, v in env.items()}}))
            run = DriverRun(result, calls.read_text().splitlines(),
                            out_file.read_text() if out_file.exists() else None,
                            {p.name for p in remote.iterdir()})
            run.remote_text = {p.name: p.read_text() for p in remote.iterdir() if p.is_file()}
            run.flags = {p.name[len("seen-"):-len(".flag")]: p.read_text()
                         for p in Path(tmp).glob("seen-*.flag")}
            return run

    HW = ("--hardware", "xbox-series-s")
    PROBE_DRIVERS = ("bench-gpubw.sh", "bench-gpugemv.sh", "bench-gpustep.sh", "bench-diskbw.sh",
                     "bench-ramceil.sh")
    HARDWARE_REFUSAL = "use --hardware xbox-series-s|xbox-series-x or XLLAMA_BENCH_HARDWARE"

    FLAG_DRIVERS = (
        # driver, the flags it launches in order, the artifact it writes
        ("bench-gpubw.sh", ("gpubw",), RESULTS["gpubw-result.csv"]),
        ("bench-gpugemv.sh", ("gpugemv",), RESULTS["gpugemv-result.csv"]),
        ("bench-gpustep.sh", ("gpustep", "gpustep-inproc"), GPUSTEP_ARTIFACT),
        ("bench-diskbw.sh", ("diskbw",), RESULTS["diskbw-result.csv"]),
    )

    def test_flag_drivers(self):
        for name, flags, artifact in self.FLAG_DRIVERS:
            stale = [f"{flag}-result.csv{suffix}" for flag in flags for suffix in ("", ".done")]
            with self.subTest(driver=name, case="run over the previous run's files"):
                run = self.run_driver(name, *self.HW, "--out", "@/out.csv", stale=stale)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.out, artifact)
                self.assertEqual(run.count("launch"), len(flags))
            with self.subTest(driver=name, case="stale marker that stays"):
                stuck = f"{flags[-1]}-result.csv.done"
                run = self.run_driver(name, *self.HW, "--out", "@/out.csv", stale=stale,
                                      STUCK=stuck)
                self.assertEqual(run.returncode, 1)
                self.assertIn(f"stale {flags[-1]} result or completion marker: {stuck}", run.stderr)
                self.assertEqual(run.count("launch"), len(flags) - 1)
                self.assertIsNone(run.out)
            with self.subTest(driver=name, case="marker that never arrives"):
                run = self.run_driver(name, *self.HW, "--out", "@/out.csv", timeout_s=1,
                                      HANG=flags[-1])
                self.assertEqual(run.returncode, 1)
                self.assertIn(f"timeout waiting for {flags[-1]}-result.csv.done", run.stderr)
                self.assertIn("last log line", run.stdout)
                self.assertEqual(run.calls[-2:], ["deploy get-log package", "deploy stop-app package"])
                self.assertIsNone(run.out)

    def test_probe_drivers_refuse_to_run_without_a_declaration(self):
        """#1022: a probe row names the SKU the operator declared, never a literal."""
        for name in self.PROBE_DRIVERS:
            for args, env in (((), {}), (("--hardware", "series-x"), {}),
                              ((), {"XLLAMA_BENCH_HARDWARE": "xbox-series-x,forged"})):
                with self.subTest(driver=name, args=args, env=env):
                    run = self.run_driver(name, *args, "--out", "@/out.csv", **env)
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn(self.HARDWARE_REFUSAL, run.stderr)
                    self.assertEqual(run.count("launch"), 0)
                    self.assertEqual(run.flags, {})
                    self.assertIsNone(run.out)

    def test_probe_drivers_write_the_declaration_into_the_flag(self):
        flags = {"bench-gpubw.sh": ("gpubw",), "bench-gpugemv.sh": ("gpugemv",),
                 "bench-gpustep.sh": ("gpustep", "gpustep-inproc"),
                 "bench-diskbw.sh": ("diskbw",), "bench-ramceil.sh": ("ramceil",)}
        self.assertEqual(set(flags), set(self.PROBE_DRIVERS))
        for name, launched in flags.items():
            with self.subTest(driver=name, source="environment"):
                run = self.run_driver(name, "--out", "@/out.csv",
                                      XLLAMA_BENCH_HARDWARE="xbox-series-x")
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.flags, {flag: "xbox-series-x" for flag in launched})
            with self.subTest(driver=name, source="argument over environment"):
                run = self.run_driver(name, *self.HW, "--out", "@/out.csv",
                                      XLLAMA_BENCH_HARDWARE="xbox-series-x")
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.flags, {flag: "xbox-series-s" for flag in launched})

    def test_gpustep_keeps_a_recorded_artifact_without_force(self):
        run = self.run_driver("bench-gpustep.sh", *self.HW, "--out", "@/out.csv", out="recorded\n")
        self.assertEqual(run.returncode, 2)
        self.assertIn("refusing to overwrite", run.stderr)
        self.assertEqual(run.count("launch"), 0)
        self.assertEqual(run.out, "recorded\n")
        run = self.run_driver("bench-gpustep.sh", *self.HW, "--out", "@/out.csv", "--force",
                              out="recorded\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.out, GPUSTEP_ARTIFACT)

    def test_ramceil(self):
        stale = ("ramceil-result.csv", "ramceil-result.csv.done")
        run = self.run_driver("bench-ramceil.sh", *self.HW, "--out", "@/out.csv", stale=stale)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.out, RESULTS["ramceil-result.csv"])
        self.assertIn("stop reason: done", run.stdout)
        self.assertIn("max committed:  256 MB", run.stdout)
        self.assertNotIn("deploy stop-app package", run.calls)
        run = self.run_driver("bench-ramceil.sh", *self.HW, "--out", "@/out.csv", stale=stale,
                              STUCK="ramceil-result.csv.done")
        self.assertEqual(run.returncode, 1)
        self.assertIn("stale ramceil result or completion marker", run.stderr)
        self.assertEqual(run.count("launch"), 0)
        self.assertIsNone(run.out)

    def test_ramceil_without_a_marker(self):
        # A probe the OS killed leaves rows and no marker: the rows are the
        # result, and the stop is harmless.
        run = self.run_driver("bench-ramceil.sh", *self.HW, "--out", "@/out.csv", timeout_s=1,
                              KILLED="ramceil")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("timeout waiting for ramceil-result.csv.done", run.stderr)
        self.assertIn("WARNING: no .done marker after 1s", run.stdout)
        self.assertEqual(run.out, RESULTS["ramceil-result.csv"])
        self.assertIn("deploy stop-app package", run.calls)
        # A probe that hung wrote nothing: it is stopped and the driver fails.
        run = self.run_driver("bench-ramceil.sh", *self.HW, "--out", "@/out.csv", timeout_s=1,
                              HANG="ramceil")
        self.assertEqual(run.returncode, 1)
        self.assertIn("no ramceil CSV came back", run.stderr)
        self.assertIn("deploy stop-app package", run.calls)
        self.assertIsNone(run.out)

    KV = ("fixture-model", "--hardware", "xbox-series-s", "--prompt", "@/prompt.txt")

    def test_kv(self):
        stale = ("bench-kv-result.csv", "bench-kv-result.csv.done")
        run = self.run_driver("bench-xbox-kv.sh", *self.KV, "--runs", "2", "--out", "@/out.csv",
                              stale=stale)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.out, "model,prefill1_ms\nfixture-model,12.0\nfixture-model,12.0\n")
        self.assertEqual(run.count("launch"), 2)
        # The declarations of this invocation are taken back.
        self.assertNotIn("bench_hardware.txt", run.remote)
        run = self.run_driver("bench-xbox-kv.sh", *self.KV, "--out", "@/out.csv", stale=stale,
                              STUCK="bench-kv-result.csv.done")
        self.assertEqual(run.returncode, 1)
        self.assertIn("stale KV bench result or completion marker", run.stderr)
        self.assertEqual(run.count("launch"), 0)
        run = self.run_driver("bench-xbox-kv.sh", *self.KV, "--out", "@/out.csv", timeout_s=1,
                              HANG="bench")
        self.assertEqual(run.returncode, 1)
        self.assertIn("timeout waiting for bench-kv-result.csv.done", run.stderr)
        self.assertIn("TIMEOUT after 1s — no bench-kv-result.csv", run.stderr)
        self.assertIn("last log line", run.stdout)
        self.assertIn("deploy stop-app package", run.calls)
        self.assertIsNone(run.out)

    ORT = ("fixture-model", "--hardware", "xbox-series-s", "--prompt", "@/prompt.txt",
           "--out", "@/out.csv")

    OPERATOR = {"model.txt": "operator-model", "prompt.txt": "operator prompt\n",
                "bench_ctx.txt": "4096", "api.flag": "enabled"}
    BENCH_KNOBS = {"bench_threads.txt", "bench_hardware.txt", "bench_gpu_layers.txt",
                   "bench_run_index.txt", "bench_npredict.txt", "bench_maxlen.txt",
                   "bench_ubatch.txt", "bench_kvq8.txt", "bench_flash_attn.txt",
                   "bench_ignore_eog.txt", "bench_turns.txt"}

    def assert_operator_files_are_back(self, run):
        for name, text in self.OPERATOR.items():
            self.assertEqual(run.remote_text.get(name), text, name)
        self.assertEqual(run.remote & self.BENCH_KNOBS, set())

    def test_the_bench_drivers_put_back_what_they_overwrite(self):
        """model.txt and prompt.txt are read by the LAN API and the next launch,
        api.flag switches the endpoint on: a driver leaves them as found, and
        leaves none of its own knobs behind (#1042)."""
        cases = (("bench-xbox-kv.sh", (*self.KV, "--out", "@/out.csv"), {"timeout_s": 1}),
                 ("bench-xbox-ort.sh", self.ORT, {}),
                 ("bench-xbox-ort.sh", (*self.ORT, "--timeout", "1"), {}))
        for name, args, timeout in cases[:2]:
            with self.subTest(driver=name, case="a run that completes"):
                run = self.run_driver(name, *args, operator=self.OPERATOR)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assert_operator_files_are_back(run)
        for name, args, timeout in (cases[0], cases[2]):
            with self.subTest(driver=name, case="a run that times out"):
                run = self.run_driver(name, *args, operator=self.OPERATOR, HANG="bench", **timeout)
                self.assertEqual(run.returncode, 1, run.stderr)
                self.assert_operator_files_are_back(run)

    def test_ort(self):
        stale = ("bench-result.csv", "bench-result.csv.done", "inference-stall.txt")
        run = self.run_driver("bench-xbox-ort.sh", *self.ORT, "--runs", "2", stale=stale)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        # Run 1 is the warm-up; run 2 is recorded.
        self.assertEqual(run.out, BENCH_HEADER + "\n" + BENCH_ROW + "\n")
        self.assertEqual(run.count("launch"), 2)
        self.assertNotIn("deploy stop-app package", run.calls)
        run = self.run_driver("bench-xbox-ort.sh", *self.ORT, "--runs", "2", stale=stale,
                              STUCK="inference-stall.txt")
        self.assertEqual(run.returncode, 1)
        self.assertIn("stale bench result, completion marker or stall marker: inference-stall.txt",
                      run.stderr)
        self.assertEqual(run.count("launch"), 0)
        self.assertIsNone(run.out)

    def test_ort_stops_the_app_after_a_timeout_and_after_a_stall(self):
        for env, reason in (({"HANG": "bench"}, "timeout"), ({"STALL": "bench"}, "stall")):
            with self.subTest(reason=reason):
                run = self.run_driver("bench-xbox-ort.sh", *self.ORT, "--runs", "2", "--timeout", "1",
                                      **env)
                self.assertEqual(run.returncode, 1)
                self.assertIn(f"Run 1 {reason} — recording failed row and stopping the app", run.stderr)
                # Both runs failed, and each was stopped through deploy.sh.
                self.assertEqual(run.count("deploy stop-app package"), 2)
                self.assertEqual(run.count("launch"), 2)


CURL = """#!/usr/bin/env bash
printf '%s\\n' "$*" >>"$CALLS"
for a in "$@"; do
    if [[ "$a" == -w ]]; then printf '\\n200'; fi
done
exit 0
"""


class DeployCurlTimeLimitTests(unittest.TestCase):
    def run_deploy(self, *args, **env):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "curl").write_text(textwrap.dedent(CURL))
            (work / "curl").chmod(0o755)
            (work / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (work / "sleep").chmod(0o755)
            (work / "payload.bin").write_text("payload")
            calls = work / "calls"
            calls.touch()
            clean = {k: v for k, v in os.environ.items() if k != "WDP_CURL_MAX_TIME"}
            subprocess.run(
                [str(SCRIPTS / "deploy.sh"), *[a.replace("@", str(work)) for a in args]],
                capture_output=True, text=True, cwd=work, timeout=60,
                env=dict(clean, PATH=f"{work}:{os.environ['PATH']}", CALLS=str(calls),
                         TMPDIR=str(work), XBOX_IP="192.0.2.1", XBOX_USER="u", XBOX_PASS="p",
                         **env))
            return calls.read_text().splitlines()

    @staticmethod
    def limits(call):
        return re.findall(r"--max-time (\S+)", call)

    def test_reads_have_the_default_limit_and_the_variable_overrides_it(self):
        for args in (("fetch-file", "package", "xllama.log", "@/out"), ("get-log", "package"),
                     ("stop-app", "package"), ("list-localstate", "package")):
            with self.subTest(args=args):
                calls = self.run_deploy(*args)
                self.assertGreaterEqual(len(calls), 2)
                for call in calls:
                    self.assertEqual(self.limits(call), ["120"], call)
                    self.assertIn("--connect-timeout 20", call)
        calls = self.run_deploy("fetch-file", "package", "xllama.log", "@/out",
                                WDP_CURL_MAX_TIME="900")
        self.assertEqual([self.limits(c) for c in calls], [["900"], ["900"]])

    def test_uploads_do_not_get_the_read_limit(self):
        # curl applies the last --max-time it is given.
        calls = self.run_deploy("upload-file", "@/payload.bin", "package", WDP_CURL_MAX_TIME="5")
        upload = [c for c in calls if "file=@" in c]
        self.assertEqual(len(upload), 1)
        self.assertEqual(self.limits(upload[0])[-1], "600")
        # The package upload has no limit: 0 switches the limit off.
        calls = self.run_deploy("--force-reinstall", "@/payload.bin", WDP_CURL_MAX_TIME="5")
        upload = [c for c in calls if "file=@" in c]
        self.assertEqual(len(upload), 1)
        self.assertIn("packagemanager/package?", upload[0])
        self.assertEqual(self.limits(upload[0])[-1], "0")


if __name__ == "__main__":
    unittest.main()
