#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Fault probe receipt acceptance, and the console driver against a fake deploy.sh."""

import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fault", ROOT / "scripts/verify-d3d12-fault.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)
LOG_SPEC = importlib.util.spec_from_file_location("run_log", ROOT / "scripts/console_run_log.py")
run_log = importlib.util.module_from_spec(LOG_SPEC)
LOG_SPEC.loader.exec_module(run_log)

MARKER = "[xllama] d3d12fault.flag detected -> headless d3d12 fault probe\n"
VERDICT = "[xllama] d3d12fault: pass=1 why=-\n"
RUN_LOG = MARKER + "[xllama] headless d3d12fault: starting\n" + gate.FALLBACK_LINE + "\n" + VERDICT
PINNED = {"disabled": True, "pending": True, "accepted": True, "unresolved": True,
          "target": 2, "completed": 1, "pinned": 2, "pinned_bytes": 131072}
STAGES = ("before_init", "after_init", "after_weights", "before_fault", "after_fault",
          "after_teardown", "after_retirement", "after_cpu_request")


def mem(ws, gpu):
    return {"working_set_mb": ws, "gpu_local_available": True, "gpu_local_usage_mb": gpu,
            "gpu_local_budget_mb": 3801}


# passing() in tests/test_d3d12_fault_probe.cpp, as format_d3d12_fault_probe_json writes it.
GOOD = {
    "schema_version": 2, "host": "xbox-series-s-declared", "app_memory_limit_mb": 5120,
    "weight": {"mib_requested": 0, "rows": 256, "k": 256, "bytes": 36864},
    "control": {"ok": True, "rel_err": 2.5e-7, "rows_checked": 256},
    "blocked": {"status": "failed", "elapsed_ms": 5003},
    "after_fault": dict(PINNED), "after_teardown": dict(PINNED),
    "final": {"disabled": True, "pending": False, "accepted": False, "unresolved": False,
              "target": 2, "completed": 2, "pinned": 0, "pinned_bytes": 0},
    "retire_ms": 4, "device_removed_reason_hresult": 0,
    "memory": dict(zip(STAGES, (mem(40, 0), mem(60, 17), mem(60, 17), mem(62, 18), mem(62, 18),
                                mem(61, 18), mem(61, 18), mem(70, 18)))),
    "cpu_request": {"model": "lfm25-350m", "success": True, "tokens": 16,
                    "gpu_layers_requested": 99, "gpu_layers": 0, "error": ""},
    "error": "", "pass": True, "why": "",
}
LARGE_ROWS, LARGE_ROW_BYTES = 58255, 16384 // 32 * 18


def make_large(r):
    """make_large() in tests/test_d3d12_fault_probe.cpp: the same receipt with a 512 MiB weight."""
    r["weight"].update(mib_requested=512, rows=LARGE_ROWS, k=16384, bytes=LARGE_ROWS * LARGE_ROW_BYTES)
    r["after_fault"]["pinned_bytes"] = r["weight"]["bytes"] + 233472
    r["after_teardown"] = dict(r["after_fault"])
    return r


# One entry per condition of the rule: the reason, and the change that causes it.
# The same list, with the same numbers, is `cases` in tests/test_d3d12_fault_probe.cpp.
BROKEN = [
    ("probe error: CreateCommandQueue hr=0x8007000e",
     lambda r: r.update(error="CreateCommandQueue hr=0x8007000e")),
    ("weight of 536870911 bytes is below the requested 512 MiB",
     lambda r: make_large(r)["weight"].update(bytes=536870911)),
    ("control graph failed", lambda r: r["control"].update(ok=False)),
    ("control result exceeds the selftest tolerance", lambda r: r["control"].update(rel_err=2e-5)),
    ("control result exceeds the selftest tolerance", lambda r: r["control"].update(rel_err=None)),
    ("control result exceeds the selftest tolerance",
     lambda r: r["control"].update(rel_err=float("nan"))),
    ("control compared 255 of 256 rows", lambda r: r["control"].update(rows_checked=255)),
    ("control compared 0 of 256 rows", lambda r: make_large(r)["control"].update(rows_checked=0)),
    ("blocked graph did not fail: status success", lambda r: r["blocked"].update(status="success")),
    ("blocked call returned after 4999 ms, before the 5000 ms wait limit",
     lambda r: r["blocked"].update(elapsed_ms=4999)),
    ("blocked call took 20000 ms, limit 20000 ms", lambda r: r["blocked"].update(elapsed_ms=20000)),
    ("backend not disabled after the fault", lambda r: r["after_fault"].update(disabled=False)),
    ("submission not pending after the fault", lambda r: r["after_fault"].update(pending=False)),
    ("queue did not accept the marker", lambda r: r["after_fault"].update(accepted=False)),
    ("submission not marked unresolved", lambda r: r["after_fault"].update(unresolved=False)),
    ("1 buffers pinned after the fault, expected 2",
     lambda r: (r["after_fault"].update(pinned=1), r["after_teardown"].update(pinned=1))),
    ("0 buffers pinned after the fault, expected 2",
     lambda r: (r["after_fault"].update(pinned=0), r["after_teardown"].update(pinned=0))),
    ("fence already at the marker after the fault: the queue was not held",
     lambda r: r["after_fault"].update(completed=2)),
    ("3 buffers pinned after the fault, expected 2",
     lambda r: (r["after_fault"].update(pinned=3), r["after_teardown"].update(pinned=3))),
    ("36863 bytes pinned after the fault, below the 36864-byte weight",
     lambda r: r["after_fault"].update(pinned_bytes=36863)),
    ("pinned buffers changed across GGML teardown: 2 then 1",
     lambda r: r["after_teardown"].update(pinned=1)),
    ("pinned buffers changed across GGML teardown: 2 then 3",
     lambda r: r["after_teardown"].update(pinned=3)),
    ("1 buffers still pinned after the release", lambda r: r["final"].update(pinned=1)),
    ("release took 10001 ms, limit 10000 ms", lambda r: r.update(retire_ms=10001)),
    ("submission still pending after the release", lambda r: r["final"].update(pending=True)),
    ("fence did not reach the stalled marker: the release is not its completion",
     lambda r: r["final"].update(completed=1)),
    ("fence did not reach the stalled marker: the release is not its completion",
     lambda r: r["final"].update(target=3, completed=3)),
    ("backend re-enabled after the release", lambda r: r["final"].update(disabled=False)),
    ("device removed (0x887a0005): the release is not a late completion",
     lambda r: r.update(device_removed_reason_hresult=0x887A0005)),
    ("CPU request asked for no GPU layers",
     lambda r: r["cpu_request"].update(gpu_layers_requested=0)),
    ("CPU request failed: no .gguf file in model dir",
     lambda r: r["cpu_request"].update(success=False, error="no .gguf file in model dir")),
    ("CPU request generated no token", lambda r: r["cpu_request"].update(tokens=0)),
    ("CPU request ran with 12 GPU layers", lambda r: r["cpu_request"].update(gpu_layers=12)),
    ("no DXGI local reading at before_init",
     lambda r: make_large(r)["memory"]["before_init"].update(gpu_local_available=False)),
    ("no DXGI local reading at after_cpu_request",
     lambda r: make_large(r)["memory"]["after_cpu_request"].update(gpu_local_available=False)),
]


def good(**changes):
    receipt = copy.deepcopy(GOOD)
    receipt.update(changes)
    return receipt


GOOD_LARGE = make_large(good())


def case(prefix):
    """The BROKEN entry whose reason starts with `prefix`."""
    (found,) = [entry for entry in BROKEN if entry[0].startswith(prefix)]
    return found


def broken(change, why):
    """What the device writes for a failed run: the fields, and its own verdict."""
    receipt = good()
    change(receipt)
    receipt.update({"pass": False, "why": why})
    return receipt


class FaultGate(unittest.TestCase):
    def test_limits_come_from_the_headers(self):
        self.assertEqual(gate.limits(), {"schema": 2, "stall_min_ms": 5000, "stall_max_ms": 20000,
                                         "retire_limit_ms": 10000, "pinned": 2, "rel_tol": 1e-5,
                                         "weight_mib_max": 1024, "checked_rows": 256})
        with tempfile.TemporaryDirectory() as tmp:
            probe, submission = Path(tmp) / "probe.h", Path(tmp) / "submission.h"
            text = gate.PROBE_HEADER.read_text()
            submission.write_text("constexpr std::chrono::seconds kSubmissionWaitLimit{7};\n")
            probe.write_text(text.replace("kD3d12FaultStallMaxMs = 20000", "kD3d12FaultStallMaxMs = 30000"))
            backend = Path(tmp) / "backend.h"
            backend.write_text("inline constexpr double kD3d12SelftestRelTol = 2.5e-6;\n")
            self.assertEqual(gate.limits(probe, submission, backend),
                             {"schema": 2, "stall_min_ms": 7000, "stall_max_ms": 30000,
                              "retire_limit_ms": 10000, "pinned": 2, "rel_tol": 2.5e-6,
                              "weight_mib_max": 1024, "checked_rows": 256})
            # A lower bound that stopped following the backend's wait limit is not silently read.
            probe.write_text(re.sub(r"kD3d12FaultStallMinMs =[^;]+;", "kD3d12FaultStallMinMs = 5000;", text))
            with self.assertRaisesRegex(RuntimeError, "is not kSubmissionWaitLimit"):
                gate.limits(probe, submission)

    def test_good_receipt_and_boundaries(self):
        self.assertEqual(gate.verify(good(), "xbox-series-s", RUN_LOG), GOOD)
        self.assertEqual(gate.verify(good()), GOOD)
        edge = good(retire_ms=10000)
        edge["blocked"]["elapsed_ms"] = 5000
        edge["control"]["rel_err"] = 1e-5
        edge["cpu_request"]["tokens"] = 1
        edge["after_fault"]["pinned_bytes"] = edge["weight"]["bytes"]
        gate.verify(edge)
        # Large mode (#882): the requested size is checked when asked for.
        self.assertEqual(gate.verify(copy.deepcopy(GOOD_LARGE), "xbox-series-s", RUN_LOG, weight_mib=512),
                         GOOD_LARGE)
        with self.assertRaisesRegex(ValueError, "weight size 512 MiB, expected 256 MiB"):
            gate.verify(copy.deepcopy(GOOD_LARGE), weight_mib=256)
        with self.assertRaisesRegex(ValueError, "weight size 0 MiB, expected 512 MiB"):
            gate.verify(good(), weight_mib=512)
        gate.verify(good(), weight_mib=0)
        # Memory values are recordings: none of them decides the verdict.
        receipt = good()
        for stage in STAGES:
            receipt["memory"][stage] = {"working_set_mb": 0, "gpu_local_available": False,
                                        "gpu_local_usage_mb": 0, "gpu_local_budget_mb": 0}
        gate.verify(receipt)
        receipt = copy.deepcopy(GOOD_LARGE)
        receipt["memory"]["after_retirement"]["working_set_mb"] = 662
        gate.verify(receipt)

    def test_each_broken_condition_is_rejected_with_the_device_reason(self):
        for why, change in BROKEN:
            with self.subTest(why=why):
                with self.assertRaises(ValueError) as caught:
                    gate.verify(broken(change, why))
                self.assertEqual(str(caught.exception), why)

    def test_reasons_are_the_ones_the_device_writes(self):
        # The C++ doctest names one reason per condition; this file must list the same.
        source = (ROOT / "tests/test_d3d12_fault_probe.cpp").read_text()
        table = source[source.index("const Case cases[] = {"):source.index("for (const auto& c : cases)")]
        device = re.findall(r'\{"((?:[^"\\]|\\.)*)",\s*\[\]\(auto& r\)', table)
        self.assertEqual(device, [why for why, _ in BROKEN])

    def test_verdict_must_agree_with_the_fields(self):
        for why, change in BROKEN:
            receipt = good()
            change(receipt)  # The device still says pass.
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, "disagrees with this verifier"):
                gate.verify(receipt)
        for claim in (dict({"pass": False}, why="control graph failed"), {"why": "anything"},
                      {"pass": False}):
            with self.subTest(claim=claim), self.assertRaisesRegex(ValueError, "disagrees"):
                gate.verify(good(**claim))
        receipt = broken(case("control graph failed")[1], "a reason this verifier does not derive")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            gate.verify(receipt)

    def test_schema_is_exact(self):
        for change, message in (
                (lambda r: r.update(schema_version=1), "unknown fault receipt schema 1"),
                (lambda r: r.update(working_set_mb={}), "fields differ from the schema: working_set_mb"),
                (lambda r: r["memory"].pop("before_init"), "memory fields differ"),
                (lambda r: r["memory"]["after_init"].update(gpu_local_available=1),
                 "memory.after_init.gpu_local_available is not a bool"),
                (lambda r: r["weight"].update(rows=-1), "weight.rows is not a non-negative"),
                (lambda r: r["control"].pop("rows_checked"), "control fields differ"),
                (lambda r: r.pop("retire_ms"), "fields differ from the schema: retire_ms"),
                (lambda r: r.update(extra=1), "fields differ from the schema: extra"),
                (lambda r: r["final"].pop("pinned_bytes"), "final fields differ"),
                (lambda r: r["after_fault"].update(pinned=True), "after_fault.pinned is not a non-negative"),
                (lambda r: r["after_fault"].update(pending=1), "after_fault.pending is not a bool"),
                (lambda r: r["blocked"].update(elapsed_ms=5003.5), "blocked.elapsed_ms is not"),
                (lambda r: r.update(retire_ms=-1), "retire_ms is not a non-negative"),
                (lambda r: r["control"].update(rel_err="0"), "control.rel_err is not a number or null"),
                (lambda r: r["control"].update(rel_err=True), "control.rel_err is not a number or null"),
                (lambda r: r.update(cpu_request=[]), "cpu_request is not an object"),
                (lambda r: r.update(host=None), "host is not a str")):
            receipt = good()
            change(receipt)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                gate.verify(receipt)
        with self.assertRaisesRegex(ValueError, "receipt is not an object"):
            gate.verify([])

    def test_hardware_and_run_log(self):
        with self.assertRaisesRegex(ValueError, "expected 'xbox-series-x-declared'"):
            gate.verify(good(), "xbox-series-x", RUN_LOG)
        with self.assertRaisesRegex(ValueError, "expected 'xbox-series-s-declared'"):
            gate.verify(good(host="xbox-unknown"), "xbox-series-s", RUN_LOG)
        for log, message in ((MARKER + gate.FALLBACK_LINE + "\n", "lacks exactly one"),
                             (RUN_LOG + VERDICT, "lacks exactly one"),
                             (RUN_LOG.replace("pass=1 why=-", "pass=0 why=control graph failed"),
                              "lacks exactly one"),
                             (MARKER + VERDICT, "lacks the CPU fallback line"),
                             (MARKER + "quoted " + gate.FALLBACK_LINE + "\n" + VERDICT,
                              "lacks the CPU fallback line")):
            with self.subTest(log=log), self.assertRaisesRegex(ValueError, message):
                gate.verify(good(), None, log)

    def test_log_strings_exist_in_the_sources(self):
        # uwp/ is not compiled on the host: at least tie the strings the scripts match.
        def literals(path):
            text = (ROOT / path).read_text()
            return re.sub(r'"\s*\n\s*"', "", text)  # adjacent literals split by the formatter
        app = literals("uwp/App.cpp")
        self.assertIn(json.dumps(MARKER)[1:-1], app)
        self.assertRegex(MARKER.encode(), run_log.D3D12_FAULT_START)
        bridge = literals("uwp/inference-bridge.cpp")
        for piece in ('"[xllama] d3d12fault: pass="', '" why="', '"d3d12fault-result.json"',
                      'write_local_receipt("d3d12fault-result.json",'):
            self.assertIn(piece, bridge)
        # The marker name is the bridge's: <receipt>.done (tests/test_local_knob.cpp).
        self.assertIn('return name + ".done";', literals("include/xllama/local_knob.h"))
        self.assertRegex("[xllama] d3d12fault: pass=0 why=control graph failed", gate.VERDICT_LINE)
        self.assertIn(json.dumps(gate.FALLBACK_LINE + "\n"), literals(gate.FALLBACK_SOURCE))
        driver = (ROOT / "scripts/bench-d3d12-fault.sh").read_text()
        self.assertIn("d3d12fault.flag d3d12fault-result.json d3d12fault-result.json.done", driver)
        # The probe needs no knob: the driver leaves LocalState knobs alone.
        self.assertNotRegex(driver, r"\.txt")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, log = Path(tmp) / "receipt.json", Path(tmp) / "receipt.log"
            log.write_text(RUN_LOG.replace("\n", "\r\n"))

            def run(*options):
                return subprocess.run([sys.executable, SPEC.origin, path, *options],
                                      capture_output=True, text=True)
            path.write_text(json.dumps(GOOD))
            result = run("--hardware", "xbox-series-s", "--run-log", log)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GATE=PASS", result.stdout)
            self.assertIn("2 buffers (131072 bytes) held across GGML teardown", result.stdout)
            self.assertIn("Weight: 256 x 256 Q4_0, 36864 bytes (small)", result.stdout)
            self.assertIn("after_init - before_init: working set +20 MB, DXGI local +17 MB",
                          result.stdout)
            self.assertIn("after_teardown - after_retirement: working set +0 MB, DXGI local +0 MB",
                          result.stdout)
            path.write_text(json.dumps(GOOD_LARGE))
            result = run("--weight-mib", "512")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Weight: 58255 x 16384 Q4_0, 536878080 bytes (512 MiB requested)",
                          result.stdout)
            self.assertIn("weight size 512 MiB, expected 64 MiB", run("--weight-mib", "64").stderr)
            path.write_text(json.dumps(GOOD))
            self.assertIn("--hardware requires --run-log", run("--hardware", "xbox-series-s").stderr)
            self.assertEqual(run().returncode, 0)
            path.write_text(json.dumps(GOOD)[:-1] + ', "pass": true}')
            self.assertIn("GATE=FAIL (duplicate receipt field)", run().stderr)
            path.write_text("{")
            self.assertNotEqual(run().returncode, 0)
            why, change = case("release took")
            path.write_text(json.dumps(broken(change, why)))
            result = run()
            self.assertEqual(result.returncode, 1)
            self.assertIn("GATE=FAIL (release took 10001 ms, limit 10000 ms)", result.stderr)
            self.assertNotIn("GATE=PASS", result.stdout)

    def test_console_driver(self):
        with tempfile.TemporaryDirectory() as temp:
            # The verifier reads the headers relative to its own location.
            work = Path(temp) / "scripts"
            work.mkdir()
            for name in ("bench-d3d12-fault.sh", "verify-d3d12-fault.py", "console_run_log.py",
                         "console-app-state.sh", "console-headless-run.sh"):
                shutil.copy(ROOT / "scripts" / name, work)
            for header in (gate.PROBE_HEADER, gate.SUBMISSION_HEADER, gate.BACKEND_HEADER):
                target = Path(temp) / header.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(header, target)
            driver = work / "bench-d3d12-fault.sh"
            deploy = work / "deploy.sh"
            deploy.write_text("""#!/usr/bin/env bash
set -eu
echo "$*" >>"$CALLS"
case "$1" in
pfn)
    if [[ -e "$LOG_FETCHED" && -n "${PFN_AFTER_LOG:-}" ]]; then echo "$PFN_AFTER_LOG"; exit 0; fi
    echo package ;;
list-localstate) echo "$LISTING" ;;
upload-file)
    [[ "$5" == d3d12fault.flag ]]
    cp "$2" "$SENT"
    touch "$PENDING" ;;
delete-file) if [[ "$3" == d3d12fault.flag ]]; then rm -f "$PENDING"; fi ;;
start-app)
    [[ "${FAIL_START:-0}" == 0 ]] || exit 1
    rm "$PENDING"
    touch "$STARTED" ;;
fetch-file)
    case "$3" in
    xllama.log) touch "$LOG_FETCHED"; cp "$RUN_LOG" "$4" ;;
    *.done) echo done >"$4" ;;
    d3d12fault-result.json) cp "$RECEIPT" "$4" ;;
    *) exit 2 ;;
    esac ;;
get-log) cat "$RUN_LOG" ;;
stop-app) touch "$STOPPED" ;;
*) exit 2 ;;
esac
""")
            deploy.chmod(0o755)
            (work / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (work / "sleep").chmod(0o755)
            log_file, receipt_file = work / "current.log", work / "receipt.json"
            log_file.write_text(RUN_LOG)
            receipt_file.write_text(json.dumps(GOOD) + "\r\n")
            started = work / "started"
            out, calls = work / "out.json", work / "calls"
            env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}", XBOX_ENV="/dev/null",
                       XBOX_IP="fake", STARTED=str(started), STOPPED=str(work / "stopped"),
                       LOG_FETCHED=str(work / "log-fetched"), RUN_LOG=str(log_file),
                       RECEIPT=str(receipt_file), SENT=str(work / "sent"),
                       PENDING=str(work / "pending"), CALLS=str(calls),
                       XLLAMA_EXPECTED_PFN="", XLLAMA_BENCH_HARDWARE="")
            empty = '{"Items":[]}'

            def run(listing, *options, **changes):
                for stale in (started, work / "log-fetched", calls):
                    stale.unlink(missing_ok=True)
                return subprocess.run([driver, "--out", out, "--force", *options],
                                      env=dict(env, LISTING=listing, **changes),
                                      capture_output=True, text=True)

            # The driver uploads the flag and nothing else, and deletes only its run files.
            result = run('{"Items":[{"Name":"d3d12-bias-add.txt"}]}', "--hardware", "xbox-series-s")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GATE=PASS", result.stdout)
            self.assertIn("Hardware declaration matched: xbox-series-s", result.stdout)
            self.assertEqual((work / "sent").read_text(), "xbox-series-s")
            self.assertFalse((work / "pending").exists())
            self.assertEqual(json.loads(out.read_text()), GOOD)
            self.assertNotIn("\r", out.read_text())
            self.assertEqual((work / "out.log").read_text(), RUN_LOG)
            log = calls.read_text().splitlines()
            self.assertLess(log.index("stop-app package"), log.index("start-app package"))
            self.assertEqual([line.split()[-1] for line in log if line.startswith("upload-file")],
                             ["d3d12fault.flag"])
            self.assertEqual({line.split()[-1] for line in log if line.startswith("delete-file")},
                             {"d3d12fault.flag", "d3d12fault-result.json",
                              "d3d12fault-result.json.done"})
            result = run(empty)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((work / "sent").read_bytes(), b"")

            # --weight-mib writes the size on the flag's second line and the verifier
            # requires the receipt to carry it (#882).
            receipt_file.write_text(json.dumps(GOOD_LARGE))
            result = run(empty, "--hardware", "xbox-series-s", "--weight-mib", "512")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((work / "sent").read_text(), "xbox-series-s\n512")
            self.assertIn("512 MiB requested", result.stdout)
            result = run(empty, "--weight-mib", "512")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((work / "sent").read_text(), "\n512")
            # A run without a size must not accept a large receipt, and the reverse.
            result = run(empty)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("weight size 512 MiB, expected 0 MiB", result.stderr)
            receipt_file.write_text(json.dumps(GOOD))
            result = run(empty, "--weight-mib", "64")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("weight size 0 MiB, expected 64 MiB", result.stderr)
            # Only a size the probe accepts reaches the console.
            for bad in ("0", "1025", "-1", "512MiB", "", "08"):
                (work / "sent").unlink(missing_ok=True)
                result = run(empty, "--weight-mib", bad)
                self.assertEqual(result.returncode, 2, bad)
                self.assertIn("--weight-mib", result.stderr)
                self.assertFalse((work / "sent").exists())

            # A launch that fails takes the flag back.
            result = run(empty, FAIL_START="1")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((work / "pending").exists())

            # Stale run files, a foreign package and an unscoped log stop the run.
            for name in ("d3d12fault.flag", "d3d12fault-result.json", "d3d12fault-result.json.done"):
                result = run('{"Items":[{"Name":"' + name + '"}]}')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("stale fault probe flag", result.stderr)
                self.assertFalse(started.exists())
            (work / "stopped").unlink()
            result = run(empty, XLLAMA_EXPECTED_PFN="other-package")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("other-package", result.stderr)
            self.assertFalse((work / "stopped").exists())
            old = out.read_bytes()
            result = run(empty, XLLAMA_EXPECTED_PFN="package", PFN_AFTER_LOG="replacement")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("replacement", result.stderr)
            self.assertEqual(out.read_bytes(), old)
            result = run('{"Items":[{"Name":"xllama.log"}]}')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected exactly one new headless d3d12fault marker", result.stderr)

            # The verifier decides: a failed receipt and a wrong declaration fail the driver.
            why, change = case("pinned buffers changed across GGML teardown: 2 then 1")
            receipt_file.write_text(json.dumps(broken(change, why)))
            result = run(empty)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("GATE=FAIL (pinned buffers changed across GGML teardown: 2 then 1)", result.stderr)
            receipt_file.write_text(json.dumps(GOOD))
            result = run(empty, XLLAMA_BENCH_HARDWARE="xbox-series-x")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected 'xbox-series-x-declared'", result.stderr)
            self.assertEqual((work / "sent").read_text(), "xbox-series-x")
            log_file.write_text(MARKER + VERDICT)
            result = run(empty)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("lacks the CPU fallback line", result.stderr)

            # A recorded receipt is not overwritten without --force.
            result = subprocess.run([driver, "--out", out], env=dict(env, LISTING=empty),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("refusing to overwrite", result.stderr)
            self.assertEqual(subprocess.run([driver, "--hardware", "ps5"], env=env,
                                            capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
