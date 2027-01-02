#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Host-side receipt acceptance using existing console captures as fixtures."""

import csv
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("selftest", ROOT / "scripts/verify-d3d12-selftest.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)
RECEIPTS = ROOT / "bench/results/2026-11-24-v181-series-s-release/receipts"
BIAS_LOG = "[xllama] d3d12be: bias ADD cold_scratch=1\n[xllama] d3d12be: add_f32 n=129 ok=1 err=-\n"
ROPE_LOG = "[xllama] d3d12be: rope cold_scratch=1\n"
GAME_LOG = "[xllama] d3d12be: app_memory_limit_mb=5120\n"
APP_LOG = "[xllama] d3d12be: app_memory_limit_mb=1024\n"
CAPS = {"schema_version": 2, "device_created": True, "backend_ready": True,
        "adapter_luid": "00000001:00000002", "software_adapter": False,
        "feature_level_through_12_1": "11.0", "shader_model_through_6_4": "6.4",
        "uma": True, "cache_coherent_uma": True, "wave_ops": False,
        "wave_lane_count_min": 0, "wave_lane_count_max": 0, "native_16bit_shader_ops": None,
        "local_budget_bytes": 8 << 30, "local_usage_bytes": 0,
        "resource_binding_tier": 2, "resource_heap_tier": 1, "root_signature_query_hresult": 0,
        "root_signature_through_1_1": "1.1", "copy_queue_timestamp_queries_supported": False,
        "backend_timestamp_resources_ready": True,
        "direct_queue": {"created": True, "create_hresult": 0, "timestamp_frequency_hresult": 0,
                         "timestamp_frequency_hz": 10000000, "device_removed_reason_hresult": 0},
        "compute_queue": {"created": False, "create_hresult": 0x8007000E, "timestamp_frequency_hresult": None,
                          "timestamp_frequency_hz": None, "device_removed_reason_hresult": 0},
        "copy_queue": {"created": True, "create_hresult": 0, "timestamp_frequency_hresult": None,
                       "timestamp_frequency_hz": None, "device_removed_reason_hresult": 0}}

# Schema 3: the capture creates no queue, so it reports the backend's own
# DIRECT queue and nothing about COMPUTE or COPY (#933).
CAPS_V3 = dict({k: v for k, v in CAPS.items() if k not in ("compute_queue", "copy_queue")},
               schema_version=3)

# Schema 4 (E9): the raw HighestShaderModel next to the clamped field.
CAPS_V4 = dict(CAPS_V3, schema_version=4, shader_model_highest="6.7")


def receipt(profile):
    with (RECEIPTS / f"d3d12-selftest-b47fe34-{profile}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    # The 2026-11-24 receipts predate the Q8_0 selftest cases (PR A0), so the
    # contract inventory expects rows no recorded receipt carries yet.
    # Synthesize them from a recorded row: these fixtures test the verifier's
    # inventory, floor and tolerance logic, not Q8_0 hardware numbers, which
    # stay pending a Series S receipt.
    seen = {(r["type"], int(r["n"]), int(r["k"]), int(r["ncols"])) for r in rows}
    template = next(r for r in rows if r["type"] == "q4_0")
    for typ, n, k, ncols in gate.CONTRACT.mul_mat_cases:
        if (typ, n, k, ncols) not in seen:
            rows.append(dict(template, type=typ, n=str(n), k=str(k), ncols=str(ncols),
                             rel_err="1e-07", gpu_ms="0.1", packed_gbs="150"))
    return rows


def verify(rows, fields=None, **profile):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields or rows[0].keys(), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return gate.verify(stream, **profile)


class SelftestGate(unittest.TestCase):
    def test_full_profiles_and_drop_each_case(self):
        for profile, args in (("off", {}), ("bias", dict(bias=True, log=BIAS_LOG)),
                              ("rope", dict(rope=True, log=ROPE_LOG))):
            rows = receipt(profile)
            self.assertEqual(verify(rows, **args), len(rows))
            for i, row in enumerate(rows):
                with self.subTest(profile=profile, deleted=row), self.assertRaisesRegex(ValueError, "missing cases"):
                    verify(rows[:i] + rows[i+1:], **args)

    def test_bias_add_match_note(self):
        # #757: the row says which reference held; "-" is the pre-annotation exact check.
        rows = receipt("bias")
        index = next(i for i, r in enumerate(rows) if r["type"] == "add_f32")
        for note in ("-", "match=exact", "match=ftz"):
            candidate = [dict(r) for r in rows]
            candidate[index]["error"] = note
            log = BIAS_LOG.replace("err=-", "err=" + note)
            with self.subTest(note=note):
                self.assertEqual(verify(candidate, bias=True, log=log), len(rows))
        for note, rel_err in (("match=other", "0"), ("match=ftz match=exact", "0"), ("", "0"),
                              ("match=ftz", "6.84e-49")):
            candidate = [dict(r) for r in rows]
            candidate[index].update(error=note, rel_err=rel_err)
            with self.subTest(note=note, rel_err=rel_err), self.assertRaises(ValueError):
                verify(candidate, bias=True, log=BIAS_LOG)
        with self.assertRaisesRegex(ValueError, "first cold bias ADD success missing"):
            verify(rows, bias=True, log=BIAS_LOG.replace("err=-", "err=match=other"))

    def test_activation_cache_profile(self):
        rows = receipt("bias")
        row = dict(rows[0], type="cache_add_q4_0", n="1", k="256", ncols="1",
                   gpu_ms="0", packed_gbs="0")
        log = BIAS_LOG + gate.CACHE_LOG + "\n"
        self.assertEqual(verify(rows + [row], bias=True, log=log), len(rows) + 1)
        for candidates, message in [(rows, "missing cases"), (rows + [row, row], "duplicate"),
                                    (rows + [dict(row, d3d12_ran="0")], "requires"),
                                    (rows + [dict(row, rel_err="0.0001")], "exceeds")]:
            with self.assertRaisesRegex(ValueError, message):
                verify(candidates, bias=True, log=log)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, log_path = Path(tmp) / "receipt.csv", Path(tmp) / "receipt.log"
            with csv_path.open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
                writer.writerows(rows + [row])
            args = [sys.executable, SPEC.origin, csv_path, "--require-activation-cache", "--run-log", log_path]
            log_path.write_text(BIAS_LOG)
            self.assertIn("activation cache graph run missing", subprocess.run(args, capture_output=True, text=True).stderr)
            log_path.write_text(log)
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 0)

    def test_console_driver_checks_freshness_and_runs_verifier(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            driver = work / "bench-d3d12-selftest.sh"
            shutil.copy(ROOT / "scripts" / driver.name, driver)
            shutil.copy(SPEC.origin, work)
            shutil.copy(ROOT / "scripts/d3d12_selftest_contract.py", work)
            shutil.copy(ROOT / "scripts/console_run_log.py", work)
            shutil.copy(ROOT / "scripts/console-app-state.sh", work)
            shutil.copy(ROOT / "scripts/console-headless-run.sh", work)
            deploy = work / "deploy.sh"
            deploy.write_text("""#!/usr/bin/env bash
set -eu
case "$1" in
pfn)
    if [[ -e "$LOG_FETCHED" && -n "${PFN_AFTER_LOG:-}" ]]; then echo "$PFN_AFTER_LOG"; exit 0; fi
    if [[ -e "$STARTED" ]]; then echo "${PFN_AFTER_START:-package}"; else echo package; fi ;;
list-localstate) echo "$LISTING" ;;
upload-file)
    [[ "$5" == d3d12be.flag ]]
    cp "$2" "$SENT"
    touch "$PENDING" ;;
delete-file) if [[ "$3" == d3d12be.flag ]]; then rm -f "$PENDING"; fi ;;
start-app)
    [[ "${FAIL_START:-0}" == 0 ]] || exit 1
    rm "$PENDING"
    touch "$STARTED" ;;
fetch-file)
    case "$3" in
    xllama.log) touch "$LOG_FETCHED"; cp "$RUN_LOG" "$4" ;;
    *.done) echo done >"$4" ;;
    d3d12be-capabilities.json) cp "$CAPS_FILE" "$4" ;;
    *) cp "$RECEIPT" "$4" ;;
    esac ;;
stop-app) touch "$STOPPED" ;;
*) exit 2 ;;
esac
""")
            deploy.chmod(0o755)
            (work / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (work / "sleep").chmod(0o755)
            started = work / "started"
            run_log = work / "current.log"
            caps_file = work / "input.json"
            caps_file.write_text(json.dumps(CAPS))
            marker = "[xllama] d3d12be.flag detected -> headless d3d12 backend selftest\n"
            run_log.write_text(marker + GAME_LOG + ROPE_LOG)
            # The fake console returns this CSV as the fresh receipt; write the
            # augmented fixture (see receipt()) instead of the recorded file,
            # which predates the Q8_0 cases.
            receipt_file = work / "receipt.csv"
            rows = receipt("rope")
            with receipt_file.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            env = dict(os.environ, PATH=f"{temp}:{os.environ['PATH']}", XBOX_ENV="/dev/null",
                       XLLAMA_SOURCE_ROOT=str(ROOT),
                       XBOX_IP="fake", STARTED=str(started), STOPPED=str(work / "stopped"),
                       LOG_FETCHED=str(work / "log-fetched"),
                       RUN_LOG=str(run_log), CAPS_FILE=str(caps_file), XLLAMA_EXPECTED_PFN="",
                       SENT=str(work / "sent"), PENDING=str(work / "pending"), XLLAMA_BENCH_HARDWARE="",
                       RECEIPT=str(receipt_file))
            def run(listing, *options, **changes):
                return subprocess.run([driver, "--out", work / "out.csv", "--force",
                                       "--require-rope", *options],
                                      env=dict(env, LISTING=listing, **changes),
                                      capture_output=True, text=True)
            empty = '{"Items":[]}'
            result = run(empty, XLLAMA_EXPECTED_PFN="other-package")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("other-package", result.stderr)
            self.assertFalse((work / "stopped").exists())
            self.assertFalse((work / "out.csv").exists())
            config = work / "console.env"
            config.write_text("XLLAMA_EXPECTED_PFN=package\n")
            result = run(empty, XBOX_ENV=str(config), XLLAMA_EXPECTED_PFN="caller-package")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("caller-package", result.stderr)
            self.assertFalse((work / "stopped").exists())
            config.write_text("XLLAMA_EXPECTED_PFN=config-package\n")
            result = run(empty, XBOX_ENV=str(config))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("config-package", result.stderr)
            self.assertFalse((work / "stopped").exists())
            result = run(empty, XLLAMA_EXPECTED_PFN="package", PFN_AFTER_START="replacement")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("replacement", result.stderr)
            self.assertFalse((work / "out.csv").exists())
            started.unlink()
            result = run(empty, XLLAMA_EXPECTED_PFN="package")
            self.assertEqual(result.returncode, 0, result.stderr)
            started.unlink()
            (work / "log-fetched").unlink()
            old_csv = b"previous CSV"
            (work / "out.csv").write_bytes(old_csv)
            sidecar = work / "out.capabilities.json"
            sidecar.write_bytes(b"previous sidecar")
            result = run(empty, "--capabilities", XLLAMA_EXPECTED_PFN="package",
                         PFN_AFTER_LOG="replacement-during-log")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("replacement-during-log", result.stderr)
            self.assertEqual((work / "out.csv").read_bytes(), old_csv)
            self.assertEqual(sidecar.read_bytes(), b"previous sidecar")
            started.unlink()
            sidecar.unlink()
            for name in ("d3d12be.flag", "d3d12be-result.csv.done", "d3d12be-result.csv"):
                result = run('{"Items":[{"Name":"' + name + '"}]}')
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(started.exists())
            result = run('{"Items":[{"Name":"d3d12be-capabilities.json"}]}', "--capabilities")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(started.exists())
            result = run('{"Items":[]}')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GATE=PASS", result.stdout)
            self.assertEqual((work / "sent").read_bytes(), b"")
            self.assertFalse((work / "out.capabilities.json").exists())
            result = run('{"Items":[]}', "--capabilities")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((work / "out.capabilities.json").read_text()), CAPS)
            caps_file.write_text("{}")
            result = run('{"Items":[]}', "--capabilities")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unknown D3D12 capability schema", result.stderr)
            caps_file.write_text(json.dumps(CAPS)[:-1] + ', "wave_ops": false}')
            result = run('{"Items":[]}', "--capabilities")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate D3D12 capability field", result.stderr)
            # A historical marker alone cannot authenticate a newly fetched receipt.
            result = run('{"Items":[{"Name":"xllama.log"}]}')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected exactly one new headless d3d12 marker", result.stderr)
            caps_file.write_text(json.dumps(CAPS))
            template = Path(env["RECEIPT"]).read_text()
            declared = work / "declared.csv"
            for sku, options in (("xbox-series-s", ["--hardware", "xbox-series-s"]),
                                 ("xbox-series-x", [])):
                with self.subTest(sku=sku):
                    declared.write_text(template.replace(",xbox-series-s,", f",{sku}-declared,"))
                    result = run(empty, "--capabilities", *options, XLLAMA_BENCH_HARDWARE="xbox-series-x",
                                 RECEIPT=str(declared))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("GATE=PASS", result.stdout)
                    self.assertEqual((work / "sent").read_text(), sku)
                    self.assertEqual(json.loads((work / "out.capabilities.json").read_text()), CAPS)
            self.assertEqual((work / "out.log").read_text(), run_log.read_text())
            self.assertIn("Designation: Game", result.stdout)
            run_log.write_text(marker + APP_LOG + ROPE_LOG)
            result = run(empty, "--hardware", "xbox-series-x", RECEIPT=str(declared))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GATE=CORRECTNESS-PASS", result.stdout)
            self.assertNotIn("GATE=PASS", result.stdout)
            run_log.write_text(marker + ROPE_LOG)  # A package older than the designation line.
            result = run(empty, "--hardware", "xbox-series-x", RECEIPT=str(declared))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("designation unknown", result.stderr)
            result = run(empty, RECEIPT=str(declared))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Designation was not recorded", result.stdout)
            run_log.write_text(marker + GAME_LOG + ROPE_LOG)
            result = run(empty, "--hardware", "xbox-series-s", "--capabilities", RECEIPT=str(declared))
            self.assertNotEqual(result.returncode, 0)  # Device echoed Series X.
            self.assertIn("expected 'xbox-series-s-declared'", result.stderr)
            result = run(empty, "--hardware", "xbox-series-s")
            self.assertNotEqual(result.returncode, 0)  # Old package hardcoded bare Series S.
            self.assertIn("expected 'xbox-series-s-declared'", result.stderr)
            started.unlink()
            result = run(empty, "--hardware", "typo")
            self.assertEqual(result.returncode, 2)
            self.assertFalse(started.exists())
            result = run(empty, "--hardware", "xbox-series-x", FAIL_START="1")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((work / "pending").exists())

    def test_capability_queries_are_typed_and_can_be_unavailable(self):
        gate.verify_capabilities(CAPS)
        gate.verify_capabilities(dict(CAPS, wave_ops=True, wave_lane_count_min=32, wave_lane_count_max=64))
        gate.verify_capabilities(dict(CAPS, wave_ops=None, wave_lane_count_min=None, wave_lane_count_max=None,
                                      feature_level_through_12_1=None, shader_model_through_6_4=None,
                                      software_adapter=None, local_budget_bytes=None, local_usage_bytes=None))
        for field in CAPS:
            with self.subTest(missing=field), self.assertRaises(ValueError):
                gate.verify_capabilities({k: v for k, v in CAPS.items() if k != field})
        for key, value in (("schema_version", True), ("device_created", False), ("backend_ready", False),
                           ("adapter_luid", None), ("software_adapter", True), ("uma", 1),
                           ("cache_coherent_uma", None), ("wave_ops", 0), ("wave_ops", True),
                           ("native_16bit_shader_ops", "false"), ("wave_lane_count_min", None),
                           ("wave_lane_count_min", False), ("local_usage_bytes", -1),
                           ("shader_model_through_6_4", "7.0"), ("feature_level_through_12_1", "12.2")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                gate.verify_capabilities(dict(CAPS, **{key: value}))

    def test_binding_root_and_queue_query_evidence(self):
        gate.verify_capabilities(dict(CAPS, resource_binding_tier=None, resource_heap_tier=None,
                                      root_signature_query_hresult=0x80070057, root_signature_through_1_1="1.0",
                                      copy_queue_timestamp_queries_supported=None))
        failed_frequency = dict(CAPS["direct_queue"], timestamp_frequency_hresult=0x80004005,
                                timestamp_frequency_hz=None)
        gate.verify_capabilities(dict(CAPS, root_signature_query_hresult=0x80004005,
                                      root_signature_through_1_1=None, compute_queue=failed_frequency,
                                      copy_queue_timestamp_queries_supported=True, copy_queue=failed_frequency))
        for changes in ({"resource_heap_tier": 3}, {"resource_binding_tier": True}, {"resource_binding_tier": None},
                        {"root_signature_query_hresult": 0x80070057}, {"root_signature_query_hresult": 0x80004005},
                        {"compute_queue": dict(CAPS["compute_queue"], created=True)},
                        {"compute_queue": dict(CAPS["compute_queue"], timestamp_frequency_hz=1)},
                        {"copy_queue": CAPS["direct_queue"]}, {"copy_queue_timestamp_queries_supported": True},
                        {"compute_queue": dict(failed_frequency, timestamp_frequency_hz=123)},
                        {"direct_queue": dict(CAPS["direct_queue"], timestamp_frequency_hz=None)},
                        {"backend_timestamp_resources_ready": False}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                gate.verify_capabilities(dict(CAPS, **changes))

    def test_device_removed_reason_per_queue(self):
        removed = 0x887A0006  # DXGI_ERROR_DEVICE_HUNG
        lost_copy = dict(CAPS["copy_queue"], created=False, create_hresult=0x8007000E,
                         device_removed_reason_hresult=removed)
        # The Series S receipt of #824: COPY creation failed, then the device was gone.
        gate.verify_capabilities(dict(CAPS, copy_queue=lost_copy))
        gate.verify_capabilities(dict(CAPS, compute_queue=dict(CAPS["compute_queue"],
                                                                device_removed_reason_hresult=removed),
                                      copy_queue=lost_copy))
        for changes in ({"direct_queue": dict(CAPS["direct_queue"], device_removed_reason_hresult=removed)},
                        {"compute_queue": dict(CAPS["compute_queue"], device_removed_reason_hresult=removed)},
                        {"copy_queue": dict(CAPS["copy_queue"], device_removed_reason_hresult=None)},
                        {"copy_queue": dict(CAPS["copy_queue"], device_removed_reason_hresult=-1)},
                        {"copy_queue": {k: v for k, v in CAPS["copy_queue"].items()
                                        if k != "device_removed_reason_hresult"}},
                        {"schema_version": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                gate.verify_capabilities(dict(CAPS, **changes))

    def test_schema_3_reports_only_the_backend_queue(self):
        gate.verify_capabilities(CAPS_V3)
        # A queue the capture created on the live device is what #933 removed.
        for probed in ("compute_queue", "copy_queue"):
            with self.subTest(probed=probed), self.assertRaisesRegex(ValueError, "must not report"):
                gate.verify_capabilities(dict(CAPS_V3, **{probed: CAPS[probed]}))
        removed = dict(CAPS["direct_queue"], device_removed_reason_hresult=0x887A0006)
        for changes in ({"direct_queue": removed}, {"direct_queue": None}, {"schema_version": 5},
                        {"backend_timestamp_resources_ready": False}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                gate.verify_capabilities(dict(CAPS_V3, **changes))
        # Recorded schema 2 receipts stay verifiable.
        gate.verify_capabilities(CAPS)

    def test_schema_4_reports_the_raw_shader_model(self):
        gate.verify_capabilities(CAPS_V4)
        gate.verify_capabilities(dict(CAPS_V4, shader_model_highest="6.4"))
        gate.verify_capabilities(dict(CAPS_V4, shader_model_through_6_4="6.2", shader_model_highest="6.2"))
        gate.verify_capabilities(dict(CAPS_V4, shader_model_through_6_4=None, shader_model_highest=None))
        bad = ({"shader_model_highest": "7.0"}, {"shader_model_highest": 0x67},
               # The clamped field must be min(raw, 6.4).
               {"shader_model_highest": "6.3"}, {"shader_model_through_6_4": None},
               {"shader_model_through_6_4": "6.2", "shader_model_highest": "6.7"})
        for changes in bad:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                gate.verify_capabilities(dict(CAPS_V4, **changes))
        with self.assertRaises(ValueError):
            gate.verify_capabilities({k: v for k, v in CAPS_V4.items() if k != "shader_model_highest"})
        # Schema 3 has no raw field and must not carry one.
        with self.assertRaises(ValueError):
            gate.verify_capabilities(dict(CAPS_V3, shader_model_highest="6.7"))

    def test_truncated_receipts(self):
        rows = receipt("off")
        with self.assertRaisesRegex(ValueError, "missing cases"):
            verify(rows[:1])
        for content in ("", ",".join(rows[0]) + "\n"):
            with self.assertRaises(ValueError):
                gate.verify(io.StringIO(content))

    def test_duplicate_unexpected_dimensions_and_types(self):
        rows = receipt("off")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify(rows[:-1] + rows[:1])
        for changes in ({"type": "unknown"}, {"n": "2047"}, {"k": "256"}, {"ncols": "2"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "unexpected"):
                verify([dict(rows[0], **changes)] + rows[1:])

    def test_profile_mismatches_and_cold_order(self):
        bias, rope = receipt("bias"), receipt("rope")
        for rows, args in [(bias, {}), (rope, {}), (receipt("off"), dict(bias=True, log=BIAS_LOG)),
                           (bias, dict(bias=True)), (rope, dict(rope=True)),
                           (bias[1:] + bias[:1], dict(bias=True, log=BIAS_LOG)),
                           (rope[::-1], dict(rope=True, log=ROPE_LOG))]:
            with self.subTest(args=args, first=rows[0]), self.assertRaises(ValueError):
                verify(rows, **args)

    def test_prefill_columns_profile(self):
        # Synthesize the 36 tail rows from a real decode row of each quant.
        rows = receipt("off")
        tails = []
        for quant, n, k, cols in sorted(gate.CONTRACT.prefill_tail_cases):
            row = dict(next(r for r in rows if r["type"] == quant))
            row.update(n=str(n), k=str(k), ncols=str(cols))
            tails.append(row)
        log = gate.PREFILL_COLUMNS_LOG + "\n"
        self.assertEqual(verify(rows + tails, log=log, prefill_columns=True), len(rows) + 36)
        for candidate, args in [(rows + tails, {}),                                  # knob on, profile off
                                (rows, dict(log=log, prefill_columns=True)),          # tails missing
                                (rows + tails[1:], dict(log=log, prefill_columns=True)),
                                (rows + tails, dict(prefill_columns=True))]:          # pipelines not proven
            with self.subTest(n=len(candidate), args=args), self.assertRaises(ValueError):
                verify(candidate, **args)
        bad = [dict(r) for r in tails]
        bad[0]["rel_err"] = "2e-05"
        with self.assertRaisesRegex(ValueError, "exceeds"):
            verify(rows + bad, log=log, prefill_columns=True)

    def test_prefill_columns_8_profile(self):
        rows = receipt("off")

        def synth(cases):
            out = []
            for quant, n, k, cols in sorted(cases):
                row = dict(next(r for r in rows if r["type"] == quant))
                row.update(n=str(n), k=str(k), ncols=str(cols))
                out.append(row)
            return out

        tails, c8 = synth(gate.CONTRACT.prefill_tail_cases), synth(gate.CONTRACT.prefill_c8_cases)
        log4, log8 = gate.PREFILL_COLUMNS_LOG + "\n", gate.PREFILL_COLUMNS_8_LOG + "\n"
        self.assertEqual(verify(rows + tails + c8, log=log8, prefill_columns=8),
                         len(rows) + len(tails) + len(c8))
        for candidate, args in [
                (rows + tails + c8, dict(log=log4, prefill_columns=8)),   # c8 pipelines fell back
                (rows + tails + c8, dict(log=log4, prefill_columns=4)),   # rows of the other profile
                (rows + tails + c8, dict(log=log8, prefill_columns=4)),
                (rows + tails, dict(log=log8, prefill_columns=8)),        # eight-column rows missing
                (rows + c8, dict(log=log8, prefill_columns=8)),           # tails missing
                (rows + tails + c8[1:], dict(log=log8, prefill_columns=8)),
                (rows + tails + c8, dict(log=log8, prefill_columns=16))]:
            with self.subTest(n=len(candidate), args=args), self.assertRaises(ValueError):
                verify(candidate, **args)
        bad = [dict(r) for r in c8]
        bad[-1]["rel_err"] = "2e-05"
        with self.assertRaisesRegex(ValueError, "exceeds"):
            verify(rows + tails + bad, log=log8, prefill_columns=8)

    def test_gpu_quant_profile(self):
        rows = receipt("off")
        quant = []
        for typ, n, k, cols in sorted(gate.CONTRACT.gpu_quant_cases):
            row = dict(rows[0])
            row.update(type=typ, n=str(n), k=str(k), ncols=str(cols), rel_err="0", error="-")
            quant.append(row)
        log = gate.GPU_QUANT_LOG + "\n"
        self.assertEqual(verify(rows + quant, log=log, gpu_quant=True), len(rows) + 3)
        for candidate, args in [(rows + quant, {}),                                # knob on, profile off
                                (rows, dict(log=log, gpu_quant=True)),             # rows missing
                                (rows + quant[1:], dict(log=log, gpu_quant=True)),
                                (rows + quant, dict(gpu_quant=True))]:             # pipelines not proven
            with self.subTest(n=len(candidate), args=args), self.assertRaises(ValueError):
                verify(candidate, **args)
        for changes, message in [({"rel_err": "0.001"}, "exceeds"),               # any byte off fails
                                 ({"error": "q8 byte 7 differs from the host twin"}, "differs"),
                                 ({"ok": "0"}, "ok=1"), ({"d3d12_ran": "0"}, "ok=1")]:
            bad = [dict(quant[0], **changes)] + quant[1:]
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                verify(rows + bad, log=log, gpu_quant=True)

    def test_optional_pipeline_diagnostic(self):
        rows = receipt("off")
        for typ in ("q5_k", "iq4_xs", "iq3_xxs", "q8_0"):
            sub = [r for r in rows if r["type"] != typ]
            log = f"[xllama] d3d12: optional {typ} t64 pipeline unavailable: HRESULT — type stays on CPU\n"
            self.assertEqual(verify(sub, log=log, allow_unavailable=True), len(sub))
            for candidate, args in [(rows, dict(log=log, allow_unavailable=True)), (sub, dict(log=log)),
                                    (sub, dict(allow_unavailable=True))]:
                with self.subTest(typ=typ, args=args), self.assertRaises(ValueError):
                    verify(candidate, **args)

    def test_require_q8_0_warp_profile(self):
        # The WARP signing profile: a Q8_0 PSO that failed to create degrades
        # silently to the CPU, so the receipt must prove the rows executed.
        # Console receipts keep accepting the unavailable state.
        rows = receipt("off")
        self.assertEqual(sum(r["type"] == "q8_0" for r in rows), 5)
        sub = [r for r in rows if r["type"] != "q8_0"]
        log = "[xllama] d3d12: optional q8_0 t64 pipeline unavailable: HRESULT — type stays on CPU\n"
        self.assertEqual(verify(rows, log="", allow_unavailable=True, require_q8_0=True), len(rows))
        self.assertEqual(verify(sub, log=log, allow_unavailable=True), len(sub))
        with self.assertRaisesRegex(ValueError, "q8_0 pipeline unavailable"):
            verify(sub, log=log, allow_unavailable=True, require_q8_0=True)
        with self.assertRaisesRegex(ValueError, "missing cases"):
            verify(sub, log="", allow_unavailable=True, require_q8_0=True)
        bad = [dict(r, d3d12_ran="0") if r["type"] == "q8_0" else r for r in rows]
        with self.assertRaisesRegex(ValueError, "requires"):
            verify(bad, log="", require_q8_0=True)
        with tempfile.TemporaryDirectory() as temp:
            path, run_log = Path(temp) / "out.csv", Path(temp) / "run.log"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(sub)
            args = [sys.executable, SPEC.origin, path, "--require-q8-0", "--allow-unavailable-mmv"]
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertIn("profile requires --run-log", result.stderr)
            run_log.write_text(log)
            result = subprocess.run(args + ["--run-log", run_log], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("q8_0 pipeline unavailable", result.stderr)
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            run_log.write_text("")
            result = subprocess.run(args + ["--run-log", run_log], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("GATE=PASS", result.stdout)

    def test_cli_status_with_rope_and_decode_floor_boundaries(self):
        rows = receipt("rope")
        # Every RoPE decode and the unaligned IQ3_XXS case are correctness-only.
        for row in rows:
            if row["type"].startswith("rope_") or row["n"] == "3":
                row["packed_gbs"] = "0"
        iq3 = next(r for r in rows if r["type"] == "iq3_xxs" and r["n"] == "2048")
        iq4 = next(r for r in rows if r["type"] == "iq4_xs" and r["n"] == "2048")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.csv"
            log = Path(temp) / "run.log"
            log.write_text(ROPE_LOG)
            for iq3_gbs, iq4_gbs, failure in (("55", "100", ""), ("54.9", "100", "iq3_xxs"),
                                               ("55", "99.9", "iq4_xs")):
                iq3["packed_gbs"], iq4["packed_gbs"] = iq3_gbs, iq4_gbs
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
                result = subprocess.run([sys.executable, SPEC.origin, path, "--require-rope",
                                         "--run-log", log], text=True, capture_output=True)
                self.assertEqual(result.returncode, 1 if failure else 0)
                if failure:
                    self.assertIn("GATE=FAIL", result.stderr)
                    self.assertIn(failure, result.stderr)
                else:
                    self.assertIn("GATE=PASS", result.stdout)

    def test_missing_and_malformed_fields(self):
        rows = receipt("off")
        for field in rows[0]:
            with self.subTest(missing=field), self.assertRaises(ValueError):
                verify(rows, fields=[key for key in rows[0] if key != field])
            with self.subTest(blank=field), self.assertRaises(ValueError):
                verify([dict(rows[0], **{field: ""})] + rows[1:])
        for key in ("n", "k", "ncols", "rel_err", "gpu_ms", "packed_gbs"):
            for value in ("bad", "NaN", "inf", "-1"):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    verify([dict(rows[0], **{key: value})] + rows[1:])
        for key in ("ok", "d3d12_ran"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify([dict(rows[0], **{key: "0"})] + rows[1:])

    def test_console_host_and_per_row_utc_timestamp(self):
        rows = receipt("off")
        rows[-1]["date"] = "2028-02-29T23:59:59Z"
        self.assertEqual(verify(rows), len(rows))
        for field, value in (("host", "xbox-series-x"), ("host", "unknown"), ("date", "NaN"),
                             ("date", "2026-02-29T10:00:00Z"), ("date", "2026-11-27T24:00:00Z"),
                             ("date", "2026-1-7T01:02:03Z"), ("date", "2026-11-27T01:02:03+00:00")):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                verify(rows[:-1] + [dict(rows[-1], **{field: value})])

    def test_archive_and_declared_hardware_profiles(self):
        rows = receipt("off")
        for host in ("xbox-series-s", "xbox-unknown",
                     "xbox-series-s-declared", "xbox-series-x-declared"):
            labeled = [dict(row, host=host) for row in rows]
            with self.subTest(host=host):
                self.assertEqual(verify(labeled), len(rows))
                for sku in ("xbox-series-s", "xbox-series-x"):
                    if host == sku + "-declared":
                        self.assertEqual(verify(labeled, hardware=sku), len(rows))
                        with self.assertRaisesRegex(ValueError, "host"):
                            verify(labeled[:-1] + rows[-1:], hardware=sku)
                    else:
                        with self.assertRaisesRegex(ValueError, "host"):
                            verify(labeled, hardware=sku)
                if host != "xbox-series-s":
                    with self.assertRaisesRegex(ValueError, "host"):
                        verify(labeled[:-1] + rows[-1:])

    def test_designation_scopes_throughput_floors(self):
        self.assertEqual(gate.designation(GAME_LOG), ("Game", 5120))
        self.assertEqual(gate.designation(APP_LOG), ("App", 1024))
        self.assertIsNone(gate.designation(ROPE_LOG))
        for log in (GAME_LOG + APP_LOG, "[xllama] d3d12be: app_memory_limit_mb=0\n",
                    "[xllama] d3d12be: app_memory_limit_mb=2048\n"):
            with self.subTest(log=log), self.assertRaises(ValueError):
                gate.designation(log)
        rows = receipt("off")
        slow = [dict(r, packed_gbs="1") if r["ncols"] == "1" else r for r in rows]
        with self.assertRaisesRegex(ValueError, "below"):
            verify(slow)
        self.assertEqual(verify(slow, throughput=False), len(rows))
        # Correctness gates stay in force under App.
        wrong = [dict(slow[0], rel_err="0.01")] + slow[1:]
        with self.assertRaisesRegex(ValueError, "exceeds"):
            verify(wrong, throughput=False)
        with self.assertRaisesRegex(ValueError, "requires"):
            verify([dict(slow[0], ok="0")] + slow[1:], throughput=False)
        with tempfile.TemporaryDirectory() as temp:
            path, log = Path(temp) / "out.csv", Path(temp) / "run.log"
            labeled = [dict(r, host="xbox-series-x-declared") for r in slow]
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(labeled)
            args = [sys.executable, SPEC.origin, path, "--hardware", "xbox-series-x"]
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertIn("profile requires --run-log", result.stderr)
            for text, code, verdict in ((APP_LOG, 0, "GATE=CORRECTNESS-PASS"), (GAME_LOG, 1, "below"),
                                        ("", 1, "below")):
                log.write_text(text)
                result = subprocess.run(args + ["--run-log", log], capture_output=True, text=True)
                with self.subTest(log=text):
                    self.assertEqual(result.returncode, code, result.stderr)
                    self.assertIn(verdict, result.stdout + result.stderr)

    def test_q8_tail_checks_correctness_without_throughput(self):
        rows = receipt("off")
        tail = next(r for r in rows if r["type"] == "q8_0" and r["n"] == "5")
        tail["packed_gbs"] = "0.25"
        self.assertEqual(verify(rows), len(rows))
        tail["rel_err"] = "0.1"
        with self.assertRaisesRegex(ValueError, "rel_err"):
            verify(rows)

    def test_numeric_floors_and_tolerance(self):
        rows = receipt("off")
        for typ, key, value in (("q4_0", "packed_gbs", "99.99"), ("q8_0", "packed_gbs", "99.99"),
                                ("iq3_xxs", "packed_gbs", "54.99"),
                                ("q6_k", "rel_err", "0.000011"), ("get_rows_q6_k", "rel_err", "1e-9")):
            corrupted = [r.copy() for r in rows]
            next(r for r in corrupted if r["type"] == typ)[key] = value
            with self.subTest(typ=typ, key=key), self.assertRaises(ValueError):
                verify(corrupted)
