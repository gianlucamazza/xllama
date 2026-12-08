#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Queue probe receipts and their classification, and the console driver against a fake deploy.sh."""

import copy
import importlib.util
import itertools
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
SPEC = importlib.util.spec_from_file_location("queues", ROOT / "scripts/verify-d3d12-queues.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)
LOG_SPEC = importlib.util.spec_from_file_location("run_log", ROOT / "scripts/console_run_log.py")
run_log = importlib.util.module_from_spec(LOG_SPEC)
LOG_SPEC.loader.exec_module(run_log)

MARKER = "[xllama] d3d12queues.flag detected -> headless d3d12 queue probe\n"
OUT_OF_MEMORY, DEVICE_HUNG = 0x8007000E, 0x887A0006
TABLE = gate.sequences()
NAMES = list(TABLE)
STATE_TABLE = gate.sequences(campaign="state")
STATE_NAMES = list(STATE_TABLE)
INIT_TABLE = gate.sequences(campaign="init")
INIT_NAMES = list(INIT_TABLE)
CAPTURE_TABLE = gate.sequences(campaign="capture")
CAPTURE_NAMES = list(CAPTURE_TABLE)
ISOLATE_TABLE = gate.sequences(campaign="isolate")
ISOLATE_NAMES = list(ISOLATE_TABLE)
DEVICE_REMOVED = 0x887A0005
CPP_TEST = ROOT / "tests/test_d3d12_queue_probe.cpp"
RECORDED = ROOT / "bench/results/2026-11-30-d3d12-queue-probe"
RECORDED_STATE = ROOT / "bench/results/2026-12-01-d3d12-queue-state"
RECORDED_INIT = ROOT / "bench/results/2026-12-01-d3d12-queue-init"
RECORDED_CAPTURE = ROOT / "bench/results/2026-12-01-d3d12-queue-capture"
BACKEND_INIT = ROOT / "src/bridge/ggml_d3d12_init.cpp"
BACKEND_GPU = ROOT / "src/bridge/ggml_d3d12_gpu.h"
# Every file of the d3d12 backend, the shared Gpu header first.
BACKEND_FILES = [BACKEND_GPU] + sorted(ROOT.glob("src/bridge/ggml_d3d12*.cpp"))


def receipt(name, observed_created, **changes):
    """receipt() in tests/test_d3d12_queue_probe.cpp, as format_d3d12_queue_probe_json writes it."""
    plan = {**TABLE, **STATE_TABLE, **INIT_TABLE, **CAPTURE_TABLE, **ISOLATE_TABLE}[name]
    observed = gate.observed_step(plan)
    steps, removed = [], False
    for index, step in enumerate(plan):
        created = (step["kind"] in ("state", "init")
                   or step["kind"] == "create" and (index != observed or observed_created))
        removed = removed or (step["kind"] == "create" and not created)
        steps.append(dict(
            step, state=step.get("state", ""),
            create_hresult=OUT_OF_MEMORY if step["kind"] == "create" and not created else 0,
            created=created, released=step["kind"] == "release", failed_call="",
            stage_reached=step["state"] if step["kind"] == "init" else "",
            after={"device_removed_reason_hresult": DEVICE_HUNG if removed else 0,
                   "memory_queried": True, "local_budget_bytes": 8000000000,
                   "local_usage_bytes": 1000000 + 4096 * (index + 1)}))
    # An init sequence's device is the backend's: none exists before the init step.
    before = ({"device_removed_reason_hresult": 0, "memory_queried": False,
               "local_budget_bytes": 0, "local_usage_bytes": 0} if plan[0]["kind"] == "init"
              else {"device_removed_reason_hresult": 0, "memory_queried": True,
                    "local_budget_bytes": 8000000000, "local_usage_bytes": 1000000})
    out = {"schema_version": 3, "host": "xbox-series-s-declared", "sequence": name,
           "app_memory_limit_mb": 5120, "before": before, "steps": steps, "error": ""}
    out.update(changes)
    return out


def receipts(pattern, names=NAMES):
    """One character per sequence, in table order: Y created, N refused, - no receipt."""
    assert len(pattern) == len(names)
    return [receipt(name, mark == "Y") for name, mark in zip(names, pattern) if mark != "-"]


def state_receipts(pattern):
    return receipts(pattern, STATE_NAMES)


def init_receipts(pattern):
    return receipts(pattern, INIT_NAMES)


def capture_receipts(pattern):
    return receipts(pattern, CAPTURE_NAMES)


def isolate_receipt(name, removed):
    """isolate_receipt() in tests/test_d3d12_queue_probe.cpp: every step succeeds; when
    `removed`, the device reports a removal from the step before the COPY create on, and the
    COPY create returns DXGI_ERROR_DEVICE_REMOVED."""
    r = receipt(name, True)
    copy_step = gate.observed_step(r["steps"])
    if removed:
        for step in r["steps"][copy_step - 1:]:
            step["after"]["device_removed_reason_hresult"] = DEVICE_HUNG
        r["steps"][copy_step].update(created=False, create_hresult=DEVICE_REMOVED)
    return r


def isolate_rounds(pattern, repeats=None):
    """isolate_receipts() in the doctest, by launch: one character per isolate sequence, how
    many of its launches removed the device, or - for none. [(sequence, k, receipt)] in the
    driver's round-robin order; launch k removes the device when k <= the count."""
    repeats = repeats or gate.isolate_repeats()
    assert len(pattern) == len(ISOLATE_NAMES)
    return [(name, k, isolate_receipt(name, k <= int(mark)))
            for k in range(1, repeats + 1)
            for name, mark in zip(ISOLATE_NAMES, pattern) if mark != "-"]


def isolate_receipts(pattern):
    return [r for _, _, r in isolate_rounds(pattern)]


def as_schema_2(r):
    """A receipt as the state campaign's probe wrote it: no stage_reached."""
    old = copy.deepcopy(r)
    old["schema_version"] = 2
    for step in old["steps"]:
        del step["stage_reached"]
    return old


def as_schema_1(r):
    """A receipt as the first campaign's probe wrote it: no state fields."""
    old = as_schema_2(r)
    old["schema_version"] = 1
    for step in old["steps"]:
        del step["state"], step["failed_call"]
    return old


def of(all_receipts, sequence):
    (found,) = [r for r in all_receipts if r["sequence"] == sequence]
    return found


def of_first(all_receipts, sequence):
    """The first receipt of a sequence, as of() in the doctest."""
    return next(r for r in all_receipts if r["sequence"] == sequence)


def run_log_of(r):
    """What the probe process logs for a receipt."""
    lines = [MARKER, "[xllama] headless d3d12queues: starting\n",
             f"[xllama] d3d12queues: host={r['host']} sequence={r['sequence']}\n"]
    lines += [f"[xllama] d3d12queues: step {i} {s['kind']} {s.get('state') or s['queue_type']}\n"
              for i, s in enumerate(r["steps"])]
    lines.append(f"[xllama] d3d12queues: done sequence={r['sequence']} steps={len(r['steps'])} "
                 f"error={r['error'] or '-'}\n")
    return "".join(lines)


def cpp_cases(array="cases", kind="Case"):
    """The truth-table cases of the C++ doctest: (pattern, classification, reason)."""
    source = CPP_TEST.read_text()
    table = source[source.index(f"const {kind} {array}[] = {{"):
                   source.index(f"for (const auto& c : {array})")]
    found = re.findall(r'\{"([YN0-9-]+)",\s*"([\w:,-]+)",\s*((?:"[^"]*"\s*)+)\}', table)
    return [(pattern, classification, "".join(re.findall(r'"([^"]*)"', reason)))
            for pattern, classification, reason in found]


def write_set(directory, all_receipts, logs=True):
    for r in all_receipts:
        path = Path(directory) / gate.receipt_name(r["sequence"])
        path.write_text(json.dumps(r))
        if logs:
            path.with_suffix(".log").write_text(run_log_of(r))


class QueueProbe(unittest.TestCase):
    def test_sequences_and_schema_come_from_the_header(self):
        def step(kind, queue_type, queue_step):
            return {"kind": kind, "queue_type": queue_type, "queue_step": queue_step}
        self.assertEqual(TABLE, {
            "copy-only": [step("create", "copy", 0)],
            "copy-first": [step("create", "copy", 0), step("create", "direct", 1),
                           step("create", "compute", 2)],
            "default-order": [step("create", "direct", 0), step("create", "compute", 1),
                              step("release", "compute", 1), step("create", "copy", 3)],
            "compute-held": [step("create", "direct", 0), step("create", "compute", 1),
                             step("create", "copy", 2)],
            "third-direct": [step("create", "direct", 0), step("create", "compute", 1),
                             step("create", "direct", 2)],
            "third-compute": [step("create", "direct", 0), step("create", "compute", 1),
                              step("create", "compute", 2)],
        })
        self.assertEqual(NAMES[:gate.COPY_SEQUENCES],
                         ["copy-only", "copy-first", "default-order", "compute-held"])
        self.assertEqual(gate.schema_version(), 3)
        text = gate.PROBE_HEADER.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "probe.h"
            header.write_text(text.replace('{"copy-only", "+copy"}', '{"copy-twice", "+copy +copy -0"}')
                              .replace("kD3d12QueueProbeSchema = 3", "kD3d12QueueProbeSchema = 4"))
            self.assertEqual(gate.schema_version(header), 4)
            changed = gate.sequences(header)
            self.assertEqual(list(changed)[0], "copy-twice")
            self.assertEqual(changed["copy-twice"], [step("create", "copy", 0), step("create", "copy", 1),
                                                     step("release", "copy", 0)])
            for broken, message in ((text.replace('"+copy"}', '"+blit"}'), "malformed step"),
                                    (text.replace('"+direct +compute -1 +copy"', '"-0 +copy"'),
                                     "malformed step"),
                                    (text.replace('"+direct +compute -1 +copy"', '"+direct -0 -1"'),
                                     "malformed step"),
                                    (text.replace('{"copy-first"', '{"copy-only"'), "listed twice"),
                                    (text.replace("kD3d12QueueSequences[]", "kSequences[]"),
                                     "no kD3d12QueueSequences table"),
                                    (text.replace('"+copy"}', '"=executed"}'), "no COPY create"),
                                    (text.replace('"+copy"}', '"+copy =executed"}'),
                                     "no COPY create")):
                header.write_text(broken)
                with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                    gate.sequences(header)

    def test_state_sequences_come_from_the_header(self):
        def state(name, index):
            return {"kind": "state", "queue_type": "", "queue_step": index, "state": name}

        def copy_at(index):
            return {"kind": "create", "queue_type": "copy", "queue_step": index}
        states = ["executed", "timestamps", "pipeline", "commands", "buffers"]
        self.assertEqual(gate.states(), states)
        expected = {f"state-{name}": [state(name, 0), copy_at(1)] for name in states}
        expected["state-all"] = [state(name, i) for i, name in enumerate(states)] + [copy_at(5)]
        self.assertEqual(STATE_TABLE, expected)
        self.assertEqual(list(STATE_TABLE), list(expected))
        self.assertFalse(set(STATE_TABLE) & set(TABLE))
        text = gate.PROBE_HEADER.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "probe.h"
            for broken, message in (
                    (text.replace('"=executed +copy"', '"=blit +copy"'), "malformed step"),
                    (text.replace('"=executed +copy"', '"=executed -0 +copy"'), "malformed step"),
                    (text.replace("kD3d12QueueStateSequences[]", "kStateSequences[]"),
                     "no kD3d12QueueStateSequences table"),
                    (text.replace("kD3d12QueueStates[]", "kStates[]"), "no kD3d12QueueStates")):
                header.write_text(broken)
                with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                    gate.sequences(header, campaign="state")
        with self.assertRaisesRegex(ValueError, "unknown campaign"):
            gate.sequences(campaign="other")

    def test_state_truth_table_is_the_one_the_device_code_is_tested_against(self):
        cases = cpp_cases("state_cases", "StateCase")
        self.assertGreaterEqual(len(cases), 15)
        self.assertEqual({c.split(":")[0] for _, c, _ in cases},
                         {"cause", "any_state", "combination", "not_in_listed_state",
                          "inconclusive"})
        for pattern, classification, reason in cases:
            with self.subTest(pattern=pattern):
                self.assertEqual(gate.classify(state_receipts(pattern), campaign="state"),
                                 (classification, reason))

    def test_every_state_pattern_has_exactly_the_outcome_the_table_gives_it(self):
        counts = {}
        for marks in itertools.product("YN", repeat=6):
            pattern = "".join(marks)
            classification, reason = gate.classify(state_receipts(pattern), campaign="state")
            self.assertTrue(reason and "\n" not in reason)
            refused, all_refused = pattern[:5].count("N"), pattern[5] == "N"
            if all_refused and refused == 1:
                self.assertEqual(classification, "cause:" + gate.states()[pattern.index("N")])
            kind = classification.split(":")[0]
            counts[kind] = counts.get(kind, 0) + 1
            self.assertEqual(kind == "any_state", all_refused and refused >= 2, pattern)
            self.assertEqual(kind == "combination", all_refused and refused == 0, pattern)
            self.assertEqual(kind == "not_in_listed_state", pattern == "YYYYYY", pattern)
        self.assertEqual(counts, {"cause": 5, "any_state": 26, "combination": 1,
                                  "not_in_listed_state": 1, "inconclusive": 31})

    def test_state_receipts_that_cannot_be_read_together_are_inconclusive(self):
        # The same reasons, word for word, as the doctest.
        source = re.sub(r'"\s*\n\s*"', "", CPP_TEST.read_text())

        def state_step(sequence, index, **fields):
            def apply(all_receipts):
                of(all_receipts, sequence)["steps"][index].update(fields)
            return apply

        def removed(sequence, index):
            def apply(all_receipts):
                of(all_receipts, sequence)["steps"][index]["after"][
                    "device_removed_reason_hresult"] = DEVICE_HUNG
            return apply

        def change(sequence, **fields):
            def apply(all_receipts):
                of(all_receipts, sequence).update(fields)
            return apply
        for pattern, mutate, reason in (
                ("YNYYYN", lambda a: a.append(receipt("copy-only", True)),
                 "receipt for unknown sequence 'copy-only'"),
                ("YNYYYN", lambda a: a.append(receipt("state-pipeline", True)),
                 "two receipts for state-pipeline"),
                ("YNYYYN", change("state-all", host="xbox-series-x-declared"),
                 "receipts declare different hosts: xbox-series-s-declared, xbox-series-x-declared"),
                ("YNYYYN", change("state-buffers", app_memory_limit_mb=1024),
                 "receipts record different app_memory_limit_mb: 5120, 1024"),
                ("YNYYYN", change("state-commands", steps=[], error="D3D12CreateDevice hr=0x887a0004"),
                 "state-commands: probe error: D3D12CreateDevice hr=0x887a0004"),
                ("YNYYYN", change("state-all", steps=receipt("state-buffers", True)["steps"]),
                 "state-all: steps differ from the sequence table"),
                ("YNYYYN", state_step("state-executed", 0, state="buffers"),
                 "state-executed: steps differ from the sequence table"),
                ("YNYYYN", state_step("state-pipeline", 0, created=False,
                                      create_hresult=OUT_OF_MEMORY,
                                      failed_call="CreateComputePipelineState"),
                 "state-pipeline: state pipeline was not built "
                 "(CreateComputePipelineState hr=0x8007000e)"),
                ("YYYYYY", state_step("state-all", 0, created=False, create_hresult=0x80004005,
                                      failed_call="fence wait"),
                 "state-all: state executed was not built (fence wait hr=0x80004005)"),
                ("YNYYYN", removed("state-executed", 0),
                 "state-executed: device removed while the state was built (0x887a0006), "
                 "before the COPY create"),
                ("YYYYYY", removed("state-all", 1),
                 "state-all: device removed while the state was built (0x887a0006), "
                 "before the COPY create")):
            with self.subTest(reason=reason):
                all_receipts = state_receipts(pattern)
                mutate(all_receipts)
                self.assertEqual(gate.classify(all_receipts, campaign="state"),
                                 ("inconclusive", reason))
                self.assertIn(reason, source)
        # Each campaign reads only its own table.
        self.assertEqual(gate.classify(state_receipts("YNYYYN")),
                         ("inconclusive", "receipt for unknown sequence 'state-executed'"))
        self.assertEqual(gate.classify(list(reversed(state_receipts("YNYYYN"))),
                                       campaign="state")[0], "cause:timestamps")

    def test_init_sequences_come_from_the_header(self):
        stages = ["device", "queue", "list", "root", "pipelines_mmv", "pipelines_other",
                  "timestamps", "staging", "backend", "first_dispatch", "selftest"]
        self.assertEqual(gate.init_stages(), stages)
        expected = {f"init-{stage}": [
            {"kind": "init", "queue_type": "", "queue_step": 0, "state": stage},
            {"kind": "create", "queue_type": "copy", "queue_step": 1}] for stage in stages}
        self.assertEqual(INIT_TABLE, expected)
        self.assertEqual(list(INIT_TABLE), list(expected))
        self.assertFalse(set(INIT_TABLE) & (set(TABLE) | set(STATE_TABLE)))
        text = gate.PROBE_HEADER.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "probe.h"
            for broken, message in (
                    (text.replace('"@root +copy"', '"@roots +copy"'), "malformed step"),
                    (text.replace('"@root +copy"', '"+direct @root +copy"'),
                     "init step that is not the first"),
                    (text.replace('"@root +copy"', '"@root @list +copy"'),
                     "init step that is not the first"),
                    (text.replace('"@root +copy"', '"@root =executed +copy"'),
                     "mixes an init step with state"),
                    (text.replace('"@root +copy"', '"@root +direct"'), "no COPY create"),
                    (text.replace("kD3d12QueueInitSequences[]", "kInitSequences[]"),
                     "no kD3d12QueueInitSequences table"),
                    (text.replace("kD3d12InitStages[]", "kStages[]"), "no kD3d12InitStages")):
                header.write_text(broken)
                with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                    gate.sequences(header, campaign="init")

    def test_init_truth_table_is_the_one_the_device_code_is_tested_against(self):
        cases = cpp_cases("init_cases", "InitCase")
        self.assertGreaterEqual(len(cases), 12)
        self.assertEqual({c.split(":")[0] for _, c, _ in cases},
                         {"first_refusal_after", "never_refused", "non_monotonic",
                          "inconclusive"})
        for pattern, classification, reason in cases:
            with self.subTest(pattern=pattern):
                self.assertEqual(gate.classify(init_receipts(pattern), campaign="init"),
                                 (classification, reason))

    def test_every_init_pattern_has_exactly_the_outcome_the_table_gives_it(self):
        counts = {}
        for marks in itertools.product("YN", repeat=len(INIT_NAMES)):
            pattern = "".join(marks)
            classification, reason = gate.classify(init_receipts(pattern), campaign="init")
            self.assertTrue(reason and "\n" not in reason)
            kind = classification.split(":")[0]
            counts[kind] = counts.get(kind, 0) + 1
            first_n = pattern.find("N")
            monotonic = first_n < 0 or "Y" not in pattern[first_n:]
            self.assertEqual(kind == "never_refused", first_n < 0, pattern)
            self.assertEqual(kind == "non_monotonic", not monotonic, pattern)
            if monotonic and first_n >= 0:
                self.assertEqual(classification,
                                 "first_refusal_after:" + gate.init_stages()[first_n])
        self.assertEqual(counts, {"first_refusal_after": 11, "never_refused": 1,
                                  "non_monotonic": 2036})

    def test_init_receipts_that_cannot_be_read_together_are_inconclusive(self):
        # The same reasons, word for word, as the doctest.
        source = re.sub(r'"\s*\n\s*"', "", CPP_TEST.read_text())

        def init_step(sequence, **fields):
            def apply(all_receipts):
                of(all_receipts, sequence)["steps"][0].update(fields)
            return apply

        def change(sequence, **fields):
            def apply(all_receipts):
                of(all_receipts, sequence).update(fields)
            return apply

        def removed_by_init(all_receipts):
            of(all_receipts, "init-selftest")["steps"][0]["after"][
                "device_removed_reason_hresult"] = DEVICE_HUNG

        def removed_before(all_receipts):
            of(all_receipts, "init-device")["before"]["device_removed_reason_hresult"] = DEVICE_HUNG
        for pattern, mutate, reason in (
                ("YYYYNNNNNNN", lambda a: a.append(receipt("state-all", True)),
                 "receipt for unknown sequence 'state-all'"),
                ("YYYYNNNNNNN", lambda a: a.append(receipt("init-root", False)),
                 "two receipts for init-root"),
                ("YYYYNNNNNNN", change("init-selftest", host="xbox-series-x-declared"),
                 "receipts declare different hosts: xbox-series-s-declared, xbox-series-x-declared"),
                ("YYYYNNNNNNN", change("init-queue", app_memory_limit_mb=1024),
                 "receipts record different app_memory_limit_mb: 5120, 1024"),
                ("YYYYNNNNNNN", change("init-list", steps=[],
                                       error="d3d12 backend init: D3D12CreateDevice hr=0x887a0004"),
                 "init-list: probe error: d3d12 backend init: D3D12CreateDevice hr=0x887a0004"),
                ("YYYYNNNNNNN", change("init-root", steps=receipt("init-list", True)["steps"]),
                 "init-root: steps differ from the sequence table"),
                ("YYYYNNNNNNN", init_step("init-pipelines_mmv", created=False,
                                          create_hresult=OUT_OF_MEMORY,
                                          failed_call="CreateComputePipelineState",
                                          stage_reached="root"),
                 "init-pipelines_mmv: init stopped after root, before pipelines_mmv "
                 "(CreateComputePipelineState hr=0x8007000e)"),
                ("YYYYYYYYYYY", init_step("init-device", created=False, create_hresult=0x80004005,
                                          failed_call="adapter is not cache-coherent UMA",
                                          stage_reached=""),
                 "init-device: init stopped after no stage, before device (adapter is not "
                 "cache-coherent UMA hr=0x80004005)"),
                ("YYYYNNNNNNN", removed_by_init,
                 "init-selftest: device removed by the init (0x887a0006), before the COPY create"),
                ("YYYYNNNNNNN", removed_before,
                 "init-device: device already removed before the first step (0x887a0006)")):
            with self.subTest(reason=reason):
                all_receipts = init_receipts(pattern)
                mutate(all_receipts)
                self.assertEqual(gate.classify(all_receipts, campaign="init"),
                                 ("inconclusive", reason))
                self.assertIn(reason, source)
        # Each campaign reads only its own table.
        for campaign in ("queues", "state"):
            self.assertEqual(gate.classify(init_receipts("YYYYNNNNNNN"), campaign=campaign),
                             ("inconclusive", "receipt for unknown sequence 'init-device'"))
        self.assertEqual(gate.classify(list(reversed(init_receipts("YYYYNNNNNNN"))),
                                       campaign="init")[0], "first_refusal_after:pipelines_mmv")

    def test_init_receipts_are_records(self):
        built = receipt("init-selftest", False)
        self.assertEqual(gate.check_receipt(copy.deepcopy(built), table=INIT_TABLE,
                                            log=run_log_of(built)), built)
        stopped = dict(created=False, create_hresult=0x80004005,
                       failed_call="q4_0: graph_compute failed", stage_reached="backend")
        for change, message in (
                (lambda r: r["steps"][0].update(stopped), None),
                (lambda r: r["steps"][0].update(stopped, stage_reached=""), None),
                (lambda r: r["steps"][0].update(stopped, failed_call=""),
                 "an init that did not reach its stage names no failed call"),
                (lambda r: r["steps"][0].update(stopped, stage_reached="selftest"),
                 "an init that did not reach its stage reports it as reached"),
                (lambda r: r["steps"][0].update(stopped, stage_reached="pipelines"),
                 "stage_reached 'pipelines' is not an earlier stage"),
                (lambda r: r["steps"][0].update(stage_reached="first_dispatch"),
                 "an init that reached its stage reports another"),
                (lambda r: r["steps"][0].update(failed_call="Close"),
                 "an init that reached its stage names a failed call"),
                (lambda r: r["steps"][0].update(create_hresult=OUT_OF_MEMORY),
                 "an init that reached its stage records a failure"),
                (lambda r: r["steps"][0].update(released=True), "an init step is released"),
                (lambda r: r["steps"][1].update(stage_reached="device"),
                 "a create step reports a stage"),
                (lambda r: r["before"].update(memory_queried=True, local_budget_bytes=1),
                 "an init sequence records a device before its init step"),
                (lambda r: r["steps"][0].pop("stage_reached"),
                 r"steps\[0\] fields differ from the schema: stage_reached")):
            broken = copy.deepcopy(built)
            change(broken)
            with self.subTest(message=message):
                if message is None:
                    gate.check_receipt(broken, table=INIT_TABLE)
                else:
                    with self.assertRaisesRegex(ValueError, message):
                        gate.check_receipt(broken, table=INIT_TABLE)
        # A schema 2 receipt cannot hold an init step.
        with self.assertRaisesRegex(ValueError, "schema 2 receipt has an init step"):
            gate.check_receipt(as_schema_2(built), table=INIT_TABLE)
        # Other steps record no stage, at schema 3 as well.
        state = receipt("state-all", True)
        state["steps"][0]["stage_reached"] = "device"
        with self.assertRaisesRegex(ValueError, "a state step reports a stage"):
            gate.check_receipt(state, table=STATE_TABLE)
        # The run with knob files is not the run the refusals were recorded under.
        log = run_log_of(built)
        defaults = ("[xllama] d3d12: prefill_columns=1\n[xllama] d3d12: bias_add=0\n"
                    "[xllama] d3d12: rope=0\n[xllama] d3d12: segment=0\n"
                    "[xllama] d3d12: dispatch_timing=0\n")
        gate.check_receipt(copy.deepcopy(built), table=INIT_TABLE, log=defaults + log)
        for knob in ("prefill_columns=4", "bias_add=1", "rope=1", "segment=1",
                     "dispatch_timing=1"):
            with self.subTest(knob=knob), self.assertRaisesRegex(
                    ValueError, f"a d3d12 knob is set in this launch: {knob}"):
                gate.check_receipt(copy.deepcopy(built), table=INIT_TABLE,
                                   log=f"[xllama] d3d12: {knob}\n" + log)

    def test_capture_sequences_come_from_the_header(self):
        # The init step is step 0: a release names the COMPUTE create by its index from there.
        expected = {
            "capture-backend": [
                {"kind": "init", "queue_type": "", "queue_step": 0, "state": "backend"},
                {"kind": "create", "queue_type": "compute", "queue_step": 1},
                {"kind": "release", "queue_type": "compute", "queue_step": 1},
                {"kind": "create", "queue_type": "copy", "queue_step": 3}],
            "capture-selftest": [
                {"kind": "init", "queue_type": "", "queue_step": 0, "state": "selftest"},
                {"kind": "create", "queue_type": "compute", "queue_step": 1},
                {"kind": "release", "queue_type": "compute", "queue_step": 1},
                {"kind": "create", "queue_type": "copy", "queue_step": 3}],
            "capture-selftest-direct": [
                {"kind": "init", "queue_type": "", "queue_step": 0, "state": "selftest"},
                {"kind": "create", "queue_type": "direct", "queue_step": 1},
                {"kind": "create", "queue_type": "compute", "queue_step": 2},
                {"kind": "release", "queue_type": "compute", "queue_step": 2},
                {"kind": "create", "queue_type": "copy", "queue_step": 4}]}
        self.assertEqual(CAPTURE_TABLE, expected)
        self.assertEqual(list(CAPTURE_TABLE), list(expected))
        self.assertFalse(set(CAPTURE_TABLE) & (set(TABLE) | set(STATE_TABLE) | set(INIT_TABLE)))
        text = gate.PROBE_HEADER.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "probe.h"
            row = '"@backend +compute -1 +copy"'
            for broken, message in (
                    # A release cannot name the init step, nor a step that does not exist yet.
                    (text.replace(row, '"@backend +compute -0 +copy"'), "malformed step"),
                    (text.replace(row, '"@backend +compute -2 +copy"'), "malformed step"),
                    (text.replace(row, '"+compute @backend -0 +copy"'),
                     "init step that is not the first"),
                    (text.replace(row, '"@backend +compute -1"'), "no COPY create"),
                    (text.replace("kD3d12QueueCaptureSequences[]", "kCaptureSequences[]"),
                     "no kD3d12QueueCaptureSequences table")):
                header.write_text(broken)
                with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                    gate.sequences(header, campaign="capture")

    def test_capture_truth_table_is_the_one_the_device_code_is_tested_against(self):
        cases = cpp_cases("capture_cases", "CaptureCase")
        self.assertGreaterEqual(len(cases), 9)
        self.assertEqual({c.split(":")[0] for _, c, _ in cases},
                         {"reproduced", "not_reproducible", "inconclusive"})
        for pattern, classification, reason in cases:
            with self.subTest(pattern=pattern):
                self.assertEqual(gate.classify(capture_receipts(pattern), campaign="capture"),
                                 (classification, reason))

    def test_every_capture_pattern_has_exactly_the_outcome_the_table_gives_it(self):
        counts = {}
        for marks in itertools.product("YN", repeat=len(CAPTURE_NAMES)):
            pattern = "".join(marks)
            classification, reason = gate.classify(capture_receipts(pattern), campaign="capture")
            self.assertTrue(reason and "\n" not in reason)
            refused = [name for name, mark in zip(CAPTURE_NAMES, pattern) if mark == "N"]
            expected = "reproduced:" + ",".join(refused) if refused else "not_reproducible"
            self.assertEqual(classification, expected, pattern)
            kind = classification.split(":")[0]
            counts[kind] = counts.get(kind, 0) + 1
        self.assertEqual(counts, {"reproduced": 7, "not_reproducible": 1})

    def test_capture_receipts_that_cannot_be_read_together_are_inconclusive(self):
        # The same reasons, word for word, as the doctest.
        source = re.sub(r'"\s*\n\s*"', "", CPP_TEST.read_text())

        def step(sequence, index, **fields):
            def apply(all_receipts):
                of(all_receipts, sequence)["steps"][index].update(fields)
            return apply

        def change(sequence, **fields):
            def apply(all_receipts):
                of(all_receipts, sequence).update(fields)
            return apply

        def removed_after(sequence, index):
            def apply(all_receipts):
                of(all_receipts, sequence)["steps"][index]["after"][
                    "device_removed_reason_hresult"] = DEVICE_HUNG
            return apply

        def removed_before(all_receipts):
            of(all_receipts, "capture-backend")["before"]["device_removed_reason_hresult"] = (
                DEVICE_HUNG)
        for mutate, reason in (
                (lambda a: a.append(receipt("init-selftest", True)),
                 "receipt for unknown sequence 'init-selftest'"),
                (lambda a: a.append(receipt("capture-backend", False)),
                 "two receipts for capture-backend"),
                (change("capture-selftest", host="xbox-series-x-declared"),
                 "receipts declare different hosts: xbox-series-s-declared, xbox-series-x-declared"),
                (change("capture-selftest-direct", app_memory_limit_mb=1024),
                 "receipts record different app_memory_limit_mb: 5120, 1024"),
                (change("capture-backend", steps=[],
                        error="d3d12 backend init: D3D12CreateDevice hr=0x887a0004"),
                 "capture-backend: probe error: d3d12 backend init: D3D12CreateDevice "
                 "hr=0x887a0004"),
                (change("capture-selftest",
                        steps=receipt("capture-selftest-direct", True)["steps"]),
                 "capture-selftest: steps differ from the sequence table"),
                (change("capture-selftest", steps=receipt("init-selftest", True)["steps"]),
                 "capture-selftest: steps differ from the sequence table"),
                (step("capture-selftest", 0, created=False, create_hresult=0x80004005,
                      failed_call="q4_0: graph_compute failed", stage_reached="first_dispatch"),
                 "capture-selftest: init stopped after first_dispatch, before selftest "
                 "(q4_0: graph_compute failed hr=0x80004005)"),
                (step("capture-backend", 1, created=False, create_hresult=OUT_OF_MEMORY),
                 "capture-backend: step 1 (create compute) was refused, before the COPY create"),
                (step("capture-selftest-direct", 1, created=False, create_hresult=OUT_OF_MEMORY),
                 "capture-selftest-direct: step 1 (create direct) was refused, before the COPY "
                 "create"),
                (step("capture-selftest-direct", 3, released=False),
                 "capture-selftest-direct: step 3 (release compute) found no queue to release, "
                 "before the COPY create"),
                (removed_after("capture-selftest", 0),
                 "capture-selftest: device removed after step 0 (init selftest, 0x887a0006), "
                 "before the COPY create"),
                (removed_after("capture-selftest-direct", 3),
                 "capture-selftest-direct: device removed after step 3 (release compute, "
                 "0x887a0006), before the COPY create"),
                (removed_before,
                 "capture-backend: device already removed before the first step (0x887a0006)")):
            with self.subTest(reason=reason):
                all_receipts = capture_receipts("YNY")
                mutate(all_receipts)
                self.assertEqual(gate.classify(all_receipts, campaign="capture"),
                                 ("inconclusive", reason))
                self.assertIn(reason, source)
        # Each campaign reads only its own table.
        for campaign in ("queues", "state", "init"):
            self.assertEqual(gate.classify(capture_receipts("YNY"), campaign=campaign),
                             ("inconclusive", "receipt for unknown sequence 'capture-backend'"))
        self.assertEqual(gate.classify(list(reversed(capture_receipts("YNY"))),
                                       campaign="capture")[0], "reproduced:capture-selftest")

    def test_capture_receipts_are_records(self):
        for name in CAPTURE_NAMES:
            for created in (True, False):
                r = receipt(name, created)
                with self.subTest(name=name, created=created):
                    self.assertEqual(gate.check_receipt(copy.deepcopy(r), table=CAPTURE_TABLE,
                                                        log=run_log_of(r)), r)
        built = receipt("capture-selftest-direct", True)
        for change, message in (
                (lambda r: r["steps"][3].update(released=False),
                 "a release does not match the queue it releases"),
                (lambda r: r["steps"][2].update(stage_reached="selftest"),
                 "a create step reports a stage"),
                (lambda r: r["steps"][0].update(stage_reached="backend"),
                 "an init that reached its stage reports another"),
                (lambda r: r["before"].update(memory_queried=True, local_budget_bytes=1),
                 "an init sequence records a device before its init step")):
            broken = copy.deepcopy(built)
            change(broken)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                gate.check_receipt(broken, table=CAPTURE_TABLE)
        # The capture runs the backend's init, so a knob set in its launch is refused.
        with self.assertRaisesRegex(ValueError, "a d3d12 knob is set in this launch: rope=1"):
            gate.check_receipt(copy.deepcopy(built), table=CAPTURE_TABLE,
                               log="[xllama] d3d12: rope=1\n" + run_log_of(built))

    def test_isolate_sequences_come_from_the_header(self):
        # After the whole selftest; the init step is step 0, so a release names its create
        # by that count.
        init = {"kind": "init", "queue_type": "", "queue_step": 0, "state": "selftest"}

        def create(queue, index):
            return {"kind": "create", "queue_type": queue, "queue_step": index}

        def release(queue, index):
            return {"kind": "release", "queue_type": queue, "queue_step": index}
        expected = {
            "isolate-compute-release": [init, create("compute", 1), release("compute", 1),
                                        create("copy", 3)],
            "isolate-compute-held": [init, create("compute", 1), create("copy", 2)],
            "isolate-direct-compute-release": [init, create("direct", 1), create("compute", 2),
                                               release("compute", 2), create("copy", 4)],
            "isolate-direct-compute-held": [init, create("direct", 1), create("compute", 2),
                                            create("copy", 3)],
            "isolate-direct": [init, create("direct", 1), create("copy", 2)],
            "isolate-direct-release": [init, create("direct", 1), release("direct", 1),
                                       create("copy", 3)]}
        self.assertEqual(ISOLATE_TABLE, expected)
        self.assertEqual(list(ISOLATE_TABLE), list(expected))
        self.assertEqual(gate.isolate_repeats(), 3)
        # Two rows are the fourth run's sequences after the selftest, step for step.
        self.assertEqual(ISOLATE_TABLE["isolate-direct-compute-release"],
                         CAPTURE_TABLE["capture-selftest-direct"])
        self.assertEqual(ISOLATE_TABLE["isolate-compute-release"],
                         CAPTURE_TABLE["capture-selftest"])
        self.assertFalse(set(ISOLATE_TABLE) & (set(TABLE) | set(STATE_TABLE) | set(INIT_TABLE)
                                               | set(CAPTURE_TABLE)))
        text = gate.PROBE_HEADER.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "probe.h"
            row = '"@selftest +direct -1 +copy"'
            for broken, message in (
                    (text.replace(row, '"@selftest +direct -2 +copy"'), "malformed step"),
                    (text.replace(row, '"@selftest +direct -1"'), "no COPY create"),
                    (text.replace("kD3d12QueueIsolateSequences[]", "kIsolateSequences[]"),
                     "no kD3d12QueueIsolateSequences table")):
                header.write_text(broken)
                with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                    gate.sequences(header, campaign="isolate")
            header.write_text(text.replace("kD3d12QueueIsolateRepeats = 3;",
                                           "kD3d12QueueIsolateRepeats = three;"))
            with self.assertRaisesRegex(RuntimeError, "no kD3d12QueueIsolateRepeats"):
                gate.isolate_repeats(header)

    def test_isolate_truth_table_is_the_one_the_device_code_is_tested_against(self):
        cases = cpp_cases("isolate_cases", "IsolateCase")
        self.assertGreaterEqual(len(cases), 9)
        self.assertEqual({c for _, c, _ in cases},
                         {"no_hang", "compute_release", "compute_queue", "any_queue",
                          "unclassified", "inconclusive"})
        for pattern, classification, reason in cases:
            with self.subTest(pattern=pattern):
                self.assertEqual(gate.classify(isolate_receipts(pattern), campaign="isolate"),
                                 (classification, reason))

    def test_every_isolate_pattern_has_exactly_the_outcome_the_table_gives_it(self):
        def expected(p):
            a, b, c = "Y" in p[0] + p[2], "Y" in p[1] + p[3], "Y" in p[4] + p[5]
            if not (a or b or c):
                return "no_hang"
            if c:
                return "any_queue" if a or b else "unclassified"
            return "compute_queue" if b else "compute_release"
        counts = {}
        for marks in itertools.product("NY", repeat=len(ISOLATE_NAMES)):
            pattern = "".join(marks)
            hangs = pattern.replace("Y", "1").replace("N", "0")
            classification, reason = gate.classify(isolate_receipts(hangs), campaign="isolate")
            self.assertTrue(reason and "\n" not in reason)
            self.assertEqual(classification, expected(pattern), pattern)
            if classification == "unclassified":
                self.assertTrue(reason.startswith(f"hang pattern {pattern} "), reason)
            counts[classification] = counts.get(classification, 0) + 1
            # The release step condition: every removal first seen after the COPY create.
            late = isolate_receipts(hangs)
            for r in late:
                for step in r["steps"][1:-1]:
                    step["after"]["device_removed_reason_hresult"] = 0
            moved, _ = gate.classify(late, campaign="isolate")
            self.assertEqual(moved, "unclassified" if expected(pattern) == "compute_release"
                             else expected(pattern), pattern)
        self.assertEqual(counts, {"no_hang": 1, "compute_release": 3, "compute_queue": 12,
                                  "any_queue": 45, "unclassified": 3})

    def test_isolate_observation_is_the_first_removal_and_the_copy_create(self):
        source = re.sub(r'"\s*\n\s*"', "", CPP_TEST.read_text())
        # A release-sequence hang first seen at another step is unclassified.
        all_receipts = isolate_receipts("100000")
        of_first(all_receipts, "isolate-compute-release")["steps"][2]["after"][
            "device_removed_reason_hresult"] = 0
        classification, reason = gate.classify(all_receipts, campaign="isolate")
        self.assertEqual(classification, "unclassified")
        self.assertIn(reason, source)
        # A COPY refused with the device present is recorded, not a hang.
        all_receipts = isolate_receipts("000000")
        of_first(all_receipts, "isolate-direct")["steps"][2].update(created=False,
                                                              create_hresult=OUT_OF_MEMORY)
        classification, reason = gate.classify(all_receipts, campaign="isolate")
        self.assertEqual(classification, "no_hang")
        self.assertTrue(reason.endswith("; COPY refused with the device present: isolate-direct "
                                        "(0x8007000e)"))
        self.assertIn(reason, source)
        # A refused create followed by a removal is the removal.
        all_receipts = isolate_receipts("000000")
        held = of_first(all_receipts, "isolate-compute-held")
        held["steps"][1].update(created=False, create_hresult=OUT_OF_MEMORY)
        for step in held["steps"][1:]:
            step["after"]["device_removed_reason_hresult"] = DEVICE_HUNG
        self.assertEqual(gate.classify(all_receipts, campaign="isolate")[0], "compute_queue")
        # Any order of the receipts gives the same reading.
        self.assertEqual(gate.classify(list(reversed(isolate_receipts("203000"))),
                                       campaign="isolate"),
                         gate.classify(isolate_receipts("203000"), campaign="isolate"))
        # The statement records each launch's observation by its receipt name.
        with tempfile.TemporaryDirectory() as tmp:
            for name, k, r in isolate_rounds("100000"):
                path = Path(tmp) / gate.receipt_name(name, k)
                path.write_text(json.dumps(r))
                path.with_suffix(".log").write_text(run_log_of(r))
            statement, found = gate.verify_directory(tmp, "xbox-series-s", campaign="isolate")
        self.assertEqual(statement["classification"], "compute_release")
        self.assertEqual(list(found), [f"{name}-r{k}" for k in (1, 2, 3)
                                       for name in ISOLATE_NAMES])
        self.assertEqual(statement["observations"]["isolate-compute-release-r1"],
                         {"removed_after_step": 2, "removed_reason_hresult": DEVICE_HUNG,
                          "copy_create_hresult": DEVICE_REMOVED})
        self.assertEqual(statement["observations"]["isolate-compute-release-r2"],
                         {"removed_after_step": None, "removed_reason_hresult": 0,
                          "copy_create_hresult": 0})
        self.assertEqual(len(statement["observations"]), 18)

    def test_isolate_directory_holds_exactly_its_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            rounds = isolate_rounds("000000")
            for name, k, r in rounds[:-1]:  # the last launch is missing
                path = Path(tmp) / gate.receipt_name(name, k)
                path.write_text(json.dumps(r))
            statement, _ = gate.verify_directory(tmp, campaign="isolate")
            self.assertEqual((statement["classification"], statement["reason"]),
                             ("inconclusive", "receipt counts differ from 3 per sequence: "
                              "isolate-direct-release 2"))
            self.assertIsNone(statement["observations"]["isolate-direct-release-r3"])
            # A launch past the repeat count, or a receipt without its launch number, is not
            # a receipt of this campaign.
            for stray in ("d3d12-queues-isolate-direct-r4.json", "d3d12-queues-isolate-direct.json"):
                (Path(tmp) / stray).write_text("{}")
                with self.subTest(stray=stray), self.assertRaisesRegex(
                        ValueError, "is not a receipt of a sequence in the table"):
                    gate.verify_directory(tmp, campaign="isolate")
                (Path(tmp) / stray).unlink()
            # A receipt filed under another launch's sequence is refused by name.
            other = Path(tmp) / gate.receipt_name("isolate-direct", 3)
            other.write_text(json.dumps(isolate_receipt("isolate-direct-release", False)))
            with self.assertRaisesRegex(ValueError, "d3d12-queues-isolate-direct-r3.json: sequence "
                                                    "'isolate-direct-release'"):
                gate.verify_directory(tmp, campaign="isolate")
            # Under another repeat count, launches past it are not this campaign's receipts.
            with self.assertRaisesRegex(ValueError, "d3d12-queues-isolate-compute-held-r2.json "
                                                    "is not a receipt"):
                gate.verify_directory(tmp, campaign="isolate", repeats=1)
        with tempfile.TemporaryDirectory() as tmp:
            for name, k, r in isolate_rounds("000000", repeats=1):
                (Path(tmp) / gate.receipt_name(name, k)).write_text(json.dumps(r))
            statement, _ = gate.verify_directory(tmp, campaign="isolate", repeats=1)
            self.assertEqual(statement["classification"], "no_hang")
            self.assertIn("isolate-direct 0/1", statement["reason"])
        self.assertEqual(gate.receipt_name("copy-only"), "d3d12-queues-copy-only.json")
        self.assertEqual(gate.receipt_name("isolate-direct", 2),
                         "d3d12-queues-isolate-direct-r2.json")

    def test_isolate_receipts_that_cannot_be_read_together_are_inconclusive(self):
        # The same reasons, word for word, as the doctest.
        source = re.sub(r'"\s*\n\s*"', "", CPP_TEST.read_text())

        def step(sequence, index, **fields):
            def apply(all_receipts):
                of_first(all_receipts, sequence)["steps"][index].update(fields)
            return apply

        def change(sequence, **fields):
            def apply(all_receipts):
                of_first(all_receipts, sequence).update(fields)
            return apply

        def removed_after(sequence, index):
            def apply(all_receipts):
                of_first(all_receipts, sequence)["steps"][index]["after"][
                    "device_removed_reason_hresult"] = DEVICE_HUNG
            return apply

        def removed_before(all_receipts):
            of_first(all_receipts, "isolate-direct")["before"][
                "device_removed_reason_hresult"] = DEVICE_HUNG
        for mutate, reason in (
                (lambda a: a.append(receipt("capture-selftest-direct", True)),
                 "receipt for unknown sequence 'capture-selftest-direct'"),
                (lambda a: a.append(isolate_receipt("isolate-direct", False)),
                 "receipt counts differ from 3 per sequence: isolate-direct 4"),
                (lambda a: a.pop(1),
                 "receipt counts differ from 3 per sequence: isolate-compute-held 2"),
                (change("isolate-direct", host="xbox-series-x-declared"),
                 "receipts declare different hosts: xbox-series-s-declared, xbox-series-x-declared"),
                (change("isolate-direct-release", app_memory_limit_mb=1024),
                 "receipts record different app_memory_limit_mb: 5120, 1024"),
                (change("isolate-compute-release", steps=[],
                        error="d3d12 backend init: D3D12CreateDevice hr=0x887a0004"),
                 "isolate-compute-release: probe error: d3d12 backend init: D3D12CreateDevice "
                 "hr=0x887a0004"),
                (change("isolate-direct",
                        steps=receipt("isolate-direct-compute-held", True)["steps"]),
                 "isolate-direct: steps differ from the sequence table"),
                (step("isolate-direct", 0, created=False, create_hresult=0x80004005,
                      failed_call="q4_0: graph_compute failed", stage_reached="first_dispatch"),
                 "isolate-direct: init stopped after first_dispatch, before selftest "
                 "(q4_0: graph_compute failed hr=0x80004005)"),
                (removed_after("isolate-direct", 0),
                 "isolate-direct: device removed after step 0 (init selftest, 0x887a0006), "
                 "before the queue steps"),
                (removed_before,
                 "isolate-direct: device already removed before the first step (0x887a0006)"),
                (step("isolate-compute-held", 1, created=False, create_hresult=OUT_OF_MEMORY),
                 "isolate-compute-held: step 1 (create compute) was refused (0x8007000e) with "
                 "the device present"),
                (step("isolate-direct", 1, created=False, create_hresult=OUT_OF_MEMORY),
                 "isolate-direct: step 1 (create direct) was refused (0x8007000e) with the "
                 "device present"),
                (step("isolate-direct-release", 2, released=False),
                 "isolate-direct-release: step 2 (release direct) found no queue to release, "
                 "with the device present")):
            with self.subTest(reason=reason):
                all_receipts = isolate_receipts("100000")
                mutate(all_receipts)
                self.assertEqual(gate.classify(all_receipts, campaign="isolate"),
                                 ("inconclusive", reason))
                self.assertIn(reason, source)
        self.assertEqual(gate.classify(isolate_receipts("100000"), campaign="isolate",
                                       repeats=4)[1],
                         "receipt counts differ from 4 per sequence: isolate-compute-release 3, "
                         "isolate-compute-held 3, isolate-direct-compute-release 3, "
                         "isolate-direct-compute-held 3, isolate-direct 3, "
                         "isolate-direct-release 3")
        # Each campaign reads only its own table.
        for campaign in ("queues", "state", "init", "capture"):
            self.assertEqual(gate.classify(isolate_receipts("100000"), campaign=campaign),
                             ("inconclusive",
                              "receipt for unknown sequence 'isolate-compute-release'"))
        self.assertEqual(gate.classify(capture_receipts("YYY"), campaign="isolate"),
                         ("inconclusive", "receipt for unknown sequence 'capture-backend'"))

    def test_isolate_receipts_are_records(self):
        for name in ISOLATE_NAMES:
            for removed in (True, False):
                r = isolate_receipt(name, removed)
                with self.subTest(name=name, removed=removed):
                    self.assertEqual(gate.check_receipt(copy.deepcopy(r), table=ISOLATE_TABLE,
                                                        log=run_log_of(r)), r)
        # The isolate campaign runs the backend's init, so a knob set in its launch is refused.
        built = isolate_receipt("isolate-direct", False)
        with self.assertRaisesRegex(ValueError, "a d3d12 knob is set in this launch: bias_add=1"):
            gate.check_receipt(copy.deepcopy(built), table=ISOLATE_TABLE,
                               log="[xllama] d3d12: bias_add=1\n" + run_log_of(built))

    def test_the_recorded_capture_run_still_reads_as_it_did(self):
        statement, found = gate.verify_directory(RECORDED_CAPTURE, "xbox-series-s",
                                                 campaign="capture")
        self.assertEqual(statement["classification"], "inconclusive")
        self.assertEqual(statement["reason"],
                         "capture-selftest-direct: device removed after step 3 (release compute, "
                         "0x887a0006), before the COPY create")
        self.assertEqual(list(found), CAPTURE_NAMES)
        # The aborted attempt's one receipt is a record too, kept apart from the counted run.
        aborted = RECORDED_CAPTURE / "attempt1-aborted" / gate.receipt_name("capture-backend")
        r = gate.check_receipt(json.loads(aborted.read_text()), CAPTURE_TABLE, "xbox-series-s",
                               aborted.with_suffix(".log").read_text(), "capture-backend")
        self.assertEqual([s["after"]["device_removed_reason_hresult"] for s in r["steps"]],
                         [0, 0, DEVICE_HUNG, DEVICE_HUNG])
        self.assertEqual(gate.classify([r], campaign="capture"),
                         ("inconclusive", "missing sequences: capture-selftest, "
                          "capture-selftest-direct"))

    def test_the_recorded_init_run_still_reads_as_it_did(self):
        statement, found = gate.verify_directory(RECORDED_INIT, "xbox-series-s", campaign="init")
        self.assertEqual(statement["classification"], "never_refused")
        self.assertEqual(list(found), INIT_NAMES)

    def test_the_backend_init_runs_the_stages_in_the_header_order(self):
        """The static check of init_gpu: one stop mark per stage, in kD3d12InitStages order,
        each followed by the same early return, and no stop unless the probe asks."""
        source = BACKEND_INIT.read_text()
        body = source[source.index("bool init_gpu(Gpu& g) {"):]
        body = body[:body.index("\n}\n")]
        marks = re.findall(r"stop_after\(g, D3d12InitStage::(\w+)\)", body)
        gpu_stages = gate.init_stages()[:gate.init_gpu_stage_count()]
        self.assertEqual(marks, gpu_stages)
        self.assertEqual(len(re.findall(r"if \(stop_after\(g, D3d12InitStage::\w+\)\)\n"
                                        r"\s+return false;", body)), len(gpu_stages))
        # The last mark is the end of init_gpu.
        self.assertRegex(body, r"stop_after\(g, D3d12InitStage::staging\)\)\n\s+return false;\n"
                               r"\s+return true;$")
        # Nothing outside init_gpu marks a stage, in any file of the backend.
        backend = "".join(path.read_text() for path in BACKEND_FILES)
        self.assertEqual(len(re.findall(r"stop_after\(g, D3d12InitStage::", backend)),
                         len(gpu_stages))
        # The default limit is the whole init, and only ggml_d3d12_init_through lowers it.
        # Every assignment: the Gpu::Init field's default (ggml_d3d12_gpu.h), the file-scope
        # default, init_gpu's one read, and ggml_d3d12_init_through's.
        self.assertEqual(re.findall(r"^.*\b(?:init_)?stage_limit = .*$", backend, re.M),
                         ["        std::size_t stage_limit = kD3d12InitGpuStageCount;",
                          "std::size_t init_stage_limit = kD3d12InitGpuStageCount;",
                          "        g.init.stage_limit = init_stage_limit;",
                          "        init_stage_limit = init_want;"])
        through = source[source.index("D3d12InitThrough ggml_d3d12_init_through("):]
        self.assertIn("init_stage_limit = ", through[:through.index("\n}\n")])

    def test_the_recorded_state_run_still_reads_as_it_did(self):
        # Schema 2 receipts of the state campaign keep their verdict.
        statement, found = gate.verify_directory(RECORDED_STATE, campaign="state")
        self.assertEqual(statement["classification"], "not_in_listed_state")
        self.assertEqual(statement["schema_version"], 2)
        self.assertEqual(list(found), STATE_NAMES)

    def test_the_recorded_first_run_still_reads_as_it_did(self):
        # Schema 1 receipts of the queue campaign keep their verdict.
        statement, found = gate.verify_directory(RECORDED)
        self.assertEqual(statement["classification"], "copy_available")
        self.assertEqual(statement["schema_version"], 1)
        self.assertEqual(list(found), NAMES)
        self.assertTrue(all(r["schema_version"] == 1 for r in found.values()))

    def test_truth_table_is_the_one_the_device_code_is_tested_against(self):
        cases = cpp_cases()
        self.assertGreaterEqual(len(cases), 20)
        self.assertEqual({classification for _, classification, _ in cases},
                         set(gate.CLASSIFICATIONS))
        for pattern, classification, reason in cases:
            with self.subTest(pattern=pattern):
                self.assertEqual(gate.classify(receipts(pattern)), (classification, reason))

    def test_every_pattern_has_exactly_the_outcome_the_table_gives_it(self):
        counts = dict.fromkeys(gate.CLASSIFICATIONS, 0)
        named = {"NNNNYY": "H1_type", "YYNNNN": "H2_count", "YYNYYY": "H3_order"}
        for marks in itertools.product("YN", repeat=6):
            pattern = "".join(marks)
            classification, reason = gate.classify(receipts(pattern))
            counts[classification] += 1
            self.assertTrue(reason and "\n" not in reason)
            if pattern in named or classification in named.values():
                self.assertEqual(named.get(pattern), classification, pattern)
            if classification == "copy_available":
                self.assertEqual(pattern[:4], "YYYY")
            if classification == "H4_memory_or_other":
                self.assertNotIn(pattern[:4], ("NNNN", "YYYY", "YYNN", "YYNY"))
        self.assertEqual(counts, {"H1_type": 1, "H2_count": 1, "H3_order": 1, "copy_available": 4,
                                  "H4_memory_or_other": 48, "inconclusive": 9})

    def test_receipts_that_cannot_be_read_together_are_inconclusive(self):
        # The same reasons, word for word, as the last doctest case of CPP_TEST.
        source = CPP_TEST.read_text()

        def change(sequence, **fields):
            def apply(all_receipts):
                of(all_receipts, sequence).update(fields)
            return apply

        def refuse(sequence, index):
            def apply(all_receipts):
                of(all_receipts, sequence)["steps"][index].update(
                    created=False, create_hresult=OUT_OF_MEMORY)
            return apply

        def alter_step(sequence, index, **fields):
            def apply(all_receipts):
                of(all_receipts, sequence)["steps"][index].update(fields)
            return apply
        removed = dict(receipt("default-order", False)["before"],
                       device_removed_reason_hresult=DEVICE_HUNG)
        for pattern, mutate, reason in (
                ("NNNNYY", lambda a: a.append(receipt("copy-only", True, sequence="copy-last")),
                 "receipt for unknown sequence 'copy-last'"),
                ("NNNNYY", lambda a: a.append(receipt("compute-held", True)),
                 "two receipts for compute-held"),
                ("NNNNYY", change("third-direct", host="xbox-series-x-declared"),
                 "receipts declare different hosts: xbox-series-s-declared, xbox-series-x-declared"),
                ("NNNNYY", change("copy-first", app_memory_limit_mb=1024),
                 "receipts record different app_memory_limit_mb: 5120, 1024"),
                ("NNNNYY", change("copy-first", steps=[], error="D3D12CreateDevice hr=0x887a0004"),
                 "copy-first: probe error: D3D12CreateDevice hr=0x887a0004"),
                ("NNNNYY", change("default-order", before=removed),
                 "default-order: device already removed before the first step (0x887a0006)"),
                ("NNNNYY", change("default-order", steps=receipt("compute-held", False)["steps"]),
                 "default-order: steps differ from the sequence table"),
                ("NNNNYY", change("copy-only", steps=[]),
                 "copy-only: steps differ from the sequence table"),
                ("NNNNYY", alter_step("third-compute", 2, queue_type="copy"),
                 "third-compute: steps differ from the sequence table"),
                ("NNNNYY", alter_step("default-order", 2, queue_step=0),
                 "default-order: steps differ from the sequence table"),
                ("NNNNYY", refuse("compute-held", 0),
                 "compute-held: step 0 (create direct) was refused, which no hypothesis predicts"),
                ("YYYYYY", refuse("copy-first", 2),
                 "copy-first: step 2 (create compute) was refused, which no hypothesis predicts")):
            with self.subTest(reason=reason):
                all_receipts = receipts(pattern)
                mutate(all_receipts)
                self.assertEqual(gate.classify(all_receipts), ("inconclusive", reason))
                # The doctest expects the same sentence (its literals are split by the formatter).
                self.assertIn(reason, re.sub(r'"\s*\n\s*"', "", source))
        self.assertEqual(gate.classify([]), ("inconclusive", "missing sequences: " + ", ".join(NAMES)))
        self.assertEqual(gate.classify(list(reversed(receipts("NNNNYY"))))[0], "H1_type")
        hung = receipts("YYYYYY")
        of(hung, "copy-only")["steps"][0]["after"]["device_removed_reason_hresult"] = DEVICE_HUNG
        self.assertEqual(gate.classify(hung)[0], "copy_available")

    def test_receipt_schema_is_exact(self):
        good = receipt("default-order", False)
        self.assertEqual(gate.check_receipt(copy.deepcopy(good), hardware="xbox-series-s",
                                            log=run_log_of(good), sequence="default-order"), good)
        early = receipt("copy-only", True, sequence="copy-last", steps=[],
                        error="unknown sequence 'copy-last'")
        gate.check_receipt(early, log=run_log_of(early))
        gate.check_receipt(receipt("copy-only", True, steps=[], error="D3D12CreateDevice hr=0x887a0004"))
        for change, message in (
                (lambda r: r.update(schema_version=4), "unknown queue receipt schema 4"),
                (lambda r: r["steps"][0].pop("state"), r"steps\[0\] fields differ.*state"),
                (lambda r: r["steps"][0].update(state="executed"),
                 "steps differ from the sequence table"),
                (lambda r: r["steps"][3].update(failed_call="CreateCommandQueue"),
                 "a queue step names a failed call"),
                (lambda r: r.pop("before"), "fields differ from the schema: before"),
                (lambda r: r.update(extra=1), "fields differ from the schema: extra"),
                (lambda r: r.update(steps={}), "steps is not a list"),
                (lambda r: r["steps"][0].pop("created"), r"steps\[0\] fields differ"),
                (lambda r: r["steps"][3]["after"].pop("memory_queried"), r"steps\[3\].after fields differ"),
                (lambda r: r["steps"][0].update(created=1), r"steps\[0\].created is not a bool"),
                (lambda r: r["steps"][0].update(create_hresult=True), "create_hresult is not a non-negative"),
                (lambda r: r["steps"][0].update(queue_step=-1), "queue_step is not a non-negative"),
                (lambda r: r["before"].update(local_budget_bytes=1.5), "before.local_budget_bytes is not"),
                (lambda r: r.update(host=None), "host is not a str"),
                (lambda r: r.update(sequence="copy-last"), "unknown sequence 'copy-last'"),
                (lambda r: r.update(error="boom"), "a receipt with an error records steps"),
                (lambda r: r["steps"].pop(), "default-order: steps differ from the sequence table"),
                (lambda r: r["steps"][3].update(queue_type="compute"), "steps differ from the sequence table"),
                (lambda r: r["steps"][2].update(queue_step=0), "steps differ from the sequence table"),
                (lambda r: r.update(steps=receipt("compute-held", False)["steps"]),
                 "steps differ from the sequence table"),
                (lambda r: r["steps"][3].update(created=True), "created with a failure"),
                (lambda r: r["steps"][0].update(released=True), "a create is released"),
                (lambda r: r["steps"][2].update(released=False), "does not match the queue it releases"),
                (lambda r: r["steps"][2].update(create_hresult=1), "does not match the queue it releases"),
                (lambda r: r["steps"][1].update(create_hresult=1 << 32), "create_hresult is not a 32-bit"),
                (lambda r: r["before"].update(device_removed_reason_hresult=1 << 32),
                 "before.device_removed_reason_hresult is not a 32-bit"),
                (lambda r: r["steps"][1]["after"].update(memory_queried=False),
                 r"steps\[1\].after reports memory it did not query")):
            broken = copy.deepcopy(good)
            change(broken)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                gate.check_receipt(broken)
        # The first campaign's schema 1 receipts, without the state fields.
        self.assertEqual(gate.check_receipt(as_schema_1(good), log=run_log_of(good)),
                         as_schema_1(good))
        mixed = as_schema_1(good)
        mixed["steps"][0]["state"] = ""
        with self.assertRaisesRegex(ValueError, r"steps\[0\] fields differ from the schema: state"):
            gate.check_receipt(mixed)
        with self.assertRaisesRegex(ValueError, "steps differ from the sequence table"):
            gate.check_receipt(as_schema_1(receipt("state-buffers", True)),
                               table=gate.sequences(campaign="state"))
        # State steps.
        built = receipt("state-all", False)
        state_table = gate.sequences(campaign="state")
        self.assertEqual(gate.check_receipt(copy.deepcopy(built), table=state_table,
                                            log=run_log_of(built)), built)
        for change, message in (
                (lambda r: r["steps"][2].update(created=False, create_hresult=OUT_OF_MEMORY,
                                                failed_call="CreateComputePipelineState"), None),
                (lambda r: r["steps"][2].update(created=False, create_hresult=OUT_OF_MEMORY),
                 "a state that was not built names no failed call"),
                (lambda r: r["steps"][2].update(failed_call="CreateRootSignature"),
                 "a built state names a failed call"),
                (lambda r: r["steps"][2].update(create_hresult=OUT_OF_MEMORY),
                 "a built state records a failure"),
                (lambda r: r["steps"][2].update(released=True), "a state step is released"),
                (lambda r: r["steps"][2].update(queue_type="copy"),
                 "steps differ from the sequence table"),
                (lambda r: r["steps"][2].update(state="buffers"),
                 "steps differ from the sequence table")):
            broken = copy.deepcopy(built)
            change(broken)
            with self.subTest(message=message):
                if message is None:
                    gate.check_receipt(broken, table=state_table)
                else:
                    with self.assertRaisesRegex(ValueError, message):
                        gate.check_receipt(broken, table=state_table)
        with self.assertRaisesRegex(ValueError, "receipt is not an object"):
            gate.check_receipt([])
        with self.assertRaisesRegex(ValueError, "expected 'xbox-series-x-declared'"):
            gate.check_receipt(copy.deepcopy(good), hardware="xbox-series-x")
        with self.assertRaisesRegex(ValueError, "sequence 'default-order', expected 'copy-only'"):
            gate.check_receipt(copy.deepcopy(good), sequence="copy-only")
        log = run_log_of(good)
        for bad_log, message in (
                (log.replace("steps=4", "steps=3"), "lacks exactly one"),
                (log.replace("error=-", "error=boom"), "lacks exactly one"),
                (log + log.splitlines(keepends=True)[-1], "lacks exactly one"),
                (MARKER, "lacks exactly one"),
                (log.replace("d3d12queues: step 3 ", "d3d12queues: step 4 "), "step lines differ"),
                (log.replace("[xllama] d3d12queues: step 3 create copy\n", ""), "step lines differ")):
            with self.subTest(message=message, log=bad_log), self.assertRaisesRegex(ValueError, message):
                gate.check_receipt(copy.deepcopy(good), log=bad_log)

    def test_directory_classification_and_the_stated_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            stated_path = Path(tmp) / gate.CLASSIFICATION_FILE
            write_set(tmp, receipts("YYNYYY"))
            statement, found = gate.verify_directory(tmp, "xbox-series-s")
            self.assertEqual(statement["classification"], "H3_order")
            self.assertEqual(statement["observations"],
                             {"copy-only": True, "copy-first": True, "default-order": False,
                              "compute-held": True, "third-direct": True, "third-compute": True})
            self.assertEqual(list(found), NAMES)
            self.assertFalse(stated_path.exists())
            written, _ = gate.verify_directory(tmp, write=True)
            self.assertEqual(json.loads(stated_path.read_text()), written)
            self.assertEqual(gate.verify_directory(tmp)[0], statement)
            with self.assertRaisesRegex(ValueError, "refusing to overwrite recorded"):
                gate.verify_directory(tmp, write=True)
            gate.verify_directory(tmp, write=True, force=True)

            # A stated classification the receipts do not give is refused.
            for field, value, message in (
                    ("classification", "H1_type", "stated classification H1_type .* differs from "
                                                  "the recomputed H3_order"),
                    ("reason", "because", r"stated classification H3_order \(because\) differs"),
                    ("observations", dict(statement["observations"], **{"copy-only": False}),
                     "stated observations or schema differ"),
                    ("schema_version", 1, "stated observations or schema differ")):
                stated_path.write_text(json.dumps(dict(statement, **{field: value})))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                    gate.verify_directory(tmp)
            stated_path.write_text(json.dumps({"classification": "H3_order"}))
            with self.assertRaisesRegex(ValueError, "fields differ from the schema"):
                gate.verify_directory(tmp)
            # The receipts changed under a recorded statement.
            stated_path.write_text(json.dumps(statement))
            write_set(tmp, [receipt("default-order", True)])
            with self.assertRaisesRegex(ValueError, "stated classification H3_order .* differs from "
                                                    "the recomputed copy_available"):
                gate.verify_directory(tmp)
            stated_path.unlink()

            # A missing receipt is a result; a malformed or foreign one is not a record.
            (Path(tmp) / gate.receipt_name("third-direct")).unlink()
            statement, found = gate.verify_directory(tmp)
            self.assertEqual((statement["classification"], statement["reason"]),
                             ("inconclusive", "missing sequences: third-direct"))
            self.assertIsNone(statement["observations"]["third-direct"])
            self.assertNotIn("third-direct", found)
            failed = receipt("copy-first", True, steps=[], error="D3D12CreateDevice hr=0x887a0004")
            write_set(tmp, [failed, receipt("third-direct", True)])
            statement, _ = gate.verify_directory(tmp, "xbox-series-s")
            self.assertEqual(statement["reason"],
                             "copy-first: probe error: D3D12CreateDevice hr=0x887a0004")
            self.assertIsNone(statement["observations"]["copy-first"])
            (Path(tmp) / gate.receipt_name("copy-first")).with_suffix(".log").unlink()
            with self.assertRaisesRegex(ValueError, "--hardware requires the run log "
                                                    "d3d12-queues-copy-first.log"):
                gate.verify_directory(tmp, "xbox-series-s")
            gate.verify_directory(tmp)
            with self.assertRaisesRegex(ValueError, "d3d12-queues-copy-only.json: host"):
                gate.verify_directory(tmp, "xbox-series-x")
            write_set(tmp, [receipt("compute-held", True, sequence="copy-first")], logs=False)
            with self.assertRaisesRegex(ValueError, "d3d12-queues-copy-first.json: copy-first: steps "
                                                    "differ from the sequence table"):
                gate.verify_directory(tmp)
            write_set(tmp, [receipt("copy-first", True)], logs=False)
            shutil.copy(Path(tmp) / "d3d12-queues-copy-first.json",
                        Path(tmp) / "d3d12-queues-compute-held.json")
            with self.assertRaisesRegex(ValueError, "d3d12-queues-compute-held.json: sequence "
                                                    "'copy-first', expected 'compute-held'"):
                gate.verify_directory(tmp)
            write_set(tmp, [receipt("compute-held", True)], logs=False)
            write_set(tmp, [receipt("copy-first", True)])
            (Path(tmp) / "d3d12-queues-copy-last.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "d3d12-queues-copy-last.json is not a receipt"):
                gate.verify_directory(tmp)

    def test_log_strings_exist_in_the_sources(self):
        # uwp/ is not compiled on the host: at least tie the strings the scripts match.
        def literals(path):
            text = (ROOT / path).read_text()
            return re.sub(r'"\s*\n\s*"', "", text)  # adjacent literals split by the formatter
        app = literals("uwp/App.cpp")
        self.assertIn(json.dumps(MARKER)[1:-1], app)
        self.assertRegex(MARKER.encode(), run_log.D3D12_QUEUES_START)
        self.assertIn("read_d3d12_queue_flag(flag)", app)
        bridge = literals("uwp/inference-bridge.cpp")
        for piece in ('"[xllama] d3d12queues: done sequence="', '" steps="', '" error="',
                      '"d3d12queues-result.json"',
                      'write_local_receipt("d3d12queues-result.json",'):
            self.assertIn(piece, bridge)
        # The marker name is the bridge's: <receipt>.done (tests/test_local_knob.cpp).
        self.assertIn('return name + ".done";', literals("include/xllama/local_knob.h"))
        probe = literals("src/bridge/d3d12_queue_probe.cpp")
        self.assertIn('log_output("[xllama] d3d12queues: " + line + "\\n")', probe)
        self.assertIn('"step " + std::to_string(i) + " "', probe)
        self.assertRegex("[xllama] d3d12queues: step 3 create copy CreateCommandQueue hr=0x8007000e",
                         gate.STEP_LINE)
        self.assertEqual(gate.DONE_LINE.findall("[xllama] d3d12queues: done sequence=copy-only "
                                                "steps=0 error=D3D12CreateDevice hr=0x887a0004"),
                         [("copy-only", "0", "D3D12CreateDevice hr=0x887a0004")])
        # The probe loads no model. It reaches the GGML backend in two places: a
        # compiled kernel blob for the state campaign's pipeline, and the init
        # campaign's one entry point, which runs the backend's own init.
        self.assertEqual(set(re.findall(r"ggml\w*", probe)),
                         {"ggml_d3d12_mmv_q4_0_t64_dxil", "ggml_d3d12_internal",
                          "ggml_d3d12_init_through"})
        self.assertEqual(probe.count("ggml_d3d12_init_through("), 1)
        for forbidden in ("gpu()", "run_inference", "xllama/inference.h"):
            self.assertNotIn(forbidden, probe)
        driver = (ROOT / "scripts/bench-d3d12-queues.sh").read_text()
        self.assertIn("d3d12queues.flag d3d12queues-result.json d3d12queues-result.json.done", driver)
        self.assertIn("--list-sequences", driver)
        # No sequence name is restated in the driver, and it leaves LocalState knobs alone.
        for name in NAMES + STATE_NAMES + INIT_NAMES + CAPTURE_NAMES:
            self.assertNotIn(name, driver)
        self.assertNotRegex(driver, r"\.txt")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(*options):
                return subprocess.run([sys.executable, SPEC.origin, *options],
                                      capture_output=True, text=True)
            listed = run("--list-sequences")
            self.assertEqual(listed.stdout.split(), NAMES)
            listed = run("--list-sequences", "--campaign", "state")
            self.assertEqual(listed.stdout.split(), STATE_NAMES)
            listed = run("--list-sequences", "--campaign", "init")
            self.assertEqual(listed.stdout.split(), INIT_NAMES)
            listed = run("--list-sequences", "--campaign", "capture")
            self.assertEqual(listed.stdout.split(), CAPTURE_NAMES)
            capture_dir = Path(tmp) / "capture"
            capture_dir.mkdir()
            write_set(capture_dir, capture_receipts("YNY"))
            result = run(str(capture_dir), "--campaign", "capture", "--hardware",
                         "xbox-series-s", "--write-classification")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("capture-selftest: app_memory_limit_mb=5120 init:selftest=0x00000000/"
                          "removed=0x00000000 reached=selftest create:compute=0x00000000/"
                          "removed=0x00000000 release:compute=released/removed=0x00000000 "
                          "create:copy=0x8007000e/removed=0x887a0006", result.stdout)
            self.assertIn("CLASSIFICATION=reproduced:capture-selftest (COPY was refused after the "
                          "COMPUTE queue was created and released in capture-selftest",
                          result.stdout)
            self.assertEqual(run(str(capture_dir), "--campaign", "capture").returncode, 0)
            # A capture directory is not an init campaign record.
            result = run(str(capture_dir), "--campaign", "init")
            self.assertEqual(result.returncode, 1)
            self.assertIn("is not a receipt of a sequence in the table", result.stderr)
            init_dir = Path(tmp) / "init"
            init_dir.mkdir()
            write_set(init_dir, init_receipts("YYYYYYYYNNN"))
            result = run(str(init_dir), "--campaign", "init", "--hardware", "xbox-series-s",
                         "--write-classification")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("init-backend: app_memory_limit_mb=5120 init:backend=0x00000000/"
                          "removed=0x00000000 reached=backend create:copy=0x8007000e/"
                          "removed=0x887a0006", result.stdout)
            self.assertIn("CLASSIFICATION=first_refusal_after:backend (COPY was created after "
                          "each stage through staging", result.stdout)
            self.assertNotEqual(run("--list-sequences", "--campaign", "other").returncode, 0)
            state_dir = Path(tmp) / "state"
            state_dir.mkdir()
            write_set(state_dir, state_receipts("YYNYYN"))
            result = run(str(state_dir), "--campaign", "state", "--hardware", "xbox-series-s",
                         "--write-classification")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("state-pipeline: app_memory_limit_mb=5120 state:pipeline=0x00000000/"
                          "removed=0x00000000 create:copy=0x8007000e/removed=0x887a0006",
                          result.stdout)
            self.assertIn("CLASSIFICATION=cause:pipeline (COPY was refused after pipeline alone",
                          result.stdout)
            self.assertEqual(run(str(state_dir), "--campaign", "state").returncode, 0)
            # A state directory is not a queue campaign record.
            result = run(str(state_dir))
            self.assertEqual(result.returncode, 1)
            self.assertIn("is not a receipt of a sequence in the table", result.stderr)
            self.assertNotEqual(run().returncode, 0)
            write_set(tmp, receipts("NNNNYY"))
            (Path(tmp) / "d3d12-queues-copy-only.log").write_text(
                run_log_of(receipt("copy-only", False)).replace("\n", "\r\n"))
            result = run(tmp, "--hardware", "xbox-series-s", "--write-classification")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Hardware declaration matched: xbox-series-s", result.stdout)
            self.assertIn("copy-only: app_memory_limit_mb=5120 "
                          "create:copy=0x8007000e/removed=0x887a0006", result.stdout)
            self.assertIn("default-order: app_memory_limit_mb=5120 create:direct=0x00000000/"
                          "removed=0x00000000 create:compute=0x00000000/removed=0x00000000 "
                          "release:compute=released/removed=0x00000000 "
                          "create:copy=0x8007000e/removed=0x887a0006", result.stdout)
            self.assertIn("CLASSIFICATION=H1_type (COPY was refused in all four sequences",
                          result.stdout)
            self.assertEqual(json.loads((Path(tmp) / gate.CLASSIFICATION_FILE).read_text())
                             ["classification"], "H1_type")
            self.assertEqual(run(tmp).returncode, 0)
            result = run(tmp, "--write-classification")
            self.assertEqual(result.returncode, 1)
            self.assertIn("GATE=FAIL (refusing to overwrite recorded", result.stderr)
            self.assertEqual(run(tmp, "--write-classification", "--force").returncode, 0)

            # An inconclusive set is a result, not a failure.
            (Path(tmp) / gate.CLASSIFICATION_FILE).unlink()
            (Path(tmp) / "d3d12-queues-third-compute.json").unlink()
            result = run(tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("third-compute: no receipt", result.stdout)
            self.assertIn("CLASSIFICATION=inconclusive (missing sequences: third-compute)",
                          result.stdout)

            # A stated classification that differs, and a receipt that is not a record, fail.
            write_set(tmp, receipts("NNNNYY"))
            (Path(tmp) / gate.CLASSIFICATION_FILE).write_text(json.dumps(
                {"schema_version": 1, "classification": "copy_available", "reason": "hoped",
                 "observations": dict.fromkeys(NAMES, True)}))
            result = run(tmp)
            self.assertEqual(result.returncode, 1)
            self.assertIn("GATE=FAIL (stated classification copy_available (hoped) differs from the "
                          "recomputed H1_type", result.stderr)
            self.assertNotIn("CLASSIFICATION=", result.stdout)
            (Path(tmp) / gate.CLASSIFICATION_FILE).unlink()
            path = Path(tmp) / "d3d12-queues-copy-only.json"
            path.write_text(json.dumps(receipt("copy-only", False))[:-1] + ', "error": ""}')
            self.assertIn("GATE=FAIL (d3d12-queues-copy-only.json: duplicate receipt field)",
                          run(tmp).stderr)
            path.write_text("{")
            self.assertEqual(run(tmp).returncode, 1)

    def test_console_driver(self):
        with tempfile.TemporaryDirectory() as temp:
            # The verifier reads the header relative to its own location.
            work = Path(temp) / "scripts"
            work.mkdir()
            for name in ("bench-d3d12-queues.sh", "verify-d3d12-queues.py", "console_run_log.py",
                         "console-app-state.sh", "console-headless-run.sh"):
                shutil.copy(ROOT / "scripts" / name, work)
            header = Path(temp) / gate.PROBE_HEADER.relative_to(ROOT)
            header.parent.mkdir(parents=True)
            shutil.copy(gate.PROBE_HEADER, header)
            driver = work / "bench-d3d12-queues.sh"
            deploy = work / "deploy.sh"
            # The console: start-app runs the sequence the flag names and appends its log.
            deploy.write_text("""#!/usr/bin/env bash
set -eu
echo "$*" >>"$CALLS"
case "$1" in
pfn)
    if [[ -e "$STATE/log-fetched" && -n "${PFN_AFTER_LOG:-}" ]]; then echo "$PFN_AFTER_LOG"; exit 0; fi
    echo package ;;
list-localstate)
    items=""
    if [[ -n "${STALE:-}" ]]; then items="{\\"Name\\":\\"$STALE\\"}"; fi
    if [[ -s "$STATE/xllama.log" && "${HIDE_LOG:-0}" == 0 ]]; then
        items="${items:+$items,}{\\"Name\\":\\"xllama.log\\"}"
    fi
    echo "{\\"Items\\":[$items]}" ;;
upload-file)
    [[ "$5" == d3d12queues.flag ]]
    cp "$2" "$STATE/pending"
    cat "$2" >>"$STATE/sent" ;;
delete-file) if [[ "$3" == d3d12queues.flag ]]; then rm -f "$STATE/pending"; fi ;;
start-app)
    sequence=$(sed -n 2p "$STATE/pending")
    [[ "${FAIL_START:-}" != "$sequence" ]] || exit 1
    rm "$STATE/pending"
    echo "$sequence" >"$STATE/current"
    echo "$sequence" >>"$STATE/started"
    cat "$CONSOLE/$sequence.log" >>"$STATE/xllama.log" ;;
fetch-file)
    case "$3" in
    xllama.log) touch "$STATE/log-fetched"; cp "$STATE/xllama.log" "$4" ;;
    *.done) [[ "${HANG:-}" != "$(cat "$STATE/current")" ]] || exit 1; echo done >"$4" ;;
    d3d12queues-result.json) cp "$CONSOLE/$(cat "$STATE/current").json" "$4" ;;
    *) exit 2 ;;
    esac ;;
get-log) cat "$STATE/xllama.log" ;;
stop-app) echo stop >>"$STATE/stopped" ;;
*) exit 2 ;;
esac
""")
            deploy.chmod(0o755)
            (work / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (work / "sleep").chmod(0o755)
            console, out = work / "console", work / "out"
            console.mkdir()
            env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}", XBOX_ENV="/dev/null",
                       XBOX_IP="fake", CONSOLE=str(console), CALLS=str(work / "calls"),
                       XLLAMA_EXPECTED_PFN="", XLLAMA_BENCH_HARDWARE="")

            def console_holds(all_receipts):
                for r in all_receipts:
                    (console / f"{r['sequence']}.json").write_text(json.dumps(r) + "\r\n")
                    (console / f"{r['sequence']}.log").write_text(run_log_of(r))

            def run(*options, force=True, **changes):
                state = Path(tempfile.mkdtemp(dir=temp))
                (work / "calls").unlink(missing_ok=True)
                result = subprocess.run([driver, "--out", out, *(["--force"] if force else []),
                                         *options], env=dict(env, STATE=str(state), **changes),
                                        capture_output=True, text=True)
                return result, state

            def recorded(name):
                return (out / name).read_text()

            # Six launches in table order, one flag each, and the classification.
            h3 = receipts("YYNYYY")
            console_holds(h3)
            result, state = run("--hardware", "xbox-series-s")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Hardware declaration matched: xbox-series-s", result.stdout)
            self.assertIn("CLASSIFICATION=H3_order (COPY was refused only after", result.stdout)
            self.assertEqual((state / "started").read_text().split(), NAMES)
            self.assertEqual((state / "sent").read_text(),
                             "".join(f"xbox-series-s\n{name}\n" for name in NAMES))
            self.assertFalse((state / "pending").exists())
            for r in h3:
                name = gate.receipt_name(r["sequence"])
                self.assertEqual(json.loads(recorded(name)), r)
                self.assertNotIn("\r", recorded(name))
                # Each log holds that launch only.
                self.assertEqual(recorded(name.replace(".json", ".log")), run_log_of(r))
            self.assertEqual(json.loads(recorded(gate.CLASSIFICATION_FILE))["classification"],
                             "H3_order")
            calls = (work / "calls").read_text().splitlines()
            self.assertEqual(sum(line == "stop-app package" for line in calls), len(NAMES))
            self.assertLess(calls.index("stop-app package"), calls.index("start-app package"))
            self.assertEqual({line.split()[-1] for line in calls if line.startswith("upload-file")},
                             {"d3d12queues.flag"})
            self.assertEqual({line.split()[-1] for line in calls if line.startswith("delete-file")},
                             {"d3d12queues.flag", "d3d12queues-result.json",
                              "d3d12queues-result.json.done"})
            self.assertEqual(sum(line.startswith("delete-file") for line in calls), 3 * len(NAMES))

            # Without a declaration the first flag line is empty and the host is not asserted.
            result, state = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((state / "sent").read_text(), "".join(f"\n{name}\n" for name in NAMES))
            self.assertIn("Hardware declaration was not requested", result.stdout)

            # A recorded directory is not overwritten without --force, whichever file is there.
            for kept in (gate.CLASSIFICATION_FILE, "d3d12-queues-third-compute.log"):
                shutil.rmtree(out)
                out.mkdir()
                (out / kept).write_text("recorded")
                result, state = run(force=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn("refusing to overwrite", result.stderr)
                self.assertFalse((state / "started").exists())
                self.assertEqual(recorded(kept), "recorded")
            shutil.rmtree(out)
            result, _ = run(force=False)
            self.assertEqual(result.returncode, 0, result.stderr)

            # A launch that fails takes the flag back; earlier sequences stay recorded.
            shutil.rmtree(out)
            result, state = run(FAIL_START="default-order")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((state / "pending").exists())
            self.assertEqual((state / "started").read_text().split(), NAMES[:2])
            self.assertTrue((out / "d3d12-queues-copy-first.json").exists())
            self.assertFalse((out / "d3d12-queues-default-order.json").exists())
            self.assertFalse((out / gate.CLASSIFICATION_FILE).exists())

            # A marker that never appears: the app is stopped and the run fails.
            shutil.rmtree(out)
            result, state = run("--timeout", "1", HANG="copy-first")
            self.assertEqual(result.returncode, 1)
            self.assertIn("timeout waiting for d3d12queues-result.json.done (sequence copy-first)",
                          result.stderr)
            self.assertEqual((state / "started").read_text().split(), NAMES[:2])
            # One stop before each of the two launches, and one after the timeout.
            self.assertEqual((state / "stopped").read_text().split(), ["stop"] * 3)
            self.assertFalse((out / "d3d12-queues-copy-first.json").exists())
            self.assertFalse((out / gate.CLASSIFICATION_FILE).exists())

            # Stale run files, a foreign package and an unscoped log stop the run.
            for name in ("d3d12queues.flag", "d3d12queues-result.json",
                         "d3d12queues-result.json.done"):
                result, state = run(STALE=name)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("stale queue probe flag", result.stderr)
                self.assertFalse((state / "started").exists())
            result, state = run(XLLAMA_EXPECTED_PFN="other-package")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("other-package", result.stderr)
            self.assertFalse((state / "stopped").exists())
            shutil.rmtree(out)
            result, state = run(XLLAMA_EXPECTED_PFN="package", PFN_AFTER_LOG="replacement")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("replacement", result.stderr)
            self.assertEqual(list(out.iterdir()), [])
            # The second launch's log is not scoped when the listing hides the first one's.
            result, state = run(HIDE_LOG="1")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected exactly one new headless d3d12queues marker", result.stderr)
            self.assertEqual((state / "started").read_text().split(), NAMES[:2])

            # The verifier decides: a wrong declaration and a receipt for another sequence fail.
            result, state = run(XLLAMA_BENCH_HARDWARE="xbox-series-x")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected 'xbox-series-x-declared'", result.stderr)
            self.assertEqual((state / "sent").read_text().splitlines()[0], "xbox-series-x")
            console_holds([receipt("compute-held", True, sequence="copy-first")])
            result, _ = run()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("d3d12-queues-copy-first.json: copy-first: steps differ from the sequence "
                          "table", result.stderr)
            # A refused COPY in every order is a result the driver reports and exits 0 on.
            console_holds(receipts("NNNNYY"))
            result, _ = run("--hardware", "xbox-series-s")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("CLASSIFICATION=H1_type", result.stdout)
            # The state campaign: its six sequences, one launch each, read by its own rule.
            shutil.rmtree(out)
            console_holds(state_receipts("YNYYYN"))
            result, state = run("--campaign", "state", "--hardware", "xbox-series-s")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((state / "started").read_text().split(), STATE_NAMES)
            self.assertEqual((state / "sent").read_text(),
                             "".join(f"xbox-series-s\n{name}\n" for name in STATE_NAMES))
            self.assertIn("CLASSIFICATION=cause:timestamps (COPY was refused after timestamps "
                          "alone", result.stdout)
            self.assertEqual(json.loads(recorded(gate.CLASSIFICATION_FILE))["classification"],
                             "cause:timestamps")
            self.assertEqual(sorted(p.name for p in out.glob("d3d12-queues-state-*.json")),
                             sorted(gate.receipt_name(name) for name in STATE_NAMES))
            # A state campaign receipt for a queue sequence is refused by the verifier.
            shutil.rmtree(out)
            console_holds([receipt("copy-only", True, sequence="state-buffers")])
            result, _ = run("--campaign", "state")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("d3d12-queues-state-buffers.json: state-buffers: steps differ from the "
                          "sequence table", result.stderr)
            # The init campaign: eleven launches in stage order, read by its own rule,
            # with the longer default wait the selftest stage needs.
            shutil.rmtree(out)
            console_holds(init_receipts("YYYYYYYYYYY"))
            result, state = run("--campaign", "init", "--hardware", "xbox-series-s")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((state / "started").read_text().split(), INIT_NAMES)
            self.assertEqual((state / "sent").read_text(),
                             "".join(f"xbox-series-s\n{name}\n" for name in INIT_NAMES))
            self.assertIn("CLASSIFICATION=never_refused (COPY was created after every stage",
                          result.stdout)
            self.assertEqual(json.loads(recorded(gate.CLASSIFICATION_FILE))["classification"],
                             "never_refused")
            self.assertIn("TIMEOUT_S=600", driver.read_text())
            # The capture campaign: three launches, each the backend's init then the
            # capture's order, read by its own rule, with the same longer wait.
            shutil.rmtree(out)
            console_holds(capture_receipts("YYY"))
            result, state = run("--campaign", "capture", "--hardware", "xbox-series-s",
                                "--timeout", "1", HANG="capture-selftest")
            self.assertEqual(result.returncode, 1)
            self.assertEqual((state / "started").read_text().split(), CAPTURE_NAMES[:2])
            shutil.rmtree(out)
            result, state = run("--campaign", "capture", "--hardware", "xbox-series-s")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((state / "started").read_text().split(), CAPTURE_NAMES)
            self.assertEqual((state / "sent").read_text(),
                             "".join(f"xbox-series-s\n{name}\n" for name in CAPTURE_NAMES))
            self.assertIn("CLASSIFICATION=not_reproducible (COPY was created after the COMPUTE "
                          "queue was created and released in every sequence", result.stdout)
            self.assertEqual(json.loads(recorded(gate.CLASSIFICATION_FILE))["classification"],
                             "not_reproducible")
            self.assertEqual(sorted(p.name for p in out.glob("d3d12-queues-*.json")),
                             sorted([gate.CLASSIFICATION_FILE]
                                    + [gate.receipt_name(name) for name in CAPTURE_NAMES]))
            # Without --out the campaign has its own directory beside the others.
            self.assertIn("bench/results/d3d12-queue-capture", driver.read_text())
            # The isolate campaign: each sequence --repeat times, round-robin (every sequence,
            # then every sequence again), each launch's receipt under its own name, read by its
            # own rule with the same longer wait.
            shutil.rmtree(out)
            console_holds(isolate_receipts("100000")[:len(ISOLATE_NAMES)])
            result, state = run("--campaign", "isolate", "--hardware", "xbox-series-s",
                                "--timeout", "1", HANG="isolate-compute-held")
            self.assertEqual(result.returncode, 1)
            self.assertEqual((state / "started").read_text().split(), ISOLATE_NAMES[:2])
            shutil.rmtree(out)
            result, state = run("--campaign", "isolate", "--hardware", "xbox-series-s",
                                "--repeat", "2")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((state / "started").read_text().split(), ISOLATE_NAMES * 2)
            self.assertEqual((state / "sent").read_text(),
                             "".join(f"xbox-series-s\n{name}\n" for name in ISOLATE_NAMES * 2))
            # The console holds one receipt per sequence and repeats it: every launch of
            # isolate-compute-release hung.
            self.assertIn("CLASSIFICATION=compute_release (only sequences that release a COMPUTE "
                          "queue hung, each removal right after that release; "
                          "isolate-compute-release 2/2 removed after step 2", result.stdout)
            self.assertEqual(json.loads(recorded(gate.CLASSIFICATION_FILE))["classification"],
                             "compute_release")
            self.assertEqual(sorted(p.name for p in out.glob("d3d12-queues-*.json")),
                             sorted([gate.CLASSIFICATION_FILE]
                                    + [gate.receipt_name(name, k) for k in (1, 2)
                                       for name in ISOLATE_NAMES]))
            self.assertTrue((out / "d3d12-queues-isolate-direct-r2.log").exists())
            # The default is three rounds, the header's count.
            shutil.rmtree(out)
            result, state = run("--campaign", "isolate")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((state / "started").read_text().split(), ISOLATE_NAMES * 3)
            # A recorded launch is not overwritten without --force.
            result, state = run("--campaign", "isolate", force=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("refusing to overwrite", result.stderr)
            self.assertIn("bench/results/d3d12-queue-isolate", driver.read_text())
            # --repeat belongs to the isolate campaign and takes a positive count.
            for options in (("--repeat", "2"), ("--campaign", "isolate", "--repeat", "0"),
                            ("--campaign", "isolate", "--repeat", "x")):
                self.assertEqual(subprocess.run([driver, *options], env=env,
                                                capture_output=True).returncode, 2, options)
            self.assertEqual(subprocess.run([driver, "--campaign", "other"], env=env,
                                            capture_output=True).returncode, 2)
            self.assertEqual(subprocess.run([driver, "--hardware", "ps5"], env=env,
                                            capture_output=True).returncode, 2)
            self.assertEqual(subprocess.run([driver, "--timeout", "soon"], env=env,
                                            capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
