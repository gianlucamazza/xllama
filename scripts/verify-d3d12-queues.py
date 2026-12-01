#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Verify a directory of d3d12queues receipts and classify them (#941).

Five campaigns, each with its own sequence table and rule: `queues` (the
first experiment, classify_d3d12_queue_receipts), `state` (the second,
classify_d3d12_queue_state_receipts), `init` (the third, the backend's own
init stopped after one stage per launch, classify_d3d12_queue_init_receipts),
`capture` (the fourth, the old capability capture's COMPUTE create and
release before the COPY create on the backend's device,
classify_d3d12_queue_capture_receipts) and `isolate` (the fifth, subsets of
the sequence that removed the device in the fourth run, read by where the
device reports a removal, classify_d3d12_queue_isolate_receipts). A directory
holds one campaign.

scripts/bench-d3d12-queues.sh writes one receipt per sequence:

  DIR/d3d12-queues-<sequence>.json   the d3d12queues-result.json of that launch
  DIR/d3d12-queues-<sequence>.log    that launch's log lines
  DIR/d3d12-queues-classification.json   the classification this script stated

This script checks every receipt against the schema and against the sequence
table, recomputes the classification, and refuses a directory whose stated
classification differs. The rules are the five classify_d3d12_queue_*
functions in src/bridge/d3d12_queue_probe.cpp, with their truth tables in the
header; tests/test_d3d12_queues.py holds the two copies to the same answers.
Nothing is restated here that the header owns:

  schema      kD3d12QueueProbeSchema      include/xllama/d3d12_queue_probe.h
  sequences   kD3d12QueueSequences        include/xllama/d3d12_queue_probe.h
              kD3d12QueueStateSequences
              kD3d12QueueInitSequences
              kD3d12QueueCaptureSequences
              kD3d12QueueIsolateSequences
  states      kD3d12QueueStates
  stages      kD3d12InitStages, D3d12InitStage::staging (the last of init_gpu)

Schema 2 receipts (the state campaign's) have no `stage_reached`; schema 1
receipts (the first campaign's, before state steps existed) also have no
`state` or `failed_call`. Both are still read.

A launch whose log shows a d3d12 knob set (four-column prefill, bias ADD,
ROPE, dispatch timing) is not a record of the init the refusals were recorded
under, and is refused.

A classification is a result, not a gate: H1_type and inconclusive both exit 0.
The exit status is 1 only when the receipts cannot be trusted as a record.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE_HEADER = ROOT / "include/xllama/d3d12_queue_probe.h"

HARDWARE = ("xbox-series-s", "xbox-series-x")
QUEUE_TYPES = ("direct", "compute", "copy")
COPY_SEQUENCES = 4  # the first four rows of the table are read by their COPY create
STATE = {"device_removed_reason_hresult": int, "memory_queried": bool,
         "local_budget_bytes": int, "local_usage_bytes": int}
STEP_V1 = {"kind": str, "queue_type": str, "queue_step": int, "create_hresult": int,
           "created": bool, "released": bool, "after": STATE}
STEP_V2 = dict(STEP_V1, state=str, failed_call=str)
STEP = dict(STEP_V2, stage_reached=str)


def receipt_schema(step):
    return {
        "schema_version": int,
        "host": str,
        "sequence": str,
        "app_memory_limit_mb": int,
        "before": STATE,
        "steps": [step],
        "error": str,
    }


# The receipt shape by schema_version; the newest is the header's.
SCHEMAS = {1: receipt_schema(STEP_V1), 2: receipt_schema(STEP_V2), 3: receipt_schema(STEP)}
SCHEMA = SCHEMAS[3]
CAMPAIGNS = {"queues": "kD3d12QueueSequences", "state": "kD3d12QueueStateSequences",
             "init": "kD3d12QueueInitSequences", "capture": "kD3d12QueueCaptureSequences",
             "isolate": "kD3d12QueueIsolateSequences"}
STATED = {"schema_version": int, "classification": str, "reason": str, "observations": dict}
CLASSIFICATIONS = ("H1_type", "H2_count", "H3_order", "H4_memory_or_other", "copy_available",
                   "inconclusive")
STATE_CLASSIFICATIONS = ("cause:<state>", "any_state", "combination", "not_in_listed_state",
                         "inconclusive")
INIT_CLASSIFICATIONS = ("first_refusal_after:<stage>", "never_refused", "non_monotonic",
                        "inconclusive")
CAPTURE_CLASSIFICATIONS = ("reproduced:<sequence>[,<sequence>...]", "not_reproducible",
                           "inconclusive")
ISOLATE_CLASSIFICATIONS = ("trigger:<trigger>", "not_repeatable", "unclassified", "inconclusive")
# The isolate campaign's named patterns over its four sequences in table order, Y the device
# was removed (classify_d3d12_queue_isolate_receipts); a pattern with isolate-repeat N is
# not_repeatable, and any other is unclassified.
ISOLATE_TRIGGERS = {
    "YYYY": ("extra_direct", "every sequence with an extra DIRECT queue removed the device, "
                             "isolate-direct included"),
    "YNYN": ("direct_and_compute", "the device was removed only where an extra DIRECT and a "
                                   "COMPUTE queue both existed"),
    "YNNN": ("compute_release_after_direct", "only isolate-repeat removed the device: the "
                                             "COMPUTE release with the extra DIRECT alive"),
    "YNNY": ("release_after_direct", "the device was removed only where a queue was released "
                                     "after the extra DIRECT"),
    "YNYY": ("second_step_after_direct", "the device was removed wherever a queue step followed "
                                         "the extra DIRECT, not by the DIRECT alone"),
}
# The campaigns whose first step runs the backend's own init.
INIT_CAMPAIGNS = ("init", "capture", "isolate")
E_FAIL = 0x80004005
CLASSIFICATION_FILE = "d3d12-queues-classification.json"
# What the probe process logs (src/bridge/d3d12_queue_probe.cpp, uwp/inference-bridge.cpp).
STEP_LINE = re.compile(r"^\[xllama\] d3d12queues: step (\d+) ", re.M)
DONE_LINE = re.compile(r"^\[xllama\] d3d12queues: done sequence=(\S*) steps=(\d+) error=(.*)$", re.M)
# What init_gpu logs for each knob it reads (src/bridge/ggml_d3d12.cpp), and the
# value it logs when the knob file is absent.
KNOB_LINE = re.compile(r"^\[xllama\] d3d12: (prefill_columns|bias_add|rope|dispatch_timing)=(\S+)$",
                       re.M)
KNOB_DEFAULTS = {"prefill_columns": "1", "bias_add": "0", "rope": "0", "dispatch_timing": "0"}


def receipt_name(sequence):
    return f"d3d12-queues-{sequence}.json"


def schema_version(header=PROBE_HEADER):
    match = re.search(r"kD3d12QueueProbeSchema\s*=\s*(\d+)\s*;", header.read_text(encoding="utf-8"))
    if not match:
        raise RuntimeError(f"{header}: no kD3d12QueueProbeSchema")
    return int(match.group(1))


def states(header=PROBE_HEADER):
    """The state names a `=<state>` step may build, in the header's order."""
    block = re.search(r"kD3d12QueueStates\[\]\s*=\s*\{([^}]*)\}", header.read_text(encoding="utf-8"))
    if not block or not re.findall(r'"([^"]+)"', block.group(1)):
        raise RuntimeError(f"{header}: no kD3d12QueueStates list")
    return re.findall(r'"([^"]+)"', block.group(1))


def init_stages(header=PROBE_HEADER):
    """The stage names an `@<stage>` step may run the backend's init through, in order."""
    block = re.search(r"kD3d12InitStages\[\]\s*=\s*\{([^}]*)\}", header.read_text(encoding="utf-8"))
    if not block or not re.findall(r'"([^"]+)"', block.group(1)):
        raise RuntimeError(f"{header}: no kD3d12InitStages list")
    return re.findall(r'"([^"]+)"', block.group(1))


def init_gpu_stage_count(header=PROBE_HEADER):
    """How many of the stages init_gpu runs: through staging, as the header defines it."""
    text = header.read_text(encoding="utf-8")
    if not re.search(r"kD3d12InitGpuStageCount\s*=\s*static_cast<std::size_t>\("
                     r"D3d12InitStage::staging\)\s*\+\s*1;", text):
        raise RuntimeError(f"{header}: kD3d12InitGpuStageCount does not end at staging")
    return init_stages(header).index("staging") + 1


def sequences(header=PROBE_HEADER, campaign="queues"):
    """A campaign's sequence table from the header, in order:
    {name: [{kind, queue_type, queue_step} plus state for a state or an init step]}."""
    if campaign not in CAMPAIGNS:
        raise ValueError(f"unknown campaign {campaign!r}")
    array = CAMPAIGNS[campaign]
    text = header.read_text(encoding="utf-8")
    block = re.search(array + r"\[\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if not block:
        raise RuntimeError(f"{header}: no {array} table")
    known_states = states(header)
    known_stages = init_stages(header) if campaign in INIT_CAMPAIGNS else ()
    table = {}
    for name, words in re.findall(r'\{\s*"([^"]+)"\s*,\s*"([^"]*)"\s*\}', block.group(1)):
        steps = []
        for word in words.split():
            if word[0] == "+" and word[1:] in QUEUE_TYPES:
                steps.append({"kind": "create", "queue_type": word[1:], "queue_step": len(steps)})
            elif (re.fullmatch(r"-\d", word) and int(word[1:]) < len(steps)
                  and steps[int(word[1:])]["kind"] == "create"):
                target = int(word[1:])
                steps.append({"kind": "release", "queue_type": steps[target]["queue_type"],
                              "queue_step": target})
            elif word[0] == "=" and word[1:] in known_states:
                steps.append({"kind": "state", "queue_type": "", "queue_step": len(steps),
                              "state": word[1:]})
            elif word[0] == "@" and word[1:] in known_stages:
                steps.append({"kind": "init", "queue_type": "", "queue_step": len(steps),
                              "state": word[1:]})
            else:
                raise RuntimeError(f"{header}: sequence {name!r} has a malformed step {word!r}")
        if not steps or name in table:
            raise RuntimeError(f"{header}: sequence {name!r} is empty or listed twice")
        kinds = [s["kind"] for s in steps]
        # The init step acquires the device: it is the first step and the only one.
        if "init" in kinds[1:]:
            raise RuntimeError(f"{header}: sequence {name!r} has an init step that is not the "
                               "first, or two")
        if "init" in kinds and "state" in kinds:
            raise RuntimeError(f"{header}: sequence {name!r} mixes an init step with state")
        # A state or an init is read by the COPY create that follows it, the last step.
        if ("state" in kinds or "init" in kinds) and (
                steps[-1]["kind"], steps[-1]["queue_type"]) != ("create", "copy"):
            raise RuntimeError(f"{header}: sequence {name!r} has state but no COPY create "
                               "as its last step")
        table[name] = steps
    if not table:
        raise RuntimeError(f"{header}: {array} has no row")
    return table


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate receipt field")
    return fields


def check_shape(value, schema, where="receipt"):
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{where} is not an object")
        if schema and set(value) != set(schema):
            odd = sorted(set(value) ^ set(schema))
            raise ValueError(f"{where} fields differ from the schema: {', '.join(odd)}")
        for name, part in schema.items():
            check_shape(value[name], part, f"{where}.{name}" if where != "receipt" else name)
    elif isinstance(schema, list):
        if not isinstance(value, list):
            raise ValueError(f"{where} is not a list")
        for index, item in enumerate(value):
            check_shape(item, schema[0], f"{where}[{index}]")
    elif schema is int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{where} is not a non-negative integer")
    elif not isinstance(value, schema):
        raise ValueError(f"{where} is not a {schema.__name__}")


def plan_of(steps):
    plan = []
    for step in steps:
        entry = {key: step[key] for key in ("kind", "queue_type", "queue_step")}
        if step.get("state"):
            entry["state"] = step["state"]
        plan.append(entry)
    return plan


def check_receipt(receipt, table=None, hardware=None, log=None, sequence=None, schema=None):
    """Raise ValueError unless the receipt is a well-formed record. Returns the receipt.

    A refused queue, a state not built, a removed device and a probe error are all valid
    records. `schema` is the header's schema version; schema 1 is also read."""
    table = table or sequences()
    schema = schema_version() if schema is None else schema
    if not isinstance(receipt, dict):
        raise ValueError("receipt is not an object")
    version = receipt.get("schema_version")
    check_shape(receipt, SCHEMAS.get(version, SCHEMA))
    if version not in (1, 2, schema):
        raise ValueError(f"unknown queue receipt schema {receipt['schema_version']}")
    if hardware and receipt["host"] != hardware + "-declared":
        raise ValueError(f"host {receipt['host']!r}, expected '{hardware}-declared'")
    if sequence is not None and receipt["sequence"] != sequence:
        raise ValueError(f"sequence {receipt['sequence']!r}, expected {sequence!r}")
    steps = receipt["steps"]
    states = [("before", receipt["before"])] + [(f"steps[{i}].after", s["after"])
                                                for i, s in enumerate(steps)]
    for where, state in states:
        if state["device_removed_reason_hresult"] > 0xFFFFFFFF:
            raise ValueError(f"{where}.device_removed_reason_hresult is not a 32-bit value")
        if not state["memory_queried"] and (state["local_budget_bytes"]
                                            or state["local_usage_bytes"]):
            raise ValueError(f"{where} reports memory it did not query")
    if receipt["error"]:
        if steps:
            raise ValueError("a receipt with an error records steps")
    else:
        if receipt["sequence"] not in table:
            raise ValueError(f"unknown sequence {receipt['sequence']!r}")
        if plan_of(steps) != table[receipt["sequence"]]:
            raise ValueError(f"{receipt['sequence']}: steps differ from the sequence table")
        if steps and steps[0]["kind"] == "init":
            if version < 3:
                raise ValueError(f"a schema {version} receipt has an init step")
            before = receipt["before"]
            if before["memory_queried"] or before["device_removed_reason_hresult"]:
                raise ValueError("an init sequence records a device before its init step")
        for index, step in enumerate(steps):
            where = f"{receipt['sequence']} step {index}"
            if step["create_hresult"] > 0xFFFFFFFF:
                raise ValueError(f"{where}: create_hresult is not a 32-bit value")
            failed_call = step.get("failed_call", "")
            reached = step.get("stage_reached", "")
            if step["kind"] == "init":
                check_init_step(step, where, failed_call, reached)
                continue
            if reached:
                raise ValueError(f"{where}: a {step['kind']} step reports a stage")
            if step["kind"] == "state":
                if step["released"]:
                    raise ValueError(f"{where}: a state step is released")
                if step["created"] and failed_call:
                    raise ValueError(f"{where}: a built state names a failed call")
                if step["created"] and step["create_hresult"]:
                    raise ValueError(f"{where}: a built state records a failure")
                if not step["created"] and not failed_call:
                    raise ValueError(f"{where}: a state that was not built names no failed call")
                continue
            if failed_call:
                raise ValueError(f"{where}: a queue step names a failed call")
            if step["kind"] == "create":
                if step["released"] or (step["created"] and step["create_hresult"] >= 0x80000000):
                    raise ValueError(f"{where}: a create is released, or created with a failure")
            elif (step["created"] or step["create_hresult"]
                  or step["released"] != steps[step["queue_step"]]["created"]):
                raise ValueError(f"{where}: a release does not match the queue it releases")
    if log is not None:
        expected = (receipt["sequence"], str(len(steps)), receipt["error"] or "-")
        if DONE_LINE.findall(log) != [expected]:
            raise ValueError("run log lacks exactly one 'd3d12queues: done' line for this receipt")
        if [int(i) for i in STEP_LINE.findall(log)] != list(range(len(steps))):
            raise ValueError("run log step lines differ from the receipt's steps")
        for knob, value in KNOB_LINE.findall(log):
            if value != KNOB_DEFAULTS[knob]:
                raise ValueError(f"a d3d12 knob is set in this launch: {knob}={value}")
    return receipt


def check_init_step(step, where, failed_call, reached):
    """An init step: it reached its stage with nothing failed, or stopped earlier and names
    the call that failed."""
    if step["released"]:
        raise ValueError(f"{where}: an init step is released")
    stages = init_stages()
    asked = stages.index(step["state"])
    if step["created"]:
        if reached != step["state"]:
            raise ValueError(f"{where}: an init that reached its stage reports another "
                             f"({reached!r})")
        if failed_call:
            raise ValueError(f"{where}: an init that reached its stage names a failed call")
        if step["create_hresult"]:
            raise ValueError(f"{where}: an init that reached its stage records a failure")
        return
    if not failed_call:
        raise ValueError(f"{where}: an init that did not reach its stage names no failed call")
    if reached == step["state"]:
        raise ValueError(f"{where}: an init that did not reach its stage reports it as reached")
    if reached and (reached not in stages or stages.index(reached) >= asked):
        raise ValueError(f"{where}: stage_reached {reached!r} is not an earlier stage")


def observed_step(steps):
    """The step a sequence is read by: its COPY create, or its last step."""
    for index, step in enumerate(steps):
        if step["kind"] == "create" and step["queue_type"] == "copy":
            return index
    return len(steps) - 1


def observe(name, receipt, table, campaign="queues"):
    """(created, None) for a receipt the table can be read from, else (None, why not)."""
    if receipt["error"]:
        return None, f"{name}: probe error: {receipt['error']}"
    removed = receipt["before"]["device_removed_reason_hresult"]
    if removed:
        return None, f"{name}: device already removed before the first step (0x{removed:08x})"
    steps = receipt["steps"]
    if plan_of(steps) != table[name]:
        return None, f"{name}: steps differ from the sequence table"
    observed = observed_step(steps)
    if campaign in INIT_CAMPAIGNS:
        init = steps[0]
        if not init["created"]:
            return None, (f"{name}: init stopped after {init['stage_reached'] or 'no stage'}, "
                          f"before {init['state']} ({init['failed_call']} "
                          f"hr=0x{init['create_hresult']:08x})")
    if campaign == "isolate":
        return observe_isolate(name, steps, observed)
    if campaign == "capture":
        # The COPY create reads the capture's order only if every step before it did what
        # the table says on a device that was still there.
        for index, step in enumerate(steps[:observed]):
            if step["kind"] == "create" and not step["created"]:
                return None, (f"{name}: step {index} (create {step['queue_type']}) was refused, "
                              "before the COPY create")
            if step["kind"] == "release" and not step["released"]:
                return None, (f"{name}: step {index} (release {step['queue_type']}) found no "
                              "queue to release, before the COPY create")
            removed = step["after"]["device_removed_reason_hresult"]
            if removed:
                return None, (f"{name}: device removed after step {index} ({step['kind']} "
                              f"{step.get('state') or step['queue_type']}, 0x{removed:08x}), "
                              "before the COPY create")
        return steps[observed]["created"], None
    if campaign == "init":
        removed = steps[0]["after"]["device_removed_reason_hresult"]
        if removed:
            return None, (f"{name}: device removed by the init (0x{removed:08x}), before the "
                          "COPY create")
        return steps[observed]["created"], None
    if campaign == "state":
        for step in steps[:observed]:
            if not step["created"]:
                return None, (f"{name}: state {step['state']} was not built ({step['failed_call']} "
                              f"hr=0x{step['create_hresult']:08x})")
        for step in steps[:observed]:
            removed = step["after"]["device_removed_reason_hresult"]
            if removed:
                return None, (f"{name}: device removed while the state was built "
                              f"(0x{removed:08x}), before the COPY create")
        return steps[observed]["created"], None
    for index, step in enumerate(steps):
        if index != observed and step["kind"] == "create" and not step["created"]:
            return None, (f"{name}: step {index} (create {step['queue_type']}) was refused, "
                          "which no hypothesis predicts")
    return steps[observed]["created"], None


def describe(step):
    return f"{step['kind']} {step.get('state') or step['queue_type']}"


def observe_isolate(name, steps, observed):
    """The isolate campaign's reading of one receipt whose init reached its stage:
    ({removed_after_step, removed_reason_hresult, copy_create_hresult}, None), or
    (None, why not). The first removal ends the reading."""
    removed = steps[0]["after"]["device_removed_reason_hresult"]
    if removed:
        return None, (f"{name}: device removed after step 0 ({describe(steps[0])}, "
                      f"0x{removed:08x}), before the queue steps")
    observation = {"removed_after_step": None, "removed_reason_hresult": 0,
                   "copy_create_hresult": steps[observed]["create_hresult"]}
    for index, step in enumerate(steps[1:], start=1):
        removed = step["after"]["device_removed_reason_hresult"]
        if removed:
            observation.update(removed_after_step=index, removed_reason_hresult=removed)
            break
        at = f"{name}: step {index} ({describe(step)})"
        if step["kind"] == "create" and not step["created"] and index != observed:
            return None, f"{at} was refused (0x{step['create_hresult']:08x}) with the device present"
        if step["kind"] == "release" and not step["released"]:
            return None, f"{at} found no queue to release, with the device present"
    return observation, None


def classify(receipts, table=None, campaign="queues"):
    """classify_d3d12_queue_receipts, or the state, init or capture campaign's
    classify_d3d12_queue_*_receipts, branch for branch: (classification, reason)."""
    table = table or sequences(campaign=campaign)
    names = list(table)
    by_sequence = {}
    for receipt in receipts:
        if receipt["sequence"] not in table:
            return "inconclusive", f"receipt for unknown sequence '{receipt['sequence']}'"
        if receipt["sequence"] in by_sequence:
            return "inconclusive", f"two receipts for {receipt['sequence']}"
        by_sequence[receipt["sequence"]] = receipt
    present = [by_sequence[name] for name in names if name in by_sequence]
    missing = [name for name in names if name not in by_sequence]
    if missing:
        return "inconclusive", "missing sequences: " + ", ".join(missing)
    hosts = list(dict.fromkeys(r["host"] for r in present))
    if len(hosts) > 1:
        return "inconclusive", "receipts declare different hosts: " + ", ".join(hosts)
    limits = list(dict.fromkeys(str(r["app_memory_limit_mb"]) for r in present))
    if len(limits) > 1:
        return "inconclusive", ("receipts record different app_memory_limit_mb: "
                                + ", ".join(limits))
    created = {}
    for name in names:
        created[name], problem = observe(name, by_sequence[name], table, campaign)
        if problem:
            return "inconclusive", problem
    if campaign == "state":
        return classify_state(names, created, table)
    if campaign == "init":
        return classify_init(names, created, table)
    if campaign == "capture":
        return classify_capture(names, created)
    if campaign == "isolate":
        return classify_isolate(names, created, by_sequence)

    def where(group, want):
        return ", ".join(name for name in group if created[name] == want)

    copy_names, third_names = names[:COPY_SEQUENCES], names[COPY_SEQUENCES:]
    copy = "".join("Y" if created[name] else "N" for name in copy_names)
    third = "".join("Y" if created[name] else "N" for name in third_names)
    third_created, third_refused = where(third_names, True), where(third_names, False)
    if copy == "YYYY":
        return "copy_available", ("COPY was created in " + where(copy_names, True)
                                  + ("; the third queue was refused in " + third_refused
                                     if third_refused else ""))
    if copy == "NNNN":
        if third == "YY":
            return "H1_type", ("COPY was refused in all four sequences, also as the only queue, "
                               "and a third DIRECT and a third COMPUTE were created")
        return "inconclusive", ("COPY was refused in all four sequences as H1 predicts, but the "
                                f"third queue was refused in {third_refused}, "
                                "which H1 does not predict")
    if copy == "YYNN":
        if third == "NN":
            return "H2_count", ("the third queue was refused whatever its type (COPY, DIRECT, "
                                "COMPUTE) and COPY was created as the first queue")
        return "inconclusive", ("the COPY results are the ones H2 predicts, but the third queue "
                                f"was created in {third_created}, which H2 does not predict")
    if copy == "YYNY":
        if third == "YY":
            return "H3_order", ("COPY was refused only after the COMPUTE queue was released "
                                "(default-order); it was created alone, first and with COMPUTE "
                                "alive, and a third DIRECT and a third COMPUTE were created")
        return "inconclusive", ("the COPY results are the ones H3 predicts, but the third queue "
                                f"was refused in {third_refused}, which H3 does not predict")
    return "H4_memory_or_other", (f"COPY was created in {where(copy_names, True)} and refused in "
                                  f"{where(copy_names, False)}, which neither H2 nor H3 predicts")


def classify_state(names, created, table):
    """The state campaign's table, once every receipt has been read: names[:-1] are the
    states alone, names[-1] all of them together."""
    alone, together = names[:-1], names[-1]
    state = {name: table[name][0]["state"] for name in alone}
    refused = [state[name] for name in alone if not created[name]]
    if created[together]:
        if not refused:
            return "not_in_listed_state", ("COPY was created after each state alone and after all "
                                           "states together: the cause is not in the listed state")
        return "inconclusive", (f"COPY was refused after {', '.join(refused)} alone but created "
                                "after all states together, which no prediction covers")
    if not refused:
        return "combination", ("COPY was created after each state alone and refused after all "
                               "states together: the combination is needed")
    if len(refused) == 1:
        return "cause:" + refused[0], (f"COPY was refused after {refused[0]} alone and after all "
                                       "states together, and created after each other state alone")
    return "any_state", (f"COPY was refused after each of {', '.join(refused)} alone and after all "
                         "states together: each of them suffices")


def classify_init(names, created, table):
    """The init campaign's table, once every receipt has been read: names are the stages in
    order, each read by its COPY create."""
    stage = {name: table[name][0]["state"] for name in names}
    refused = [stage[name] for name in names if not created[name]]
    if not refused:
        return "never_refused", (f"COPY was created after every stage through {stage[names[-1]]}: "
                                 "the refusal needs something the init and the selftest do not do")
    first = next(i for i, name in enumerate(names) if not created[name])
    later = [stage[name] for name in names[first:] if created[name]]
    if later:
        return "non_monotonic", (f"COPY was refused after {', '.join(refused)} and created after "
                                 f"{', '.join(later)}, a later stage: the refusal does not persist")
    if first == 0:
        return ("first_refusal_after:" + refused[0],
                f"COPY was refused after every stage, from {refused[0]} on")
    return ("first_refusal_after:" + refused[0],
            f"COPY was created after each stage through {stage[names[first - 1]]} and refused "
            f"from {refused[0]} on")


def classify_capture(names, created):
    """The capture campaign's rule, once every receipt has been read: any refused COPY
    reproduces the refusal and names its sequences in table order."""
    refused = [name for name in names if not created[name]]
    kept = [name for name in names if created[name]]
    if not refused:
        return "not_reproducible", ("COPY was created after the COMPUTE queue was created and "
                                    "released in every sequence: the refusal does not reproduce "
                                    "on this build and firmware")
    where = "every sequence" if not kept else (", ".join(refused) + " and created in "
                                               + ", ".join(kept))
    return ("reproduced:" + ",".join(refused),
            f"COPY was refused after the COMPUTE queue was created and released in {where}")


def classify_isolate(names, observed, by_sequence):
    """The isolate campaign's table, once every receipt has been read: the pattern of
    removals in table order, Y removed."""
    pattern = "".join("N" if observed[name]["removed_after_step"] is None else "Y"
                      for name in names)
    removed, kept, refused = [], [], []
    for name in names:
        o = observed[name]
        if o["removed_after_step"] is None:
            kept.append(name)
        else:
            step = by_sequence[name]["steps"][o["removed_after_step"]]
            removed.append(f"{name} after step {o['removed_after_step']} ({describe(step)}, "
                           f"0x{o['removed_reason_hresult']:08x})")
        if o["copy_create_hresult"]:
            refused.append(f"{name} (0x{o['copy_create_hresult']:08x})")
    details = ""
    if removed:
        details += "; removed in " + ", ".join(removed)
    if kept:
        details += "; not removed in " + ", ".join(kept)
    details += ("; COPY refused in " + ", ".join(refused) if refused
                else "; COPY created in every sequence")
    if pattern[0] == "N":
        return "not_repeatable", ("isolate-repeat did not remove the device: the fourth run's "
                                  "hang did not repeat, and no trigger is named" + details)
    if pattern in ISOLATE_TRIGGERS:
        trigger, reading = ISOLATE_TRIGGERS[pattern]
        return "trigger:" + trigger, reading + details
    return "unclassified", (f"removal pattern {pattern} over {', '.join(names)} matches no "
                            "reading: isolate-direct removed the device and a sequence with the "
                            "same DIRECT step did not" + details)


def verify_directory(directory, hardware=None, write=False, force=False, table=None,
                     campaign="queues"):
    """Check every receipt in `directory` and return the statement: classification, reason
    and the per-sequence observations. Raises ValueError for a record that cannot be trusted,
    including a stated classification that differs from the recomputed one."""
    table = table or sequences(campaign=campaign)
    directory = Path(directory)
    stated_path = directory / CLASSIFICATION_FILE
    known = {receipt_name(name) for name in table} | {CLASSIFICATION_FILE}
    for path in sorted(directory.glob("d3d12-queues-*.json")):
        if path.name not in known:
            raise ValueError(f"{path.name} is not a receipt of a sequence in the table")
    receipts = []
    for name in table:
        path = directory / receipt_name(name)
        if not path.exists():
            continue
        log_path = path.with_suffix(".log")
        if hardware and not log_path.exists():
            raise ValueError(f"--hardware requires the run log {log_path.name}")
        log = (log_path.read_text(errors="replace").replace("\r\n", "\n")
               if log_path.exists() else None)
        try:
            receipts.append(check_receipt(
                json.loads(path.read_text(), object_pairs_hook=unique_fields),
                table, hardware, log, name))
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    classification, reason = classify(receipts, table, campaign)
    by_sequence = {receipt["sequence"]: receipt for receipt in receipts}
    # The statement carries the schema of the receipts it was computed from.
    versions = {receipt["schema_version"] for receipt in receipts} or {schema_version()}
    if len(versions) > 1:
        raise ValueError("receipts mix schema versions: "
                         + ", ".join(str(v) for v in sorted(versions)))
    statement = {
        "schema_version": versions.pop(),
        "classification": classification,
        "reason": reason,
        "observations": {name: observe(name, by_sequence[name], table, campaign)[0]
                         if name in by_sequence else None for name in table},
    }
    if write:
        if stated_path.exists() and not force:
            raise ValueError(f"refusing to overwrite recorded {stated_path.name}; pass --force")
        stated_path.write_text(json.dumps(statement, indent=2) + "\n")
    elif stated_path.exists():
        stated = json.loads(stated_path.read_text(), object_pairs_hook=unique_fields)
        check_shape(stated, STATED, CLASSIFICATION_FILE)
        if stated != statement:
            raise ValueError(
                f"stated classification {stated['classification']} ({stated['reason']}) differs "
                f"from the recomputed {classification} ({reason})"
                if (stated["classification"], stated["reason"]) != (classification, reason)
                else "stated observations or schema differ from the recomputed ones")
    return statement, by_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--hardware", choices=HARDWARE,
                        help="require this exact operator declaration in every receipt")
    parser.add_argument("--write-classification", action="store_true",
                        help=f"write {CLASSIFICATION_FILE} instead of comparing with it")
    parser.add_argument("--force", action="store_true",
                        help="with --write-classification, replace a recorded statement")
    parser.add_argument("--list-sequences", action="store_true",
                        help="print the sequence names of the campaign's table and exit")
    parser.add_argument("--campaign", choices=tuple(CAMPAIGNS), default="queues",
                        help="the sequence table and rule the directory is read by "
                             "(default: queues, the first experiment; state, the second; init, "
                             "the third; capture, the fourth; isolate, the fifth)")
    args = parser.parse_args()
    table = sequences(campaign=args.campaign)
    if args.list_sequences:
        print("\n".join(table))
        return 0
    if args.directory is None:
        parser.error("a receipt directory is required")
    try:
        statement, receipts = verify_directory(args.directory, args.hardware,
                                               args.write_classification, args.force, table,
                                               args.campaign)
    except (ValueError, OSError) as exc:
        print(f"GATE=FAIL ({exc})", file=sys.stderr)
        return 1
    print(f"Hardware declaration matched: {args.hardware}" if args.hardware
          else "Hardware declaration was not requested")
    for name in table:
        if name not in receipts:
            print(f"{name}: no receipt")
            continue
        receipt = receipts[name]
        steps = " ".join(
            f"{step['kind']}:{step.get('state') or step['queue_type']}="
            + (f"0x{step['create_hresult']:08x}" if step["kind"] != "release" else "released")
            + f"/removed=0x{step['after']['device_removed_reason_hresult']:08x}"
            + (f" reached={step['stage_reached'] or '-'}" if step["kind"] == "init" else "")
            for step in receipt["steps"])
        print(f"{name}: app_memory_limit_mb={receipt['app_memory_limit_mb']} "
              f"{steps or 'error=' + receipt['error']}")
    print(f"CLASSIFICATION={statement['classification']} ({statement['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
