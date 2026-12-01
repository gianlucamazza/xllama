#!/usr/bin/env python3
"""E3 / #778 part 1: the four-column Q4_0 arm against the single-column reference, by identity.

Replays against a directory that holds the dumps (they are not committed: 1.29 GiB).
Reads console-gpu-c4/positions/<id>.bin.positions.bin and console-gpu-c4/logs/<id>-dist.log
under the control directory, and ref-hashes.json (the 2026-11-30 rerun's dump-hashes.json).

PASS needs a reference hash for exactly the prompts t01..t16 (an empty, partial or
larger reference fails), and, for every one of them:
  - the dump's size equal to positions x vocab_size x 4 from its JSON sidecar
    (a partial fetch is never hashed);
  - the dump's SHA-256 equal to the single-column console GPU hash;
  - the log showing `prefill_columns=4` and a non-zero count of four-column dispatches.
Writes receipt.json and prints one verdict line. Exit 0 on PASS, 1 otherwise.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
ARM = D / "console-gpu-c4"
REF = D / "ref-hashes.json"
if not REF.is_file():  # in the repository: the 2026-11-30 rerun's hashes
    REF = Path(__file__).resolve().parent.parent / "2026-11-30-adr0010-control-lfm25-1.2b-rerun" / "dump-hashes.json"
ref = json.loads(REF.read_text())["console-gpu"]
# The frozen 2026-11-16 control prompts. The reference must hold exactly these: a
# reference with fewer keys would otherwise check fewer prompts and still pass.
PROMPTS = [f"t{i:02d}" for i in range(1, 17)]
ref_problems = []
missing = [pid for pid in PROMPTS if pid not in ref]
extra = sorted(set(ref) - set(PROMPTS))
if missing:
    ref_problems.append("reference has no hash for " + ", ".join(missing))
if extra:
    ref_problems.append("reference has unexpected prompts " + ", ".join(extra))

COLS = re.compile(r"prefill_columns=(\d+)")
# backend_free: "[xllama] d3d12: N graph_compute calls, ..., M c4 dispatches"
C4 = re.compile(r"(\d+) c4 dispatches")

rows, ok = [], not ref_problems
for pid in PROMPTS:
    dump = ARM / "positions" / f"{pid}.bin.positions.bin"
    log = ARM / "logs" / f"{pid}-dist.log"
    row = {"prompt": pid, "ref_sha256": ref.get(pid)}
    meta = dump.with_name(f"{pid}.bin.positions.json")
    expected = None
    if meta.is_file():
        m = json.loads(meta.read_text())
        expected = len(m["positions"]) * int(m["vocab_size"]) * 4  # fp32 rows
    row["expected_bytes"] = expected
    if not dump.is_file():
        row.update(sha256=None, identical=False, error="dump missing")
    elif expected is None or dump.stat().st_size != expected:
        # Never hash a partial fetch: the size must match the dump's own sidecar.
        row.update(sha256=None, bytes=dump.stat().st_size, identical=False,
                   error="size does not match the sidecar (partial or missing fetch)")
    else:
        h = hashlib.sha256()
        with dump.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        row["sha256"] = h.hexdigest()
        row["bytes"] = dump.stat().st_size
        row["identical"] = pid in ref and row["sha256"] == ref[pid]
    text = log.read_text(errors="replace") if log.is_file() else ""
    cols = COLS.findall(text)
    c4 = [int(x) for x in C4.findall(text)]
    row["prefill_columns"] = cols[-1] if cols else None
    row["four_column_dispatches"] = max(c4) if c4 else None
    row["kernel_ran"] = row["prefill_columns"] == "4" and bool(c4) and max(c4) > 0
    ok &= bool(row["identical"]) and row["kernel_ran"]
    rows.append(row)

receipt = {
    "experiment": "E3 part 1 (#778): ADR 0010 control of the rebuilt four-column Q4_0 kernel by identity",
    "model": "lfm25-1.2b-instruct (QAD Q4_0)",
    "knob": "d3d12-prefill-columns.txt = 4",
    "gpu_layers": 99,
    "reference": "docs/research/evidence/2026-11-30-adr0010-control-lfm25-1.2b-rerun/dump-hashes.json (console-gpu)",
    "package": (D / "package.txt").read_text().strip() if (D / "package.txt").is_file() else None,
    "rows": rows,
    "identical": sum(1 for r in rows if r.get("identical")),
    "kernel_ran": sum(1 for r in rows if r["kernel_ran"]),
    "verdict": "PASS" if ok else "FAIL",
}
if ref_problems:
    receipt["reference_errors"] = ref_problems
(D / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
for problem in ref_problems:
    print(f"FAIL: {problem}", file=sys.stderr)
print(f"{receipt['verdict']}: identical {receipt['identical']}/{len(rows)}, kernel ran {receipt['kernel_ran']}/{len(rows)}")
sys.exit(0 if ok else 1)
