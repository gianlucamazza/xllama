"""Aggregate sidecar counters for the measured repetition in each console arm."""
import csv
import json
from pathlib import Path
import re

root = Path(__file__).parent
records = re.compile(rb"(?:cpu-attn-clock: |attention-profile-sched: )([^\r\n]+)")
fields = re.compile(rb"(\w+)=(\d+)")
report = {}
for cell in ("timer-overhead", "flash-validation"):
    report[cell] = {}
    for arm in "AB":
        with (root / f"{cell}-{arm}.csv").open() as fp:
            (row,) = list(csv.DictReader(fp))
        assert row["model"] == "lfm25-1.2b-instruct" and row["backend"] == "d3d12"
        assert row["n_ctx"] == "2048" and row["n_gen_tok"] == "128"
        phase = None
        runs = []
        for line in (root / f"{cell}-{arm}-trace.txt").read_bytes().splitlines():
            if b"[xllama] prefill starting:" in line:
                runs.append({"prefill": {}, "decode": {}})
                phase = "prefill"
            elif b"[xllama] prefill done:" in line:
                phase = "decode"
            elif b"[xllama] done:" in line:
                phase = None
            if phase and (match := records.search(line)):
                counters = runs[-1][phase]
                for key, value in fields.findall(match[1]):
                    name = key.decode()
                    counters[name] = counters.get(name, 0) + int(value)
        assert len(runs) == 2, (cell, arm, len(runs))
        measured = runs[-1]
        for phase, counters in measured.items():
            if cell == "timer-overhead" and arm == "A":
                assert not counters
                continue
            assert counters["kv_nodes"] > 0, (cell, arm, counters)
            assert counters["copies"] + counters["boundary_waits"] > 0, (cell, arm, phase)
            if phase == "prefill":
                assert counters["copies"] > 0, (cell, arm, counters)
            if cell == "flash-validation" and arm == "A":
                assert counters["fa_nodes"] == counters["fa_us"] == 0
            else:
                assert counters["fa_nodes"] > 0 and counters["fa_us"] > 0
        report[cell][arm] = {"csv": row, "measured": measured}
print(json.dumps(report, indent=2))
