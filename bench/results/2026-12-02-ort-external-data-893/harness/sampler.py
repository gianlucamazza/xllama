#!/usr/bin/env python3
"""Sample the xllama process from Device Portal once a second (#893 slot).

usage: sampler.py <package-family> <label-file> <out.jsonl> -- <curl args...> <processes-url>
Each line: {"t": unix, "label": <label-file content>, "proc": {every numeric field of the
process whose PackageFullName is in the family}}. A sample without the process
is written with "proc": null (the app between runs). Stops on SIGTERM.
"""

import json
import signal
import subprocess
import sys
import time

PF, LABEL_FILE, OUT = sys.argv[1:4]
CURL = sys.argv[sys.argv.index("--") + 1 :]
running = True


def stop(*_):
    global running
    running = False


signal.signal(signal.SIGTERM, stop)


def in_family(proc):
    # PackageFullName is Name_Version_Arch_ResourceId_PublisherId; family is Name_PublisherId.
    parts = str(proc.get("PackageFullName", "")).rsplit("_", 4)
    return len(parts) == 5 and f"{parts[0]}_{parts[4]}" == PF


with open(OUT, "a", buffering=1) as out:
    while running:
        t0 = time.time()
        try:
            label = open(LABEL_FILE).read().strip()
        except OSError:
            label = ""
        try:
            raw = subprocess.run(["curl", "-m", "4", *CURL], capture_output=True, timeout=6).stdout
            procs = json.loads(raw).get("Processes") or []
            mine = [p for p in procs if isinstance(p, dict) and in_family(p)]
            proc = None
            if mine:
                p = max(mine, key=lambda q: q.get("WorkingSetSize") or 0)
                proc = {k: v for k, v in p.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                proc["ImageName"] = p.get("ImageName")
            out.write(json.dumps({"t": round(t0, 2), "label": label, "proc": proc}) + "\n")
        except (subprocess.SubprocessError, ValueError, AttributeError) as exc:
            out.write(json.dumps({"t": round(t0, 2), "label": label, "error": str(exc)[:200]}) + "\n")
        time.sleep(max(0.0, 1.0 - (time.time() - t0)))
