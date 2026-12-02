#!/usr/bin/env python3
"""Per-criterion PASS/FAIL for the #893 Series S slot (criteria preregistered in
https://github.com/gianlucamazza/xllama/issues/893#issuecomment-7351638235).

usage: summarize.py <run-dir>   (writes <run-dir>/summary.json and prints the table)

How each figure is read (fixed before the run):
- private / non-private: Device Portal PrivateWorkingSet and WorkingSetSize - PrivateWorkingSet.
  SmolLM2: median over the `idle-<m>-<layout>` window (model resident through the LAN API,
  no request running). Whisper: the probe process exits after its runs, so the sample with
  the largest PrivateWorkingSet in `probe-whisper-<layout>` is used, non-private from that
  same sample.
- peak: SmolLM2 median bench peak_ws_mb over the kept runs; Whisper probe final.peak_ws_mb.
- load: SmolLM2 median bench load_ms; Whisper probe load_ms.
- tok/s: SmolLM2 median prompt_tok_s and decode_tok_s.
"""

import csv
import json
import statistics
import sys
from pathlib import Path

D = Path(sys.argv[1])
MIB = 1024 * 1024
MODELS = {  # short -> (catalogue id, criterion-1/2 threshold MiB = 0.8 x Gather table)
    "s360m": ("smollm2-360m-cpu-int4", 144),
    "s1.7b": ("smollm2-1.7b-cpu-int4", 307),
    "whisper": ("whisper-base-cpu-fp32", 80),
}
WER_TARGET = 0.0662


def load_json(name):
    p = D / name
    return json.loads(p.read_text()) if p.is_file() else None


def samples(label):
    out = []
    p = D / "samples.jsonl"
    if not p.is_file():
        return out
    for line in p.read_text().splitlines():
        try:
            s = json.loads(line)
        except ValueError:
            continue
        proc = s.get("proc")
        if s.get("label") == label and proc and "PrivateWorkingSet" in proc and "WorkingSetSize" in proc:
            out.append(proc)
    return out


def memory(short, layout):
    if short == "whisper":
        procs = samples(f"probe-whisper-{layout}")
        if not procs:
            return None
        top = max(procs, key=lambda p: p["PrivateWorkingSet"])
        return {"private_mib": top["PrivateWorkingSet"] / MIB,
                "nonprivate_mib": (top["WorkingSetSize"] - top["PrivateWorkingSet"]) / MIB,
                "ws_peak_mib": max(p["WorkingSetSize"] for p in procs) / MIB, "n": len(procs)}
    procs = samples(f"idle-{short}-{layout}")
    if not procs:
        return None
    return {"private_mib": statistics.median(p["PrivateWorkingSet"] for p in procs) / MIB,
            "nonprivate_mib": statistics.median(p["WorkingSetSize"] - p["PrivateWorkingSet"] for p in procs) / MIB,
            "ws_peak_mib": max(p["WorkingSetSize"] for p in samples(f"bench-{short}-{layout}") + procs) / MIB,
            "n": len(procs)}


def bench(short, layout):
    p = D / f"bench-{short}-{layout}.csv"
    if not p.is_file():
        return None
    rows = [r for r in csv.DictReader(p.open()) if r.get("peak_ws_mb") and not r["host"].endswith(("-timeout", "-stall", "-hung"))]
    if not rows:
        return None
    med = lambda k: statistics.median(float(r[k]) for r in rows)  # noqa: E731
    return {"peak_mib": med("peak_ws_mb"), "load_ms": med("load_ms"),
            "prompt_tok_s": med("prompt_tok_s"), "decode_tok_s": med("decode_tok_s"), "runs": len(rows)}


def probe(layout):
    r, s = load_json(f"whisper-{layout}.json"), load_json(f"whisper-{layout}.scored.json")
    if not r or not s or r.get("status") != "ok":
        return None
    return {"peak_mib": r["final"]["peak_ws_mb"], "load_ms": r["load_ms"],
            "after_load_ws_mib": r["after_load"]["working_set_mb"], "wer": s.get("corpus_wer"),
            "texts": [c.get("text") for c in r.get("clips", [])], "median_rtf": s.get("median_rtf")}


def verdict(ok):
    return "PASS" if ok is True else ("FAIL" if ok is False else "NO DATA")


def main():
    res, rows = {}, []
    perf = {s: {l: (probe(l) if s == "whisper" else bench(s, l)) for l in ("merged", "xd")} for s in MODELS}
    mem = {s: {l: memory(s, l) for l in ("merged", "xd")} for s in MODELS}
    res.update(perf=perf, memory=mem)

    def both(d):
        return d["merged"] is not None and d["xd"] is not None

    # 1 mapping: private lower by >= threshold, non-private no lower
    c1 = {}
    for s, (_, thr) in MODELS.items():
        m = mem[s]
        if not both(m):
            c1[s] = (None, "no samples")
            continue
        dp = m["merged"]["private_mib"] - m["xd"]["private_mib"]
        nonpriv_ok = m["xd"]["nonprivate_mib"] >= m["merged"]["nonprivate_mib"]
        c1[s] = (dp >= thr and nonpriv_ok,
                 f"private {m['merged']['private_mib']:.0f}->{m['xd']['private_mib']:.0f} (-{dp:.0f}, need {thr}); "
                 f"non-private {m['merged']['nonprivate_mib']:.0f}->{m['xd']['nonprivate_mib']:.0f}")
    # 2 peak saving
    c2 = {}
    for s, (_, thr) in MODELS.items():
        p = perf[s]
        if not both(p):
            c2[s] = (None, "no data")
            continue
        d = p["merged"]["peak_mib"] - p["xd"]["peak_mib"]
        c2[s] = (d >= thr, f"peak {p['merged']['peak_mib']:.0f}->{p['xd']['peak_mib']:.0f} (-{d:.0f}, need {thr})")
    # 3 whisper WER exactly 6.62 % and identical transcripts
    w = perf["whisper"]
    if both(w):
        ok = w["xd"]["wer"] is not None and round(w["xd"]["wer"], 4) == WER_TARGET and w["xd"]["texts"] == w["merged"]["texts"]
        c3 = (ok, f"WER merged {w['merged']['wer']} xd {w['xd']['wer']}; transcripts "
                  f"{'identical' if w['xd']['texts'] == w['merged']['texts'] else 'DIFFER'}")
    else:
        c3 = (None, "no probe result")
    # 4 greedy identical + tok/s within 5 %
    c4 = {}
    for s in ("s360m", "s1.7b"):
        g = {l: load_json(f"greedy-{s}-{l}.json") for l in ("merged", "xd")}
        p = perf[s]
        if not all(g.values()) or not both(p):
            c4[s] = (None, "no data")
            continue
        same = [a == b and a is not None for a, b in zip(g["merged"], g["xd"])]
        if len(same) != 3 or len(g["xd"]) != 3:
            same = [False]
        within = all(abs(p["xd"][k] / p["merged"][k] - 1) <= 0.05 for k in ("prompt_tok_s", "decode_tok_s"))
        c4[s] = (all(same) and within,
                 f"greedy {'identical' if all(same) else 'DIFFER'} ({sum(same)}/3); prefill "
                 f"{p['merged']['prompt_tok_s']:.1f}->{p['xd']['prompt_tok_s']:.1f}, decode "
                 f"{p['merged']['decode_tok_s']:.1f}->{p['xd']['decode_tok_s']:.1f}")
    # 5 load no worse than +20 %
    c5 = {}
    for s in MODELS:
        p = perf[s]
        if not both(p):
            c5[s] = (None, "no data")
            continue
        c5[s] = (p["xd"]["load_ms"] <= 1.2 * p["merged"]["load_ms"],
                 f"load {p['merged']['load_ms']:.0f}->{p['xd']['load_ms']:.0f} ms")
    # 6 restarts: 3 per model, all ok, no new dump
    c6 = {}
    lines = (D / "restarts.tsv").read_text().splitlines() if (D / "restarts.tsv").is_file() else []
    before, after = load_json("dumps-before.json"), load_json("dumps-after.json")

    def dump_items(d):
        if isinstance(d, dict):
            d = next((v for v in d.values() if isinstance(v, list)), [])
        return sorted(json.dumps(x, sort_keys=True) for x in (d or []))

    new_dumps = None if before is None or after is None else [x for x in dump_items(after) if x not in dump_items(before)]
    res["new_dumps"] = new_dumps
    for s in MODELS:
        oks = [l.split("\t")[2] == "1" for l in lines if l.startswith(s + "\t")]
        detail = f"{sum(oks)}/{len(oks)} restarts ok; new dumps: {'unknown' if new_dumps is None else len(new_dumps)}"
        if len(oks) < 3:
            ok = None
        elif not all(oks) or new_dumps:
            ok = False
        elif new_dumps is None:
            ok = None
        else:
            ok = True
        c6[s] = (ok, detail)

    table = [("1 mapping (private)", c1), ("2 peak saving", c2), ("3 whisper WER/text", {"whisper": c3}),
             ("4 greedy + tok/s", c4), ("5 load <= +20 %", c5), ("6 restarts", c6)]
    print(f"{'criterion':<22} {'model':<8} verdict  detail")
    out = []
    for name, per in table:
        for s, (ok, detail) in per.items():
            print(f"{name:<22} {s:<8} {verdict(ok):<8} {detail}")
            out.append({"criterion": name, "model": s, "verdict": verdict(ok), "detail": detail})
    print(f"{'7 upgrade':<22} {'all':<8} N/A      needs the catalogue PR's CI package")
    print(f"{'8 /api/pull':<22} {'all':<8} N/A      needs the catalogue PR's CI package")
    per_model = {s: all(r["verdict"] == "PASS" for r in out if r["model"] == s) for s in MODELS}
    print("per model (all of 1-6):", ", ".join(f"{MODELS[s][0]}={'PASS' if v else 'FAIL'}" for s, v in per_model.items()))
    res.update(criteria=out, per_model=per_model)
    (D / "summary.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
