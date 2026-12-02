#!/usr/bin/env python3
"""Helpers for slot.sh (#1111 Series S rerank probe). Standard library only."""
import json
import math
import sys
import time

ENTRY = {
    "name": "rerank-bge-v2-m3",
    "display": "BGE Reranker v2 m3 (GGUF · rerank)",
    "model_name": "BGE Reranker v2 m3",
    "maker": "BAAI",
    "kind": "gguf",
    "role": "rerank",
    "n_ctx": 2048,
    "headroom_mb": 850,
    "hf_base_url": "https://github.com/gianlucamazza/xllama/releases/download/models-v1",
    "files": [
        {"filename": "LICENSE", "role": "licence", "remote": "rerank-bge-v2-m3_LICENSE",
         "approx_bytes": 11358,
         "sha256": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"},
        {"filename": "NOTICE", "role": "notice", "remote": "rerank-bge-v2-m3_NOTICE",
         "approx_bytes": 241,
         "sha256": "79b050ab5ee4a73908fbaa202cde1e718e2a68e147bd0fdea52f3ed5391a4e12"},
        {"filename": "bge-reranker-v2-m3-Q8_0.gguf",
         "remote": "rerank-bge-v2-m3_bge-reranker-v2-m3-Q8_0.gguf", "approx_bytes": 635673600,
         "sha256": "6f92f018998fa460c74c2d0fc5338176881dc8ef4f20278cb5cb6acd3b2aa44e"},
    ],
}


def merge_manifest(existing, out):
    """The operator's override (if any) plus ENTRY, replacing a same-name entry."""
    doc = {"models": []}
    if existing:
        with open(existing, encoding="utf-8") as f:
            doc = json.load(f)
        if isinstance(doc, list):
            doc = {"models": doc}
    doc["models"] = [m for m in doc.get("models", []) if m.get("name") != ENTRY["name"]]
    doc["models"].append(ENTRY)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)


def sample(family):
    """One WDP /api/resourcemanager/processes body on stdin -> 'epoch ws_mb pws_mb'."""
    try:
        data = json.load(sys.stdin)
    except ValueError:
        return
    procs = data.get("Processes", []) if isinstance(data, dict) else data
    ws = pws = 0
    for p in procs:
        parts = str(p.get("PackageFullName", "")).rsplit("_", 4)
        if len(parts) != 5 or f"{parts[0]}_{parts[4]}" != family:
            continue
        ws = max(ws, int(p.get("WorkingSetSize") or 0) // 1048576)
        pws = max(pws, int(p.get("PrivateWorkingSet") or 0) // 1048576)
    if ws:
        print(f"{time.time():.3f}\t{ws}\t{pws}")


def _rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            t, ws, pws = line.split("\t")
            yield float(t), int(ws), int(pws)


def window(path, t0, t1):
    """Max WorkingSet and PrivateWorkingSet sampled in [t0, t1]; the last sample before t0."""
    t0, t1 = float(t0), float(t1)
    before = (0, 0)
    mx_ws = mx_pws = 0
    n = 0
    for t, ws, pws in _rows(path):
        if t < t0:
            before = (ws, pws)
        elif t <= t1:
            n += 1
            mx_ws, mx_pws = max(mx_ws, ws), max(mx_pws, pws)
    print(json.dumps({"base_ws": before[0], "base_pws": before[1], "max_ws": mx_ws,
                      "max_pws": mx_pws, "samples": n}))


def fixture_requests(fixture, outdir, model):
    """One /v1/rerank body per fixture query: <outdir>/<id>.request.json."""
    with open(fixture, encoding="utf-8") as f:
        fx = json.load(f)
    for q in fx["queries"]:
        body = {"model": model, "query": q["query"], "documents": q["documents"]}
        with open(f"{outdir}/{q['id']}.request.json", "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False)
        print(q["id"])


def check_fixture(fixture, respdir):
    """Top-1 per query and logit error against the reference logits."""
    with open(fixture, encoding="utf-8") as f:
        fx = json.load(f)
    top1 = 0
    err = 0.0
    scored = 0
    tokens = 0
    for q in fx["queries"]:
        try:
            with open(f"{respdir}/{q['id']}.response.json", encoding="utf-8") as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        res = r.get("results") or []
        want = q["reference_logits"]
        got = [None] * len(want)
        for item in res:
            got[item["index"]] = item["relevance_score"]
        if any(g is None for g in got):
            continue
        scored += len(got)
        tokens += (r.get("usage") or {}).get("prompt_tokens", 0)
        top1 += max(range(len(got)), key=lambda i: got[i]) == max(range(len(want)),
                                                                   key=lambda i: want[i])
        err = max(err, max(abs(a - b) for a, b in zip(got, want)))
    want_tokens = sum(sum(q["reference_tokens"]) for q in fx["queries"])
    print(json.dumps({"queries": len(fx["queries"]), "top1": top1, "scores": scored,
                      "max_abs_logit_error": round(err, 4), "tokens": tokens,
                      "reference_tokens": want_tokens}))


def tokens_of(path):
    with open(path, encoding="utf-8") as f:
        print(json.load(f).get("usage", {}).get("prompt_tokens", 0))


def throughput_body(model, reps, out):
    base = ("The console runs a single resident model and swaps it when a request "
            "names another one. ")
    body = {"model": model, "query": "how does the console swap models?",
            "documents": [base * int(reps)] * 8}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(body, f)


def reps_for(target, t1, t2):
    """Repetitions of the base sentence for a target pair length, from two probes
    (usage of 8 pairs with 1 and 2 repetitions)."""
    per = (int(t2) - int(t1)) / 8
    fixed = int(t1) / 8 - per
    print(max(1, round((int(target) - fixed) / per)))


def ps_models(path):
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        print("unreadable")
        return
    names = [m.get("name") or m.get("model") or "?" for m in doc.get("models", [])]
    print(",".join(names) if names else "none")


def models_has(path, model, role):
    """Exit 0 when /v1/models lists <model> (with <role> unless role is '-')."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    for m in doc.get("data", []):
        if m.get("id") == model and (role == "-" or m.get("role") == role):
            sys.exit(0)
    sys.exit(1)


def health_rerank(path):
    with open(path, encoding="utf-8") as f:
        print(str(json.load(f).get("capabilities", {}).get("rerank", False)).lower())


def predict(headroom, ws, limit, resident):
    """transient_job_needs_release: limit != 0 && (headroom == 0 || ws + headroom > limit),
    and only when a session is resident (make_room_for_transient_job_locked)."""
    headroom, ws, limit = int(headroom), int(ws), int(limit)
    needs = limit != 0 and (headroom == 0 or ws + headroom > limit)
    print("release" if (resident not in ("none", "unreadable") and needs) else "keep")


def elapsed(t0, t1):
    print(f"{float(t1) - float(t0):.3f}")


def throughput_row(target, tokens, med, load):
    med, load = float(med), float(load)
    net = 8 / (med - load) if med > load else 0.0
    print(f"{target}\t{tokens}\t{med:.2f}\t{8 / med:.3f}\t{net:.3f}")


def headroom_mb(*incs):
    vals = [int(v) for v in incs if v not in ("", "NA")]
    print(int(math.ceil(max(vals) / 50.0) * 50) if vals else "NA")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    globals()[cmd.replace("-", "_")](*args)
