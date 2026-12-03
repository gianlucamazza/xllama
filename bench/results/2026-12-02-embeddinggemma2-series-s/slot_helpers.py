#!/usr/bin/env python3
"""Helpers for slot.sh (EmbeddingGemma 2 Series S console bench, #522). Standard library only."""
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "embed-gemma2"
GATE_MIB = 3584
COS_MIN = 0.999
BATCH = 8

ENTRY = {
    "name": MODEL,
    "display": "EmbeddingGemma 2 (GGUF · embedding, ladder probe)",
    "model_name": "EmbeddingGemma 2",
    "maker": "Google",
    "kind": "gguf",
    "role": "embedding",
    "n_ctx": 512,
    "hf_base_url": "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/"
                   "6ea3e3a309d12a4779cfda98b8c19800d2d5da71",
    "files": [
        {"filename": "embeddinggemma-2-Q8_0.gguf", "approx_bytes": 309855456,
         "sha256": "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135"},
    ],
}


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fixture():
    return _load(HERE / "fixture.json")


def merge_manifest(existing, out):
    """The operator's override (if any) plus ENTRY, replacing a same-name entry."""
    doc = {"models": []}
    if existing:
        doc = _load(existing)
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


def peak(path):
    """Max WorkingSet / PrivateWorkingSet over every sample, and the sample count."""
    mx = mpw = n = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                _, ws, pws = line.split("\t")
                mx, mpw, n = max(mx, int(ws)), max(mpw, int(pws)), n + 1
    except OSError:
        pass
    print(f"{mx}\t{mpw}\t{n}")


def health_check(path):
    """'<embeddings capability> <llama_cpp runtime>' from /health."""
    doc = _load(path)
    caps = doc.get("capabilities", {})
    rt = (doc.get("runtime") or {}).get("llama_cpp", "unknown")
    print(f"{str(caps.get('embeddings', False)).lower()}\t{rt}")


def runtime_ok(rt):
    """gemma-embedding2 needs llama.cpp v0.7.0 or later: accept v0.8.0 (8642541b) or newer."""
    s = rt.lower()
    ok = "8642541" in s  # /health reports the 7-char short hash
    for tag in s.replace("(", " ").replace(")", " ").split():
        if tag.startswith("v") and tag[1:2].isdigit():
            try:
                major, minor = (int(x) for x in tag[1:].split(".")[:2])
            except ValueError:
                continue
            ok = ok or (major, minor) >= (0, 8)
    sys.exit(0 if ok else 1)


def models_has(path):
    """Exit 0 when /v1/models lists MODEL with capabilities.embedding true."""
    for m in _load(path).get("data", []):
        if m.get("id") == MODEL and (m.get("capabilities") or {}).get("embedding") is True:
            sys.exit(0)
    sys.exit(1)


def _body(inputs):
    return {"model": MODEL, "input": inputs}


def write_requests(outdir):
    """Request bodies: parity/<i>.json, passages/<b>.json (BATCH each), queries/<id>.json."""
    fx = _fixture()
    out = Path(outdir)
    for sub in ("parity", "passages", "queries"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(fx["parity"]):
        (out / "parity" / f"{i:02d}.json").write_text(json.dumps(_body(p["input"]), ensure_ascii=False))
    pas = fx["belebele"]["passages"]
    for b in range(0, len(pas), BATCH):
        chunk = [p["input"] for p in pas[b:b + BATCH]]
        (out / "passages" / f"{b // BATCH:03d}.json").write_text(
            json.dumps(_body(chunk), ensure_ascii=False))
    for qd in fx["belebele"]["queries"]:
        (out / "queries" / f"{qd['id']}.json").write_text(json.dumps(_body(qd["input"]), ensure_ascii=False))
    for k, t in fx["throughput"].items():
        (out / f"tp-{k}.json").write_text(json.dumps(_body(t["input"]), ensure_ascii=False))
        (out / f"tp-{k}x8.json").write_text(json.dumps(_body([t["input"]] * BATCH), ensure_ascii=False))
    print(len(fx["parity"]), (len(pas) + BATCH - 1) // BATCH, len(fx["belebele"]["queries"]))


def _vectors(path):
    doc = _load(path)
    return [d["embedding"] for d in sorted(doc.get("data", []), key=lambda d: d["index"])], \
        (doc.get("usage") or {}).get("prompt_tokens")


def _cos(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def check_parity(respdir, only=""):
    """Cosine of each console vector against the host vector; tokens; unit norm."""
    fx = _fixture()
    idx = [int(only)] if only != "" else range(len(fx["parity"]))
    rows = []
    for i in idx:
        ref = fx["parity"][i]
        try:
            vecs, tok = _vectors(Path(respdir) / f"{i:02d}.response.json")
            v = vecs[0]
            rows.append({"i": i, "cos": round(_cos(v, ref["vector"]), 6),
                         "norm": round(math.sqrt(sum(x * x for x in v)), 6),
                         "dims": len(v), "tokens": tok, "host_tokens": ref["tokens"]})
        except (OSError, ValueError, KeyError, IndexError):
            rows.append({"i": i, "cos": None})
    cs = [r["cos"] for r in rows if r.get("cos") is not None]
    ok = (len(cs) == len(rows) and min(cs) >= COS_MIN
          and all(r["dims"] == 768 and abs(r["norm"] - 1) < 1e-4 for r in rows))
    print(json.dumps({"ok": ok, "n": len(rows), "min_cos": min(cs) if cs else None,
                      "tokens_match": all(r.get("tokens") == r.get("host_tokens") for r in rows),
                      "rows": rows}))


def check_belebele(respdir):
    """Rank the 488 console passage vectors for each console query vector and compare
    with the host top-10 (receipts 2026-12-02-embedding-retrieval)."""
    fx = _fixture()
    bl = fx["belebele"]
    rd = Path(respdir)
    pvecs = []
    for b in range((len(bl["passages"]) + BATCH - 1) // BATCH):
        vecs, _ = _vectors(rd / "passages" / f"{b:03d}.response.json")
        pvecs.extend(vecs)
    if len(pvecs) != len(bl["passages"]):
        print(json.dumps({"ok": False, "error": f"{len(pvecs)} passage vectors"}))
        return
    pids = [p["id"] for p in bl["passages"]]
    pvecs = [_unit(v) for v in pvecs]
    same_top1 = 0
    overlap = []
    rows = []
    for qd in bl["queries"]:
        try:
            qv = _unit(_vectors(rd / "queries" / f"{qd['id']}.response.json")[0][0])
        except (OSError, ValueError, KeyError, IndexError):
            rows.append({"q": qd["id"], "error": "no vector"})
            overlap.append(0.0)
            continue
        scores = [sum(a * b for a, b in zip(qv, pv)) for pv in pvecs]
        top = [pids[i] for i in sorted(range(len(pids)), key=lambda i: (-scores[i], i))[:10]]
        host = qd["host_top10"]
        ov = len(set(top) & set(host)) / 10
        overlap.append(ov)
        same_top1 += top[0] == host[0]
        rows.append({"q": qd["id"], "top1": top[0], "host_top1": host[0], "overlap": ov})
    n = len(bl["queries"])
    mean_ov = sum(overlap) / n
    ok = same_top1 >= n - 1 and mean_ov >= 0.9
    print(json.dumps({"ok": ok, "queries": n, "same_top1": same_top1, "mean_top10_overlap": round(mean_ov, 4),
                      "min_top10_overlap": min(overlap), "rows": rows}))


def throughput(respdir, key, reps):
    """Median server time over /api/embed responses tp-<key>-<i>: vectors/s and tokens/s."""
    rd = Path(respdir)
    rows = []
    for i in range(1, int(reps) + 1):
        try:
            r = _load(rd / f"tp-{key}-{i}.response.json")
        except (OSError, ValueError):
            continue
        work = (r.get("total_duration", 0) - r.get("load_duration", 0)) / 1e9
        rows.append((work, r.get("prompt_eval_count", 0), len(r.get("embeddings") or [])))
    if not rows:
        print(f"{key}\tNA\tNA\tNA\tNA")
        return
    rows.sort()
    work, tok, nvec = rows[len(rows) // 2]
    print(f"{key}\t{tok}\t{nvec}\t{work:.3f}\t{nvec / work:.2f}\t{tok / work:.1f}" if work > 0
          else f"{key}\t{tok}\t{nvec}\t0\tNA\tNA")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    globals()[cmd.replace("-", "_")](*args)
