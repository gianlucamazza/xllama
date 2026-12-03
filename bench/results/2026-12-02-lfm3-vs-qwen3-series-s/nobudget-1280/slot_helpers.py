#!/usr/bin/env python3
"""Helpers for slot.sh (#522 LFM3 vs qwen3-1.7b time-to-answer on Series S).

Standard library only, plus the repo's eval-standard-generative.py for the
frozen GSM8K items, prompt and scorer (imported from the console-main worktree).
The preregistered rule lives here (decide) so the slot prints exactly it.
"""
import importlib.util
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

LFM3_ID = "lfm3-1.7b"
QWEN3_ID = "qwen3-1.7b"
GGUF = "LFM3-1.7B-QAD-Q4_0.gguf"
GGUF_SHA = "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"
GGUF_BYTES = 1049615680
HF_REV = "cd0c74c575b5c416f3011b5b4c298077f26ca8c2"

ENTRY = {
    "name": LFM3_ID,
    # The override rule: display starts with model_name.
    "display": "LFM3 1.7B (GGUF · CPU · QAD Q4_0, #522 probe)",
    "model_name": "LFM3 1.7B",
    "maker": "Liquid AI",
    "kind": "gguf",
    "n_ctx": 2048,
    "hf_base_url": f"https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/{HF_REV}",
    "files": [{"filename": GGUF, "approx_bytes": GGUF_BYTES, "sha256": GGUF_SHA}],
}

# Preregistered on #522 (do not edit after the comment).
N_ITEMS = 50          # the first 50 of the frozen 100 GSM8K items, spec order
BLOCK = 10            # items per block; blocks alternate qwen3, lfm3, qwen3, ...
MAX_TOKENS = 1024
BUDGET = {QWEN3_ID: 512, LFM3_ID: 768}
SPEED_GAIN = 0.15     # LFM3 median time-to-answer at least 15 % lower
ACC_MARGIN = 3        # LFM3 correct >= qwen3 correct - 3 (of 50)
PEAK_GATE_MIB = 3584  # uwp-constraints §14b


def _esg(cm):
    sys.path.insert(0, str(Path(cm) / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "esg", Path(cm) / "scripts/eval-standard-generative.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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


def items(cm, out):
    """The first N_ITEMS frozen GSM8K items with their prompts: one JSON per line."""
    m = _esg(cm)
    spec = m.load_spec()
    rows = m.load_items(spec, "gsm8k", m.DEFAULT_CACHE)[:N_ITEMS]
    with open(out, "w", encoding="utf-8") as f:
        for it in rows:
            f.write(json.dumps({"key": it["_key"], "prompt": m.prompt_for("gsm8k", it),
                                "answer": it["answer"]}, ensure_ascii=False) + "\n")
    print(len(rows))


def body(model, prompt, budget, max_tokens):
    b = {"model": model, "messages": [{"role": "user", "content": prompt}],
         "chat_template_kwargs": {"enable_thinking": True},
         "max_tokens": int(max_tokens),
         "temperature": 0, "seed": 42, "stream": True,
         "stream_options": {"include_usage": True}}
    if int(budget) >= 0:  # no-budget run: the field is omitted, as the GUI default (-1) does
        b["reasoning_budget_tokens"] = int(budget)
    return b


def request(api, model, prompt, budget, max_tokens, stem):
    """One streamed chat completion. Writes <stem>.request.json, <stem>.sse and
    <stem>.result.json; prints the result JSON."""
    b = body(model, prompt, budget, max_tokens)
    Path(stem + ".request.json").write_text(json.dumps(b, ensure_ascii=False, indent=1))
    req = urllib.request.Request(api.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(b).encode(),
                                 headers={"Content-Type": "application/json"})
    res = {"model": model, "status": 0, "t0": time.time()}
    content, reasoning, usage, finish = [], [], None, None
    t_first = t_last = None
    raw = open(stem + ".sse", "w", encoding="utf-8")
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            res["status"] = resp.status
            for line in resp:
                text = line.decode("utf-8", "replace")
                raw.write(text)
                if not text.startswith("data: ") or text.strip() == "data: [DONE]":
                    continue
                try:
                    ev = json.loads(text[6:])
                except ValueError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content"):
                        now = time.time()
                        t_first = t_first or now
                        t_last = now
                    content.append(d.get("content") or "")
                    reasoning.append(d.get("reasoning_content") or "")
                    finish = ch.get("finish_reason") or finish
                if "error" in ev:
                    res["error"] = ev["error"]
    except urllib.error.HTTPError as e:
        res["status"] = e.code
        raw.write(e.read().decode("utf-8", "replace"))
    except OSError as e:
        res["error"] = f"transport: {e}"
    finally:
        raw.close()
    t_end = time.time()
    res.update({"t_end": t_end, "t_first": t_first, "t_last": t_last,
                "time_to_answer_s": round((t_last or t_end) - res["t0"], 3),
                "ttft_s": round(t_first - res["t0"], 3) if t_first else None,
                "finish_reason": finish, "usage": usage,
                "content": "".join(content), "reasoning_chars": len("".join(reasoning))})
    toks = (usage or {}).get("completion_tokens") or 0
    if t_first and t_last and t_last > t_first and toks > 1:
        res["decode_tok_s"] = round((toks - 1) / (t_last - t_first), 2)
    Path(stem + ".result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res.get(k) for k in ("status", "time_to_answer_s", "decode_tok_s",
                                              "finish_reason")}))


def score(cm, items_file, result, answer_key):
    """Adds pass/extracted to a result file in place (the eval script's GSM8K scorer)."""
    m = _esg(cm)
    r = json.loads(Path(result).read_text())
    item = next(json.loads(l) for l in open(items_file, encoding="utf-8")
                if json.loads(l)["key"] == int(answer_key))
    content = r.get("content") or ""
    # Reasoning that reached content (no splitter) must not be scored.
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    r.update(m.score_gsm8k({"answer": item["answer"]}, content))
    r["key"] = item["key"]
    Path(result).write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print("pass" if r["pass"] else "fail")


def probe_ok(result):
    """Thinking was enabled: reasoning came back, the request was 200."""
    r = json.loads(Path(result).read_text())
    sys.exit(0 if r.get("status") == 200 and r.get("reasoning_chars", 0) > 0 else 1)


def models_has(path, model, *caps):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    for m in doc.get("data", []):
        if m.get("id") == model:
            c = m.get("capabilities", {})
            sys.exit(0 if all(c.get(k) for k in caps) else 1)
    sys.exit(1)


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


def peak(samples, windows_file, model):
    """Max WorkingSet sampled inside this model's timed request windows."""
    wins = [tuple(map(float, l.split()[1:3])) for l in open(windows_file)
            if l.split()[0] == model]
    mx = 0
    for l in open(samples):
        t, ws, _ = l.split("\t")
        if any(a <= float(t) <= b for a, b in wins):
            mx = max(mx, int(ws))
    print(mx)


def decide(resdir, peaks_json):
    """The preregistered rule over every timed result in <resdir>."""
    rows = [json.loads(p.read_text()) for p in sorted(Path(resdir).glob("*.result.json"))]
    peaks = json.loads(peaks_json)
    per = {}
    for model in (QWEN3_ID, LFM3_ID):
        rs = [r for r in rows if r["model"] == model]
        tta = [r["time_to_answer_s"] for r in rs]
        tps = [r["decode_tok_s"] for r in rs if r.get("decode_tok_s")]
        per[model] = {
            "n": len(rs), "passed": sum(bool(r.get("pass")) for r in rs),
            "length": sum(r.get("finish_reason") == "length" for r in rs),
            "errors": sum(r.get("status") != 200 or "error" in r for r in rs),
            "median_tta_s": round(statistics.median(tta), 2) if tta else None,
            "p90_tta_s": round(sorted(tta)[int(0.9 * (len(tta) - 1))], 2) if tta else None,
            "median_decode_tok_s": round(statistics.median(tps), 2) if tps else None,
            "median_completion_tokens": statistics.median(
                [(r.get("usage") or {}).get("completion_tokens", 0) for r in rs]) if rs else None,
            "peak_ws_mib": int(peaks.get(model, 0)),
        }
    q, l = per[QWEN3_ID], per[LFM3_ID]
    complete = q["n"] == N_ITEMS and l["n"] == N_ITEMS and q["errors"] == 0 and l["errors"] == 0
    speed = bool(q["median_tta_s"] and l["median_tta_s"] is not None
                 and l["median_tta_s"] <= (1 - SPEED_GAIN) * q["median_tta_s"])
    acc = l["passed"] >= q["passed"] - ACC_MARGIN
    mem = 0 < l["peak_ws_mib"] <= PEAK_GATE_MIB
    out = {"per_model": per,
           "rules": {"complete_no_errors": complete,
                     "speed_lfm3_median_tta_at_least_15pct_lower": speed,
                     "accuracy_lfm3_ge_qwen3_minus_3": acc,
                     "lfm3_peak_ws_le_3584": mem},
           "speed_ratio": round(l["median_tta_s"] / q["median_tta_s"], 3)
           if q["median_tta_s"] and l["median_tta_s"] else None,
           "decision": ("ENTER" if complete and speed and acc and mem else
                        "INVALID" if not complete else "DO NOT ENTER")}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    globals()[cmd.replace("-", "_")](*args)
