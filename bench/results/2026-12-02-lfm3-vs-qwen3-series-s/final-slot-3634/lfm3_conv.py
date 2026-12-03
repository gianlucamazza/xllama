#!/usr/bin/env python3
"""#1124 n_ctx probe helpers for lfm3-final.sh (stdlib only).

conv <api> <items.jsonl> <outdir> <tag>
    The preregistered 3-turn conversation (GSM8K item 13, then two fixed
    follow-ups), max_tokens 1792, no budget, temperature 0, seed 42, history
    kept with the assistant turns' content only. Writes every request and
    response to <outdir>/<tag>-tN.{request,response}.json and prints one JSON
    summary line.
long <api> <items.jsonl> <outfile-stem>
    Item 93 at max_tokens 1792, no budget. Prints one JSON summary line.
judge <conv-summary-json>
    Bars 2 and 3 of the preregistration over a conversation summary: exit 0/1.
peak <samples.tsv> <t0> <t1>
    Max WorkingSet MiB sampled in [t0, t1].
sample <family>
    One /api/resourcemanager/processes body on stdin -> 'epoch ws_mb pws_mb'.
"""
import json
import sys
import time
import urllib.error
import urllib.request

MODEL = "lfm3-1.7b"
MAX_TOKENS = 1792
FOLLOW_UPS = [
    'Check your answer by working backwards. End with a line of the form "Answer: <number>".',
    "In one sentence, which step was the hardest?",
]


def _item(items, key):
    with open(items, encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["key"] == key:
                return it
    raise SystemExit(f"item {key} not in {items}")


def _post(api, body, stem):
    with open(stem + ".request.json", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
    req = urllib.request.Request(api.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    status, text = 0, ""
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            status, text = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode("utf-8", "replace")
    except OSError as e:
        text = f"transport: {e}"
    t1 = time.time()
    with open(stem + ".response.json", "w", encoding="utf-8") as f:
        f.write(text)
    out = {"status": status, "t0": round(t0, 3), "t1": round(t1, 3), "seconds": round(t1 - t0, 1)}
    try:
        r = json.loads(text)
        u = r.get("usage") or {}
        out.update({"finish": r["choices"][0].get("finish_reason"),
                    "content": r["choices"][0]["message"].get("content") or "",
                    "prompt_tokens": u.get("prompt_tokens"),
                    "completion_tokens": u.get("completion_tokens"),
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens", 0)})
    except (ValueError, KeyError, IndexError, TypeError):
        out["error"] = text[:200]
    return out


def _body(messages):
    return {"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
            "temperature": 0, "seed": 42, "stream": False}


def conv(api, items, outdir, tag):
    messages = [{"role": "user", "content": _item(items, 13)["prompt"]}]
    turns = []
    for n in range(3):
        r = _post(api, _body(messages), f"{outdir}/{tag}-t{n + 1}")
        turns.append({k: v for k, v in r.items() if k != "content"})
        messages.append({"role": "assistant", "content": r.get("content", "")})
        if n < 2:
            messages.append({"role": "user", "content": FOLLOW_UPS[n]})
    print(json.dumps({"tag": tag, "turns": turns}))


def long(api, items, stem):
    r = _post(api, _body([{"role": "user", "content": _item(items, 93)["prompt"]}]), stem)
    print(json.dumps({k: v for k, v in r.items() if k != "content"}))


def judge(summary):
    s = json.loads(summary)
    t = s["turns"]
    ok = all(x.get("status") == 200 and x.get("finish") in ("stop", "length") for x in t)
    pt = [x.get("prompt_tokens") or 0 for x in t]
    grows = pt[0] < pt[1] < pt[2]
    answers = sum((x.get("completion_tokens") or 0) - (x.get("reasoning_tokens") or 0)
                  for x in t[:2])
    kept = pt[2] >= pt[0] + 0.9 * answers
    print(json.dumps({"all_200_stop_or_length": ok, "prompt_tokens": pt,
                      "prompt_tokens_grow": grows, "answers_tokens": answers,
                      "history_kept": kept}))
    sys.exit(0 if ok and grows and kept else 1)


def peak(samples, t0, t1):
    mx = 0
    t0, t1 = float(t0), float(t1)
    with open(samples) as f:
        for line in f:
            t, ws, _ = line.split("\t")
            if t0 <= float(t) <= t1:
                mx = max(mx, int(ws))
    print(mx)


def sample(family):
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


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
