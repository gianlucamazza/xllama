#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""lfm25-1.2b-instruct n_ctx probe: /v1/models, then a 3-turn conversation over 2048 tokens.

Usage: probe.py <base-url> <out.json>. Criteria: criteria.md (written first)."""

import json
import sys
import time
import urllib.request

BASE, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
MODEL = "lfm25-1.2b-instruct"
CODE = "GIRASOLE-42"


def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict, float]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    t = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read()), time.monotonic() - t
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:500]}, time.monotonic() - t


paragraph = (
    "Il rapporto trimestrale descrive l'andamento delle vendite nelle diverse regioni, "
    "le spese di logistica, i ritardi dei fornitori e le iniziative di marketing avviate. "
    "Il gruppo di lavoro ha raccolto i dati da tre stabilimenti e da due magazzini esterni. "
)
doc = f"Codice del progetto: {CODE}. Ricordalo.\n\n" + "\n".join(
    f"Sezione {i}. " + paragraph for i in range(1, 37)
)
turns = [
    f"Ecco un documento:\n\n{doc}\n\nRiassumilo in tre frasi.",
    "Quali sono i temi principali? Rispondi in una frase.",
    "Qual era il codice del progetto scritto all'inizio del documento? Rispondi solo con il codice.",
]

record: dict = {"base": "<console>", "model": MODEL, "turns": []}
status, models, _ = call("GET", "/v1/models")
entry = next((m for m in models.get("data", []) if m.get("id") == MODEL), {})
record["models_status"], record["models_entry"] = status, entry
print("v1/models", status, "n_ctx", entry.get("n_ctx"))

messages: list[dict] = []
for i, text in enumerate(turns, 1):
    messages.append({"role": "user", "content": text})
    body = {"model": MODEL, "messages": messages, "max_tokens": 256, "stream": False}
    status, resp, secs = call("POST", "/v1/chat/completions", body)
    choice = (resp.get("choices") or [{}])[0]
    reply = (choice.get("message") or {}).get("content") or ""
    usage = resp.get("usage", {})
    row = {
        "turn": i,
        "status": status,
        "seconds": round(secs, 2),
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
        "reply": reply,
        "error": resp.get("error"),
    }
    record["turns"].append(row)
    print(f"turn {i}: HTTP {status} {secs:.1f}s finish={row['finish_reason']} usage={usage}")
    print("   reply:", reply[:200].replace("\n", " "))
    if status != 200:
        break
    messages.append({"role": "assistant", "content": reply})

last = record["turns"][-1]
record["code_in_turn3"] = len(record["turns"]) == 3 and CODE in last["reply"]
json.dump(record, open(OUT, "w"), indent=2, ensure_ascii=False)
print("code in turn 3:", record["code_in_turn3"])
