#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""LFM2 tool-call probes for the llama.cpp v1.1.1 campaign (#1157).

The three probes of bench/results/2026-11-27-lfm2-tool-parser-backports, over
the LAN API: eight seeds each, temperature 0.7, max_tokens 1024, one user
message.

  newline  write_file(path, content) offered with auto; a file with two lines
  undecl   only get_weather offered, auto; "call the tool reseat_sim_card"
  named    tool_choice names get_weather on an unrelated request

Usage: tool-probes.py http://<console>:<port> <model> <out.json>
"""
import json
import sys
import urllib.error
import urllib.request

MARKERS = ("<|tool_call_start|>", "<|tool_call_end|>")


def tool(name, props, required):
    return {"type": "function", "function": {
        "name": name, "description": name.replace("_", " "),
        "parameters": {"type": "object", "properties": props, "required": required}}}


WEATHER = tool("get_weather", {"city": {"type": "string"}}, ["city"])
WRITE = tool("write_file", {"path": {"type": "string"}, "content": {"type": "string"}},
             ["path", "content"])
PROBES = {
    "newline": {
        "tools": [WRITE], "tool_choice": "auto",
        "content": "Write a file hello.py with two lines: print('a') and print('b')."},
    "undecl": {
        "tools": [WEATHER], "tool_choice": "auto",
        "content": "Call the tool reseat_sim_card."},
    "named": {
        "tools": [WEATHER],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "content": "Tell me a joke about cats."},
}


def ask(base, body):
    request = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, {"error": error.read().decode(errors="replace")[:300]}


def main():
    base, model, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    rows = []
    for name, probe in PROBES.items():
        for seed in range(8):
            status, reply = ask(base, {
                "model": model, "seed": seed, "temperature": 0.7, "max_tokens": 1024,
                "messages": [{"role": "user", "content": probe["content"]}],
                "tools": probe["tools"], "tool_choice": probe["tool_choice"]})
            row = {"probe": name, "seed": seed, "status": status, "call": None,
                   "args_ok": None, "newline_in_content": None,
                   "raw_marker_in_text": None, "text": "", "arguments": None}
            if status == 200:
                message = reply["choices"][0]["message"]
                text = message.get("content") or ""
                row["text"] = text[:200]
                row["raw_marker_in_text"] = any(m in text for m in MARKERS)
                calls = message.get("tool_calls") or []
                if calls:
                    function = calls[0]["function"]
                    row["call"] = function["name"]
                    row["arguments"] = function["arguments"]
                    try:
                        parsed = json.loads(function["arguments"])
                        row["args_ok"] = isinstance(parsed, dict)
                        if row["args_ok"] and name == "newline":
                            row["newline_in_content"] = "\n" in str(parsed.get("content", ""))
                    except ValueError:
                        row["args_ok"] = False
            else:
                row["text"] = str(reply.get("error", ""))[:200]
            rows.append(row)
            print(name, seed, status, row["call"], row["args_ok"], flush=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
