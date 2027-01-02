#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Catalogue smoke for the llama.cpp v1.1.1 campaign (#1157): every installed
# catalogue GGUF chat model loads and answers one greedy request over the LAN
# API. Needs the endpoint up (validate-api.sh spike leaves it so).
# Usage: catalogue-smoke.sh <out.tsv>
set -euo pipefail
out="$1"
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"
port="${API_PORT:-11434}"
base="http://${XBOX_IP}:${port}"
models=$(curl -s --max-time 30 "${base}/api/catalog" | python3 -c '
import json, sys
for e in json.load(sys.stdin)["data"]:
    if e.get("installed") and e.get("kind") == "gguf" and e.get("role") not in ("embedding", "transcription"):
        print(e["id"])')
printf 'model\thttp\tseconds\tfinish_reason\tcontent\n' >"$out"
fail=0
for m in $models; do
	body=$(printf '{"model":"%s","messages":[{"role":"user","content":"What is the capital of Italy? Answer in one word."}],"max_tokens":16,"temperature":0}' "$m")
	start=$SECONDS
	resp=$(curl -s --max-time 600 -w '\n%{http_code}' -H 'Content-Type: application/json' -d "$body" "${base}/v1/chat/completions")
	code="${resp##*$'\n'}"
	json="${resp%$'\n'*}"
	row=$(python3 -c '
import json, sys
try:
    c = json.loads(sys.argv[1])["choices"][0]
    text = (c["message"].get("content") or c["message"].get("reasoning_content") or "").replace("\t", " ").replace("\n", " ")
    print(c.get("finish_reason", ""), text[:80], sep="\t")
except Exception:
    print("", "", sep="\t")' "$json")
	printf '%s\t%s\t%s\t%s\n' "$m" "$code" "$((SECONDS - start))" "$row" >>"$out"
	text="${row#*$'\t'}"
	if [[ "$code" != 200 || -z "${text// /}" ]]; then
		echo "FAIL ${m}: HTTP ${code}" >&2
		fail=1
	fi
done
cat "$out"
exit "$fail"
