#!/usr/bin/env bash
# Start llama-server with --rerank on one GGUF, run run-server.py against it,
# record VmHWM, stop the server.
# usage: LLAMA_BIN=<dir with llama-server> REF_PY=<python> serve-run.sh <gguf> <tag> <port>
# REPS=1 SKIP_TP=1 run the fixture once and skip the throughput sweep.
set -u
cd "$(dirname "$0")" || exit 1
B=${LLAMA_BIN:?set LLAMA_BIN}
LD_LIBRARY_PATH=$B nice -n 15 "$B/llama-server" -m "$1" --rerank -t 4 -tb 4 -c 8192 -b 8192 -ub 512 -np 1 \
    --host 127.0.0.1 --port "$3" >"server-$2.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null; wait $SPID 2>/dev/null' EXIT
for _ in $(seq 120); do curl -sf "http://127.0.0.1:$3/health" >/dev/null && break; sleep 1; done
grep VmHWM "/proc/$SPID/status" >"rss-$2-load.txt"
"${REF_PY:-python3}" -I run-server.py "$3" fixture.json "server-$2.json" "$SPID"
grep -E 'VmHWM|VmRSS' "/proc/$SPID/status" >"rss-$2.txt"
cat "rss-$2-load.txt" "rss-$2.txt"
