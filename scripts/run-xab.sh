#!/usr/bin/env bash
# run-xab.sh — Xbox AI Benchmark orchestration over the existing console harnesses.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/run-xab.sh --models lfm25-350m,lfm25-1.2b-instruct --include text,kv,h9 --out bench/results/xab-2026-08-26
#   ./scripts/run-xab.sh --dry-run
#
# Not the release headline protocol. XAB text runs use --threads 6 with the
# model's EOG-terminated decode, the engine default context and the CPU
# backend, and no idle gate. Release headline rows (bench/README.md) come only
# from scripts/bench-headline-remeasure.sh; do not point a headline selector
# in bench/benchmark-summary.json at an XAB CSV.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROFILE="series-s-devmode"
HARDWARE="${XLLAMA_BENCH_HARDWARE:-}"
MODELS="lfm25-230m,lfm25-350m,lfm25-1.2b-instruct"
INCLUDE="text"
OUT="${REPO_ROOT}/bench/results/xab-$(date -u +%F)"
RUNS=4
PROMPT="${REPO_ROOT}/bench/prompts/standard-512.txt"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
	case "$1" in
	--hardware) HARDWARE="${2:?--hardware requires a value}"; shift 2 ;;
	--profile) PROFILE="${2:?--profile requires a value}"; shift 2 ;;
	--models) MODELS="${2:?--models requires a comma-separated value}"; shift 2 ;;
	--include) INCLUDE="${2:?--include requires a comma-separated value}"; shift 2 ;;
	--out) OUT="$2"; shift 2 ;;
	--runs) RUNS="$2"; shift 2 ;;
	--prompt) PROMPT="$2"; shift 2 ;;
	--dry-run) DRY_RUN=1; shift ;;
	-h|--help) sed -n '2,15p' "$0"; exit 0 ;;
	*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done

case "$PROFILE" in
series-s-devmode) PROFILE_HARDWARE="xbox-series-s" ;;
series-x-devmode) PROFILE_HARDWARE="xbox-series-x" ;;
*) echo "unsupported profile: $PROFILE" >&2; exit 2 ;;
esac
HARDWARE="${HARDWARE:-$PROFILE_HARDWARE}"
[[ "$HARDWARE" == "$PROFILE_HARDWARE" ]] || { echo "hardware does not match profile" >&2; exit 2; }
if [[ "$PROFILE" == "series-x-devmode" && "$INCLUDE" != "text" ]]; then
	echo "Series X profile currently supports text only; other workload identity paths are not validated" >&2
	exit 2
fi
[[ -f "$PROMPT" ]] || { echo "prompt not found: $PROMPT" >&2; exit 1; }
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || { echo "--runs must be positive" >&2; exit 2; }
IFS=',' read -r -a WORKLOAD_LIST <<<"$INCLUDE"
for workload in "${WORKLOAD_LIST[@]}"; do
	case "$workload" in text|kv|diffusion|h9) ;; *) echo "unsupported workload: $workload" >&2; exit 2 ;; esac
done

mkdir -p "$OUT"
IFS=',' read -r -a MODEL_LIST <<<"$MODELS"
for model in "${MODEL_LIST[@]}"; do
	[[ -n "$model" && "$model" =~ ^[a-zA-Z0-9._-]+$ ]] || { echo "invalid model id: $model" >&2; exit 2; }
done

run_text() {
	local model="$1"
	local result="${OUT}/${model}.csv"
	local cmd=("${SCRIPT_DIR}/bench-xbox-ort.sh" "$model" --hardware "$HARDWARE" --runs "$RUNS" --threads 6
		--prompt "$PROMPT" --out "$result")
	printf 'XAB %s\n' "${cmd[*]}"
	if ((DRY_RUN == 0)); then
		"${cmd[@]}"
		python3 "${SCRIPT_DIR}/validate-benchmark.py" "$result"
	fi
}

run_kv() {
	local model="$1"
	local result="${OUT}/${model}-kv.csv"
	local cmd=("${SCRIPT_DIR}/bench-xbox-kv.sh" "$model" --hardware "$HARDWARE" --prompt "$PROMPT" --runs "$RUNS" --out "$result")
	printf 'XAB %s\n' "${cmd[*]}"
	if ((DRY_RUN == 0)); then "${cmd[@]}"; fi
}

if [[ ",$INCLUDE," == *,text,* || ",$INCLUDE," == *,kv,* ]]; then
	if ((DRY_RUN == 0)); then
		: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"
		: "${XBOX_USER:?source ~/.config/xllama/xbox-env}"
		: "${XBOX_PASS:?source ~/.config/xllama/xbox-env}"
	fi
fi
for model in "${MODEL_LIST[@]}"; do
	[[ ",$INCLUDE," == *,text,* ]] && run_text "$model"
	[[ ",$INCLUDE," == *,kv,* ]] && run_kv "$model"
done

if [[ ",$INCLUDE," == *,h9,* ]]; then
	cmd=("${SCRIPT_DIR}/eval-xbox-models.sh" --models "$MODELS" --out "${OUT}/h9.jsonl")
	printf 'XAB %s\n' "${cmd[*]}"
	if ((DRY_RUN == 0)); then "${cmd[@]}"; fi
fi
if [[ ",$INCLUDE," == *,diffusion,* ]]; then
	log="${OUT}/diffusion.log"
	cmd=("${SCRIPT_DIR}/validate-console.sh" taesd)
	printf 'XAB %s > %s\n' "${cmd[*]}" "$log"
	if ((DRY_RUN == 0)); then "${cmd[@]}" >"$log" 2>&1; fi
fi

python3 - "$OUT" "$PROFILE" "$PROMPT" "$RUNS" "$INCLUDE" "$HARDWARE" "${MODEL_LIST[@]}" <<'PY'
import json
import sys
from pathlib import Path

out, profile, prompt, runs, include, hardware, *models = sys.argv[1:]
payload = {
    "schema_version": 1,
    "profile": profile,
    "hardware": hardware,
    "hardware_identity_source": "operator-declared",
    "hardware_observed": False,
    "workloads": include.split(","),
    "models": models,
    "prompt": str(Path(prompt).as_posix()),
    "runs_requested": int(runs),
    "raw_results": "one CSV per model",
    "sidecars": "required before publishing a headline claim",
}
Path(out, "manifest.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
PY
echo "Wrote XAB manifest: ${OUT}/manifest.json"
