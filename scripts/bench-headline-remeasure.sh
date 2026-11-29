#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# bench-headline-remeasure.sh — re-measure the release headline rows on the
# installed release package (bench/README.md, "Release headline remeasure").
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   export XLLAMA_EXPECTED_PFN=<installed release package full name>
#   ./scripts/bench-headline-remeasure.sh --hardware xbox-series-s <out-dir>
#   ./scripts/bench-headline-remeasure.sh --hardware xbox-series-s --dry-run <out-dir>
#
# The rows and every setting come from bench/benchmark-summary.json: the rows
# with a `protocol` block, plus the shared `headline_protocol` (threads, runs,
# max_length, ignore_eog, idle gate). scripts/headline_remeasure.py builds each
# scripts/bench-xbox-ort.sh invocation; this script adds no flag of its own.
#
# Per row: stop the app, wait settle_s, run the Device Portal idle gate
# (consecutive systemperf samples with CpuLoad and every GPU engine at or
# under the thresholds), then bench the row. Writes:
#   <out-dir>/<row>.csv               bench-xbox-ort.sh rows (run 1 is warmup)
#   <out-dir>/logs/<row>.log          harness output
#   <out-dir>/logs/<row>-idle-gate.txt  every gate sample and the verdict
#   <out-dir>/logs/protocol.txt       package, hardware, repo HEAD, invocations
# A row whose gate or bench fails is reported and the campaign exits non-zero.
# <out-dir> must not exist: a remeasure never appends to earlier evidence.
#
# --dry-run checks the arguments and prints the invocations; it does not
# contact the console.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HELPER=(python3 "${SCRIPT_DIR}/headline_remeasure.py")
HARDWARE=""
OUT=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
	case "$1" in
	--hardware)
		HARDWARE="${2:?--hardware requires a value}"
		shift 2
		;;
	--dry-run)
		DRY_RUN=1
		shift
		;;
	-h | --help)
		sed -n '4,29p' "$0"
		exit 0
		;;
	-*)
		echo "Error: unknown argument: $1" >&2
		exit 2
		;;
	*)
		[[ -z "$OUT" ]] || {
			echo "Error: one <out-dir> only" >&2
			exit 2
		}
		OUT="$1"
		shift
		;;
	esac
done

[[ -n "$OUT" ]] || {
	echo "Error: <out-dir> is required (e.g. bench/results/<date>-v<version>-remeasure)" >&2
	exit 2
}
[[ -n "$HARDWARE" ]] || {
	echo "Error: --hardware is required (an operator declaration, e.g. xbox-series-s)" >&2
	exit 2
}
[[ -n "${XLLAMA_EXPECTED_PFN:-}" ]] || {
	echo "Error: XLLAMA_EXPECTED_PFN must name the installed release package" >&2
	exit 2
}
if [[ -e "$OUT" ]]; then
	echo "Error: $OUT already exists; a remeasure writes a new directory" >&2
	exit 2
fi

PLAN_TEXT="$("${HELPER[@]}" plan --hardware "$HARDWARE" --out-dir "$OUT")"
# One tab-separated line per row: <name> then the bench-xbox-ort.sh argv. Held in
# an array so no child process can read the plan from stdin.
mapfile -t PLAN <<<"$PLAN_TEXT"
read -r GATE_CONSECUTIVE GATE_INTERVAL GATE_MAX_SAMPLES SETTLE_S < <("${HELPER[@]}" gate-config)
[[ -n "$SETTLE_S" ]] || exit 1

if ((DRY_RUN == 1)); then
	printf 'package: %s\nhardware: %s (operator-declared)\n' "$XLLAMA_EXPECTED_PFN" "$HARDWARE"
	printf 'idle gate: %s samples every %ss (max %s), settle %ss\n' \
		"$GATE_CONSECUTIVE" "$GATE_INTERVAL" "$GATE_MAX_SAMPLES" "$SETTLE_S"
	for line in "${PLAN[@]}"; do
		IFS=$'\t' read -r -a fields <<<"$line"
		printf 'HEADLINE %s scripts/bench-xbox-ort.sh %s\n' "${fields[0]}" "${fields[*]:1}"
	done
	exit 0
fi

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-curl-auth.sh"
wdp_setup_curl_auth -m 20
BASE_URL="https://${XBOX_IP}:11443"
export XLLAMA_EXPECTED_PFN

mkdir -p "${OUT}/logs"
{
	printf 'date_utc: %s\n' "$(date -u +%FT%TZ)"
	printf 'package: %s\n' "$XLLAMA_EXPECTED_PFN"
	printf 'hardware: %s (operator-declared)\n' "$HARDWARE"
	printf 'repo_head: %s\n' "$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
	printf 'idle_gate: consecutive=%s interval_s=%s max_samples=%s settle_s=%s\n' \
		"$GATE_CONSECUTIVE" "$GATE_INTERVAL" "$GATE_MAX_SAMPLES" "$SETTLE_S"
	for line in "${PLAN[@]}"; do
		IFS=$'\t' read -r -a fields <<<"$line"
		printf '%s: scripts/bench-xbox-ort.sh %s\n' "${fields[0]}" "${fields[*]:1}"
	done
} >"${OUT}/logs/protocol.txt"

# Appends every sample to $1 and returns 0 once GATE_CONSECUTIVE consecutive
# samples are idle; a failed read counts as busy.
idle_gate() {
	local log="$1" ok=0 i verdict
	for ((i = 1; i <= GATE_MAX_SAMPLES; i++)); do
		if verdict="$(curl "${CURL_AUTH[@]}" "${BASE_URL}/api/resourcemanager/systemperf" |
			"${HELPER[@]}" idle-sample 2>&1)"; then
			:
		else
			verdict="busy read-failed: ${verdict}"
		fi
		printf '%s %s\n' "$(date -u +%T)" "$verdict" >>"$log"
		if [[ "$verdict" == idle* ]]; then
			ok=$((ok + 1))
		else
			ok=0
		fi
		if ((ok >= GATE_CONSECUTIVE)); then
			echo "ok ${verdict#idle }" >>"$log"
			return 0
		fi
		sleep "$GATE_INTERVAL"
	done
	echo "FAIL no ${GATE_CONSECUTIVE} consecutive idle samples in ${GATE_MAX_SAMPLES}" >>"$log"
	return 1
}

FAILED=()
echo "start $(date -u +%T)Z ${XLLAMA_EXPECTED_PFN}"
for line in "${PLAN[@]}"; do
	IFS=$'\t' read -r -a fields <<<"$line"
	name="${fields[0]}"
	bench=("${fields[@]:1}")
	csv="${OUT}/${name}.csv"
	if ! "${SCRIPT_DIR}/deploy.sh" stop-app "$XLLAMA_EXPECTED_PFN" >"${OUT}/logs/${name}.log" 2>&1; then
		echo "${name}: stop-app FAIL (logs/${name}.log)"
		FAILED+=("$name")
		continue
	fi
	sleep "$SETTLE_S"
	if ! idle_gate "${OUT}/logs/${name}-idle-gate.txt"; then
		echo "${name}: idle gate FAIL (logs/${name}-idle-gate.txt)"
		FAILED+=("$name")
		continue
	fi
	if "${SCRIPT_DIR}/bench-xbox-ort.sh" "${bench[@]}" >>"${OUT}/logs/${name}.log" 2>&1 &&
		python3 "${SCRIPT_DIR}/validate-benchmark.py" "$csv" >>"${OUT}/logs/${name}.log" 2>&1; then
		echo "${name}: ok $(date -u +%T)Z"
	else
		echo "${name}: bench FAIL (logs/${name}.log)"
		FAILED+=("$name")
	fi
done

if ((${#FAILED[@]} > 0)); then
	echo "FAILED rows: ${FAILED[*]}" >&2
	exit 1
fi
echo "done $(date -u +%T)Z; write ${OUT}/README.md, then point the selectors at it (bench/README.md)"
