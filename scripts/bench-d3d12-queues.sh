#!/usr/bin/env bash
# bench-d3d12-queues.sh — D3D12 queue probe on the console
# (docs/gguf-gpu-decode.md, #941). For each sequence of the table in
# include/xllama/d3d12_queue_probe.h it uploads d3d12queues.flag, lets the
# headless process create and release command queues on its own device in that
# order, and keeps d3d12queues-result.json with the launch's log lines. One
# launch per sequence: a removed device stays removed for its process.
# verify-d3d12-queues.py then checks the six receipts, classifies them (H1_type,
# H2_count, H3_order, H4_memory_or_other, copy_available, inconclusive) and
# writes the statement beside them.
#
# The flag is two lines: the hardware declaration (as in d3d12fault.flag, empty
# without --hardware), then the sequence name.
#
# The probe needs no knob and no model, and this script writes nothing to
# LocalState but the flag. The receipts record app_memory_limit_mb, so the
# designation (App or Game) of a run is on record; switch it on the console
# and use another --out directory for the other one.
#
# Artifacts in the --out directory, never replaced without --force:
#   d3d12-queues-<sequence>.json, d3d12-queues-<sequence>.log,
#   d3d12-queues-classification.json
#
# XLLAMA_BENCH_HARDWARE stands in for --hardware. XLLAMA_EXPECTED_PFN binds
# live collection to the verified installed package.
# Prerequisites: CI MSVC Developer Mode package (unified or llamacpp) installed
# on the console.
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-d3d12-queues.sh [--hardware xbox-series-s|xbox-series-x]
#       [--out DIR] [--force] [--timeout SECONDS]
# --timeout bounds the wait for one sequence's completion marker (default 180).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT="${REPO_ROOT}/bench/results/d3d12-queues"
hardware_arg=""
TIMEOUT_S=180
FORCE=0
while [[ $# -gt 0 ]]; do
	case "$1" in
	--hardware)
		hardware_arg="${2:?--hardware requires xbox-series-s or xbox-series-x}"
		shift 2
		;;
	--out)
		OUT="${2:?--out requires a directory}"
		shift 2
		;;
	--force)
		FORCE=1
		shift
		;;
	--timeout)
		TIMEOUT_S="${2:?--timeout requires seconds}"
		shift 2
		;;
	-h | --help)
		sed -n '2,/^set -/ { /^set -/!p; }' "$0"
		exit 0
		;;
	*)
		echo "unknown: $1" >&2
		exit 2
		;;
	esac
done
[[ "$TIMEOUT_S" =~ ^[1-9][0-9]*$ ]] || {
	echo "--timeout takes a positive number of seconds" >&2
	exit 2
}
expected_pfn="${XLLAMA_EXPECTED_PFN:-}"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"
expected_pfn="${expected_pfn:-${XLLAMA_EXPECTED_PFN:-}}"
HARDWARE="${hardware_arg:-${XLLAMA_BENCH_HARDWARE:-}}"
case "$HARDWARE" in
"" | xbox-series-s | xbox-series-x) ;;
*) echo 'use --hardware xbox-series-s|xbox-series-x (or XLLAMA_BENCH_HARDWARE)' >&2; exit 2 ;;
esac
# The sequence names have one home, the header's table.
mapfile -t sequences < <(python3 "${SCRIPT_DIR}/verify-d3d12-queues.py" --list-sequences)
((${#sequences[@]} > 0)) || {
	echo "no sequence in include/xllama/d3d12_queue_probe.h" >&2
	exit 1
}
run_files=(d3d12queues.flag d3d12queues-result.json d3d12queues-result.json.done)
recorded=("$OUT/d3d12-queues-classification.json")
for sequence in "${sequences[@]}"; do
	recorded+=("$OUT/d3d12-queues-${sequence}.json" "$OUT/d3d12-queues-${sequence}.log")
done
for out in "${recorded[@]}"; do
	if [[ -e "$out" && "$FORCE" != 1 ]]; then
		echo "refusing to overwrite recorded $out. Pass --force to override." >&2
		exit 2
	fi
done

: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"
PFN=$("${SCRIPT_DIR}/deploy.sh" pfn 2>/dev/null || true)
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-app-state.sh"
[[ -z "$PFN" ]] || console_app_state_capture "${SCRIPT_DIR}/deploy.sh" "$PFN"
[[ -n "$PFN" ]] || {
	echo "xllama not installed on console" >&2
	exit 1
}
check_expected_package() {
	if [[ "$1" != "$expected_pfn" ]]; then
		echo "installed package $1 differs from expected $expected_pfn" >&2
		return 1
	fi
}
if [[ -n "$expected_pfn" ]]; then
	check_expected_package "$PFN"
fi
TMP=$(mktemp -d)
flag_pending=0
cleanup() {
	if ((flag_pending)); then
		"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" d3d12queues.flag >/dev/null 2>&1 || true
	fi
	rm -rf "$TMP"
}
trap 'console_app_state_finish "$?" cleanup' EXIT
mkdir -p "$OUT"

# One launch: $1 is the sequence name.
run_sequence() {
	local sequence="$1" name done_fetched deadline current_pfn
	local work="$TMP/$sequence"
	local receipt_out="$OUT/d3d12-queues-${sequence}.json"
	local log_out="$OUT/d3d12-queues-${sequence}.log"
	mkdir "$work"
	echo "== ${sequence} =="

	# The producer can write its completion marker even if writing the receipt
	# failed, and the previous sequence left all three files. Require a
	# successful listing with none of them before launch.
	"${SCRIPT_DIR}/deploy.sh" stop-app "$PFN"
	for name in "${run_files[@]}"; do
		"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" "$name" >/dev/null 2>&1 || true
	done
	"${SCRIPT_DIR}/deploy.sh" list-localstate "$PFN" | python3 -c '
import json, sys
items = json.load(sys.stdin)["Items"]
if not isinstance(items, list):
    sys.exit("invalid LocalState listing")
names = {i["Name"].lower() for i in items}
if set(sys.argv[1:]) & names:
    sys.exit("stale queue probe flag, receipt or completion marker")
print(int("xllama.log" in names))
' "${run_files[@]}" >"$work/log-present"

	printf '%s\n%s\n' "$HARDWARE" "$sequence" >"$work/d3d12queues.flag"
	flag_pending=1
	"${SCRIPT_DIR}/deploy.sh" upload-file "$work/d3d12queues.flag" "$PFN" "" "d3d12queues.flag"
	: >"$work/before.log"
	if [[ $(cat "$work/log-present") == 1 ]]; then
		"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" xllama.log "$work/before.log"
	fi
	sleep 1
	"${SCRIPT_DIR}/deploy.sh" start-app "$PFN"
	echo "Waiting for d3d12queues-result.json.done (timeout ${TIMEOUT_S}s) ..."
	done_fetched=0
	deadline=$((SECONDS + TIMEOUT_S))
	while ((SECONDS < deadline)); do
		# A fetch has no time limit of its own; bound it by what is left, so a
		# console that stops answering cannot run past the deadline.
		if timeout "$((deadline - SECONDS))" "${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" \
			"d3d12queues-result.json.done" "$work/done" 2>/dev/null; then
			done_fetched=1
			break
		fi
		sleep 3
	done
	if ! ((done_fetched)); then
		echo "timeout waiting for d3d12queues-result.json.done (sequence ${sequence})" >&2
		timeout 60 "${SCRIPT_DIR}/deploy.sh" get-log 2>&1 | tail -40 || true
		# The headless process has not exited: without this it keeps running.
		timeout 60 "${SCRIPT_DIR}/deploy.sh" stop-app "$PFN" >/dev/null 2>&1 ||
			echo "could not stop the app after the timeout; stop it by hand" >&2
		exit 1
	fi
	flag_pending=0
	"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "d3d12queues-result.json" "$work/r.json"
	"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" xllama.log "$work/full.log"
	python3 "${SCRIPT_DIR}/console_run_log.py" "$work/before.log" "$work/full.log" \
		"$work/after.log" d3d12queues
	if [[ -n "$expected_pfn" ]]; then
		current_pfn=$("${SCRIPT_DIR}/deploy.sh" pfn)
		check_expected_package "$current_pfn"
	fi
	# Without --force an artifact that appeared during the run is not replaced.
	if [[ "$FORCE" != 1 ]]; then
		set -o noclobber
	fi
	tr -d '\r' <"$work/r.json" >"$receipt_out"
	echo "Wrote $receipt_out"
	cat "$receipt_out"
	tr -d '\r' <"$work/after.log" >"$log_out"
	echo "Wrote $log_out"
	set +o noclobber
}

for sequence in "${sequences[@]}"; do
	run_sequence "$sequence"
done

verify_args=(--write-classification)
if [[ "$FORCE" == 1 ]]; then
	verify_args+=(--force)
fi
if [[ -n "$HARDWARE" ]]; then
	verify_args+=(--hardware "$HARDWARE")
fi
python3 "${SCRIPT_DIR}/verify-d3d12-queues.py" "$OUT" "${verify_args[@]}"
