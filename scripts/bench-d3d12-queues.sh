#!/usr/bin/env bash
# bench-d3d12-queues.sh — D3D12 queue probe on the console
# (docs/gguf-gpu-decode.md, #941). For each sequence of a campaign's table in
# include/xllama/d3d12_queue_probe.h it uploads d3d12queues.flag, lets the
# headless process run that sequence's steps on its own device, and keeps
# d3d12queues-result.json with the launch's log lines. One launch per
# sequence: a removed device stays removed for its process.
# verify-d3d12-queues.py then checks the receipts, classifies them by the
# campaign's rule and writes the statement beside them.
#
# Campaigns (--campaign, default queues):
#   queues  the first experiment: queue creations and releases only
#           (H1_type, H2_count, H3_order, H4_memory_or_other, copy_available,
#           inconclusive)
#   state   the second: backend-like device state, one kind per launch, then
#           a COPY create (cause:<state>, any_state, combination,
#           not_in_listed_state, inconclusive)
#   init    the third: the d3d12 backend's own init through one stage per
#           launch, then a COPY create on the backend's device
#           (first_refusal_after:<stage>, never_refused, non_monotonic,
#           inconclusive)
#   capture the fourth: the backend's own init, then the old capability
#           capture's order on the backend's device (a COMPUTE queue created
#           and released, then a COPY create)
#           (reproduced:<sequences>, not_reproducible, inconclusive)
#   isolate the fifth: the whole selftest, then COMPUTE and DIRECT queues
#           created, kept or released before a COPY create, each sequence
#           --repeat times, round-robin (every sequence once, then again), read
#           by which sequences ever hang the device (no_hang, compute_release,
#           compute_queue, any_queue, unclassified, inconclusive)
#
# The flag is two lines: the hardware declaration (as in d3d12fault.flag, empty
# without --hardware), then the sequence name.
#
# The probe needs no knob and no model, and this script writes nothing to
# LocalState but the flag. The init, capture and isolate campaigns run the
# backend's init, which reads the d3d12 knob files: the verifier refuses a
# launch whose log shows one set, so remove them before those campaigns. The receipts record
# app_memory_limit_mb, so the designation (App or Game) of a run is on record;
# switch it on the console and use another --out directory for the other one.
#
# Artifacts in the --out directory, never replaced without --force:
#   d3d12-queues-<sequence>.json, d3d12-queues-<sequence>.log,
#   d3d12-queues-classification.json; for isolate, launch k of a sequence is
#   d3d12-queues-<sequence>-r<k>.json and .log
#
# XLLAMA_BENCH_HARDWARE stands in for --hardware. XLLAMA_EXPECTED_PFN binds
# live collection to the verified installed package.
# Prerequisites: CI MSVC Developer Mode package (unified or llamacpp) installed
# on the console.
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-d3d12-queues.sh [--campaign queues|state|init|capture|isolate]
#       [--hardware xbox-series-s|xbox-series-x] [--out DIR] [--force]
#       [--timeout SECONDS] [--repeat R]
# --out defaults to bench/results/d3d12-queues (queues),
# bench/results/d3d12-queue-state (state), bench/results/d3d12-queue-init
# (init), bench/results/d3d12-queue-capture (capture) or
# bench/results/d3d12-queue-isolate (isolate).
# --timeout bounds the wait for one sequence's completion marker (default 180;
# 600 for init, capture and isolate, which run the whole selftest, as
# bench-d3d12-selftest.sh allows it).
# --repeat, isolate only, launches each sequence R times (default
# kD3d12QueueIsolateRepeats, 3), round-robin so that drift and the after-effects
# of a hang spread across the sequences.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT=""
CAMPAIGN=queues
hardware_arg=""
TIMEOUT_S=""
REPEAT=""
FORCE=0
while [[ $# -gt 0 ]]; do
	case "$1" in
	--campaign)
		CAMPAIGN="${2:?--campaign requires queues, state, init, capture or isolate}"
		shift 2
		;;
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
	--repeat)
		REPEAT="${2:?--repeat requires a count}"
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
case "$CAMPAIGN" in
queues) OUT="${OUT:-${REPO_ROOT}/bench/results/d3d12-queues}" ;;
state) OUT="${OUT:-${REPO_ROOT}/bench/results/d3d12-queue-state}" ;;
init) OUT="${OUT:-${REPO_ROOT}/bench/results/d3d12-queue-init}" ;;
capture) OUT="${OUT:-${REPO_ROOT}/bench/results/d3d12-queue-capture}" ;;
isolate) OUT="${OUT:-${REPO_ROOT}/bench/results/d3d12-queue-isolate}" ;;
*)
	echo "--campaign takes queues, state, init, capture or isolate" >&2
	exit 2
	;;
esac
if [[ -z "$TIMEOUT_S" && ("$CAMPAIGN" == init || "$CAMPAIGN" == capture || "$CAMPAIGN" == isolate) ]]; then
	TIMEOUT_S=600
fi
TIMEOUT_S="${TIMEOUT_S:-180}"
if [[ "$CAMPAIGN" == isolate ]]; then
	REPEAT="${REPEAT:-$(sed -n 's/^inline constexpr std::size_t kD3d12QueueIsolateRepeats = \([0-9]*\);$/\1/p' \
		"${REPO_ROOT}/include/xllama/d3d12_queue_probe.h")}"
	[[ "$REPEAT" =~ ^[1-9][0-9]*$ ]] || {
		echo "--repeat takes a positive count" >&2
		exit 2
	}
elif [[ -n "$REPEAT" ]]; then
	echo "--repeat is for --campaign isolate only" >&2
	exit 2
fi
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
# The sequence names have one home, the header's tables.
mapfile -t sequences < <(python3 "${SCRIPT_DIR}/verify-d3d12-queues.py" --list-sequences \
	--campaign "$CAMPAIGN")
((${#sequences[@]} > 0)) || {
	echo "no sequence in include/xllama/d3d12_queue_probe.h" >&2
	exit 1
}
run_files=(d3d12queues.flag d3d12queues-result.json d3d12queues-result.json.done)
# Launch suffixes: one launch per sequence, or for isolate -r1 .. -rR, each a
# round over every sequence.
suffixes=("")
if [[ "$CAMPAIGN" == isolate ]]; then
	suffixes=()
	for ((k = 1; k <= REPEAT; k++)); do
		suffixes+=("-r$k")
	done
fi
recorded=("$OUT/d3d12-queues-classification.json")
for suffix in "${suffixes[@]}"; do
	for sequence in "${sequences[@]}"; do
		recorded+=("$OUT/d3d12-queues-${sequence}${suffix}.json"
			"$OUT/d3d12-queues-${sequence}${suffix}.log")
	done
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
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-headless-run.sh"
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

# One launch: $1 is the sequence name, $2 the launch suffix (-r<k> or empty).
run_sequence() {
	local sequence="$1" suffix="$2" current_pfn
	local work="$TMP/${sequence}${suffix}"
	local receipt_out="$OUT/d3d12-queues-${sequence}${suffix}.json"
	local log_out="$OUT/d3d12-queues-${sequence}${suffix}.log"
	mkdir "$work"
	echo "== ${sequence}${suffix} =="

	# The producer can write its completion marker even if writing the receipt
	# failed, and the previous sequence left all three files. Require a
	# successful listing with none of them before launch.
	"${SCRIPT_DIR}/deploy.sh" stop-app "$PFN"
	console_headless_clear "queue probe flag, receipt or completion marker" "${run_files[@]}"

	printf '%s\n%s\n' "$HARDWARE" "$sequence" >"$work/d3d12queues.flag"
	flag_pending=1
	"${SCRIPT_DIR}/deploy.sh" upload-file "$work/d3d12queues.flag" "$PFN" "" "d3d12queues.flag"
	: >"$work/before.log"
	if [[ "$CONSOLE_HEADLESS_LOG_PRESENT" == 1 ]]; then
		"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" xllama.log "$work/before.log"
	fi
	sleep 1
	"${SCRIPT_DIR}/deploy.sh" start-app "$PFN"
	console_headless_wait d3d12queues-result.json.done "$work/done" "$TIMEOUT_S" 3 \
		"sequence ${sequence}" || exit 1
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
	tr -d '\r' <"$work/r.json" | console_headless_write "$FORCE" "$receipt_out"
	echo "Wrote $receipt_out"
	cat "$receipt_out"
	tr -d '\r' <"$work/after.log" | console_headless_write "$FORCE" "$log_out"
	echo "Wrote $log_out"
}

for suffix in "${suffixes[@]}"; do
	for sequence in "${sequences[@]}"; do
		run_sequence "$sequence" "$suffix"
	done
done

verify_args=(--write-classification --campaign "$CAMPAIGN")
if [[ "$CAMPAIGN" == isolate ]]; then
	verify_args+=(--repeat "$REPEAT")
fi
if [[ "$FORCE" == 1 ]]; then
	verify_args+=(--force)
fi
if [[ -n "$HARDWARE" ]]; then
	verify_args+=(--hardware "$HARDWARE")
fi
python3 "${SCRIPT_DIR}/verify-d3d12-queues.py" "$OUT" "${verify_args[@]}"
