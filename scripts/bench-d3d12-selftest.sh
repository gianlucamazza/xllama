#!/usr/bin/env bash
# bench-d3d12-selftest.sh — d3d12 ggml backend selftest on the console
# (docs/gguf-gpu-decode.md). Uploads d3d12be.flag, waits for d3d12be-result.csv,
# and checks the selftest gate: every Q4_0 / Q4_K / Q6_K / Q5_K / IQ4_XS /
# IQ3_XXS case within the
# device's tolerance (kD3d12SelftestRelTol) of the CPU backend's q8 vec_dot —
# gate A (#312); D2a measured against ggml's dequantizers — and the decode
# (ncols=1) cases at >= 100 GB/s packed except IQ3_XXS at 55 GB/s (GPU
# timestamps; the CPU-side q8 quantization shows in the end-to-end bench, not
# here). The IQ3_XXS floor is measured from
# bench/results/d3d12-selftest-151804d-20261124.csv, not a product speed claim.
# --require-bias-add also requires a successful first ADD with cold scratch.
# --require-activation-cache also requires the projection/write/projection graphs.
# --require-rope requires exactly the ten rope_* rows, in the order the selftest
# emits them (d3d12-rope.txt = 1), the first of them run with a cold scratch buffer (log line "rope cold_scratch=1"); they are
# correctness rows, so the decode bandwidth floor does not apply to them.
# --capabilities also collects the same run's device feature queries in a
# sibling .capabilities.json file. Older packages support the CSV alone.
# --require-prefill-columns requires the 36 four-column tail rows (#778,
# d3d12-prefill-columns.txt = 4) and the log line "prefill_columns=4".
# The run's own log slice is kept as a sibling .log file and passed to the
# verifier: its app_memory_limit_mb line decides App or Game. Under App only the
# correctness gates apply (GATE=CORRECTNESS-PASS); the throughput floors assume
# Game (docs/release-readiness.md D1). A --hardware run without that line fails.
#
# For a SKU-specific run, use --hardware xbox-series-s|xbox-series-x or
# XLLAMA_BENCH_HARDWARE. Every device-produced CSV row must echo the declaration.
# Keep the Device Portal /api/os/info response and package identity for physical SKU evidence.
# XLLAMA_EXPECTED_PFN binds live collection to the verified installed package.
# With no declaration the case gate can also run on historical packages.
# Prerequisites: CI MSVC package (unified or llamacpp) installed on the console.
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-d3d12-selftest.sh [--hardware xbox-series-s|xbox-series-x]
#       [--out PATH] [--force] [--capabilities] [--require-bias-add] [--require-activation-cache]
#       [--require-rope] [--require-prefill-columns] [--allow-unavailable-mmv]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT="${REPO_ROOT}/bench/results/d2a-d3d12-selftest.csv"
hardware_arg=""
TIMEOUT_S=600
FORCE=0
CAPABILITIES=0
verify_args=()
while [[ $# -gt 0 ]]; do
	case "$1" in
	--hardware)
		hardware_arg="${2:?--hardware requires xbox-series-s or xbox-series-x}"
		shift 2
		;;
	--out)
		OUT="$2"
		shift 2
		;;
	--force)
		FORCE=1
		shift
		;;
	--capabilities)
		CAPABILITIES=1
		shift
		;;
	--require-bias-add | --require-activation-cache | --require-rope | --require-prefill-columns | --allow-unavailable-mmv)
		verify_args+=("$1")
		shift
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
expected_pfn="${XLLAMA_EXPECTED_PFN:-}"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"
expected_pfn="${expected_pfn:-${XLLAMA_EXPECTED_PFN:-}}"
HARDWARE="${hardware_arg:-${XLLAMA_BENCH_HARDWARE:-}}"
case "$HARDWARE" in
"" | xbox-series-s | xbox-series-x) ;;
*) echo 'use --hardware xbox-series-s|xbox-series-x (or XLLAMA_BENCH_HARDWARE)' >&2; exit 2 ;;
esac
log_out="${OUT%.csv}.log"
outputs=("$OUT" "$log_out")
run_files=(d3d12be.flag d3d12be-result.csv d3d12be-result.csv.done)
if ((CAPABILITIES)); then
	caps_out="${OUT%.csv}.capabilities.json"
	outputs+=("$caps_out")
	run_files+=(d3d12be-capabilities.json)
fi
for out in "${outputs[@]}"; do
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
		"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" d3d12be.flag >/dev/null 2>&1 || true
	fi
	rm -rf "$TMP"
}
trap 'console_app_state_finish "$?" cleanup' EXIT

# The producer can write its completion marker even if opening the CSV failed.
# Require a successful listing with none of the requested receipts before launch.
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
    sys.exit("stale selftest flag, receipt or completion marker")
print(int("xllama.log" in names))
' "${run_files[@]}" >"$TMP/log-present"

printf '%s' "$HARDWARE" >"$TMP/d3d12be.flag"
flag_pending=1
"${SCRIPT_DIR}/deploy.sh" upload-file "$TMP/d3d12be.flag" "$PFN" "" "d3d12be.flag"
: >"$TMP/before.log"
if [[ $(cat "$TMP/log-present") == 1 ]]; then
	"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" xllama.log "$TMP/before.log"
fi
sleep 1
"${SCRIPT_DIR}/deploy.sh" start-app "$PFN"
echo "Waiting for d3d12be-result.csv.done (timeout ${TIMEOUT_S}s) ..."
done_fetched=0
deadline=$((SECONDS + TIMEOUT_S))
while ((SECONDS < deadline)); do
	if "${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "d3d12be-result.csv.done" "$TMP/done" 2>/dev/null; then
		done_fetched=1
		break
	fi
	sleep 3
done
((done_fetched)) || {
	echo "timeout waiting for d3d12be-result.csv.done" >&2
	"${SCRIPT_DIR}/deploy.sh" get-log 2>&1 | tail -40 || true
	exit 1
}
flag_pending=0
"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "d3d12be-result.csv" "$TMP/r.csv"
if ((CAPABILITIES)); then
	"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" d3d12be-capabilities.json "$TMP/caps.json"
fi
"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" xllama.log "$TMP/full.log"
python3 "${SCRIPT_DIR}/console_run_log.py" "$TMP/before.log" "$TMP/full.log" "$TMP/after.log" d3d12
if [[ -n "$expected_pfn" ]]; then
	current_pfn=$("${SCRIPT_DIR}/deploy.sh" pfn)
	check_expected_package "$current_pfn"
fi
mkdir -p "$(dirname "$OUT")"
tr -d '\r' <"$TMP/r.csv" >"$OUT"
echo "Wrote $OUT"
cat "$OUT"
tr -d '\r' <"$TMP/after.log" >"$log_out"
echo "Wrote $log_out"
if ((CAPABILITIES)); then
	cp "$TMP/caps.json" "$caps_out"
	echo "Wrote $caps_out"
fi

verify_args+=(--run-log "$log_out")
if ((CAPABILITIES)); then
	verify_args+=(--capabilities "$caps_out")
fi
if [[ -n "$HARDWARE" ]]; then
	verify_args+=(--hardware "$HARDWARE")
fi
python3 "${SCRIPT_DIR}/verify-d3d12-selftest.py" "$OUT" "${verify_args[@]}"
