#!/usr/bin/env bash
# bench-d3d12-fault.sh — d3d12 ggml backend fault probe on the console
# (docs/gguf-gpu-decode.md, #714). Uploads d3d12fault.flag, waits for
# d3d12fault-result.json, and checks the receipt: the probe process blocks the
# queue it handed to the backend, one small Q4_0 MUL_MAT fails after the backend's
# five-second wait, the buffers that submission bound survive the teardown of
# every GGML object and are released once the queue runs again, the backend
# stays disabled, and a CPU request on the default chat model then returns
# tokens with no GPU layer. The rule is d3d12_fault_probe_passes
# (include/xllama/d3d12_fault_probe.h); verify-d3d12-fault.py applies it again.
#
# The probe needs no knob and this script writes nothing to LocalState but
# the flag.
#
# The run's own log slice is kept as a sibling .log file and passed to the
# verifier.
#
# For a SKU-specific run, use --hardware xbox-series-s|xbox-series-x or
# XLLAMA_BENCH_HARDWARE. The receipt must echo the declaration.
# XLLAMA_EXPECTED_PFN binds live collection to the verified installed package.
# Prerequisites: CI MSVC Developer Mode package (unified or llamacpp) installed
# on the console, default chat model provisioned in LocalState\models.
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-d3d12-fault.sh [--hardware xbox-series-s|xbox-series-x]
#       [--out PATH] [--force]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT="${REPO_ROOT}/bench/results/d3d12-fault.json"
hardware_arg=""
TIMEOUT_S=600
FORCE=0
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
log_out="${OUT%.json}.log"
run_files=(d3d12fault.flag d3d12fault-result.json d3d12fault-result.json.done)
for out in "$OUT" "$log_out"; do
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
		"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" d3d12fault.flag >/dev/null 2>&1 || true
	fi
	rm -rf "$TMP"
}
trap 'console_app_state_finish "$?" cleanup' EXIT

# The producer can write its completion marker even if writing the receipt
# failed. Require a successful listing with none of the run's files before launch.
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
    sys.exit("stale fault probe flag, receipt or completion marker")
print(int("xllama.log" in names))
' "${run_files[@]}" >"$TMP/log-present"

printf '%s' "$HARDWARE" >"$TMP/d3d12fault.flag"
flag_pending=1
"${SCRIPT_DIR}/deploy.sh" upload-file "$TMP/d3d12fault.flag" "$PFN" "" "d3d12fault.flag"
: >"$TMP/before.log"
if [[ $(cat "$TMP/log-present") == 1 ]]; then
	"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" xllama.log "$TMP/before.log"
fi
sleep 1
"${SCRIPT_DIR}/deploy.sh" start-app "$PFN"
echo "Waiting for d3d12fault-result.json.done (timeout ${TIMEOUT_S}s) ..."
done_fetched=0
deadline=$((SECONDS + TIMEOUT_S))
while ((SECONDS < deadline)); do
	# A fetch has no time limit of its own; bound it by what is left, so a
	# console that stops answering cannot run past the deadline.
	if timeout "$((deadline - SECONDS))" "${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" \
		"d3d12fault-result.json.done" "$TMP/done" 2>/dev/null; then
		done_fetched=1
		break
	fi
	sleep 3
done
((done_fetched)) || {
	echo "timeout waiting for d3d12fault-result.json.done" >&2
	timeout 60 "${SCRIPT_DIR}/deploy.sh" get-log 2>&1 | tail -40 || true
	# The headless process has not exited: without this it keeps running.
	timeout 60 "${SCRIPT_DIR}/deploy.sh" stop-app "$PFN" >/dev/null 2>&1 ||
		echo "could not stop the app after the timeout; stop it by hand" >&2
	exit 1
}
flag_pending=0
"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "d3d12fault-result.json" "$TMP/r.json"
"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" xllama.log "$TMP/full.log"
python3 "${SCRIPT_DIR}/console_run_log.py" "$TMP/before.log" "$TMP/full.log" "$TMP/after.log" d3d12fault
if [[ -n "$expected_pfn" ]]; then
	current_pfn=$("${SCRIPT_DIR}/deploy.sh" pfn)
	check_expected_package "$current_pfn"
fi
mkdir -p "$(dirname "$OUT")"
# Without --force an artifact that appeared during the run is not replaced.
if [[ "$FORCE" != 1 ]]; then
	set -o noclobber
fi
tr -d '\r' <"$TMP/r.json" >"$OUT"
echo "Wrote $OUT"
cat "$OUT"
tr -d '\r' <"$TMP/after.log" >"$log_out"
echo "Wrote $log_out"
set +o noclobber

verify_args=(--run-log "$log_out")
if [[ -n "$HARDWARE" ]]; then
	verify_args+=(--hardware "$HARDWARE")
fi
python3 "${SCRIPT_DIR}/verify-d3d12-fault.py" "$OUT" "${verify_args[@]}"
