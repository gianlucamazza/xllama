#!/usr/bin/env bash
# bench-gpustep.sh — GGUF GPU decode probe D1 on the console (docs/gguf-gpu-decode.md).
#
# Runs gpustep.flag (headless process) then gpustep-inproc.flag (inside the XAML
# process, D1d), merges both CSVs and prints the D1 ladder via
# xllama-cli --gpustep-verdict (the gates have one home: include/xllama/gpustep.h).
#
# Prerequisites: CI MSVC package installed on Series S; a host xllama-cli build
# (linux-release or linux-test) or XLLAMA_CLI=/path/to/xllama-cli.
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-gpustep.sh --hardware xbox-series-s|xbox-series-x
#       [--out bench/results/phase15-gpustep-d1.csv] [--force]
#   (or XLLAMA_BENCH_HARDWARE; required, an operator statement, not detection)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"

OUT="${REPO_ROOT}/bench/results/phase15-gpustep-d1.csv"
TIMEOUT_S=600
FORCE=0
hardware_arg=""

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
HARDWARE="${hardware_arg:-${XLLAMA_BENCH_HARDWARE:-}}"
# The declaration is mandatory and is not detection (#1022, bench/README.md):
# the app writes its rows' host as <hardware>-declared.
case "$HARDWARE" in
xbox-series-s | xbox-series-x) ;;
*) echo "unsupported benchmark hardware: '${HARDWARE}' (use --hardware xbox-series-s|xbox-series-x or XLLAMA_BENCH_HARDWARE)" >&2; exit 2 ;;
esac

if [[ -e "$OUT" && "$FORCE" != 1 ]]; then
	echo "refusing to overwrite recorded $OUT. Pass --force to override." >&2
	exit 2
fi

CLI="${XLLAMA_CLI:-}"
if [[ -z "$CLI" ]]; then
	for c in "${REPO_ROOT}/build/linux-release/bin/xllama-cli" "${REPO_ROOT}/build/linux-test/bin/xllama-cli"; do
		if [[ -x "$c" ]]; then
			CLI="$c"
			break
		fi
	done
fi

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

TMP=$(mktemp -d)
trap 'console_app_state_finish "$?" rm -rf "$TMP"' EXIT

# run_mode <flag> <result-csv>: upload the flag, relaunch, wait for <csv>.done.
run_mode() {
	local flag="$1" csv="$2"
	printf '%s' "$HARDWARE" >"$TMP/$flag"
	echo "Uploading $flag to $PFN ..."
	"${SCRIPT_DIR}/deploy.sh" upload-file "$TMP/$flag" "$PFN" "" "$flag"
	"${SCRIPT_DIR}/deploy.sh" stop-app || true
	sleep 1
	# A marker left by a previous run would end the wait at once on that run's
	# CSV: both are deleted, and the launch is refused if either remains.
	console_headless_clear "${flag%.flag} result or completion marker" "$csv" "${csv}.done"
	"${SCRIPT_DIR}/deploy.sh" start-app
	console_headless_wait "${csv}.done" "$TMP/done" "$TIMEOUT_S" || exit 1
	"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "$csv" "$TMP/$csv"
}

run_mode gpustep.flag gpustep-result.csv
run_mode gpustep-inproc.flag gpustep-inproc-result.csv
"${SCRIPT_DIR}/deploy.sh" stop-app || true

mkdir -p "$(dirname "$OUT")"
{
	head -n 1 "$TMP/gpustep-result.csv"
	tail -n +2 "$TMP/gpustep-result.csv"
	tail -n +2 "$TMP/gpustep-inproc-result.csv"
} | tr -d '\r' | console_headless_write "$FORCE" "$OUT"
echo "Wrote $OUT"
cat "$OUT"

echo "--- D1 verdict ---"
if [[ -n "$CLI" ]]; then
	"$CLI" --gpustep-verdict "$OUT"
else
	echo "no host xllama-cli found (build linux-release or set XLLAMA_CLI); run:" >&2
	echo "  xllama-cli --gpustep-verdict $OUT" >&2
fi
