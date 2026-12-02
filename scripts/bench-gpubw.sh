#!/usr/bin/env bash
# bench-gpubw.sh — deploy gpubw.flag, fetch gpubw-result.csv (Phase 15 W3 #211).
#
# Prerequisites: CI MSVC package installed on Series S (crossbuild may not launch).
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-gpubw.sh --hardware xbox-series-s|xbox-series-x [--out bench/results/phase15-gpubw.csv]
#   (or XLLAMA_BENCH_HARDWARE; required, an operator statement, not detection)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"

OUT="${REPO_ROOT}/bench/results/phase15-gpubw.csv"
hardware_arg=""
TIMEOUT_S=180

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
printf '%s' "$HARDWARE" >"$TMP/gpubw.flag"

# WDP cannot upload into an empty LocalState after a fresh install
# ("File move failed" / path not found). Seed by launching once so the app
# creates xllama.log (and often models/), then stop and upload the flag.
upload_flag() {
	"${SCRIPT_DIR}/deploy.sh" upload-file "$TMP/gpubw.flag" "$PFN" "" "gpubw.flag"
}

echo "Uploading gpubw.flag to $PFN ..."
if ! upload_flag 2>/dev/null; then
	echo "  (upload failed — seeding LocalState via one UI launch...)"
	"${SCRIPT_DIR}/deploy.sh" stop-app || true
	"${SCRIPT_DIR}/deploy.sh" start-app || true
	sleep 8
	"${SCRIPT_DIR}/deploy.sh" stop-app || true
	sleep 2
	echo "  Retrying gpubw.flag upload ..."
	upload_flag
fi

"${SCRIPT_DIR}/deploy.sh" stop-app || true
sleep 1
# A marker left by a previous run would end the wait at once and fetch that
# run's CSV: both are deleted, and the launch is refused if either remains.
console_headless_clear "gpubw result or completion marker" "gpubw-result.csv" "gpubw-result.csv.done"
"${SCRIPT_DIR}/deploy.sh" start-app
console_headless_wait "gpubw-result.csv.done" "$TMP/done" "$TIMEOUT_S" 2
"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "gpubw-result.csv" "$TMP/gpubw-result.csv"
mkdir -p "$(dirname "$OUT")"
cp "$TMP/gpubw-result.csv" "$OUT"
echo "Wrote $OUT"
cat "$OUT"

# The gates have one home (include/xllama/gpubw.h): ask the host CLI.
echo "--- kill gate ---"
CLI="${XLLAMA_CLI:-}"
if [[ -z "$CLI" ]]; then
	for c in "${REPO_ROOT}/build/linux-release/bin/xllama-cli" "${REPO_ROOT}/build/linux-test/bin/xllama-cli"; do
		if [[ -x "$c" ]]; then
			CLI="$c"
			break
		fi
	done
fi
if [[ -n "$CLI" ]]; then
	"$CLI" --gpubw-verdict "$OUT"
else
	echo "no host xllama-cli found (build linux-release or set XLLAMA_CLI); run:" >&2
	echo "  xllama-cli --gpubw-verdict $OUT" >&2
fi
