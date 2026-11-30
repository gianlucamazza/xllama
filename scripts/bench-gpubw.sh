#!/usr/bin/env bash
# bench-gpubw.sh — deploy gpubw.flag, fetch gpubw-result.csv (Phase 15 W3 #211).
#
# Prerequisites: CI MSVC package installed on Series S (crossbuild may not launch).
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-gpubw.sh [--out bench/results/phase15-gpubw.csv]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"

OUT="${REPO_ROOT}/bench/results/phase15-gpubw.csv"
TIMEOUT_S=180

while [[ $# -gt 0 ]]; do
	case "$1" in
	--out)
		OUT="$2"
		shift 2
		;;
	-h | --help)
		sed -n '2,12p' "$0"
		exit 0
		;;
	*)
		echo "unknown: $1" >&2
		exit 2
		;;
	esac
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

TMP=$(mktemp -d)
trap 'console_app_state_finish "$?" rm -rf "$TMP"' EXIT
: >"$TMP/gpubw.flag"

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
# A marker left by a previous run would end the wait loop immediately and
# fetch that run's CSV. Delete both and verify the marker is gone before
# launching.
"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" "gpubw-result.csv.done" 2>/dev/null || true
"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" "gpubw-result.csv" 2>/dev/null || true
if "${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "gpubw-result.csv.done" "$TMP/stale-done" 2>/dev/null; then
	echo "stale gpubw-result.csv.done still present on console — aborting" >&2
	exit 1
fi
"${SCRIPT_DIR}/deploy.sh" start-app
echo "Waiting for gpubw-result.csv.done (timeout ${TIMEOUT_S}s) ..."
deadline=$((SECONDS + TIMEOUT_S))
while ((SECONDS < deadline)); do
	if "${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "gpubw-result.csv.done" "$TMP/done" 2>/dev/null; then
		break
	fi
	sleep 2
done
[[ -f "$TMP/done" ]] || {
	echo "timeout waiting for gpubw-result.csv.done" >&2
	"${SCRIPT_DIR}/deploy.sh" get-log 2>&1 | tail -40 || true
	exit 1
}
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
