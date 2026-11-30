#!/usr/bin/env bash
# bench-gpugemv.sh — deploy gpugemv.flag, fetch gpugemv-result.csv (Phase 15 H6.3 #228).
#
# Prerequisites: CI MSVC package installed on Series S (crossbuild may not launch).
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-gpugemv.sh [--out bench/results/phase15-gpugemv-h63.csv]
#   ./scripts/bench-gpugemv.sh --out bench/results/phase15-gpugemv-h62.csv --force
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"

OUT="${REPO_ROOT}/bench/results/phase15-gpugemv-h63.csv"
TIMEOUT_S=300
FORCE=0

while [[ $# -gt 0 ]]; do
	case "$1" in
	--out)
		OUT="$2"
		shift 2
		;;
	--force)
		FORCE=1
		shift
		;;
	-h | --help)
		sed -n '2,14p' "$0"
		exit 0
		;;
	*)
		echo "unknown: $1" >&2
		exit 2
		;;
	esac
done

# H6.1 / H6.2 evidence is immutable. Refuse those paths unless --force.
realpath_py() { python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$1"; }
out_abs="$(realpath_py "$OUT")"
for old in phase15-gpugemv.csv phase15-gpugemv-h62.csv; do
	if [[ "$out_abs" == "$(realpath_py "${REPO_ROOT}/bench/results/$old")" && "$FORCE" != 1 ]]; then
		echo "refusing to write $OUT (recorded $old). Pass --force to override." >&2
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

TMP=$(mktemp -d)
trap 'console_app_state_finish "$?" rm -rf "$TMP"' EXIT
: >"$TMP/gpugemv.flag"

upload_flag() {
	"${SCRIPT_DIR}/deploy.sh" upload-file "$TMP/gpugemv.flag" "$PFN" "" "gpugemv.flag"
}

echo "Uploading gpugemv.flag to $PFN ..."
if ! upload_flag 2>/dev/null; then
	echo "  (upload failed — seeding LocalState via one UI launch...)"
	"${SCRIPT_DIR}/deploy.sh" stop-app || true
	"${SCRIPT_DIR}/deploy.sh" start-app || true
	sleep 8
	"${SCRIPT_DIR}/deploy.sh" stop-app || true
	sleep 2
	echo "  Retrying gpugemv.flag upload ..."
	upload_flag
fi

"${SCRIPT_DIR}/deploy.sh" stop-app || true
# A .done left by the previous run would end the wait at once and fetch the CSV
# while the app is rewriting it (an empty file).
"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" "gpugemv-result.csv.done" >/dev/null 2>&1 || true
sleep 1
"${SCRIPT_DIR}/deploy.sh" start-app
echo "Waiting for gpugemv-result.csv.done (timeout ${TIMEOUT_S}s) ..."
deadline=$((SECONDS + TIMEOUT_S))
while ((SECONDS < deadline)); do
	if "${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "gpugemv-result.csv.done" "$TMP/done" 2>/dev/null; then
		break
	fi
	sleep 2
done
[[ -f "$TMP/done" ]] || {
	echo "timeout waiting for gpugemv-result.csv.done" >&2
	"${SCRIPT_DIR}/deploy.sh" get-log 2>&1 | tail -40 || true
	exit 1
}
"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "gpugemv-result.csv" "$TMP/gpugemv-result.csv"
mkdir -p "$(dirname "$OUT")"
cp "$TMP/gpugemv-result.csv" "$OUT"
echo "Wrote $OUT"
cat "$OUT"

# The gates have one home (include/xllama/gpugemv.h): ask the host CLI.
echo "--- H6 verdict ---"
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
	"$CLI" --gpugemv-verdict "$OUT"
else
	echo "no host xllama-cli found (build linux-release or set XLLAMA_CLI); run:" >&2
	echo "  xllama-cli --gpugemv-verdict $OUT" >&2
fi
