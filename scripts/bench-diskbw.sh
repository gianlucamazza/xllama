#!/usr/bin/env bash
# bench-diskbw.sh — deploy diskbw.flag, fetch diskbw-result.csv (SSD-inference assessment).
#
# Prerequisites: CI MSVC package installed on Series S (crossbuild may not launch).
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-diskbw.sh --hardware xbox-series-s|xbox-series-x [--out bench/results/diskbw.csv]
#   (or XLLAMA_BENCH_HARDWARE; required, an operator statement, not detection)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"

OUT="${REPO_ROOT}/bench/results/diskbw.csv"
# 4 GiB test-file write + 12 read passes on a ~2 GB/s device: allow ten minutes.
hardware_arg=""
TIMEOUT_S=600

while [[ $# -gt 0 ]]; do
	case "$1" in
	--hardware)
		hardware_arg="${2:?--hardware requires xbox-series-s or xbox-series-x}"
		shift 2
		;;
	--out)
		if [[ $# -lt 2 ]]; then
			echo "--out requires a path" >&2
			exit 2
		fi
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
printf '%s' "$HARDWARE" >"$TMP/diskbw.flag"

# WDP cannot upload into an empty LocalState after a fresh install
# ("File move failed" / path not found). Seed by launching once so the app
# creates xllama.log (and often models/), then stop and upload the flag.
upload_flag() {
	"${SCRIPT_DIR}/deploy.sh" upload-file "$TMP/diskbw.flag" "$PFN" "" "diskbw.flag"
}

echo "Uploading diskbw.flag to $PFN ..."
if ! upload_flag 2>/dev/null; then
	echo "  (upload failed — seeding LocalState via one UI launch...)"
	"${SCRIPT_DIR}/deploy.sh" stop-app || true
	"${SCRIPT_DIR}/deploy.sh" start-app || true
	sleep 8
	"${SCRIPT_DIR}/deploy.sh" stop-app || true
	sleep 2
	echo "  Retrying diskbw.flag upload ..."
	upload_flag
fi

"${SCRIPT_DIR}/deploy.sh" stop-app || true
sleep 1
# A marker left by a previous run would end the wait at once and fetch that
# run's CSV: both are deleted, and the launch is refused if either remains.
console_headless_clear "diskbw result or completion marker" "diskbw-result.csv" "diskbw-result.csv.done"
"${SCRIPT_DIR}/deploy.sh" start-app
console_headless_wait "diskbw-result.csv.done" "$TMP/done" "$TIMEOUT_S" 5
"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "diskbw-result.csv" "$TMP/diskbw-result.csv"
mkdir -p "$(dirname "$OUT")"
cp "$TMP/diskbw-result.csv" "$OUT"
echo "Wrote $OUT"
cat "$OUT"
# Print the expert-streaming read gate for logs (threshold from
# docs/ssd-inference-assessment.md — random-read floor, not a product gate).
python3 - "$OUT" <<'PY'
import csv, sys
from pathlib import Path
p = Path(sys.argv[1])
rows = list(csv.DictReader(p.open()))
print("--- expert-streaming gate (rnd read >= 1.5 GB/s, first pass) ---")
for row in rows:
    if row.get("pattern") != "rnd":
        continue
    gbs = float(row.get("read_gbs_first") or 0)
    verdict = "PASS" if gbs >= 1.5 else "FAIL"
    print(f"threads={row.get('threads')} unbuffered={row.get('unbuffered')} "
          f"read_gbs_first={gbs} => {verdict}")
PY
