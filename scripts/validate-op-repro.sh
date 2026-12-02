#!/usr/bin/env bash
# validate-op-repro.sh — drive the single-op CPU-vs-DML repro on the console (#111).
#
# For each variant produced by scripts/make-op-repro.py (simplified, skip,
# layernorm, mha-cross-*) this uploads repro.onnx + repro-input.bin, triggers the app's
# oprepro.flag headless mode (uwp/op-repro.cpp), pulls repro-out-cpu.bin /
# repro-out-dml.bin and prints a per-variant verdict:
#   MATCH    max|cpu-dml| <= tolerance  (kernel agrees with CPU)
#   MISMATCH otherwise                  (broken DML kernel isolated)
#
# Expected on the Series S driver (#91 root cause): simplified and skip
# MISMATCH, layernorm (control, MVN2 UseMean=true) MATCH.
#
# The #884 MultiHeadAttention variants (mha-cross-*) test whether the DML EP
# runs the Whisper decoder's cross-attention at all: a kernel that refuses a
# layout ends the variant with "device reported: error:<ORT message>".
# Generate only those with --variants mha-cross-bnsh,mha-cross-bnsh-present,mha-cross-bsd.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/make-op-repro.py -o build/op-repro
#   ./scripts/validate-op-repro.sh [build/op-repro]
#
# On every exit the repro files are removed from LocalState and the app is
# started again if it was running. RAW_RECEIPT_DIR, when set, receives each
# variant's repro.done byte for byte as <variant>-repro.done.

set -euo pipefail

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
REPRO_ROOT="${1:-${REPO_ROOT}/build/op-repro}"
TOLERANCE="${TOLERANCE:-0.01}"
# disable|basic|extended|all — "extended"/"all" enable the DML EP graph-fusion
# path (compiled DML_GRAPH partitions), the suspected #91 trigger.
OPT_LEVEL="${OPT_LEVEL:-disable}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-curl-auth.sh"
BASE_URL="$(wdp_base_url)"
wdp_setup_curl_auth

CSRF_TOKEN=$(curl "${CURL_AUTH[@]}" "${BASE_URL}/" -o /dev/null -D - 2>/dev/null |
	sed -n 's/.*[Cc][Ss][Rr][Ff]-[Tt]oken=\([^;[:space:]]*\).*/\1/p' | tr -d '\r' | head -n1)
[[ -z "$CSRF_TOKEN" ]] && echo "Warning: no CSRF token — POST/DELETE may fail" >&2

PFN=$("${DEPLOY}" pfn 2>/dev/null)
[[ -z "$PFN" ]] && {
	echo "Error: xllama not found — deploy it first" >&2
	exit 2
}

TMPDIR_LOCAL=$(mktemp -d)

# The headless run replaces the UI process with one that exits. Remember the
# app before touching anything; on every exit remove this script's files and
# start the app again if it was running (#1084).
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-app-state.sh"
console_app_state_capture "$DEPLOY" "$PFN"
REPRO_FILES=(oprepro.flag repro.done repro-out-cpu.bin repro-out-dml.bin repro.onnx repro-input.bin
	repro-opt.txt)

WDP_FILE="${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState"

upload_file() {
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X POST \
		-F "file=@${1};type=application/octet-stream" "${WDP_FILE}" >/dev/null
}
delete_file() {
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X DELETE \
		"${WDP_FILE}&filename=$1" >/dev/null 2>&1 || true
}
download_file() {
	local code
	code=$(curl "${CURL_AUTH[@]}" -o "$2" -w "%{http_code}" \
		"${WDP_FILE}&filename=$1" 2>/dev/null || echo "000")
	[[ "$code" == "200" ]]
}
restart_app() {
	# One stop and one start for every script: scripts/deploy.sh (#964).
	"${DEPLOY}" restart-app "$PFN" >/dev/null
}

# shellcheck disable=SC2329 # called from the EXIT trap
cleanup() {
	local f
	for f in "${REPRO_FILES[@]}"; do
		delete_file "$f"
	done
	rm -rf "$TMPDIR_LOCAL"
	wdp_curl_auth_cleanup
}
trap 'console_app_state_finish "$?" cleanup' EXIT

overall=0
for d in "${REPRO_ROOT}"/*/; do
	d="${d%/}"
	variant="$(basename "$d")"
	[[ -f "$d/repro.onnx" ]] || {
		echo "skip ${variant}: $d/repro.onnx not found (run make-op-repro.py)"
		continue
	}
	echo "=== op-repro: ${variant} (opt=${OPT_LEVEL}) ==="

	for f in repro.done repro-out-cpu.bin repro-out-dml.bin repro.onnx repro-input.bin repro-opt.txt; do
		delete_file "$f"
	done
	upload_file "$d/repro.onnx"
	upload_file "$d/repro-input.bin"
	printf '%s' "$OPT_LEVEL" >"${TMPDIR_LOCAL}/repro-opt.txt"
	upload_file "${TMPDIR_LOCAL}/repro-opt.txt"
	printf 'go' >"${TMPDIR_LOCAL}/oprepro.flag"
	upload_file "${TMPDIR_LOCAL}/oprepro.flag"
	restart_app

	elapsed=0
	until download_file "repro.done" "${TMPDIR_LOCAL}/repro.done"; do
		((elapsed >= 180)) && {
			echo "  FAIL: repro.done never appeared — check xllama.log"
			overall=1
			continue 2
		}
		sleep 5
		((elapsed += 5))
	done
	if [[ -n "${RAW_RECEIPT_DIR:-}" ]]; then
		mkdir -p "$RAW_RECEIPT_DIR"
		cp "${TMPDIR_LOCAL}/repro.done" "$RAW_RECEIPT_DIR/${variant}-repro.done"
	fi
	if [[ "$(cat "${TMPDIR_LOCAL}/repro.done")" != "ok" ]]; then
		echo "  FAIL: device reported: $(cat "${TMPDIR_LOCAL}/repro.done")"
		overall=1
		continue
	fi
	download_file "repro-out-cpu.bin" "${TMPDIR_LOCAL}/${variant}-cpu.bin" || {
		echo "  FAIL: no CPU output"
		overall=1
		continue
	}
	download_file "repro-out-dml.bin" "${TMPDIR_LOCAL}/${variant}-dml.bin" || {
		echo "  FAIL: no DML output"
		overall=1
		continue
	}

	python3 - "$d" "${TMPDIR_LOCAL}/${variant}-cpu.bin" "${TMPDIR_LOCAL}/${variant}-dml.bin" \
		"$TOLERANCE" <<'PY' || overall=1
import sys
import numpy as np
d, cpu_p, dml_p, tol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
cpu = np.fromfile(cpu_p, dtype=np.float32)
dml = np.fromfile(dml_p, dtype=np.float32)
exp = np.fromfile(f"{d}/repro-expected.bin", dtype=np.float32)
assert cpu.size == dml.size, f"size mismatch cpu={cpu.size} dml={dml.size}"
n = exp.size  # first output; skip variant also emits the residual sum after it
diff = np.abs(cpu - dml)
host = np.abs(cpu[:n] - exp)
nmse = float(((cpu - dml) ** 2).mean() / max(float((cpu**2).mean()), 1e-30))
print(f"  cpu-vs-host-expected max|d|: {host.max():.6f} (CPU EP sanity)")
print(f"  cpu-vs-dml           max|d|: {diff.max():.6f}  nmse: {nmse:.3e}")
if diff.max() <= tol:
    print("  MATCH: DML agrees with CPU on this op")
else:
    print("  MISMATCH: broken DML kernel isolated on this op")
    sys.exit(1)
PY
done

exit $overall
