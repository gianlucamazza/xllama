#!/usr/bin/env bash
# validate-logit-parity.sh — cross-backend logit parity, on-device.
#
# Drives the installed xllama build to dump the ORT/DirectML last-prefill-token
# logits (logits.flag headless mode), pulls them over Windows Device Portal, and
# diffs them against the committed llama.cpp golden via scripts/compare-logits.py.
# Deterministic PASS/FAIL, no human at the pad — the DS4-style reference check.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/validate-logit-parity.sh [golden.bin]
#
#   golden.bin  reference dump (default: tests/golden/logits-smol-short.bin).
#               Its .json sidecar supplies the prompt fed to the device so both
#               backends see the identical input string.
#
# Env: XBOX_IP/USER/PASS (Device Portal), MODEL (LocalState model name, default
# from the golden sidecar or smollm2-360m-cpu-int4).
#
# NOTE: the ORT model uses its own tokenizer (ONNX) while the golden came from the
# GGUF tokenizer. compare-logits.py fails closed when the vocabulary sizes differ
# (#423): matching top-token strings are diagnostic only and never a parity pass.

set -euo pipefail

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
COMPARE="${SCRIPT_DIR}/compare-logits.py"
GOLDEN="${1:-${REPO_ROOT}/tests/golden/logits-smol-short.bin}"

[[ -f "$GOLDEN" ]] || {
	echo "Error: golden not found: $GOLDEN (generate it with xllama-cli --dump-logits)" >&2
	exit 2
}
[[ -f "${GOLDEN}.json" ]] || {
	echo "Error: golden sidecar missing: ${GOLDEN}.json" >&2
	exit 2
}

# Prompt comes from the golden sidecar so device and golden feed the same string.
# MODEL is the on-device catalogue name (NOT the golden's reference file path); set
# it to the ORT model whose weights correspond to the golden's GGUF.
PROMPT=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt"])' "${GOLDEN}.json")
MODEL="${MODEL:-smollm2-360m-cpu-int4}"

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

# The headless dump replaces the UI process with one that exits, and this script
# writes model.txt and prompt.txt, which the LAN API and the next launch read
# too (#1042). Remember the app and both files before touching anything, and put
# them back on every exit.
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-app-state.sh"
console_app_state_capture "$DEPLOY" "$PFN"

WDP_FILE="${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState"

upload_file() {
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X POST \
		-F "file=@${1};type=application/octet-stream" "${WDP_FILE}" >/dev/null
}
delete_file() {
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X DELETE \
		"${WDP_FILE}&filename=$1" >/dev/null 2>&1 || true
}
# Returns 0 and writes $2 if the remote file exists; non-zero otherwise.
download_file() {
	local remote="$1" local_out="$2" code
	code=$(curl "${CURL_AUTH[@]}" -o "$local_out" -w "%{http_code}" \
		"${WDP_FILE}&filename=${remote}" 2>/dev/null || echo "000")
	[[ "$code" == "200" ]]
}
restart_app() {
	# One stop and one start for every script: scripts/deploy.sh (#964).
	"${DEPLOY}" restart-app "$PFN" >/dev/null
}

# "saved" (a copy is in TMPDIR_LOCAL/orig-<name>), "absent", or "" before the
# script has looked.
declare -A ORIGINAL=()
remember_file() {
	if download_file "$1" "${TMPDIR_LOCAL}/orig-$1"; then
		ORIGINAL[$1]=saved
	else
		ORIGINAL[$1]=absent
	fi
}
# shellcheck disable=SC2329 # called from cleanup, which the EXIT trap calls
restore_file() {
	case "${ORIGINAL[$1]:-}" in
	saved)
		cp "${TMPDIR_LOCAL}/orig-$1" "${TMPDIR_LOCAL}/$1"
		upload_file "${TMPDIR_LOCAL}/$1" || echo "  Warning: could not restore $1 on the device" >&2
		;;
	absent) delete_file "$1" ;;
	esac
}
# shellcheck disable=SC2329 # called from the EXIT trap
cleanup() {
	restore_file model.txt
	restore_file prompt.txt
	for f in logits.flag logits.done logits.bin logits.bin.json; do
		delete_file "$f"
	done
	rm -rf "$TMPDIR_LOCAL"
	wdp_curl_auth_cleanup
}
trap 'console_app_state_finish "$?" cleanup' EXIT
remember_file model.txt
remember_file prompt.txt

echo "=== logit parity: ORT (device) vs llama.cpp golden ==="
echo "  golden : $GOLDEN"
echo "  model  : $MODEL"
echo "  prompt : ${PROMPT:0:60}"

# Seed config + trigger the headless dump. Clear stale flags/markers first so a
# leftover bench/diffuse flag can't preempt logits.flag, and the poll can't read
# a previous run's marker. api.flag stays: the app starts the LAN endpoint and
# then still takes logits.flag, and removing it switched the API off for good.
printf '%s' "$PROMPT" >"${TMPDIR_LOCAL}/prompt.txt"
printf '%s' "$MODEL" >"${TMPDIR_LOCAL}/model.txt"
printf 'go' >"${TMPDIR_LOCAL}/logits.flag"
for f in bench.flag diffuse.flag logits.done logits.bin logits.bin.json; do
	delete_file "$f"
done
upload_file "${TMPDIR_LOCAL}/prompt.txt"
upload_file "${TMPDIR_LOCAL}/model.txt"
upload_file "${TMPDIR_LOCAL}/logits.flag"
restart_app

# Poll for the completion marker.
echo "  waiting for logits.done (timeout 180s)..."
elapsed=0
until download_file "logits.done" "${TMPDIR_LOCAL}/logits.done"; do
	((elapsed >= 180)) && {
		echo "  FAIL: logits.done never appeared — check xllama.log on device"
		echo "logit-parity: FAIL"
		exit 1
	}
	sleep 6
	((elapsed += 6))
done
if [[ "$(cat "${TMPDIR_LOCAL}/logits.done")" != "ok" ]]; then
	echo "  FAIL: device reported dump failure (logits.done != ok)"
	echo "logit-parity: FAIL"
	exit 1
fi

# Pull the dump + sidecar.
if ! download_file "logits.bin" "${TMPDIR_LOCAL}/logits.bin"; then
	echo "  FAIL: could not download logits.bin"
	echo "logit-parity: FAIL"
	exit 1
fi
download_file "logits.bin.json" "${TMPDIR_LOCAL}/logits.bin.json" || true

echo "=== compare ==="
# Cross-quant thresholds: the golden is Q4_K_M GGUF while the device model is a
# different quantization (int4/fp16 ONNX), so exact numerics differ by design.
# The decisive gates are rank-based: top-1 must match and top-10 overlap ≥ 0.8.
# Calibrated on-device: a healthy conversion (smollm2 cpu-int4) scores
# NMSE ~0.094 / max-abs ~6.3 / top10 0.9; a broken one (dml-fp16 predicting
# " the") scores NMSE ~0.98 / max-abs ~17 / top10 0.3.
if python3 "$COMPARE" "$GOLDEN" "${TMPDIR_LOCAL}/logits.bin" \
	--max-abs-diff "${MAX_ABS_DIFF:-8.0}" --nmse "${NMSE_THR:-0.2}"; then
	echo "logit-parity: PASS"
	exit 0
else
	echo "logit-parity: FAIL"
	exit 1
fi
