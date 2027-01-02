#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# measure-transcription-coexistence.sh — what a Whisper model adds next to a
# resident chat model on the console (#1140, #1141, ADR 0016).
#
# One cell per <whisper>:<chat model>. Each cell restarts the app, because the
# process peak only grows, then over the LAN API:
#
#   1. one chat turn makes the chat model resident; the session log line gives
#      the process peak before the transcription;
#   2. POST /v1/audio/transcriptions runs the clip;
#   3. the same chat turn again: its log line gives the process peak after, and
#      its time shows whether the model had to load again.
#
# While 2 runs, the Device Portal is sampled for the app's PrivateWorkingSet and
# for the GPU adapter's memory in use (whole console, so only its rise over the
# value before the transcription means anything). The log says whether the
# resident session was released (transient_job.h).
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/measure-transcription-coexistence.sh --hardware <label> <clip.wav> \
#       <out-dir> whisper-small-dml-fp16:lfm25-8b-a1b [...]
#
# The models must already be on the console. Writes <out-dir>/cells.csv and
# <out-dir>/<cell>.log. The clip and its transcript are not written. Puts back
# api.flag and the model choice, and starts the app again if it was running.
set -euo pipefail

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-curl-auth.sh"
BASE_URL="$(wdp_base_url)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-file-upload.sh"

HARDWARE=""
if [[ "${1:-}" == "--hardware" ]]; then
	HARDWARE="${2:-}"
	shift 2
fi
[[ -n "$HARDWARE" && $# -ge 3 && -f "$1" ]] || {
	echo "usage: $0 --hardware <label> <clip.wav> <out-dir> <whisper>:<chat model> [...]" >&2
	exit 2
}
CLIP="$1"
OUT="$2"
shift 2
mkdir -p "$OUT"

wdp_setup_curl_auth
DEPLOY="${SCRIPT_DIR}/deploy.sh"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/lan-api-defaults.sh" # API_PORT
API_URL="http://${XBOX_IP}:${API_PORT}"
SAMPLE_S="${XLLAMA_COEXIST_WS_SAMPLE_S:-1}"

# shellcheck disable=SC2034 # read by wdp-file-upload.sh
CSRF_TOKEN=$(curl "${CURL_AUTH[@]}" "${BASE_URL}/" -o /dev/null -D - 2>/dev/null |
	sed -n 's/.*[Cc][Ss][Rr][Ff]-[Tt]oken=\([^;[:space:]]*\).*/\1/p' | tr -d '\r' | head -n1)
PFN=$("${DEPLOY}" pfn 2>/dev/null)
[[ -n "$PFN" ]] || {
	echo "Error: xllama not installed" >&2
	exit 1
}
# shellcheck disable=SC2001
PACKAGE_FAMILY=$(echo "$PFN" | sed 's/_[0-9][0-9.]*_[^_]*__/_/')

TMP=$(mktemp -d)
SAMPLER_PID=""
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-app-state.sh"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-localstate-restore.sh"
console_app_state_capture "$DEPLOY" "$PFN"
localstate_remember "$DEPLOY" "$PFN" "$TMP" api.flag model.txt settings.json
# shellcheck disable=SC2329 # invoked from the EXIT trap
cleanup() {
	stop_sampler
	"${DEPLOY}" stop-app "$PFN" >/dev/null 2>&1 || true
	sleep 3
	localstate_restore || true
	rm -rf "$TMP"
}
trap 'console_app_state_finish "$?" cleanup' EXIT

stop_sampler() {
	[[ -n "$SAMPLER_PID" ]] && kill "$SAMPLER_PID" 2>/dev/null || true
	wait "$SAMPLER_PID" 2>/dev/null || true
	SAMPLER_PID=""
}
private_ws() {
	curl "${CURL_AUTH[@]}" --max-time 5 "${BASE_URL}/api/resourcemanager/processes" 2>/dev/null |
		python3 -I "${REPO_ROOT}/scripts/console_taesd_result.py" private-ws \
			--package-family "$PACKAGE_FAMILY" 2>/dev/null || true
}
gpu_used() { # GPU adapter memory in use, MB (dedicated + system)
	curl "${CURL_AUTH[@]}" --max-time 5 "${BASE_URL}/api/resourcemanager/systemperf" 2>/dev/null |
		python3 -I -c 'import json,sys
a = json.load(sys.stdin)["GPUData"]["AvailableAdapters"][0]
print((a["DedicatedMemoryUsed"] + a["SystemMemoryUsed"]) // 2**20)' 2>/dev/null || true
}
sampler() { # <file>: one "ws gpu" line per sample
	while true; do
		printf '%s %s\n' "$(private_ws)" "$(gpu_used)" >>"$1"
		sleep "$SAMPLE_S"
	done
}
column_max() { awk -v c="$2" '$c ~ /^[0-9]+$/ && $c > m { m = $c } END { if (m) print m }' "$1"; }
wait_api() {
	local i
	for ((i = 0; i < 60; i++)); do
		[[ "$(curl -sS -m 4 -o /dev/null -w '%{http_code}' "${API_URL}/health" 2>/dev/null)" == 200 ]] && return 0
		sleep 5
	done
	return 1
}
chat() { # <model>: "<http status> <seconds>"
	curl -sS -m 600 -o "${TMP}/chat.json" -w '%{http_code} %{time_total}' \
		-H 'Content-Type: application/json' "${API_URL}/v1/chat/completions" \
		-d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":8}" || echo "000 0"
}
cell_log() { # the newest app start, which is this cell's
	"${DEPLOY}" get-log "$PFN" 2>/dev/null |
		awk '/\[resources\]/ { n = 0 } { line[n++] = $0 } END { for (i = 0; i < n; i++) print line[i] }'
}
last_peak() { # process peak on the newest session line of the cell log
	cell_log | grep -aoE 'peak_ws_mb=[0-9]+' | tail -n1 | cut -d= -f2 || true
}

printf 'hardware,package,whisper,chat_model,outcome,released,peak_before_mb,peak_after_mb,private_ws_before_mb,max_sampled_private_ws_mb,gpu_before_mb,max_sampled_gpu_mb,transcribe_s,chat_first_s,chat_after_s,chars,detail\n' >"${OUT}/cells.csv"
for cell in "$@"; do
	whisper="${cell%%:*}"
	model="${cell#*:}"
	echo "=== ${whisper} next to ${model}"
	"${DEPLOY}" stop-app "$PFN" >/dev/null
	sleep 3
	printf 'go' >"${TMP}/api.flag"
	wdp_upload_file_request \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState" \
		"${TMP}/api.flag"
	"${DEPLOY}" start-app "$PFN" >/dev/null
	outcome=fail detail="" chars="" before="" after="" ws0="" gpu0="" t="" released=no
	samples="${TMP}/samples"
	: >"$samples"
	c1="000 0" c2="000 0"
	if ! wait_api; then
		detail="api did not come up"
	else
		sleep 15 # let the app's own pre-load finish
		c1=$(chat "$model")
		sleep 3
		before=$(last_peak)
		ws0=$(private_ws)
		gpu0=$(gpu_used)
		sampler "$samples" &
		SAMPLER_PID=$!
		tr=$(curl -sS -m 300 -o "${TMP}/tr.json" -w '%{http_code} %{time_total}' \
			-F "file=@${CLIP};type=audio/wav" -F "model=${whisper}" -F language=en \
			"${API_URL}/v1/audio/transcriptions" || echo "000 0")
		stop_sampler
		t="${tr#* }"
		c2=$(chat "$model")
		sleep 3
		after=$(last_peak)
		chars=$(python3 -I -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("text","")))' "${TMP}/tr.json" 2>/dev/null || true)
		detail="chat=${c1%% *} transcription=${tr%% *} chat_after=${c2%% *}"
		[[ "$detail" == "chat=200 transcription=200 chat_after=200" && "${chars:-0}" -gt 0 ]] && outcome=ok
	fi
	cell_log >"${TMP}/cell.log" || true
	grep -qi 'released the resident' "${TMP}/cell.log" && released=yes
	grep -aiE 'released|transcri|gpu-mem|ws after|memory|8007000E|887A0005|DEVICE_REMOVED|peak_ws_mb|error|fail' "${TMP}/cell.log" |
		python3 -I "${REPO_ROOT}/scripts/redact_recorded_path.py" --text >"${OUT}/${whisper}--${model}.log" || true
	printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$HARDWARE" "$(cut -d_ -f2 <<<"$PFN")" \
		"$whisper" "$model" "$outcome" "$released" "$before" "$after" "$ws0" "$(column_max "$samples" 1)" \
		"$gpu0" "$(column_max "$samples" 2)" "$t" "${c1#* }" "${c2#* }" "$chars" "$detail" >>"${OUT}/cells.csv"
	tail -n1 "${OUT}/cells.csv"
done
