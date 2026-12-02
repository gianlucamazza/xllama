#!/usr/bin/env bash
# bench-xbox-kv.sh — multi-turn (KV-reuse) bench on the console, per backend.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/bench-xbox-kv.sh <model-dir> [--prompt FILE] [--turn2 TEXT]
#                              --hardware xbox-series-s|xbox-series-x
#                              [--gpu-layers N] [--runs N] [--out FILE] [--dry-run]
#
# Why: the single-turn sweep (bench-prompt-sweep.sh) says DirectML wins a long
# first turn. It cannot say what happens next, and that is where the decision
# lives: routing is sticky per conversation (MainPage.h, the m_routing/m_active_model comment) and DirectML
# rejects continuous decoding (routing_policy.h, kv_reuse_supported_for_model()), so a GPU-routed chat
# re-prefills the whole context every turn while the CPU path reuses its KV.
#
# The app-side mode already exists: bench_turns.txt in LocalState diverts
# main_loop to run_kv_bench (uwp/inference-bridge.cpp, main_loop()'s bench_turns.txt branch), which measures
# turn-2 prefill with reuse against the cold full re-prefill and writes
# bench-kv-result.csv with real token counts. Nothing drove it before — the
# committed KV CSVs were produced by hand, and bench-xbox-ort.sh actively
# DELETES bench_turns.txt so it cannot be hijacked into this mode.
#
# NOTE on DirectML: run_kv_bench has no kv_reuse_supported_for_model() guard, so
# pointing it at a dml model is unexplored. Whatever it does — error, or numbers
# that silently do not reflect what the app does — is itself the finding. This
# script reports it rather than hiding it.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"

MODEL="${1:?usage: bench-xbox-kv.sh <model-dir> [--prompt FILE] [--turn2 TEXT] [--runs N] [--out FILE]}"
shift
PROMPT_FILE="${REPO_ROOT}/bench/prompts/standard-512.txt"
TURN2="Summarise that in one sentence."
RUNS=3 # W1.1: each run is already recorded individually (run_index column) below
OUT=""
HARDWARE="${XLLAMA_BENCH_HARDWARE:-}"
GPU_LAYERS=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
	case "$1" in
	--prompt)
		PROMPT_FILE="$2"
		shift 2
		;;
	--turn2)
		TURN2="$2"
		shift 2
		;;
	--runs)
		RUNS="$2"
		shift 2
		;;
	--out)
		OUT="$2"
		shift 2
		;;
	--hardware)
		HARDWARE="${2:?--hardware requires a value}"
		shift 2
		;;
	--gpu-layers)
		GPU_LAYERS="${2:?--gpu-layers requires a value}"
		shift 2
		;;
	--dry-run)
		DRY_RUN=1
		shift
		;;
	*)
		echo "Unknown arg: $1" >&2
		exit 1
		;;
	esac
done

case "$HARDWARE" in
xbox-series-s | xbox-series-x) ;;
*) echo 'use --hardware xbox-series-s|xbox-series-x (or XLLAMA_BENCH_HARDWARE)' >&2; exit 2 ;;
esac
[[ "$GPU_LAYERS" =~ ^(0|[1-9][0-9]{0,2})$ ]] || {
	echo '--gpu-layers must be an integer from 0 to 999' >&2
	exit 2
}

[[ -f "$PROMPT_FILE" ]] || {
	echo "Error: prompt file not found: $PROMPT_FILE" >&2
	exit 1
}

printf 'hardware: %s (operator-declared)\ngpu_layers: %s\n' "$HARDWARE" "$GPU_LAYERS"
((DRY_RUN == 0)) || exit 0

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-curl-auth.sh"
BASE_URL="$(wdp_base_url)"
# Every Device Portal request of this script is time-limited (WDP_CURL_MAX_TIME,
# scripts/wdp-curl-auth.sh): the uploads here are small files.
wdp_setup_curl_auth "${WDP_CURL_TIME_LIMIT[@]}"

CSRF_TOKEN=$(curl "${CURL_AUTH[@]}" "${BASE_URL}/" -o /dev/null -D - 2>/dev/null |
	sed -n 's/.*[Cc][Ss][Rr][Ff]-[Tt]oken=\([^;[:space:]]*\).*/\1/p' |
	tr -d '\r' | head -n1)
[[ -z "$CSRF_TOKEN" ]] && echo "Warning: no CSRF token — POST/DELETE may fail silently" >&2

# deploy.sh pfn picks the highest registered version and warns on stderr when an
# upgrade left more than one live; keep stdout clean here.
PFN=$("${DEPLOY}" pfn 2>/dev/null)
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-app-state.sh"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-headless-run.sh"
[[ -z "$PFN" ]] || console_app_state_capture "${DEPLOY}" "$PFN"
[[ -z "$PFN" ]] && {
	echo "Error: xllama not installed on the console" >&2
	exit 1
}

TMPDIR_LOCAL=$(mktemp -d)
# model.txt and prompt.txt are read by the LAN API and the next launch too, and
# the knobs by a later manual bench: put all of them back on exit (#1042).
# bench_turns.txt is not among them: it diverts a launch into this mode, so it
# is removed after the run whatever was there before.
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-localstate-restore.sh"
localstate_remember "${DEPLOY}" "$PFN" "$TMPDIR_LOCAL" model.txt prompt.txt \
	bench_threads.txt bench_hardware.txt bench_gpu_layers.txt bench_run_index.txt \
	bench_ctx.txt bench_npredict.txt bench_maxlen.txt bench_ubatch.txt bench_kvq8.txt

upload() {
	local local_path="$1" remote_name="${2:-}"
	local form="${local_path};type=application/octet-stream"
	[[ -n "$remote_name" ]] && form="${local_path};filename=${remote_name};type=application/octet-stream"
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X POST -F "file=@${form}" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState" \
		>/dev/null
}

fetch() {
	curl "${CURL_AUTH[@]}" -o "$2" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState&filename=$1" \
		2>/dev/null || true
}

remove() {
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X DELETE \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState&filename=$1" \
		>/dev/null 2>&1 || true
}

# These declarations belong to this invocation, not later manual runs.
# shellcheck disable=SC2329 # invoked from the EXIT trap
cleanup() {
	remove "bench_turns.txt"
	localstate_restore || true
	rm -rf "$TMPDIR_LOCAL"
	wdp_curl_auth_cleanup
}
trap 'console_app_state_finish "$?" cleanup' EXIT

restart_app() {
	# One stop and one start for every script: scripts/deploy.sh (#964).
	"${DEPLOY}" restart-app "$PFN" >/dev/null
}

printf 'model:   %s\nprompt:  %s (%s bytes)\nturn2:   %s\nruns:    %s\n\n' \
	"$MODEL" "$(basename "$PROMPT_FILE")" "$(wc -c <"$PROMPT_FILE")" "$TURN2" "$RUNS"

printf '%s' "$MODEL" >"${TMPDIR_LOCAL}/model.txt"
printf '%s' "$TURN2" >"${TMPDIR_LOCAL}/bench_turns.txt"
printf '0' >"${TMPDIR_LOCAL}/bench_threads.txt"
printf '%s' "$HARDWARE" >"${TMPDIR_LOCAL}/bench_hardware.txt"
printf '%s' "$GPU_LAYERS" >"${TMPDIR_LOCAL}/bench_gpu_layers.txt"
printf 'bench' >"${TMPDIR_LOCAL}/bench.flag"

WAIT_S=300
for run in $(seq 1 "$RUNS"); do
	echo "--- Run ${run} / ${RUNS} ---"
	# A marker left by the previous run would end the wait at once on that
	# run's row: both are deleted, and the launch is refused if either remains.
	console_headless_clear "KV bench result or completion marker" \
		"bench-kv-result.csv" "bench-kv-result.csv.done"
	# Clear the standard-bench knobs: run_kv_bench is passed bench_ctx, so an
	# --ctx sweep run just before this would silently hijack the KV bench's n_ctx.
	# bench_npredict / bench_maxlen do not reach run_kv_bench, but clear them too
	# so a KV run leaves the device in a known state for whatever runs next.
	remove "bench_ctx.txt"
	remove "bench_npredict.txt"
	remove "bench_maxlen.txt"
	remove "bench_ubatch.txt"
	remove "bench_kvq8.txt"
	# Append-only across restarts: clear it so the failure grep below sees only
	# this run (a stale DirectML error would otherwise be attributed to it).
	remove "xllama.log"

	# run_index: the device echoes it into the KV CSV so each repeat is individually
	# recoverable rather than pre-averaged (W1.1).
	printf '%d' "$run" >"${TMPDIR_LOCAL}/bench_run_index.txt"

	upload "$PROMPT_FILE" "prompt.txt"
	upload "${TMPDIR_LOCAL}/model.txt"
	upload "${TMPDIR_LOCAL}/bench_turns.txt"
	upload "${TMPDIR_LOCAL}/bench_threads.txt"
	upload "${TMPDIR_LOCAL}/bench_hardware.txt"
	upload "${TMPDIR_LOCAL}/bench_gpu_layers.txt"
	upload "${TMPDIR_LOCAL}/bench_run_index.txt"
	upload "${TMPDIR_LOCAL}/bench.flag"
	restart_app

	# run_kv_bench writes the marker after it closes the CSV. On a timeout the
	# shared wait prints the log tail (the interesting failure is DirectML
	# rejecting continuous decoding) and stops the app.
	done_file="${TMPDIR_LOCAL}/kv.csv"
	ok=0
	if console_headless_wait "bench-kv-result.csv.done" "${TMPDIR_LOCAL}/kv.done" "$WAIT_S" 10; then
		: >"$done_file"
		fetch "bench-kv-result.csv" "$done_file"
		if head -1 "$done_file" 2>/dev/null | grep -q '^model,'; then
			ok=1
		else
			echo "  bench-kv-result.csv.done arrived without a readable bench-kv-result.csv" >&2
		fi
	fi

	if ((ok == 1)); then
		row=$(tail -n +2 "$done_file" | head -1)
		echo "  Row: ${row}"
		if [[ -n "$OUT" ]]; then
			[[ -f "$OUT" ]] || head -1 "$done_file" >"$OUT"
			printf '%s\n' "$row" >>"$OUT"
		fi
	else
		echo "  TIMEOUT after ${WAIT_S}s — no bench-kv-result.csv" >&2
		exit 1
	fi
done

echo ""
echo "Done."
[[ -n "$OUT" ]] && column -s, -t "$OUT"
exit 0
