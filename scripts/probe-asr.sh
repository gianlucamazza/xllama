#!/usr/bin/env bash
# probe-asr.sh — run the asr.flag Whisper probe on the console (#555, card H16.6a).
#
# Uploads a GenAI-format Whisper export (built on the host with
# `python -m onnxruntime_genai.models.builder -m openai/whisper-base ...`) to
# LocalState\models\asr-probe, uploads WAV clips as asr-clip<N>.wav, runs the
# headless probe, fetches asr-result.json and scores it on the host
# (scripts/score-asr-probe.py: RTF from the local WAV durations, WER against
# optional references). On every exit it removes the clips, the result files and
# the model files it uploaded (unless --keep-model), puts back the knob files
# that were there before, and starts the app again if it was running.
#
# Every upload goes to the one folder models\asr-probe: Device Portal cannot
# delete a folder (DELETE on /api/filesystem/apps/folder answers 400
# "Missing fileName"), so a folder per model id would pile up empty
# directories. Files left there by an aborted run are deleted before the next
# upload. --model-id labels the result ("model" in the JSON, the default output
# name). With --skip-model-upload it names an existing folder under models\
# instead, such as a catalogue download.
#
# Prerequisites: CI MSVC package installed on Series S, console slot reserved.
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/probe-asr.sh --model-dir DIR --clips a.wav b.wav ... [--refs refs.json]
#       [--model-id ID] [--runs 1..8, default 4] [--language en] [--hint "words"] [--out result.json]
#       [--keep-model] [--skip-model-upload] [--timeout 1800] [--raw-out DIR]
# --raw-out DIR keeps asr-result.json and its marker byte for byte as the device
# wrote them. --out is a relabelled, re-serialised copy, and both device files
# are deleted at the end, so without it the bytes cannot be checked afterwards.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"

MODEL_DIR=""
MODEL_ID=""
REFS=""
RUNS=4
LANGUAGE=en
HINT=""
OUT=""
KEEP_MODEL=0
SKIP_UPLOAD=0
TIMEOUT_S=1800
RAW_OUT=""
CLIPS=()
MAX_CLIPS=16

while [[ $# -gt 0 ]]; do
	case "$1" in
	--model-dir)
		MODEL_DIR="$2"
		shift 2
		;;
	--model-id)
		MODEL_ID="$2"
		shift 2
		;;
	--refs)
		REFS="$2"
		shift 2
		;;
	--runs)
		RUNS="$2"
		shift 2
		;;
	--language)
		LANGUAGE="$2"
		shift 2
		;;
	--hint)
		HINT="$2"
		shift 2
		;;
	--out)
		OUT="$2"
		shift 2
		;;
	--timeout)
		TIMEOUT_S="$2"
		shift 2
		;;
	--raw-out)
		RAW_OUT="$2"
		shift 2
		;;
	--keep-model)
		KEEP_MODEL=1
		shift
		;;
	--skip-model-upload)
		SKIP_UPLOAD=1
		shift
		;;
	--clips)
		shift
		while [[ $# -gt 0 && "$1" != --* ]]; do
			CLIPS+=("$1")
			shift
		done
		;;
	-h | --help)
		sed -n '2,17p' "$0"
		exit 0
		;;
	*)
		echo "unknown: $1" >&2
		exit 2
		;;
	esac
done

# The probe reads asr_runs.txt in 1..8 (uwp/asr-probe.cpp) and silently uses
# its default of 4 for anything else, so a larger --runs would measure fewer
# runs than asked. Refuse it here; repeat a clip in --clips for more samples.
[[ "$RUNS" =~ ^[1-8]$ ]] || {
	echo "--runs must be 1..8 (the probe's range); repeat the clip in --clips for more runs" >&2
	exit 2
}
[[ -n "$MODEL_ID" || -n "$MODEL_DIR" ]] || {
	echo "--model-dir (or --model-id with --skip-model-upload) is required" >&2
	exit 2
}
MODEL_ID="${MODEL_ID:-$(basename "${MODEL_DIR%/}")}"
[[ "$MODEL_ID" =~ ^[A-Za-z0-9._-]+$ ]] || {
	echo "model id must be a plain directory name: $MODEL_ID" >&2
	exit 2
}
((${#CLIPS[@]} > 0 && ${#CLIPS[@]} <= MAX_CLIPS)) || {
	echo "--clips needs 1..${MAX_CLIPS} WAV files" >&2
	exit 2
}
PROBE_DIR=asr-probe
REMOTE_DIR="$MODEL_ID"
((SKIP_UPLOAD == 0)) && REMOTE_DIR="$PROBE_DIR"
if ((SKIP_UPLOAD == 0)); then
	[[ -f "$MODEL_DIR/genai_config.json" && -f "$MODEL_DIR/audio_processor_config.json" ]] || {
		echo "not a GenAI Whisper export: $MODEL_DIR" >&2
		exit 2
	}
fi
OUT="${OUT:-asr-result-${MODEL_ID}.json}"

: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"
PFN=$("$DEPLOY" pfn 2>/dev/null || true)
[[ -n "$PFN" ]] || {
	echo "xllama not installed on console" >&2
	exit 1
}

TMP=$(mktemp -d)

upload_local() { # <local> <remote-name>
	"$DEPLOY" upload-file "$1" "$PFN" "" "$2" >/dev/null
}
delete_local() { # <remote-name>
	"$DEPLOY" delete-file "$PFN" "$1" >/dev/null 2>&1 || true
}

# The probe replaces the UI process with one that exits, and this script writes
# knob files another run may have left on purpose. Remember the app and the
# knobs before touching anything; on every exit, a timeout included, remove
# what this run uploaded, put the knobs back and start the app again if it was
# running (#1084).
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-app-state.sh"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/console-localstate-restore.sh"
console_app_state_capture "$DEPLOY" "$PFN"
MODEL_UPLOADED=0

# shellcheck disable=SC2329 # called from the EXIT trap
cleanup() {
	"$DEPLOY" stop-app >/dev/null || true
	local i f
	for ((i = 0; i < MAX_CLIPS; i++)); do
		delete_local "asr-clip$i.wav"
	done
	delete_local asr.flag
	delete_local asr-result.json
	delete_local asr-result.json.done
	if ((MODEL_UPLOADED == 1 && KEEP_MODEL == 0)); then
		for f in "$MODEL_DIR"/*; do
			[[ -f "$f" ]] && "$DEPLOY" delete-file "$PFN" "$(basename "$f")" "models\\$PROBE_DIR" \
				>/dev/null 2>&1 || true
		done
		echo "Removed LocalState\\models\\$PROBE_DIR files (the folder stays for the next run)"
	fi
	localstate_restore || true
	rm -rf "$TMP"
}
trap 'console_app_state_finish "$?" cleanup' EXIT
localstate_remember "$DEPLOY" "$PFN" "$TMP" asr_model.txt asr_runs.txt asr_language.txt asr_hint.txt

"$DEPLOY" stop-app >/dev/null || true
sleep 1

# WDP cannot upload into an empty LocalState after a fresh install; seed it by
# launching once (same dance as probe-mic.sh).
printf '%s' "$REMOTE_DIR" >"$TMP/asr_model.txt"
if ! upload_local "$TMP/asr_model.txt" asr_model.txt 2>/dev/null; then
	echo "  (upload failed — seeding LocalState via one UI launch...)"
	"$DEPLOY" start-app || true
	sleep 8
	"$DEPLOY" stop-app || true
	sleep 2
	upload_local "$TMP/asr_model.txt" asr_model.txt
fi
printf '%s' "$RUNS" >"$TMP/asr_runs.txt"
upload_local "$TMP/asr_runs.txt" asr_runs.txt
printf '%s' "$LANGUAGE" >"$TMP/asr_language.txt"
upload_local "$TMP/asr_language.txt" asr_language.txt
# An earlier run's hint must not leak into this one.
delete_local asr_hint.txt
if [[ -n "$HINT" ]]; then
	printf '%s' "$HINT" >"$TMP/asr_hint.txt"
	upload_local "$TMP/asr_hint.txt" asr_hint.txt
fi

if ((SKIP_UPLOAD == 0)); then
	# An aborted run can leave another export's files here (e.g. a stale
	# decoder.onnx.data next to a merged decoder.onnx).
	while read -r stale; do
		[[ -n "$stale" ]] && "$DEPLOY" delete-file "$PFN" "$stale" "models\\$PROBE_DIR" >/dev/null 2>&1 || true
	done < <("$DEPLOY" list-localstate "$PFN" "models\\$PROBE_DIR" 2>/dev/null |
		python3 -c 'import json, sys
try:
    items = json.load(sys.stdin).get("Items", [])
except ValueError:
    items = []
for item in items:
    if item.get("Type") == 32:
        print(item["Name"])')
	echo "Uploading $MODEL_DIR -> LocalState\\models\\$PROBE_DIR ($MODEL_ID) ..."
	MODEL_UPLOADED=1
	"$DEPLOY" upload-dir "$MODEL_DIR" "$PFN" "models\\$PROBE_DIR"
fi

# Stale clips from an earlier run would be picked up after ours.
for ((i = 0; i < MAX_CLIPS; i++)); do
	delete_local "asr-clip$i.wav"
done
delete_local asr-result.json
delete_local asr-result.json.done
for i in "${!CLIPS[@]}"; do
	echo "Uploading ${CLIPS[$i]} -> asr-clip$i.wav"
	upload_local "${CLIPS[$i]}" "asr-clip$i.wav"
done

: >"$TMP/asr.flag"
upload_local "$TMP/asr.flag" asr.flag
"$DEPLOY" start-app
echo "Waiting for asr-result.json.done (timeout ${TIMEOUT_S}s) ..."
deadline=$((SECONDS + TIMEOUT_S))
while ((SECONDS < deadline)); do
	if "$DEPLOY" fetch-file "$PFN" "asr-result.json.done" "$TMP/done" 2>/dev/null; then
		break
	fi
	sleep 5
done
if [[ ! -f "$TMP/done" ]]; then
	# The probe writes its marker on every exit path, so a missing marker is a
	# dead process (uwp-constraints.md §10c), not an ASR verdict.
	echo "timeout waiting for asr-result.json.done — the process died or hung" >&2
	"$DEPLOY" get-log 2>&1 | grep '\[xllama\] asr' | tail -20 || true
	exit 1
fi
"$DEPLOY" fetch-file "$PFN" "asr-result.json" "$TMP/asr-result.json"
if [[ -n "$RAW_OUT" ]]; then
	mkdir -p "$RAW_OUT"
	cp "$TMP/asr-result.json" "$RAW_OUT/asr-result.json"
	cp "$TMP/done" "$RAW_OUT/asr-result.json.done"
fi
mkdir -p "$(dirname "$OUT")"
# The app reports the folder it loaded; label the result with the model id.
python3 -c 'import json, sys
result = json.load(open(sys.argv[1]))
result["model"] = sys.argv[2]
json.dump(result, open(sys.argv[3], "w"), indent=1)' "$TMP/asr-result.json" "$MODEL_ID" "$OUT"
echo "Wrote $OUT ($(cat "$TMP/done"))"

score_args=("$OUT" --clips "${CLIPS[@]}" --out "${OUT%.json}.scored.json")
[[ -n "$REFS" ]] && score_args+=(--refs "$REFS")
python3 "${SCRIPT_DIR}/score-asr-probe.py" "${score_args[@]}"
