#!/usr/bin/env bash
# #522: LFM3-1.7B against qwen3-1.7b, Series S time-to-answer at equal accuracy
# (owner decision on #981). Rule preregistered on the issue:
# https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7360541840
#
#   both thinking on (chat_template_kwargs.enable_thinking), LAN API, streamed,
#   max_tokens 1024, reasoning_budget_tokens 512 (qwen3) / 768 (LFM3), temperature 0,
#   seed 42; the first 50 frozen GSM8K items in blocks of 10, models alternating,
#   one untimed warm-up per block. ENTER only if LFM3's median time-to-answer is
#   >= 15 % lower, LFM3 correct >= qwen3 correct - 3, LFM3 peak WorkingSet
#   <= 3584 MiB, and all 100 timed requests are 200 without a stream error.
#
# No install (the console runs 1.12.0.3592 or later). LFM3 comes in through a
# LocalState manifest override plus an upload of the hash-checked GGUF; both
# are removed at the end, with LocalState restored and the owner files checked.
#
# Usage: source ~/.config/xllama/xbox-env; ./slot.sh
set -uo pipefail
# shellcheck disable=SC1090
source ~/.config/xllama/xbox-env
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"

D=$HOME/.cache/xllama-runs/2026-12-03-lfm3-522
CM=$HOME/.cache/xllama-wt/console-main # console scripts from a main worktree
GGUF_LOCAL=$HOME/.cache/xllama-host-models/522/LFM3-1.7B-QAD-Q4_0.gguf
LFM3=lfm3-1.7b
QWEN=qwen3-1.7b
MODEL_DIR="models\\${LFM3}"
MIN_REV=3592
DEPLOY=$CM/scripts/deploy.sh

cd "$CM" || exit 1
exec > >(tee -a "$D/slot.log") 2>&1
log() { echo "[$(date +%T)] $*"; }
h() { python3 -I "$D/slot_helpers.py" "$@"; }
stop() {
	log "STOP: $*"
	exit 1
}
# shellcheck disable=SC1091
source "$CM/scripts/lan-api-defaults.sh"
# shellcheck disable=SC1091
source "$CM/scripts/wdp-curl-auth.sh"
wdp_setup_curl_auth "${WDP_CURL_TIME_LIMIT[@]}"
BASE_URL=$(wdp_base_url)
API_URL="http://${XBOX_IP}:${API_PORT}"
mkdir -p "$D/req" "$D/timed"
log "=== slot start $(date -u +%FT%TZ) ==="

# ---------------------------------------------------------------- package (no install)
PFN=$("$DEPLOY" pfn 2>/dev/null)
REV=$(sed -E 's/^[^_]+_[0-9]+\.[0-9]+\.[0-9]+\.([0-9]+)_.*/\1/' <<<"$PFN")
log "installed $PFN (rev $REV)"
[[ "$REV" =~ ^[0-9]+$ ]] || stop "cannot read the installed revision from $PFN"
((REV >= MIN_REV)) || stop "installed revision $REV is below $MIN_REV"
# shellcheck disable=SC2001
FAMILY=$(sed 's/_[0-9][0-9.]*_[^_]*__/_/' <<<"$PFN")
log "local GGUF sha256 ..."
echo "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452  $GGUF_LOCAL" | sha256sum -c - ||
	stop "local LFM3 GGUF does not match the pinned sha256"
h items "$CM" "$D/items.jsonl" >/dev/null || stop "GSM8K items unavailable (run eval-standard-generative.py --fetch)"

# ---------------------------------------------------------------- owner state
owner_sha() { # $1 pfn $2 out $3 walk $4 keep-dir (raw copies)
	local dir="$4" rel name sub
	mkdir -p "$dir"
	: >"$2"
	grep -E '^(chats\\.*|index\.json|training\\samples\.jsonl|training\\job\.json|settings\.json|model\.txt|api\.flag|api-port\.txt|prompt\.txt|[a-z]*-out\.[a-z]*)	' "$3" |
		cut -f1 | while read -r rel; do
		name=${rel##*\\}
		sub=""
		[[ "$rel" == *\\* ]] && sub=${rel%\\*}
		if "$DEPLOY" fetch-file "$1" "$name" "$dir/$name" "$sub" >/dev/null 2>&1; then
			printf '%s  %s\n' "$(sha256sum "$dir/$name" | cut -d' ' -f1)" "$rel" >>"$2"
		else
			printf 'FETCH-FAILED  %s\n' "$rel" >>"$2"
		fi
	done
}
state_sha() { # $1 tag
	python3 -I "$D/walk.py" "$DEPLOY" "$PFN" >"$D/walk-$1.tsv" || return 1
	owner_sha "$PFN" "$D/sha-$1.txt" "$D/walk-$1.tsv" "$D/raw-$1"
}
"$DEPLOY" list-dumps >"$D/dumps-before.txt" 2>&1
state_sha 0-before || stop "LocalState listing failed"
grep -q FETCH-FAILED "$D/sha-0-before.txt" && stop "an owner file could not be copied before the run"
log "owner files: $(wc -l <"$D/sha-0-before.txt")"
grep -qF "${MODEL_DIR}\\" "$D/walk-0-before.tsv" && stop "models\\lfm3-1.7b already exists; not overwriting it"

# ---------------------------------------------------------------- cleanup
SAMPLER_PID=""
PULLED=()
# shellcheck disable=SC1091
source "$CM/scripts/console-localstate-restore.sh"
delete_dir_files() { # $1 LocalState subdir: delete every file, then confirm it is empty
	local f left
	while IFS= read -r f; do
		[[ -n "$f" ]] && "$DEPLOY" delete-file "$PFN" "$f" "$1" >/dev/null 2>&1
	done < <("$DEPLOY" list-localstate "$PFN" "$1" 2>/dev/null |
		jq -r '.Items[]? | select(.Type != 16) | .Name')
	left=$("$DEPLOY" list-localstate "$PFN" "$1" 2>/dev/null | jq '[.Items[]?] | length')
	log "$1 after delete: ${left:-unreadable} item(s)"
	[[ "$left" == 0 ]]
}
MODEL_GONE=NA
RESTORED=NA
CLEANED=0
# shellcheck disable=SC2329 # invoked from the EXIT trap and at the end
cleanup() {
	((CLEANED)) && return 0
	CLEANED=1
	[[ -n "$SAMPLER_PID" ]] && kill "$SAMPLER_PID" 2>/dev/null
	"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
	sleep 3
	if delete_dir_files "$MODEL_DIR"; then MODEL_GONE=PASS; else MODEL_GONE=FAIL; fi
	local m
	for m in "${PULLED[@]}"; do
		delete_dir_files "models\\$m" || MODEL_GONE=FAIL
	done
	if localstate_restore; then RESTORED=PASS; else RESTORED=FAIL; fi
	log "localstate restored: $RESTORED; LFM3 files removed: $MODEL_GONE"
}
trap cleanup EXIT

# ---------------------------------------------------------------- provision
localstate_remember "$DEPLOY" "$PFN" "$D" manifest.json model.txt api.flag api-port.txt ||
	stop "localstate_remember failed"
existing=""
[[ -f "$D/localstate-original/manifest.json" ]] && existing="$D/localstate-original/manifest.json"
h merge-manifest "$existing" "$D/manifest.json" || stop "manifest merge failed"
"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
sleep 3
"$DEPLOY" upload-file "$D/manifest.json" "$PFN" >/dev/null || stop "override upload failed"
"$DEPLOY" mkdir-localstate "$PFN" "$MODEL_DIR" >/dev/null 2>&1
log "uploading the GGUF (1.05 GB) ..."
"$DEPLOY" upload-file "$GGUF_LOCAL" "$PFN" "$MODEL_DIR" LFM3-1.7B-QAD-Q4_0.gguf >/dev/null ||
	stop "GGUF upload failed"
"$DEPLOY" list-localstate "$PFN" "$MODEL_DIR" >"$D/model-dir.json"
SIZE=$(jq -r '.Items[]? | select(.Name=="LFM3-1.7B-QAD-Q4_0.gguf") | .FileSize' "$D/model-dir.json")
[[ "$SIZE" == 1049615680 ]] || stop "uploaded size ${SIZE:-none}, expected 1049615680"
# The API on, default port, and nothing preloaded by the console app.
printf 'enabled' >"$D/api.flag"
"$DEPLOY" upload-file "$D/api.flag" "$PFN" >/dev/null || stop "api.flag upload failed"
"$DEPLOY" delete-file "$PFN" model.txt >/dev/null 2>&1
"$DEPLOY" delete-file "$PFN" api-port.txt >/dev/null 2>&1

# ---------------------------------------------------------------- start + preconditions
wait_health() { # $1 out file
	local i
	for ((i = 0; i < 40; i++)); do
		[[ "$(curl -sS -m 5 -o "$1" -w '%{http_code}' "$API_URL/health" 2>/dev/null)" == 200 ]] && return 0
		sleep 3
	done
	return 1
}
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1
wait_health "$D/health-start.json" || stop "/health did not answer"
jq -e '.capabilities.reasoning_budget == true and .capabilities.reasoning_control == true' \
	"$D/health-start.json" >/dev/null || stop "/health lacks reasoning_budget or reasoning_control"
LLAMA=$(jq -r '.runtime.llama_cpp // ""' "$D/health-start.json")
[[ "$LLAMA" == 8642541* ]] || stop "llama.cpp $LLAMA is not v0.8.0 (8642541)"
curl -sS -m 30 "$API_URL/v1/models" >"$D/v1-models.json"
h models-has "$D/v1-models.json" "$LFM3" reasoning_control reasoning_budget ||
	stop "/v1/models does not list $LFM3 with reasoning_control and reasoning_budget"
if ! h models-has "$D/v1-models.json" "$QWEN" reasoning_control reasoning_budget; then
	log "$QWEN not installed: pulling it (removed again at the end)"
	curl -sS -m 1800 -o "$D/pull-qwen.json" -H 'Content-Type: application/json' \
		-d "{\"model\":\"$QWEN\",\"stream\":false}" "$API_URL/api/pull" || stop "pull failed"
	PULLED+=("$QWEN")
	curl -sS -m 30 "$API_URL/v1/models" >"$D/v1-models.json"
	h models-has "$D/v1-models.json" "$QWEN" reasoning_control reasoning_budget ||
		stop "$QWEN still not listed with reasoning_control and reasoning_budget"
fi
WARM="What is 6 * 7? End with a line of the form \"Answer: <number>\"."
for m in "$QWEN" "$LFM3"; do
	b=512
	[[ "$m" == "$LFM3" ]] && b=768
	h request "$API_URL" "$m" "$WARM" "$b" 1024 "$D/req/probe-$m" || true
	h probe-ok "$D/req/probe-$m.result.json" ||
		stop "probe on $m: no reasoning_content or not 200 (thinking could not be enabled)"
	log "probe $m: thinking on, $(jq -c '{time_to_answer_s, decode_tok_s, finish_reason}' "$D/req/probe-$m.result.json")"
done

# ---------------------------------------------------------------- timed blocks
(
	while true; do
		curl "${CURL_AUTH[@]}" --max-time 3 "${BASE_URL}/api/resourcemanager/processes" 2>/dev/null |
			h sample "$FAMILY" >>"$D/samples.tsv"
		sleep 1
	done
) &
SAMPLER_PID=$!
: >"$D/windows.txt"
mapfile -t KEYS < <(jq -r .key "$D/items.jsonl")
mapfile -t PROMPTS < <(jq -c .prompt "$D/items.jsonl")
for ((blk = 0; blk < 5; blk++)); do
	for m in "$QWEN" "$LFM3"; do
		b=512
		[[ "$m" == "$LFM3" ]] && b=768
		h request "$API_URL" "$m" "$WARM" "$b" 1024 "$D/req/warm-$blk-$m" >/dev/null || true
		for ((i = blk * 10; i < blk * 10 + 10; i++)); do
			key=${KEYS[$i]}
			prompt=$(jq -r . <<<"${PROMPTS[$i]}")
			stem="$D/timed/$(printf '%02d' "$i")-$m-$key"
			r=$(h request "$API_URL" "$m" "$prompt" "$b" 1024 "$stem")
			s=$(h score "$CM" "$D/items.jsonl" "$stem.result.json" "$key")
			jq -r '"\(.model) \(.t0) \(.t_end)"' "$stem.result.json" >>"$D/windows.txt"
			log "block $blk $m item $i key $key: $r $s"
		done
	done
done
kill "$SAMPLER_PID" 2>/dev/null
SAMPLER_PID=""
PEAKS=$(printf '{"%s":%s,"%s":%s}' "$QWEN" "$(h peak "$D/samples.tsv" "$D/windows.txt" "$QWEN")" \
	"$LFM3" "$(h peak "$D/samples.tsv" "$D/windows.txt" "$LFM3")")
h decide "$D/timed" "$PEAKS" >"$D/decision.json"

# ---------------------------------------------------------------- teardown
cleanup
"$CM/scripts/console-ensure-running.sh" 2>&1 | tail -1
curl -sS -m 5 -o "$D/health-final.json" -w 'final /health %{http_code}\n' "$API_URL/health" ||
	echo "final /health: no answer (the API is off unless api.flag was on before the slot)"
"$DEPLOY" list-dumps >"$D/dumps-after.txt" 2>&1
if diff -q "$D/dumps-before.txt" "$D/dumps-after.txt" >/dev/null; then DUMPS=PASS; else
	DUMPS=FAIL
	diff "$D/dumps-before.txt" "$D/dumps-after.txt" | head -10
fi
state_sha 9-after
if diff -q "$D/sha-0-before.txt" "$D/sha-9-after.txt" >/dev/null; then OWNER=PASS; else
	OWNER=FAIL
	diff "$D/sha-0-before.txt" "$D/sha-9-after.txt" | head -10
fi
filt() { grep -vE '(xllama\.log|-capabilities\.json|\.done	|disclaimer\.accepted)' "$1" | cut -f1 | sort; }
if diff <(filt "$D/walk-0-before.tsv") <(filt "$D/walk-9-after.tsv") >"$D/walk-diff.txt"; then WALK=PASS; else WALK=FAIL; fi

# ---------------------------------------------------------------- verdict
q() { jq -r "$1" "$D/decision.json"; }
yn() { if [[ "$1" == true ]]; then echo PASS; else echo FAIL; fi; }
echo
echo "================ #522 LFM3 vs qwen3-1.7b, Series S — $(date -u +%FT%TZ) — $PFN"
printf '%-12s %8s %8s %8s %10s %9s %9s %9s\n' model passed length errors median_s p90_s tok_s peak_mib
for m in "$QWEN" "$LFM3"; do
	printf '%-12s %8s %8s %8s %10s %9s %9s %9s\n' "$m" \
		"$(q ".per_model[\"$m\"].passed")/50" "$(q ".per_model[\"$m\"].length")" \
		"$(q ".per_model[\"$m\"].errors")" "$(q ".per_model[\"$m\"].median_tta_s")" \
		"$(q ".per_model[\"$m\"].p90_tta_s")" "$(q ".per_model[\"$m\"].median_decode_tok_s")" \
		"$(q ".per_model[\"$m\"].peak_ws_mib")"
done
printf '%-52s %s\n' "rule" "verdict"
printf '%-52s %s\n' "100 timed requests complete, all 200, no stream error" "$(yn "$(q '.rules.complete_no_errors')")"
printf '%-52s %s\n' "LFM3 median time-to-answer >= 15 % lower (ratio $(q .speed_ratio))" \
	"$(yn "$(q '.rules.speed_lfm3_median_tta_at_least_15pct_lower')")"
printf '%-52s %s\n' "LFM3 correct >= qwen3 correct - 3" "$(yn "$(q '.rules.accuracy_lfm3_ge_qwen3_minus_3')")"
printf '%-52s %s\n' "LFM3 peak WorkingSet <= 3584 MiB" "$(yn "$(q '.rules.lfm3_peak_ws_le_3584')")"
printf '%-52s %s\n' "console: LocalState restored" "$RESTORED"
printf '%-52s %s\n' "console: LFM3 (and any pulled model) removed" "$MODEL_GONE"
printf '%-52s %s\n' "console: owner sha256 identical" "$OWNER"
printf '%-52s %s\n' "console: LocalState walk identical" "$WALK"
printf '%-52s %s\n' "console: no new crash dump" "$DUMPS"
echo "DECISION (preregistered rule): $(q .decision)"
