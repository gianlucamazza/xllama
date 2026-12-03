#!/usr/bin/env bash
# PR #1124 (Refs #522, #981): the ONE Series S slot after n_predict 1792 —
# the final /api/pull check of the new package, plus the n_ctx 4096 probe
# preregistered at https://github.com/gianlucamazza/xllama/pull/1124#issuecomment-7365486831
#
#   1. the PR's newest successful build-uwp package installed in place (head check)
#   2. POST /api/pull lfm3-1.7b: "success", GGUF + LICENSE at manifest sizes (.complete
#      ignored); /api/ps settled before; loading record and /api/ps change reported
#   3. /v1/models: reasoning, reasoning_control, reasoning_budget true; n_ctx 2048
#   4. one chat completion with no reasoning field returns reasoning_content
#   5. control (reported only): the 3-turn conversation at the catalogue n_ctx 2048
#   6. probe: a LocalState override of the same entry with n_ctx 4096 (files already
#      pulled), restart, /v1/models n_ctx 4096; item 93 at max_tokens 1792 (long reply)
#      and the 3-turn conversation. Bars: peak WorkingSet <= 3584 MiB; every probe
#      request 200 and stop/length; prompt_tokens grow and keep both answers; no
#      "api: dropped" log line during the probe; no new dump
#   7. owner files identical by sha256 and walk; pulled files and override removed;
#      LocalState restored; app running
#
# Usage: ./lfm3-final.sh   (reads ~/.config/xllama/xbox-env)
set -uo pipefail
# shellcheck disable=SC1090
source ~/.config/xllama/xbox-env
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"

D=$HOME/.cache/xllama-runs/2026-12-03-manifest-pulls/lfm3-final
HERE=$HOME/.cache/xllama-runs/2026-12-03-manifest-pulls
PROBE=$HOME/.cache/xllama-runs/2026-12-03-lfm3-522 # items.jsonl + walk.py of the #522 run
WT=$HOME/.cache/xllama-wt/lfm3-catalogue           # the PR worktree: its manifest
CM=$HOME/.cache/xllama-wt/console-main             # console scripts from a main worktree
PR=1124
BRANCH=feat/lfm3-catalogue
MODEL=lfm3-1.7b
GATE_MIB=3584
c() { python3 -I "$HERE/lfm3_conv.py" "$@"; }
MODEL_DIR="models\\${MODEL}"
DEPLOY=$CM/scripts/deploy.sh

mkdir -p "$D"
cd "$CM" || exit 1
exec > >(tee -a "$D/slot.log") 2>&1
log() { echo "[$(date +%T)] $*"; }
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
export WDP_CURL_MAX_TIME=600 # xllama.log is large
API_URL="http://${XBOX_IP}:${API_PORT}"
rm -rf "$D/req"
mkdir -p "$D/req" "$D/pkg"
[[ -f "$PROBE/items.jsonl" && -f "$PROBE/walk.py" ]] || stop "items.jsonl or walk.py missing in $PROBE"

# ---------------------------------------------------------------- 1 package
HEAD=$(gh pr view "$PR" --json headRefOid -q .headRefOid) || stop "cannot read PR head"
[[ "$(git -C "$WT" rev-parse HEAD)" == "$HEAD" ]] ||
	stop "PR worktree $WT is at $(git -C "$WT" rev-parse --short HEAD), not the PR head $HEAD"
# The manifest sizes the pull must produce, from the PR head.
jq -r --arg m "$MODEL" '.models[] | select(.name == $m) | .files[] | "\(.filename)\t\(.approx_bytes)"' \
	"$WT/uwp/models/manifest.json" >"$D/want-files.tsv"
[[ -s "$D/want-files.tsv" ]] || stop "$MODEL is not in the PR manifest"
gh run list --workflow build-uwp.yml --branch "$BRANCH" --limit 30 \
	--json databaseId,headSha,conclusion,number >"$D/runs.json" || stop "gh run list failed"
RUN=$(jq -c --arg h "$HEAD" '[.[] | select(.conclusion=="success" and .headSha==$h)] | sort_by(.number) | last' "$D/runs.json")
[[ "$RUN" != null && -n "$RUN" ]] || stop "no successful build-uwp run on the PR head $HEAD"
RUN_ID=$(jq -r .databaseId <<<"$RUN")
RUN_NO=$(jq -r .number <<<"$RUN")
OLD=$("$DEPLOY" pfn 2>/dev/null)
OLD_REV=$(sed -E 's/^[^_]+_[0-9]+\.[0-9]+\.[0-9]+\.([0-9]+)_.*/\1/' <<<"$OLD")
log "PR head=$HEAD run=$RUN_ID number=$RUN_NO installed=$OLD (rev $OLD_REV)"
[[ "$OLD_REV" =~ ^[0-9]+$ ]] || stop "cannot read the installed revision from $OLD"
if ((RUN_NO == OLD_REV)); then
	INSTALL="skipped (run $RUN_NO already installed)"
elif ((RUN_NO > OLD_REV)); then
	rm -rf "$D/pkg" && mkdir -p "$D/pkg"
	gh run download "$RUN_ID" -n xllama-appx -D "$D/pkg" || stop "artifact download failed"
	MSIX=$(find "$D/pkg" -name '*.msix' -o -name '*.msixbundle' | head -1)
	[[ -n "$MSIX" ]] || stop "no msix in the artifact"
	log "install in place: $MSIX"
	"$DEPLOY" "$MSIX" | tail -2
	INSTALL="installed run $RUN_NO in place"
else
	stop "run number $RUN_NO is below the installed revision $OLD_REV"
fi
PFN=$("$DEPLOY" pfn 2>/dev/null)
[[ "$PFN" == *".${RUN_NO}_"* ]] || stop "installed $PFN is not revision $RUN_NO"
log "package: $INSTALL; pfn=$PFN"
# shellcheck disable=SC2001
FAMILY=$(sed 's/_[0-9][0-9.]*_[^_]*__/_/' <<<"$PFN")

# ---------------------------------------------------------------- owner state
owner_sha() { # $1 pfn $2 out $3 walk $4 keep-dir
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
	python3 -I "$PROBE/walk.py" "$DEPLOY" "$PFN" >"$D/walk-$1.tsv" || return 1
	owner_sha "$PFN" "$D/sha-$1.txt" "$D/walk-$1.tsv" "$D/raw-$1"
}
"$DEPLOY" list-dumps >"$D/dumps-before.txt" 2>&1
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1 || true
sleep 20
state_sha 0-before || stop "LocalState listing failed"
log "owner files: $(wc -l <"$D/sha-0-before.txt")"
grep -q "^models\\\\${MODEL}\\\\" "$D/walk-0-before.tsv" &&
	stop "$MODEL_DIR already exists before the pull; not touching it"

# ---------------------------------------------------------------- cleanup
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
CLEANED=0
MODEL_GONE=NA
RESTORED=NA
# shellcheck disable=SC2329 # invoked from the EXIT trap and at the end
cleanup() {
	((CLEANED)) && return 0
	CLEANED=1
	"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
	sleep 3
	[[ -n "${SAMPLER_PID:-}" ]] && kill "$SAMPLER_PID" 2>/dev/null
	if delete_dir_files "$MODEL_DIR"; then MODEL_GONE=PASS; else MODEL_GONE=FAIL; fi
	if localstate_restore; then RESTORED=PASS; else RESTORED=FAIL; fi
	log "localstate restored: $RESTORED; pulled files removed: $MODEL_GONE"
}
trap cleanup EXIT
localstate_remember "$DEPLOY" "$PFN" "$D" manifest.json model.txt api.flag api-port.txt ||
	stop "localstate_remember failed"
# A LocalState override with this id would shadow the bundled entry and /api/pull would refuse it.
if [[ -f "$D/localstate-original/manifest.json" ]] &&
	jq -e --arg m "$MODEL" '(.models // .)[]? | select(.name == $m)' \
		"$D/localstate-original/manifest.json" >/dev/null 2>&1; then
	stop "the LocalState manifest override names $MODEL"
fi
printf 'enabled' >"$D/api.flag"
"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
sleep 3
"$DEPLOY" upload-file "$D/api.flag" "$PFN" >/dev/null || stop "api.flag upload failed"
"$DEPLOY" delete-file "$PFN" api-port.txt >/dev/null 2>&1 # default port

# ---------------------------------------------------------------- helpers
wait_health() { # $1 out file
	local i
	for ((i = 0; i < 40; i++)); do
		[[ "$(curl -sS -m 5 -o "$1" -w '%{http_code}' "$API_URL/health" 2>/dev/null)" == 200 ]] && return 0
		sleep 3
	done
	return 1
}
N=0
NON200=0
api() { # $1 tag $2 method $3 path [$4 body file]
	local base code
	N=$((N + 1))
	base=$(printf '%s/req/%03d-%s' "$D" "$N" "$1")
	LAST="$base"
	if [[ $# -ge 4 ]]; then
		cp "$4" "$base.request.json"
		code=$(curl -sS -m 1800 -o "$base.response.json" -w '%{http_code}' -X "$2" \
			-H 'Content-Type: application/json' --data-binary "@$4" "$API_URL$3" || echo 000)
	else
		code=$(curl -sS -m 120 -o "$base.response.json" -w '%{http_code}' -X "$2" \
			"$API_URL$3" || echo 000)
	fi
	echo "$code $2 $3" >"$base.status"
	LAST_CODE=$code
	[[ "$code" == 200 ]] || NON200=$((NON200 + 1))
}
ps_names() { # $1 /api/ps response
	jq -r '[.models[]? | (.name // .model)] | if length == 0 then "none" else join(",") end' "$1" 2>/dev/null ||
		echo unreadable
}

# ---------------------------------------------------------------- 2 pull
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1
wait_health "$D/health-start.json" || stop "/health did not answer"
CAP=$(jq -r '.capabilities.reasoning_budget' "$D/health-start.json")
log "health: capabilities.reasoning_budget=$CAP"
api catalog GET /api/catalog
PULLABLE=$(jq -r --arg m "$MODEL" '.data[]? | select(.id == $m) | .pullable' "$LAST.response.json")
log "/api/catalog $MODEL pullable=${PULLABLE:-absent}"
# /api/ps answers 503 while the app preloads its chat model after a start: wait for
# a 200 and two equal readings, so the "before" snapshot is the settled resident set.
prev=""
for _ in $(seq 60); do
	api ps-before GET /api/ps
	if [[ "$LAST_CODE" == 200 ]]; then
		cur=$(ps_names "$LAST.response.json")
		[[ -n "$prev" && "$cur" == "$prev" ]] && break
		prev=$cur
	fi
	sleep 3
done
PS_BEFORE=$(ps_names "$LAST.response.json")
printf '{"model":"%s","stream":true}' "$MODEL" >"$D/pull.json"
T0=$(date +%s)
api pull POST /api/pull "$D/pull.json"
PULL_S=$(($(date +%s) - T0))
PULL_CODE=$LAST_CODE
cp "$LAST.response.json" "$D/pull.ndjson"
# The NDJSON statuses in order; the last must be "success". A chat model may be loaded by
# the pull ("loading model"): reported, not judged.
jq -r '.status // ("error: " + (.error // "?"))' "$D/pull.ndjson" 2>/dev/null | uniq >"$D/pull-statuses.txt"
LAST_STATUS=$(tail -1 "$D/pull-statuses.txt")
if grep -qx 'loading model' "$D/pull-statuses.txt"; then LOADING=yes; else LOADING=no; fi
api ps-after GET /api/ps
PS_AFTER=$(ps_names "$LAST.response.json")
log "pull: HTTP $PULL_CODE in ${PULL_S}s; statuses: $(paste -sd'|' "$D/pull-statuses.txt" | cut -c1-200); loading=$LOADING; /api/ps $PS_BEFORE -> $PS_AFTER"
"$DEPLOY" list-localstate "$PFN" "$MODEL_DIR" >"$D/model-dir.json"
# .complete is the downloader's own completion marker, not a manifest file.
jq -r '.Items[]? | select(.Type != 16) | select(.Name != ".complete") | "\(.Name)\t\(.FileSize)"' "$D/model-dir.json" | sort >"$D/have-files.tsv"
log "model dir: $(paste -sd' ' "$D/have-files.tsv")"
if diff <(sort "$D/want-files.tsv") "$D/have-files.tsv" >"$D/files-diff.txt"; then SIZES=PASS; else SIZES=FAIL; fi
c2=FAIL
[[ "$PULL_CODE" == 200 && "$LAST_STATUS" == success && "$SIZES" == PASS ]] && c2=PASS

# ---------------------------------------------------------------- 3 listing
api models GET /v1/models
if jq -e --arg m "$MODEL" '.data[] | select(.id == $m and .n_ctx == 2048 and .capabilities.reasoning == true
	and .capabilities.reasoning_control == true and .capabilities.reasoning_budget == true)' \
	"$LAST.response.json" >/dev/null 2>&1; then c3=PASS; else c3=FAIL; fi
CAPS=$(jq -c --arg m "$MODEL" '.data[] | select(.id == $m) | .capabilities' "$LAST.response.json" 2>/dev/null)

# ---------------------------------------------------------------- 4 one chat completion, thinking by default
jq -n --arg m "$MODEL" '{model: $m, max_tokens: 512, temperature: 0, seed: 42, stream: false,
	messages: [{role: "user", content: "What is 6 * 7? End with a line of the form \"Answer: <number>\"."}]}' \
	>"$D/chat.json"
api chat POST /v1/chat/completions "$D/chat.json"
CHAT=$(jq -r '"HTTP ok; reasoning_content \(.choices[0].message.reasoning_content // "" | length) chars; content \(.choices[0].message.content // "" | gsub("\n"; " ") | .[0:60]); finish \(.choices[0].finish_reason); reasoning_tokens \(.usage.completion_tokens_details.reasoning_tokens)"' \
	"$LAST.response.json" 2>/dev/null)
c4=FAIL
[[ "$LAST_CODE" == 200 ]] && jq -e '(.choices[0].message.reasoning_content // "" | length) > 0
	and (.choices[0].message.content // "" | length) > 0' "$LAST.response.json" >/dev/null 2>&1 && c4=PASS
log "chat: HTTP $LAST_CODE ${CHAT:-unreadable} -> $c4"

# ---------------------------------------------------------------- 5 control at n_ctx 2048 (reported)
dropped_count() { # $1 tag: "api: dropped" lines in the full console log
	"$DEPLOY" fetch-file "$PFN" xllama.log "$D/xllama-$1.log" >/dev/null 2>&1 || {
		echo -1
		return
	}
	grep -ac 'api: dropped .* oldest message' "$D/xllama-$1.log"
}
d0=$(dropped_count control-before)
CONTROL=$(c conv "$API_URL" "$PROBE/items.jsonl" "$D/req" control-2048)
d1=$(dropped_count control-after)
echo "$CONTROL" >"$D/control-2048.json"
log "control n_ctx 2048: $(jq -c '[.turns[] | {status, finish, prompt_tokens, completion_tokens, seconds}]' <<<"$CONTROL"); api: dropped lines +$((d1 - d0))"

# ---------------------------------------------------------------- 6 probe at n_ctx 4096
# The bundled entry with n_ctx 4096, merged into the operator's override (if any).
existing='{"models":[]}'
[[ -f "$D/localstate-original/manifest.json" ]] && existing=$(cat "$D/localstate-original/manifest.json")
jq -n --argjson o "$existing" --slurpfile p "$WT/uwp/models/manifest.json" --arg m "$MODEL" '
	($p[0].models[] | select(.name == $m) | .n_ctx = 4096) as $e
	| ($o | if type == "array" then {models: .} else . end)
	| .models = ([.models[]? | select(.name != $m)] + [$e])' >"$D/override-4096.json" ||
	stop "override build failed"
"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
sleep 3
"$DEPLOY" upload-file "$D/override-4096.json" "$PFN" "" manifest.json >/dev/null || stop "override upload failed"
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1
wait_health "$D/health-4096.json" || stop "/health did not answer after the override"
api models-4096 GET /v1/models
NCTX=$(jq -r --arg m "$MODEL" '.data[] | select(.id == $m) | .n_ctx' "$LAST.response.json")
log "override: /v1/models n_ctx=$NCTX"
[[ "$NCTX" == 4096 ]] || stop "the override did not take: n_ctx $NCTX"
(
	while true; do
		curl "${CURL_AUTH[@]}" --max-time 3 "${BASE_URL}/api/resourcemanager/processes" 2>/dev/null |
			c sample "$FAMILY" >>"$D/samples.tsv"
		sleep 1
	done
) &
SAMPLER_PID=$!
P0=$(date +%s.%N)
d2=$(dropped_count probe-before)
# Loaded idle: one short request loads the model, then 15 s of samples.
jq -n --arg m "$MODEL" '{model: $m, max_tokens: 64, temperature: 0, seed: 42,
	messages: [{role: "user", content: "Say hello."}]}' >"$D/load.json"
api load-4096 POST /v1/chat/completions "$D/load.json"
PROBE_OK=1
[[ "$LAST_CODE" == 200 ]] || PROBE_OK=0
sleep 15
IDLE_PEAK=$(c peak "$D/samples.tsv" "$P0" "$(date +%s.%N)")
LONG=$(c long "$API_URL" "$PROBE/items.jsonl" "$D/req/long-4096-93")
log "long reply (item 93): $(jq -c '{status, finish, prompt_tokens, completion_tokens, seconds}' <<<"$LONG")"
jq -e '.status == 200 and (.finish == "stop" or .finish == "length")' <<<"$LONG" >/dev/null || PROBE_OK=0
CONV=$(c conv "$API_URL" "$PROBE/items.jsonl" "$D/req" probe-4096)
echo "$CONV" >"$D/probe-4096.json"
d3=$(dropped_count probe-after)
P1=$(date +%s.%N)
kill "$SAMPLER_PID" 2>/dev/null
SAMPLER_PID=""
PEAK=$(c peak "$D/samples.tsv" "$P0" "$P1")
JUDGE=$(c judge "$CONV") && HIST=PASS || HIST=FAIL
log "probe conversation: $(jq -c '[.turns[] | {status, finish, prompt_tokens, completion_tokens, reasoning_tokens, seconds}]' <<<"$CONV")"
log "judge: $JUDGE"
c6a=FAIL
((PEAK > 0 && PEAK <= GATE_MIB)) && c6a=PASS
c6b=FAIL
((PROBE_OK)) && jq -e '.all_200_stop_or_length' <<<"$JUDGE" >/dev/null 2>&1 && c6b=PASS
c6c=$HIST
c6d=FAIL
((d2 >= 0 && d3 == d2)) && c6d=PASS

# ---------------------------------------------------------------- teardown
cleanup
"$CM/scripts/console-ensure-running.sh" 2>&1 | tail -1
FINAL_HEALTH=$(curl -sS -m 5 -o "$D/health-final.json" -w '%{http_code}' "$API_URL/health" 2>/dev/null)
log "final /health: ${FINAL_HEALTH:-no answer} (the API is on only if api.flag was there before)"
"$DEPLOY" list-dumps >"$D/dumps-after.txt" 2>&1
if diff -q "$D/dumps-before.txt" "$D/dumps-after.txt" >/dev/null; then DUMPS=PASS; else DUMPS=FAIL; fi
state_sha 9-after
if diff -q "$D/sha-0-before.txt" "$D/sha-9-after.txt" >/dev/null; then OWNER=PASS; else
	OWNER=FAIL
	diff "$D/sha-0-before.txt" "$D/sha-9-after.txt" | head -10
fi
filt() { grep -vE '(xllama\.log|api-port\.txt|-capabilities\.json|\.done	)' "$1" | sort; }
if diff <(filt "$D/walk-0-before.tsv") <(filt "$D/walk-9-after.tsv") >"$D/walk-diff.txt"; then WALK=IDENTICAL; else WALK=CHANGED; fi
if "$DEPLOY" is-running "$PFN" >/dev/null 2>&1; then RUNNING=PASS; else RUNNING=FAIL; fi

# ---------------------------------------------------------------- verdict
echo
echo "================ #$PR lfm3-1.7b /api/pull check — $(date -u +%FT%TZ) — $PFN"
printf '%-46s %-8s %s\n' "check" "verdict" "detail"
printf '%-46s %-8s %s\n' "1 PR package installed (head $HEAD)" PASS "$INSTALL"
printf '%-46s %-8s %s\n' "2 /api/pull success, manifest sizes" "$c2" \
	"HTTP ${PULL_CODE:-NA} in ${PULL_S}s; last=${LAST_STATUS:-none}; sizes $SIZES (files-diff.txt); loading record=$LOADING and /api/ps $PS_BEFORE -> $PS_AFTER (reported); catalog pullable=${PULLABLE:-absent}"
printf '%-46s %-8s %s\n' "3 /v1/models: reasoning, control, budget" "$c3" "${CAPS:-not listed}; /health reasoning_budget=$CAP"
printf '%-46s %-8s %s\n' "4 chat, thinking by default" "$c4" "${CHAT:-no reply}"
printf '%-46s %-8s %s\n' "5 control n_ctx 2048 (reported)" "-" \
	"prompt_tokens $(jq -c '[.turns[].prompt_tokens]' <<<"$CONTROL" 2>/dev/null); api: dropped lines +$((d1 - d0))"
printf '%-46s %-8s %s\n' "6 n_ctx 4096: peak WorkingSet <= ${GATE_MIB} MiB" "$c6a" "peak ${PEAK} MiB (idle loaded ${IDLE_PEAK} MiB)"
printf '%-46s %-8s %s\n' "6 n_ctx 4096: every request 200, stop/length" "$c6b" \
	"long: $(jq -c '{finish, completion_tokens, seconds}' <<<"$LONG" 2>/dev/null)"
printf '%-46s %-8s %s\n' "6 n_ctx 4096: history kept (prompt_tokens)" "$c6c" "$JUDGE"
printf '%-46s %-8s %s\n' "6 n_ctx 4096: no 'api: dropped' log line" "$c6d" "count ${d2} -> ${d3}"
printf '%-46s %-8s %s\n' "requests not 200 (report)" "-" "$NON200"
printf '%-46s %-8s %s\n' "no new dump" "$DUMPS" "list before = after"
printf '%-46s %-8s %s\n' "owner sha before = after" "$OWNER" "walk $WALK (walk-diff.txt)"
printf '%-46s %-8s %s\n' "pulled files deleted, folder empty" "$MODEL_GONE" "$MODEL_DIR"
printf '%-46s %-8s %s\n' "LocalState restored" "$RESTORED" "manifest.json model.txt api.flag api-port.txt"
printf '%-46s %-8s %s\n' "app running after the slot" "$RUNNING" "final /health ${FINAL_HEALTH:-none}"
if [[ "$c2$c3$c4$DUMPS$OWNER$MODEL_GONE$RESTORED$RUNNING" == PASSPASSPASSPASSPASSPASSPASSPASS ]]; then
	echo "PULL CHECK: PASS"
else
	echo "PULL CHECK: FAIL"
fi
if [[ "$c6a$c6b$c6c$c6d$DUMPS" == PASSPASSPASSPASSPASS ]]; then
	echo "N_CTX 4096 PROBE (preregistered): PASS -> follow-up commit may set n_ctx 4096"
else
	echo "N_CTX 4096 PROBE (preregistered): FAIL -> n_ctx stays 2048"
fi
