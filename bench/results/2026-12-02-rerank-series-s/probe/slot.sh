#!/usr/bin/env bash
# #1111 (Refs #558): Series S probe of rerank-bge-v2-m3 on POST /v1/rerank,
# against the criteria preregistered on the PR:
# https://github.com/gianlucamazza/xllama/pull/1111#issuecomment-7356698313
#
#   1. peak WorkingSet <= 3584 MiB with the reranker alone
#   2. headroom measured next to lfm25-350m and granite42-3b; both runs 200 with
#      48 scores, no memory refusal; release/keep observed against the
#      transient_job.h prediction (merger addition, not a bar)
#   3. top-1 6/6 against the host reference (max logit error reported)
#   4. pairs/s at 128, 256, 512 tokens per pair (reported only)
#   5. two restarts, no new dump (any new dump fails the probe)
#
# Usage: source ~/.config/xllama/xbox-env; ./slot.sh
# Every request, response, sample and listing lands in this directory.
set -uo pipefail
# shellcheck disable=SC1090
source ~/.config/xllama/xbox-env
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"

D=$HOME/.cache/xllama-runs/2026-12-03-rerank-1111
CM=$HOME/.cache/xllama-wt/console-main # console scripts from a main worktree
ASSETS=$HOME/.cache/xllama-evals/558/upload
PR=1111
MODEL=rerank-bge-v2-m3
MODEL_DIR="models\\${MODEL}"
HEADROOM=850 # the override's headroom_mb (host value until this probe)
GATE_MIB=3584
NEIGHBOURS=(lfm25-350m granite42-3b)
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
mkdir -p "$D/req" "$D/pkg"

# ---------------------------------------------------------------- package
HEAD=$(gh pr view "$PR" --json headRefOid -q .headRefOid) || stop "cannot read PR head"
gh run list --workflow build-uwp.yml --branch feat/rerank-route --limit 30 \
	--json databaseId,headSha,conclusion,number,createdAt >"$D/runs.json" || stop "gh run list failed"
RUN=$(jq -c '[.[] | select(.conclusion=="success")] | sort_by(.number) | last' "$D/runs.json")
[[ "$RUN" != null && -n "$RUN" ]] || stop "no successful build-uwp run on feat/rerank-route"
RUN_ID=$(jq -r .databaseId <<<"$RUN")
RUN_SHA=$(jq -r .headSha <<<"$RUN")
RUN_NO=$(jq -r .number <<<"$RUN")
OLD=$("$DEPLOY" pfn 2>/dev/null)
OLD_REV=$(sed -E 's/^[^_]+_[0-9]+\.[0-9]+\.[0-9]+\.([0-9]+)_.*/\1/' <<<"$OLD")
log "PR head=$HEAD run=$RUN_ID number=$RUN_NO sha=$RUN_SHA installed=$OLD (rev $OLD_REV)"
[[ "$RUN_SHA" == "$HEAD" ]] || stop "latest successful run $RUN_ID is on $RUN_SHA, not the PR head $HEAD"
[[ "$OLD_REV" =~ ^[0-9]+$ ]] || stop "cannot read the installed revision from $OLD"
((RUN_NO > OLD_REV)) || stop "run number $RUN_NO is not above the installed revision $OLD_REV"
rm -rf "$D/pkg" && mkdir -p "$D/pkg"
gh run download "$RUN_ID" -n xllama-appx -D "$D/pkg" || stop "artifact download failed"
MSIX=$(find "$D/pkg" -name '*.msix' -o -name '*.msixbundle' | head -1)
[[ -n "$MSIX" ]] || stop "no msix in the artifact"
log "install in place: $MSIX"
"$DEPLOY" "$MSIX" | tail -2
PFN=$("$DEPLOY" pfn 2>/dev/null)
log "after pfn=$PFN"
[[ "$PFN" == *".${RUN_NO}_"* ]] || stop "installed $PFN is not revision $RUN_NO"
# shellcheck disable=SC2001
FAMILY=$(sed 's/_[0-9][0-9.]*_[^_]*__/_/' <<<"$PFN")

# ---------------------------------------------------------------- owner state
owner_sha() { # $1 pfn $2 out $3 walk $4 keep-dir
	local dir="$4" rel name sub
	mkdir -p "$dir"
	: >"$2"
	grep -E '^(chats\\.*|index\.json|training\\samples\.jsonl|training\\job\.json|settings\.json|model\.txt|api\.flag|prompt\.txt|diffuse-out\.png)	' "$3" |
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
log "dumps before: $(wc -l <"$D/dumps-before.txt") lines"
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1 || true
sleep 20
state_sha 0-before || stop "LocalState listing failed"
log "owner files: $(wc -l <"$D/sha-0-before.txt")"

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
	log "localstate restored: $RESTORED; reranker files removed: $MODEL_GONE"
}
MODEL_GONE=NA
RESTORED=NA

# ---------------------------------------------------------------- provision
trap cleanup EXIT
localstate_remember "$DEPLOY" "$PFN" "$D" manifest.json model.txt api.flag ||
	stop "localstate_remember failed"
existing=""
[[ -f "$D/localstate-original/manifest.json" ]] && existing="$D/localstate-original/manifest.json"
h merge-manifest "$existing" "$D/manifest.json" || stop "manifest merge failed"
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || stop "local asset checksum mismatch"
"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
sleep 3
"$DEPLOY" upload-file "$D/manifest.json" "$PFN" >/dev/null || stop "override upload failed"
"$DEPLOY" mkdir-localstate "$PFN" "$MODEL_DIR" >/dev/null 2>&1
for f in LICENSE NOTICE bge-reranker-v2-m3-Q8_0.gguf; do
	"$DEPLOY" upload-file "$ASSETS/${MODEL}_$f" "$PFN" "$MODEL_DIR" "$f" >/dev/null ||
		stop "upload of $f failed"
done
"$DEPLOY" list-localstate "$PFN" "$MODEL_DIR" >"$D/model-dir.json"
log "model dir: $(jq -r '[.Items[]? | "\(.Name)=\(.FileSize)"] | join(" ")' "$D/model-dir.json")"
# Alone: the API on and no model.txt, so the console app preloads nothing.
printf 'enabled' >"$D/api.flag"
"$DEPLOY" upload-file "$D/api.flag" "$PFN" >/dev/null || stop "api.flag upload failed"
"$DEPLOY" delete-file "$PFN" model.txt >/dev/null 2>&1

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
api() { # $1 tag $2 method $3 path [$4 body file] -> status in $D/req/<n>-<tag>.status
	N=$((N + 1))
	local base
	base=$(printf '%s/req/%03d-%s' "$D" "$N" "$1")
	LAST="$base"
	local t0 t1 code
	t0=$(date +%s.%N)
	if [[ $# -ge 4 ]]; then
		cp "$4" "$base.request.json"
		code=$(curl -sS -m 900 -o "$base.response.json" -w '%{http_code}' -X "$2" \
			-H 'Content-Type: application/json' --data-binary "@$4" "$API_URL$3" || echo 000)
	else
		code=$(curl -sS -m 120 -o "$base.response.json" -w '%{http_code}' -X "$2" \
			"$API_URL$3" || echo 000)
	fi
	t1=$(date +%s.%N)
	printf '%s %s %s %s %s\n' "$code" "$2" "$3" "$t0" "$t1" >"$base.status"
	LAST_CODE=$code
	LAST_T0=$t0
	LAST_T1=$t1
}
start_sampler() {
	(
		while true; do
			curl "${CURL_AUTH[@]}" --max-time 3 "${BASE_URL}/api/resourcemanager/processes" 2>/dev/null |
				h sample "$FAMILY" >>"$D/samples.tsv"
			sleep 1
		done
	) &
	SAMPLER_PID=$!
}
ws_now() { # last sampled WorkingSet MB
	tail -1 "$D/samples.tsv" 2>/dev/null | cut -f2
}
log_mark() { "$DEPLOY" get-log "$PFN" 2>/dev/null | wc -l; }
log_since() { # $1 line count at the mark
	"$DEPLOY" get-log "$PFN" 2>/dev/null | tail -n "+$(($1 + 1))"
}
RESIDENT=""
resident() { # names on /api/ps -> $RESIDENT
	api ps GET /api/ps
	RESIDENT=$(h ps-models "$LAST.response.json")
}
ensure_neighbour() { # $1 model: installed (pull if not), then resident
	api models GET /v1/models
	if ! h models-has "$LAST.response.json" "$1" - 2>/dev/null; then
		log "$1 not installed: pulling it (removed again at the end)"
		printf '{"model":"%s","stream":false}' "$1" >"$D/pull-$1.json"
		api "pull-$1" POST /api/pull "$D/pull-$1.json"
		[[ "$LAST_CODE" == 200 ]] || return 1
		PULLED+=("$1")
	fi
	printf '{"model":"%s","keep_alive":-1}' "$1" >"$D/load-$1.json"
	api "load-$1" POST /api/generate "$D/load-$1.json"
	[[ "$LAST_CODE" == 200 ]] || return 1
	resident
	[[ ",$RESIDENT," == *",$1,"* ]]
}

# ---------------------------------------------------------------- start
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1
wait_health "$D/health-start.json" || stop "/health did not answer"
RERANK_CAP=$(h health-rerank "$D/health-start.json")
log "health capabilities.rerank=$RERANK_CAP"
api models GET /v1/models
h models-has "$LAST.response.json" "$MODEL" rerank || stop "/v1/models does not list $MODEL with role rerank"
LIMIT=$("$DEPLOY" get-log "$PFN" 2>/dev/null | grep -o 'app_memory_limit_mb=[0-9]*' | tail -1 | cut -d= -f2)
log "app_memory_limit_mb=${LIMIT:-unknown}"
[[ "$LIMIT" =~ ^[0-9]+$ ]] || LIMIT=0
start_sampler
sleep 5

# ---------------------------------------------------------------- fixture runs
mkdir -p "$D/fixture-requests"
h fixture-requests "$D/fixture.json" "$D/fixture-requests" "$MODEL" >"$D/fixture-ids.txt"
printf 'run\tquery\tresident_before\tws_before\tprediction\treleased_log\tresident_after\tobserved\tmatch\tstatus\tbase_ws\tmax_ws\tincrease\n' \
	>"$D/calls.tsv"
declare -A RUN_INC RUN_PEAK RUN_OK RUN_TOP1 RUN_ERR RUN_MATCH
run_fixture() { # $1 run name, $2 neighbour or "none"
	local run=$1 nb=$2 id res_before ws pred mark rel res_after observed win base mx inc ok=1
	local inc_max=0 peak=0 match=1 respdir="$D/fixture-$1"
	mkdir -p "$respdir"
	while read -r id; do
		if [[ "$nb" != none ]]; then
			ensure_neighbour "$nb" || {
				log "$run: could not make $nb resident"
				ok=0
			}
		fi
		resident
		res_before=$RESIDENT
		sleep 2
		ws=$(ws_now)
		pred=$(h predict "$HEADROOM" "${ws:-0}" "$LIMIT" "$res_before")
		log "$run/$id predict: resident=$res_before ws=${ws}MiB headroom=${HEADROOM} limit=${LIMIT} -> $pred"
		mark=$(log_mark)
		api "$run-$id" POST /v1/rerank "$D/fixture-requests/$id.request.json"
		cp "$LAST.response.json" "$respdir/$id.response.json"
		[[ "$LAST_CODE" == 200 ]] || ok=0
		sleep 2
		log_since "$mark" >"$LAST.log"
		grep -E 'refus|bad allocation|\[rerank\]' "$LAST.log" | tail -2
		if grep -q 'released the resident chat model to fit the reranker' "$LAST.log"; then rel=yes; else rel=no; fi
		local code=$LAST_CODE t0=$LAST_T0 t1=$LAST_T1
		resident
		res_after=$RESIDENT
		if [[ "$res_before" == none ]]; then
			observed=keep
		elif [[ "$rel" == yes || ",$res_after," != *",$nb,"* ]]; then
			observed=release
		else
			observed=keep
		fi
		[[ "$observed" == "$pred" ]] || match=0
		win=$(h window "$D/samples.tsv" "$t0" "$t1")
		base=$(jq -r .base_ws <<<"$win")
		mx=$(jq -r .max_ws <<<"$win")
		inc=$((mx - base))
		((inc > inc_max)) && inc_max=$inc
		((mx > peak)) && peak=$mx
		printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$run" "$id" "$res_before" \
			"$ws" "$pred" "$rel" "$res_after" "$observed" "$([[ $observed == "$pred" ]] && echo yes || echo no)" \
			"$code" "$base" "$mx" "$inc" >>"$D/calls.tsv"
		log "$run/$id status=$code released_log=$rel resident_after=$res_after observed=$observed ws ${base}->${mx} (+${inc})"
	done <"$D/fixture-ids.txt"
	local chk
	chk=$(h check-fixture "$D/fixture.json" "$respdir")
	echo "$chk" >"$D/check-$run.json"
	[[ "$(jq -r .scores <<<"$chk")" == 48 ]] || ok=0
	RUN_INC[$run]=$inc_max
	RUN_PEAK[$run]=$peak
	RUN_OK[$run]=$ok
	RUN_TOP1[$run]=$(jq -r .top1 <<<"$chk")
	RUN_ERR[$run]=$(jq -r .max_abs_logit_error <<<"$chk")
	RUN_MATCH[$run]=$match
	log "$run: $chk peak_ws=${peak} max_increase=${inc_max} prediction_match=$match ok=$ok"
}

log "=== run alone ==="
run_fixture alone none

# ---------------------------------------------------------------- throughput (alone)
log "=== throughput (alone) ==="
h throughput-body "$MODEL" 1 "$D/tp-probe1.json"
h throughput-body "$MODEL" 2 "$D/tp-probe2.json"
api tp-probe1 POST /v1/rerank "$D/tp-probe1.json"
T1=$(h tokens-of "$LAST.response.json")
api tp-probe2 POST /v1/rerank "$D/tp-probe2.json"
T2=$(h tokens-of "$LAST.response.json")
# One short pair: the load-dominated cost of a request.
printf '{"model":"%s","query":"q","documents":["d"]}' "$MODEL" >"$D/tp-load.json"
LOADS=()
for i in 1 2 3; do
	api "tp-load$i" POST /v1/rerank "$D/tp-load.json"
	LOADS+=("$(h elapsed "$LAST_T0" "$LAST_T1")")
done
LOAD_S=$(printf '%s\n' "${LOADS[@]}" | sort -g | sed -n 2p)
printf 'target\ttokens_per_pair\tmedian_wall_s\tpairs_per_s\tpairs_per_s_net_of_load\n' >"$D/throughput.tsv"
for target in 128 256 512; do
	reps=$(h reps-for "$target" "$T1" "$T2")
	h throughput-body "$MODEL" "$reps" "$D/tp-$target.json"
	api "tp-$target-warm" POST /v1/rerank "$D/tp-$target.json"
	walls=()
	for i in 1 2 3; do
		api "tp-$target-$i" POST /v1/rerank "$D/tp-$target.json"
		walls+=("$(h elapsed "$LAST_T0" "$LAST_T1")")
	done
	med=$(printf '%s\n' "${walls[@]}" | sort -g | sed -n 2p)
	tok=$(($(h tokens-of "$LAST.response.json") / 8))
	h throughput-row "$target" "$tok" "$med" "$LOAD_S" >>"$D/throughput.tsv"
done
log "load (median 1-pair request): ${LOAD_S}s"
column -t "$D/throughput.tsv"

# ---------------------------------------------------------------- neighbours
for nb in "${NEIGHBOURS[@]}"; do
	log "=== run next to $nb ==="
	run_fixture "$nb" "$nb"
done

# ---------------------------------------------------------------- restarts
log "=== restarts ==="
RESTARTS_OK=1
for i in 1 2; do
	"$DEPLOY" restart-app "$PFN" >/dev/null 2>&1 || RESTARTS_OK=0
	if wait_health "$D/health-restart$i.json" &&
		[[ "$(h health-rerank "$D/health-restart$i.json")" == true ]]; then
		log "restart $i: /health 200, capabilities.rerank true"
	else
		log "restart $i: /health or capabilities.rerank missing"
		RESTARTS_OK=0
	fi
done

# ---------------------------------------------------------------- teardown
kill "$SAMPLER_PID" 2>/dev/null
SAMPLER_PID=""
cleanup
"$CM/scripts/console-ensure-running.sh" 2>&1 | tail -1
curl -sS -m 5 -o "$D/health-final.json" -w 'final /health %{http_code}\n' "$API_URL/health" ||
	echo "final /health: no answer (API off unless api.flag was on before the slot)"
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
filt() { grep -vE '(xllama\.log|api-port\.txt|-capabilities\.json|\.done	)' "$1" | sort; }
if diff <(filt "$D/walk-0-before.tsv") <(filt "$D/walk-9-after.tsv") >"$D/walk-diff.txt"; then WALK=IDENTICAL; else WALK=CHANGED; fi

# ---------------------------------------------------------------- verdict
pf() { if (("$1")); then echo PASS; else echo FAIL; fi; }
HEADROOM_MEASURED=$(h headroom-mb "${RUN_INC[lfm25-350m]:-NA}" "${RUN_INC[granite42-3b]:-NA}")
c1=$(pf "${RUN_OK[alone]:-0} && ${RUN_PEAK[alone]:-99999} <= GATE_MIB")
c2=$(pf "${RUN_OK[lfm25-350m]:-0} && ${RUN_OK[granite42-3b]:-0}")
c3=$(pf "${RUN_TOP1[alone]:-0} == 6 && ${RUN_TOP1[lfm25-350m]:-0} == 6 && ${RUN_TOP1[granite42-3b]:-0} == 6")
c5=$(pf "RESTARTS_OK")
[[ "$DUMPS" == PASS ]] || c5=FAIL
echo
echo "================ #1111 Series S rerank probe — $(date -u +%FT%TZ) — $PFN (run $RUN_NO, $RUN_SHA)"
printf '%-46s %-8s %s\n' "criterion" "verdict" "detail"
printf '%-46s %-8s %s\n' "1 peak alone <= ${GATE_MIB} MiB" "$c1" \
	"peak WorkingSet ${RUN_PEAK[alone]:-NA} MiB, increase +${RUN_INC[alone]:-NA}, all 200=${RUN_OK[alone]:-0}"
printf '%-46s %-8s %s\n' "2 headroom next to lfm25-350m / granite42-3b" "$c2" \
	"+${RUN_INC[lfm25-350m]:-NA} / +${RUN_INC[granite42-3b]:-NA} MiB -> headroom_mb ${HEADROOM_MEASURED} (was ${HEADROOM})"
printf '%-46s %-8s %s\n' "  release/keep vs transient_job.h (report)" "-" \
	"lfm25-350m match=${RUN_MATCH[lfm25-350m]:-NA} granite42-3b match=${RUN_MATCH[granite42-3b]:-NA} (calls.tsv)"
for nb in "${NEIGHBOURS[@]}"; do
	printf '%-46s %-8s %s\n' "  $nb: released or kept (report)" "-" \
		"$(awk -F'\t' -v r="$nb" '$1 == r { o[$8]++; p[$5]++; if ($9 == "no") m++ }
			END { printf "observed release=%d keep=%d; predicted release=%d keep=%d; mismatches=%d",
				o["release"], o["keep"], p["release"], p["keep"], m }' "$D/calls.tsv")"
done
printf '%-46s %-8s %s\n' "3 top-1 6/6 vs host reference" "$c3" \
	"alone ${RUN_TOP1[alone]:-NA}/6 err ${RUN_ERR[alone]:-NA}; lfm ${RUN_TOP1[lfm25-350m]:-NA}/6; granite ${RUN_TOP1[granite42-3b]:-NA}/6 (host err 0.178)"
printf '%-46s %-8s %s\n' "4 pairs/s 128/256/512 (report)" "-" \
	"$(tail -n +2 "$D/throughput.tsv" | awk -F'\t' '{printf "%s:%s/s ", $1, $4}')load ${LOAD_S}s"
printf '%-46s %-8s %s\n' "5 two restarts, no new dump" "$c5" "restarts_ok=$RESTARTS_OK dumps=$DUMPS"
printf '%-46s %-8s %s\n' "housekeeping: owner sha before = after" "$OWNER" "walk $WALK (walk-diff.txt)"
printf '%-46s %-8s %s\n' "housekeeping: LocalState restored" "$RESTORED" "manifest.json model.txt api.flag"
printf '%-46s %-8s %s\n' "housekeeping: model folder empty" "$MODEL_GONE" "$MODEL_DIR; pulled: ${PULLED[*]:-none}"
printf '%-46s %-8s %s\n' "health capabilities.rerank at start" "-" "$RERANK_CAP"
if [[ "$c1$c2$c3$c5" == PASSPASSPASSPASS ]]; then echo "PROBE: PASS"; else echo "PROBE: FAIL"; fi
