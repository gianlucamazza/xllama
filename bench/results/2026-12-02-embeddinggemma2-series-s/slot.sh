#!/usr/bin/env bash
# #522: Series S console bench of EmbeddingGemma 2 (Q8_0, text only) on the
# installed build, against the criteria preregistered on the issue:
# https://github.com/gianlucamazza/xllama/issues/522#issuecomment-7357967502
#
#   1. peak WorkingSet <= 3584 MiB with the embedding model alone (uwp-constraints §14b)
#   2. vectors/s and tokens/s at a 127- and a 484-token input, single and 8-batch (reported only)
#   3. parity: 10 fixed texts, console /v1/embeddings vs host llama-server, cosine >= 0.999 each,
#      768 dims, unit norm within 1e-4
#   4. Belebele-ita spot check: 50 questions over all 488 passages, console top-1 equal to the
#      host top-1 on >= 49/50 and mean top-10 overlap >= 0.9
#   5. two restarts (each: /health 200, embeddings capability, model listed, parity text 0
#      cosine >= 0.999), no new dump
#
# Provisioning: Device Portal overrides cannot supply a pull URL (/api/pull reads the bundled
# manifest only), so the verified GGUF is uploaded under a LocalState manifest override, as the
# #1111 slot does. Model folder and override are removed afterwards; owner files are compared by
# sha256 before and after.
#
# Usage: ./slot.sh            (reads ~/.config/xllama/xbox-env; no install, uses the installed build)
# Every request, response, sample and listing lands in this directory.
set -uo pipefail
# shellcheck disable=SC1090
source ~/.config/xllama/xbox-env
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"

D=$HOME/.cache/xllama-runs/2026-12-03-embedgemma2
CM=$HOME/.cache/xllama-wt/console-main # console scripts from a main worktree
GGUF=$HOME/.cache/xllama-host-models/522/embeddinggemma-2-Q8_0.gguf
GGUF_SHA=2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135
MODEL=embed-gemma2
MODEL_DIR="models\\${MODEL}"
GATE_MIB=3584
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
rm -rf "$D/req" "$D/body"
mkdir -p "$D/req" "$D/body"

# ---------------------------------------------------------------- local checks
[[ -f "$D/fixture.json" ]] || stop "fixture.json missing (build_fixture.py)"
[[ "$(sha256sum "$GGUF" | cut -d' ' -f1)" == "$GGUF_SHA" ]] || stop "GGUF sha256 mismatch: $GGUF"
read -r N_PARITY N_BATCHES N_QUERIES < <(h write-requests "$D/body")
log "requests: parity=$N_PARITY passage-batches=$N_BATCHES queries=$N_QUERIES"

# ---------------------------------------------------------------- installed package
PFN=$("$DEPLOY" pfn 2>/dev/null)
[[ -n "$PFN" ]] || stop "no installed package"
log "installed pfn=$PFN (no install in this slot)"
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
	if localstate_restore; then RESTORED=PASS; else RESTORED=FAIL; fi
	log "localstate restored: $RESTORED; model files removed: $MODEL_GONE"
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
"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
sleep 3
"$DEPLOY" upload-file "$D/manifest.json" "$PFN" >/dev/null || stop "override upload failed"
"$DEPLOY" mkdir-localstate "$PFN" "$MODEL_DIR" >/dev/null 2>&1
"$DEPLOY" upload-file "$GGUF" "$PFN" "$MODEL_DIR" "$(basename "$GGUF")" >/dev/null ||
	stop "GGUF upload failed"
"$DEPLOY" list-localstate "$PFN" "$MODEL_DIR" >"$D/model-dir.json"
log "model dir: $(jq -r '[.Items[]? | "\(.Name)=\(.FileSize)"] | join(" ")' "$D/model-dir.json")"
[[ "$(jq -r '.Items[]? | select(.Name == "embeddinggemma-2-Q8_0.gguf") | .FileSize' "$D/model-dir.json")" == 309855456 ]] ||
	stop "uploaded GGUF size is not 309855456"
# Alone: the API on and no model.txt, so the app preloads nothing.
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
api() { # $1 tag $2 method $3 path [$4 body file] [$5 response copy]
	N=$((N + 1))
	local base t0 t1 code
	base=$(printf '%s/req/%04d-%s' "$D" "$N" "$1")
	LAST="$base"
	t0=$(date +%s.%N)
	if [[ $# -ge 4 ]]; then
		code=$(curl -sS -m 900 -o "$base.response.json" -w '%{http_code}' -X "$2" \
			-H 'Content-Type: application/json' --data-binary "@$4" "$API_URL$3" || echo 000)
	else
		code=$(curl -sS -m 120 -o "$base.response.json" -w '%{http_code}' -X "$2" \
			"$API_URL$3" || echo 000)
	fi
	t1=$(date +%s.%N)
	printf '%s %s %s %s %s\n' "$code" "$2" "$3" "$t0" "$t1" >"$base.status"
	[[ $# -ge 5 ]] && cp "$base.response.json" "$5"
	[[ "$code" == 200 ]] || NON200=$((NON200 + 1))
}
NON200=0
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
discovery_ok() { # $1 health file -> 0 when embeddings capability, runtime, model listed
	local caps rt
	IFS=$'\t' read -r caps rt < <(h health-check "$1")
	log "health: capabilities.embeddings=$caps runtime.llama_cpp=$rt"
	[[ "$caps" == true ]] || return 1
	h runtime-ok "$rt" || return 1
	api models GET /v1/models
	h models-has "$LAST.response.json"
}

# ---------------------------------------------------------------- start
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1
wait_health "$D/health-start.json" || stop "/health did not answer"
discovery_ok "$D/health-start.json" ||
	stop "installed build lacks the embeddings capability, llama.cpp >= v0.8.0, or does not list $MODEL with capabilities.embedding"
LIMIT=$("$DEPLOY" get-log "$PFN" 2>/dev/null | grep -o 'app_memory_limit_mb=[0-9]*' | tail -1 | cut -d= -f2)
log "app_memory_limit_mb=${LIMIT:-unknown}"
: >"$D/samples.tsv"
start_sampler
sleep 5

# ---------------------------------------------------------------- 3 parity
log "=== parity (10 texts) ==="
mkdir -p "$D/resp/parity"
for f in "$D"/body/parity/*.json; do
	i=$(basename "$f" .json)
	api "parity-$i" POST /v1/embeddings "$f" "$D/resp/parity/$i.response.json"
done
h check-parity "$D/resp/parity" >"$D/check-parity.json"
PARITY_OK=$(jq -r .ok "$D/check-parity.json")
log "parity: ok=$PARITY_OK min_cos=$(jq -r .min_cos "$D/check-parity.json") tokens_match=$(jq -r .tokens_match "$D/check-parity.json")"

# ---------------------------------------------------------------- 4 Belebele spot check
log "=== Belebele-ita spot check (488 passages, 50 queries) ==="
mkdir -p "$D/resp/passages" "$D/resp/queries"
for f in "$D"/body/passages/*.json; do
	api "passages-$(basename "$f" .json)" POST /v1/embeddings "$f" \
		"$D/resp/passages/$(basename "$f" .json).response.json"
done
for f in "$D"/body/queries/*.json; do
	api "query-$(basename "$f" .json)" POST /v1/embeddings "$f" \
		"$D/resp/queries/$(basename "$f" .json).response.json"
done
h check-belebele "$D/resp" >"$D/check-belebele.json"
BELE_OK=$(jq -r .ok "$D/check-belebele.json")
log "belebele: ok=$BELE_OK same_top1=$(jq -r .same_top1 "$D/check-belebele.json")/$N_QUERIES mean_overlap=$(jq -r .mean_top10_overlap "$D/check-belebele.json")"

# ---------------------------------------------------------------- 2 throughput
log "=== throughput (/api/embed, server time) ==="
mkdir -p "$D/resp/tp"
printf 'input\tprompt_tokens\tvectors\tmedian_server_s\tvectors_per_s\ttokens_per_s\n' >"$D/throughput.tsv"
for key in 128 500 128x8 500x8; do
	api "tp-$key-warm" POST /api/embed "$D/body/tp-$key.json"
	for i in 1 2 3 4 5; do
		api "tp-$key-$i" POST /api/embed "$D/body/tp-$key.json" "$D/resp/tp/tp-$key-$i.response.json"
	done
	h throughput "$D/resp/tp" "$key" 5 >>"$D/throughput.tsv"
done
column -t "$D/throughput.tsv"
IFS=$'\t' read -r PEAK_ALONE PPEAK_ALONE NSAMPLES < <(h peak "$D/samples.tsv")
log "peak alone: WorkingSet ${PEAK_ALONE} MiB, PrivateWorkingSet ${PPEAK_ALONE} MiB over $NSAMPLES samples"

# ---------------------------------------------------------------- 5 restarts
log "=== restarts ==="
RESTARTS_OK=1
for i in 1 2; do
	"$DEPLOY" restart-app "$PFN" >/dev/null 2>&1 || RESTARTS_OK=0
	mkdir -p "$D/resp/restart$i"
	if wait_health "$D/health-restart$i.json" && discovery_ok "$D/health-restart$i.json"; then
		api "restart$i-parity-00" POST /v1/embeddings "$D/body/parity/00.json" \
			"$D/resp/restart$i/00.response.json"
		h check-parity "$D/resp/restart$i" 0 >"$D/check-restart$i.json"
		if [[ "$(jq -r .ok "$D/check-restart$i.json")" == true ]]; then
			log "restart $i: /health 200, embeddings capability, model listed, parity cos $(jq -r .min_cos "$D/check-restart$i.json")"
		else
			log "restart $i: parity text 0 failed"
			RESTARTS_OK=0
		fi
	else
		log "restart $i: /health, capability or model listing missing"
		RESTARTS_OK=0
	fi
done

# ---------------------------------------------------------------- teardown
kill "$SAMPLER_PID" 2>/dev/null
SAMPLER_PID=""
IFS=$'\t' read -r PEAK_ALL _ _ < <(h peak "$D/samples.tsv")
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
c1=$(pf "${PEAK_ALONE:-0} > 0 && ${PEAK_ALONE:-99999} <= GATE_MIB")
c3=$([[ "$PARITY_OK" == true ]] && echo PASS || echo FAIL)
c4=$([[ "$BELE_OK" == true ]] && echo PASS || echo FAIL)
c5=$(pf "RESTARTS_OK")
[[ "$DUMPS" == PASS ]] || c5=FAIL
echo
echo "================ #522 Series S EmbeddingGemma 2 bench — $(date -u +%FT%TZ) — $PFN"
printf '%-44s %-8s %s\n' "criterion" "verdict" "detail"
printf '%-44s %-8s %s\n' "1 peak alone <= ${GATE_MIB} MiB" "$c1" \
	"WorkingSet ${PEAK_ALONE:-NA} MiB (private ${PPEAK_ALONE:-NA}; whole slot ${PEAK_ALL:-NA}), limit ${LIMIT:-unknown}"
printf '%-44s %-8s %s\n' "2 throughput 127/484 tok, x1 and x8 (report)" "-" \
	"$(tail -n +2 "$D/throughput.tsv" | awk -F'\t' '{printf "%s: %s vec/s %s tok/s; ", $1, $5, $6}')"
printf '%-44s %-8s %s\n' "3 parity 10 texts cos >= 0.999" "$c3" \
	"min cos $(jq -r .min_cos "$D/check-parity.json"), tokens match host $(jq -r .tokens_match "$D/check-parity.json")"
printf '%-44s %-8s %s\n' "4 Belebele-ita 50q top-1 >= 49, overlap >= 0.9" "$c4" \
	"top-1 $(jq -r .same_top1 "$D/check-belebele.json")/$N_QUERIES, mean top-10 overlap $(jq -r .mean_top10_overlap "$D/check-belebele.json"), min $(jq -r .min_top10_overlap "$D/check-belebele.json")"
printf '%-44s %-8s %s\n' "5 two restarts, no new dump" "$c5" "restarts_ok=$RESTARTS_OK dumps=$DUMPS"
printf '%-44s %-8s %s\n' "requests not 200 (report)" "-" "$NON200"
printf '%-44s %-8s %s\n' "housekeeping: owner sha before = after" "$OWNER" "walk $WALK (walk-diff.txt)"
printf '%-44s %-8s %s\n' "housekeeping: LocalState restored" "$RESTORED" "manifest.json model.txt api.flag"
printf '%-44s %-8s %s\n' "housekeeping: model folder empty" "$MODEL_GONE" "$MODEL_DIR"
if [[ "$c1$c3$c4$c5" == PASSPASSPASSPASS && "$NON200" == 0 ]]; then echo "BENCH: PASS"; else echo "BENCH: FAIL"; fi
