#!/usr/bin/env bash
# #1111 follow-up on the package built from the merged head (main merged into
# feat/rerank-route after the probe that passed on 3583): about ten minutes.
#
#   - install the latest successful build-uwp package of the PR head in place
#   - owner state: recursive walk + owner sha256 before and after
#   - provision rerank-bge-v2-m3 (LocalState override + model files), ONE rerank
#     call: the first fixture query must keep the host top-1
#   - scripts/validate-api.sh discovery, embed and compat from the PR worktree
#   - cleanup: model files gone, LocalState restored, dumps unchanged, app running
#
# Usage: source ~/.config/xllama/xbox-env; ./followup.sh
set -uo pipefail
# shellcheck disable=SC1090
source ~/.config/xllama/xbox-env
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"

D=$HOME/.cache/xllama-runs/2026-12-03-rerank-1111
F=$D/followup
CM=$HOME/.cache/xllama-wt/console-main # deploy and LocalState helpers
WT=$HOME/.cache/xllama-wt/rerank       # the PR worktree: validate-api.sh
ASSETS=$HOME/.cache/xllama-evals/558/upload
PR=1111
MODEL=rerank-bge-v2-m3
MODEL_DIR="models\\${MODEL}"
DEPLOY=$CM/scripts/deploy.sh

mkdir -p "$F/req" "$F/pkg"
cd "$CM" || exit 1
exec > >(tee -a "$F/followup.log") 2>&1
log() { echo "[$(date +%T)] $*"; }
h() { python3 -I "$D/slot_helpers.py" "$@"; }
stop() {
	log "STOP: $*"
	exit 1
}
# shellcheck disable=SC1091
source "$CM/scripts/lan-api-defaults.sh"
API_URL="http://${XBOX_IP}:${API_PORT}"

# ---------------------------------------------------------------- package
HEAD=$(gh pr view "$PR" --json headRefOid -q .headRefOid) || stop "cannot read PR head"
[[ "$(git -C "$WT" rev-parse HEAD)" == "$HEAD" ]] ||
	stop "PR worktree $WT is at $(git -C "$WT" rev-parse --short HEAD), not the PR head $HEAD"
gh run list --workflow build-uwp.yml --branch feat/rerank-route --limit 30 \
	--json databaseId,headSha,conclusion,number >"$F/runs.json" || stop "gh run list failed"
RUN=$(jq -c '[.[] | select(.conclusion=="success")] | sort_by(.number) | last' "$F/runs.json")
[[ "$RUN" != null && -n "$RUN" ]] || stop "no successful build-uwp run on feat/rerank-route"
RUN_ID=$(jq -r .databaseId <<<"$RUN")
RUN_SHA=$(jq -r .headSha <<<"$RUN")
RUN_NO=$(jq -r .number <<<"$RUN")
OLD=$("$DEPLOY" pfn 2>/dev/null)
OLD_REV=$(sed -E 's/^[^_]+_[0-9]+\.[0-9]+\.[0-9]+\.([0-9]+)_.*/\1/' <<<"$OLD")
log "PR head=$HEAD run=$RUN_ID number=$RUN_NO sha=$RUN_SHA installed=$OLD (rev $OLD_REV)"
[[ "$RUN_SHA" == "$HEAD" ]] || stop "latest successful run $RUN_ID is on $RUN_SHA, not the PR head $HEAD"
[[ "$OLD_REV" =~ ^[0-9]+$ ]] || stop "cannot read the installed revision from $OLD"
if ((RUN_NO == OLD_REV)); then
	log "run $RUN_NO is already installed: no reinstall"
else
	((RUN_NO > OLD_REV)) || stop "run number $RUN_NO is not above the installed revision $OLD_REV"
	rm -rf "$F/pkg" && mkdir -p "$F/pkg"
	gh run download "$RUN_ID" -n xllama-appx -D "$F/pkg" || stop "artifact download failed"
	MSIX=$(find "$F/pkg" -name '*.msix' -o -name '*.msixbundle' | head -1)
	[[ -n "$MSIX" ]] || stop "no msix in the artifact"
	log "install in place: $MSIX"
	"$DEPLOY" "$MSIX" | tail -2
fi
PFN=$("$DEPLOY" pfn 2>/dev/null)
log "after pfn=$PFN"
[[ "$PFN" == *".${RUN_NO}_"* ]] || stop "installed $PFN is not revision $RUN_NO"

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
	python3 -I "$D/walk.py" "$DEPLOY" "$PFN" >"$F/walk-$1.tsv" || return 1
	owner_sha "$PFN" "$F/sha-$1.txt" "$F/walk-$1.tsv" "$F/raw-$1"
}
"$DEPLOY" list-dumps >"$F/dumps-before.txt" 2>&1
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1 || true
sleep 20
state_sha 0-before || stop "LocalState listing failed"
log "owner files: $(wc -l <"$F/sha-0-before.txt")"

# ---------------------------------------------------------------- cleanup
# shellcheck disable=SC1091
source "$CM/scripts/console-localstate-restore.sh"
MODEL_GONE=NA
RESTORED=NA
CLEANED=0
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
# shellcheck disable=SC2329 # invoked from the EXIT trap and at the end
cleanup() {
	((CLEANED)) && return 0
	CLEANED=1
	"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
	sleep 3
	if delete_dir_files "$MODEL_DIR"; then MODEL_GONE=PASS; else MODEL_GONE=FAIL; fi
	if localstate_restore; then RESTORED=PASS; else RESTORED=FAIL; fi
	log "localstate restored: $RESTORED; reranker files removed: $MODEL_GONE"
}

# ---------------------------------------------------------------- provision
trap cleanup EXIT
# The override, and every LocalState file validate-api.sh writes or deletes
# (start_endpoint: api.flag, model.txt, api-port.txt, bench.flag, diffuse.flag).
localstate_remember "$DEPLOY" "$PFN" "$F" manifest.json model.txt api.flag api-port.txt \
	bench.flag diffuse.flag || stop "localstate_remember failed"
existing=""
[[ -f "$F/localstate-original/manifest.json" ]] && existing="$F/localstate-original/manifest.json"
h merge-manifest "$existing" "$F/manifest.json" || stop "manifest merge failed"
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || stop "local asset checksum mismatch"
"$DEPLOY" stop-app "$PFN" >/dev/null 2>&1
sleep 3
"$DEPLOY" upload-file "$F/manifest.json" "$PFN" >/dev/null || stop "override upload failed"
"$DEPLOY" mkdir-localstate "$PFN" "$MODEL_DIR" >/dev/null 2>&1
for f in LICENSE NOTICE bge-reranker-v2-m3-Q8_0.gguf; do
	"$DEPLOY" upload-file "$ASSETS/${MODEL}_$f" "$PFN" "$MODEL_DIR" "$f" >/dev/null ||
		stop "upload of $f failed"
done
printf 'enabled' >"$F/api.flag"
"$DEPLOY" upload-file "$F/api.flag" "$PFN" >/dev/null || stop "api.flag upload failed"
"$DEPLOY" start-app "$PFN" >/dev/null 2>&1
for ((i = 0; i < 40; i++)); do
	[[ "$(curl -sS -m 5 -o "$F/health-start.json" -w '%{http_code}' "$API_URL/health" 2>/dev/null)" == 200 ]] && break
	sleep 3
done
log "health: $(head -c 160 "$F/health-start.json" 2>/dev/null)"

# ---------------------------------------------------------------- one rerank call
RERANK=FAIL
mkdir -p "$F/fixture-requests" "$F/one"
h fixture-requests "$D/fixture.json" "$F/fixture-requests" "$MODEL" >"$F/fixture-ids.txt"
FIRST=$(head -1 "$F/fixture-ids.txt")
cp "$F/fixture-requests/$FIRST.request.json" "$F/req/rerank-$FIRST.request.json"
code=$(curl -sS -m 300 -o "$F/req/rerank-$FIRST.response.json" -w '%{http_code}' \
	-H 'Content-Type: application/json' --data-binary "@$F/req/rerank-$FIRST.request.json" \
	"$API_URL/v1/rerank" || echo 000)
echo "$code" >"$F/req/rerank-$FIRST.status"
cp "$F/req/rerank-$FIRST.response.json" "$F/one/$FIRST.response.json"
ONE=$(python3 -I - "$D/fixture.json" "$F/one/$FIRST.response.json" "$FIRST" <<'PY'
import json, sys
fx = {q["id"]: q for q in json.load(open(sys.argv[1], encoding="utf-8"))["queries"]}
q = fx[sys.argv[3]]
try:
    res = json.load(open(sys.argv[2], encoding="utf-8"))["results"]
except (OSError, ValueError, KeyError):
    print("no results")
    sys.exit(1)
want = max(range(len(q["reference_logits"])), key=lambda i: q["reference_logits"][i])
got = res[0]["index"]
err = max(abs(r["relevance_score"] - q["reference_logits"][r["index"]]) for r in res)
print(f"top1 got={got} host={want} scores={len(res)} max_abs_logit_error={err:.3f}")
sys.exit(0 if got == want and len(res) == len(q["documents"]) else 1)
PY
) && [[ "$code" == 200 ]] && RERANK=PASS
log "rerank $FIRST: status=$code $ONE -> $RERANK"

# ---------------------------------------------------------------- validate-api.sh
# MODEL: a GGUF chat model on the console (compat), EMBED_MODEL: the catalogue
# embedding model already there (embed). Both read from /v1/models now.
curl -sS -m 10 -o "$F/models.json" "$API_URL/v1/models"
pick() { # $1 jq filter -> first matching id
	jq -r "[.data[] | select($1) | .id] | first // empty" "$F/models.json"
}
CHAT_MODEL=$(pick '.id == "lfm25-350m"')
[[ -n "$CHAT_MODEL" ]] || CHAT_MODEL=$(pick '.kind == "gguf" and .role == "" and .capabilities.tools')
EMBED=$(pick '.role == "embedding" and .origin == "catalogue"')
log "validate-api: MODEL=${CHAT_MODEL:-none} EMBED_MODEL=${EMBED:-none}"
declare -A VAPI
for mode in discovery embed compat; do
	if [[ $mode == embed && -z "$EMBED" ]] || [[ $mode == compat && -z "$CHAT_MODEL" ]]; then
		VAPI[$mode]="FAIL (no model for it on the console)"
		continue
	fi
	(cd "$WT" && MODEL="${CHAT_MODEL:-lfm25-350m}" EMBED_MODEL="$EMBED" XLLAMA_EXPECTED_PFN="$PFN" \
		./scripts/validate-api.sh "$mode") >"$F/validate-api-$mode.log" 2>&1
	rc=$?
	tail -4 "$F/validate-api-$mode.log"
	if ((rc == 0)); then VAPI[$mode]=PASS; else VAPI[$mode]="FAIL (rc=$rc)"; fi
	log "validate-api $mode: ${VAPI[$mode]}"
done

# ---------------------------------------------------------------- teardown
cleanup
"$CM/scripts/console-ensure-running.sh" 2>&1 | tail -1
FINAL_HEALTH=$(curl -sS -m 5 -o "$F/health-final.json" -w '%{http_code}' "$API_URL/health" 2>/dev/null)
log "final /health: ${FINAL_HEALTH:-no answer} (the API is on only if api.flag was there before)"
"$DEPLOY" list-dumps >"$F/dumps-after.txt" 2>&1
if diff -q "$F/dumps-before.txt" "$F/dumps-after.txt" >/dev/null; then DUMPS=PASS; else
	DUMPS=FAIL
	diff "$F/dumps-before.txt" "$F/dumps-after.txt" | head -10
fi
state_sha 9-after
if diff -q "$F/sha-0-before.txt" "$F/sha-9-after.txt" >/dev/null; then OWNER=PASS; else
	OWNER=FAIL
	diff "$F/sha-0-before.txt" "$F/sha-9-after.txt" | head -10
fi
filt() { grep -vE '(xllama\.log|api-port\.txt|-capabilities\.json|\.done	)' "$1" | sort; }
if diff <(filt "$F/walk-0-before.tsv") <(filt "$F/walk-9-after.tsv") >"$F/walk-diff.txt"; then WALK=IDENTICAL; else WALK=CHANGED; fi
if "$DEPLOY" is-running "$PFN" >/dev/null 2>&1; then RUNNING=PASS; else RUNNING=FAIL; fi

# ---------------------------------------------------------------- verdict
echo
echo "================ #1111 follow-up on the merged head — $(date -u +%FT%TZ) — $PFN (run $RUN_NO, $RUN_SHA)"
row() { printf '%-40s %-8s %s\n' "$1" "$2" "${3:-}"; }
row check verdict detail
row "rerank: first fixture query, host top-1" "$RERANK" "status=$code $ONE"
for mode in discovery embed compat; do
	row "validate-api.sh $mode" "${VAPI[$mode]%% *}" "${VAPI[$mode]#PASS}"
done
row "no new crash dump" "$DUMPS"
row "owner sha256 before = after" "$OWNER" "walk $WALK (followup/walk-diff.txt)"
row "LocalState restored" "$RESTORED" "manifest.json model.txt api.flag api-port.txt bench.flag diffuse.flag"
row "reranker files removed, folder empty" "$MODEL_GONE" "$MODEL_DIR"
row "app running after the slot" "$RUNNING" "final /health ${FINAL_HEALTH:-none}"
all="$RERANK ${VAPI[discovery]} ${VAPI[embed]} ${VAPI[compat]} $DUMPS $OWNER $RESTORED $MODEL_GONE $RUNNING"
if [[ "$all" == *FAIL* ]]; then echo "FOLLOW-UP: FAIL"; else echo "FOLLOW-UP: PASS"; fi
