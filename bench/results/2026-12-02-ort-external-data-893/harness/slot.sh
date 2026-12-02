#!/usr/bin/env bash
# #893 Series S slot: merged vs external-data (_xd_) layouts, preregistered in
# https://github.com/gianlucamazza/xllama/issues/893#issuecomment-7351638235
# (criteria 1-6; 7-8 need the catalogue PR's package and are N/A here).
#
# Installed build only, nothing is installed. Order: whisper-base, SmolLM2 360M,
# SmolLM2 1.7B; for each, merged then external data, back to back.
#   whisper: probe-asr.sh --model-dir stage/whisper-<layout> (folder models\asr-probe),
#            #555 EN fixture clip{0..4}-48k2.wav, refs.json, 4 runs, en.
#   SmolLM2: deploy.sh upload-dir stage/<m>-<layout> -> models\layout-probe, then
#            bench-xbox-ort.sh layout-probe --runs 4 (3 kept), then 3 greedy prompts
#            through the LAN API (temperature 0, max_tokens 48), then a 15 s idle
#            window with the model resident, then keep_alive 0.
#   Both layouts use the same folder name, so chat format and per-model sampling,
#   which follow the model id, are identical; this is stricter than benching the
#   merged catalogue folder and changes no criterion.
#   external layouts: 3 restarts with the model loaded (criterion 6).
# A Device Portal sampler records the xllama process every second (samples.jsonl,
# labelled per phase). Only one 1.7B layout is on Q: at a time; every probe file
# is deleted at the end (Device Portal cannot delete folders: the empty
# models\layout-probe and models\asr-probe folders stay).
# Host staging (sha256-verified hard links): stage.py, already run into stage/.
# Before/after: recursive LocalState walk + owner-file sha256 (raw copies kept).
set -uo pipefail
# shellcheck disable=SC1090
source ~/.config/xllama/xbox-env
D=$HOME/.cache/xllama-runs/2026-12-03-extdata-893
REPO=/srv/data/@projects/github/gianlucamazza/xllama
W=$HOME/.cache/xllama-wt/extdata-slot
S=$D/stage
F=$HOME/.cache/xllama-asr/fixture
API="http://${XBOX_IP}:${XLLAMA_API_PORT:-11434}"
PROMPTS=("The capital of France is" "Write a short poem about the sea." "def fibonacci(n):")
mkdir -p "$D"
log() { printf '[%s] %s\n' "$(date +%T)" "$*" | tee -a "$D/slot.log"; }

# --- worktree at current origin/main --------------------------------------
git -C "$REPO" fetch -q --no-recurse-submodules origin || {
	echo "STOP: fetch failed"
	exit 1
}
if [[ ! -d "$W" ]]; then
	git -C "$REPO" worktree add -q --detach "$W" origin/main || exit 1
fi
cd "$W" || exit 1
git checkout -q --detach origin/main || exit 1
DEPLOY=./scripts/deploy.sh
log "worktree $W at $(git rev-parse --short HEAD)"

for d in whisper-merged whisper-xd s360m-merged s360m-xd s1.7b-merged s1.7b-xd; do
	[[ -d "$S/$d" ]] || {
		log "STOP: stage/$d missing (run stage.py)"
		exit 1
	}
done

PFN=$($DEPLOY pfn 2>/dev/null)
[[ -n "$PFN" ]] || {
	log "STOP: xllama not installed"
	exit 1
}
PF=$(printf '%s' "$PFN" | sed 's/_[0-9][0-9.]*_[^_]*__/_/')
log "pfn=$PFN family=$PF"

health() { curl -s -m 5 -o /dev/null -w '%{http_code}' "$API/health" 2>/dev/null; }
wait_health() { # $1 timeout s
	local deadline=$((SECONDS + $1))
	while ((SECONDS < deadline)); do
		[[ "$(health)" == 200 ]] && return 0
		sleep 3
	done
	return 1
}
label() { printf '%s' "$1" >"$D/label"; }

owner_sha() { # $1 pfn $2 out $3 walk $4 keep-dir (copies kept for restore)
	local dir="$4" rel name sub
	mkdir -p "$dir"
	: >"$2"
	grep -E '^(chats\\|training\\samples\.jsonl|settings\.json|model\.txt|api\.flag)' "$3" | cut -f1 | while read -r rel; do
		name=${rel##*\\}
		sub=""
		[[ "$rel" == *\\* ]] && sub=${rel%\\*}
		if $DEPLOY fetch-file "$1" "$name" "$dir/$name" "$sub" >/dev/null 2>&1; then
			printf '%s  %s\n' "$(sha256sum "$dir/$name" | cut -d' ' -f1)" "$rel" >>"$2"
		else
			printf 'FETCH-FAILED  %s\n' "$rel" >>"$2"
		fi
	done
}

remote_files() { # $1 subdir under LocalState -> "name<TAB>size" per file
	$DEPLOY list-localstate "$PFN" "$1" 2>/dev/null | python3 -I -c 'import json, sys
try:
    items = json.load(sys.stdin).get("Items") or []
except ValueError:
    items = []
for i in items:
    if i.get("Type") == 32:
        print(i["Name"] + "\t" + str(i.get("FileSize", 0)))'
}

clear_dir() { # $1 folder under models\ ; deletes every file, logs what is left
	local name
	while IFS=$'\t' read -r name _; do
		[[ -n "$name" ]] && $DEPLOY delete-file "$PFN" "$name" "models\\$1" >/dev/null 2>&1
	done < <(remote_files "models\\$1")
	local left
	left=$(remote_files "models\\$1" | cut -f1 | tr '\n' ' ')
	log "models\\$1 after delete: ${left:-no files} (empty folder stays)"
	[[ -z "$left" ]]
}

free_mb() { # restart the app; the storage line it logs at launch has available_mb
	$DEPLOY restart-app "$PFN" >/dev/null 2>&1
	wait_health 180 || true
	$DEPLOY get-log 2>/dev/null | grep -o 'available_mb=[0-9]*' | tail -1 | cut -d= -f2
}

need_space() { # $1 local layout dir: stop unless free >= 2 x its size
	local size free
	size=$(du -smL "$1" | cut -f1)
	free=$(free_mb)
	log "space: layout $(basename "$1") ${size} MB, console available ${free:-unknown} MB (need $((2 * size)))"
	if [[ -z "$free" ]] || ((free < 2 * size)); then
		log "STOP: not enough free space on Q: for $(basename "$1")"
		exit 3
	fi
}

upload_layout() { # $1 local dir -> models\layout-probe, sizes verified
	need_space "$1"
	clear_dir layout-probe || {
		log "STOP: models\\layout-probe not empty"
		exit 4
	}
	label "upload-$(basename "$1")"
	$DEPLOY upload-dir "$1" "$PFN" 'models\layout-probe' >>"$D/slot.log" 2>&1 || {
		log "STOP: upload-dir $(basename "$1") failed"
		exit 4
	}
	local want got
	want=$(cd "$1" && for f in *; do printf '%s\t%s\n' "$f" "$(stat -c %s "$f")"; done | sort)
	got=$(remote_files 'models\layout-probe' | sort)
	if [[ "$want" != "$got" ]]; then
		log "STOP: models\\layout-probe does not match $(basename "$1")"
		printf 'want:\n%s\ngot:\n%s\n' "$want" "$got" >>"$D/slot.log"
		exit 4
	fi
	log "uploaded $(basename "$1") (sizes match)"
}

chat() { # $1 prompt $2 max_tokens -> response JSON on stdout
	python3 -I -c 'import json, sys
print(json.dumps({"model": "layout-probe", "stream": False, "temperature": 0,
                  "max_tokens": int(sys.argv[2]),
                  "messages": [{"role": "user", "content": sys.argv[1]}]}))' "$1" "$2" |
		curl -s -m 900 -H 'Content-Type: application/json' --data-binary @- "$API/v1/chat/completions"
}

unload() {
	curl -s -m 60 -H 'Content-Type: application/json' \
		--data-binary '{"model":"layout-probe","keep_alive":0}' "$API/api/generate" >>"$D/slot.log" 2>&1
	echo >>"$D/slot.log"
}

greedy() { # $1 short $2 layout: 3 prompts, then the idle window
	local raw="$D/greedy-$1-$2.raw.jsonl" p
	: >"$raw"
	wait_health 180 || log "WARN: /health not 200 before greedy $1-$2"
	label "api-$1-$2"
	for p in "${PROMPTS[@]}"; do
		chat "$p" 48 | tr -d '\n' >>"$raw"
		echo >>"$raw"
	done
	python3 -I -c 'import json, sys
out = []
for line in open(sys.argv[1]):
    try:
        out.append(json.loads(line)["choices"][0]["message"]["content"])
    except (ValueError, KeyError, IndexError, TypeError):
        out.append(None)
json.dump(out, open(sys.argv[2], "w"), indent=1)' "$raw" "$D/greedy-$1-$2.json"
	label "idle-$1-$2"
	sleep 15
	label ""
	unload
	log "greedy $1-$2: $(python3 -I -c 'import json,sys; print([None if c is None else c[:40] for c in json.load(open(sys.argv[1]))])' "$D/greedy-$1-$2.json")"
}

bench() { # $1 short $2 layout
	label "bench-$1-$2"
	XLLAMA_BENCH_HARDWARE=xbox-series-s ./scripts/bench-xbox-ort.sh layout-probe --runs 4 \
		--timeout 900 --out "$D/bench-$1-$2.csv" >"$D/bench-$1-$2.log" 2>&1 ||
		log "WARN: bench $1-$2 exited non-zero (see bench-$1-$2.log)"
	label ""
	log "bench $1-$2: $(tail -n +2 "$D/bench-$1-$2.csv" 2>/dev/null | cut -d, -f6-9 | tr '\n' ' ')"
}

restart_check() { # $1 short $2 index $3 ok-flag $4 detail
	printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >>"$D/restarts.tsv"
	log "restart $1 #$2 ok=$3 $4"
}

restarts_smollm() { # $1 short, external layout resident in models\layout-probe
	local i code content
	for i in 1 2 3; do
		label "restart-$1-$i"
		$DEPLOY restart-app "$PFN" >/dev/null 2>&1
		if ! wait_health 180; then
			restart_check "$1" "$i" 0 "health $(health)"
			continue
		fi
		content=$(chat "${PROMPTS[0]}" 8 | python3 -I -c 'import json, sys
try:
    print(json.load(sys.stdin)["choices"][0]["message"]["content"].strip()[:40])
except Exception:
    print("")')
		code=$(health)
		if [[ -n "$content" && "$code" == 200 ]]; then
			restart_check "$1" "$i" 1 "health 200, reply '$content'"
		else
			restart_check "$1" "$i" 0 "health $code, reply '$content'"
		fi
		unload
	done
	label ""
}

# --- after block: always runs ----------------------------------------------
SAMPLER_PID=""
finish() {
	local rc=$?
	label ""
	if [[ -n "$SAMPLER_PID" ]]; then
		kill "$SAMPLER_PID" 2>/dev/null
		wait "$SAMPLER_PID" 2>/dev/null
	fi
	log "=== after (exit $rc) ==="
	$DEPLOY stop-app "$PFN" >/dev/null 2>&1
	sleep 3
	clear_dir layout-probe
	clear_dir asr-probe
	$DEPLOY list-dumps >"$D/dumps-after.json" 2>/dev/null
	$DEPLOY get-log >"$D/xllama.log" 2>/dev/null
	"$HOME/.cache/xllama-wt/console-main/scripts/console-ensure-running.sh" 2>&1 | tail -1 | tee -a "$D/slot.log"
	log "/health: $(health)"
	python3 "$D/walk.py" "$DEPLOY" "$PFN" >"$D/walk-after.tsv" || log "WARN: after-walk failed"
	owner_sha "$PFN" "$D/owner-after.sha" "$D/walk-after.tsv" "$D/owner-after"
	if diff "$D/owner-before.sha" "$D/owner-after.sha" >>"$D/slot.log"; then log "OWNER IDENTICAL"; else log "OWNER FILES DIFFER (see slot.log)"; fi
	filt() { grep -vE '(-result\.|\.done	|xllama\.log|api-port\.txt|autopilot|diffuse-out\.png|-capabilities\.json|^bench|inference-stall|asr-)' "$1" | sort; }
	if diff <(filt "$D/walk-before.tsv") <(filt "$D/walk-after.tsv") >"$D/walk.diff"; then log "WALK IDENTICAL"; else log "WALK DIFFERS: $(wc -l <"$D/walk.diff") lines in walk.diff"; fi
	log "health after: $(curl -s -m 5 "$API/health" | head -c 120)"
	echo "=== summary ===" | tee -a "$D/slot.log"
	python3 -I "$D/summarize.py" "$D" 2>&1 | tee -a "$D/slot.log"
}
trap finish EXIT

# shellcheck disable=SC1091
source ./scripts/wdp-curl-auth.sh
wdp_setup_curl_auth
BASE_URL=$(wdp_base_url)

# --- before ----------------------------------------------------------------
log "=== before ==="
if [[ "$(health)" != 200 ]]; then
	log "STOP: LAN API /health is not 200 (criteria 4 and 6 need it)"
	exit 2
fi
python3 "$D/walk.py" "$DEPLOY" "$PFN" >"$D/walk-before.tsv" || {
	log "STOP: listing failed"
	exit 1
}
owner_sha "$PFN" "$D/owner-before.sha" "$D/walk-before.tsv" "$D/owner-before"
log "owner files: $(wc -l <"$D/owner-before.sha"), walk entries: $(wc -l <"$D/walk-before.tsv")"
$DEPLOY list-dumps >"$D/dumps-before.json" 2>/dev/null
: >"$D/restarts.tsv"
label ""
python3 -I "$D/sampler.py" "$PF" "$D/label" "$D/samples.jsonl" -- "${CURL_AUTH[@]}" \
	"$BASE_URL/api/resourcemanager/processes" &
SAMPLER_PID=$!

# --- whisper-base ----------------------------------------------------------
for L in merged xd; do
	need_space "$S/whisper-$L"
	keep=()
	[[ $L == xd ]] && keep=(--keep-model)
	label "probe-whisper-$L"
	./scripts/probe-asr.sh --model-dir "$S/whisper-$L" --clips "$F"/clip{0,1,2,3,4}-48k2.wav \
		--refs "$F/refs.json" --runs 4 --language en --out "$D/whisper-$L.json" \
		--raw-out "$D/raw-whisper-$L" "${keep[@]}" >"$D/probe-whisper-$L.log" 2>&1 ||
		log "WARN: probe whisper-$L exited non-zero (see probe-whisper-$L.log)"
	label ""
	log "whisper-$L: $(tail -3 "$D/probe-whisper-$L.log" | tr '\n' ' ')"
done
for i in 1 2 3; do
	label "restart-whisper-$i"
	if ./scripts/probe-asr.sh --model-id asr-probe --skip-model-upload --clips "$F/clip0-48k2.wav" \
		--runs 1 --language en --out "$D/restart-whisper-$i.json" >"$D/restart-whisper-$i.log" 2>&1 &&
		[[ "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$D/restart-whisper-$i.json" 2>/dev/null)" == ok ]] &&
		wait_health 180; then
		restart_check whisper "$i" 1 "probe ok, health 200"
	else
		restart_check whisper "$i" 0 "probe or health failed (restart-whisper-$i.log), health $(health)"
	fi
done
label ""
$DEPLOY stop-app "$PFN" >/dev/null 2>&1
sleep 3
clear_dir asr-probe

# --- SmolLM2 360M and 1.7B -------------------------------------------------
for M in s360m s1.7b; do
	for L in merged xd; do
		upload_layout "$S/$M-$L"
		bench "$M" "$L"
		greedy "$M" "$L"
		[[ $L == xd ]] && restarts_smollm "$M"
		$DEPLOY stop-app "$PFN" >/dev/null 2>&1
		sleep 3
		clear_dir layout-probe || {
			log "STOP: could not empty models\\layout-probe after $M-$L"
			exit 4
		}
	done
done
log "=== measurements done ==="
