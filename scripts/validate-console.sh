#!/usr/bin/env bash
# validate-console.sh — drive the xllama autopilot to validate the live XAML UI
# on Xbox with deterministic PASS/FAIL verdicts, no human at the pad.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/validate-console.sh <routing|settings|gguf|longchat|longchat-repeat|kvsnap|coderpaste|thinkcut|thinkdone|genroom|taesd|dictation|micdictation|store|all>
#   XLLAMA_CHAT_JOURNAL=/path/to/chat-cleanup.pending ./scripts/validate-console.sh cleanup
#
# cleanup retries verified removal of chats listed in XLLAMA_CHAT_JOURNAL
# (the retained chat-cleanup.pending from a failed gate). It does not run a gate.
#
# Requires: an installed xllama build with the autopilot (>= 1.1.3.0; the
# settings ops need >= 1.4.0.606), the relevant models already in LocalState.
# The routing gate needs BOTH smollm2-360m-cpu-int4 and smollm2-360m-dml-fp16-v2
# — #91 was root-caused and GPU text routing is live again for the -v2
# parity-validated asset, so the old "dml model not needed" note no longer holds.
# settings needs smollm2-360m-cpu-int4; gguf needs lfm25-350m; taesd needs
# sd-turbo-fp16. Plus XBOX_IP/USER/PASS env. Seed with scripts/provision-models.sh.
#
# longchat and kvsnap run on lfm25-350m. XLLAMA_GATE_MODEL=<catalogue id> runs
# them on another GGUF chat model instead (a candidate's context-shift and
# snapshot checks before its catalogue entry, #525); the model must already be
# in LocalState and in the catalogue the app reads (a LocalState override
# counts).
#
# taesd waits until the app is idle before generate_image (launch preload of
# the last chat model holds the compute slot and the busy guard rejects the
# image). Override the wait with XLLAMA_TAESD_READY_TIMEOUT_S (default 120).
# The wait_idle op polls every 250 ms and requires three consecutive idle
# reads. A diffuse-result.csv row is accepted only when it was written during
# this run; a stale last row is a FAIL. max_sampled_private_ws_mb is the max
# of PrivateWorkingSet sampled every XLLAMA_TAESD_WS_SAMPLE_S seconds
# (default 5), matched by package family from the installed PFN (override
# XLLAMA_PACKAGE_FAMILY). It is not a peak.
#
# dictation is not part of `all`: no speech fixture ships in the repo, so the
# operator supplies a recorded clip and what it says (DICTATE_CLIP,
# DICTATE_LANGUAGE, DICTATE_MODEL, DICTATE_EXPECT; see validate_dictation).
# Nor is micdictation: it records from a microphone that must be plugged in.
#
# Contract per subcommand: upload chats/autopilot.json + autopilot.flag,
# restart the app, poll LocalState\autopilot-done.txt, fetch xllama.log, and
# grep the log for the verdict. Exit 0 = PASS, non-zero = FAIL. The autopilot
# ends every script with a `quit` action so the app exits itself.
#
# The console is left as found (#645). Gates seed settings.json and their
# set_model / set_sampling / set_* ops persist test values, so before the first
# gate the script saves the user's settings.json (or notes there was none) and
# the EXIT handler puts it back after a verified stop, on success, failure and
# interrupt alike. When the app was running before the first gate, the handler
# relaunches it, so the LAN API comes back. `cleanup` does neither.

set -euo pipefail

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-curl-auth.sh"
BASE_URL="$(wdp_base_url)"
wdp_setup_curl_auth

CSRF_TOKEN=$(curl "${CURL_AUTH[@]}" "${BASE_URL}/" -o /dev/null -D - 2>/dev/null |
	sed -n 's/.*[Cc][Ss][Rr][Ff]-[Tt]oken=\([^;[:space:]]*\).*/\1/p' |
	tr -d '\r' | head -n1)
[[ -z "$CSRF_TOKEN" ]] && echo "Warning: no CSRF token — POST/DELETE may fail" >&2

PFN=$("${DEPLOY}" pfn 2>/dev/null)
[[ -z "$PFN" ]] && {
	echo "Error: xllama not found — deploy it first" >&2
	exit 1
}

# Single source of truth for the routing threshold: read it from the header that
# decide_routing() actually uses. Hardcoding it here is what broke this gate when
# the constant was retuned 600 -> 1550 in #129.
ROUTING_THRESHOLD=$(sed -n 's/.*int token_threshold = \([0-9]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/routing_policy.h" | head -n1)
if ! [[ "$ROUTING_THRESHOLD" =~ ^[0-9]+$ ]]; then
	echo "Error: could not read token_threshold from include/xllama/routing_policy.h" >&2
	exit 1
fi
# The decoy must clear the routing threshold in REAL tokens while staying under
# the context trimmer's budget in ESTIMATED tokens — BuildPrompt runs first and
# drops any turn over budget, which is #133. Both constants come from the same
# header so the decoy tracks a retune of either.
TRIM_BUDGET=$(sed -n 's/.*kMaxPromptTokens = \([0-9]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/routing_policy.h" | head -n1)
EST_CHARS_PER_TOK=$(sed -n 's/.*kEstimatedCharsPerToken = \([0-9.]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/routing_policy.h" | head -n1)
if ! [[ "$TRIM_BUDGET" =~ ^[0-9]+$ ]] || [[ -z "$EST_CHARS_PER_TOK" ]]; then
	echo "Error: could not read kMaxPromptTokens / kEstimatedCharsPerToken from" \
		"include/xllama/routing_policy.h" >&2
	exit 1
fi
# kMaxPromptTokens is the estimate ceiling the app actually trims by, and it does
# not depend on n_predict (the reply's room is enforced later and exactly, by
# fit_prompt). trim_ceiling stays as the one place a gate asks for that number, so
# a future retune cannot leave a payload sized against a constant the app no
# longer uses — the #133 failure mode.
DEFAULT_N_CTX=$(sed -n 's/.*kDefaultNCtx = \([0-9]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/inference_params.h" | head -n1)
RESERVED_GEN=$(sed -n 's/.*kReservedGenerationTokens = \([0-9]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/routing_policy.h" | head -n1)
if ! [[ "$DEFAULT_N_CTX" =~ ^[0-9]+$ ]] || ! [[ "$RESERVED_GEN" =~ ^[0-9]+$ ]]; then
	echo "Error: could not read kDefaultNCtx / kReservedGenerationTokens" >&2
	exit 1
fi
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/lan-api-defaults.sh" # XLLAMA_DEFAULT_API_PORT
# trim_ceiling <n_predict> — the estimated-token budget a gate's payload must fit
# under on the shipping context, for the n_predict that gate sets.
# trim_ceiling <n_ctx> — the estimated-token ceiling a gate's payload must fit
# under. n_predict is deliberately NOT an input: the reply's room is enforced
# later and exactly, by fit_prompt.
trim_ceiling() {
	local n_ctx="$1" budget
	if ((n_ctx == DEFAULT_N_CTX)); then
		echo "$TRIM_BUDGET"
		return
	fi
	budget=$((n_ctx - RESERVED_GEN))
	((budget < 256)) && budget=256
	echo "$budget"
}

# A trial must never silently measure a different installed package.
if [[ -n "${XLLAMA_EXPECTED_PFN:-}" && "$PFN" != "$XLLAMA_EXPECTED_PFN" ]]; then
	echo "Error: installed package $PFN differs from expected $XLLAMA_EXPECTED_PFN" >&2
	exit 1
fi

TMPDIR_LOCAL=$(mktemp -d)
VAE_CACHE="" # set by validate_taesd; read by the common EXIT handler
VAE_RESTORE_PENDING=0
# set by backup_user_settings before the first gate; read by restore_user_settings
SETTINGS_BACKUP="${TMPDIR_LOCAL}/settings.user.json"
SETTINGS_USER_ABSENT=0
SETTINGS_RESTORE_PENDING=0
APP_WAS_RUNNING=0 # recorded before the first gate; console_exit relaunches when 1
TAESD_SAMPLER_PID="" # background PrivateWorkingSet sampler; killed on every exit
# shellcheck source=scripts/console-run-log.sh
source "${SCRIPT_DIR}/console-run-log.sh"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/wdp-file-upload.sh"
# shellcheck source=scripts/console-temp-chats.sh
source "${SCRIPT_DIR}/console-temp-chats.sh"
# shellcheck source=scripts/console-localstate-restore.sh
source "${SCRIPT_DIR}/console-localstate-restore.sh"

console_exit() {
	local rc="$1" preserve=0 vae_failed=0 settings_failed=0
	trap - EXIT
	if [[ -n "${TAESD_SAMPLER_PID:-}" ]]; then
		kill "$TAESD_SAMPLER_PID" 2>/dev/null || true
		wait "$TAESD_SAMPLER_PID" 2>/dev/null || true
		TAESD_SAMPLER_PID=""
	fi
	if ! cleanup_temp_chats; then
		rc=1
		preserve=1
	fi
	if ((${SETTINGS_RESTORE_PENDING:-0})); then
		echo "  restoring the user's settings.json ..." >&2
		restore_user_settings || {
			rc=1
			preserve=1
			settings_failed=1
		}
	fi
	# prompt.txt, diffuse-progress.txt and diffuse-out.png(.done) (taesd's
	# generate_image; run_autopilot deletes the progress file), after the settings restore stopped the app
	# (#1112). A failure names the file and its copy.
	if ! localstate_restore; then
		rc=1
		preserve=1
	fi
	if ((VAE_RESTORE_PENDING)); then
		echo "  restoring full VAE decoder ..." >&2
		upload_file "${VAE_CACHE}/full_vae.onnx" "models\\sd-turbo-fp16\\vae_decoder" "model.onnx" || {
			rc=1
			preserve=1
			vae_failed=1
		}
	fi
	if ((preserve)); then
		printf '1\n' >"${TMPDIR_LOCAL}/.xllama-console-recovery" || true
		echo "  FAIL: cleanup incomplete; recovery files retained in ${TMPDIR_LOCAL}" >&2
		echo "  Retry: XLLAMA_CHAT_JOURNAL=${CHAT_JOURNAL} $0 cleanup" >&2
		if ((vae_failed)); then
			echo "  VAE restore still pending; recover with ./scripts/provision-models.sh sd-turbo-fp16 or re-upload ${VAE_CACHE}/full_vae.onnx" >&2
		fi
		if ((settings_failed)); then
			if ((SETTINGS_USER_ABSENT)); then
				echo "  settings.json restore still pending; the user had none: delete LocalState\\settings.json" >&2
			else
				echo "  settings.json restore still pending; re-upload ${SETTINGS_BACKUP} as LocalState\\settings.json" >&2
			fi
		fi
	fi
	# Leave the app as found: relaunch it when it was running before the first
	# gate. Drop any autopilot.flag first, so a gate interrupted between the flag
	# upload and its launch is not replayed by this one.
	if ((${APP_WAS_RUNNING:-0})); then
		echo "  relaunching xllama (it was running before the gates) ..." >&2
		delete_file "autopilot.flag"
		start_app
	fi
	if ((!preserve)); then
		release_original_recovery_dir
		rm -rf "$TMPDIR_LOCAL"
	fi
	# console tests extract this function without sourcing wdp-curl-auth.sh
	if declare -F wdp_curl_auth_cleanup >/dev/null 2>&1; then
		wdp_curl_auth_cleanup
	fi
	exit "$rc"
}
trap 'console_exit "$?"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

# --- WDP helpers (same idioms as bench-xbox-ort.sh) ------------------------

_curl_post_file() {
	local local_path="$1" path_param="$2" filename="${3:-}"
	wdp_upload_file_request \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}" \
		"$local_path" "$filename"
}

# upload_file <local> [remote_subdir] [remote_name]
upload_file() {
	local local_path="$1" remote_dir="${2:-}" remote_name="${3:-}"
	if [[ -n "$remote_dir" ]]; then
		"${DEPLOY}" mkdir-localstate "$PFN" "$remote_dir" >/dev/null
	fi
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	_curl_post_file "$local_path" "$path_param" "$remote_name"
}

# fetch_file <remote_name> <dest> [remote_subdir]
fetch_file() {
	local remote_name="$1" dest="$2" remote_dir="${3:-}"
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	curl "${CURL_AUTH[@]}" -o "$dest" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}&filename=${remote_name}" \
		2>/dev/null || true
}

delete_file() {
	local remote_name="$1" remote_dir="${2:-}"
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X DELETE \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}&filename=${remote_name}" \
		>/dev/null 2>&1 || true
}

stop_app() {
	# deploy.sh encodes the package parameter and rejects real portal errors.
	"${DEPLOY}" stop-app "$PFN" >&2 || return 1
	sleep 2
}

start_app() {
	"${DEPLOY}" start-app "$PFN" >/dev/null
}

restart_app() {
	stop_app || return 1
	start_app
}

# True when <name> is absent from LocalState (HTTP 404).
file_absent() {
	local remote_name="$1" code
	code=$(curl "${CURL_AUTH[@]}" -o /dev/null -w "%{http_code}" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState&filename=${remote_name}" 2>/dev/null || echo "000")
	[[ "$code" == "404" ]]
}

# --- console state the run must leave as found (#645) -----------------------

# app_running — 0 when the installed package has a live process, 1 when it has
# none, 2 when the process list could not be read.
app_running() {
	curl "${CURL_AUTH[@]}" "${BASE_URL}/api/resourcemanager/processes" 2>/dev/null |
		PFN="$PFN" python3 -c '
import json, os, sys
try:
    procs = json.load(sys.stdin).get("Processes", [])
except Exception:
    sys.exit(2)
pfn = os.environ["PFN"]
sys.exit(0 if any(p.get("PackageFullName") == pfn for p in procs) else 1)
'
}

# record_app_state — run once before the first gate. An unreadable process list
# is reported and counts as "not running": relaunching an app the user had
# closed would be the worse surprise.
record_app_state() {
	local rc=0
	app_running || rc=$?
	case "$rc" in
	0) APP_WAS_RUNNING=1 ;;
	1) APP_WAS_RUNNING=0 ;;
	*)
		APP_WAS_RUNNING=0
		echo "  WARN: could not read the process list; xllama will not be relaunched" >&2
		;;
	esac
}

# backup_user_settings — keep the user's settings.json (or the fact that there
# was none) before any gate seeds its own. Stops the app first so the copy is
# the state on disk, not one a live app is about to rewrite. Fails closed:
# without a usable copy no gate may overwrite the file.
backup_user_settings() {
	stop_app || return 1
	: >"$SETTINGS_BACKUP"
	if file_absent "settings.json"; then
		SETTINGS_USER_ABSENT=1
	else
		SETTINGS_USER_ABSENT=0
		fetch_file "settings.json" "$SETTINGS_BACKUP"
		# fetch_file ignores HTTP errors, so a portal error body would land here.
		# The app always writes at least one of these keys.
		if ! python3 - "$SETTINGS_BACKUP" <<'PY'; then
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
keys = ("schema", "sampling", "model", "system_prompt", "routing")
sys.exit(0 if isinstance(s, dict) and any(k in s for k in keys) else 1)
PY
			echo "  FAIL: could not back up settings.json; no gate runs" >&2
			return 1
		fi
	fi
	SETTINGS_RESTORE_PENDING=1
}

# restore_user_settings — put back what backup_user_settings saw. Restores only
# after a verified stop (a live app can rewrite settings.json) and stays pending
# on any failure, so console_exit retries and keeps the copy.
restore_user_settings() {
	((SETTINGS_RESTORE_PENDING)) || return 0
	if ! stop_app; then
		echo "  WARN: stop_app failed; settings.json not restored" >&2
		return 1
	fi
	if ((SETTINGS_USER_ABSENT)); then
		delete_file "settings.json"
		if ! file_absent "settings.json"; then
			echo "  WARN: the gate's settings.json is still on the console" >&2
			return 1
		fi
	elif ! upload_file "$SETTINGS_BACKUP" "" "settings.json"; then
		echo "  WARN: settings.json not restored; the user's copy is ${SETTINGS_BACKUP}" >&2
		return 1
	fi
	SETTINGS_RESTORE_PENDING=0
	echo "  restored the user's settings.json" >&2
}

# --- failure screenshots ---------------------------------------------------
#
# Every verdict in this script comes from grepping xllama.log, and once that was
# not enough: the app died at launch with no log, no crash dump and no WER
# report, and only a Device Portal screenshot showed why — a "Sign in to start
# this app (0x8004090a)" dialog (docs/dml-metacommands-runbook.md). The
# capability was already there; the gate simply did not use it.
#
# The poll loop keeps the last two frames; they are written out only when a gate
# fails. What that is worth depends on the failure class, and the first console
# run of this feature corrected the original claim:
#   * autopilot "error:" — ApRun writes the marker WITHOUT exiting
#     (MainPage.cpp), so the app is still on screen showing the broken state.
#     This is the case the frames were built for and they deliver it.
#   * timeout — the app is alive, most likely stuck. Same.
#   * marker "ok" but the log grep rejects — every gate script ends with `quit`,
#     and that path DOES exit. Two frames were supposed to cover this by keeping
#     an earlier one; measured, they often do not. Polling is every 10 s and a
#     gate can finish in ~20 s, so both frames can land after the app is gone —
#     observed, both showing Dev Home. Do not read a Dev Home frame as a UI
#     fault; for this class the log is the evidence and the frames are a bonus.
#
# Which gates take frames DURING the run, and why it is a list rather than a
# rate. Exactly one gate asserts a duration — taesd, on a VAE decode under
# 1000 ms — and a screenshot is GPU work on the same SoC. Sampling less often
# everywhere would not remove that collision, only make it rarer while also
# halving the evidence for the eight gates that time nothing. So: every poll for
# the gates with no timing assertion, and none mid-run for taesd.
#
# What taesd gives up is nothing it needed. Its two failures are an image
# generation error, which leaves the app on screen and takes the autopilot
# "error:" path where the end-of-run frame is the right one anyway; and the
# vae_ms assertion, whose evidence is a number already in the log that no
# screenshot improves.
#
# XLLAMA_GATE_SHOTS=0 disables capture entirely.
SHOTS_DIR="${XLLAMA_GATE_SHOTS_DIR:-${TMPDIR:-/tmp}/xllama-gate-shots}"
GATES_NO_MIDRUN_SHOTS=" taesd "
RING_MIDRUN=1

grab_screenshot() {
	local dest="$1"
	curl "${CURL_AUTH[@]}" -o "$dest" --fail "${BASE_URL}/ext/screenshot" >/dev/null 2>&1 || return 1
}

_ring_grab() {
	[[ -f "${TMPDIR_LOCAL}/ring-1.png" ]] &&
		mv -f "${TMPDIR_LOCAL}/ring-1.png" "${TMPDIR_LOCAL}/ring-0.png"
	grab_screenshot "${TMPDIR_LOCAL}/ring-1.png" || rm -f "${TMPDIR_LOCAL}/ring-1.png"
	return 0
}

# Called from the poll loop; keeps ring-0.png (older) and ring-1.png (newer).
ring_tick() {
	[[ "${XLLAMA_GATE_SHOTS:-1}" == "0" ]] && return 0
	((RING_MIDRUN == 1)) || return 0
	_ring_grab
}

ring_reset() { rm -f "${TMPDIR_LOCAL}/ring-0.png" "${TMPDIR_LOCAL}/ring-1.png"; }

# The frame for the moment a run ends. Taken for every gate, including the ones
# that skip mid-run frames — by then there is nothing left to perturb.
ring_tick_now() {
	[[ "${XLLAMA_GATE_SHOTS:-1}" == "0" ]] && return 0
	_ring_grab
}

# Persist whatever the ring holds. Called only on a failing gate.
save_fail_shots() {
	local gate="$1" saved=0 i f
	[[ "${XLLAMA_GATE_SHOTS:-1}" == "0" ]] && return 0
	for i in 0 1; do
		[[ -f "${TMPDIR_LOCAL}/ring-${i}.png" ]] || continue
		mkdir -p "$SHOTS_DIR"
		cp "${TMPDIR_LOCAL}/ring-${i}.png" "${SHOTS_DIR}/${gate}-${i}.png"
		saved=$((saved + 1))
	done
	if ((saved > 1)); then
		echo "  Screenshots of the failing run: ${SHOTS_DIR}/${gate}-*.png" \
			"(${gate}-1.png is the later frame)" >&2
	elif ((saved == 1)); then
		# Naming the missing frame would send the reader looking for a file that
		# is not there. Say which one survived instead.
		f=$([[ -f "${SHOTS_DIR}/${gate}-1.png" ]] && echo "1" || echo "0")
		echo "  One screenshot of the failing run: ${SHOTS_DIR}/${gate}-${f}.png" >&2
	else
		# Not a cadence problem: every run ends with a forced grab, so zero frames
		# means GET /ext/screenshot itself failed — console unreachable, or WDP
		# refusing. Say that, rather than blaming the sampling interval.
		echo "  No screenshot captured for ${gate}: GET /ext/screenshot failed" >&2
	fi
	# ...and the log, which for several gates is the ONLY useful evidence. A
	# kvsnap failure looks like a normal chat on screen: the defect is in the
	# prompt-token counts, not in anything visible. Under `all` the app restarts
	# per gate and truncates xllama.log, so by the time the suite ends the
	# failing gate's log is gone — which is exactly what blocked #216 from being
	# diagnosed on its first occurrence. fetch_log already sliced this run's
	# portion; keep it next to the frames.
	if [[ -f "${TMPDIR_LOCAL}/xllama.log" ]]; then
		mkdir -p "$SHOTS_DIR"
		cp "${TMPDIR_LOCAL}/xllama.log" "${SHOTS_DIR}/${gate}.log"
		echo "  App log of the failing run: ${SHOTS_DIR}/${gate}.log" >&2
	fi
}

# Poll autopilot-done.txt; echoes its content, returns non-zero on timeout.
wait_autopilot_done() {
	local timeout_s="${1:-900}" out="${TMPDIR_LOCAL}/done.txt"
	# Wall-clock deadline rather than a tick count: a poll iteration now also
	# grabs a screenshot, so "10 per iteration" would understate real elapsed
	# time and silently stretch the declared timeout.
	local start=$SECONDS deadline=$((SECONDS + timeout_s))
	echo "  Waiting for autopilot-done.txt (timeout ${timeout_s}s)..." >&2
	while ((SECONDS < deadline)); do
		: >"$out"
		fetch_file "autopilot-done.txt" "$out"
		# A real marker is "ok" or "error: ..."; a 404 body contains neither.
		if grep -qE '^(ok|error:)' "$out" 2>/dev/null; then
			echo "  Done after $((SECONDS - start))s." >&2
			# One last frame: on the "error:" path the app is still on screen
			# showing exactly what broke, and that is the frame worth having.
			ring_tick_now
			cat "$out"
			return 0
		fi
		sleep 10
		ring_tick
	done
	echo "  Timeout waiting for autopilot-done.txt" >&2
	ring_tick_now
	return 1
}

# Upload autopilot.json (from stdin) + a fresh autopilot.flag, clear stale
# markers, restart, and wait. Echoes the done-marker content.
run_autopilot() {
	local timeout_s="${1:-900}"
	reset_run_log
	cat >"${TMPDIR_LOCAL}/autopilot.json"
	printf 'go' >"${TMPDIR_LOCAL}/autopilot.flag"
	# Frames belong to one run: a gate that fails must not be handed the previous
	# gate's screenshot, which would look like evidence and be a different app state.
	ring_reset
	# Stop the app BEFORE deleting: WDP cannot unlink a file the app still holds
	# open, and delete_file swallows the failure — a previous run's lines then
	# survive into this run's log and falsify the verdict (observed: a "prompt
	# too long" from the prior gate invocation counted against the next one).
	stop_app || return 1
	delete_file "autopilot-done.txt"
	delete_file "diffuse-progress.txt"
	# Never unlink the log: a delayed DELETE can race the next launch.
	snapshot_run_log || return 1
	# Accept the first-run disclaimer on the app's behalf, byte-for-byte what
	# pressing "I understand" writes (MainPage.cpp ShowDisclaimerIfNeeded).
	#
	# Without it the modal is up for the WHOLE run, every run: ShowAsync() only
	# completes when someone presses the button, and there is no human at the pad
	# by design. Found by the first failure screenshot this feature produced —
	# the gate log said nothing about it, and every gate had been passing with an
	# unacknowledged dialog and the on-screen keyboard covering the UI.
	#
	# Seeding it does not weaken a gate: no gate asserts anything about the
	# disclaimer, so it was never coverage, only noise on top of the surface the
	# gates do assert. The dialog itself stays uncovered by automation, which is
	# worth knowing because it is a Store compliance item
	# (docs/release-readiness.md).
	printf '1\n' >"${TMPDIR_LOCAL}/disclaimer.accepted"
	upload_file "${TMPDIR_LOCAL}/disclaimer.accepted"
	upload_file "${TMPDIR_LOCAL}/autopilot.json"
	upload_file "${TMPDIR_LOCAL}/autopilot.flag"
	start_app
	wait_autopilot_done "$timeout_s"
}

# --- §2 routing A/B --------------------------------------------------------

model_provisioned() {
	local model="$1"
	local path_param="%5CLocalState%5Cmodels%5C${model//\\/%5C}"
	local code
	code=$(curl "${CURL_AUTH[@]}" -o /dev/null -w "%{http_code}" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&filename=genai_config.json&packagefullname=${PFN}&path=${path_param}" 2>/dev/null || echo "000")
	[[ "$code" == "200" ]]
}

# model_provisioned probes genai_config.json, which a GGUF entry does not have:
# check the .gguf named in the bundled manifest instead.
model_provisioned_gguf() {
	local model="$1" receipt="${2:-}" pin file expected url
	pin=$(
		python3 - "${REPO_ROOT}/uwp/models/manifest.json" "$model" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
for e in m.get("models", []):
    if e.get("name") == sys.argv[2]:
        for f in e.get("files", []):
            if f.get("filename", "").lower().endswith(".gguf"):
                print(f["filename"], f.get("sha256", ""), sep="\t")
                break
        break
PY
	)
	IFS=$'\t' read -r file expected <<<"$pin"
	[[ -n "$file" ]] || return 1
	url="${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&filename=${file// /%20}&packagefullname=${PFN}&path=%5CLocalState%5Cmodels%5C${model//\\/%5C}"
	if [[ -n "$receipt" ]]; then
		local actual
		[[ "$expected" =~ ^[0-9a-f]{64}$ ]] || return 1
		actual=$(curl --fail "${CURL_AUTH[@]}" "$url" | sha256sum) || return 1
		printf '%s  %s\n' "${actual%% *}" "$file" >"$receipt" || return 1
		[[ "${actual%% *}" == "$expected" ]]
		return
	fi
	local code
	code=$(curl "${CURL_AUTH[@]}" -o /dev/null -w "%{http_code}" "$url" 2>/dev/null || echo "000")
	[[ "$code" == "200" ]]
}

validate_routing() {
	echo "=== §2 routing A/B ==="
	# #91 lifted for the rmsfix asset (dml_text_model_ok, routing_policy.h):
	# routing=auto must send the >ROUTING_THRESHOLD-token turn to the GPU model and the short
	# turns to CPU. Both models are preconditions now.
	local m
	for m in smollm2-360m-cpu-int4 smollm2-360m-dml-fp16-v2; do
		if ! model_provisioned "$m"; then
			echo "  FAIL: $m is not in LocalState\\models\\"
			echo "  Seed it first:  ./scripts/provision-models.sh $m"
			echo "§2 routing: FAIL"
			return 1
		fi
	done
	# Routing=auto is emitted only when settings.json has "routing": 2; seed it
	# (the whole point is that no human could set it via the dialog). Schema
	# mirrors format_app_settings (app_settings.h). Sampling is left unset so the
	# model's catalogue values and sampling.h apply, as in a fresh install.
	cat >"${TMPDIR_LOCAL}/settings.json" <<'JSON'
{
  "system_prompt": "You are a helpful AI assistant.",
  "model": "smollm2-360m-cpu-int4",
  "kv_reuse": true,
  "routing": 2,
  "gpu_model": "smollm2-360m-dml-fp16-v2",
  "diffuse_taesd_vae": false,
  "sampling": {"n_predict": 256}
}
JSON
	upload_file "${TMPDIR_LOCAL}/settings.json"

	# Build the long decoy conversation from long-1k.txt, stripping the ChatML
	# wrapper so the stored user content is plain prose. Merge it into the
	# device's existing chat index rather than clobbering it.
	#
	# The decoy is squeezed between two constants pulling opposite ways:
	#   - it must exceed ROUTING_THRESHOLD in REAL tokens, or routing stays on CPU;
	#   - it must stay under TRIM_BUDGET in ESTIMATED tokens, or BuildPrompt drops
	#     the whole turn before routing ever counts it (#133 — and because a single
	#     oversized turn is dropped entirely, the prompt collapses to ~22 tokens).
	# Size it just under the trimmer's ceiling and let the assertion below check,
	# against the console's own tokenizer, that it landed above the threshold.
	# This gate broke once already (threshold retuned 600 -> 1550 in #129 while the
	# decoy stayed fixed), so every number here derives from the header.
	#
	# The estimate here is ROUTING's heuristic, deliberately optimistic: it decides
	# an EP, and the context budget is not its job. The budget is enforced once, in
	# the worker, with the tokenizer of the model that will generate
	# (prompt_budget.h) — which can only drop MORE turns than this estimate did, so
	# a decoy sized against it cannot be trimmed away behind routing's back.
	local esca_id
	esca_id=$(register_temp_chat "ap-routing-longctx") || return 1
	fetch_chat_index "${TMPDIR_LOCAL}/existing-index.json" || return 1
	# n_predict is pinned at the SHIPPING default (512) in the autopilot below: a
	# gate that picks a convenient value can be green over a dead feature, which is
	# exactly what hid the ceiling-under-threshold bug.
	python3 - "$REPO_ROOT" "$TMPDIR_LOCAL" "$esca_id" "$ROUTING_THRESHOLD" \
		"$(trim_ceiling "$DEFAULT_N_CTX")" "$EST_CHARS_PER_TOK" <<'PY'
import json, re, sys
repo, tmp, cid = sys.argv[1], sys.argv[2], sys.argv[3]
threshold, trim_budget, est_cpt = int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
body = open(f"{repo}/bench/prompts/long-1k.txt").read()
m = re.search(r'<\|im_start\|>user\n(.*?)(?:<\|im_end\|>|$)', body, re.S)
user = (m.group(1) if m else body).strip()
# Real chars-per-token measured on console with the SmolLM2 tokenizer: 7100
# chars -> 1329 tokens.
REAL_CPT = 5.34
# The reachable band in REAL tokens is bounded below by the routing threshold and
# above by whatever survives the trimmer. Aim at its MIDPOINT rather than near
# either edge — with the shipping constants the band is only ~135 tokens wide, so
# there is no comfortable side to hug. That narrowness is itself a finding: see
# #133 and the pending threshold re-derivation in #130.
lo = threshold
hi = trim_budget * est_cpt / REAL_CPT
target_chars = int((lo + hi) / 2 * REAL_CPT)
words = user.split()
while len(" ".join(words)) < target_chars:
    words = words * 2
user = " ".join(words)[:target_chars]
est = int(len(user) / est_cpt)
if est >= trim_budget:
    sys.exit(f"  decoy estimate {est} >= trimmer budget {trim_budget} — would be dropped")
if int(len(user) / 5.34) <= threshold:
    sys.exit(f"  decoy cannot clear threshold {threshold} without exceeding the "
             f"trimmer budget {trim_budget} — see #133")
ts = 1
conv = {"id": cid, "title": "routing A/B (long context)", "messages": [
    {"role": "user", "content": user, "ts": ts, "partial": False},
    {"role": "assistant", "content": "Understood; ready to continue.", "ts": ts+1, "partial": False},
]}
open(f"{tmp}/{cid}.json", "w").write(json.dumps(conv, ensure_ascii=False))
entry = {"id": cid, "title": conv["title"], "last_modified": ts+1, "n_messages": 2}
idx = []
try:
    idx = json.load(open(f"{tmp}/existing-index.json"))
    if not isinstance(idx, list):
        idx = []
except Exception:
    idx = []
idx = [e for e in idx if e.get("id") != cid]
idx.insert(0, entry)
open(f"{tmp}/index.json", "w").write(json.dumps(idx, ensure_ascii=False))
print(f"  decoy: {len(user)} chars, trimmer estimate {est} tok (budget {trim_budget}), "
      f"~{int(len(user)/5.34)} real tok (threshold {threshold}); index entries: {len(idx)}")
PY
	upload_file "${TMPDIR_LOCAL}/${esca_id}.json" "chats"
	upload_file "${TMPDIR_LOCAL}/index.json" "chats"
	# The short turn runs in a fresh conversation, journaled like the decoy.
	local short_id
	short_id=$(new_temp_chat "ap-routing-short") || return 1

	local marker
	marker=$(
		run_autopilot 1300 <<JSON
{"total_timeout_s": 900, "actions": [
  {"op": "set_sampling", "n_predict": 512, "temperature": 0.7},
  {"op": "load_chat", "id": "${esca_id}"},
  {"op": "send", "text": "continue", "timeout_s": 300},
  {"op": "send", "text": "ok", "timeout_s": 120},
  {"op": "load_chat", "id": "${short_id}"},
  {"op": "send", "text": "hello", "timeout_s": 120},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log
	log=$(fetch_log) || return 1

	local verdict=0
	if [[ "$marker" != "ok" ]]; then
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	fi
	# The routing log line uses "auto -> gpu"/"auto -> cpu" (ASCII arrow in the
	# C++ is "→"; match on the tok field to be encoding-robust).
	#
	# #91 lifted for the rmsfix -v2 asset (dml_text_model_ok): the pre-#91
	# assertions are back — the long decoy turn (>ROUTING_THRESHOLD tok) must route auto→gpu
	# and the fresh short turn auto→cpu.
	local gpu_line cpu_line
	gpu_line=$(grep -aE 'routing: auto .* gpu \([0-9]+ tok' "$log" | head -1 || true)
	cpu_line=$(grep -aE 'routing: auto .* cpu \([0-9]+ tok' "$log" | head -1 || true)
	if [[ -z "$gpu_line" ]]; then
		echo "  FAIL: no 'auto -> gpu' routing line — long turn did not route to the DML model"
		# Diagnose the #133 failure mode specifically: if the decoy turn was
		# trimmed, the CPU line reports a token count far below the decoy's size
		# and the prompt budget line reports dropped turns. Without this, the
		# symptom ("no gpu line") points at routing when the cause is the trimmer.
		if grep -aqE 'prompt budget: .* dropped [1-9]' "$log"; then
			echo "  cause: BuildPrompt trimmed the decoy turn before routing saw it (#133)"
			grep -aE 'prompt budget: .* dropped [1-9]' "$log" | tail -1 | sed 's/^/    /'
		elif [[ -n "$cpu_line" ]]; then
			echo "  the long turn was counted as: ${cpu_line}"
		fi
		verdict=1
	else
		local gtok
		gtok=$(sed -n 's/.*(\([0-9]\+\) tok.*/\1/p' <<<"$gpu_line")
		if ((gtok <= ROUTING_THRESHOLD)); then
			echo "  FAIL: GPU-routed turn at ${gtok} tok (threshold is ${ROUTING_THRESHOLD}): ${gpu_line}"
			verdict=1
		else
			echo "  ok: long turn routed to GPU (${gtok} tok)"
		fi
	fi
	if [[ -z "$cpu_line" ]]; then
		echo "  FAIL: no 'auto -> cpu' routing line (short turns never ran on CPU)"
		verdict=1
	else
		local ntok
		ntok=$(sed -n 's/.*(\([0-9]\+\) tok.*/\1/p' <<<"$cpu_line")
		if ((ntok > ROUTING_THRESHOLD)); then
			echo "  FAIL: CPU-routed turn above threshold (${ntok} tok): ${cpu_line}"
			verdict=1
		else
			echo "  ok: short turn routed to CPU (${ntok} tok)"
		fi
	fi
	if grep -aq '887A0036' "$log"; then
		echo "  FAIL: 887A0036 present — patched GenAI DLL did not take"
		verdict=1
	else
		echo "  ok: no 887A0036 (patched DLL works in XAML)"
	fi
	# Remove the decoy chat so "Understood; ready to continue." does not linger in
	# the History list after a validation run.
	remove_chat "${esca_id}"
	echo "  ok: removed decoy chat ${esca_id}"

	[[ $verdict -eq 0 ]] && echo "§2 routing: PASS" || echo "§2 routing: FAIL"
	return $verdict
}

# --- GGUF chat -------------------------------------------------------------

# check_chat_titled <index.json> <chat id> — the app saved that conversation
# and gave it a non-empty title in the index it wrote.
check_chat_titled() {
	python3 - "$1" "$2" <<'PY'
import json, sys
try:
    idx = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as e:
    sys.exit(f"  FAIL: cannot read the chat index the app wrote: {e}")
if not isinstance(idx, list):
    sys.exit("  FAIL: the chat index is not a list")
entry = next((e for e in idx if isinstance(e, dict) and e.get("id") == sys.argv[2]), None)
if entry is None:
    sys.exit("  FAIL: the conversation is not in the chat index — it was not saved")
title = (entry.get("title") or "").strip()
if not title:
    sys.exit("  FAIL: the saved conversation has no title — History will show "
             "only a message count and a timestamp")
print(f"  ok: the conversation was saved with a title ({title!r:.60})")
PY
}

validate_gguf() {
	echo "=== GGUF chat (unified) ==="
	local marker cid
	cid=$(new_temp_chat "ap-gguf-chat") || return 1
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 300, "actions": [
  {"op": "set_model", "name": "lfm25-350m"},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Say hello in one short sentence.", "timeout_s": 180},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	# The interactive llama.cpp session logs a distinct marker on load.
	if grep -aq 'GGUF model loaded via llama.cpp' "$log"; then
		echo "  ok: lfm25-350m loaded via llama.cpp (persistent session)"
	else
		echo "  FAIL: no llama.cpp GGUF session load in the log"
		verdict=1
	fi
	# The conversation this gate wrote must be saved WITH A TITLE. It was not,
	# for every conversation the app ever wrote: NewChat() assigns the id, so the
	# `id.empty()` branch that also derived the title never ran, and History
	# listed everything as "(2 msgs) • today 13:20". Nothing caught it because no
	# gate looked past the log — the turn generated fine, it was the saved record
	# that was wrong. The fixture is in the state NewChat() leaves (an id, no
	# title), and the check reads its entry in the index the app wrote.
	fetch_file "index.json" "${TMPDIR_LOCAL}/gguf-index.json" "chats"
	check_chat_titled "${TMPDIR_LOCAL}/gguf-index.json" "$cid" || verdict=1
	[[ $verdict -eq 0 ]] && echo "GGUF chat: PASS" || echo "GGUF chat: FAIL"
	return $verdict
}

# --- #169 long-chat context shift ------------------------------------------

validate_longchat() {
	local model="${1:-${XLLAMA_GATE_MODEL:-lfm25-350m}}" campaign="${2:-}" timeout=900 auto_rc=0
	echo "=== #169 long-chat context shift (${model}) ==="
	# Inject a chat whose history exceeds kMaxPromptTokens (in ESTIMATED
	# tokens; each single turn stays under budget or it would be dropped
	# whole, #133), then run turns with KV reuse on the GGUF model. The #169
	# contract: trimmed rounds stay in the reuse regime (prefill = delta, not
	# ~1800 tokens), and when the resident KV overflows n_ctx the session
	# front-drop-evicts and continues — no continuation may fall back to a
	# full re-prefill and no "context full" error may surface.
	local cid
	cid=$(register_temp_chat "ap-169-longchat") || return 1
	fetch_chat_index "${TMPDIR_LOCAL}/existing-index.json" || return 1
	python3 - "$TMPDIR_LOCAL" "$cid" "$(trim_ceiling "$DEFAULT_N_CTX")" "$EST_CHARS_PER_TOK" <<'PY' || return 1
import json, sys
tmp, cid = sys.argv[1], sys.argv[2]
budget, est_cpt = int(sys.argv[3]), float(sys.argv[4])
base = ("Please keep track of item %02d: the quick brown fox jumps over the lazy "
        "dog while the committee reviews the quarterly figures and the harbour "
        "master files a detailed report about tide tables, cargo manifests and "
        "the maintenance schedule of every crane on pier seven. ")
turns, ts = [], 1
for i in range(12):
    turns.append({"role": "user", "content": (base % i) * 3, "ts": ts, "partial": False})
    turns.append({"role": "assistant", "content": f"Noted item {i:02d}; tracking it.",
                  "ts": ts + 1, "partial": False})
    ts += 2
nchars = sum(len(m["content"]) for m in turns)
est = int(nchars / est_cpt)
if est <= budget:
    sys.exit(f"  history estimate {est} tok <= trimmer budget {budget} — no trim, no test")
conv = {"id": cid, "title": "#169 long-chat shift", "messages": turns}
open(f"{tmp}/{cid}.json", "w").write(json.dumps(conv, ensure_ascii=False))
entry = {"id": cid, "title": conv["title"], "last_modified": ts, "n_messages": len(turns)}
try:
    idx = json.load(open(f"{tmp}/existing-index.json"))
    if not isinstance(idx, list):
        idx = []
except Exception:
    idx = []
idx = [e for e in idx if e.get("id") != cid]
idx.insert(0, entry)
open(f"{tmp}/index.json", "w").write(json.dumps(idx, ensure_ascii=False))
print(f"  injected: {len(turns)} messages, est ~{est} tok (budget {budget})")
PY
	upload_file "${TMPDIR_LOCAL}/${cid}.json" "chats" || return 1
	upload_file "${TMPDIR_LOCAL}/index.json" "chats" || return 1

	# Long user turns guarantee KV growth even when generation stops early at
	# EOG (~85 real tokens of delta per send): the ~1800-token seed plus a few
	# of these must overflow n_ctx 2048 and fire the shift.
	local longq="Please compare the tide tables, the cargo manifests and the crane maintenance schedule across the items you are tracking, and explain in detail which of them would be affected if pier seven were closed for repairs during the spring inspection window, considering both the quarterly figures the committee reviewed and the harbour master's detailed report about scheduling conflicts."
	local marker plan="${TMPDIR_LOCAL}/longchat-input.json"
	cat >"$plan" <<JSON || return 1
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "${model}", "timeout_s": 300},
  {"op": "set_kv_reuse", "enabled": true},
  {"op": "set_sampling", "n_predict": 256, "temperature": 0.7},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Summarize item 03 in one sentence.", "timeout_s": 240},
  {"op": "send", "text": "${longq}", "timeout_s": 240},
  {"op": "send", "text": "${longq} Focus on item 05 this time.", "timeout_s": 240},
  {"op": "send", "text": "${longq} Focus on item 09 this time.", "timeout_s": 240},
  {"op": "send", "text": "${longq} Focus on item 11 this time.", "timeout_s": 240},
  {"op": "send", "text": "Which item mentioned pier seven?", "timeout_s": 240},
  {"op": "quit"}
]}
JSON
	if [[ -n "$campaign" ]]; then
		cp "${TMPDIR_LOCAL}/${cid}.json" "$campaign/seed.json" || return 1
		python3 "${SCRIPT_DIR}/console_hybrid_shifts.py" "$plan" >"$campaign/autopilot.json" || return 1
		plan="$campaign/autopilot.json"
		timeout=3700
	fi
	marker=$(run_autopilot "$timeout" <"$plan") || auto_rc=$?
	echo "  autopilot: ${marker}"
	local log verdict=$auto_rc
	if [[ -n "$campaign" ]]; then
		printf '%s\n' "$marker" >"$campaign/marker.txt" || return 1
	fi
	log=$(fetch_log) || return 1
	if [[ -n "$campaign" ]]; then
		cp "$log" "$campaign/run.log" || return 1
		python3 "${SCRIPT_DIR}/console_hybrid_shifts.py" "$plan" --log "$log" >"$campaign/shifts.json" || verdict=1
		curl --fail "${CURL_AUTH[@]}" "${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState&filename=settings.json" |
			python3 -c 'import json, sys
data, plan = json.load(sys.stdin), json.load(open(sys.argv[1], encoding="utf-8"))
ops = {a["op"]: a for a in plan["actions"]}
expected = {"model": ops["set_model"]["name"], "routing": ops["set_routing"]["routing"],
            "kv_reuse": ops["set_kv_reuse"]["enabled"], "system_prompt": ops["set_system_prompt"]["text"]}
sampling = {k: v for k, v in ops["set_sampling"].items() if k != "op"}
if any(data.get(k) != v for k, v in expected.items()) or any(
        data.get("sampling", {}).get(k) != v for k, v in sampling.items()):
    raise SystemExit("persisted model or sampling settings differ from the campaign")
print(json.dumps({**expected, "sampling": sampling}, indent=2))' "$plan" >"$campaign/settings.json" || verdict=1
	fi
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	if grep -aq 'context shift — evicted' "$log"; then
		echo "  ok: context shift fired ($(grep -ac 'context shift — evicted' "$log")x)"
	else
		echo "  FAIL: no context-shift line in the log"
		verdict=1
	fi
	if grep -aq 'retrying with full prefill' "$log"; then
		echo "  FAIL: a continuation fell back to a full prefill"
		verdict=1
	else
		echo "  ok: no continuation fell back to a full prefill"
	fi
	if grep -aq 'context full' "$log"; then
		echo "  FAIL: context-full error in the log"
		verdict=1
	else
		echo "  ok: no context-full error"
	fi
	remove_chat "${cid}" || verdict=1
	[[ $verdict -eq 0 ]] && echo "#169 long-chat: PASS" || echo "#169 long-chat: FAIL"
	return $verdict
}

# #725 is an opt-in measurement campaign. Preserve each arm's inputs and scoped log.
validate_longchat_repeat() {
	local out="${LONGCHAT_OUT}" model rc=0
	printf '%s\n' "$PFN" >"$out/package.txt" || return 1
	git -C "$REPO_ROOT" rev-parse HEAD >"$out/harness-commit.txt" || return 1
	curl --fail "${CURL_AUTH[@]}" "${BASE_URL}/api/os/info" |
		python3 -c 'import json, sys
d = json.load(sys.stdin)
if not d.get("Platform") or not d.get("OsVersion"):
    raise SystemExit("missing device platform or OS version")
print(json.dumps({k: d[k] for k in ("Platform", "OsVersion")}, indent=2))' >"$out/device.json" || return 1
	for model in lfm25-350m lfm25-1.2b-instruct; do
		mkdir "$out/$model" || return 1
		if model_provisioned_gguf "$model" "$out/$model/checkpoint.sha256"; then
			validate_longchat "$model" "$out/$model" || rc=1
		else
			echo "  FAIL: ${model} unavailable or checksum differs from catalogue" >&2
			rc=1
		fi
	done
	return "$rc"
}

# --- #170b KV snapshots across a conversation switch -----------------------

validate_kvsnap() {
	local model="${XLLAMA_GATE_MODEL:-lfm25-350m}"
	echo "=== #170b KV snapshot across a conversation switch (${model}) ==="
	# Leave a conversation, come back, and the history must NOT be re-read:
	# the snapshot written on the way out is restored on the way back, and the
	# #170a prefix diff turns it into a delta prefill. The measurable claim is
	# the prompt-token count of the returning turn against the cold one.
	# One-token greedy replies keep the saved prefix append-only. A completed
	# reply may be re-tokenized after trimming whitespace, requiring a rewind
	# that LFM's hybrid state cannot perform; that fallback has a separate cold
	# reference regression (test_session.cpp and validate-kv-fallback.py).
	local cid
	cid=$(register_temp_chat "ap-170b-switch") || return 1
	fetch_chat_index "${TMPDIR_LOCAL}/existing-index.json" || return 1
	python3 - "$TMPDIR_LOCAL" "$cid" "$(trim_ceiling "$DEFAULT_N_CTX")" "$EST_CHARS_PER_TOK" <<'PY'
import json, sys
tmp, cid = sys.argv[1], sys.argv[2]
budget, est_cpt = int(sys.argv[3]), float(sys.argv[4])
base = ("Item %02d: the harbour master logged tide tables, cargo manifests and the "
        "crane maintenance schedule for pier seven. ")
turns, ts = [], 1
for i in range(8):
    turns.append({"role": "user", "content": (base % i) * 2, "ts": ts, "partial": False})
    turns.append({"role": "assistant", "content": f"Logged item {i:02d}.",
                  "ts": ts + 1, "partial": False})
    ts += 2
nchars = sum(len(m["content"]) for m in turns)
est = int(nchars / est_cpt)
# Must stay UNDER the trimmer budget: a trimmed round would muddy the signal
# with #169's shift, and this gate is about the snapshot alone.
if est >= budget:
    sys.exit(f"  history estimate {est} tok >= trimmer budget {budget} — would trim")
conv = {"id": cid, "title": "#170b switch", "messages": turns}
open(f"{tmp}/{cid}.json", "w").write(json.dumps(conv, ensure_ascii=False))
entry = {"id": cid, "title": conv["title"], "last_modified": ts, "n_messages": len(turns)}
try:
    idx = json.load(open(f"{tmp}/existing-index.json"))
    if not isinstance(idx, list):
        idx = []
except Exception:
    idx = []
idx = [e for e in idx if e.get("id") != cid]
idx.insert(0, entry)
open(f"{tmp}/index.json", "w").write(json.dumps(idx, ensure_ascii=False))
print(f"  injected: {len(turns)} messages, est ~{est} tok (budget {budget})")
PY
	upload_file "${TMPDIR_LOCAL}/${cid}.json" "chats"
	upload_file "${TMPDIR_LOCAL}/index.json" "chats"
	# The conversation the gate switches to before it comes back.
	local other_id
	other_id=$(new_temp_chat "ap-170b-other") || return 1

	local marker
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "${model}", "timeout_s": 300},
  {"op": "set_kv_reuse", "enabled": true},
  {"op": "set_sampling", "n_predict": 1, "temperature": 0.0},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Summarize item 02 in one sentence.", "timeout_s": 240},
  {"op": "load_chat", "id": "${other_id}"},
  {"op": "send", "text": "Say hello.", "timeout_s": 180},
  {"op": "set_sampling", "n_predict": 24, "temperature": 0.0},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Now summarize item 05 in one sentence.", "timeout_s": 240},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	if grep -aq 'KV state saved' "$log"; then
		echo "  ok: snapshot written on the way out"
	else
		echo "  FAIL: no snapshot was written"
		verdict=1
	fi
	if grep -aq 'KV snapshot restored' "$log"; then
		echo "  ok: snapshot restored on the way back"
	else
		echo "  FAIL: snapshot not restored"
		verdict=1
	fi
	# #216: restore can succeed while the prefix diff still full-prefills
	# (wrong snapshot contents after a save race, or hybrid rewind refuse).
	# Surface those lines so a FAIL is self-explaining next to the token count.
	if grep -aq 'KV prefix reuse none' "$log"; then
		echo "  note: prefix reuse found no common tokens after restore"
	fi
	if grep -aq 'KV rewind unsupported' "$log"; then
		echo "  note: hybrid cache refused tail rewind after restore"
	fi
	if grep -aq 'KV prefix reuse — kept' "$log"; then
		echo "  ok: prefix reuse kept tokens after restore"
	fi
	# The point of the feature: the returning turn prefills a delta, not the
	# history it prefilled cold.
	python3 - "$log" <<'PY' || verdict=1
import re, sys
toks = [int(m) for m in re.findall(r"session generate: .*?\((\d+) tok\)",
                                   open(sys.argv[1], errors="ignore").read())]
if len(toks) < 3:
    sys.exit(f"  FAIL: expected 3 prefills in the log, saw {len(toks)}: {toks}")
cold, ret = toks[0], toks[2]
print(f"  cold prefill {cold} tok -> returning prefill {ret} tok")
if ret >= cold / 4:
    sys.exit(f"  FAIL: returning turn re-read the history ({ret} vs {cold} tok)")
print(f"  ok: returning turn pays a delta ({ret} tok, {100.0 * ret / cold:.0f}% of cold)")
PY
	remove_chat "${cid}"
	[[ $verdict -eq 0 ]] && echo "#170b KV snapshot: PASS" || echo "#170b KV snapshot: FAIL"
	return $verdict
}

# --- PR #193 A: a prompt past n_batch on a coding session -------------------

# Emit ~$1 chars of plausible C++ on stdout (deterministic, no randomness).
_fake_source() {
	python3 - "$1" <<'PYGEN'
import sys
target = int(sys.argv[1])
out, i = [], 0
while sum(len(l) + 1 for l in out) < target:
    out += [f"static int handler_{i:03d}(const Buffer& in, Buffer* out) {{",
            f"    if (!out || in.size() < {i} + 4) return -1;  // guard {i}",
            f"    const uint32_t tag = load_le32(in.data() + {i});",
            f"    out->append(tag ^ 0x{i:04x}u, in.size() - {i});",
            "    return 0;", "}"]
    i += 1
sys.stdout.write("\n".join(out)[:target])
PYGEN
}

_json_str() { python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'; }

validate_coderpaste() {
	echo "=== #193 long paste on a coding session (n_ctx 4096, chunked prefill) ==="
	# The regression this pins: the prefill submitted the whole prompt as ONE
	# logical batch, and llama_decode ASSERTS n_tokens <= n_batch (GGML_ABORT,
	# Release included). n_batch defaults to min(n_ctx, 2048), so on a coding
	# session (n_ctx 4096) a paste of a few thousand tokens killed the process.
	# Two regimes, two runs — an abort in either never writes autopilot-done.txt:
	#   A. past n_batch, inside n_ctx -> chunked prefill, a normal answer;
	#   B. past n_ctx                 -> "prompt too long", app alive.
	local model="qwen25-coder-0.5b"
	if ! model_provisioned_gguf "$model"; then
		echo "  FAIL: ${model} not on the device"
		echo "  Seed:  ./scripts/provision-models.sh ${model}"
		echo "#193 coding paste: FAIL"
		return 1
	fi
	# Sized against this C++'s real density (~3.2 chars/token), not the estimator:
	# the point is to land the REAL count between n_batch (2048) and n_ctx (4096).
	# The assertions below check where it actually landed.
	local verdict=0 fits over marker log
	fits=$(_fake_source 8600)
	over=$(_fake_source 24000)

	echo "  -- A: ~8.6 KB paste (past the 2048 logical batch, inside n_ctx)"
	local cid
	cid=$(new_temp_chat "ap-193-paste-fits") || return 1
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "${model}", "timeout_s": 400},
  {"op": "set_kv_reuse", "enabled": true},
  {"op": "set_sampling", "n_predict": 128, "temperature": 0.7},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": $(printf 'Review this code and name one bug in one sentence.\n\n%s' "$fits" | _json_str), "timeout_s": 480},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok (an abort never writes the done file)"
		verdict=1
	}
	if grep -aq 'prompt too long' "$log"; then
		echo "  FAIL: a paste meant to fit was rejected — shrink the payload or check n_ctx"
		grep -a 'prompt too long' "$log" | sed 's/^/    /'
		verdict=1
	fi
	python3 - "$log" <<'PYGEN' || verdict=1
import re, sys
toks = [int(m) for m in re.findall(r"session generate: .*?\((\d+) tok\)",
                                  open(sys.argv[1], errors="ignore").read())]
if not toks:
    sys.exit("  FAIL: no llama prefill line in the log")
big = max(toks)
print(f"  prefills: {toks}")
if big <= 2048:
    sys.exit(f"  FAIL: regime not reached — largest prefill {big} tok <= n_batch 2048; "
             "grow the payload, do not relax this check")
print(f"  ok: {big} tok prefilled in chunks past the 2048 logical batch, no abort")
PYGEN

	echo "  -- B: ~24 KB paste (past n_ctx): must be refused, not fatal"
	cid=$(new_temp_chat "ap-193-paste-over") || return 1
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "${model}", "timeout_s": 400},
  {"op": "set_sampling", "n_predict": 128, "temperature": 0.7},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": $(printf 'Review this code.\n\n%s' "$over" | _json_str), "timeout_s": 480},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	log=$(fetch_log) || return 1
	# The send is EXPECTED to fail here; what must not happen is the app dying,
	# which is exactly what a missing done-marker would mean.
	if [[ -z "$marker" ]]; then
		echo "  FAIL: no done marker — the app died on the oversized prompt"
		verdict=1
	else
		echo "  ok: the app survived and reported the failure (${marker})"
	fi
	if grep -aq 'prompt too long' "$log"; then
		echo "  ok: refused with the actionable 'prompt too long' error"
	else
		echo "  FAIL: no 'prompt too long' in the log — it failed for another reason"
		verdict=1
	fi
	[[ $verdict -eq 0 ]] && echo "#193 coding paste: PASS" || echo "#193 coding paste: FAIL"
	return $verdict
}

# --- PR #193 B: a thinking turn whose reasoning is cut off ------------------

validate_thinkcut() {
	echo "=== #193 truncated reasoning keeps the turn ==="
	# A thinking model that spends its whole budget reasoning postprocesses to an
	# EMPTY answer. The turn used to vanish: no message saved, the streamed chain
	# of thought orphaned on screen, status "Done". Contract now: the log says so
	# and the conversation keeps an assistant turn. lfm25-8b-a1b is the catalogue
	# thinking model since lfm25-1.2b-thinking was retired (#981).
	local model="lfm25-8b-a1b"
	if ! model_provisioned_gguf "$model"; then
		echo "  FAIL: ${model} not on the device"
		echo "  Seed:  ./scripts/provision-models.sh ${model}"
		echo "#193 truncated reasoning: FAIL"
		return 1
	fi
	local cid
	cid=$(register_temp_chat "ap-193-thinkcut") || return 1
	fetch_chat_index "${TMPDIR_LOCAL}/existing-index.json" || return 1
	python3 - "$TMPDIR_LOCAL" "$cid" <<'PY'
import json, sys
tmp, cid = sys.argv[1], sys.argv[2]
turns = [{"role": "user", "content": "Hello.", "ts": 1, "partial": False},
         {"role": "assistant", "content": "Hi.", "ts": 2, "partial": False}]
conv = {"id": cid, "title": "#193 truncated reasoning", "messages": turns}
open(f"{tmp}/{cid}.json", "w").write(json.dumps(conv, ensure_ascii=False))
entry = {"id": cid, "title": conv["title"], "last_modified": 2, "n_messages": len(turns)}
try:
    idx = json.load(open(f"{tmp}/existing-index.json"))
    if not isinstance(idx, list):
        idx = []
except Exception:
    idx = []
idx = [e for e in idx if e.get("id") != cid]
idx.insert(0, entry)
open(f"{tmp}/index.json", "w").write(json.dumps(idx, ensure_ascii=False))
PY
	upload_file "${TMPDIR_LOCAL}/${cid}.json" "chats"
	upload_file "${TMPDIR_LOCAL}/index.json" "chats"
	# 24 tokens cannot hold a chain of thought AND an answer: the reasoning block
	# is guaranteed to be cut mid-flight.
	local marker
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 700, "actions": [
  {"op": "set_model", "name": "${model}", "timeout_s": 400},
  {"op": "set_sampling", "n_predict": 24, "temperature": 0.7},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "A train leaves at 09:14 and takes 3h47m. When does it arrive? Think it through.", "timeout_s": 300},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	if grep -aq 'postprocess left no answer' "$log"; then
		echo "  ok: the empty-after-postprocess path fired"
	else
		echo "  FAIL: the reasoning block was not truncated — n_predict too generous," \
			"or this model does not emit <think> at all (which would make the" \
			"whole strip a no-op: investigate, do not relax this gate)"
		verdict=1
	fi
	# The turn must survive on disk, not just in the log.
	fetch_file "${cid}.json" "${TMPDIR_LOCAL}/after.json" "chats"
	python3 - "${TMPDIR_LOCAL}/after.json" <<'PY' || verdict=1
import json, sys
conv = json.load(open(sys.argv[1], encoding="utf-8"))
msgs = conv.get("messages", [])
if len(msgs) < 4:
    sys.exit(f"  FAIL: the turn was lost — {len(msgs)} messages, expected 4")
last = msgs[-1]
if last.get("role") != "assistant":
    sys.exit(f"  FAIL: last message is {last.get('role')}, not an assistant turn")
if "reasoning only" not in last.get("content", ""):
    sys.exit(f"  FAIL: assistant turn is not the stand-in: {last.get('content')!r:.80}")
print("  ok: the conversation kept an explicit 'reasoning only' assistant turn")
PY
	remove_chat "${cid}"
	[[ $verdict -eq 0 ]] && echo "#193 truncated reasoning: PASS" || echo "#193 truncated reasoning: FAIL"
	return $verdict
}

# --- #223: a short thinking turn completes (happy path) ---------------------

validate_thinkdone() {
	echo "=== #223 thinking turn completes (short prompt) ==="
	# thinkcut pins the degraded path only. This pins that a short, easy prompt
	# at n_predict 1024 produces a closed <think> block and a non-empty answer
	# after strip — the evidence gap #223 filed. The gate sets 1024 itself: the
	# catalogue thinking model (lfm25-8b-a1b since #981) has no catalogue
	# n_predict, so the GUI default of 512 would otherwise apply.
	local model="lfm25-8b-a1b"
	if ! model_provisioned_gguf "$model"; then
		echo "  FAIL: ${model} not on the device"
		echo "  Seed:  ./scripts/provision-models.sh ${model}"
		echo "#223 thinking complete: FAIL"
		return 1
	fi
	local marker cid
	cid=$(new_temp_chat "ap-223-thinkdone") || return 1
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "${model}", "timeout_s": 400},
  {"op": "set_sampling", "n_predict": 1024, "temperature": 0.0},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "What is 2+2? Answer with only the number after reasoning.", "timeout_s": 600},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	if grep -aq 'postprocess left no answer' "$log"; then
		echo "  FAIL: reasoning still truncated at n_predict 1024 on a short prompt"
		verdict=1
	else
		echo "  ok: no truncated-reasoning stand-in in the log"
	fi
	# The gate's own conversation on disk: the assistant content is a real answer.
	fetch_file "${cid}.json" "${TMPDIR_LOCAL}/thinkdone-chat.json" "chats"
	python3 - "${TMPDIR_LOCAL}/thinkdone-chat.json" <<'PY' || verdict=1
import json, sys
conv = json.load(open(sys.argv[1], encoding="utf-8"))
msgs = conv.get("messages", [])
asst = [m for m in msgs if m.get("role") == "assistant"]
if not asst:
    sys.exit("  FAIL: no assistant message on disk")
content = (asst[-1].get("content") or "").strip()
if "reasoning only" in content.lower():
    sys.exit(f"  FAIL: stand-in answer on disk: {content!r:.100}")
if len(content) < 1:
    sys.exit("  FAIL: empty assistant content after strip")
# Prefer a digit for 2+2; do not hard-require "4" if the model phrases it.
print(f"  ok: assistant answer on disk ({len(content)} chars): {content[:80]!r}")
PY
	[[ $verdict -eq 0 ]] && echo "#223 thinking complete: PASS" || echo "#223 thinking complete: FAIL"
	return $verdict
}

# --- PR #193 C: the prompt must not eat the reply's room --------------------

validate_genroom() {
	echo "=== #193 a full context still leaves room for the whole reply ==="
	# The regression this pins: the trimmer ceiling reserved a flat 250 tokens
	# while the UI default n_predict is 512, and the generation loop clamps
	# n_predict to what the context has left — so a prompt sitting on the old
	# 1800-token ceiling got a reply cut at ~248 tokens, silently. Asserting the
	# ARITHMETIC (prefill + n_predict <= n_ctx) instead of the answer's length
	# keeps the verdict independent of whether this small model feels talkative.
	local cid
	cid=$(register_temp_chat "ap-193-genroom") || return 1
	local n_predict=512
	fetch_chat_index "${TMPDIR_LOCAL}/existing-index.json" || return 1
	python3 - "$TMPDIR_LOCAL" "$cid" "$(trim_ceiling "$DEFAULT_N_CTX")" "$EST_CHARS_PER_TOK" "$n_predict" <<'PYROOM'
import json, sys
tmp, cid = sys.argv[1], sys.argv[2]
ceiling, est_cpt = int(sys.argv[3]), float(sys.argv[4])
base = ("Item %02d: the harbour master logged tide tables, cargo manifests and the "
        "crane maintenance schedule for pier seven, then filed the quarterly "
        "figures the committee had asked for. ")
turns, ts = [], 1
for i in range(20):
    turns.append({"role": "user", "content": (base % i) * 3, "ts": ts, "partial": False})
    turns.append({"role": "assistant", "content": f"Logged item {i:02d}.",
                  "ts": ts + 1, "partial": False})
    ts += 2
est = int(sum(len(m["content"]) for m in turns) / est_cpt)
if est <= ceiling:
    sys.exit(f"  FAIL: history estimate {est} tok <= ceiling {ceiling} — the trimmer "
             "would not engage, so this gate would prove nothing")
conv = {"id": cid, "title": "#193 generation room", "messages": turns}
open(f"{tmp}/{cid}.json", "w").write(json.dumps(conv, ensure_ascii=False))
entry = {"id": cid, "title": conv["title"], "last_modified": ts, "n_messages": len(turns)}
try:
    idx = json.load(open(f"{tmp}/existing-index.json"))
    if not isinstance(idx, list):
        idx = []
except Exception:
    idx = []
idx = [e for e in idx if e.get("id") != cid]
idx.insert(0, entry)
open(f"{tmp}/index.json", "w").write(json.dumps(idx, ensure_ascii=False))
print(f"  injected {len(turns)} messages, est ~{est} tok (ceiling {ceiling} at n_predict {sys.argv[5]})")
PYROOM
	upload_file "${TMPDIR_LOCAL}/${cid}.json" "chats"
	upload_file "${TMPDIR_LOCAL}/index.json" "chats"
	local marker
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "lfm25-350m", "timeout_s": 300},
  {"op": "set_kv_reuse", "enabled": true},
  {"op": "set_sampling", "n_predict": ${n_predict}, "temperature": 0.7},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Write a detailed handover note about pier seven for the next shift.", "timeout_s": 400},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	# The exact budget must have run at all — this line is the whole enforcement
	# point (xllama::fit_prompt in the turn worker), so its absence means the turn
	# went out unbudgeted no matter what the numbers below say.
	if grep -aq 'prompt budget:' "$log"; then
		echo "  ok: $(grep -a 'prompt budget:' "$log" | head -1 | sed 's/.*prompt budget: //')"
	else
		echo "  FAIL: no 'prompt budget:' line — the exact fit never ran"
		verdict=1
	fi
	# And the ceiling has to have bound somewhere, or the payload was too small to
	# prove anything: the exact pass has to have dropped turns.
	if grep -aqE 'prompt budget: .* dropped [1-9]' "$log"; then
		echo "  ok: history was trimmed (the budget was binding, as intended)"
	else
		echo "  FAIL: nothing was dropped — the injected history did not fill the context"
		verdict=1
	fi
	python3 - "$log" "$DEFAULT_N_CTX" "$n_predict" <<'PYROOM' || verdict=1
import re, sys
log, n_ctx, n_predict = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
text = open(log, errors="ignore").read()
toks = [int(m) for m in re.findall(r"session generate: .*?\((\d+) tok\)", text)]
gen = [int(m) for m in re.findall(r"session generate: n=(\d+)", text)]
if not toks:
    sys.exit("  FAIL: no llama prefill line in the log")
first = toks[0]
print(f"  first prefill {first} tok, generated {gen[:3]}")
room = n_ctx - first
if room < n_predict:
    sys.exit(f"  FAIL: the prompt left {room} tokens for a {n_predict}-token reply "
             f"({first} + {n_predict} > n_ctx {n_ctx}) — the reply would be cut silently")
print(f"  ok: {room} tokens left for the reply, >= the requested {n_predict}")
PYROOM
	remove_chat "${cid}"
	[[ $verdict -eq 0 ]] && echo "#193 generation room: PASS" || echo "#193 generation room: FAIL"
	return $verdict
}

# --- §7c TAESD -------------------------------------------------------------

cache_vae_asset() {
	local url="$1" dest="$2" partial="${2}.part"
	[[ -s "$dest" ]] && return 0
	if ! curl -fsSL --retry 3 --retry-delay 2 --connect-timeout 20 --max-time 180 \
		-o "$partial" "$url"; then
		rm -f "$partial"
		echo "  FAIL: could not cache VAE asset" >&2
		return 1
	fi
	if [[ ! -s "$partial" ]]; then
		rm -f "$partial"
		echo "  FAIL: empty VAE asset" >&2
		return 1
	fi
	mv "$partial" "$dest" || return 1
}

validate_taesd() {
	echo "=== §7c TAESD image ==="
	# Full diffusion package required (te + unet + tokenizer). After a clean
	# MSIX install, LocalState is empty — a prior failed taesd run can leave
	# only vae_decoder/ and fail with "text_encoder/model.onnx File doesn't exist".
	if ! model_provisioned "sd-turbo-fp16"; then
		# model_provisioned only checks genai_config; for diffusion probe te.
		local te_code
		te_code=$(curl "${CURL_AUTH[@]}" -o /dev/null -w "%{http_code}" \
			"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState%5Cmodels%5Csd-turbo-fp16%5Ctext_encoder&filename=model.onnx" 2>/dev/null || echo "000")
		if [[ "$te_code" != "200" ]]; then
			echo "  FAIL: sd-turbo-fp16 incomplete (no text_encoder/model.onnx)"
			echo "  Seed:  ./scripts/provision-models.sh sd-turbo-fp16"
			echo "§7c TAESD: FAIL"
			return 1
		fi
	fi
	local rel="https://github.com/gianlucamazza/xllama/releases/download/models-v1"
	# VAE_CACHE is a GLOBAL (set below) so the EXIT trap can still read it after
	# this function returns — a `local` would be out of scope at trap time and
	# abort the restore under `set -u`.
	VAE_CACHE="${REPO_ROOT}/.cache-validate"
	mkdir -p "$VAE_CACHE"
	# Cache the tiny (TAESD) and full VAE decoders once.
	cache_vae_asset "${rel}/sd-turbo-fp16_taesd_vae_decoder_model.onnx" \
		"${VAE_CACHE}/taesd_vae.onnx" || return 1
	cache_vae_asset "${rel}/sd-turbo-fp16_vae_decoder_model.onnx" \
		"${VAE_CACHE}/full_vae.onnx" || return 1

	# Swap TAESD in, restore the full VAE on exit no matter what.
	VAE_RESTORE_PENDING=1
	upload_file "${VAE_CACHE}/taesd_vae.onnx" "models\\sd-turbo-fp16\\vae_decoder" "model.onnx"

	local ready_timeout_s="${XLLAMA_TAESD_READY_TIMEOUT_S:-120}"
	if ! [[ "$ready_timeout_s" =~ ^[1-9][0-9]*$ ]]; then
		echo "  FAIL: XLLAMA_TAESD_READY_TIMEOUT_S must be a positive integer (default 120)"
		echo "§7c TAESD: FAIL"
		return 1
	fi

	# Snapshot the last result so a failed generate cannot be scored from it.
	local before_csv="${TMPDIR_LOCAL}/diffuse-result.before.csv"
	local after_csv="${TMPDIR_LOCAL}/diffuse-result.csv"
	: >"$before_csv"
	fetch_file "diffuse-result.csv" "$before_csv"
	local run_start
	run_start=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
	local wall_start=$SECONDS
	# Best effort: if the unlink lands, a failed generate leaves no file to
	# misread. Freshness still checks date / content if the DELETE is a no-op.
	delete_file "diffuse-result.csv"

	# max of PrivateWorkingSet sampled every N s (current, not a peak).
	# Package family comes from the installed PFN, same transform as start_app.
	local ws_sample_s="${XLLAMA_TAESD_WS_SAMPLE_S:-5}"
	if ! [[ "$ws_sample_s" =~ ^[1-9][0-9]*$ ]]; then
		echo "  FAIL: XLLAMA_TAESD_WS_SAMPLE_S must be a positive integer (default 5)"
		echo "§7c TAESD: FAIL"
		return 1
	fi
	local package_family="${XLLAMA_PACKAGE_FAMILY:-}"
	if [[ -z "$package_family" ]]; then
		# shellcheck disable=SC2001
		package_family=$(echo "$PFN" | sed 's/_[0-9][0-9.]*_[^_]*__/_/')
	fi
	local ws_file="${TMPDIR_LOCAL}/max_sampled_private_ws_mb"
	: >"$ws_file"
	(
		while kill -0 $$ 2>/dev/null; do
			mb=$(curl "${CURL_AUTH[@]}" --max-time "$ws_sample_s" \
				"${BASE_URL}/api/resourcemanager/processes" 2>/dev/null |
				python3 "${REPO_ROOT}/scripts/console_taesd_result.py" private-ws \
					--package-family "$package_family") || true
			if [[ -n "$mb" && "$mb" =~ ^[0-9]+$ ]]; then
				prev=""
				[[ -s "$ws_file" ]] && prev=$(tr -d '[:space:]' <"$ws_file")
				if [[ -z "$prev" ]] || ((mb > prev)); then
					printf '%s\n' "$mb" >"$ws_file"
				fi
			fi
			sleep "$ws_sample_s"
		done
	) &
	TAESD_SAMPLER_PID=$!

	local marker
	marker=$(
		run_autopilot 1300 <<JSON
{"total_timeout_s": 600, "actions": [
  {"op": "wait_idle", "timeout_s": ${ready_timeout_s}},
  {"op": "generate_image", "prompt": "a red sports car on a mountain road at sunset", "steps": 1, "seed": 42, "timeout_s": 600},
  {"op": "quit"}
]}
JSON
	) || true
	if [[ -n "${TAESD_SAMPLER_PID:-}" ]]; then
		kill "$TAESD_SAMPLER_PID" 2>/dev/null || true
		wait "$TAESD_SAMPLER_PID" 2>/dev/null || true
		TAESD_SAMPLER_PID=""
	fi
	local wall_s=$((SECONDS - wall_start))
	echo "  autopilot: ${marker}"
	local verdict=0
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	fetch_file "diffuse-result.csv" "$after_csv"
	# Only a row written during this run. Never print a stale vae_ms as ok.
	local vae_ms=""
	if ! vae_ms=$(python3 "${REPO_ROOT}/scripts/console_taesd_result.py" assess \
		--after "$after_csv" --before "$before_csv" --run-start "$run_start"); then
		verdict=1
	elif [[ -z "$vae_ms" ]] || ! awk "BEGIN{exit !($vae_ms < 1000)}"; then
		echo "  FAIL: VAE stage ms='${vae_ms}' not sub-second"
		verdict=1
	else
		local extras="wall_s=${wall_s}"
		if [[ -s "$ws_file" ]]; then
			extras="${extras} max_sampled_private_ws_mb=$(tr -d '[:space:]' <"$ws_file")"
		fi
		[[ "$marker" == "ok" ]] && echo "  ok: TAESD VAE stage ${vae_ms} ms (<1000) ${extras}"
	fi
	[[ $verdict -eq 0 ]] && echo "§7c TAESD: PASS" || echo "§7c TAESD: FAIL"
	return $verdict
}

# --- settings ops (routing / sampling / KV-reuse) --------------------------

# The Settings dialog is unreachable in Dev Mode (no text input, #117), so the
# only way to prove the three preference writers work end-to-end is to drive
# them through the autopilot and read back the persisted settings.json.
#
# Deliberately separate from §2 routing: that gate seeds settings.json as a file
# upload and asserts on routing *behaviour*; this one asserts that the in-app
# ops actually mutate and persist state.
validate_settings() {
	echo "=== settings ops (routing / sampling / kv_reuse / taesd / system_prompt) ==="
	if ! model_provisioned "smollm2-360m-cpu-int4"; then
		echo "  FAIL: smollm2-360m-cpu-int4 is not in LocalState\\models\\"
		echo "  Seed it first:  ./scripts/provision-models.sh smollm2-360m-cpu-int4"
		echo "settings ops: FAIL"
		return 1
	fi
	# Seed a baseline that differs from every target value below, so each op has
	# to do real work — a no-op would leave the baseline behind and fail.
	cat >"${TMPDIR_LOCAL}/settings.json" <<'JSON'
{
  "system_prompt": "You are a helpful AI assistant.",
  "model": "smollm2-360m-cpu-int4",
  "kv_reuse": true,
  "routing": 2,
  "gpu_model": "smollm2-360m-dml-fp16-v2",
  "diffuse_taesd_vae": false,
  "sampling": {"temperature": 0.8, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.1, "n_predict": 256}
}
JSON
	upload_file "${TMPDIR_LOCAL}/settings.json"

	local marker
	marker=$(
		run_autopilot 300 <<'JSON'
{"total_timeout_s": 120, "actions": [
  {"op": "set_routing", "routing": 0},
  {"op": "set_sampling", "temperature": 0.55, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.25, "n_predict": 128},
  {"op": "set_kv_reuse", "enabled": false},
  {"op": "set_taesd", "enabled": true},
  {"op": "set_system_prompt", "text": "You are a terse assistant."},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	local op
	for op in set_routing set_sampling set_kv_reuse set_taesd set_system_prompt; do
		if grep -aq "\[autopilot\] action .* ${op} end" "$log"; then
			echo "  ok: ${op} dispatched"
		else
			echo "  FAIL: no '${op} end' line in the log"
			verdict=1
		fi
	done

	# Read back the persisted state — the ops call SaveSettings(), so every
	# target value must be on disk after the app has quit.
	fetch_file "settings.json" "${TMPDIR_LOCAL}/settings-after.json"
	if ! python3 - "${TMPDIR_LOCAL}/settings-after.json" <<'PY'; then
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"  FAIL: settings.json unreadable after the run: {e}")
    sys.exit(1)
smp = s.get("sampling", {})
# kind: "exact" for bool/int (identity-strict for bools), "near" for floats
# (settings.json is written with %.2f, so compare with a tolerance).
want = [
    ("routing", s.get("routing"), 0, "exact"),
    ("kv_reuse", s.get("kv_reuse"), False, "exact"),
    ("temperature", smp.get("temperature"), 0.55, "near"),
    ("top_p", smp.get("top_p"), 0.8, "near"),
    ("top_k", smp.get("top_k"), 20, "exact"),
    ("repetition_penalty", smp.get("repetition_penalty"), 1.25, "near"),
    ("n_predict", smp.get("n_predict"), 128, "exact"),
    # Seeded false / "You are a helpful AI assistant." above, so a no-op op fails.
    ("diffuse_taesd_vae", s.get("diffuse_taesd_vae"), True, "exact"),
    ("system_prompt", s.get("system_prompt"), "You are a terse assistant.", "exact"),
]
rc = 0
for name, got, exp, kind in want:
    if kind == "exact":
        ok = type(got) is type(exp) and got == exp
    else:
        ok = isinstance(got, (int, float)) and not isinstance(got, bool) \
            and abs(got - exp) < 1e-4
    print(f"  {'ok' if ok else 'FAIL'}: {name} = {got!r} (want {exp!r})")
    if not ok:
        rc = 1
sys.exit(rc)
PY
		verdict=1
	fi

	[[ $verdict -eq 0 ]] && echo "settings ops: PASS" || echo "settings ops: FAIL"
	return $verdict
}

# --- GUI dictation (ADR 0016 §7; not part of `all`) -------------------------
#
# The dictation pipeline the Dictate button runs, fed from a recorded clip
# instead of the microphone: set_dictation stores the language and model (no
# default exists), dictate_wav transcribes LocalState\dictate-clip.wav with the
# same shared run as the LAN route and inserts the text at the prompt box's
# caret. The op itself fails if a message was sent; the gate reads the prompt
# box's text from autopilot-dictation.txt. No speech fixture ships in the repo:
#   DICTATE_CLIP      WAV file (PCM, at most 30 s) of someone speaking
#   DICTATE_LANGUAGE  the Whisper code spoken in it, e.g. en or it
#   DICTATE_MODEL     transcription model already in LocalState, e.g.
#                     whisper-base-cpu-fp32 (provision-models.sh)
#   DICTATE_EXPECT    space-separated words the transcript must contain
#                     (case and punctuation ignored)

validate_dictation() {
	echo "=== dictation (set_dictation + dictate_wav: text in the prompt box, nothing sent) ==="
	local v missing=0
	for v in DICTATE_CLIP DICTATE_LANGUAGE DICTATE_MODEL DICTATE_EXPECT; do
		if [[ -z "${!v:-}" ]]; then
			echo "  FAIL: ${v} is not set"
			missing=1
		fi
	done
	if [[ -n "${DICTATE_LANGUAGE:-}${DICTATE_MODEL:-}" ]] &&
		! [[ "${DICTATE_LANGUAGE:-}" =~ ^[a-z]+$ && "${DICTATE_MODEL:-}" =~ ^[A-Za-z0-9._-]+$ ]]; then
		echo "  FAIL: DICTATE_LANGUAGE must be a Whisper code and DICTATE_MODEL a catalogue id"
		missing=1
	fi
	if ((missing)); then
		echo "dictation: FAIL"
		return 1
	fi
	if [[ ! -f "$DICTATE_CLIP" ]]; then
		echo "  FAIL: ${DICTATE_CLIP} is not a file"
		echo "dictation: FAIL"
		return 1
	fi
	if ! model_provisioned "$DICTATE_MODEL"; then
		echo "  FAIL: ${DICTATE_MODEL} is not in LocalState\\models\\"
		echo "  Seed it first:  ./scripts/provision-models.sh ${DICTATE_MODEL}"
		echo "dictation: FAIL"
		return 1
	fi
	upload_file "$DICTATE_CLIP" "" "dictate-clip.wav"
	delete_file "autopilot-dictation.txt"

	# A journaled empty conversation, not new_chat (#1095): cleanup owns it.
	local cid script marker
	cid=$(new_temp_chat "ap-dictation") || return 1
	script=$(
		cat <<JSON
{"total_timeout_s": 300, "actions": [
  {"op": "load_chat", "id": "${cid}"},
  {"op": "set_dictation", "name": "${DICTATE_MODEL}", "language": "${DICTATE_LANGUAGE}"},
  {"op": "wait_idle"},
  {"op": "dictate_wav", "name": "dictate-clip.wav", "timeout_s": 180},
  {"op": "quit"}
]}
JSON
	)
	marker=$(run_autopilot 420 <<<"$script") || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	if grep -aq "\[autopilot\] dictate_wav: .* nothing sent" "$log"; then
		echo "  ok: transcript inserted, nothing sent"
	else
		echo "  FAIL: no 'dictate_wav: ... nothing sent' line in the log"
		verdict=1
	fi
	local timing
	timing=$(grep -a "\[xllama\] dictation: text (" "$log" | tail -n1 || true)
	if [[ -n "$timing" ]]; then
		echo "  ok: ${timing#*dictation: }"
	else
		echo "  FAIL: no 'dictation: text' line in the log"
		verdict=1
	fi
	local prompt="${TMPDIR_LOCAL}/autopilot-dictation.txt"
	: >"$prompt"
	fetch_file "autopilot-dictation.txt" "$prompt"
	if ! python3 - "$prompt" "$DICTATE_EXPECT" <<'PY'; then
import re, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
words = set(re.findall(r"\w+", text.lower()))
want = re.findall(r"\w+", sys.argv[2].lower())
missing = [w for w in want if w not in words]
print(f"  prompt box: {text.strip()!r}")
if not want or missing:
    print(f"  FAIL: missing expected words: {' '.join(missing) or '(none given)'}")
    sys.exit(1)
print(f"  ok: all {len(want)} expected words present")
PY
		verdict=1
	fi
	# The clip and the prompt text are this run's inputs, not the user's files.
	delete_file "dictate-clip.wav"
	delete_file "autopilot-dictation.txt"

	[[ $verdict -eq 0 ]] && echo "dictation: PASS" || echo "dictation: FAIL"
	return $verdict
}

# --- GUI dictation on the live microphone (not part of `all`) ---------------
#
# The two pad paths the clip gate cannot reach, on the real microphone and
# through the members the pad calls: dictate_hold presses and releases X
# (OnDictationKeyDown / OnDictationKeyUp), dictate_discard presses Dictate and
# then B (OnCancelClick). Needs a headset or USB microphone on the console and
# consent already recorded (scripts/mic-consent.sh). Nobody has to speak: a
# quiet room gives "no speech", which passes; what fails is an error outcome,
# a recording that the release did not end, or anything sent.
#   DICTATE_LANGUAGE  Whisper code, e.g. en
#   DICTATE_MODEL     transcription model already in LocalState
#   MIC_HOLD_MS       how long X is held (default 4000)
#   MIC_DISCARD_MS    how long before B (default 1500)

# The reason a live-microphone run failed, from the autopilot marker.
mic_failure_reason() {
	local marker="$1"
	case "$marker" in
	*"No microphone found"* | *DeviceNotAvailable*)
		echo "no microphone: connect a headset or a USB microphone to the console"
		;;
	*"UserPromptRequired"*)
		echo "no microphone consent recorded: run scripts/mic-consent.sh and answer the prompt"
		;;
	*"access denied"* | *"access was denied"* | *DeniedByUser* | *DeniedBySystem* | *AccessDenied*)
		echo "microphone access denied (Developer Mode: reinstall the package to be asked again)"
		;;
	*"is not set up"* | *"is not in LocalState"* | *"not a transcription model"*)
		echo "dictation model or language missing: check DICTATE_MODEL / DICTATE_LANGUAGE"
		;;
	*)
		echo "dictation itself failed (see the marker and the log)"
		;;
	esac
}

validate_micdictation() {
	echo "=== micdictation (live microphone: hold X then release, Dictate then B) ==="
	local v missing=0
	for v in DICTATE_LANGUAGE DICTATE_MODEL; do
		if [[ -z "${!v:-}" ]]; then
			echo "  FAIL: ${v} is not set"
			missing=1
		fi
	done
	if [[ -n "${DICTATE_LANGUAGE:-}${DICTATE_MODEL:-}" ]] &&
		! [[ "${DICTATE_LANGUAGE:-}" =~ ^[a-z]+$ && "${DICTATE_MODEL:-}" =~ ^[A-Za-z0-9._-]+$ ]]; then
		echo "  FAIL: DICTATE_LANGUAGE must be a Whisper code and DICTATE_MODEL a catalogue id"
		missing=1
	fi
	local hold_ms="${MIC_HOLD_MS:-4000}" discard_ms="${MIC_DISCARD_MS:-1500}"
	if ! [[ "$hold_ms" =~ ^[0-9]+$ && "$discard_ms" =~ ^[0-9]+$ ]]; then
		echo "  FAIL: MIC_HOLD_MS and MIC_DISCARD_MS must be whole milliseconds"
		missing=1
	fi
	if ((missing)); then
		echo "micdictation: FAIL"
		return 1
	fi
	if ! model_provisioned "$DICTATE_MODEL"; then
		echo "  FAIL: ${DICTATE_MODEL} is not in LocalState\\models\\"
		echo "  Seed it first:  ./scripts/provision-models.sh ${DICTATE_MODEL}"
		echo "micdictation: FAIL"
		return 1
	fi
	delete_file "autopilot-dictate-hold.txt"
	delete_file "autopilot-dictate-discard.txt"

	# A journaled empty conversation, not new_chat (#1095): cleanup owns it.
	local cid script marker
	cid=$(new_temp_chat "ap-micdictation") || return 1
	script=$(
		cat <<JSON
{"total_timeout_s": 420, "actions": [
  {"op": "load_chat", "id": "${cid}"},
  {"op": "set_dictation", "name": "${DICTATE_MODEL}", "language": "${DICTATE_LANGUAGE}"},
  {"op": "wait_idle"},
  {"op": "dictate_hold", "hold_ms": ${hold_ms}},
  {"op": "dictate_discard", "hold_ms": ${discard_ms}},
  {"op": "quit"}
]}
JSON
	)
	marker=$(run_autopilot 600 <<<"$script") || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	if [[ "$marker" != "ok" ]]; then
		echo "  FAIL: $(mic_failure_reason "$marker")"
		verdict=1
	fi
	local line
	line=$(grep -a "\[autopilot\] dictate_hold: " "$log" | tail -n1 || true)
	if [[ "$line" == *"stopped on release, nothing sent"* ]]; then
		echo "  ok: hold X: ${line#*dictate_hold: }"
	else
		echo "  FAIL: no 'dictate_hold: ... stopped on release, nothing sent' line in the log"
		verdict=1
	fi
	if grep -aq "\[xllama\] dictation: discarded" "$log" &&
		grep -aq "\[autopilot\] dictate_discard: .* no transcription, prompt unchanged, nothing sent" "$log"; then
		echo "  ok: B discarded the recording; no transcription, prompt unchanged"
	else
		echo "  FAIL: no 'dictation: discarded' and 'dictate_discard: ...' lines in the log"
		verdict=1
	fi
	local hold="${TMPDIR_LOCAL}/autopilot-dictate-hold.txt" discard="${TMPDIR_LOCAL}/autopilot-dictate-discard.txt"
	: >"$hold"
	: >"$discard"
	fetch_file "autopilot-dictate-hold.txt" "$hold"
	fetch_file "autopilot-dictate-discard.txt" "$discard"
	if ! python3 - "$hold" "$discard" "$hold_ms" <<'PY'; then
import sys
def receipt(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        key, sep, value = line.rstrip("\n").partition("=")
        if sep:
            out[key] = value
    return out
hold, discard, hold_ms = receipt(sys.argv[1]), receipt(sys.argv[2]), int(sys.argv[3])
rc = 0
result = hold.get("result")
if result in ("text", "no speech"):
    print(f"  ok: hold receipt result={result!r}"
          + (" (a quiet room: nothing heard)" if result == "no speech" else ""))
else:
    print(f"  FAIL: hold receipt result={result!r} (want 'text' or 'no speech')")
    rc = 1
try:
    seconds = float(hold.get("seconds", "nan"))
except ValueError:
    seconds = float("nan")
held = hold_ms / 1000.0
if held * 0.8 <= seconds <= held + 3.0:
    print(f"  ok: recorded {seconds:.2f} s for a {hold_ms} ms hold")
else:
    print(f"  FAIL: recorded {seconds!r} s for a {hold_ms} ms hold")
    rc = 1
if discard.get("result") == "discarded":
    print("  ok: discard receipt result='discarded'")
else:
    print(f"  FAIL: discard receipt result={discard.get('result')!r}")
    rc = 1
sys.exit(rc)
PY
		verdict=1
	fi
	# This run's receipts are not the user's files.
	delete_file "autopilot-dictate-hold.txt"
	delete_file "autopilot-dictate-discard.txt"

	[[ $verdict -eq 0 ]] && echo "micdictation: PASS" || echo "micdictation: FAIL"
	return $verdict
}

# --- Store SKU smoke (not part of `all`) -----------------------------------
#
# Chat + in-app catalogue download on the retail SKU. Headless flags are
# compiled out, so this is autopilot-only. Same package identity as Dev: install
# with `install-latest-build.sh --store` (uninstalls first, wipes LocalState).
# Restore with `install-latest-build.sh main --provision`.
# SSOT: docs/release-readiness.md.

validate_store() {
	echo "=== Store SKU smoke (chat + catalogue download) ==="
	local marker log verdict=0 cid

	echo "  -- no model until one is chosen; then catalogue download + GGUF chat (lfm25-350m)"
	cid=$(new_temp_chat "ap-store-chat") || return 1
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 850, "actions": [
  {"op": "set_model", "name": "lfm25-350m", "timeout_s": 600},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Say hello in one short sentence.", "timeout_s": 240},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	# No model is a default: nothing may be set up before the script chose one.
	python3 - "$log" <<'PY' || verdict=1
import sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
chosen = text.find("[autopilot] action 0 set_model start")
begin = text.find("EnsureModel: begin")
if chosen < 0:
    sys.exit("  FAIL: the log has no set_model action")
if 0 <= begin < chosen:
    sys.exit("  FAIL: a model was set up before the user chose one")
print("  ok: no model was set up before set_model")
PY
	if grep -aq 'EnsureModel: downloading' "$log"; then
		if grep -aq 'EnsureModel: download complete' "$log"; then
			echo "  ok: catalogue download of the chosen model completed"
		else
			echo "  FAIL: download started but did not complete"
			verdict=1
		fi
	elif grep -aq "EnsureModel: 'lfm25-350m' already provisioned" "$log"; then
		echo "  ok: lfm25-350m already on device"
	else
		echo "  FAIL: no catalogue download and no already-provisioned line"
		verdict=1
	fi
	if grep -aq 'GGUF model loaded via llama.cpp' "$log"; then
		echo "  ok: lfm25-350m loaded via llama.cpp"
	else
		echo "  FAIL: no llama.cpp GGUF session load in the log"
		verdict=1
	fi
	fetch_file "index.json" "${TMPDIR_LOCAL}/store-index.json" "chats"
	check_chat_titled "${TMPDIR_LOCAL}/store-index.json" "$cid" || verdict=1

	echo "  -- SKU fingerprint: set_api must be rejected"
	marker=$(
		run_autopilot 180 <<JSON
{"total_timeout_s": 120, "actions": [
  {"op": "set_api", "enabled": true, "port": ${XLLAMA_DEFAULT_API_PORT}}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	if [[ "$marker" == *"LAN API not available in Store SKU"* ]]; then
		echo "  ok: set_api rejected (Store SKU)"
	else
		echo "  FAIL: expected Store SKU to reject set_api (got: ${marker})"
		echo "  If this is the Dev SKU, install with: ./scripts/install-latest-build.sh --store"
		verdict=1
	fi

	[[ $verdict -eq 0 ]] && echo "Store SKU smoke: PASS" || echo "Store SKU smoke: FAIL"
	return $verdict
}

# --- dispatch --------------------------------------------------------------

# One place where a gate's exit status decides whether its screenshots are kept.
run_gate() {
	local name="$1" fn="$2" rc=0
	RING_MIDRUN=1
	[[ "$GATES_NO_MIDRUN_SHOTS" == *" ${name} "* ]] && RING_MIDRUN=0
	# Drop this gate's frames from a PREVIOUS invocation before running it. A
	# gate that now passes would otherwise leave yesterday's failure sitting in
	# SHOTS_DIR, and the next person to look would read it as evidence of the
	# run they just did.
	rm -f "${SHOTS_DIR}/${name}-"*.png
	# And drop the in-flight ring, which run_autopilot also does — but a gate can
	# fail its preflight and never get there. That happened on the first console
	# run of this feature: taesd bailed on a missing model, and the frames it
	# published were the previous gate's, showing Dev Home after that gate's own
	# `quit`. Evidence attributed to the wrong run is worse than no evidence.
	ring_reset
	"$fn" || rc=$?
	((rc != 0)) && save_fail_shots "$name"
	cleanup_temp_chats || rc=1
	return $rc
}

usage() {
	echo "Usage: $0 <routing|settings|gguf|longchat|longchat-repeat|kvsnap|coderpaste|thinkcut|thinkdone|genroom|taesd|dictation|micdictation|store|all|cleanup>" >&2
	echo "  dictation — needs DICTATE_CLIP, DICTATE_LANGUAGE, DICTATE_MODEL, DICTATE_EXPECT" >&2
	echo "  micdictation — live microphone; needs DICTATE_LANGUAGE, DICTATE_MODEL and a headset" >&2
	echo "  longchat-repeat <new-output-directory> — #725 measurement on both LFM models" >&2
	echo "  cleanup — retry verified removal of chats listed in XLLAMA_CHAT_JOURNAL" >&2
	echo "            (the retained chat-cleanup.pending from a failed gate)" >&2
}

CMD="${1:-}"
if [[ "$CMD" == longchat-repeat ]]; then
	[[ $# -eq 2 && -n "$2" ]] || { usage; exit 1; }
	LONGCHAT_OUT="$2"
	mkdir -- "$LONGCHAT_OUT" || exit 1
fi
# Before any gate touches the console (#645). The app state is read before
# backup_user_settings stops the app. cleanup and usage touch neither.
case "$CMD" in
routing | settings | gguf | longchat | longchat-repeat | kvsnap | coderpaste | thinkcut | thinkdone | genroom | taesd | dictation | micdictation | store | all)
	record_app_state
	backup_user_settings || exit 1
	# The image gate writes prompt.txt, diffuse-progress.txt and the owner's last
	# image (diffuse-out.png and its .done), and every run deletes the progress
	# file: the EXIT handler puts them back (#1112).
	localstate_remember "$DEPLOY" "$PFN" "$TMPDIR_LOCAL" prompt.txt diffuse-progress.txt \
		diffuse-out.png diffuse-out.png.done || exit 1
	;;
esac
case "$CMD" in
cleanup) cleanup_temp_chats ;;
routing) run_gate routing validate_routing ;;
settings) run_gate settings validate_settings ;;
gguf) run_gate gguf validate_gguf ;;
longchat) run_gate longchat validate_longchat ;;
longchat-repeat)
	run_gate longchat-repeat validate_longchat_repeat
	;;
kvsnap) run_gate kvsnap validate_kvsnap ;;
coderpaste) run_gate coderpaste validate_coderpaste ;;
thinkcut) run_gate thinkcut validate_thinkcut ;;
thinkdone) run_gate thinkdone validate_thinkdone ;;
genroom) run_gate genroom validate_genroom ;;
taesd) run_gate taesd validate_taesd ;;
dictation) run_gate dictation validate_dictation ;;
micdictation) run_gate micdictation validate_micdictation ;;
store)
	# Two-line arm on purpose: check-coherence.py treats `name) run_gate` on
	# one line as a hardware gate in `all`. Store smoke is a separate SKU.
	run_gate store validate_store
	;;
all)
	rc=0
	if ! model_provisioned "smollm2-360m-cpu-int4"; then
		echo "  WARN: smollm2-360m-cpu-int4 missing — provision it (provision-models.sh or install-latest-build.sh --provision)"
	fi
	run_gate routing validate_routing || rc=1
	run_gate settings validate_settings || rc=1
	run_gate gguf validate_gguf || rc=1
	run_gate longchat validate_longchat || rc=1
	run_gate kvsnap validate_kvsnap || rc=1
	run_gate coderpaste validate_coderpaste || rc=1
	run_gate thinkcut validate_thinkcut || rc=1
	run_gate thinkdone validate_thinkdone || rc=1
	run_gate genroom validate_genroom || rc=1
	run_gate taesd validate_taesd || rc=1
	echo
	echo "=== summary ==="
	[[ $rc -eq 0 ]] && echo "ALL PASS" || echo "SOME FAILED (exit ${rc})"
	exit $rc
	;;
*)
	usage
	exit 1
	;;
esac
