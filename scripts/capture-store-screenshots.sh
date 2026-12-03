#!/usr/bin/env bash
# capture-store-screenshots.sh — drive the autopilot to named UI states and grab
# a Device Portal screenshot at each one, for the Microsoft Store listing.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/capture-store-screenshots.sh [--out DIR] [--model NAME]
#
# Requires: an installed xllama build whose autopilot has the `mark` op, the
# named chat model and sd-turbo-fp16 in LocalState, curl. Output is PNG
# 1920x1080 straight from the console, which is inside the Store's accepted
# range (1366x768 - 3840x2160) with no resampling.
#
# Why `mark` and not sleeps: the host cannot see this process's UI and the app
# cannot reach the Device Portal, so "screenshot the finished answer" used to be
# a race between an autopilot action and a host-side sleep. The app parks on
# each named state and waits for us to delete its marker file, so every frame is
# taken at a state the app has confirmed it is in.
#
# The panes that are not the chat view — Settings, History and the image viewer
# — are all ContentDialogs, reached with the `show_pane` op: it opens the dialog,
# publishes the mark, waits for this script to grab and release it, then closes
# it in the SAME action so nothing is left on screen for whatever runs next.
#
# The image one is the reason that op exists. `generate_image` completes and the
# chat view only reports "> Image ready — open [*] Image to view", so a frame
# taken there shows chat text and a status line, not the image — measured, and
# it is why an earlier "03-image" state was removed rather than kept.
#
# The conversation the frames show is a journaled fixture (new_temp_chat in
# console-temp-chats.sh, opened with load_chat), not an autopilot new_chat whose
# id only the app knows: on exit the script removes it, so the owner's history
# is the same before and after (#1097). Removing it stops the app, so the app is
# started again afterwards. When the removal cannot be verified the script fails
# and prints the retry (validate-console.sh cleanup with the retained journal).
# settings.json (set_model), prompt.txt, diffuse-progress.txt and the owner's last
# image, diffuse-out.png and its .done (generate_image), are saved before the run
# and put back, or removed again, on exit (#1112).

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
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-file-upload.sh"

OUT_DIR="${REPO_ROOT}/docs/screenshots/store"
MODEL="lfm25-350m"
while [[ $# -gt 0 ]]; do
	case "$1" in
	--out)
		OUT_DIR="$2"
		shift 2
		;;
	--model)
		MODEL="$2"
		shift 2
		;;
	*)
		echo "Unknown argument: $1" >&2
		exit 1
		;;
	esac
done

# The model id is embedded in generated JSON and used as a catalogue key. Every
# id in uwp/models/manifest.json has this shape, and constraining it is more
# honest than trying to escape whatever a shell argument might contain.
if [[ ! "$MODEL" =~ ^[A-Za-z0-9._-]+$ ]]; then
	echo "Error: --model must match [A-Za-z0-9._-]+ (got '${MODEL}')" >&2
	exit 1
fi

CSRF_TOKEN=$(curl "${CURL_AUTH[@]}" "${BASE_URL}/" -o /dev/null -D - 2>/dev/null |
	sed -n 's/.*[Cc][Ss][Rr][Ff]-[Tt]oken=\([^;[:space:]]*\).*/\1/p' |
	tr -d '\r' | head -n1)
[[ -z "$CSRF_TOKEN" ]] && echo "Warning: no CSRF token — POST/DELETE may fail" >&2

PFN=$("${DEPLOY}" pfn 2>/dev/null)
[[ -z "$PFN" ]] && {
	echo "Error: xllama not installed" >&2
	exit 1
}

WORK=$(mktemp -d)
TMPDIR_LOCAL="$WORK" # the chat journal and the cleanup's scratch files
APP_LAUNCHED=0
# shellcheck source=scripts/console-temp-chats.sh
source "${SCRIPT_DIR}/console-temp-chats.sh"
# shellcheck source=scripts/console-localstate-restore.sh
source "${SCRIPT_DIR}/console-localstate-restore.sh"
# shellcheck source=scripts/console-app-state.sh
source "${SCRIPT_DIR}/console-app-state.sh"

# shellcheck disable=SC2329 # invoked from the EXIT trap
screenshots_exit() {
	local rc="$1" keep=0
	trap - EXIT
	if ! cleanup_temp_chats_or_retain; then
		rc=1
		keep=1
	fi
	# Put the owner's files back with the app stopped, so it cannot rewrite them;
	# the copies are in WORK, so a failed restore keeps it.
	if ((APP_LAUNCHED)); then
		stop_app || rc=1
	fi
	if ! localstate_restore; then
		rc=1
		keep=1
	fi
	# Leave running the app this script started; otherwise leave it as it was
	# found (a run that failed after journaling a chat must not leave a
	# running app stopped).
	if ((APP_LAUNCHED)); then
		"${DEPLOY}" start-app "$PFN" >/dev/null || rc=1
	else
		console_app_state_restore || rc=1
	fi
	((keep)) || rm -rf "$WORK"
	wdp_curl_auth_cleanup
	exit "$rc"
}
trap 'screenshots_exit "$?"' EXIT

FILE_EP="${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState"

# upload_file <local> [remote_subdir] [remote_name]
upload_file() {
	local local_path="$1" remote_dir="${2:-}" remote_name="${3:-}" ep="$FILE_EP"
	if [[ -n "$remote_dir" ]]; then
		"${DEPLOY}" mkdir-localstate "$PFN" "$remote_dir" >/dev/null || return 1
		ep="${ep}%5C${remote_dir//\\/%5C}"
	fi
	wdp_upload_file_request "$ep" "$local_path" "$remote_name"
}

# The chat cleanup stops the app before it rewrites chats\index.json.
stop_app() {
	"${DEPLOY}" stop-app "$PFN" >&2 || return 1
	sleep 2
}

delete_file() {
	curl "${CURL_AUTH[@]}" -H "X-CSRF-Token:${CSRF_TOKEN}" -X DELETE \
		"${FILE_EP}&filename=${1}" >/dev/null 2>&1 || true
}

# Fetch only on a real 200. WDP happily returns a 404 body, and treating that
# body as a marker label would make us screenshot a state the app never reached.
fetch_file_200() {
	local name="$1" dest="$2" code
	code=$(curl "${CURL_AUTH[@]}" -o "$dest" -w "%{http_code}" \
		"${FILE_EP}&filename=${name}" 2>/dev/null || echo "000")
	[[ "$code" == "200" ]]
}

restart_app() {
	# One stop and one start for every script: scripts/deploy.sh (#964).
	"${DEPLOY}" restart-app "$PFN" >/dev/null
}

grab_screenshot() {
	curl "${CURL_AUTH[@]}" -o "$1" --fail "${BASE_URL}/ext/screenshot" >/dev/null 2>&1
}

# Block until the app parks on the mark we expect. Echoes its label.
# Returns 1 on timeout, 2 if the run ended, 3 if the label is not the expected one.
#
# The label is read back from the device, so it is input this script does not
# control: it becomes a filename, and it decides which state a frame is
# attributed to. Both matter. A marker left behind by another tool, or a label
# with a path separator in it, would otherwise write outside OUT_DIR or file the
# wrong screenshot under a listing state. So it is checked against the exact
# label expected next, not merely sanitised.
wait_for_mark() {
	local timeout_s="$1" expected="$2" out="${WORK}/mark.txt" label
	local deadline=$((SECONDS + timeout_s))
	while ((SECONDS < deadline)); do
		if fetch_file_200 "autopilot-mark.txt" "$out"; then
			label=$(tr -d '\r\n' <"$out")
			if [[ -n "$label" ]]; then
				if [[ "$label" != "$expected" ]]; then
					echo "  Expected mark '${expected}', device says '${label}'" >&2
					return 3
				fi
				echo "$label"
				return 0
			fi
		fi
		# An autopilot that failed writes its marker and does NOT exit, so
		# without this a failed run would sit here for the full timeout of every
		# remaining state before anyone found out.
		if fetch_file_200 "autopilot-done.txt" "${WORK}/done.txt" &&
			grep -qE '^(ok|error:)' "${WORK}/done.txt"; then
			return 2
		fi
		sleep 2
	done
	return 1
}

# The app has confirmed the state; take the frame, then release it.
release_mark() { delete_file "autopilot-mark.txt"; }

# The listing states, in order: what the app is made to do, and the label that
# becomes the filename. A label of "-" means the action is setup and produces no
# frame — image generation is one, because the chat view it leaves behind says
# "Image ready" and shows nothing; the image itself is captured from the viewer
# pane two lines below. One source — the JSON below is generated from this, and
# the host waits for exactly this many parks. Deriving the count by grepping the
# generated JSON would be two representations of one fact, and the failure would
# be silent: one too many and the run hangs for a full timeout after finishing.
STATES=(
	"01-chat-answer|send|What can you do on this console?"
	"02-chat-multiturn|send|Now in one line."
	"-|generate_image|pixel art robot, simple colors"
	"04-image-viewer|show_pane|image"
	"05-settings|show_pane|settings"
	"06-history|show_pane|history"
)

json_escape() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }

# Whether the app was running, before the first change to the console.
console_app_state_capture "$DEPLOY" "$PFN"
# The conversation the frames show, journaled before it exists on the console.
CHAT_ID=$(new_temp_chat "ap-store-shots")

{
	printf '{\n  "total_timeout_s": 1500,\n  "actions": [\n'
	printf '    {"op": "set_model", "name": "%s"},\n' "$(json_escape "$MODEL")"
	printf '    {"op": "load_chat", "id": "%s"}' "$CHAT_ID"
	for state in "${STATES[@]}"; do
		IFS='|' read -r label op payload <<<"$state"
		case "$op" in
		send)
			printf ',\n    {"op": "send", "text": "%s", "timeout_s": 300}' \
				"$(json_escape "$payload")"
			;;
		generate_image)
			printf ',\n    {"op": "generate_image", "prompt": "%s", "steps": 1, "seed": 42, "timeout_s": 600}' \
				"$(json_escape "$payload")"
			;;
		show_pane)
			# Carries its own label, so no separate mark follows it.
			printf ',\n    {"op": "show_pane", "name": "%s", "label": "%s", "timeout_s": 180}' \
				"$(json_escape "$payload")" "$(json_escape "$label")"
			continue
			;;
		*)
			echo "Unknown op in STATES: $op" >&2
			exit 1
			;;
		esac
		[[ "$label" == "-" ]] || printf ',\n    {"op": "mark", "label": "%s", "timeout_s": 180}' \
			"$(json_escape "$label")"
	done
	printf '\n  ]\n}\n'
} >"${WORK}/autopilot.json"

# The app rejects malformed JSON with "bad autopilot.json", which would surface
# as a mystery timeout on the host. Catch it here, where the message is useful.
if command -v jq >/dev/null 2>&1; then
	jq -e . "${WORK}/autopilot.json" >/dev/null || {
		echo "Error: generated autopilot.json is not valid JSON" >&2
		cat "${WORK}/autopilot.json" >&2
		exit 1
	}
fi

printf 'go' >"${WORK}/autopilot.flag"

echo "==> Model ${MODEL}, output ${OUT_DIR}"
mkdir -p "$OUT_DIR"

# A marker or a done-file left by an earlier run would release the first mark
# instantly, and we would screenshot the splash screen.
# Before anything below or the run changes them.
localstate_remember "$DEPLOY" "$PFN" "$WORK" settings.json prompt.txt diffuse-progress.txt \
	diffuse-out.png diffuse-out.png.done
delete_file "autopilot-mark.txt"
delete_file "autopilot-done.txt"
delete_file "diffuse-progress.txt"

# Accept the first-run disclaimer, byte-for-byte what pressing "I understand"
# writes. Not cosmetic: ShowAsync() only completes on a button press and no human
# is at the pad, so without this EVERY frame would carry the "Before you start"
# modal and the on-screen keyboard over the UI — measured, not assumed. A Store
# listing screenshot showing an unacknowledged first-run dialog is not a
# screenshot of the app.
printf '1\n' >"${WORK}/disclaimer.accepted"
upload_file "${WORK}/disclaimer.accepted"
upload_file "${WORK}/autopilot.json"
upload_file "${WORK}/autopilot.flag"
APP_LAUNCHED=1
restart_app

CAPTURED_STATES=()
for state in "${STATES[@]}"; do
	[[ "${state%%|*}" == "-" ]] || CAPTURED_STATES+=("$state")
done
echo "==> Waiting for ${#CAPTURED_STATES[@]} states"

captured=0
for state in "${CAPTURED_STATES[@]}"; do
	expected="${state%%|*}"
	rc=0
	label=$(wait_for_mark 900 "$expected") || rc=$?
	case "$rc" in
	0) ;;
	2)
		echo "  The run ended before '${expected}'" >&2
		break
		;;
	3)
		echo "  Refusing to attribute a frame to the wrong state" >&2
		break
		;;
	*)
		echo "  No mark within 900s — the app is stuck or the run failed" >&2
		break
		;;
	esac
	dest="${OUT_DIR}/${label}.png"
	if grab_screenshot "$dest"; then
		echo "  ${label} -> ${dest}"
		captured=$((captured + 1))
	else
		echo "  ${label}: GET /ext/screenshot failed" >&2
		rm -f "$dest"
	fi
	release_mark
done

# The script has no `quit`, so the app stays up and writes the marker itself.
marker=""
deadline=$((SECONDS + 120))
while ((SECONDS < deadline)); do
	if fetch_file_200 "autopilot-done.txt" "${WORK}/done.txt" &&
		grep -qE '^(ok|error:)' "${WORK}/done.txt"; then
		marker=$(cat "${WORK}/done.txt")
		break
	fi
	sleep 5
done
echo "==> autopilot: ${marker:-<no marker>}"
if [[ "$marker" != ok ]]; then
	"${DEPLOY}" get-log "$PFN" 2>/dev/null | tail -40 >&2 || true
fi

echo "==> Captured ${captured} screenshots"
if ((captured == 0)); then
	echo "Error: nothing captured" >&2
	exit 1
fi

# Store rejects anything outside 1366x768 - 3840x2160, so verify rather than
# assume the console gave us what it usually gives us.
if command -v identify >/dev/null 2>&1; then
	for f in "${OUT_DIR}"/*.png; do
		echo "  $(basename "$f"): $(identify -format '%wx%h' "$f")"
	done
else
	echo "  (install imagemagick to verify dimensions)"
fi
