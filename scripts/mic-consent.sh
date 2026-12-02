#!/usr/bin/env bash
# mic-consent.sh — ask for microphone consent from the app window (#1067).
#
# A headless probe (mic.flag) has no window, so the console cannot ask the
# user, and an app without recorded consent gets AccessDenied; in Developer
# Mode, Settings > App privacy cannot be changed. This uploads mic-consent.flag
# and starts the app normally: its window opens a MediaCapture audio session,
# the console shows its microphone prompt, and the person at the console
# answers it with the pad. The outcome (Allowed, Denied, NoDevice or an error
# code) comes back in mic-consent-result.txt. Run probe-mic.sh after Allowed.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/mic-consent.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1090,SC1091
source "${XBOX_ENV:-$HOME/.config/xllama/xbox-env}"
TIMEOUT_S=180

PFN=$("${SCRIPT_DIR}/deploy.sh" pfn 2>/dev/null || true)
[[ -n "$PFN" ]] || {
	echo "xllama not installed on console" >&2
	exit 1
}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
: >"$TMP/mic-consent.flag"

# An earlier answer must not be read as this one.
"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" "mic-consent-result.txt.done" >/dev/null 2>&1 || true
"${SCRIPT_DIR}/deploy.sh" delete-file "$PFN" "mic-consent-result.txt" >/dev/null 2>&1 || true
if "${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "mic-consent-result.txt.done" "$TMP/stale" 2>/dev/null; then
	echo "a previous mic-consent-result.txt.done could not be removed" >&2
	exit 1
fi

"${SCRIPT_DIR}/deploy.sh" upload-file "$TMP/mic-consent.flag" "$PFN" "" "mic-consent.flag"
"${SCRIPT_DIR}/deploy.sh" stop-app || true
sleep 1
"${SCRIPT_DIR}/deploy.sh" start-app
echo
echo ">>> AT THE CONSOLE: answer the microphone prompt for xllama (choose Allow). <<<"
echo "Waiting for mic-consent-result.txt.done (timeout ${TIMEOUT_S}s) ..."
deadline=$((SECONDS + TIMEOUT_S))
while ((SECONDS < deadline)); do
	if "${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "mic-consent-result.txt.done" "$TMP/done" 2>/dev/null; then
		break
	fi
	sleep 2
done
[[ -f "$TMP/done" ]] || {
	echo "timeout: no answer recorded (the prompt may still be on screen)" >&2
	exit 1
}
"${SCRIPT_DIR}/deploy.sh" fetch-file "$PFN" "mic-consent-result.txt" "$TMP/result" >/dev/null
outcome=$(head -n 1 "$TMP/result" | tr -d '\r\n')
echo "consent: ${outcome}"
sed -n '2p' "$TMP/result" | tr -d '\r'
[[ "$outcome" == "Allowed" ]]
