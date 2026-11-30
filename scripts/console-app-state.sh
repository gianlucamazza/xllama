#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Sourced by the console drivers that run a headless flag. Such a run replaces
# the app's UI process with one that exits, so without this the console is
# left on Dev Home and a LAN client of the app that was running gets no
# answer.
#
#   console_app_state_capture <deploy.sh> <pfn>
#       Before the driver stops or starts anything: remember whether the app
#       was running and whether its LAN API was on (LocalState\api.flag).
#   console_app_state_finish <exit status> [cleanup command...]
#       The driver's EXIT trap: trap 'console_app_state_finish "$?" cleanup' EXIT
#       Runs the cleanup command, then, if the app was running, starts it
#       again and, when the API was on, waits for /health. Exits with the
#       driver's status, or 1 when the driver succeeded and the restore failed.
#
# Needs XBOX_IP for the /health wait. API_PORT defaults to the header's port
# (scripts/lan-api-defaults.sh). CONSOLE_APP_HEALTH_TIMEOUT_S bounds the wait
# (default 90).

CONSOLE_APP_DEPLOY=""
CONSOLE_APP_PFN=""
CONSOLE_APP_WAS_RUNNING=0
CONSOLE_APP_HAD_API=0

console_app_state_capture() {
	CONSOLE_APP_DEPLOY="$1"
	CONSOLE_APP_PFN="$2"
	CONSOLE_APP_WAS_RUNNING=0
	CONSOLE_APP_HAD_API=0
	if "$CONSOLE_APP_DEPLOY" is-running "$CONSOLE_APP_PFN" >/dev/null 2>&1; then
		CONSOLE_APP_WAS_RUNNING=1
	fi
	if "$CONSOLE_APP_DEPLOY" list-localstate "$CONSOLE_APP_PFN" 2>/dev/null |
		python3 -c '
import json, sys
items = json.load(sys.stdin).get("Items") or []
sys.exit(0 if any(i.get("Name", "").lower() == "api.flag" for i in items) else 1)
' 2>/dev/null; then
		CONSOLE_APP_HAD_API=1
	fi
}

# 0 when the app is back as it was found; a message on stderr otherwise.
console_app_state_restore() {
	[[ "$CONSOLE_APP_WAS_RUNNING" == 1 ]] || return 0
	if ! "$CONSOLE_APP_DEPLOY" start-app "$CONSOLE_APP_PFN" >/dev/null; then
		echo "console-app-state: could not start the app again; start it by hand" >&2
		return 1
	fi
	[[ "$CONSOLE_APP_HAD_API" == 1 ]] || return 0
	local port="${API_PORT:-}"
	if [[ -z "$port" ]]; then
		local dir
		dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
		# shellcheck disable=SC1090,SC1091
		source "${dir}/lan-api-defaults.sh"
		port="$API_PORT"
	fi
	local deadline=$((SECONDS + ${CONSOLE_APP_HEALTH_TIMEOUT_S:-90}))
	while ((SECONDS < deadline)); do
		if curl -s --max-time 5 "http://${XBOX_IP:?XBOX_IP not set}:${port}/health" >/dev/null 2>&1; then
			return 0
		fi
		sleep 2
	done
	echo "console-app-state: the app was started but /health did not answer on port ${port}" >&2
	return 1
}

console_app_state_finish() {
	local rc="${1:-0}"
	shift || true
	if (($#)); then
		"$@" || true
	fi
	if ! console_app_state_restore && [[ "$rc" == 0 ]]; then
		rc=1
	fi
	exit "$rc"
}
