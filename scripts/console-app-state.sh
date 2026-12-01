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
#   console_app_ensure_running <deploy.sh> <pfn>
#       The end-of-slot step for a person or a session: the app running and,
#       with the API on, /health answering; a headless process still exiting
#       is waited for first. Command line: scripts/console-ensure-running.sh.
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
	if _console_app_has_api; then
		CONSOLE_APP_HAD_API=1
	fi
}

# Whether LocalState holds api.flag, so the app serves the LAN API.
_console_app_has_api() {
	"$CONSOLE_APP_DEPLOY" list-localstate "$CONSOLE_APP_PFN" 2>/dev/null |
		python3 -c '
import json, sys
items = json.load(sys.stdin).get("Items") or []
sys.exit(0 if any(i.get("Name", "").lower() == "api.flag" for i in items) else 1)
' 2>/dev/null
}

_console_app_api_port() {
	if [[ -n "${API_PORT:-}" ]]; then
		echo "$API_PORT"
		return
	fi
	local dir
	dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
	# shellcheck disable=SC1090,SC1091
	(source "${dir}/lan-api-defaults.sh" && echo "$API_PORT")
}

_console_app_health_once() {
	curl -s --max-time 5 "http://${XBOX_IP:?XBOX_IP not set}:$1/health" >/dev/null 2>&1
}

# Waits up to CONSOLE_APP_HEALTH_TIMEOUT_S (default 90) for /health.
_console_app_wait_health() {
	local port
	port="$(_console_app_api_port)" || return 1
	local deadline=$((SECONDS + ${CONSOLE_APP_HEALTH_TIMEOUT_S:-90}))
	while ((SECONDS < deadline)); do
		if _console_app_health_once "$port"; then
			return 0
		fi
		sleep 2
	done
	echo "console-app-state: the app was started but /health did not answer on port ${port}" >&2
	return 1
}

# 0 when the app is back as it was found; a message on stderr otherwise.
console_app_state_restore() {
	[[ "$CONSOLE_APP_WAS_RUNNING" == 1 ]] || return 0
	if ! "$CONSOLE_APP_DEPLOY" start-app "$CONSOLE_APP_PFN" >/dev/null; then
		echo "console-app-state: could not start the app again; start it by hand" >&2
		return 1
	fi
	[[ "$CONSOLE_APP_HAD_API" == 1 ]] || return 0
	_console_app_wait_health
}

# The end-of-slot step: leave the app running and, with the API on, answering.
#   console_app_ensure_running <deploy.sh> <pfn>
# deploy.sh is-running counts any xllama process, so a headless probe that is
# still exiting reads as "running": deciding on that one read left the app
# stopped. With the API on, an answer from /health ends it at once. Otherwise
# it waits up to CONSOLE_APP_EXIT_WAIT_S (default 60) for no xllama process,
# starts the app if none remains, and with the API on waits for /health. A
# process still there after the wait is taken for the running app.
console_app_ensure_running() {
	CONSOLE_APP_DEPLOY="$1"
	CONSOLE_APP_PFN="$2"
	local api=0
	if _console_app_has_api; then
		api=1
		_console_app_health_once "$(_console_app_api_port)" && return 0
	fi
	local deadline=$((SECONDS + ${CONSOLE_APP_EXIT_WAIT_S:-60})) running=1
	while ((SECONDS < deadline)); do
		if ! "$CONSOLE_APP_DEPLOY" is-running "$CONSOLE_APP_PFN" >/dev/null 2>&1; then
			running=0
			break
		fi
		sleep 2
	done
	if ((running == 0)) && ! "$CONSOLE_APP_DEPLOY" start-app "$CONSOLE_APP_PFN" >/dev/null; then
		echo "console-app-state: could not start the app; start it by hand" >&2
		return 1
	fi
	((api == 1)) || return 0
	_console_app_wait_health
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
