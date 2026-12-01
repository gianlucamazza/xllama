#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Sourced by the console drivers that launch a headless flag and wait for its
# completion marker (#930). Source it after console-app-state.sh: it talks to
# the console through the deploy.sh and the package that
# console_app_state_capture recorded.
#
#   console_headless_clear <label> <name>...
#       Before the launch, with the app stopped: delete the named LocalState
#       files, then list LocalState and return 1 ("stale <label>: <names>")
#       when one is still there or the listing cannot be read. A marker left by
#       the previous run would end the wait at once on that run's result.
#       Sets CONSOLE_HEADLESS_LOG_PRESENT to 1 when the listing has xllama.log.
#   console_headless_wait <marker> <local-out> <timeout-s> [poll-s] [context]
#       Poll for <marker> until the deadline; 0 once it is in <local-out>.
#       On timeout: "timeout waiting for <marker> (<context>)" on stderr, the
#       last 40 log lines, console_headless_stop, return 1.
#   console_headless_fetch <name> <local-out> <seconds>
#       One fetch cut after <seconds>, for a driver whose loop watches more
#       than one file. <local-out> exists only after a complete fetch.
#   console_headless_stop
#       Stop the app after a timeout: the headless process has not exited and
#       nothing else ends it. Says so on stderr and returns 1 when it failed.
#   console_headless_write <force> <dest>
#       Write stdin to <dest>. Unless <force> is 1 an existing <dest> is kept
#       and the call returns 1, so an artifact that appeared during the wait is
#       not replaced.
#
# A fetch inside the wait is bounded by the time left to the deadline. The log
# tail and the stop that follow a timeout get CONSOLE_HEADLESS_GRACE_S each
# (default 60), so a console that stops answering ends the driver at most that
# long after its timeout.

# shellcheck disable=SC2034 # read by the drivers
CONSOLE_HEADLESS_LOG_PRESENT=0

# Runs deploy.sh <args...> for at most <seconds>.
_console_headless_deploy() {
	local limit="$1"
	shift
	timeout -k 5 "$limit" "${CONSOLE_APP_DEPLOY:?console_app_state_capture was not called}" "$@"
}

console_headless_clear() {
	local label="$1" name listing verdict try
	shift
	CONSOLE_HEADLESS_LOG_PRESENT=0
	# An accepted delete can still be pending in the Device Portal: look again
	# a few times before calling the file stale.
	for try in 1 2 3 4 5; do
		for name in "$@"; do
			"$CONSOLE_APP_DEPLOY" delete-file "$CONSOLE_APP_PFN" "$name" >/dev/null 2>&1 || true
		done
		listing=$("$CONSOLE_APP_DEPLOY" list-localstate "$CONSOLE_APP_PFN" 2>/dev/null) || listing=""
		if ! verdict=$(python3 -c '
import json, sys
try:
    items = json.load(sys.stdin)["Items"]
    names = {i["Name"].lower() for i in items}
except (ValueError, KeyError, TypeError):
    sys.exit(2)
print(int("xllama.log" in names), *sorted(n for n in sys.argv[1:] if n.lower() in names))
' "$@" <<<"$listing"); then
			echo "could not list LocalState: refusing to launch over a possible stale ${label}" >&2
			return 1
		fi
		# shellcheck disable=SC2034
		CONSOLE_HEADLESS_LOG_PRESENT="${verdict%% *}"
		[[ "$verdict" == *" "* ]] || return 0
		((try == 5)) || sleep 1
	done
	echo "stale ${label}: ${verdict#* } still in LocalState after the delete" >&2
	return 1
}

console_headless_fetch() {
	local name="$1" out="$2" limit="$3"
	rm -f "$out" "${out}.part"
	if _console_headless_deploy "$limit" fetch-file "$CONSOLE_APP_PFN" "$name" "${out}.part" \
		>/dev/null 2>&1 && mv "${out}.part" "$out"; then
		return 0
	fi
	rm -f "${out}.part"
	return 1
}

console_headless_stop() {
	if ! _console_headless_deploy "${CONSOLE_HEADLESS_GRACE_S:-60}" stop-app "$CONSOLE_APP_PFN" \
		>/dev/null 2>&1; then
		echo "could not stop the app after the timeout; stop it by hand" >&2
		return 1
	fi
}

console_headless_wait() {
	local marker="$1" out="$2" timeout_s="$3" poll="${4:-3}" context="${5:-}"
	local deadline=$((SECONDS + timeout_s)) left
	echo "Waiting for ${marker} (timeout ${timeout_s}s) ..."
	while ((SECONDS < deadline)); do
		if console_headless_fetch "$marker" "$out" "$((deadline - SECONDS))"; then
			return 0
		fi
		left=$((deadline - SECONDS))
		((left <= 0)) || sleep "$((left < poll ? left : poll))"
	done
	echo "timeout waiting for ${marker}${context:+ (${context})}" >&2
	_console_headless_deploy "${CONSOLE_HEADLESS_GRACE_S:-60}" get-log "$CONSOLE_APP_PFN" 2>&1 |
		tail -40 || true
	console_headless_stop || true
	return 1
}

console_headless_write() {
	local force="$1" dest="$2"
	if [[ "$force" == 1 ]]; then
		cat >"$dest"
		return
	fi
	# noclobber opens with O_EXCL: the check and the create are one step.
	if ! (
		set -o noclobber
		cat >"$dest"
	) 2>/dev/null; then
		if [[ -e "$dest" ]]; then
			echo "refusing to replace $dest. Pass --force to override." >&2
		else
			echo "could not write $dest" >&2
		fi
		return 1
	fi
}
