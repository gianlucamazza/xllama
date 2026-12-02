#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Sourced by the console drivers that overwrite or delete files in LocalState
# which something else also reads: model.txt and prompt.txt (the LAN API and
# the next launch), api.flag, the bench knobs. A driver that does not put them
# back changes the console for whoever uses it next (#1042).
#
#   localstate_remember <deploy.sh> <pfn> <work dir> <name>...
#       Before the driver touches them. A file that is in LocalState is copied
#       to <work dir>/localstate-original/; one the listing shows is not there
#       is noted as absent. May be called several times; the first reading of
#       a name is kept. When the listing or a copy cannot be read, the name is
#       noted as unknown: restore then leaves that file alone and fails,
#       because "could not see it" must not become "delete it".
#   localstate_restore
#       Upload every saved copy, delete every file that was absent. Returns 1
#       when a name was unknown or a restore failed, with a line on stderr per
#       name. Safe to call twice and from an EXIT trap.
#
# Names are plain LocalState file names (no subdirectory). The work directory
# must outlive the restore: remove it after calling localstate_restore.

LOCALSTATE_DEPLOY=""
LOCALSTATE_PFN=""
LOCALSTATE_DIR=""
declare -A LOCALSTATE_ORIGINAL=()

localstate_remember() {
	LOCALSTATE_DEPLOY="$1"
	LOCALSTATE_PFN="$2"
	LOCALSTATE_DIR="$3/localstate-original"
	shift 3
	local name present
	for name in "$@"; do
		if ! [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]]; then
			echo "console-localstate-restore: not a LocalState file name: ${name}" >&2
			return 1
		fi
	done
	mkdir -p "$LOCALSTATE_DIR" || return 1
	# One listing for the call: names in LocalState, lower-cased, one per line.
	# "ok" on the first line tells an empty folder from an unreadable answer.
	present=$("$LOCALSTATE_DEPLOY" list-localstate "$LOCALSTATE_PFN" 2>/dev/null |
		python3 -c '
import json, sys
try:
    items = json.load(sys.stdin).get("Items") or []
except ValueError:
    sys.exit(1)
print("ok")
print("\n".join(i.get("Name", "").lower() for i in items))
' 2>/dev/null) || present=""
	for name in "$@"; do
		[[ -z "${LOCALSTATE_ORIGINAL[$name]:-}" ]] || continue
		if [[ "${present%%$'\n'*}" != ok ]]; then
			LOCALSTATE_ORIGINAL[$name]=unknown
		elif ! grep -qxF "${name,,}" <<<"$present"; then
			LOCALSTATE_ORIGINAL[$name]=absent
		elif "$LOCALSTATE_DEPLOY" fetch-file "$LOCALSTATE_PFN" "$name" \
			"${LOCALSTATE_DIR}/${name}" >/dev/null 2>&1; then
			LOCALSTATE_ORIGINAL[$name]=saved
		else
			LOCALSTATE_ORIGINAL[$name]=unknown
		fi
	done
}

localstate_restore() {
	local name rc=0
	for name in "${!LOCALSTATE_ORIGINAL[@]}"; do
		case "${LOCALSTATE_ORIGINAL[$name]}" in
		saved)
			if "$LOCALSTATE_DEPLOY" upload-file "${LOCALSTATE_DIR}/${name}" \
				"$LOCALSTATE_PFN" >/dev/null 2>&1; then
				LOCALSTATE_ORIGINAL[$name]=restored
			else
				echo "console-localstate-restore: could not restore ${name}; its copy is ${LOCALSTATE_DIR}/${name}" >&2
				rc=1
			fi
			;;
		absent)
			"$LOCALSTATE_DEPLOY" delete-file "$LOCALSTATE_PFN" "$name" >/dev/null 2>&1 || true
			LOCALSTATE_ORIGINAL[$name]=restored
			;;
		unknown)
			echo "console-localstate-restore: ${name} was not readable before the run; left as the run wrote it" >&2
			rc=1
			;;
		esac
	done
	return "$rc"
}
