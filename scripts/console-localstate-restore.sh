#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Sourced by the console drivers that overwrite or delete files in LocalState
# which something else also reads: model.txt and prompt.txt (the LAN API and
# the next launch), api.flag, the bench knobs, settings.json, and the owner's
# preference samples in training\samples.jsonl. A driver that does not put them
# back changes the console for whoever uses it next (#1042, #1112).
#
#   localstate_remember <deploy.sh> <pfn> <work dir> <name>...
#       Before the driver touches them. A file that is in LocalState is copied
#       to <work dir>/localstate-original/; one the listing shows is not there
#       is noted as absent. May be called several times; the first reading of
#       a name is kept. When the listing or a copy cannot be read, the name is
#       noted as unknown: restore then leaves that file alone and fails,
#       because "could not see it" must not become "delete it".
#   localstate_restore
#       Upload every saved copy, delete every file that was absent. A delete
#       that fails leaves the name unrestored unless a fresh listing shows the
#       file is already gone (Device Portal 404 on a missing file). Returns 1
#       when a name was unknown or a restore failed, with a line on stderr per
#       name. Safe to call twice and from an EXIT trap.
#
# A name is a LocalState file name, or a path under LocalState with backslash
# separators (training\samples.jsonl); each part is [A-Za-z0-9._-]+ and none is
# "." or "..". The work directory must outlive the restore: remove it after
# calling localstate_restore.

LOCALSTATE_DEPLOY=""
LOCALSTATE_PFN=""
LOCALSTATE_DIR=""
declare -A LOCALSTATE_ORIGINAL=()

_localstate_valid_name() {
	local dots='(^|\\)\.\.?(\\|$)'
	[[ "$1" =~ ^[A-Za-z0-9._-]+(\\[A-Za-z0-9._-]+)*$ ]] && ! [[ "$1" =~ $dots ]]
}

# _localstate_split <name> — sets _LS_DIR (empty at the root) and _LS_BASE.
_localstate_split() {
	if [[ "$1" == *\\* ]]; then
		_LS_DIR="${1%\\*}"
		_LS_BASE="${1##*\\}"
	else
		_LS_DIR=""
		_LS_BASE="$1"
	fi
}

# The names in one LocalState folder, lower-cased, after an "ok" line that tells
# an empty folder from an unreadable answer. Empty output: unreadable.
_localstate_list() {
	"$LOCALSTATE_DEPLOY" list-localstate "$LOCALSTATE_PFN" "$1" 2>/dev/null |
		python3 -c '
import json, sys
try:
    items = json.load(sys.stdin).get("Items") or []
except ValueError:
    sys.exit(1)
print("ok")
print("\n".join(i.get("Name", "").lower() for i in items))
' 2>/dev/null || true
}

localstate_remember() {
	LOCALSTATE_DEPLOY="$1"
	LOCALSTATE_PFN="$2"
	LOCALSTATE_DIR="$3/localstate-original"
	shift 3
	local name present copy
	for name in "$@"; do
		if ! _localstate_valid_name "$name"; then
			echo "console-localstate-restore: not a LocalState file name: ${name}" >&2
			return 1
		fi
	done
	mkdir -p "$LOCALSTATE_DIR" || return 1
	# One listing per folder for the call. Keys carry a "/" so the root is not
	# an empty subscript.
	local -A folder_lists=()
	for name in "$@"; do
		[[ -z "${LOCALSTATE_ORIGINAL[$name]:-}" ]] || continue
		_localstate_split "$name"
		[[ -n "${folder_lists[/$_LS_DIR]+set}" ]] || folder_lists[/$_LS_DIR]=$(_localstate_list "$_LS_DIR")
		present="${folder_lists[/$_LS_DIR]}"
		copy="${LOCALSTATE_DIR}/${name//\\//}"
		if [[ "${present%%$'\n'*}" != ok ]]; then
			LOCALSTATE_ORIGINAL[$name]=unknown
		elif ! grep -qxF "${_LS_BASE,,}" <<<"$present"; then
			LOCALSTATE_ORIGINAL[$name]=absent
		elif mkdir -p "$(dirname "$copy")" &&
			"$LOCALSTATE_DEPLOY" fetch-file "$LOCALSTATE_PFN" "$_LS_BASE" "$copy" \
				"$_LS_DIR" >/dev/null 2>&1; then
			LOCALSTATE_ORIGINAL[$name]=saved
		else
			LOCALSTATE_ORIGINAL[$name]=unknown
		fi
	done
}

localstate_restore() {
	local name rc=0 copy present
	for name in "${!LOCALSTATE_ORIGINAL[@]}"; do
		_localstate_split "$name"
		copy="${LOCALSTATE_DIR}/${name//\\//}"
		case "${LOCALSTATE_ORIGINAL[$name]}" in
		saved)
			if "$LOCALSTATE_DEPLOY" upload-file "$copy" "$LOCALSTATE_PFN" \
				"$_LS_DIR" "$_LS_BASE" >/dev/null 2>&1; then
				LOCALSTATE_ORIGINAL[$name]=restored
			else
				echo "console-localstate-restore: could not restore ${name}; its copy is ${copy}" >&2
				rc=1
			fi
			;;
		absent)
			if "$LOCALSTATE_DEPLOY" delete-file "$LOCALSTATE_PFN" "$_LS_BASE" "$_LS_DIR" \
				>/dev/null 2>&1; then
				LOCALSTATE_ORIGINAL[$name]=restored
			else
				present=$(_localstate_list "$_LS_DIR")
				if [[ "${present%%$'\n'*}" == ok ]] &&
					! grep -qxF "${_LS_BASE,,}" <<<"$present"; then
					LOCALSTATE_ORIGINAL[$name]=restored
				else
					echo "console-localstate-restore: could not remove ${name}" >&2
					rc=1
				fi
			fi
			;;
		unknown)
			echo "console-localstate-restore: ${name} was not readable before the run; left as the run wrote it" >&2
			rc=1
			;;
		esac
	done
	return "$rc"
}
