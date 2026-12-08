#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# console-install-adapter.sh — put a LoRA adapter on the console as a trained
# model (#1076), or take it off.
#
#   install <dir>   <dir> holds adapter.gguf and its provenance.json (schema 2,
#                   with "adapter" and the catalogue "base" id), as
#                   training/host/run_job.sh stages them in
#                   training/out/<job>/trained/<id>/. The adapter goes to
#                   LocalState\trained\<id>\ with an empty .complete, last.
#   remove <id>     .complete first, so the app never sees a half-removed
#                   adapter as complete, then the adapter and its provenance.
#
# install refuses, and changes nothing, when:
#   - the base is not a catalogue GGUF entry (uwp/models/manifest.json);
#   - the base's file on the console is not its catalogue pin: exact size, and
#     the sha256 when the entry pins one (the check the app makes of a
#     download, model_file_plan.h);
#   - trained\<id>\ already exists, or its state cannot be read.
# The app is stopped before the upload; it picks the adapter up at its next
# start (scripts/console-ensure-running.sh).
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/console-install-adapter.sh install training/out/lfm25-1.2b-tools-it/trained/lfm25-1.2b-tools-it
#   ./scripts/console-install-adapter.sh remove lfm25-1.2b-tools-it
set -euo pipefail
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
MANIFEST="${MANIFEST:-${REPO_ROOT}/uwp/models/manifest.json}"

usage() {
	sed -n '5,14p' "$0" | sed 's/^# \{0,1\}//' >&2
	exit 2
}

# The size of <name> in LocalState\<subdir>, or nothing when it is not there.
# Fails when the listing itself cannot be read.
remote_size() {
	local subdir="$1" name="$2" listing
	listing=$("$DEPLOY" list-localstate "$PFN" "$subdir" 2>/dev/null) || return 1
	python3 -c 'import json, sys
items = json.loads(sys.argv[1]).get("Items", [])
print(next((i.get("FileSize", 0) for i in items if i.get("Name") == sys.argv[2]), ""))' \
		"$listing" "$name"
}

# present / absent / unknown for LocalState\trained\<id> (absent when empty).
trained_state() {
	local id="$1" has_trained has_id
	has_trained=$("$DEPLOY" list-localstate "$PFN" "" 2>/dev/null | python3 -c 'import json, sys
print(any(i.get("Name") == "trained" for i in json.load(sys.stdin).get("Items", [])))') || {
		echo unknown
		return
	}
	[[ "$has_trained" == "True" ]] || {
		echo absent
		return
	}
	has_id=$("$DEPLOY" list-localstate "$PFN" "trained" 2>/dev/null | python3 -c 'import json, sys
print(any(i.get("Name") == sys.argv[1] for i in json.load(sys.stdin).get("Items", [])))' "$id") || {
		echo unknown
		return
	}
	[[ "$has_id" == "True" ]] || {
		echo absent
		return
	}
	# An empty directory is what a removal leaves until the app's next start,
	# which drops it: nothing to replace.
	local files
	files=$("$DEPLOY" list-localstate "$PFN" "trained\\${id}" 2>/dev/null | python3 -c 'import json, sys
print(len(json.load(sys.stdin).get("Items", [])))') || {
		echo unknown
		return
	}
	[[ "$files" == 0 ]] && echo absent || echo present
}

check_base() {
	local base="$1" file bytes sha have
	read -r file bytes sha < <(python3 -c 'import json, sys
for e in json.load(open(sys.argv[1]))["models"]:
    if e["name"] == sys.argv[2]:
        f = next((f for f in e["files"] if f["filename"].endswith(".gguf")), None)
        if f:
            print(f["filename"], f.get("approx_bytes", 0), f.get("sha256") or "-")' \
		"$MANIFEST" "$base") || true
	[[ -n "${file:-}" ]] || {
		echo "FAIL: ${base} is not a catalogue GGUF entry" >&2
		return 1
	}
	have=$(remote_size "models\\${base}" "$file") || have=""
	[[ -n "$have" ]] || {
		echo "FAIL: the base ${base} (${file}) is not on the console; download it once (select it in Settings)" >&2
		return 1
	}
	if [[ "$bytes" != 0 && "$have" != "$bytes" ]]; then
		echo "FAIL: ${file} is ${have} bytes, the catalogue pins ${bytes}: an unfinished download" >&2
		return 1
	fi
	if [[ "$sha" != "-" ]]; then
		local tmp got
		tmp=$(mktemp)
		"$DEPLOY" fetch-file "$PFN" "$file" "$tmp" "models\\${base}" >/dev/null || true
		got=$(sha256sum "$tmp" 2>/dev/null | cut -d' ' -f1)
		rm -f "$tmp"
		[[ "$got" == "$sha" ]] || {
			echo "FAIL: ${file} sha256 ${got:-unreadable} is not the catalogue pin ${sha}" >&2
			return 1
		}
	fi
	local note="${have} bytes"
	[[ "$sha" != "-" ]] && note+=", sha256 ${sha:0:12}…"
	echo "ok: base ${base} matches its catalogue pin (${note})"
}

remove_adapter() {
	local id="$1" name rc=0
	"$DEPLOY" stop-app "$PFN" >/dev/null || return 1
	for name in .complete adapter.gguf provenance.json; do
		"$DEPLOY" delete-file "$PFN" "$name" "trained\\${id}" >/dev/null 2>&1 || rc=1
	done
	# A directory that no longer lists is gone; one that lists .complete is not.
	local left
	if left=$(remote_size "trained\\${id}" .complete) && [[ -n "$left" ]]; then
		echo "FAIL: .complete of trained\\${id} is still on the console" >&2
		return 1
	fi
	((rc == 0)) || echo "warn: a file of trained\\${id} was already gone or not deleted" >&2
	echo "removed: trained\\${id} (the app drops the empty directory)"
}

install_adapter() {
	local dir="$1" id base
	[[ -f "${dir}/adapter.gguf" && -f "${dir}/provenance.json" ]] || {
		echo "FAIL: ${dir} needs adapter.gguf and provenance.json" >&2
		return 1
	}
	read -r id base < <(python3 -c 'import json, sys
p = json.load(open(sys.argv[1]))
assert p.get("adapter", {}).get("file") == "adapter.gguf", "not an adapter provenance"
print(p["id"], p["base"]["id"])' "${dir}/provenance.json") || {
		echo "FAIL: ${dir}/provenance.json is not an adapter provenance with a base id" >&2
		return 1
	}
	[[ -n "${base:-}" ]] || {
		echo "FAIL: the provenance names no catalogue base" >&2
		return 1
	}
	check_base "$base" || return 1
	local state
	state=$(trained_state "$id")
	[[ "$state" == "absent" ]] || {
		echo "FAIL: trained\\${id} is already on the console (${state}); remove it first" >&2
		return 1
	}
	"$DEPLOY" stop-app "$PFN" >/dev/null || return 1
	local empty
	empty=$(mktemp -d)
	: >"${empty}/.complete"
	echo "uploading ${dir}/adapter.gguf to trained\\${id}..."
	if ! "$DEPLOY" upload-file "${dir}/adapter.gguf" "$PFN" "trained\\${id}" adapter.gguf >/dev/null ||
		! "$DEPLOY" upload-file "${dir}/provenance.json" "$PFN" "trained\\${id}" provenance.json >/dev/null; then
		rm -rf "$empty"
		echo "FAIL: upload failed; removing the partial trained\\${id}" >&2
		remove_adapter "$id" >&2 || true
		return 1
	fi
	local want got
	want=$(stat -c %s "${dir}/adapter.gguf")
	got=$(remote_size "trained\\${id}" adapter.gguf) || got=""
	if [[ "$got" != "$want" ]] ||
		! "$DEPLOY" upload-file "${empty}/.complete" "$PFN" "trained\\${id}" .complete >/dev/null; then
		rm -rf "$empty"
		echo "FAIL: adapter.gguf on the console is ${got:-unreadable} bytes, not ${want}; removing it" >&2
		remove_adapter "$id" >&2 || true
		return 1
	fi
	rm -rf "$empty"
	echo "installed: trained\\${id} (LoRA on ${base}); start the app to load it"
}

cmd="${1:-}"
arg="${2:-}"
[[ -n "$cmd" && -n "$arg" ]] || usage
PFN=$("$DEPLOY" pfn 2>/dev/null)
[[ -n "$PFN" ]] || {
	echo "Error: xllama not found on the console" >&2
	exit 1
}
case "$cmd" in
install) install_adapter "$arg" ;;
remove) remove_adapter "$arg" ;;
*) usage ;;
esac
