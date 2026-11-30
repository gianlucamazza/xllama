#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# List, and with --apply remove, the git worktrees whose work is already in
# main. Sessions create one worktree per branch; nothing removes them when the
# pull request merges, and a stale one is easy to mistake for current code.
#
#   scripts/prune-worktrees.sh           # report only
#   scripts/prune-worktrees.sh --apply   # remove what the report marks "remove"
#   scripts/prune-worktrees.sh --keep '*/rel112*' --keep 'fix/*'
#       never remove a worktree whose path or branch matches the glob
#       (another session's work); repeatable, with or without --apply
#   scripts/prune-worktrees.sh --idle-hours 0
#       also consider worktrees used recently (default: idle for 24 hours)
#
# A worktree is removed only when all of these hold:
#   - it is not the main checkout, is not locked and matches no --keep glob;
#   - its HEAD has not moved in the last --idle-hours hours (someone may be
#     working in it: a worktree just created from origin/main looks merged);
#   - it has no uncommitted or untracked file (ignored build trees and the
#     patched llama.cpp submodule do not count);
#   - its HEAD is an ancestor of origin/main, or a merged pull request for
#     that branch has the commit in its history and no open pull request uses
#     the branch.
# The local branch is deleted with it. Everything else is reported and kept.
# Needs gh for the pull request lists; run `git fetch origin` first.
set -euo pipefail

apply=0
idle_hours=24
keep=()
while (($#)); do
	case "$1" in
	--apply) apply=1 ;;
	--idle-hours)
		[[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || {
			echo "prune-worktrees.sh: --idle-hours needs a number" >&2
			exit 2
		}
		idle_hours="$2"
		shift
		;;
	--keep)
		[[ $# -ge 2 ]] || {
			echo "prune-worktrees.sh: --keep needs a glob" >&2
			exit 2
		}
		keep+=("$2")
		shift
		;;
	*)
		sed -n '5,28s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
		exit 2
		;;
	esac
	shift
done

ROOT="$(git rev-parse --show-toplevel)"
MAIN="$(git worktree list --porcelain | sed -n '1s/^worktree //p')"
cd "$ROOT"

merged="$(gh pr list --state merged --limit 1000 --json headRefName,headRefOid \
	--jq '.[] | "\(.headRefName) \(.headRefOid)"')"
open="$(gh pr list --state open --limit 1000 --json headRefName --jq '.[].headRefName')"

# Head commits of the merged pull requests that used this branch name.
merged_heads() {
	awk -v branch="$1" '$1 == branch { print $2 }' <<<"$merged"
}
# True when a merged pull request's head has this commit in its history.
merged_contains() {
	local oid
	while IFS= read -r oid; do
		[[ -n "$oid" ]] || continue
		git cat-file -e "$oid^{commit}" 2>/dev/null || continue
		git merge-base --is-ancestor "$2" "$oid" && return 0
	done < <(merged_heads "$1")
	return 1
}

kept_by_glob() {
	local glob
	for glob in "${keep[@]}"; do
		# shellcheck disable=SC2053  # the right-hand side is a glob on purpose
		[[ "$1" == $glob || "$2" == $glob ]] && return 0
	done
	return 1
}

removed=0
kept=0
path="" head="" branch="" locked=0
decide() {
	[[ -n "$path" ]] || return 0
	local reason="" verdict=keep
	if [[ "$path" == "$MAIN" ]]; then
		reason="main checkout"
	elif ((locked)); then
		reason="locked"
	elif kept_by_glob "$path" "$branch"; then
		reason="matches --keep"
	elif (($(date +%s) - $(git -C "$path" reflog -1 --format=%ct HEAD 2>/dev/null || echo 0) < idle_hours * 3600)); then
		reason="used in the last $idle_hours hours"
	elif [[ ! -d "$path" ]]; then
		reason="directory missing (git worktree prune)"
	elif [[ -n "$(git -C "$path" status --porcelain --ignore-submodules=all 2>/dev/null)" ]]; then
		reason="uncommitted or untracked files"
	elif git merge-base --is-ancestor "$head" origin/main 2>/dev/null; then
		verdict=remove
		reason="HEAD is in origin/main"
	elif [[ -n "$branch" ]] && grep -qxF "$branch" <<<"$open"; then
		reason="open pull request"
	elif [[ -n "$branch" ]] && grep -qxF "$branch $head" <<<"$merged"; then
		verdict=remove
		reason="merged pull request at this commit"
	elif [[ -n "$branch" ]] && merged_contains "$branch" "$head"; then
		verdict=remove
		reason="merged pull request contains this commit"
	elif [[ -n "$branch" ]] && [[ -n "$(merged_heads "$branch")" ]]; then
		reason="merged pull request, but local commits are not in it: review by hand"
	else
		reason="not merged"
	fi
	printf '%-6s %-58s %s\n' "$verdict" "${branch:-(detached ${head:0:8})}" "$reason"
	if [[ "$verdict" == remove ]]; then
		removed=$((removed + 1))
		if ((apply)); then
			# The checks above found nothing to lose; --force is for the
			# initialised submodule and the ignored build trees.
			git worktree remove --force "$path"
			[[ -z "$branch" ]] || git branch -q -D "$branch"
		fi
	else
		kept=$((kept + 1))
	fi
	return 0
}

while IFS= read -r line; do
	case "$line" in
	"worktree "*)
		decide
		path="${line#worktree }" head="" branch="" locked=0
		;;
	"HEAD "*) head="${line#HEAD }" ;;
	"branch refs/heads/"*) branch="${line#branch refs/heads/}" ;;
	locked*) locked=1 ;;
	esac
done < <(git worktree list --porcelain)
decide

if ((apply)); then
	echo "removed $removed worktree(s), kept $kept"
else
	echo "$removed worktree(s) can be removed (--apply), $kept kept"
fi
