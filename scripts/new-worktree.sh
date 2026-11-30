#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Create a worktree on a new branch from origin/main, ready to build: the
# llama.cpp submodule checked out and patched, and the linux-test preset
# configured. A plain `git worktree add` leaves the submodule empty, and a
# first build there recompiles llama.cpp from scratch.
#
#   scripts/new-worktree.sh <branch> [<directory>]
#
# The directory defaults to $XLLAMA_WORKTREES/<branch with / as ->, and
# XLLAMA_WORKTREES to ~/.cache/xllama-wt. The submodule is copied from the
# main checkout's clone when that holds the pinned commit. With ccache on
# PATH the build is configured to use it with paths relative to the worktree,
# so a second worktree at the same llama.cpp pin reuses the first one's objects.
set -euo pipefail

[[ $# -ge 1 && $# -le 2 && "$1" != -* ]] || {
	sed -n '5,16s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
	exit 2
}
branch="$1"
MAIN="$(git worktree list --porcelain | sed -n '1s/^worktree //p')"
dir="${2:-${XLLAMA_WORKTREES:-$HOME/.cache/xllama-wt}/${branch//\//-}}"

git -C "$MAIN" fetch --quiet origin
git -C "$MAIN" worktree add -b "$branch" "$dir" origin/main
cd "$dir"

# Take the pinned llama.cpp commit from the main checkout's clone when it has
# it (a local copy instead of a 400 MB download), else from the network.
modules="$(git -C "$MAIN" rev-parse --path-format=absolute --git-common-dir)/modules/llama.cpp"
pin="$(git rev-parse HEAD:llama.cpp)"
url="$(git config -f .gitmodules submodule.llama.cpp.url)"
if git -C "$modules" cat-file -e "$pin^{commit}" 2>/dev/null; then
	git -c protocol.file.allow=always -c "submodule.llama.cpp.url=file://$modules" \
		submodule update --init --recursive --depth 1
	git -C llama.cpp remote set-url origin "$url"
else
	git submodule update --init --recursive
fi
./scripts/apply-llama-patches.sh

launcher=()
if command -v ccache >/dev/null 2>&1; then
	# base_dir makes the paths under the worktree relative before hashing.
	settings="ccache;base_dir=$dir;hash_dir=false"
	launcher=("-DCMAKE_C_COMPILER_LAUNCHER=$settings" "-DCMAKE_CXX_COMPILER_LAUNCHER=$settings")
fi
cmake --preset linux-test "${launcher[@]}" >/dev/null

echo "worktree: $dir"
echo "branch:   $branch"
echo "build:    cmake --build $dir/build/linux-test -j4"
