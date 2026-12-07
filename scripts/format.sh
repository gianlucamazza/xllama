#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Format or check files with the formatter versions CI installs. The pins are
# read from .github/tool-versions.conf; a clang-format or ShellCheck of another
# version is refused, because CI rejects what a different release produces.
#
#   scripts/format.sh                 format files changed against origin/main
#   scripts/format.sh --check         check them, change nothing (exit 1 on a diff)
#   scripts/format.sh [--check] FILE… only these files
#   scripts/format.sh [--check] --all every tracked file CI checks
#
# C/C++ goes through clang-format, Markdown through prettier, and
# scripts/*.sh through shellcheck (a check in both modes; a changed script
# checks them all, because scripts source each other).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

pin() {
	local value
	value="$(sed -n "s/^$1=//p" .github/tool-versions.conf)"
	[[ -n "$value" ]] || {
		echo "format.sh: $1 is not in .github/tool-versions.conf" >&2
		exit 2
	}
	printf '%s\n' "$value"
}
CLANG_FORMAT_VERSION="$(pin CLANG_FORMAT_VERSION)"
PRETTIER_VERSION="$(pin PRETTIER_VERSION)"
SHELLCHECK_VERSION="$(pin SHELLCHECK_VERSION)"

check=0
all=0
files=()
for arg in "$@"; do
	case "$arg" in
	--check) check=1 ;;
	--all) all=1 ;;
	-h | --help)
		sed -n '5,16s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
		exit 0
		;;
	-*)
		echo "format.sh: unknown option $arg" >&2
		exit 2
		;;
	*) files+=("$arg") ;;
	esac
done

if ((all)); then
	mapfile -t files < <(git ls-files)
elif ((${#files[@]} == 0)); then
	base="$(git merge-base HEAD origin/main 2>/dev/null || echo HEAD)"
	mapfile -t files < <({
		git diff --name-only --diff-filter=d "$base"
		git ls-files --others --exclude-standard
	} | sort -u)
fi

cxx=()
markdown=()
shell=()
for f in "${files[@]}"; do
	[[ -f "$f" ]] || continue
	case "$f" in
	llama.cpp/* | vendor/* | build/* | build-uwp-test/*) ;;
	*.cpp | *.h | *.c) cxx+=("$f") ;;
	*.md | *.markdown) markdown+=("$f") ;;
	scripts/*.sh) shell+=("$f") ;;
	esac
done

# The first candidate that reports exactly the pinned version.
find_tool() {
	local version="$1" candidate
	shift
	for candidate in "$@"; do
		command -v "$candidate" >/dev/null 2>&1 || continue
		if "$candidate" --version 2>/dev/null | grep -qF "$version"; then
			printf '%s\n' "$candidate"
			return 0
		fi
	done
	return 1
}

status=0

if ((${#cxx[@]})); then
	clang_format="$(find_tool "version $CLANG_FORMAT_VERSION" \
		"${CLANG_FORMAT:-clang-format}" "clang-format-$CLANG_FORMAT_VERSION" \
		"$HOME/.local/bin/clang-format-$CLANG_FORMAT_VERSION" "$HOME/.local/bin/clang-format")" || {
		echo "format.sh: no clang-format $CLANG_FORMAT_VERSION found." >&2
		echo "  pip3 install --user 'clang-format==$CLANG_FORMAT_VERSION', or set CLANG_FORMAT." >&2
		exit 2
	}
	if ((check)); then
		"$clang_format" --dry-run --Werror "${cxx[@]}" || status=1
	else
		"$clang_format" -i "${cxx[@]}"
	fi
fi

if ((${#markdown[@]})); then
	# prettier applies .prettierignore itself; --ignore-unknown keeps a
	# file list from failing on a path it does not handle.
	mode=--write
	((check)) && mode=--check
	npx --yes "prettier@$PRETTIER_VERSION" "$mode" --ignore-unknown --log-level warn \
		"${markdown[@]}" || status=1
fi

if ((${#shell[@]})); then
	shellcheck_bin="$(find_tool "version: ${SHELLCHECK_VERSION#v}" \
		"${SHELLCHECK:-shellcheck}" "$HOME/.local/bin/shellcheck")" || {
		echo "format.sh: no ShellCheck ${SHELLCHECK_VERSION#v} found (set SHELLCHECK)." >&2
		exit 2
	}
	# Always the whole set, as CI runs it: a script that sources another is
	# only followed when both are on the command line (SC1091 otherwise).
	"$shellcheck_bin" scripts/*.sh || status=1
fi

echo "format.sh: ${#cxx[@]} C/C++, ${#markdown[@]} Markdown, ${#shell[@]} shell file(s)" \
	"$( ((check)) && echo checked || echo formatted)"
exit "$status"
