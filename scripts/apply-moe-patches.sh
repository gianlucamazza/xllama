#!/usr/bin/env bash
# apply-moe-patches.sh — apply the optional SSD MoE patches (patches/moe/) to llama.cpp.
#
# The optional CPU expert-streaming build (XLLAMA_ENABLE_MOE_STREAMING, #480)
# compiles llama.cpp with patches/moe/*.patch on top of the ordinary series
# (patches/0*-*.patch, scripts/apply-llama-patches.sh). The ordinary build and
# both ordinary UWP variants omit them. The manual Reader probe opts in.
# CMake refuses an ordinary configure while
# one is applied, and refuses a streaming configure while one is missing.
#
# The base must be exact: the submodule at the commit the superproject records,
# with every ordinary patch applied. A patch that neither applies nor is already
# present fails the run.
#
#   (none)          apply the missing MoE patches, in order
#   --check         apply nothing; exit 1 unless every MoE patch is applied
#   --check-absent  apply nothing; exit 1 if any MoE patch is applied
#   --revert        remove the applied MoE patches, in reverse order
#
# Run from anywhere.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mode=apply
case "${1:-}" in
"") ;;
--check) mode=check ;;
--check-absent) mode=check-absent ;;
--revert) mode=revert ;;
*)
	echo "usage: $0 [--check | --check-absent | --revert]" >&2
	exit 2
	;;
esac

if [[ ! -e "$ROOT/llama.cpp/.git" ]]; then
	echo "apply-moe-patches: initialize llama.cpp with git submodule update --init --recursive" >&2
	exit 1
fi

pinned="$(git -C "$ROOT" ls-tree HEAD llama.cpp | awk '{print $3}')"
head="$(git -C "$ROOT/llama.cpp" rev-parse HEAD)"
if [[ "$head" != "$pinned" ]]; then
	echo "apply-moe-patches: llama.cpp is at ${head}, the superproject pins ${pinned}" >&2
	exit 1
fi
if ! "$ROOT/scripts/apply-llama-patches.sh" --check >/dev/null; then
	echo "apply-moe-patches: the ordinary patches are not applied; run scripts/apply-llama-patches.sh first" >&2
	exit 1
fi

shopt -s nullglob
patches=("$ROOT"/patches/moe/[0-9]*-*.patch)
if ((${#patches[@]} == 0)); then
	echo "apply-moe-patches: no patch in patches/moe/" >&2
	exit 1
fi

cd "$ROOT/llama.cpp"
# A patch is applied (it reverses cleanly), absent (it applies cleanly), or in
# neither state: partly applied or edited after applying. The last is never
# read as absent, so an ordinary configure cannot compile edited MoE sources.
state_of() {
	if git apply --reverse --check "$1" 2>/dev/null; then
		echo applied
	elif git apply --check "$1" 2>/dev/null; then
		echo absent
	else
		echo unknown
	fi
}
require_known() {
	if [[ "$2" == unknown ]]; then
		echo "apply-moe-patches: $(basename "$1") is neither applied nor absent (edited or partly applied llama.cpp sources); restore them with git -C llama.cpp checkout -- . and scripts/apply-llama-patches.sh" >&2
		exit 1
	fi
}

case "$mode" in
check | check-absent)
	applied=()
	missing=()
	for patch in "${patches[@]}"; do
		state="$(state_of "$patch")"
		require_known "$patch" "$state"
		if [[ "$state" == applied ]]; then
			applied+=("$(basename "$patch")")
		else
			missing+=("$(basename "$patch")")
		fi
	done
	if [[ "$mode" == check ]] && ((${#missing[@]})); then
		echo "apply-moe-patches: not applied: ${missing[*]} — run scripts/apply-moe-patches.sh" >&2
		exit 1
	fi
	if [[ "$mode" == check-absent ]] && ((${#applied[@]})); then
		echo "apply-moe-patches: applied: ${applied[*]} — run scripts/apply-moe-patches.sh --revert" >&2
		exit 1
	fi
	echo "apply-moe-patches: ${#applied[@]} of ${#patches[@]} MoE patch(es) applied, llama.cpp @ $(git rev-parse --short HEAD)"
	;;
apply)
	count=0
	for patch in "${patches[@]}"; do
		state="$(state_of "$patch")"
		require_known "$patch" "$state"
		[[ "$state" == applied ]] && continue
		git apply "$patch"
		echo "apply-moe-patches: applied $(basename "$patch")."
		count=$((count + 1))
	done
	echo "apply-moe-patches: ${count} applied, llama.cpp @ $(git rev-parse --short HEAD)"
	;;
revert)
	count=0
	for ((i = ${#patches[@]} - 1; i >= 0; i--)); do
		patch="${patches[$i]}"
		state="$(state_of "$patch")"
		require_known "$patch" "$state"
		[[ "$state" == absent ]] && continue
		git apply --reverse "$patch"
		echo "apply-moe-patches: reverted $(basename "$patch")."
		count=$((count + 1))
	done
	echo "apply-moe-patches: ${count} reverted, llama.cpp @ $(git rev-parse --short HEAD)"
	;;
esac
