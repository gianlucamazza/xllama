#!/usr/bin/env bash
# check-win-link.sh — link the Windows test harnesses on Linux with clang-cl
# and lld-link against a local xwin splat, so an unresolved or duplicate
# symbol shows up before the CI round trip.
#
# scripts/check-win-syntax.sh only parses. Two defects passed it and failed in
# CI: a helper moved to a source file one harness does not link, and a wrong
# object lifetime in a harness. This catches the first kind. It does not run
# anything: the harnesses execute on WARP in CI, and MSVC remains the
# reference compiler and linker.
#
# It links the harnesses that need only the bridge sources. The ones that link
# ggml or llama.cpp (listed as "skipped") would need a Windows build of those
# libraries and stay CI-only.
#
# Needs: clang-cl, lld-link, llvm-lib, llvm-rc, llvm-mt, cmake, the xwin splat
# (see scripts/check-win-syntax.sh for the one-time command) and the llama.cpp
# submodule checkout (the harnesses include its vendored nlohmann/json).
# XLLAMA_LLVM_SUFFIX=-19 selects versioned tools.
#
# Usage: scripts/check-win-link.sh [harness-directory-name ...]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
XWIN="${UWP_XWIN_ROOT:-$HOME/.cache/uwp-crossbuild/xwin}"
SFX="${XLLAMA_LLVM_SUFFIX:-}"

for tool in "clang-cl$SFX" "lld-link$SFX" "llvm-lib$SFX" "llvm-rc$SFX" "llvm-mt$SFX" cmake; do
	command -v "$tool" >/dev/null || {
		echo "$tool not found" >&2
		exit 1
	}
done
[[ -d "$XWIN/crt/lib/x86_64" && -d "$XWIN/sdk/lib/um/x86_64" ]] || {
	echo "no xwin splat with libraries at $XWIN (see scripts/check-win-syntax.sh)" >&2
	exit 1
}
[[ -f "$ROOT/llama.cpp/vendor/nlohmann/json.hpp" ]] || {
	echo "no llama.cpp checkout at $ROOT/llama.cpp (git submodule update --init)" >&2
	exit 1
}

if [[ $# -eq 0 ]]; then
	harnesses=()
	for dir in "$ROOT"/tests/windows/*/; do
		harnesses+=("$(basename "$dir")")
	done
else
	harnesses=("$@")
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
fail=0
linked=0
for name in "${harnesses[@]}"; do
	lists="$ROOT/tests/windows/$name/CMakeLists.txt"
	[[ -f "$lists" ]] || continue
	# A harness that links ggml or llama needs those libraries built for Windows.
	if grep -Eq 'target_link_libraries\([^)]*\b(ggml|llama)\b' "$lists"; then
		echo "SKIP $name (links ggml or llama.cpp; CI only)"
		continue
	fi
	build="$WORK/$name"
	if cmake -S "$ROOT/tests/windows/$name" -B "$build" -G "Unix Makefiles" \
		-DCMAKE_TOOLCHAIN_FILE="$ROOT/cmake/xwin-clang-cl.cmake" -DXWIN_ROOT="$XWIN" \
		-DCMAKE_BUILD_TYPE=Release >"$build.log" 2>&1 &&
		cmake --build "$build" -j"${XLLAMA_LINK_JOBS:-4}" >>"$build.log" 2>&1; then
		echo "OK   $name"
		linked=$((linked + 1))
	else
		echo "FAIL $name"
		grep -E 'error|undefined symbol|duplicate symbol' "$build.log" | head -20 >&2 || true
		fail=1
	fi
done
if ((linked == 0 && fail == 0)); then
	echo "no harness was linked" >&2
	exit 1
fi
exit "$fail"
