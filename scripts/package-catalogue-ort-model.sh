#!/usr/bin/env bash
# package-catalogue-ort-model.sh — stage flat models-v1 assets from an ORT GenAI dir
#
# Stages every file of a GenAI export as <catalogue-name>_<file>: a
# decoder-only LLM (genai_config.json, tokenizer files, model.onnx) or an
# encoder-decoder such as Whisper (encoder.onnx, decoder.onnx,
# audio_processor_config.json). Prints each asset's size and sha256 for the
# manifest entry's files[].
#
# The weight layout follows the route (docs/uwp-constraints.md §8, #893):
#   - CPU route (no "dml" provider in genai_config.json): every graph keeps
#     its weights in <graph>.onnx.data (scripts/split_onnx_external_data.py).
#     ORT maps that file, so sparsely read weights such as the token
#     embedding are not all resident.
#   - DML route: graphs are self-contained (scripts/merge_onnx_external_data.py).
# A directory in the other layout is refused.
#
# --weights-tag TAG names the graph and data files <catalogue-name>_TAG_<file>,
# for a new layout of an entry whose old asset names are already released
# (released assets are never replaced).
#
# Usage:
#   ./scripts/package-catalogue-ort-model.sh [--weights-tag TAG] <catalogue-name> <model-dir> [out-dir]
#
# Example:
#   ./scripts/split_onnx_external_data.py ~/.cache/xllama-asr/whisper-base-cpu-fp32
#   ./scripts/package-catalogue-ort-model.sh --weights-tag xd whisper-base-cpu-fp32 \
#       ~/.cache/xllama-asr/whisper-base-cpu-fp32 build/catalogue-assets
#   gh release upload models-v1 build/catalogue-assets/<new asset names>
set -euo pipefail

TAG=""
if [[ "${1:-}" == "--weights-tag" ]]; then
	TAG="${2:?--weights-tag needs a value}"
	shift 2
fi
NAME="${1:?catalogue name (e.g. smollm2-360m-cpu-int4)}"
SRC="${2:?model directory with genai_config.json and .onnx graphs}"
OUT="${3:-build/catalogue-assets}"

if [[ ! -f "$SRC/genai_config.json" ]]; then
	echo "error: $SRC/genai_config.json missing" >&2
	exit 1
fi
shopt -s nullglob
graphs=("$SRC"/*.onnx)
leftover=("$SRC"/*.data)
if ((${#graphs[@]} == 0)); then
	echo "error: no .onnx graph in $SRC" >&2
	exit 1
fi
if grep -q '"dml"' "$SRC/genai_config.json"; then
	if ((${#leftover[@]} > 0)); then
		echo "error: DML route with external data in $SRC (${leftover[*]##*/}); run scripts/merge_onnx_external_data.py first" >&2
		exit 1
	fi
else
	for g in "${graphs[@]}"; do
		if [[ ! -f "$g.data" ]]; then
			echo "error: CPU route needs ${g##*/}.data in $SRC; run scripts/split_onnx_external_data.py first" >&2
			exit 1
		fi
	done
	for d in "${leftover[@]}"; do
		if [[ ! -f "${d%.data}" ]]; then
			echo "error: ${d##*/} has no graph in $SRC" >&2
			exit 1
		fi
	done
fi

mkdir -p "$OUT"
for path in "$SRC"/*; do
	[[ -f "$path" ]] || continue
	f="${path##*/}"
	asset="${NAME}_${f}"
	if [[ -n "$TAG" && ("$f" == *.onnx || "$f" == *.onnx.data) ]]; then
		asset="${NAME}_${TAG}_${f}"
	fi
	cp -f "$path" "$OUT/$asset"
	printf '  %s  %s bytes  sha256 %s\n' "$asset" "$(stat -c %s "$path")" \
		"$(sha256sum "$path" | cut -d' ' -f1)"
done
echo "Upload only names not yet on models-v1 (never --clobber a released asset)."
