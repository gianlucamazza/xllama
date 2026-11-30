#!/usr/bin/env bash
# package-catalogue-ort-model.sh — stage flat models-v1 assets from a merged ORT GenAI dir
#
# Stages every file of a GenAI export as <catalogue-name>_<file>: a
# decoder-only LLM (genai_config.json, tokenizer files, model.onnx) or an
# encoder-decoder such as Whisper (encoder.onnx, decoder.onnx,
# audio_processor_config.json). External data must be merged first
# (scripts/merge_onnx_external_data.py, docs/uwp-constraints.md §8): a
# leftover *.onnx.data is refused. Prints each asset's size and sha256 for the
# manifest entry's files[].
#
# Usage:
#   ./scripts/package-catalogue-ort-model.sh <catalogue-name> <model-dir> [out-dir]
#
# Example:
#   ./scripts/merge_onnx_external_data.py ~/.cache/xllama-hf-fix/smollm2-360m-dml-fp16
#   ./scripts/package-catalogue-ort-model.sh smollm2-360m-dml-fp16-v2 \
#       ~/.cache/xllama-hf-fix/smollm2-360m-dml-fp16-v2 build/catalogue-assets
#   gh release upload models-v1 build/catalogue-assets/smollm2-360m-dml-fp16-v2_* --clobber
set -euo pipefail

NAME="${1:?catalogue name (e.g. smollm2-360m-dml-fp16-v2)}"
SRC="${2:?model directory with genai_config.json and merged .onnx graphs}"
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
if ((${#leftover[@]} > 0)); then
	echo "error: external data in $SRC (${leftover[*]##*/}); run scripts/merge_onnx_external_data.py first" >&2
	exit 1
fi

mkdir -p "$OUT"
for path in "$SRC"/*; do
	[[ -f "$path" ]] || continue
	f="${path##*/}"
	cp -f "$path" "$OUT/${NAME}_${f}"
	printf '  %s  %s bytes  sha256 %s\n' "${NAME}_${f}" "$(stat -c %s "$path")" \
		"$(sha256sum "$path" | cut -d' ' -f1)"
done
echo "Upload: gh release upload models-v1 $OUT/${NAME}_* --clobber"
