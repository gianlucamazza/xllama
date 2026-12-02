#!/usr/bin/env bash
# package-catalogue-ort-model.sh — stage flat models-v1 assets from an ORT GenAI dir
#
# Stages every file of a GenAI export as <catalogue-name>_<file>: a
# decoder-only LLM (genai_config.json, tokenizer files, model.onnx) or an
# encoder-decoder such as Whisper (encoder.onnx, decoder.onnx,
# audio_processor_config.json). Prints each asset's size and sha256 for the
# manifest entry's files[].
#
# The weight layout is pinned per entry by uwp/models/manifest.json
# (docs/uwp-constraints.md §8, #893):
#   - an entry whose files[] lists <graph>.onnx.data ships external data
#     (scripts/split_onnx_external_data.py). ORT maps that file, so sparsely
#     read weights such as the token embedding are not all resident. Only an
#     entry that passed its Series S measurement gets this layout.
#   - every other entry, and a name not yet in the manifest, is merged into
#     self-contained graphs (scripts/merge_onnx_external_data.py).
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
#   ./scripts/split_onnx_external_data.py ~/.cache/xllama-hf/smollm2-360m-cpu-int4
#   ./scripts/package-catalogue-ort-model.sh --weights-tag xd smollm2-360m-cpu-int4 \
#       ~/.cache/xllama-hf/smollm2-360m-cpu-int4 build/catalogue-assets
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
MANIFEST="$(cd "$(dirname "$0")/.." && pwd)/uwp/models/manifest.json"
external=$(python3 -I -c 'import json, sys
entry = next((e for e in json.load(open(sys.argv[1]))["models"] if e["name"] == sys.argv[2]), None)
print(int(bool(entry) and any(f["filename"].endswith(".onnx.data") for f in entry["files"])))' \
	"$MANIFEST" "$NAME")
if ((external == 0)); then
	if ((${#leftover[@]} > 0)); then
		echo "error: $NAME is a merged entry but $SRC has external data (${leftover[*]##*/}); run scripts/merge_onnx_external_data.py first" >&2
		exit 1
	fi
else
	for g in "${graphs[@]}"; do
		if [[ ! -f "$g.data" ]]; then
			echo "error: $NAME ships external data; ${g##*/}.data missing in $SRC; run scripts/split_onnx_external_data.py first" >&2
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
