#!/usr/bin/env bash
# provision-models.sh — push catalogue models onto the Xbox LocalState over WDP.
#
# The app normally downloads models on demand from inside the UI. In Dev Mode
# (no text input) the headless validators (validate-console.sh routing/taesd,
# validate-logit-parity.sh) need specific models pre-seeded. This script fetches
# a model's files from the manifest's hf_base_url and uploads them to
# LocalState\models\<name>\..., reusing deploy.sh's WDP upload-file (which auto-
# creates the subdir hierarchy and verifies each POST).
#
# The catalogue pin is the source of truth, as it is for the app
# (first_unsatisfied_pin, include/xllama/model_file_plan.h): a file is the
# model's only when its size is the entry's approx_bytes (when non-zero) and its
# sha256 is the entry's sha256 (when pinned). So:
#   - a download that does not match its pin is refused, never uploaded;
#   - a file already on the console is skipped only when its size matches the
#     pin, else it is uploaded again (a truncated or stale copy);
#   - after the upload every file is probed again on the console;
#   - .complete is written last, only when every file of the entry is on the
#     console and matches its pin (a skipped file is fetched back and hashed
#     once, unless the marker is already there) and no other model file sits in
#     the directory. The app writes the same marker after its own download.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/provision-models.sh <model-name> [<model-name> ...]
#   ./scripts/provision-models.sh --list          # print catalogue names
#   ./scripts/provision-models.sh --all-test       # the full live-test set
#
# Idempotent: a model whose files already match their pins on the device is
# skipped (pass --force to upload every file again). Downloads are cached under
# a temp dir for the run.
#
# Requires: gh not needed; curl, python3, and the Device Portal env
# (XBOX_IP/USER/PASS). Files come from the bundled manifest uwp/models/manifest.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
MANIFEST="${MANIFEST:-${REPO_ROOT}/uwp/models/manifest.json}"

# Models the full-functionality live test needs pre-seeded: chat GGUF, the CPU
# text model, the parity-validated DML text asset (routing re-enabled for the
# rmsfix -v2 graph, dml_text_model_ok in routing_policy.h) and diffusion.
# qwen25-coder-0.5b and lfm25-8b-a1b are here because validate-console.sh
# names them directly (coderpaste needs the coding n_ctx 4096 regime; thinkcut/
# thinkdone need a reasoning model). The runbook tells operators to seed with
# --all-test and then run the suite, so anything the suite hard-requires belongs
# in this list — a gate that fails on a missing model reads like a product bug.
ALL_TEST=(lfm25-350m smollm2-360m-cpu-int4 smollm2-360m-dml-fp16-v2 sd-turbo-fp16 qwen25-coder-0.5b lfm25-8b-a1b)

FORCE=false

# --- Transport (the test harness replaces these four) ------------------------

# WDP listing of LocalState\<subdir> as JSON on stdout.
dev_list() {
	local path="%5CLocalState%5C${1//\\/%5C}"
	curl "${CURL_AUTH[@]}" \
		"${BASE_URL}/api/filesystem/apps/files?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path}" 2>/dev/null
}

# Upload $1 to LocalState\<$2> under its own basename.
dev_upload() {
	"${DEPLOY}" upload-file "$1" "$PFN" "$2" >/dev/null
}

# Fetch LocalState\<$3>\<$1> to $2.
dev_fetch() {
	"${DEPLOY}" fetch-file "$PFN" "$1" "$2" "$3" >/dev/null 2>&1
}

# Download URL $1 to $2.
http_get() {
	curl -fL --retry 3 --retry-delay 2 -o "$2" "$1"
}

# --- Catalogue and pins -------------------------------------------------------

# Emit "BASE<TAB>hf_base_url" then one "filename<TAB>remote<TAB>bytes<TAB>sha256"
# line per file (bytes 0 and sha256 "-" when the entry pins none). Exits 3 if
# the model is USB-only / unknown.
model_files() {
	python3 -c '
import json, sys
name = sys.argv[2]
m = json.load(open(sys.argv[1]))
e = next((x for x in m["models"] if x.get("name") == name), None)
if e is None:
    print("ERR: unknown model", file=sys.stderr); sys.exit(3)
base = e.get("hf_base_url")
if not base:
    print("ERR: USB-only (no hf_base_url)", file=sys.stderr); sys.exit(3)
print("BASE\t" + base)
for f in e["files"]:
    fn = f["filename"]
    print("\t".join([fn, f.get("remote", fn), str(int(f.get("approx_bytes") or 0)),
                     (f.get("sha256") or "-").lower()]))
' "$MANIFEST" "$1"
}

# Size in bytes of LocalState\<$1>\<$2> on the device; empty when absent.
remote_size() {
	dev_list "$1" | python3 -c "import sys,json
try: d=json.load(sys.stdin)
except Exception: sys.exit(0)
for i in d.get('Items',[]):
    if i.get('Name')==sys.argv[1]:
        print(int(i.get('FileSize') or i.get('Size') or 0)); break" "$2"
}

# Does a size match a pin? A pin of 0 bytes pins no size: any non-empty file.
size_matches() { # $1 have, $2 pinned
	[[ -n "$1" && "$1" != 0 ]] && { [[ "$2" == 0 ]] || [[ "$1" == "$2" ]]; }
}

# Does a local file match its pin (size, and sha256 when pinned)? Prints why not.
local_matches_pin() { # $1 file, $2 bytes, $3 sha256 or -
	local have
	have=$(stat -c %s "$1" 2>/dev/null || echo 0)
	if ! size_matches "$have" "$2"; then
		echo "size ${have}, the catalogue pins ${2}"
		return 1
	fi
	if [[ "$3" != "-" ]]; then
		local got
		got=$(sha256sum "$1" | cut -d' ' -f1)
		if [[ "$got" != "$3" ]]; then
			echo "sha256 ${got}, the catalogue pins ${3}"
			return 1
		fi
	fi
}

# LocalState-relative directory of an entry file ("unet/model.onnx" → models\<m>\unet).
remote_dir_of() { # $1 model, $2 filename
	if [[ "$2" == */* ]]; then
		local sub="${2%/*}"
		printf '%s\n' "models\\${1}\\${sub//\//\\}"
	else
		printf '%s\n' "models\\${1}"
	fi
}

# GGUF files in models\<model>\ that the entry does not name (a quant the
# catalogue moved away from): the loader would see more than one model.
stray_gguf() { # $1 model, $2 lines
	dev_list "models\\${1}" | python3 -c '
import json, sys
names = {l.split("\t")[0].lower() for l in sys.argv[1].splitlines() if l and not l.startswith("BASE\t")}
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for i in d.get("Items", []):
    n = i.get("Name", "")
    if n.lower().endswith(".gguf") and n.lower() not in names and n.lower() != "adapter.gguf":
        print(n)' "$2"
}

# --- One model ------------------------------------------------------------------

provision_one() {
	local model="$1"
	echo ""
	echo "=== provisioning: $model ==="
	local lines base
	if ! lines=$(model_files "$model"); then
		echo "  SKIP: $model not auto-provisionable (see stderr above)"
		return 1
	fi
	base=$(printf '%s\n' "$lines" | sed -n 's/^BASE\t//p')

	local rc=0 skipped=()
	local filename remote bytes sha base_name remote_dir have why
	while IFS=$'\t' read -r filename remote bytes sha; do
		[[ "$filename" == "BASE" || -z "$filename" ]] && continue
		base_name="${filename##*/}"
		remote_dir=$(remote_dir_of "$model" "$filename")

		# Skip a file that is already there with its pinned size, unless --force.
		# A size that differs is a truncated or stale copy: upload it again.
		have=$(remote_size "$remote_dir" "$base_name")
		if [[ "$FORCE" == false && -n "$have" ]]; then
			if size_matches "$have" "$bytes"; then
				echo "  [skip] $filename (on device, size matches the pin)"
				skipped+=("$filename")
				continue
			fi
			echo "  [stale] $filename on device is ${have} bytes, the catalogue pins ${bytes}: uploading again"
		fi

		# Unique per-asset temp dir keeping the correct basename (deploy.sh
		# upload-file derives the device filename from it). Multiple files share
		# the basename "model.onnx" (text_encoder/unet/vae_decoder), so a flat
		# temp name would collide; a fresh download each time (no -C - resume)
		# avoids reusing a stale partial from a different asset.
		local url="${base}/${remote}"
		local tmp_dir="${WORK_DIR}/${remote//\//_}.d"
		mkdir -p "$tmp_dir"
		local tmp="${tmp_dir}/${base_name}"
		rm -f "$tmp"
		echo "  [get ] $remote"
		if ! http_get "$url" "$tmp"; then
			echo "  ERROR: download failed: $url" >&2
			rm -f "$tmp"
			rc=1
			continue
		fi
		if ! why=$(local_matches_pin "$tmp" "$bytes" "$sha"); then
			echo "  ERROR: download of $filename does not match its pin: ${why}; not uploaded" >&2
			rm -f "$tmp"
			rc=1
			continue
		fi
		echo "  [put ] $filename -> LocalState\\${remote_dir}"
		if ! dev_upload "$tmp" "$remote_dir"; then
			echo "  ERROR: upload failed: $filename" >&2
			rc=1
		fi
		rm -f "$tmp"
	done <<<"$lines"

	# Re-probe every file on the device instead of trusting the upload's exit
	# status. A POST can report success and the file still not be there: doing
	# this right after install-latest-build.sh lands in a container the OS then
	# resets (the transient double-registration), and two models that reported
	# "provisioned" were gone minutes later — the routing gate then failed for a
	# reason that had nothing to do with the code under test. The size must be
	# the pin's, so a short write is caught too.
	if [[ $rc -eq 0 ]]; then
		local missing=0
		while IFS=$'\t' read -r filename _ bytes _; do
			[[ "$filename" == "BASE" || -z "$filename" ]] && continue
			have=$(remote_size "$(remote_dir_of "$model" "$filename")" "${filename##*/}")
			if ! size_matches "$have" "$bytes"; then
				echo "  ERROR: on the device after upload: ${filename} is ${have:-absent}, the catalogue pins ${bytes} bytes" >&2
				missing=1
			fi
		done <<<"$lines"
		if ((missing)); then
			echo "  FAIL: $model uploaded but not present as pinned — retry (the app container may" \
				"have been reset; wait for the MSIX registration to settle)" >&2
			rc=1
		fi
	fi

	if [[ $rc -eq 0 ]]; then
		mark_complete "$model" "$lines" "${skipped[@]}" || rc=1
	fi
	if [[ $rc -eq 0 ]]; then
		echo "  OK: $model provisioned (every file matches its catalogue pin on device)"
	else
		echo "  PARTIAL/FAIL: $model (see errors above)"
	fi
	return $rc
}

# Write models\<model>\.complete once every file matches its pin. Files this
# run uploaded were checked whole before the upload and by size after it; a
# file it skipped was checked by size only, so it is fetched back and hashed
# when its pin has a sha256 (not when the marker is already there). Another
# GGUF in the directory blocks the marker: the loader would see two models.
mark_complete() { # $1 model, $2 lines, $3... files skipped this run
	local model="$1" lines="$2"
	shift 2
	local strays
	strays=$(stray_gguf "$model" "$lines")
	if [[ -n "$strays" ]]; then
		printf '%s\n' "  ERROR: models\\${model} also holds $(echo "$strays" | tr '\n' ' ')which the catalogue entry does not name; remove it (./scripts/deploy.sh delete-file <pfn> <file> 'models\\${model}'); .complete not written" >&2
		return 1
	fi
	if [[ -n "$(remote_size "models\\${model}" ".complete")" ]]; then
		echo "  [mark] .complete already there"
		return 0
	fi
	local filename bytes sha skip back why
	for skip in "$@"; do
		while IFS=$'\t' read -r filename _ bytes sha; do
			[[ "$filename" == "$skip" && "$sha" != "-" ]] || continue
			back="${WORK_DIR}/verify-${filename//\//_}"
			echo "  [hash] $filename (fetched back from the device)"
			if ! dev_fetch "${filename##*/}" "$back" "$(remote_dir_of "$model" "$filename")" ||
				! why=$(local_matches_pin "$back" "$bytes" "$sha"); then
				echo "  ERROR: $filename on the device does not match its pin: ${why:-could not fetch it};" \
					"run again with --force; .complete not written" >&2
				rm -f "$back"
				return 1
			fi
			rm -f "$back"
		done <<<"$lines"
	done
	printf 'ok' >"${WORK_DIR}/.complete"
	if ! dev_upload "${WORK_DIR}/.complete" "models\\${model}"; then
		printf '%s\n' "  ERROR: could not write models\\${model}\\.complete" >&2
		return 1
	fi
	echo "  [mark] .complete written: every file matches its catalogue pin"
}

main() {
	local MODELS=()
	for arg in "$@"; do
		case "$arg" in
		--list)
			python3 -c 'import json,sys
m=json.load(open(sys.argv[1]))
for e in m["models"]:
    if "name" not in e: continue
    src = "auto" if e.get("hf_base_url") else "USB-only"
    print("  %-24s %-10s %-8s %s" % (e["name"], e.get("kind","ort-genai"), src, e.get("display","")))' "$MANIFEST"
			exit 0
			;;
		--all-test) MODELS+=("${ALL_TEST[@]}") ;;
		--force) FORCE=true ;;
		-*)
			echo "unknown flag: $arg" >&2
			exit 2
			;;
		*) MODELS+=("$arg") ;;
		esac
	done

	[[ ${#MODELS[@]} -eq 0 ]] && {
		echo "no models given (see --list / --all-test)" >&2
		exit 2
	}

	: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
	: "${XBOX_USER:?XBOX_USER not set}"
	: "${XBOX_PASS:?XBOX_PASS not set}"
	[[ -f "$MANIFEST" ]] || {
		echo "manifest not found: $MANIFEST" >&2
		exit 2
	}

	PFN=$("${DEPLOY}" pfn 2>/dev/null)
	[[ -z "$PFN" ]] && {
		echo "xllama not installed — deploy it first" >&2
		exit 2
	}
	echo "==> device PFN: $PFN"

	# shellcheck disable=SC1091
	source "${SCRIPT_DIR}/wdp-curl-auth.sh"
	BASE_URL="$(wdp_base_url)"
	wdp_setup_curl_auth -m 20

	# Disk-backed work dir: model files are up to ~1.7 GB, so the default /tmp
	# (often tmpfs / RAM-backed) fills up mid-download (curl error 23). Override with
	# PROVISION_WORK_DIR; default to a cache under $HOME (real disk).
	local work_root="${PROVISION_WORK_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/xllama-provision}"
	mkdir -p "$work_root"
	WORK_DIR="$(mktemp -d "${work_root}/run.XXXXXX")"
	trap 'rm -rf "$WORK_DIR"; wdp_curl_auth_cleanup' EXIT

	local overall=0 m
	for m in "${MODELS[@]}"; do
		provision_one "$m" || overall=1
	done

	echo ""
	[[ $overall -eq 0 ]] && echo "provision: ALL OK" || echo "provision: some models failed"
	exit $overall
}

# Sourced by tests/test_provision_models.py for its functions; run, it provisions.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
	main "$@"
fi
