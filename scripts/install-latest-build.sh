#!/usr/bin/env bash
# install-latest-build.sh — download latest CI artifact and install on Xbox
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/install-latest-build.sh [branch] [--bench] [--provision] [--store]
#
# Defaults to the current git branch if no branch argument is given.
# Requires: gh CLI (authenticated), jq, curl.
#
# By default the app launches into the normal UI. Pass --bench to also upload
# bench.flag so the next launch runs headless bench mode (delete
# LocalState\bench.flag via WDP before UI or validate-console.sh otherwise).
# MSIX uninstall wipes LocalState — re-provision models after a fresh install.
# --provision does it for the console-gate model set, after the registration has
# settled (provisioning too early lands in a container the OS then resets).
#
# --store downloads the Store SKU artifact (xllama-appx-store) from a
# workflow_dispatch run that set store_sku=true. That SKU has no headless
# flags — --bench and --provision are rejected. Its package identity is the
# Store one, injected at build time, so it installs beside the Developer Mode
# app: only an earlier install of the same Store family is removed, and the
# Developer Mode package and its LocalState are left alone. The CI artifact is
# unsigned; the script signs it with a throwaway certificate whose subject is
# the package Publisher (osslsigncode, docs/store-edition.md), trusts that
# certificate on the console and deletes the key. Later deploy.sh calls reach
# the Store package with XLLAMA_APP_ID=<identity name>, which this prints.
# No local Windows VM: packages come from GitHub Actions windows-2022 only.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

UPLOAD_BENCH=false
PROVISION=false
STORE_SKU=false
BRANCH=""
for arg in "$@"; do
	case "$arg" in
	--bench) UPLOAD_BENCH=true ;;
	--provision) PROVISION=true ;;
	--store) STORE_SKU=true ;;
	*) [[ -z "$BRANCH" ]] && BRANCH="$arg" ;;
	esac
done
# The model set the console gates need (validate-console.sh). Kept here because an
# MSIX uninstall wipes LocalState, so every install invalidates it — three gate
# runs were spent rediscovering that before this flag existed.
# sd-turbo-fp16 belongs here and was missing until 2026-07-30: the list claimed
# to be what the gates need, `all` ran nine gates, and taesd failed on
# "sd-turbo-fp16 incomplete" — a fourth run spent on exactly what this list
# exists to prevent. If a gate seeds a model, it is named here.
GATE_MODELS=(smollm2-360m-cpu-int4 smollm2-360m-dml-fp16-v2 lfm25-350m
	qwen25-coder-0.5b lfm25-8b-a1b sd-turbo-fp16)
BRANCH="${BRANCH:-$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)}"
ARTIFACT_NAME="xllama-appx"
if [[ "$STORE_SKU" == true ]]; then
	ARTIFACT_NAME="xllama-appx-store"
fi
if [[ "$STORE_SKU" == true && "$PROVISION" == true ]]; then
	echo "ERROR: --provision is not supported with --store (the gate models are" >&2
	echo "Developer Mode catalogue entries; the Store app downloads its own)." >&2
	exit 1
fi
if [[ "$STORE_SKU" == true ]] && ! command -v osslsigncode >/dev/null 2>&1; then
	echo "ERROR: --store needs osslsigncode to sign the unsigned Store artifact." >&2
	exit 1
fi
if [[ "$STORE_SKU" == true && "$UPLOAD_BENCH" == true ]]; then
	echo "ERROR: --bench is not supported on the Store SKU (headless flags compiled out)." >&2
	echo "Omit --bench, or install the dev artifact without --store." >&2
	exit 1
fi
WORK_DIR="/tmp/xllama-install-$$"

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"

cleanup() { rm -rf "$WORK_DIR"; }
trap cleanup EXIT
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-curl-auth.sh"
wdp_setup_curl_auth

echo "==> Looking for latest successful build-uwp run on branch: ${BRANCH} (artifact: ${ARTIFACT_NAME})"

RUN_ID=""
if [[ "$STORE_SKU" == true ]]; then
	# Store SKU is only produced by workflow_dispatch -f store_sku=true; walk
	# recent successful runs and pick the first that lists the artifact (API,
	# no download probe).
	while IFS= read -r candidate; do
		[[ -z "$candidate" || "$candidate" == "null" ]] && continue
		if gh api "repos/gianlucamazza/xllama/actions/runs/${candidate}/artifacts" \
			--jq '.artifacts[].name' 2>/dev/null | grep -qx "$ARTIFACT_NAME"; then
			RUN_ID="$candidate"
			break
		fi
	done < <(gh run list \
		--repo gianlucamazza/xllama \
		--branch "$BRANCH" \
		--workflow build-uwp \
		--status success \
		--limit 20 \
		--json databaseId \
		--jq '.[].databaseId' 2>/dev/null || true)
else
	RUN_ID=$(gh run list \
		--repo gianlucamazza/xllama \
		--branch "$BRANCH" \
		--workflow build-uwp \
		--status success \
		--limit 1 \
		--json databaseId \
		--jq '.[0].databaseId' 2>/dev/null || echo "")
fi

if [[ -z "$RUN_ID" || "$RUN_ID" == "null" ]]; then
	echo "No successful build-uwp run with artifact '${ARTIFACT_NAME}' on branch '${BRANCH}'." >&2
	if [[ "$STORE_SKU" == true ]]; then
		echo "Trigger a Store SKU build (no Windows VM):" >&2
		echo "  gh workflow run build-uwp.yml -f store_sku=true --ref ${BRANCH}" >&2
	fi
	echo "Check: gh run list --branch $BRANCH --workflow build-uwp" >&2
	exit 1
fi

echo "==> Run ID: ${RUN_ID}"

mkdir -p "$WORK_DIR"
echo "==> Downloading artifact '${ARTIFACT_NAME}' ..."
gh run download "$RUN_ID" \
	--repo gianlucamazza/xllama \
	--name "$ARTIFACT_NAME" \
	--dir "$WORK_DIR"

MSIX=$(find "$WORK_DIR" -name "*.msix" | sort | head -1)
if [[ -z "$MSIX" ]]; then
	echo "No .msix found in downloaded artifact." >&2
	ls -la "$WORK_DIR" >&2
	exit 1
fi

echo "==> Found MSIX: $MSIX"

# The families this install replaces: the Developer Mode app (and its legacy
# name), or, with --store, only the Store identity named in the package.
FAMILIES="GianlucaMazza.xllama VenereLabs.xllama"
if [[ "$STORE_SKU" == true ]]; then
	FAMILIES=$(python3 -I - "$MSIX" <<'EOF'
import re, sys, zipfile
manifest = zipfile.ZipFile(sys.argv[1]).read("AppxManifest.xml").decode("utf-8")
identity = re.search(r"<Identity\b[^>]*>", manifest).group(0)
print(re.search(r'Name="([^"]+)"', identity).group(1))
EOF
	)
	if [[ -z "$FAMILIES" || "$FAMILIES" == GianlucaMazza.xllama || "$FAMILIES" == VenereLabs.xllama ]]; then
		echo "ERROR: the Store artifact does not carry the Store identity; refusing" >&2
		echo "to replace the Developer Mode install." >&2
		exit 1
	fi
	echo "==> Store identity: ${FAMILIES} (the Developer Mode app is not touched)"
	echo "==> Signing the unsigned Store artifact with a throwaway certificate ..."
	CERT_DIR="${WORK_DIR}/cert"
	mkdir -p "$CERT_DIR"
	chmod 700 "$CERT_DIR"
	SUBJECT=$(python3 -I - "$MSIX" <<'EOF'
import re, sys, zipfile
manifest = zipfile.ZipFile(sys.argv[1]).read("AppxManifest.xml").decode("utf-8")
identity = re.search(r"<Identity\b[^>]*>", manifest).group(0)
publisher = re.search(r'Publisher="([^"]+)"', identity).group(1)
parts = [p.strip() for p in re.split(r',(?=(?:[^"]*"[^"]*")*[^"]*$)', publisher)]
print("/" + "/".join(p.replace("/", "\\/") for p in reversed(parts)))
EOF
	)
	openssl req -x509 -newkey rsa:3072 -sha256 -days 7 -nodes -subj "$SUBJECT" \
		-keyout "${CERT_DIR}/key.pem" -out "${CERT_DIR}/cert.pem" \
		-addext "basicConstraints=critical,CA:FALSE" \
		-addext "keyUsage=critical,digitalSignature" \
		-addext "extendedKeyUsage=codeSigning" 2>/dev/null
	openssl x509 -in "${CERT_DIR}/cert.pem" -outform der -out "${CERT_DIR}/xllama-store-test.cer"
	SIGNED_DIR="${WORK_DIR}/signed"
	mkdir -p "${SIGNED_DIR}/Dependencies"
	osslsigncode sign -certs "${CERT_DIR}/cert.pem" -key "${CERT_DIR}/key.pem" -h sha256 \
		-in "$MSIX" -out "${SIGNED_DIR}/$(basename "$MSIX")" >/dev/null
	rm -f "${CERT_DIR}/key.pem"
	if [[ -d "$(dirname "$MSIX")/Dependencies/x64" ]]; then
		cp -r "$(dirname "$MSIX")/Dependencies/x64" "${SIGNED_DIR}/Dependencies/"
	fi
	MSIX="${SIGNED_DIR}/$(basename "$MSIX")"
	"${SCRIPT_DIR}/deploy.sh" install-cert "${CERT_DIR}/xllama-store-test.cer"
	export XLLAMA_APP_ID="$FAMILIES"
fi

# Uninstall current version first to avoid MSIX update requiring space for both old+new.
echo "==> Uninstalling current version (if any) ..."
CSRF=$(curl "${CURL_AUTH[@]}" "$(wdp_base_url)/" \
	-o /dev/null -D - 2>/dev/null |
	sed -n 's/.*[Cc][Ss][Rr][Ff]-[Tt]oken=\([^;[:space:]]*\).*/\1/p' | tr -d '\r' | head -1)
CURRENT_PFN=$(curl "${CURL_AUTH[@]}" \
	"$(wdp_base_url)/api/app/packagemanager/packages" |
	FAMILIES="$FAMILIES" python3 -c 'import json,sys,os; fams=os.environ["FAMILIES"].split(); d=json.load(sys.stdin); [print(p["PackageFullName"]) for p in d.get("InstalledPackages",[]) if any(p.get("PackageRelativeId","").startswith(f+"_") for f in fams)]' 2>/dev/null || true)
if [[ -n "$CURRENT_PFN" ]]; then
	# May list several packages during the VenereLabs -> GianlucaMazza identity
	# migration (old and new family can be registered side by side).
	while IFS= read -r pfn; do
		[[ -z "$pfn" ]] && continue
		# --fail: WDP reports uninstall errors via HTTP status; without it a
		# failed DELETE would print "Uninstalled" and leave the old identity
		# registered while the install continues.
		if ! curl "${CURL_AUTH[@]}" --fail \
			-H "X-CSRF-Token:${CSRF}" -X DELETE \
			"$(wdp_base_url)/api/app/packagemanager/package?package=${pfn}" >/dev/null; then
			echo "ERROR: failed to uninstall ${pfn}; aborting before install" >&2
			exit 1
		fi
		echo "  Uninstalled $pfn"
	done <<<"$CURRENT_PFN"
	sleep 2
else
	echo "  (not installed)"
fi

echo "==> Installing on Xbox at ${XBOX_IP} ..."
"${SCRIPT_DIR}/deploy.sh" "$MSIX"

NEW_PFN=$("${SCRIPT_DIR}/deploy.sh" pfn 2>/dev/null || echo "")

# Upload bench.flag only when --bench is passed, so a normal install launches
# straight into the UI (no leftover headless-bench state to clean up).
# LocalState may not be accessible via WDP right after a fresh install (before first app run).
# Strategy: try once; if it fails, start the app briefly to init LocalState, stop it, retry.
if [[ "$UPLOAD_BENCH" == true && -n "$NEW_PFN" ]]; then
	echo ""
	echo "==> Uploading bench.flag (--bench) ..."
	touch /tmp/bench.flag
	if ! "${SCRIPT_DIR}/deploy.sh" upload-file /tmp/bench.flag "$NEW_PFN" "" 2>/dev/null; then
		echo "  (first upload failed — starting app briefly to init LocalState...)"
		"${SCRIPT_DIR}/deploy.sh" start-app "$NEW_PFN" || true
		sleep 5
		"${SCRIPT_DIR}/deploy.sh" stop-app "$NEW_PFN" || true
		sleep 2
		echo "  Retrying bench.flag upload ..."
		"${SCRIPT_DIR}/deploy.sh" upload-file /tmp/bench.flag "$NEW_PFN" "" ||
			echo "  WARNING: bench.flag upload failed; upload manually with: deploy.sh upload-file /tmp/bench.flag $NEW_PFN ''"
	fi
fi

echo ""
echo "==> Starting app ..."
sleep 2
"${SCRIPT_DIR}/deploy.sh" start-app || true

if [[ "$PROVISION" == true ]]; then
	# Wait for the registration to settle first: files written into a container the
	# OS is still swapping are silently lost (provision-models.sh verifies, so this
	# shows up as a FAIL rather than a mystery, but the wait avoids the round trip).
	echo ""
	echo "==> Waiting 60s for the MSIX registration to settle before provisioning ..."
	sleep 60
	echo "==> Provisioning the console-gate model set ..."
	"${SCRIPT_DIR}/provision-models.sh" --force "${GATE_MODELS[@]}"
elif [[ "$STORE_SKU" == true ]]; then
	echo ""
	echo "==> Store package installed beside the Developer Mode app. Reach it with:"
	echo "      XLLAMA_APP_ID=${XLLAMA_APP_ID} ./scripts/deploy.sh <command>"
	echo "    A fresh install takes the App designation; check App type in Dev Home (tile, View details)."
else
	echo ""
	echo "==> LocalState was wiped by the uninstall. The console gates need:"
	echo "      ./scripts/provision-models.sh --force ${GATE_MODELS[*]}"
	echo "    (or re-run this script with --provision)"
fi

echo ""
echo "==> Tailing log (Ctrl-C to stop) ..."
"${SCRIPT_DIR}/deploy.sh" get-log
