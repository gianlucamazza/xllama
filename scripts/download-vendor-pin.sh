#!/usr/bin/env bash
# Download one patched runtime DLL from the pinned vendor release and check
# it against its SHA256SUMS pin. The shipping build (build-uwp-package action)
# and the GenAI rebuild lane (build-uwp-patched.yml) both use it, so a lane
# package carries the same pinned DLLs as shipping except the one under test.
#
#   download-vendor-pin.sh <dll name> <destination dir> <SHA256SUMS file>
#
# Needs gh with GH_TOKEN. The anonymous release redirect repeatedly returned
# HTTP 504, so the authenticated release-asset API is used; the hash stays
# mandatory.
set -euo pipefail

# The release that holds the pinned DLLs: the one home of the tag. A new pin
# set is a new vendor-dlls-vN release; a released asset is never replaced.
VENDOR_RELEASE=vendor-dlls-v2

if [ "$#" -ne 3 ]; then
  echo "usage: $0 <dll name> <destination dir> <SHA256SUMS file>" >&2
  exit 2
fi
name="$1" dest_dir="$2" sums="$3"

expected=$(awk -v n="$name" '/^[[:xdigit:]]{64}[[:space:]]+/ && $2==n {print $1; exit}' "$sums")
if [ -z "$expected" ]; then
  echo "No hash line for $name in $sums" >&2
  exit 1
fi

mkdir -p "$dest_dir"
downloaded=0
for attempt in 1 2 3; do
  if gh release download "$VENDOR_RELEASE" --repo gianlucamazza/xllama \
    --pattern "$name" --dir "$dest_dir" --clobber; then
    downloaded=1
    break
  fi
  echo "Asset download attempt $attempt failed for $name"
done
if [ "$downloaded" != 1 ]; then
  echo "Could not download pinned $name" >&2
  exit 1
fi

out="$dest_dir/$name"
actual=$(sha256sum "$out" | awk '{print $1}')
if [ "$expected" != "$actual" ]; then
  echo "SHA256 mismatch for $name" >&2
  echo "  expected: $expected" >&2
  echo "  actual:   $actual" >&2
  exit 1
fi
echo "Pinned $name OK ($actual)"
ls -la "$out"
