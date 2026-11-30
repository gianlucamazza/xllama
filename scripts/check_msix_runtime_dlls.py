#!/usr/bin/env python3
"""Check the ORT runtime DLLs inside a built MSIX (#885).

The build-uwp-patched lane must package what ships except the GenAI DLL under
test: onnxruntime.dll equal to the vendor-dlls-v1 pin in
vendor/onnxruntime-patched/SHA256SUMS, and onnxruntime-genai.dll equal to the
DLL the lane rebuilt.

  check_msix_runtime_dlls.py <package.msix> --genai <rebuilt onnxruntime-genai.dll> [--root .]
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from msix_sbom import sha256_file, sha256_stream, vendor_pin


def packaged_sha256(archive, filename):
    entries = [name for name in archive.namelist() if name == filename]
    if len(entries) != 1:
        raise ValueError(f"expected one {filename} at the package root, found {len(entries)}")
    with archive.open(entries[0]) as stream:
        return sha256_stream(stream)


def check(msix, genai, root):
    with zipfile.ZipFile(msix) as archive:
        ort = packaged_sha256(archive, "onnxruntime.dll")
        packaged_genai = packaged_sha256(archive, "onnxruntime-genai.dll")
    relative, pinned, _ = vendor_pin(root, "onnxruntime.dll")
    errors = []
    if ort != pinned:
        errors.append(f"onnxruntime.dll {ort} is not the shipping pin {pinned} ({relative})")
    rebuilt = sha256_file(genai)
    if packaged_genai != rebuilt:
        errors.append(f"onnxruntime-genai.dll {packaged_genai} is not the rebuilt DLL {rebuilt}")
    return errors, ort, packaged_genai


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("msix", type=Path)
    parser.add_argument("--genai", type=Path, required=True, help="rebuilt onnxruntime-genai.dll")
    parser.add_argument("--root", type=Path, default=Path("."), help="repository root")
    args = parser.parse_args(argv)
    try:
        errors, ort, genai = check(args.msix, args.genai, args.root)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        return 1
    print(f"onnxruntime.dll {ort} = shipping pin")
    print(f"onnxruntime-genai.dll {genai} = rebuilt DLL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
