#!/usr/bin/env python3
"""Fetch the Linux CPU ONNX Runtime GenAI SDK for the unified host build.

The versions come from uwp/packages.config, so the host build links the same
ONNX Runtime and ORT GenAI releases as the console package (upstream CPU
builds; DirectML stays UWP-only). Every download is checked against a pinned
SHA-256 before it is unpacked. A version bump in packages.config fails here
until its hashes are pinned below.

    scripts/fetch-ort-genai.py build/ort-genai
    scripts/fetch-ort-genai.py build/ort-genai --model build/ort-model

The prefix gets include/ort_genai_c.h and lib/libonnxruntime-genai.so with
libonnxruntime.so beside it (ORT GenAI loads it from its own directory). With
--model, the catalogue's smollm2-360m-cpu-int4 files are fetched from
uwp/models/manifest.json and checked against its hashes, for
XLLAMA_TEST_ORT_MODEL. --model-entry-sha256 prints a hash of that manifest
entry, which CI uses in the cache key of the fetched model.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
NUGET = "https://api.nuget.org/v3-flatcontainer/{id}/{version}/{id}.{version}.nupkg"

# (package id in packages.config, CPU package on NuGet, files to unpack)
PACKAGES = [
    ("Microsoft.ML.OnnxRuntimeGenAI.DirectML", "microsoft.ml.onnxruntimegenai", {
        "build/native/include/ort_genai_c.h": "include/ort_genai_c.h",
        "build/native/include/ort_genai.h": "include/ort_genai.h",
        "runtimes/linux-x64/native/libonnxruntime-genai.so": "lib/libonnxruntime-genai.so",
    }),
    ("Microsoft.ML.OnnxRuntime.DirectML", "microsoft.ml.onnxruntime", {
        "runtimes/linux-x64/native/libonnxruntime.so": "lib/libonnxruntime.so",
    }),
]

# SHA-256 of each CPU .nupkg, keyed by package and version.
PINNED = {
    ("microsoft.ml.onnxruntimegenai", "0.14.1"):
        "2239d009afa3f2e20ffb9faab1645c06396fff04cf6e3e62dc805989b22a4109",
    ("microsoft.ml.onnxruntime", "1.24.4"):
        "4b978d5065b85e7004b6c6f60ca494bd978fbe6836cbf0a0b52d82b61ab99638",
}

# Catalogue models the linux-ort tests run on: a chat model for session_ort
# (XLLAMA_TEST_ORT_MODEL) and a Whisper export for asr (XLLAMA_TEST_ASR_MODEL).
TEST_MODEL = "smollm2-360m-cpu-int4"
ASR_TEST_MODEL = "whisper-base-cpu-fp32"


def package_versions():
    tree = ET.parse(ROOT / "uwp" / "packages.config")
    return {p.get("id"): p.get("version") for p in tree.iter("package")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, expected):
    with urllib.request.urlopen(url) as response, open(dest, "wb") as out:
        shutil.copyfileobj(response, out)
    actual = sha256(dest)
    if actual != expected:
        dest.unlink()
        raise SystemExit(f"sha256 mismatch for {url}: {actual}, expected {expected}")


def fetch_sdk(prefix):
    versions = package_versions()
    stamp = prefix / "versions.json"
    wanted = {}
    for config_id, nuget_id, _ in PACKAGES:
        if config_id not in versions:
            raise SystemExit(f"{config_id} is not in uwp/packages.config")
        wanted[nuget_id] = versions[config_id]
    if stamp.is_file() and json.loads(stamp.read_text()) == wanted:
        print(f"ORT GenAI SDK already in {prefix}: {wanted}")
        return
    if prefix.exists():
        shutil.rmtree(prefix)
    with tempfile.TemporaryDirectory() as tmp:
        for _, nuget_id, files in PACKAGES:
            version = wanted[nuget_id]
            expected = PINNED.get((nuget_id, version))
            if not expected:
                raise SystemExit(
                    f"no pinned sha256 for {nuget_id} {version}: add it to PINNED in {__file__}")
            nupkg = Path(tmp) / f"{nuget_id}.{version}.nupkg"
            download(NUGET.format(id=nuget_id, version=version), nupkg, expected)
            with zipfile.ZipFile(nupkg) as z:
                for member, target in files.items():
                    out = prefix / target
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            nupkg.unlink()
    stamp.write_text(json.dumps(wanted, sort_keys=True))
    print(f"ORT GenAI SDK in {prefix}: {wanted}")


def model_entry(name):
    manifest = json.loads((ROOT / "uwp" / "models" / "manifest.json").read_text())
    entries = manifest if isinstance(manifest, list) else manifest.get("models", [])
    entry = next((e for e in entries if e.get("name") == name), None)
    if not entry or not entry.get("hf_base_url"):
        raise SystemExit(f"{name} has no downloadable entry in the manifest")
    return entry


def fetch_model(dest, name):
    entry = model_entry(name)
    dest.mkdir(parents=True, exist_ok=True)
    for f in entry["files"]:
        if f.get("role") in ("licence", "notice"):
            continue
        target = dest / f["filename"]
        if target.is_file() and sha256(target) == f["sha256"]:
            continue
        url = entry["hf_base_url"].rstrip("/") + "/" + f.get("remote", f["filename"])
        download(url, target, f["sha256"])
    print(f"{name} in {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("prefix", type=Path, nargs="?")
    parser.add_argument("--model", type=Path, help=f"also fetch {TEST_MODEL} here")
    parser.add_argument("--asr-model", type=Path, help=f"also fetch {ASR_TEST_MODEL} here")
    parser.add_argument("--model-entry-sha256", action="store_true",
                        help="print the SHA-256 of the test models' manifest entries and exit")
    args = parser.parse_args()
    if args.model_entry_sha256:
        # One cache key for both models: any change to either entry refreshes it.
        entries = [model_entry(TEST_MODEL), model_entry(ASR_TEST_MODEL)]
        canonical = json.dumps(entries, sort_keys=True, separators=(",", ":"))
        print(hashlib.sha256(canonical.encode()).hexdigest())
        return 0
    if args.prefix is None:
        parser.error("the prefix is required")
    fetch_sdk(args.prefix.resolve())
    if args.model:
        fetch_model(args.model.resolve(), TEST_MODEL)
    if args.asr_model:
        fetch_model(args.asr_model.resolve(), ASR_TEST_MODEL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
