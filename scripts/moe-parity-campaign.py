#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Bind MoE parity captures to their checkpoint, sources and build (#480, M2.3).

declare  writes a declaration for a new llama.cpp pin from a fresh resident export.
         The token IDs, prompts, thresholds and execution settings are copied from
         the earlier declaration, and a changed ID is an error: a new pin gets new
         reference rows, never new questions.
seal     writes the sidecars, the build receipt and the campaign receipt that
         scripts/verify-moe-parity.py reads.

Every value written here is measured from the files named on the command line. The
declaration is only compared with them, by the verifier.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STEPS = [0, 1, 2, 3, 5, 9]
CMAKE_KEYS = ["CMAKE_BUILD_TYPE", "GGML_NATIVE", "GGML_AVX2", "GGML_AVX512", "GGML_OPENMP",
              "GGML_BLAS", "GGML_CUDA", "XLLAMA_NATIVE_OPT"]


def digest_file(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def output(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def git(*args, cwd=ROOT):
    return output("git", "-C", str(cwd), *args)


def build_settings(build):
    """What the build was made with, from its CMake cache and this machine."""
    cache = {}
    for line in (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and ":" in key and not key.startswith(("#", "//")):
            cache[key.split(":", 1)[0]] = value
    model = next(line.split(":", 1)[1].strip()
                 for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
                 if line.startswith("model name"))
    compiler = output(cache["CMAKE_CXX_COMPILER"], "--version").splitlines()[0]
    return {
        "platform": f"{platform.system()} {platform.machine().replace('_', '-')}",
        "cpu": model.replace("(R)", "").replace("(TM)", "").split(" @")[0],
        "compiler": compiler,
        "cmake": {key: cache[key] for key in CMAKE_KEYS},
        # Both exporters refuse to start without it.
        "environment": {"GGML_CPU_DISABLE_FUSION": "1"},
    }


def library_hashes(build):
    names = ["libggml-base.so.0", "libggml-cpu.so.0", "libggml.so.0", "libllama-common.so.0",
             "libllama.so.0"]
    return {name: digest_file((build / "bin" / name).resolve()) for name in names}


def llama_commit():
    commit = git("rev-parse", "HEAD:llama.cpp")
    if git("rev-parse", "HEAD", cwd=ROOT / "llama.cpp") != commit:
        raise SystemExit("llama.cpp is not at the recorded pin")
    return commit


def gguf_hashes(checkpoint):
    sys.path.insert(0, str(ROOT / "llama.cpp/gguf-py"))
    from gguf import GGUFReader

    reader = GGUFReader(str(checkpoint))

    def record(field):
        size = sum(int(part.nbytes) for part in field.parts)
        return bytes(reader.data[field.offset:field.offset + size])

    fields = reader.fields
    return {
        "checkpoint_sha256": digest_file(checkpoint),
        "template_sha256": hashlib.sha256(
            fields["tokenizer.chat_template"].contents().encode("utf-8")).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(b"".join(
            record(fields[key]) for key in sorted(fields)
            if key.startswith("tokenizer.ggml."))).hexdigest(),
        "vocab_sha256": hashlib.sha256(record(fields["tokenizer.ggml.tokens"])).hexdigest(),
    }


def declare(args):
    declaration = copy.deepcopy(read_json(args.declaration))
    commit = llama_commit()
    declaration["source"] = {
        "llama_commit": commit,
        "upstream_candidate_commit": args.candidate,
        "supersedes": args.declaration.name,
    }
    declaration["resident_reference"] = {
        **build_settings(args.build),
        "xllama_build_base_commit": args.candidate,
        "llama_commit": commit,
        "exporter_source_sha256": digest_file(ROOT / "bench/moe-streaming/resident-reference.cpp"),
        "shared_library_sha256": library_hashes(args.build),
        "bos_origin": declaration["resident_reference"]["bos_origin"],
    }
    for case in declaration["cases"]:
        directory = args.resident / case["id"]
        tokens = read_json(directory / "tokens.json")
        for key in ("vocab_size", "bos_token_id", "prompt_token_ids", "teacher_forced_token_ids"):
            if tokens[key] != case[key]:
                raise SystemExit(f"{case['id']}: {key} differs from {args.declaration.name}")
        if digest_file(directory / "rendered.txt") != case["rendered_prompt_sha256"]:
            raise SystemExit(f"{case['id']}: the rendered prompt differs from {args.declaration.name}")
        case["resident_row_sha256_by_fed_tokens"] = {
            str(step): digest_file(directory / f"row-{step}.bin") for step in STEPS}
    write_json(args.output, declaration)


def seal(args):
    declaration = read_json(args.declaration)
    identity = gguf_hashes(args.checkpoint)
    settings = build_settings(args.build)
    execution = declaration["execution"]
    args.output.mkdir(parents=True, exist_ok=True)
    build_receipt = {
        "schema": "xllama-moe-parity-build-v1",
        "candidate_commit": args.candidate,
        "llama_commit": llama_commit(),
        "patches_sha256": {str(path.relative_to(ROOT)): digest_file(path)
                           for path in sorted((ROOT / "patches").glob("0*.patch")) +
                           sorted((ROOT / "patches/moe").glob("*.patch"))},
        **settings,
        "moe-streamed-capture": digest_file(args.build / "bin/moe-streamed-capture"),
        "shared_library_sha256": library_hashes(args.build),
    }
    write_json(args.output / "build.json", build_receipt)
    build_hash = digest_file(args.output / "build.json")

    for slots, capture in ((2, args.streamed_2), (512, args.streamed_512)):
        if read_json(capture / "stream.json")["cache_slots"] != slots:
            raise SystemExit(f"{capture} is not the {slots}-slot capture")
        for directory in sorted(path for path in capture.iterdir() if path.is_dir()):
            fed = read_json(directory / "fed.json")
            prompt = (args.resident / directory.name / "rendered.txt").read_bytes().decode("utf-8")
            for step in STEPS:
                row = directory / f"row-{step}.bin"
                write_json(row.with_suffix(".bin.json"), {
                    **identity,
                    "vocab_size": fed["vocab_size"],
                    "prompt": prompt,
                    "prompt_token_ids": fed["prompt_token_ids"],
                    "fed_continuation_token_ids": fed["continuation_token_ids"][:step],
                    "candidate_commit": args.candidate,
                    "cache_slots": slots,
                    "build_sha256": build_hash,
                    "row_sha256": digest_file(row),
                })
    write_json(args.output / "receipt.json", {
        "schema": "xllama-moe-parity-receipt-v1",
        "declaration_sha256": digest_file(args.declaration),
        "candidate_commit": args.candidate,
        "cpu_kernel_review": args.kernel_review,
        "cpu_settings": {
            **settings,
            # Constants of resident-reference.cpp and streamed-capture.cpp.
            "threads": 1, "context": 512, "n_batch": 512, "n_ubatch": 512,
            "repacking": False, "flash_attention": False,
        },
        "streamed_build_sha256": {"2": build_hash, "512": build_hash},
    })
    print(f"sealed; {execution['cache_slots']} slots, build {build_hash}")


def commit_id(value):
    commit = git("rev-parse", "--verify", f"{value}^{{commit}}")
    # The build is of this commit only if nothing that is compiled has changed since.
    compiled = ["src", "include", "patches", "bench/moe-streaming/resident-reference.cpp",
                "bench/moe-streaming/streamed-capture.cpp", "CMakeLists.txt", "CMakePresets.json",
                "tests/CMakeLists.txt"]
    if git("diff", "--name-only", commit, "--", *compiled):
        raise SystemExit(f"the working tree's sources differ from {commit}")
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, function in (("declare", declare), ("seal", seal)):
        command = commands.add_parser(name)
        command.set_defaults(function=function)
        command.add_argument("declaration", type=Path)
        command.add_argument("--resident", type=Path, required=True)
        command.add_argument("--build", type=Path, required=True, help="the linux-moe build directory")
        command.add_argument("--candidate", type=commit_id, default="HEAD",
                             help="the commit both arms were built from")
        command.add_argument("--output", type=Path, required=True)
        if name == "seal":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--streamed-2", type=Path, required=True)
            command.add_argument("--streamed-512", type=Path, required=True)
            command.add_argument("--kernel-review", required=True,
                                 help="where the CPU kernel equivalence was reviewed")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
