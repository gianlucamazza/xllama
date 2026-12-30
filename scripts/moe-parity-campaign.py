#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Bind MoE parity captures to their checkpoint, sources and build (#480, M2.3).

declare  writes a declaration for a new llama.cpp pin from a fresh resident export.
         The token IDs, prompts, thresholds and execution settings are copied from
         the earlier declaration except for an explicit --threads override. A changed
         token ID is an error.
freeze   binds an initial, unbound preparation to a checked resident export.
         It cannot replace a declaration or use a previously bound preparation.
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
import tempfile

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


def check_model_file(recorded, checkpoint, what):
    """Stop unless a tool's own record of the model file it loaded matches the declaration."""
    if not isinstance(recorded, dict):
        raise SystemExit(f"{what} does not record the model file it loaded; "
                         "capture it again with the tools of this tree")
    if (recorded.get("sha256") != checkpoint["sha256"] or
            ("bytes" in checkpoint and recorded.get("bytes") != checkpoint["bytes"])):
        raise SystemExit(f"{what} was made from another model file")


def check_threads(record, declaration, what):
    expected = declaration["execution"]["threads"]
    actual = record.get("threads")
    if type(expected) is not int or expected not in (1, 4) or type(actual) is not int or actual != expected:
        raise SystemExit(f"{what}: threads {actual!r} do not match the declared profile {expected!r}")
    return actual


def check_export_inputs(resident, declaration):
    """Compare what moe-resident-reference recorded about its inputs with the declaration."""
    path = resident / "inputs.json"
    if not path.is_file():
        raise SystemExit("the resident export has no inputs.json; "
                         "capture it again with the tools of this tree")
    inputs = read_json(path)
    check_model_file(inputs.get("model"), declaration["checkpoint"], "the resident export")
    check_threads(inputs, declaration, "resident")
    prompts = inputs.get("prompts", {})
    for case in declaration["cases"]:
        if prompts.get(case["id"]) != case["prompt_sha256"]:
            raise SystemExit(f"{case['id']}: the resident export was made from another prompt file")


def declare(args):
    declaration = copy.deepcopy(read_json(args.declaration))
    if args.threads is not None:
        declaration["execution"]["threads"] = args.threads
    check_export_inputs(args.resident, declaration)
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


def freeze_reference(args):
    """Complete an initial four-case preparation, without examining streamed data."""
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit(f"declaration already exists: {args.output}")
    def unique_object(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise SystemExit(f"duplicate JSON key {key!r} in the preparation")
            obj[key] = value
        return obj

    preparation_bytes = args.declaration.read_bytes()
    declaration = json.loads(preparation_bytes.decode("utf-8"), object_pairs_hook=unique_object)
    cases = declaration["cases"]
    expected_cases = {"greeting-ru", "arithmetic-it", "code-en", "prose-it"}
    if (declaration.get("schema") != "xllama-moe-parity-preparation-v1" or
            declaration.get("status") != "PREPARED_NOT_EXECUTABLE" or
            declaration["source"].get("upstream_candidate_commit") is not None or
            "resident_reference" in declaration or
            any(key in declaration for key in ("tokenizer_sha256", "vocab_sha256")) or
            json.dumps(declaration["results"], sort_keys=True) != json.dumps({
                "model_runs": 0, "full_checkpoint_parity": "NOT_RUN",
                "console_reproduction": "NOT_RUN", "gpu_correctness": "NOT_RUN",
            }, sort_keys=True) or
            len(cases) != len(expected_cases) or
            {case["id"] for case in cases} != expected_cases or
            any(case.get("prompt_token_ids") is not None or
                case.get("teacher_forced_token_ids") is not None or
                any(key in case for key in ("vocab_size", "bos_token_id",
                                           "rendered_prompt_sha256",
                                           "resident_row_sha256_by_fed_tokens"))
                for case in cases)):
        raise SystemExit("freeze needs the original unbound preparation")
    execution = declaration["execution"]
    for key, expected in {
        "threads": 1, "context": 512, "cache_slots": [2, 512], "prompt_tokens_max": 128,
        "teacher_forced_positions_after_prompt": [0, 1, 2, 4, 8],
    }.items():
        if json.dumps(execution.get(key)) != json.dumps(expected):
            raise SystemExit(f"initial preparation: unsupported {key}")
    if any(key in execution for key in ("reference_rows_after_feeding", "n_batch", "n_ubatch",
                                        "reference_row_format", "resident_load")):
        raise SystemExit("freeze needs the original unbound execution settings")

    # Verify the original checkpoint and prompt bytes; never copy 8B identities.
    if args.checkpoint.stat().st_size != declaration["checkpoint"]["bytes"]:
        raise SystemExit("checkpoint size differs from the preparation")
    identity = gguf_hashes(args.checkpoint)
    if identity["checkpoint_sha256"] != declaration["checkpoint"]["sha256"]:
        raise SystemExit("checkpoint SHA-256 differs from the preparation")
    if identity["template_sha256"] != declaration["template_sha256"]:
        raise SystemExit("checkpoint template SHA-256 differs from the preparation")
    if {path.name for path in args.resident.iterdir() if path.is_dir()} != expected_cases:
        raise SystemExit("resident export must contain exactly the four declared case directories")
    check_export_inputs(args.resident, declaration)

    commit = llama_commit()
    declaration["source"] = {
        "llama_commit": commit,
        "upstream_candidate_commit": args.candidate,
        "supersedes": args.declaration.name,
        "preparation_sha256": hashlib.sha256(preparation_bytes).hexdigest(),
    }
    declaration.update(
        tokenizer_sha256=identity["tokenizer_sha256"],
        vocab_sha256=identity["vocab_sha256"],
        tokenizer_hash_basis="SHA-256 of raw GGUF tokenizer.ggml.* records sorted by key name",
        vocab_hash_basis="SHA-256 of the raw GGUF tokenizer.ggml.tokens record",
    )
    execution.update(
        reference_rows_after_feeding=STEPS,
        reference_row_format="little-endian float32, one value per token ID in ascending order",
        resident_load="CPU only; mmap and lazy reads disabled; no extra weight buffers or Flash Attention",
        n_batch=512, n_ubatch=512,
    )
    declaration["resident_reference"] = {
        **build_settings(args.build),
        "xllama_build_base_commit": args.candidate,
        "llama_commit": commit,
        "exporter_source_sha256": digest_file(ROOT / "bench/moe-streaming/resident-reference.cpp"),
        "exporter_binary_sha256": digest_file(args.build / "bin/moe-resident-reference"),
        "shared_library_sha256": library_hashes(args.build),
        "bos_origin": "resident-reference uses common_tokenize with one required leading BOS",
    }
    for case in cases:
        prompt = f"prompts/{case['id']}.txt"
        if (case["prompt"] != prompt or
                digest_file(args.declaration.parent / prompt) != case["prompt_sha256"]):
            raise SystemExit(f"{case['id']}: prompt SHA-256 differs from the preparation")
        directory = args.resident / case["id"]
        # The exporter feeds the prompt file whole as the user message, so the
        # rendered text contains it. An export made from another prompt stops here.
        if ((args.declaration.parent / prompt).read_bytes()
                not in (directory / "rendered.txt").read_bytes()):
            raise SystemExit(f"{case['id']}: the export's rendered prompt does not contain "
                             "the prepared prompt")
        tokens = read_json(directory / "tokens.json")
        for key in ("vocab_size", "bos_token_id", "prompt_token_ids", "teacher_forced_token_ids"):
            case[key] = tokens[key]
        case["rendered_prompt_sha256"] = digest_file(directory / "rendered.txt")
        case["resident_row_sha256_by_fed_tokens"] = {
            str(step): digest_file(directory / f"row-{step}.bin") for step in STEPS}
    if len({(case["vocab_size"], case["bos_token_id"]) for case in cases}) != 1:
        raise SystemExit("resident cases disagree on vocabulary size or BOS ID")

    declaration["results"].update(
        model_runs=None, resident_cases=4, resident_rows=24,
        resident_reference="REFERENCE_VERIFIED",
    )
    declaration["required_before_execution"] = [
        "review actual resident invocation, checkpoint identity, source and binary receipts",
        "commit this declaration before either streamed capture",
        "review candidate dispatch equivalence: same nonfused, nonrepacked CPU kernels",
        "complete both streamed captures and verify every declared row",
    ]

    # The existing verifier is the reference preflight. It checks full finite rows,
    # token ID types and lengths, template, rendered text and all row hashes.
    # Do not publish a declaration until it certifies the resident export.
    with tempfile.TemporaryDirectory() as temporary:
        candidate = Path(temporary) / "declaration.json"
        write_json(candidate, declaration)
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/verify-moe-parity.py"),
             str(candidate), str(args.resident), "--reference-only"],
            capture_output=True, text=True, check=False)
        if result.returncode:
            raise SystemExit(f"resident reference preflight failed: {result.stdout or result.stderr}")
        report = json.loads(result.stdout)
        if report["status"] != "REFERENCE_VERIFIED" or report["resident_rows"] != 24:
            raise SystemExit("resident reference preflight did not verify all 24 rows")
        # Exclusive creation also guards a race with another freeze.
        with args.output.open("xb") as file:
            file.write(candidate.read_bytes())


def seal(args):
    identity = gguf_hashes(args.checkpoint)
    declaration = read_json(args.declaration)
    if identity["checkpoint_sha256"] != declaration["checkpoint"]["sha256"]:
        raise SystemExit("checkpoint SHA-256 differs from the declaration")
    check_export_inputs(args.resident, declaration)
    captures = ((2, args.streamed_2), (512, args.streamed_512))
    for slots, capture in captures:
        stream = read_json(capture / "stream.json")
        if stream["cache_slots"] != slots:
            raise SystemExit(f"{capture} is not the {slots}-slot capture")
        check_model_file(stream.get("model"), declaration["checkpoint"],
                         f"the {slots}-slot capture")
        threads = check_threads(stream, declaration, f"{slots}-slot capture")
    settings = build_settings(args.build)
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

    for slots, capture in captures:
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
            "threads": threads, "context": 512, "n_batch": 512, "n_ubatch": 512,
            "repacking": False, "flash_attention": False,
        },
        "streamed_build_sha256": {"2": build_hash, "512": build_hash},
    })
    print(f"sealed, build {build_hash}")


def commit_id(value):
    commit = git("rev-parse", "--verify", f"{value}^{{commit}}")
    # The build is of this commit only if nothing that is compiled has changed since.
    compiled = ["src", "include", "patches", "bench/moe-streaming/resident-reference.cpp",
                "bench/moe-streaming/streamed-capture.cpp", "CMakeLists.txt", "CMakePresets.json",
                "tests/CMakeLists.txt"]
    compiled.extend(["bench/moe-streaming/capture-threads.h", "bench/moe-streaming/file-identity.h"])
    if git("diff", "--name-only", commit, "--", *compiled):
        raise SystemExit(f"the working tree's sources differ from {commit}")
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, function in (("declare", declare), ("freeze", freeze_reference), ("seal", seal)):
        command = commands.add_parser(name)
        command.set_defaults(function=function)
        command.add_argument("declaration", type=Path)
        command.add_argument("--resident", type=Path, required=True)
        command.add_argument("--build", type=Path, required=True, help="the linux-moe build directory")
        command.add_argument("--candidate", type=commit_id, default="HEAD",
                             help="the commit both arms were built from")
        command.add_argument("--output", type=Path, required=True)
        if name == "declare":
            command.add_argument("--threads", type=int, choices=(1, 4))
        if name in ("freeze", "seal"):
            command.add_argument("--checkpoint", type=Path, required=True)
        if name == "seal":
            command.add_argument("--streamed-2", type=Path, required=True)
            command.add_argument("--streamed-512", type=Path, required=True)
            command.add_argument("--kernel-review", required=True,
                                 help="where the CPU kernel equivalence was reviewed")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
