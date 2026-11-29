#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Replay the rejected-marker evidence from its original Git blobs on Linux."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir


REVISION = "ce948e1036bad4843500409104c6481a09a1afbb"
HERE = Path(__file__).resolve().parent
# The ordinary CTest owns the fixture, the queue double and the extractor.
TESTS = HERE.parents[3] / "tests"
sys.path.insert(0, str(TESTS))
from d3d12_weight_transfer_source import checked_source, function_body  # noqa: E402


def read_source(filename):
    return subprocess.check_output(
        ["git", "show", f"{REVISION}:src/bridge/{filename}"], cwd=HERE, text=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml-build", type=Path,
                        help="also exercise the real scheduler using the libraries in BUILD/bin")
    parser.add_argument("--llama-src", type=Path, help="llama.cpp checkout used for that build")
    parser.add_argument("--checked", action="store_true",
                        help="also run the checked transfer functions from this checkout")
    args = parser.parse_args()
    if args.checked and not args.ggml_build:
        parser.error("--checked needs --ggml-build")
    repo = Path(subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=HERE, text=True
    ).strip()).resolve()
    temp = Path(gettempdir()).resolve()
    if temp == repo or repo in temp.parents:
        raise SystemExit("Set TMPDIR to a directory outside the Git checkout.")

    backend = read_source("ggml_d3d12.cpp")
    methods = [
        function_body(read_source("d3d12_compute.cpp"), "bool QueueFence::signal_and_wait("),
        function_body(backend, "template <typename F> bool run_now("),
        function_body(backend, "void weights_write("),
        function_body(backend, "void weights_get("),
    ]
    with TemporaryDirectory(prefix="xllama-signal-", dir=temp) as directory:
        work = Path(directory)
        (work / "d3d12_compute.h").write_text(read_source("d3d12_compute.h"))
        (work / "production.inc").write_text("\n".join(methods))
        compiler = os.environ.get("CXX", "c++")
        subprocess.run(
            [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(work),
             "-I", str(TESTS), str(HERE / "replay.cpp"), "-o", "replay"],
            cwd=work, check=True, timeout=60,
        )
        print(f"source={REVISION} platform=Linux queue=synthetic chunk_bytes=4", flush=True)
        subprocess.run([str(work / "replay")], cwd=work, check=True, timeout=10)
        if args.ggml_build:
            llama = (args.llama_src or repo / "llama.cpp").resolve()
            expected = subprocess.check_output(["git", "rev-parse", f"{REVISION}:llama.cpp"],
                                               cwd=repo, text=True).strip()
            actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=llama, text=True).strip()
            if actual != expected:
                raise SystemExit(f"ggml source mismatch: expected {expected}, found {actual}")
            more = [function_body(backend, signature) for signature in
                    ("void* buf_base(", "void buf_free(", "std::size_t tensor_offset(",
                     "void weights_set(")]
            # tensor_offset precedes the transfer functions that call it.
            (work / "production.inc").write_text("\n".join(more[:3] + methods + more[3:]))
            lib = args.ggml_build.resolve() / "bin"
            command = [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                       "-I", str(work), "-I", str(TESTS), "-I", str(llama / "include"), "-I", str(llama / "ggml/include"),
                       "-I", str(llama / "ggml/src"), "-I", str(repo / "src/bridge"),
                       str(TESTS / "test_d3d12_weight_transfer.cpp"), "-L", str(lib), f"-Wl,-rpath,{lib}",
                       "-lggml", "-lggml-cpu", "-lggml-base", "-o", "ggml-tail"]
            subprocess.run(command, cwd=work, check=True, timeout=60)
            print(f"ggml={actual} scheduler=ggml CPU=ggml-cpu", flush=True)
            subprocess.run([str(work / "ggml-tail")], cwd=work, check=True, timeout=10)
            if args.checked:
                checked = (repo / "src/bridge/ggml_d3d12.cpp").read_text()
                (work / "production.inc").write_text(checked_source(checked))
                subprocess.run([command[0], "-DXLLAMA_CHECKED_WEIGHTS", *command[1:]],
                               cwd=work, check=True, timeout=60)
                subprocess.run([str(work / "ggml-tail")], cwd=work, check=True, timeout=20)


if __name__ == "__main__":
    main()
