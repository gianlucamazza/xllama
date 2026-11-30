#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Emit the D3D12 transfer, fence and graph-binding code that test_d3d12_weight_transfer.cpp compiles.

The definitions are taken from src/bridge/ggml_d3d12.cpp at build time, so the
CTest exercises the backend's own code against the queue double in
d3d12_queue_double.h. A rename in the backend breaks the build on purpose.
"""

import argparse
from pathlib import Path


def function_body(source, signature):
    # The named definitions end with a brace at column zero.
    start = source.index("\n" + signature) + 1
    end = source.index("\n}", start) + 2
    return source[start:end] + "\n"


def checked_source(backend):
    wait = backend[backend.index("std::atomic<bool> unresolved_submission"):
                   backend.index("// Record into the shared list")]
    record = backend.index("bool run_now(")
    template = backend.rindex("template <typename F>", 0, record)
    methods = [function_body(backend, "void log_device_removed_once("), wait,
               function_body(backend, backend[template:record] + "bool run_now(")]
    methods += [function_body(backend, signature) for signature in (
        "void* buf_base(", "void buf_free(", "std::size_t tensor_offset(", "void weights_write(",
        "void weights_set(", "void weights_get(", "void poll_ggml_submission_retirement(",
        "D3D12_GPU_VIRTUAL_ADDRESS bind_tensor(", "const ggml_tensor* dispatch_weight(",
        "bool pending_host_access(", "void host_memset(", "void host_set(", "void host_get(",
        "bool host_cpy(", "void host_clear(")]
    op = backend.index("struct Op {")
    methods.append(backend[op:backend.index("\n};", op) + 3])
    methods.append(function_body(backend, "void bind_dispatch("))
    methods.append(function_body(backend[op:], "bool ggml_d3d12_take_stats("))
    return "\n".join(methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", type=Path, help="src/bridge/ggml_d3d12.cpp")
    parser.add_argument("output", type=Path, help="generated include")
    args = parser.parse_args()
    args.output.write_text(checked_source(args.backend.read_text()))


if __name__ == "__main__":
    main()
