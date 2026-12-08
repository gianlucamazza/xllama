// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The ggml side of tensor capture (#420, ADR 0010 part 1): the scheduler eval
// callback that copies matched nodes, and every weight MUL_MAT with its
// activation operand, through a TensorCaptureWriter (xllama/tensor_capture.h).
// Used by run_inference_llama and by the Windows WARP model harness
// (tests/windows/d3d12-model), which checks a D3D12 arm's products against an
// exact reference (scripts/check-matmul-reference.py).
#pragma once

#ifdef XLLAMA_USE_LLAMA

    #include "ggml_transfer.h"
    #include "xllama/tensor_capture.h"

    #include "ggml.h"

    #include <cstdint>
    #include <memory>
    #include <string>
    #include <vector>

namespace xllama {

// Opt-in eval callback state. The caller sets `active` around the evaluations
// it wants recorded, and calls writer->begin_eval() before each one.
struct TensorCaptureState {
    GgmlTransferCheck transfers;
    std::unique_ptr<TensorCaptureWriter> writer;
    bool active = false;
    std::vector<float> f32;
    std::vector<uint8_t> raw;
    // ADR 0010 part 1: the operand most recently written, so the Q, K and V
    // products of one layer share a single copy of their common input.
    const ggml_tensor* last_input = nullptr;
    int last_input_eval = -1;
    std::string last_input_file;
};

// ggml_backend_sched_eval_callback: pass it as cb_eval with a
// TensorCaptureState as the user data.
bool tensor_capture_eval(ggml_tensor* t, bool ask, void* user_data);

} // namespace xllama

#endif // XLLAMA_USE_LLAMA
