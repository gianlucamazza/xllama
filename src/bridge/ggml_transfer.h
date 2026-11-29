// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace xllama {

// Poll an existing fault before the next model load, including CPU-only requests.
// A healthy CPU-only request must never initialize a D3D12 device.
#if defined(_WIN32) && defined(XLLAMA_USE_LLAMA)
void poll_ggml_submission_retirement();
#else
inline void poll_ggml_submission_retirement() {}
#endif

// The pinned GGML synchronous set/get callbacks return void. The calling
// thread owns the model-load/evaluation transaction that consumes their output.
inline thread_local std::uint64_t ggml_transfer_failures = 0;

class GgmlTransferCheck {
  public:
    bool failed() const noexcept {
        return before_ != ggml_transfer_failures;
    }

    // The pinned scheduler can report success even after a void transfer
    // failed. A negative llama status keeps that batch away from the sampler.
    int evaluation_status(int status) const noexcept {
        return failed() ? -3 : status;
    }

  private:
    std::uint64_t before_ = ggml_transfer_failures;
};

} // namespace xllama
