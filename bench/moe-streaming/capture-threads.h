// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "llama.h"

#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace moe_parity {

inline int capture_threads() {
    const char* value = std::getenv("XLLAMA_MOE_THREADS");
    if (!value || std::string_view(value) == "1")
        return 1;
    if (std::string_view(value) == "4")
        return 4;
    throw std::runtime_error("XLLAMA_MOE_THREADS must be 1 or 4");
}

inline void check_threads(llama_context* ctx, int threads) {
    if (llama_n_threads(ctx) != threads || llama_n_threads_batch(ctx) != threads)
        throw std::runtime_error("context thread counts differ from the requested profile");
}

} // namespace moe_parity
