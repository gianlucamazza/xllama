// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// The llama_context configuration the Lane B engine trains with. One home, so
// the gradient check in tests/test_device_train.cpp measures the engine's own
// configuration rather than a copy of it.
#pragma once

#include "xllama/platform.h"

#include "llama.h"

#include <cstdint>

namespace xllama {

inline llama_context_params device_train_context_params(uint32_t n_ctx) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_ctx; // llama_opt requires n_ctx_train % n_batch == 0
    // n_ubatch == n_ctx: opt_period 1 (no gradient accumulation), and the
    // condition under which llama_opt_init sets cparams.training, so
    // attention reads the current ubatch's K and V instead of the KV cache
    // and the gradient reaches attn_k / attn_v and earlier blocks. With a
    // smaller ubatch the K/V gradient is exactly zero (gradient check below).
    cparams.n_ubatch = n_ctx;
    cparams.type_k = GGML_TYPE_F32; // OUT_PROD has no f16 support (see llama-finetune)
    cparams.type_v = GGML_TYPE_F32;
    // FLASH_ATTN_EXT has no backward implementation in the pinned ggml.
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.n_threads = detect_threads_llama();
    cparams.n_threads_batch = cparams.n_threads;
    return cparams;
}

} // namespace xllama
