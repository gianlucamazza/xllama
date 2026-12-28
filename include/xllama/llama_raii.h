// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include "llama.h"
#include <memory>

namespace xllama {

// ---------------------------------------------------------------------------
// RAII wrappers for llama.cpp C handles
// ---------------------------------------------------------------------------

struct LlamaModelDeleter {
    void operator()(llama_model* m) const noexcept {
        if (m)
            llama_model_free(m);
    }
};

struct LlamaContextDeleter {
    void operator()(llama_context* c) const noexcept {
        if (c)
            llama_free(c);
    }
};

struct LlamaSamplerDeleter {
    void operator()(llama_sampler* s) const noexcept {
        if (s)
            llama_sampler_free(s);
    }
};

struct LlamaAdapterLoraDeleter {
    void operator()(llama_adapter_lora* a) const noexcept {
        if (a)
            llama_adapter_lora_free(a);
    }
};

struct LlamaBatchExtDeleter {
    void operator()(llama_batch_ext* b) const noexcept {
        if (b)
            llama_batch_ext_free(b);
    }
};

using LlamaModelPtr = std::unique_ptr<llama_model, LlamaModelDeleter>;
using LlamaContextPtr = std::unique_ptr<llama_context, LlamaContextDeleter>;
using LlamaSamplerPtr = std::unique_ptr<llama_sampler, LlamaSamplerDeleter>;
using LlamaAdapterLoraPtr = std::unique_ptr<llama_adapter_lora, LlamaAdapterLoraDeleter>;
using LlamaBatchExtPtr = std::unique_ptr<llama_batch_ext, LlamaBatchExtDeleter>;

} // namespace xllama
