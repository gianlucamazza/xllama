// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/ggml_d3d12.h"
#include "xllama/llama_raii.h"
#include "xllama/session.h"

#if __has_include("chat-peg-parser.h") || __has_include("llama-ext.h")
    #error "xllama exports private llama.cpp headers"
#endif
#if __has_include("ggml-backend-impl.h")
    #error "xllama exports private ggml headers"
#endif

int main() {
    xllama::SessionParams gguf;
    gguf.model_path = "model.gguf";
    if (xllama::Session::backend_for(gguf) != xllama::Backend::LlamaCpp)
        return 1;
#ifdef XLLAMA_USE_ORT
    // Unified build (XLLAMA_ENABLE_ORT): a path without a GGUF goes to ORT GenAI.
    return xllama::Session::backend_for({}) == xllama::Backend::OrtGenAI ? 0 : 1;
#else
    return xllama::Session::backend_for({}) == xllama::Backend::LlamaCpp ? 0 : 1;
#endif
}
