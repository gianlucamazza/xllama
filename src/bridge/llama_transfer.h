// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "ggml_transfer.h"
#include "llama.h"

namespace xllama {

inline llama_model* gguf_load_checked(const char* path, llama_model_params params) {
    GgmlTransferCheck transfers;
    auto* model = llama_model_load_from_file(path, params);
    if (model && transfers.failed()) {
        llama_model_free(model);
        return nullptr;
    }
    return model;
}

inline llama_adapter_lora* gguf_adapter_checked(llama_model* model, const char* path) {
    GgmlTransferCheck transfers;
    auto* adapter = llama_adapter_lora_init(model, path);
    if (adapter && transfers.failed()) {
        llama_adapter_lora_free(adapter);
        return nullptr;
    }
    return adapter;
}

inline int gguf_decode_checked(llama_context* context, llama_batch batch) {
    GgmlTransferCheck transfers;
    const int rc = llama_decode(context, batch);
    return transfers.evaluation_status(rc);
}

inline int gguf_encode_checked(llama_context* context, llama_batch batch) {
    GgmlTransferCheck transfers;
    const int rc = llama_encode(context, batch);
    return transfers.evaluation_status(rc);
}

} // namespace xllama
