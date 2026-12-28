// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "ggml_transfer.h"
#include "llama.h"
#include "xllama/llama_batch.h"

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

// llama_process returns what llama_decode did: 0, 1 (no KV slot), 2 (aborted),
// -1 (invalid batch), below -1 (backend failure).
inline int gguf_decode_checked(llama_context* context, llama_batch_ext* batch) {
    GgmlTransferCheck transfers;
    const int rc = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
    return transfers.evaluation_status(rc);
}

inline int gguf_encode_checked(llama_context* context, llama_batch_ext* batch) {
    GgmlTransferCheck transfers;
    const int rc = llama_process(context, LLAMA_PROCESS_TYPE_ENCODE, batch);
    return transfers.evaluation_status(rc);
}

// Decode |n| tokens of sequence 0 at its next positions, with a logit row for
// the last one. -1, llama.cpp's own code for an invalid batch, when the batch
// refuses them.
inline int gguf_decode_tokens(llama_context* context, const llama_token* tokens, int n) {
    LlamaBatchExtPtr batch(llama_batch_ext_init(context));
    if (!batch || !batch_add_tokens(batch.get(), tokens, n, next_batch_pos(context)))
        return -1;
    return gguf_decode_checked(context, batch.get());
}

} // namespace xllama
