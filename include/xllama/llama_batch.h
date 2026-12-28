// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Token batches for llama_process, the call that replaces llama_decode and
// llama_encode upstream (#1288). One place fills a llama_batch_ext, so every
// caller states its positions and its output rows the same way.

#pragma once

#include "llama.h"
#include "xllama/llama_raii.h"

namespace xllama {

// The position the next token of sequence 0 takes.
inline llama_pos next_batch_pos(llama_context* ctx) {
    return llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
}

// Append |n| tokens of sequence 0 at consecutive positions from |pos0|.
// |wants_output(i)| says whether token i of this call gets a logit or embedding
// row. False when the batch refuses a token: more than n_batch of them, or an
// id outside the vocabulary. The batch is then partly filled; clear it.
template <class WantsOutput>
bool batch_add_tokens(llama_batch_ext* batch, const llama_token* tokens, int n, llama_pos pos0,
                      WantsOutput&& wants_output) {
    for (int i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos0 + static_cast<llama_pos>(i);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, wants_output(i)))
            return false;
    }
    return true;
}

// The same, with a row for the last token only.
inline bool batch_add_tokens(llama_batch_ext* batch, const llama_token* tokens, int n,
                             llama_pos pos0) {
    return batch_add_tokens(batch, tokens, n, pos0, [n](int i) { return i == n - 1; });
}

} // namespace xllama
