// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"
#include <cstdint>
#include <cstring>
#include <vector>

namespace xllama {

// Bounded resident experiment. Check canonical byte strides explicitly, including
// the expert plane. A contiguous subview may still have a nonzero base offset.
inline bool expert_layout(const ggml_tensor* y, int max_tokens) {
    if (!y || y->op != GGML_OP_MUL_MAT_ID || !y->src[0] || !y->src[1] || !y->src[2])
        return false;
    const auto* w = y->src[0];
    const auto* x = y->src[1];
    const auto* ids = y->src[2];
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) || x->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || y->type != GGML_TYPE_F32)
        return false;
    const auto k = w->ne[0], rows = w->ne[1], lanes = x->ne[1], slots = ids->ne[0],
               tokens = ids->ne[1];
    if (k <= 0 || k > 8192 || k % 256 || rows <= 0 || rows > 8192 || rows % 4 || w->ne[2] <= 0 ||
        w->ne[2] > 128 || slots <= 0 || slots > 32 || tokens <= 0 || tokens > max_tokens ||
        tokens > 32 || lanes <= 0 || slots % lanes || ids->ne[2] != 1 || x->ne[0] != k ||
        x->ne[2] != tokens || y->ne[0] != rows || y->ne[1] != slots || y->ne[2] != tokens)
        return false;
    for (const ggml_tensor* t : {w, x, ids, y}) {
        if (t->ne[3] != 1 || t->nb[0] != ggml_type_size(t->type) ||
            t->nb[1] != ggml_row_size(t->type, t->ne[0]) || t->nb[2] != t->nb[1] * t->ne[1] ||
            t->nb[2] * t->ne[2] > UINT32_MAX)
            return false;
    }
    return true;
}

struct ExpertSlice {
    size_t weight, input, output;
    bool skip;
};

// Read only after the producer fence. Validate the entire list before any write.
inline bool expert_slices(const ggml_tensor* y, int max_tokens, std::vector<ExpertSlice>& out) {
    out.clear();
    if (!expert_layout(y, max_tokens))
        return false;
    const auto* w = y->src[0];
    const auto* x = y->src[1];
    const auto* ids = y->src[2];
    if (!ids->data)
        return false;
    for (int t = 0; t < ids->ne[1]; ++t)
        for (int s = 0; s < ids->ne[0]; ++s) {
            int32_t id;
            std::memcpy(&id,
                        static_cast<const uint8_t*>(ids->data) + t * ids->nb[1] + s * sizeof(id),
                        sizeof(id));
            if (id < -1 || id >= w->ne[2]) {
                out.clear();
                return false;
            }
            out.push_back({id < 0 ? 0 : id * w->nb[2], t * x->nb[2] + (s % x->ne[1]) * x->nb[1],
                           t * y->nb[2] + s * y->nb[1], id == -1});
        }
    return true;
}
} // namespace xllama
