// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"
#include <algorithm>
#include <iterator>
#include <vector>

namespace xllama {

// Use the entire graph for consumer checks and the ordered dispatch list for
// split ownership. Reused data addresses never imply shared node ownership.
// This is an ownership check; the scheduler still validates kernel layouts.
inline bool d3d12_can_pair(ggml_cgraph& graph, const std::vector<const ggml_tensor*>& split,
                           const ggml_tensor* first, const ggml_tensor* second) {
    const auto position = std::find(split.begin(), split.end(), first);
    if (!first || !second || position == split.end() || std::next(position) == split.end() ||
        *std::next(position) != second || (first->flags & GGML_TENSOR_FLAG_OUTPUT))
        return false;
    const bool add_norm =
        first->op == GGML_OP_ADD && second->op == GGML_OP_RMS_NORM && second->src[0] == first;
    const bool norm_mul = first->op == GGML_OP_RMS_NORM && second->op == GGML_OP_MUL &&
                          ((second->src[0] == first) != (second->src[1] == first));
    if (!add_norm && !norm_mul)
        return false;

    bool first_seen = false;
    bool second_seen = false;
    for (int i = 0; i < ggml_graph_n_nodes(&graph); ++i) {
        const auto* node = ggml_graph_node(&graph, i);
        first_seen |= node == first;
        second_seen |= node == second;
        const auto uses = [node](const ggml_tensor* input) {
            return node->view_src == input || std::find(std::begin(node->src), std::end(node->src),
                                                        input) != std::end(node->src);
        };
        if ((node != second && uses(first)) ||
            (uses(second) && std::find(split.begin(), split.end(), node) == split.end()))
            return false;
    }
    return first_seen && second_seen;
}

} // namespace xllama
