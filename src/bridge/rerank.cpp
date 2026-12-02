// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/rerank.h"

#include <algorithm>
#include <numeric>

namespace xllama {

std::optional<std::vector<std::int32_t>>
build_rerank_pair(const std::vector<std::int32_t>& query, const std::vector<std::int32_t>& document,
                  const RerankPairSpecials& specials, int max_tokens, bool truncate,
                  bool* truncated, std::string* err) {
    if (truncated)
        *truncated = false;
    const std::int32_t eos = specials.eos >= 0 ? specials.eos : specials.sep;
    const bool bos = specials.add_bos && specials.bos >= 0;
    const bool close = specials.add_eos && eos >= 0;
    const bool sep = specials.add_sep && specials.sep >= 0;

    const std::size_t fixed = query.size() + (bos ? 1 : 0) + (close ? 2 : 0) + (sep ? 1 : 0);
    const std::size_t limit = max_tokens > 0 ? static_cast<std::size_t>(max_tokens) : 0;
    if (query.empty() || document.empty()) {
        if (err)
            *err = query.empty() ? "query tokenized to nothing" : "document tokenized to nothing";
        return std::nullopt;
    }
    if (fixed + 1 > limit) {
        if (err)
            *err = "query needs " + std::to_string(fixed + 1) +
                   " tokens with the pair's special tokens and one document token; the limit "
                   "is " +
                   std::to_string(limit);
        return std::nullopt;
    }
    std::size_t doc_tokens = document.size();
    if (fixed + doc_tokens > limit) {
        if (!truncate) {
            if (err)
                *err = "pair of " + std::to_string(fixed + doc_tokens) +
                       " tokens exceeds the limit of " + std::to_string(limit) +
                       " and truncate is false";
            return std::nullopt;
        }
        doc_tokens = limit - fixed;
        if (truncated)
            *truncated = true;
    }

    std::vector<std::int32_t> out;
    out.reserve(fixed + doc_tokens);
    if (bos)
        out.push_back(specials.bos);
    out.insert(out.end(), query.begin(), query.end());
    if (close)
        out.push_back(eos);
    if (sep)
        out.push_back(specials.sep);
    out.insert(out.end(), document.begin(),
               document.begin() + static_cast<std::ptrdiff_t>(doc_tokens));
    if (close)
        out.push_back(eos);
    return out;
}

std::vector<std::size_t> rerank_order(const std::vector<float>& scores, std::size_t top_n) {
    std::vector<std::size_t> order(scores.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
    if (top_n > 0 && top_n < order.size())
        order.resize(top_n);
    return order;
}

} // namespace xllama
