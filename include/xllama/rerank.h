// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Cross-encoder reranking (#558): a query is scored against each document by
// one forward pass over the pair, read through llama.cpp rank pooling. The
// pair layout and its truncation are decided here, WinRT- and llama-free, so
// the host suite tests them; Session::rerank (session.h) runs the model.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xllama {

struct RerankParams {
    std::string query;
    std::vector<std::string> documents;
    // A pair longer than the session's limit loses the tail of its document
    // when true, and fails the request when false.
    bool truncate = true;
};

struct RerankResult {
    bool success = false;
    // One raw relevance logit per document, in request order. No sigmoid:
    // the classifier output as the model computes it, as llama-server's
    // /v1/rerank returns it.
    std::vector<float> scores;
    int n_tokens = 0;        // tokens across every pair, special tokens included
    int truncated_pairs = 0; // pairs whose document lost its tail
    int max_pair_tokens = 0; // the per-pair limit the session applied
    // The failure is the request's: a pair over the limit with truncate off,
    // or a query too long for one document token. The LAN route answers 400.
    bool input_error = false;
    std::string error_msg;
};

// The special tokens a GGUF asks for around a pair, from its vocabulary
// (llama_vocab_bos / eos / sep and the add_bos / add_eos / add_sep flags). A
// token id < 0 is absent.
struct RerankPairSpecials {
    std::int32_t bos = -1;
    std::int32_t eos = -1;
    std::int32_t sep = -1;
    bool add_bos = false;
    bool add_eos = false;
    bool add_sep = false;
};

// The pair as llama.cpp's server lays it out for a model without a rerank
// template (format_prompt_rerank at the pin): [BOS] query [EOS] [SEP] doc
// [EOS], each special only when its add_* flag is set, with SEP standing in
// for a missing EOS. For an XLM-RoBERTa reranker that is
// <s> query </s></s> doc </s>, the reference tokenizer's pair encoding.
//
// A pair longer than |max_tokens| drops the end of the document, keeping the
// closing special, when |truncate| is set; *truncated reports it. nullopt with
// *err when it is not set, or when the query and the specials leave no room
// for one document token.
std::optional<std::vector<std::int32_t>>
build_rerank_pair(const std::vector<std::int32_t>& query, const std::vector<std::int32_t>& document,
                  const RerankPairSpecials& specials, int max_tokens, bool truncate,
                  bool* truncated = nullptr, std::string* err = nullptr);

// Document indices ordered by descending score; equal scores keep request
// order. |top_n| > 0 keeps the first top_n (all when it is larger).
std::vector<std::size_t> rerank_order(const std::vector<float>& scores, std::size_t top_n = 0);

} // namespace xllama
