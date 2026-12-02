// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// POST /v1/rerank (#558): the request fields and the reply, decided here so
// the host suite tests them (docs/api-endpoint.md, Rerank). The shape is the
// one llama-server, Jina and Cohere share: a query, a list of documents, an
// optional top_n, and results ordered by relevance_score with the index of
// each document in the request. The route in uwp/api-server.cpp adds what
// only the console knows: the catalogue role, whether the model is
// downloaded, and the transient session that scores the pairs.
#pragma once

#include "xllama/rerank.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// The most documents one request may score: each is one forward pass.
inline constexpr std::size_t kRerankMaxDocuments = 128;

struct RerankRequest {
    std::string model;
    RerankParams params;           // query, documents, truncate
    std::size_t top_n = 0;         // 0 = every document
    bool return_documents = false; // echo each document's text in its result
};

// A refusal in the OpenAI error envelope: status line, message and the field
// it names.
struct RerankRefusal {
    const char* status = "400 Bad Request";
    std::string message;
    std::string param;
};

// Parses a JSON body. nullopt with |refusal| set when the body is not a JSON
// object, model or query is missing or not a non-empty string, documents is
// not a non-empty array of non-empty strings or holds more than
// kRerankMaxDocuments, top_n is not a positive integer, or return_documents or
// truncate is not a boolean. null counts as absent.
std::optional<RerankRequest> read_rerank_request(std::string_view body, RerankRefusal* refusal);

// {"object":"list","model":…,"results":[{"index":…,"relevance_score":…,
//  "document":{"text":…}}],"usage":{"prompt_tokens":…,"total_tokens":…}}.
// Results are ordered by descending score (rerank_order) and cut to top_n;
// "document" is present only with return_documents. |scores| has one entry
// per request document.
std::string rerank_reply_json(const RerankRequest& request, const std::vector<float>& scores,
                              int n_tokens);

} // namespace xllama
