// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/api_rerank.h"

#include <nlohmann/json.hpp>

#include <utility>

namespace xllama {

namespace {

using json = nlohmann::json;

std::optional<RerankRequest> refuse(RerankRefusal* out, std::string message, std::string param) {
    if (out) {
        out->status = "400 Bad Request";
        out->message = std::move(message);
        out->param = std::move(param);
    }
    return std::nullopt;
}

// The member |key| when present and not null.
const json* field(const json& object, const char* key) {
    const auto it = object.find(key);
    if (it == object.end() || it->is_null())
        return nullptr;
    return &*it;
}

} // namespace

std::optional<RerankRequest> read_rerank_request(std::string_view body, RerankRefusal* refusal) {
    const json root = json::parse(body.begin(), body.end(), nullptr, /*allow_exceptions=*/false);
    if (!root.is_object())
        return refuse(refusal, "request body must be a JSON object", "");

    RerankRequest r;
    const json* model = field(root, "model");
    if (!model || !model->is_string() || model->get_ref<const std::string&>().empty())
        return refuse(refusal, "model is required: a reranker id from GET /v1/models", "model");
    r.model = model->get<std::string>();

    const json* query = field(root, "query");
    if (!query || !query->is_string() || query->get_ref<const std::string&>().empty())
        return refuse(refusal, "query must be a non-empty string", "query");
    r.params.query = query->get<std::string>();

    const json* documents = field(root, "documents");
    if (!documents || !documents->is_array() || documents->empty())
        return refuse(refusal, "documents must be a non-empty array of strings", "documents");
    if (documents->size() > kRerankMaxDocuments)
        return refuse(refusal,
                      "documents holds " + std::to_string(documents->size()) +
                          " items; the limit is " + std::to_string(kRerankMaxDocuments),
                      "documents");
    for (const json& d : *documents) {
        if (!d.is_string() || d.get_ref<const std::string&>().empty())
            return refuse(refusal, "every document must be a non-empty string", "documents");
        r.params.documents.push_back(d.get<std::string>());
    }

    if (const json* top_n = field(root, "top_n")) {
        if (!top_n->is_number_integer() || top_n->get<long long>() < 1)
            return refuse(refusal, "top_n must be a positive integer", "top_n");
        r.top_n = static_cast<std::size_t>(top_n->get<long long>());
    }
    if (const json* v = field(root, "return_documents")) {
        if (!v->is_boolean())
            return refuse(refusal, "return_documents must be a boolean", "return_documents");
        r.return_documents = v->get<bool>();
    }
    if (const json* v = field(root, "truncate")) {
        if (!v->is_boolean())
            return refuse(refusal, "truncate must be a boolean", "truncate");
        r.params.truncate = v->get<bool>();
    }
    return r;
}

std::string rerank_reply_json(const RerankRequest& request, const std::vector<float>& scores,
                              int n_tokens) {
    json results = json::array();
    for (const std::size_t i : rerank_order(scores, request.top_n)) {
        json item = {{"index", i}, {"relevance_score", static_cast<double>(scores[i])}};
        if (request.return_documents && i < request.params.documents.size())
            item["document"] = {{"text", request.params.documents[i]}};
        results.push_back(std::move(item));
    }
    const json out = {{"object", "list"},
                      {"model", request.model},
                      {"results", std::move(results)},
                      {"usage", {{"prompt_tokens", n_tokens}, {"total_tokens", n_tokens}}}};
    return out.dump(-1, ' ', false, json::error_handler_t::replace);
}

} // namespace xllama
