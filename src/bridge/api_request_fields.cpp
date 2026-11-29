// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/api_request_fields.h"

#include <nlohmann/json.hpp>

#include <utility>

namespace xllama {

struct ApiRequestFields::Doc {
    nlohmann::json json;
};

namespace {

using json = nlohmann::json;

// The member |key| when present and not null.
const json* field(const json& object, const char* key) {
    const auto it = object.find(key);
    if (it == object.end() || it->is_null())
        return nullptr;
    return &*it;
}

constexpr const char* kTokenKeys[] = {"max_completion_tokens", "max_tokens"};

} // namespace

ApiRequestFields ApiRequestFields::parse(std::string_view body) {
    ApiRequestFields out;
    json parsed = json::parse(body.begin(), body.end(), nullptr, /*allow_exceptions=*/false);
    if (parsed.is_object()) {
        auto doc = std::make_shared<Doc>();
        doc->json = std::move(parsed);
        out.m_doc = std::move(doc);
    }
    return out;
}

std::string ApiRequestFields::type_error() const {
    if (!m_doc)
        return std::string();
    const json& root = m_doc->json;
    if (const json* v = field(root, "model"); v && !v->is_string())
        return "model must be a string";
    for (const char* key : kTokenKeys)
        if (const json* v = field(root, key); v && !v->is_number())
            return std::string(key) + " must be a number";
    for (const ApiSamplingField& f : kApiSamplingFields)
        if (const json* v = field(root, f.key); v && !v->is_number())
            return std::string(f.key) + " must be a number";
    if (const json* v = field(root, kRepeatPenaltyAlias); v && !v->is_number())
        return std::string(kRepeatPenaltyAlias) + " must be a number";
    if (const json* options = field(root, "options")) {
        if (!options->is_object())
            return "options must be an object";
        if (const json* v = field(*options, "num_ctx"); v && !v->is_number())
            return "options.num_ctx must be an integer";
    }
    if (const json* stop = field(root, "stop")) {
        if (stop->is_array()) {
            for (const json& e : *stop)
                if (!e.is_string())
                    return "stop must be a string or an array of strings";
        } else if (!stop->is_string()) {
            return "stop must be a string or an array of strings";
        }
    }
    return std::string();
}

std::string ApiRequestFields::model() const {
    if (!m_doc)
        return std::string();
    const json* v = field(m_doc->json, "model");
    return v && v->is_string() ? v->get<std::string>() : std::string();
}

ApiTokenLimit ApiRequestFields::max_tokens(int n_ctx, bool native) const {
    if (m_doc) {
        for (const char* key : kTokenKeys) {
            const json* v = field(m_doc->json, key);
            if (!v)
                continue;
            const char* name = native ? "options.num_predict" : key;
            if (!v->is_number()) {
                ApiTokenLimit out;
                out.error = std::string(name) + " must be a number";
                return out;
            }
            return validate_max_tokens(name, v->get<double>(), n_ctx);
        }
    }
    ApiTokenLimit out;
    out.value = default_max_tokens(n_ctx);
    return out;
}

std::string ApiRequestFields::context_override(int configured, std::optional<int>& value) const {
    value.reset();
    if (!m_doc)
        return std::string();
    const json* options = field(m_doc->json, "options");
    if (!options)
        return std::string();
    if (!options->is_object())
        return "options must be an object";
    const json* n_ctx = field(*options, "num_ctx");
    if (!n_ctx)
        return std::string();
    if (!n_ctx->is_number())
        return "options.num_ctx must be an integer";
    const double requested = n_ctx->get<double>();
    std::string error = validate_context_override(requested, configured);
    if (error.empty())
        value = static_cast<int>(requested);
    return error;
}

ApiNumberLookup ApiRequestFields::numbers() const {
    return [doc = m_doc](std::string_view key) -> std::optional<double> {
        if (!doc)
            return std::nullopt;
        const auto it = doc->json.find(key);
        if (it == doc->json.end() || !it->is_number())
            return std::nullopt;
        return it->get<double>();
    };
}

void ApiRequestFields::append_stops(std::vector<std::string>& stops) const {
    if (!m_doc)
        return;
    const json* stop = field(m_doc->json, "stop");
    if (!stop)
        return;
    if (stop->is_string()) {
        stops.push_back(stop->get<std::string>());
        return;
    }
    if (stop->is_array())
        for (const json& e : *stop)
            if (e.is_string())
                stops.push_back(e.get<std::string>());
}

} // namespace xllama
