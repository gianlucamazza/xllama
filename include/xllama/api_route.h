// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// The LAN API's route table: which request line reaches which handler.
// WinRT-free so the host suite can test it; uwp/api-server.cpp switches on the
// result and holds no method or path literal of its own. The reference for each
// route is docs/api-endpoint.md.
#pragma once

#include <string_view>

namespace xllama {

enum class ApiRoute {
    NotFound,  // unknown path, or a known path with another method: 404
    Preflight, // OPTIONS on any path (CORS)
    Health,
    Models,
    Tags,
    OllamaVersion,
    OllamaShow,
    Catalog,
    Ps,
    Pull,
    Delete,
    ChatCompletions,
    OllamaChat,
    OllamaGenerate,
    OllamaEmbed,
    OllamaEmbeddings, // deprecated single-prompt adapter
    Embeddings,
    Preferences,
    TrainingStatus,
    ImagesGenerations,
    AudioTranscriptions,
    Rerank,
};

struct ApiRouteEntry {
    std::string_view method;
    std::string_view path;
    ApiRoute route;
};

// Every method and path the server answers, apart from the OPTIONS preflight.
// `path` is HttpHead::path: the query string is already removed, and the match
// is exact (case-sensitive, no trailing slash).
inline constexpr ApiRouteEntry kApiRoutes[] = {
    {"GET", "/", ApiRoute::Health},
    {"GET", "/health", ApiRoute::Health},
    {"GET", "/v1/models", ApiRoute::Models},
    {"GET", "/api/tags", ApiRoute::Tags},
    {"GET", "/api/version", ApiRoute::OllamaVersion},
    {"POST", "/api/show", ApiRoute::OllamaShow},
    {"GET", "/api/catalog", ApiRoute::Catalog},
    {"GET", "/api/ps", ApiRoute::Ps},
    {"POST", "/api/pull", ApiRoute::Pull},
    {"DELETE", "/api/delete", ApiRoute::Delete},
    {"POST", "/v1/chat/completions", ApiRoute::ChatCompletions},
    {"POST", "/api/chat", ApiRoute::OllamaChat},
    {"POST", "/api/generate", ApiRoute::OllamaGenerate},
    {"POST", "/api/embed", ApiRoute::OllamaEmbed},
    {"POST", "/api/embeddings", ApiRoute::OllamaEmbeddings},
    {"POST", "/v1/embeddings", ApiRoute::Embeddings},
    {"POST", "/v1/preferences", ApiRoute::Preferences},
    {"GET", "/v1/training/status", ApiRoute::TrainingStatus},
    {"POST", "/v1/images/generations", ApiRoute::ImagesGenerations},
    {"POST", "/v1/audio/transcriptions", ApiRoute::AudioTranscriptions},
    {"POST", "/v1/rerank", ApiRoute::Rerank},
};

constexpr ApiRoute resolve_api_route(std::string_view method, std::string_view path) {
    if (method == "OPTIONS")
        return ApiRoute::Preflight;
    for (const ApiRouteEntry& entry : kApiRoutes) {
        if (entry.method == method && entry.path == path)
            return entry.route;
    }
    return ApiRoute::NotFound;
}

// The three text routes share one handler, and so do the three embedding ones.
constexpr bool api_route_is_chat(ApiRoute route) {
    return route == ApiRoute::ChatCompletions || route == ApiRoute::OllamaChat ||
           route == ApiRoute::OllamaGenerate;
}

constexpr bool api_route_is_embedding(ApiRoute route) {
    return route == ApiRoute::OllamaEmbed || route == ApiRoute::OllamaEmbeddings ||
           route == ApiRoute::Embeddings;
}

} // namespace xllama
