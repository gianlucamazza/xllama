// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/api_route.h"
#include "xllama/http_framing.h"

#include <set>
#include <string>
#include <utility>

using xllama::ApiRoute;
using xllama::resolve_api_route;

// The dispatcher in uwp/api-server.cpp falls through to 404 for NotFound, so a
// route resolved at compile time is the whole decision.
static_assert(resolve_api_route("POST", "/v1/chat/completions") == ApiRoute::ChatCompletions);
static_assert(resolve_api_route("GET", "/v1/chat/completions") == ApiRoute::NotFound);

TEST_CASE("api route: every documented method and path reaches its handler") {
    CHECK(resolve_api_route("GET", "/") == ApiRoute::Health);
    CHECK(resolve_api_route("GET", "/health") == ApiRoute::Health);
    CHECK(resolve_api_route("GET", "/v1/models") == ApiRoute::Models);
    CHECK(resolve_api_route("GET", "/api/tags") == ApiRoute::Tags);
    CHECK(resolve_api_route("GET", "/api/version") == ApiRoute::OllamaVersion);
    CHECK(resolve_api_route("POST", "/api/version") == ApiRoute::NotFound);
    CHECK(resolve_api_route("POST", "/api/show") == ApiRoute::OllamaShow);
    CHECK(resolve_api_route("GET", "/api/show") == ApiRoute::NotFound);
    CHECK(resolve_api_route("GET", "/api/catalog") == ApiRoute::Catalog);
    CHECK(resolve_api_route("GET", "/api/ps") == ApiRoute::Ps);
    CHECK(resolve_api_route("POST", "/api/pull") == ApiRoute::Pull);
    CHECK(resolve_api_route("DELETE", "/api/delete") == ApiRoute::Delete);
    CHECK(resolve_api_route("POST", "/api/delete") == ApiRoute::NotFound);
    CHECK(resolve_api_route("POST", "/v1/chat/completions") == ApiRoute::ChatCompletions);
    CHECK(resolve_api_route("POST", "/api/chat") == ApiRoute::OllamaChat);
    CHECK(resolve_api_route("POST", "/api/generate") == ApiRoute::OllamaGenerate);
    CHECK(resolve_api_route("POST", "/api/embed") == ApiRoute::OllamaEmbed);
    CHECK(resolve_api_route("POST", "/api/embeddings") == ApiRoute::OllamaEmbeddings);
    CHECK(resolve_api_route("POST", "/v1/embeddings") == ApiRoute::Embeddings);
    CHECK(resolve_api_route("POST", "/v1/preferences") == ApiRoute::Preferences);
    CHECK(resolve_api_route("GET", "/v1/training/status") == ApiRoute::TrainingStatus);
    CHECK(resolve_api_route("POST", "/v1/images/generations") == ApiRoute::ImagesGenerations);
    CHECK(resolve_api_route("POST", "/v1/audio/transcriptions") == ApiRoute::AudioTranscriptions);
    CHECK(resolve_api_route("GET", "/v1/audio/transcriptions") == ApiRoute::NotFound);
    CHECK(resolve_api_route("POST", "/v1/rerank") == ApiRoute::Rerank);
    CHECK(resolve_api_route("GET", "/v1/rerank") == ApiRoute::NotFound);
    CHECK(resolve_api_route("POST", "/rerank") == ApiRoute::NotFound);
}

TEST_CASE("api route: OPTIONS is the preflight on any path") {
    CHECK(resolve_api_route("OPTIONS", "/v1/chat/completions") == ApiRoute::Preflight);
    CHECK(resolve_api_route("OPTIONS", "/no/such/path") == ApiRoute::Preflight);
    CHECK(resolve_api_route("OPTIONS", "") == ApiRoute::Preflight);
}

TEST_CASE("api route: a known path with another method is not served") {
    for (const xllama::ApiRouteEntry& entry : xllama::kApiRoutes) {
        CAPTURE(entry.path);
        for (const std::string_view other : {"GET", "POST", "DELETE", "HEAD", "PUT"}) {
            if (other != entry.method)
                CHECK(resolve_api_route(other, entry.path) == ApiRoute::NotFound);
        }
    }
}

TEST_CASE("api route: the match is exact") {
    CHECK(resolve_api_route("GET", "/v1/models/") == ApiRoute::NotFound);
    CHECK(resolve_api_route("GET", "/V1/models") == ApiRoute::NotFound);
    CHECK(resolve_api_route("get", "/v1/models") == ApiRoute::NotFound);
    CHECK(resolve_api_route("GET", "/v1/models?x=1") == ApiRoute::NotFound);
    CHECK(resolve_api_route("GET", "/v1") == ApiRoute::NotFound);
    CHECK(resolve_api_route("GET", "") == ApiRoute::NotFound);
    CHECK(resolve_api_route("POST", "/api/chat/") == ApiRoute::NotFound);
    CHECK(resolve_api_route("", "/health") == ApiRoute::NotFound);
}

TEST_CASE("api route: a query string is gone before the route is resolved") {
    const std::string req = "GET /api/ps?verbose=1 HTTP/1.1\r\nHost: xbox\r\n\r\n";
    const xllama::HttpHead head = xllama::parse_http_head(req);
    REQUIRE(head.status == 0);
    CHECK(resolve_api_route(head.method, head.path) == ApiRoute::Ps);
}

TEST_CASE("api route: the table names each method and path once") {
    std::set<std::pair<std::string, std::string>> seen;
    for (const xllama::ApiRouteEntry& entry : xllama::kApiRoutes) {
        CAPTURE(entry.path);
        CHECK(entry.route != ApiRoute::NotFound);
        CHECK(entry.route != ApiRoute::Preflight);
        CHECK(entry.method != "OPTIONS");
        CHECK(seen.emplace(std::string(entry.method), std::string(entry.path)).second);
    }
}

TEST_CASE("api route: the shared handlers take exactly their routes") {
    int chat = 0;
    int embedding = 0;
    for (const xllama::ApiRouteEntry& entry : xllama::kApiRoutes) {
        chat += xllama::api_route_is_chat(entry.route) ? 1 : 0;
        embedding += xllama::api_route_is_embedding(entry.route) ? 1 : 0;
        CHECK_FALSE((xllama::api_route_is_chat(entry.route) &&
                     xllama::api_route_is_embedding(entry.route)));
    }
    CHECK(chat == 3);
    CHECK(embedding == 3);
    CHECK_FALSE(xllama::api_route_is_chat(ApiRoute::NotFound));
    CHECK_FALSE(xllama::api_route_is_embedding(ApiRoute::Preflight));
}
