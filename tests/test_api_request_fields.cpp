// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// api_request_fields.h: the generation fields the LAN routes read from a body.

#include "xllama/api_request_fields.h"

#include <doctest/doctest.h>

#include <optional>
#include <string>
#include <vector>

using xllama::ApiRequestFields;

namespace {
struct Sampled {
    float temperature = -1;
    float top_p = -1;
    int top_k = -1;
    float repetition_penalty = -1;
    uint32_t seed = 0;
};
} // namespace

TEST_CASE("api_request_fields: a body that is not an object reads as absent") {
    for (const char* body : {"", "not json", "[1,2]", "\"text\"", "{\"model\":"}) {
        const ApiRequestFields f = ApiRequestFields::parse(body);
        CHECK_FALSE(f.ok());
        CHECK(f.type_error().empty());
        CHECK(f.model().empty());
        CHECK(f.max_tokens(4096).value == xllama::default_max_tokens(4096));
        std::optional<int> ctx;
        CHECK(f.context_override(4096, ctx).empty());
        CHECK_FALSE(ctx);
        CHECK_FALSE(f.numbers()("temperature"));
    }
}

TEST_CASE("api_request_fields: model") {
    CHECK(ApiRequestFields::parse(R"({"model":"lfm25-350m"})").model() == "lfm25-350m");
    CHECK(ApiRequestFields::parse(R"({})").model().empty());
    CHECK(ApiRequestFields::parse(R"({"model":null})").model().empty());
    const ApiRequestFields wrong = ApiRequestFields::parse(R"({"model":7})");
    CHECK(wrong.model().empty());
    CHECK(wrong.type_error() == "model must be a string");
}

TEST_CASE("api_request_fields: reply limit") {
    SUBCASE("absent or null takes the default") {
        CHECK(ApiRequestFields::parse("{}").max_tokens(4096).value == 512);
        CHECK(ApiRequestFields::parse("{}").max_tokens(512).value == 256);
        CHECK(ApiRequestFields::parse(R"({"max_tokens":null})").max_tokens(4096).value == 512);
    }
    SUBCASE("max_completion_tokens wins over max_tokens") {
        const auto f = ApiRequestFields::parse(R"({"max_completion_tokens":32,"max_tokens":64})");
        CHECK(f.max_tokens(4096).value == 32);
    }
    SUBCASE("validated against the context") {
        CHECK(ApiRequestFields::parse(R"({"max_tokens":100})").max_tokens(4096).value == 100);
        CHECK(ApiRequestFields::parse(R"({"max_tokens":4096})").max_tokens(4096).error ==
              "max_tokens must be less than the model context (n_ctx 4096)");
        CHECK(ApiRequestFields::parse(R"({"max_tokens":1.5})").max_tokens(4096).error ==
              "max_tokens must be a whole number");
        CHECK(ApiRequestFields::parse(R"({"max_tokens":0})").max_tokens(4096).error ==
              "max_tokens must be at least 1");
    }
    SUBCASE("a native request names options.num_predict") {
        CHECK(ApiRequestFields::parse(R"({"max_tokens":0})").max_tokens(4096, true).error ==
              "options.num_predict must be at least 1");
    }
    SUBCASE("wrong type is a client error, not an exception") {
        const auto f = ApiRequestFields::parse(R"({"max_tokens":"10"})");
        CHECK(f.max_tokens(4096).error == "max_tokens must be a number");
        CHECK(f.type_error() == "max_tokens must be a number");
    }
}

TEST_CASE("api_request_fields: options.num_ctx") {
    std::optional<int> ctx;
    CHECK(ApiRequestFields::parse(R"({"options":{"num_ctx":1024}})")
              .context_override(4096, ctx)
              .empty());
    CHECK(ctx == 1024);
    CHECK(ApiRequestFields::parse(R"({"options":{"num_ctx":8192}})").context_override(4096, ctx) ==
          "options.num_ctx must be between 32 and 4096");
    CHECK_FALSE(ctx);
    CHECK(ApiRequestFields::parse(R"({"options":{}})").context_override(4096, ctx).empty());
    CHECK_FALSE(ctx);
    CHECK(ApiRequestFields::parse(R"({"options":null})").context_override(4096, ctx).empty());
    CHECK(ApiRequestFields::parse(R"({"options":[1]})").context_override(4096, ctx) ==
          "options must be an object");
    CHECK(
        ApiRequestFields::parse(R"({"options":{"num_ctx":"1024"}})").context_override(4096, ctx) ==
        "options.num_ctx must be an integer");
    CHECK(ApiRequestFields::parse(R"({"options":{"num_ctx":"1024"}})").type_error() ==
          "options.num_ctx must be an integer");
}

TEST_CASE("api_request_fields: sampling numbers feed the sampling table") {
    const auto f = ApiRequestFields::parse(
        R"({"temperature":0.5,"top_k":40,"repeat_penalty":1.1,"seed":7,"top_p":null})");
    CHECK(f.type_error().empty());
    const xllama::ApiNumberLookup get = f.numbers();
    CHECK(xllama::validate_api_sampling(get).empty());
    Sampled s;
    xllama::apply_api_sampling(get, s);
    CHECK(s.temperature == doctest::Approx(0.5f));
    CHECK(s.top_k == 40);
    CHECK(s.repetition_penalty == doctest::Approx(1.1f));
    CHECK(s.seed == 7u);
    CHECK(s.top_p == -1); // null leaves the model's value

    CHECK(ApiRequestFields::parse(R"({"temperature":"hot"})").type_error() ==
          "temperature must be a number");
    CHECK(ApiRequestFields::parse(R"({"repeat_penalty":true})").type_error() ==
          "repeat_penalty must be a number");
    CHECK(
        xllama::validate_api_sampling(ApiRequestFields::parse(R"({"temperature":3})").numbers()) ==
        "temperature must be between 0 and 2");
}

TEST_CASE("api_request_fields: the lookup outlives the fields object") {
    xllama::ApiNumberLookup get;
    {
        const auto f = ApiRequestFields::parse(R"({"seed":3})");
        get = f.numbers();
    }
    CHECK(get("seed") == 3.0);
}

TEST_CASE("api_request_fields: stop") {
    std::vector<std::string> stops{"<|im_end|>"};
    ApiRequestFields::parse(R"({"stop":"END"})").append_stops(stops);
    CHECK(stops == std::vector<std::string>{"<|im_end|>", "END"});

    stops.clear();
    ApiRequestFields::parse(R"({"stop":["a","b"]})").append_stops(stops);
    CHECK(stops == std::vector<std::string>{"a", "b"});

    stops.clear();
    ApiRequestFields::parse(R"({"stop":null})").append_stops(stops);
    CHECK(stops.empty());

    CHECK(ApiRequestFields::parse(R"({"stop":["a",1]})").type_error() ==
          "stop must be a string or an array of strings");
    CHECK(ApiRequestFields::parse(R"({"stop":5})").type_error() ==
          "stop must be a string or an array of strings");
}
