// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// api_request_fields.h: the generation fields the LAN routes read from a body.

#include "xllama/api_request_fields.h"

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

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

TEST_CASE("api_request_fields: stream") {
    using xllama::ApiRequestFields;
    CHECK(ApiRequestFields::parse("{}").stream() == false);
    CHECK(ApiRequestFields::parse(R"({"stream":null})").stream() == false);
    CHECK(ApiRequestFields::parse(R"({"stream":true})").stream() == true);
    CHECK(ApiRequestFields::parse(R"({"stream":false})").stream() == false);
    for (const char* body : {R"({"stream":1})", R"({"stream":"true"})", R"({"stream":[]})"}) {
        CAPTURE(body);
        CHECK_FALSE(ApiRequestFields::parse(body).stream());
    }
}

TEST_CASE("api_request_fields: response_format") {
    using Kind = xllama::ResponseFormatDecision::Kind;
    const auto decide = [](const char* body) {
        return ApiRequestFields::parse(body).response_format();
    };
    CHECK(decide(R"({})").kind == Kind::Text);
    CHECK(decide(R"({"response_format":null})").error.empty());
    CHECK(decide(R"({"response_format":{"type":"text"}})").kind == Kind::Text);

    const auto object = decide(R"({"response_format":{"type":"json_object"}})");
    CHECK(object.kind == Kind::JsonObject);
    CHECK(object.schema == R"({"type":"object"})");

    const auto schema = decide(
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"city","strict":true,)"
        R"("description":"ignored","schema":{"type":"object","required":["city"]}}}})");
    REQUIRE_MESSAGE(schema.error.empty(), schema.error);
    CHECK(schema.kind == Kind::JsonSchema);
    CHECK(nlohmann::json::parse(schema.schema) ==
          nlohmann::json::parse(R"({"type":"object","required":["city"]})"));

    const auto no_schema =
        decide(R"({"response_format":{"type":"json_schema","json_schema":{"name":"x"}}})");
    CHECK(std::string(no_schema.code) == "invalid_value");
    CHECK(std::string(no_schema.param) == "response_format.json_schema.schema");
    CHECK(std::string(
              decide(R"({"response_format":{"type":"json_schema","json_schema":{"schema":[]}}})")
                  .param) == "response_format.json_schema.schema");
    CHECK(std::string(decide(R"({"response_format":{"type":"json_schema","json_schema":)"
                             R"({"schema":{},"strict":"yes"}}})")
                          .param) == "response_format.json_schema.strict");
    CHECK(std::string(decide(R"({"response_format":{"type":"json_schema"}})").param) ==
          "response_format.json_schema");

    for (const char* body :
         {R"({"response_format":{"type":"text","json_schema":{}}})",
          R"({"response_format":{"type":1}})", R"({"response_format":{}})",
          R"({"response_format":"text"})", R"({"response_format":{"type":"xml"}})"}) {
        CAPTURE(body);
        const auto d = decide(body);
        CHECK(std::string(d.code) == "unsupported_response_format");
        CHECK(std::string(d.param) == "response_format");
    }
}

TEST_CASE("api_request_fields: OpenAI fields this server cannot honour") {
    const auto field = [](const char* body) -> std::string {
        const char* f = ApiRequestFields::parse(body).unsupported_generation_field();
        return f ? f : "";
    };
    // Defaults and null are accepted.
    CHECK(field("{}").empty());
    CHECK(field(R"({"n":1,"logprobs":false,"top_logprobs":0,"presence_penalty":0,
        "frequency_penalty":0,"reasoning_budget_tokens":null})")
              .empty());
    CHECK(field(R"({"n":2})") == "n");
    CHECK(field(R"({"logprobs":true})") == "logprobs");
    CHECK(field(R"({"presence_penalty":0.5})") == "presence_penalty");
    // A string never matches a default.
    CHECK(field(R"({"n":"1"})") == "n");
    CHECK(field(R"({"max_reasoning_tokens":0})") == "max_reasoning_tokens");
    // #680: accepted here, validated by decide_reasoning (reasoning_control.h).
    CHECK(field(R"({"reasoning_budget_tokens":512,"thinking_budget_tokens":512})").empty());
}

TEST_CASE("api_request_fields: stream_options") {
    using xllama::ApiStreamUsage;
    const auto usage = [](const char* body, bool stream) {
        return ApiRequestFields::parse(body).stream_usage(stream);
    };
    CHECK(usage("{}", true) == ApiStreamUsage::Legacy);
    CHECK(usage("{}", false) == ApiStreamUsage::Legacy);
    CHECK(usage(R"({"stream_options":null})", false) == ApiStreamUsage::Legacy);
    CHECK(usage(R"({"stream_options":{}})", true) == ApiStreamUsage::Legacy);
    CHECK(usage(R"({"stream_options":{"include_obfuscation":false}})", true) ==
          ApiStreamUsage::Legacy);
    CHECK(usage(R"({"stream_options":{"include_usage":true}})", true) == ApiStreamUsage::Separate);
    CHECK(usage(R"({"stream_options":{"include_usage":false}})", true) == ApiStreamUsage::Omit);
    // Refused: options on a non-streamed reply, a non-object, a non-boolean flag.
    CHECK_FALSE(usage(R"({"stream_options":{"include_usage":true}})", false));
    CHECK_FALSE(usage(R"({"stream_options":true})", true));
    CHECK_FALSE(usage(R"({"stream_options":{"include_usage":null}})", true));
    CHECK_FALSE(usage(R"({"stream_options":{"include_usage":1}})", true));
}
