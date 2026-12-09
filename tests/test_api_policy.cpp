// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/api_policy.h"

#include <cmath>
#include <limits>

// F01: the audit sent max_tokens -1, 1.5 and 2147483647 and got 200 for all three.

TEST_CASE("validate_max_tokens: whole numbers from 1 to n_ctx - 1") {
    using xllama::validate_max_tokens;
    CHECK(validate_max_tokens("max_tokens", 1, 2048).value == 1);
    CHECK(validate_max_tokens("max_tokens", 2047, 2048).value == 2047);
    CHECK(validate_max_tokens("max_tokens", 2047, 2048).error.empty());

    CHECK(validate_max_tokens("max_tokens", -1, 2048).error == "max_tokens must be at least 1");
    CHECK(validate_max_tokens("max_tokens", 0, 2048).error == "max_tokens must be at least 1");
    CHECK(validate_max_tokens("max_tokens", 1.5, 2048).error ==
          "max_tokens must be a whole number");
    CHECK(validate_max_tokens("max_completion_tokens", 2147483647.0, 2048).error ==
          "max_completion_tokens must be less than the model context (n_ctx 2048)");
    CHECK(validate_max_tokens("max_tokens", 2048, 2048).error ==
          "max_tokens must be less than the model context (n_ctx 2048)");
    CHECK_FALSE(validate_max_tokens("max_tokens", std::numeric_limits<double>::infinity(), 2048)
                    .error.empty());
    CHECK_FALSE(validate_max_tokens("max_tokens", std::nan(""), 2048).error.empty());
}

TEST_CASE("validate_api_number: range before any cast") {
    using xllama::validate_api_number;
    CHECK(validate_api_number("temperature", 0.7, 0, 2, false).empty());
    CHECK(validate_api_number("temperature", 2.5, 0, 2, false) ==
          "temperature must be between 0 and 2");
    CHECK(validate_api_number("top_p", -0.1, 0, 1, false) == "top_p must be between 0 and 1");
    CHECK(validate_api_number("seed", 42, -2147483648.0, 4294967295.0, true).empty());
    CHECK(validate_api_number("seed", -1, -2147483648.0, 4294967295.0, true).empty());
    CHECK(validate_api_number("seed", 1.5, -2147483648.0, 4294967295.0, true) ==
          "seed must be a whole number");
    CHECK(validate_api_number("seed", 1e20, -2147483648.0, 4294967295.0, true) ==
          "seed must be between -2147483648 and 4294967295");
    CHECK(validate_api_number("temperature", std::nan(""), 0, 2, false) ==
          "temperature must be a finite number");
}

TEST_CASE("decide_response_format: text, a JSON object or a JSON schema (#1169)") {
    using Kind = xllama::ApiResponseFormat::Kind;
    using Member = xllama::ApiResponseFormat::Member;
    using Out = xllama::ResponseFormatDecision::Kind;
    const auto object = [](std::size_t members, const char* type) {
        xllama::ApiResponseFormat f;
        f.kind = Kind::Object;
        f.members = members;
        f.type_is_string = true;
        f.type = type;
        return f;
    };
    xllama::ApiResponseFormat f;
    CHECK(xllama::decide_response_format(f).kind == Out::Text); // absent
    f.kind = Kind::Null;                                        // OpenAI's "not given"
    CHECK(xllama::decide_response_format(f).kind == Out::Text);
    CHECK(xllama::decide_response_format(object(1, "text")).error.empty());

    // A schema next to "text" would be a constraint silently dropped.
    auto d = xllama::decide_response_format(object(2, "text"));
    CHECK(std::string(d.code) == "unsupported_response_format");
    CHECK(std::string(d.param) == "response_format");

    d = xllama::decide_response_format(object(1, "json_object"));
    CHECK(d.kind == Out::JsonObject);
    CHECK(d.json());
    CHECK(d.schema == xllama::kJsonObjectSchema);
    CHECK_FALSE(xllama::decide_response_format(object(2, "json_object")).error.empty());

    f = object(2, "json_schema");
    f.json_schema = Member::Object;
    f.schema = Member::Object;
    f.schema_text = R"({"type":"object"})";
    d = xllama::decide_response_format(f);
    CHECK(d.kind == Out::JsonSchema);
    CHECK(d.schema == f.schema_text);

    SUBCASE("json_schema needs a schema object") {
        auto g = f;
        g.schema = Member::Absent;
        d = xllama::decide_response_format(g);
        CHECK(std::string(d.code) == "invalid_value");
        CHECK(std::string(d.param) == "response_format.json_schema.schema");
        g.schema = Member::Other;
        CHECK(std::string(xllama::decide_response_format(g).param) ==
              "response_format.json_schema.schema");
        g = f;
        g.json_schema = Member::Absent;
        g.members = 1;
        CHECK(std::string(xllama::decide_response_format(g).param) ==
              "response_format.json_schema");
    }
    SUBCASE("name is a string and strict a boolean when present") {
        auto g = f;
        g.name_not_string = true;
        CHECK(std::string(xllama::decide_response_format(g).param) ==
              "response_format.json_schema.name");
        g = f;
        g.strict_not_bool = true;
        CHECK(std::string(xllama::decide_response_format(g).param) ==
              "response_format.json_schema.strict");
    }
    SUBCASE("any other type or shape stays unsupported") {
        for (const auto& bad : {object(1, "xml"), object(0, "")}) {
            d = xllama::decide_response_format(bad);
            CHECK(std::string(d.code) == "unsupported_response_format");
            CHECK(d.kind == Out::Text);
        }
        auto g = object(1, "text");
        g.type_is_string = false; // type is not a string
        CHECK(std::string(xllama::decide_response_format(g).code) == "unsupported_response_format");
        g.kind = Kind::Other; // "text" as a bare string, a number, an array
        CHECK(std::string(xllama::decide_response_format(g).code) == "unsupported_response_format");
    }
}

TEST_CASE("a tool proposal and a JSON response format are refused together (#1169)") {
    using D = xllama::ApiToolDisposition;
    xllama::ResponseFormatDecision json;
    json.kind = xllama::ResponseFormatDecision::Kind::JsonObject;
    CHECK(std::string(xllama::response_format_tools_conflict(json, D::Proposal)) ==
          "response_format json_object/json_schema cannot be combined with tools");
    CHECK(std::string(xllama::response_format_tools_conflict(json, D::Legacy)) ==
          xllama::kResponseFormatToolsError);
    // tool_choice none and tools: [] are plain chat: the format applies.
    CHECK(std::string(xllama::response_format_tools_conflict(json, D::None)).empty());
    CHECK(std::string(
              xllama::response_format_tools_conflict(xllama::ResponseFormatDecision{}, D::Proposal))
              .empty());
}

TEST_CASE("OpenAI generation fields preserve typed defaults and name unsupported requests") {
    using Value = xllama::ApiGenerationValue;
    const auto check = [](const char* key, Value value) {
        const char* error =
            xllama::unsupported_openai_generation_field([&](const char* name) -> Value {
                return std::string(name) == key ? value : Value{nullptr};
            });
        return std::string(error ? error : "");
    };
    // #680: the budget fields are reasoning_control.h's to validate; only the
    // unsettled max_reasoning_tokens is refused here.
    for (const char* key : {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
        CHECK(check(key, nullptr).empty());
        CHECK(check(key, 32.0).empty());
    }
    const std::string key = "max_reasoning_tokens";
    CHECK(check(key.c_str(), nullptr).empty());
    CHECK(check(key.c_str(), 0.0) == key);
    CHECK(check(key.c_str(), 32.0) == key);
    CHECK(check(key.c_str(), false) == key);
    CHECK(check(key.c_str(), std::monostate{}) == key);
    CHECK(check("n", 1.0).empty());
    CHECK(check("n", 2.0) == "n");
    CHECK(check("n", true) == "n");
    CHECK(check("logprobs", false).empty());
    CHECK(check("logprobs", true) == "logprobs");
    CHECK(check("logprobs", 0.0) == "logprobs");
    for (const char* key : {"top_logprobs", "presence_penalty", "frequency_penalty"}) {
        CHECK(check(key, -0.0).empty());
        CHECK(check(key, 0.5) == key);
        CHECK(check(key, false) == key);
    }
    for (const char* key :
         {"n", "logprobs", "top_logprobs", "presence_penalty", "frequency_penalty"}) {
        CHECK(check(key, nullptr).empty());
        CHECK(check(key, std::monostate{}) == key);
    }
}
