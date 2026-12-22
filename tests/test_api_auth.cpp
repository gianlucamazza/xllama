// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/api_auth.h"
#include "xllama/api_discovery.h"
#include "xllama/http_framing.h"

#include "test_tmpdir.h"

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>

using nlohmann::json;
using xllama::ApiAuthResult;
using xllama::ApiRoute;
using xllama::ApiTokenPolicy;

namespace {
constexpr const char* kToken = "0123456789abcdef0123456789abcdef";

ApiTokenPolicy on() {
    return xllama::api_token_policy(true, kToken);
}
} // namespace

TEST_CASE("api_token_policy: no file is no token, a file holds exactly one (#968)") {
    CHECK(xllama::api_token_policy(false, "").state == ApiTokenPolicy::State::Off);
    // Without the file any text is ignored: the file decides, not its content.
    CHECK(xllama::api_token_policy(false, kToken).state == ApiTokenPolicy::State::Off);

    const auto policy =
        xllama::api_token_policy(true, std::string("# set 2026-12-09\r\n\r\n  ") + kToken + "\r\n");
    REQUIRE(policy.state == ApiTokenPolicy::State::On);
    CHECK(policy.token == kToken);
    CHECK(xllama::api_token_policy(true, "AbC-._~+/0123456789==").state ==
          ApiTokenPolicy::State::On);

    SUBCASE("a present file without one valid token fails closed") {
        for (const char* text :
             {"", "\n# only a comment\n", "short-token", "0123456789abcde", // 15 characters
              "0123456789abcdef 0123", "0123456789abcdef\n0123456789abcdef", "0123456789abcdef=x",
              "=0123456789abcdef", "0123456789\"abcdef"}) {
            CAPTURE(text);
            const auto p = xllama::api_token_policy(true, text);
            CHECK(p.state == ApiTokenPolicy::State::Invalid);
            CHECK(p.token.empty());
            CHECK_FALSE(p.error.empty());
        }
        CHECK(xllama::api_token_policy(true, "0123456789abcdef").state ==
              ApiTokenPolicy::State::On); // 16, the floor
    }
}

TEST_CASE("api_route_open: discovery only; every other route needs the token (#968)") {
    for (const ApiRoute open : {ApiRoute::Preflight, ApiRoute::Health, ApiRoute::Models,
                                ApiRoute::Tags, ApiRoute::OllamaVersion})
        CHECK(xllama::api_route_open(open));
    for (const auto& entry : xllama::kApiRoutes) {
        CAPTURE(entry.path);
        const bool discovery = entry.path == "/" || entry.path == "/health" ||
                               entry.path == "/v1/models" || entry.path == "/api/tags" ||
                               entry.path == "/api/version";
        CHECK(xllama::api_route_open(entry.route) == discovery);
    }
    CHECK_FALSE(xllama::api_route_open(ApiRoute::NotFound)); // an unknown path too
}

TEST_CASE("api_authorize: Bearer token on protected routes (#968)") {
    const auto policy = on();
    const auto authorize = [&](const char* header) {
        return xllama::api_authorize(policy, ApiRoute::ChatCompletions, header != nullptr,
                                     header ? header : "");
    };
    CHECK(authorize((std::string("Bearer ") + kToken).c_str()) == ApiAuthResult::Allowed);
    CHECK(authorize((std::string("bearer  ") + kToken + " ").c_str()) == ApiAuthResult::Allowed);
    CHECK(authorize(nullptr) == ApiAuthResult::Missing);
    CHECK(authorize("") == ApiAuthResult::Missing);
    CHECK(authorize(kToken) == ApiAuthResult::Missing); // no scheme
    CHECK(authorize((std::string("Basic ") + kToken).c_str()) == ApiAuthResult::Missing);
    CHECK(authorize("Bearer ") == ApiAuthResult::Missing);
    CHECK(authorize("Bearer 0123456789abcdef0123456789abcdee") == ApiAuthResult::Wrong);
    CHECK(authorize("Bearer 0123456789abcdef0123456789abcdef0") == ApiAuthResult::Wrong);
    CHECK(authorize("Bearer 0123456789abcdef") == ApiAuthResult::Wrong); // a prefix

    // Discovery stays open with a token set, with or without a header.
    CHECK(xllama::api_authorize(policy, ApiRoute::Health, false, "") == ApiAuthResult::Allowed);
    CHECK(xllama::api_authorize(policy, ApiRoute::Models, true, "Bearer nope") ==
          ApiAuthResult::Allowed);
    CHECK(xllama::api_authorize(policy, ApiRoute::Pull, false, "") == ApiAuthResult::Missing);

    // No file: everything as before, a header or not.
    CHECK(xllama::api_authorize({}, ApiRoute::Pull, false, "") == ApiAuthResult::Allowed);
    CHECK(xllama::api_authorize({}, ApiRoute::Pull, true, "Bearer x") == ApiAuthResult::Allowed);

    // An invalid file: discovery only, even with what would have been the token.
    const auto broken = xllama::api_token_policy(true, "short");
    CHECK(xllama::api_authorize(broken, ApiRoute::Pull, true, "Bearer short") ==
          ApiAuthResult::PolicyInvalid);
    CHECK(xllama::api_authorize(broken, ApiRoute::Health, false, "") == ApiAuthResult::Allowed);
}

TEST_CASE("api_auth_refusal_json: the route family's error shape, never the token (#968)") {
    const json openai =
        json::parse(xllama::api_auth_refusal_json(ApiAuthResult::Missing, "/v1/chat/completions"));
    CHECK(openai["error"]["code"] == "invalid_api_key");
    CHECK(openai["error"]["message"].get<std::string>().find("Bearer") != std::string::npos);
    const json native =
        json::parse(xllama::api_auth_refusal_json(ApiAuthResult::Wrong, "/api/chat"));
    CHECK(native["error"] == "invalid API token");
    CHECK(json::parse(xllama::api_auth_refusal_json(ApiAuthResult::PolicyInvalid,
                                                    "/v1/rerank"))["error"]["message"]
              .get<std::string>()
              .find("api-token.txt") != std::string::npos);

    const auto policy = on();
    const std::string line = xllama::describe_api_token_policy(policy);
    CHECK(line.find(kToken) == std::string::npos);
    CHECK(line.find("32-character") != std::string::npos);
    CHECK(xllama::describe_api_token_policy({}).find("off") != std::string::npos);
    CHECK(xllama::describe_api_token_policy(xllama::api_token_policy(true, "")).find("invalid") !=
          std::string::npos);
}

TEST_CASE("the 401 reply and the Authorization header (#968)") {
    const std::string reply = xllama::http_unauthorized_response(R"({"error":"x"})");
    CHECK(reply.rfind("HTTP/1.1 401 Unauthorized\r\n", 0) == 0);
    CHECK(reply.find("\r\nWWW-Authenticate: Bearer\r\n") != std::string::npos);
    CHECK(reply.find("\r\nContent-Length: 13\r\n") != std::string::npos);

    const auto head = xllama::parse_http_head(
        "GET /api/ps HTTP/1.1\r\nHost: x\r\nauthorization: Bearer abc\r\n\r\n");
    REQUIRE(head.status == 0);
    CHECK(head.has_authorization);
    CHECK(head.authorization == "Bearer abc");
    CHECK_FALSE(xllama::parse_http_head("GET / HTTP/1.1\r\nHost: x\r\n\r\n").has_authorization);
    CHECK(xllama::parse_http_head("GET / HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer a\r\n"
                                  "Authorization: Bearer b\r\n\r\n")
              .status == 400);

    xllama::ApiCapabilities caps;
    caps.api_token = true;
    const json health = json::parse(xllama::health_json("1", caps, "", true));
    CHECK(health["capabilities"]["api_token"] == true);
    CHECK(health["token_required"] == true);
    CHECK(json::parse(xllama::health_json("1", caps, ""))["token_required"] == false);
    CHECK(xllama::build_api_capabilities().api_token);
}

TEST_CASE("a generated token: 160 bits, grouped Crockford base32, read back as is (#1195)") {
    std::array<std::uint8_t, xllama::kApiTokenRandomBytes> zeros{};
    CHECK(xllama::format_generated_api_token(zeros) == "0000-0000-0000-0000-0000-0000-0000-0000");
    std::array<std::uint8_t, xllama::kApiTokenRandomBytes> ones{};
    ones.fill(0xFF);
    CHECK(xllama::format_generated_api_token(ones) == "ZZZZ-ZZZZ-ZZZZ-ZZZZ-ZZZZ-ZZZZ-ZZZZ-ZZZZ");

    // Five bytes are eight characters: 0x00 0x44 0x32 0x14 0xC7 is 0..31 in
    // 5-bit steps 0,1,2,3,4,5,6,7 (RFC 4648 test-vector layout).
    std::array<std::uint8_t, xllama::kApiTokenRandomBytes> steps{};
    const std::uint8_t pattern[5] = {0x00, 0x44, 0x32, 0x14, 0xC7};
    for (std::size_t i = 0; i < steps.size(); ++i)
        steps[i] = pattern[i % 5];
    const std::string token = xllama::format_generated_api_token(steps);
    CHECK(token == "0123-4567-0123-4567-0123-4567-0123-4567");

    std::array<std::uint8_t, xllama::kApiTokenRandomBytes> mixed{};
    for (std::size_t i = 0; i < mixed.size(); ++i)
        mixed[i] = static_cast<std::uint8_t>(i * 37 + 11);
    const std::string made = xllama::format_generated_api_token(mixed);
    CHECK(made.size() == 39); // 32 characters + 7 hyphens
    for (std::size_t i = 0; i < made.size(); ++i) {
        const char c = made[i];
        if ((i + 1) % 5 == 0) {
            CHECK(c == '-');
            continue;
        }
        const bool crockford = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z');
        CHECK(crockford);
        CHECK(c != 'I');
        CHECK(c != 'L');
        CHECK(c != 'O');
        CHECK(c != 'U');
    }

    const ApiTokenPolicy policy = xllama::api_token_policy(true, xllama::api_token_file_text(made));
    REQUIRE(policy.state == ApiTokenPolicy::State::On);
    CHECK(policy.token == made);
    CHECK(xllama::api_authorize(policy, ApiRoute::Ps, true, "Bearer " + made) ==
          ApiAuthResult::Allowed);
}

TEST_CASE("the Settings token line names the state, never the token (#1195)") {
    CHECK(xllama::api_token_settings_status({}).find("off") != std::string::npos);
    const std::string on_line = xllama::api_token_settings_status(on());
    CHECK(on_line.find("on") != std::string::npos);
    CHECK(on_line.find(kToken) == std::string::npos);
    const std::string bad = xllama::api_token_settings_status(xllama::api_token_policy(true, "x"));
    CHECK(bad.find("invalid") != std::string::npos);
    CHECK(bad.find("remove") != std::string::npos);
}

TEST_CASE("the token file: absent is off, unreadable is invalid, a write replaces it (#1195)") {
    namespace fs = std::filesystem;
    const TestTmpDir tmp;
    const fs::path& dir = tmp.path;
    const std::string name = (dir / "api-token.txt").string();

    CHECK(xllama::read_api_token_policy(name).state == ApiTokenPolicy::State::Off);
    CHECK(xllama::remove_api_token_file(name)); // nothing to remove is success

    const std::string first = "0000-1111-2222-3333-4444-5555-6666-7777";
    REQUIRE(xllama::write_api_token_file(first, name));
    CHECK_FALSE(fs::exists(name + ".part"));
    ApiTokenPolicy policy = xllama::read_api_token_policy(name);
    REQUIRE(policy.state == ApiTokenPolicy::State::On);
    CHECK(policy.token == first);

    const std::string second = "8888-9999-AAAA-BBBB-CCCC-DDDD-EEEE-FFFF";
    REQUIRE(xllama::write_api_token_file(second, name));
    CHECK(xllama::read_api_token_policy(name).token == second);

    // A path that exists but is not a readable file (a directory here) must not
    // read as "no token": that would open the API.
    const std::string blocked = (dir / "blocked").string();
    fs::create_directories(blocked);
    const ApiTokenPolicy unreadable = xllama::read_api_token_policy(blocked);
    CHECK(unreadable.state == ApiTokenPolicy::State::Invalid);
    CHECK(unreadable.error.find("could not be read") != std::string::npos);

    // A failed write (the .part path is a directory) leaves the old token.
    fs::create_directories(name + ".part");
    CHECK_FALSE(xllama::write_api_token_file(first, name));
    CHECK(xllama::read_api_token_policy(name).token == second);
    fs::remove_all(name + ".part");

    CHECK(xllama::remove_api_token_file(name));
    CHECK(xllama::read_api_token_policy(name).state == ApiTokenPolicy::State::Off);
}
