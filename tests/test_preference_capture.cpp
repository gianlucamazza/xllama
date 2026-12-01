// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/preference_capture.h"

#include "test_tmpdir.h"
#include <algorithm>
#include <doctest/doctest.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

TEST_CASE("preference_label_valid accepts known labels") {
    CHECK(xllama::preference_label_valid("like"));
    CHECK(xllama::preference_label_valid("dislike"));
    CHECK(xllama::preference_label_valid("correction"));
    CHECK(xllama::preference_label_valid("implicit"));
    CHECK_FALSE(xllama::preference_label_valid("meh"));
    CHECK_FALSE(xllama::preference_label_valid(""));
}

TEST_CASE("format_preference_sample_jsonl shapes a JSONL line") {
    std::vector<std::pair<std::string, std::string>> msgs = {
        {"user", "hello \"world\""},
        {"assistant", "hi\nthere"},
    };
    const std::string line = xllama::format_preference_sample_jsonl(
        xllama::SampleOrigin::Gui, "like", msgs, {}, "2026-07-17T00:00:00Z");
    REQUIRE(!line.empty());
    CHECK(line.find("\"origin\":\"gui\"") != std::string::npos);
    CHECK(line.find("\"label\":\"like\"") != std::string::npos);
    CHECK(line.find("\"ts\":\"2026-07-17T00:00:00Z\"") != std::string::npos);
    CHECK(line.find("hello \\\"world\\\"") != std::string::npos);
    CHECK(line.find("hi\\nthere") != std::string::npos);
    CHECK(line.front() == '{');
    CHECK(line.back() == '}');
}

TEST_CASE("format_preference_sample_jsonl rejects empty messages") {
    CHECK(xllama::format_preference_sample_jsonl(xllama::SampleOrigin::Gui, "like", {}).empty());
}

TEST_CASE("correction requires and escapes a preferred answer") {
    const auto messages =
        std::vector<std::pair<std::string, std::string>>{{"user", "a"}, {"assistant", "b"}};
    CHECK(xllama::format_preference_sample_jsonl(xllama::SampleOrigin::Gui, "correction", messages)
              .empty());
    CHECK(xllama::format_preference_sample_jsonl(xllama::SampleOrigin::Gui, "correction", messages,
                                                 " \t\n")
              .empty());
    const auto line = xllama::format_preference_sample_jsonl(
        xllama::SampleOrigin::Lan, "correction", messages, "better \"answer\"", "t");
    REQUIRE(!line.empty());
    CHECK(line.find("\"label\":\"correction\"") != std::string::npos);
    CHECK(line.find("\"preferred_assistant\":\"better \\\"answer\\\"\"") != std::string::npos);
}

TEST_CASE("append_preference_sample_file writes and appends") {
    const TestTmpDir tmp;
    const auto path = tmp.path / "samples.jsonl";
    const auto line1 = xllama::format_preference_sample_jsonl(
        xllama::SampleOrigin::Gui, "like", {{"user", "a"}, {"assistant", "b"}}, {}, "t1");
    const auto line2 = xllama::format_preference_sample_jsonl(
        xllama::SampleOrigin::Gui, "dislike", {{"user", "c"}, {"assistant", "d"}}, {}, "t2");
    CHECK(xllama::append_preference_sample_file(path.string(), line1));
    CHECK(xllama::append_preference_sample_file(path.string(), line2));
    std::ifstream in(path);
    std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(all.find("\"label\":\"like\"") != std::string::npos);
    CHECK(all.find("\"label\":\"dislike\"") != std::string::npos);
    // two lines
    const auto n = std::count(all.begin(), all.end(), '\n');
    CHECK(n >= 2);
}

TEST_CASE("preference_sample_origin: gui only when the line itself says so") {
    using xllama::SampleOrigin;
    const std::vector<std::pair<std::string, std::string>> turn = {{"user", "a"},
                                                                   {"assistant", "b"}};
    CHECK(std::string(xllama::sample_origin_name(SampleOrigin::Gui)) == "gui");
    CHECK(std::string(xllama::sample_origin_name(SampleOrigin::Lan)) == "lan");
    CHECK(xllama::preference_sample_origin(xllama::format_preference_sample_jsonl(
              SampleOrigin::Gui, "like", turn)) == SampleOrigin::Gui);
    CHECK(xllama::preference_sample_origin(xllama::format_preference_sample_jsonl(
              SampleOrigin::Lan, "like", turn)) == SampleOrigin::Lan);

    // A line written before origins were recorded, an unknown value, a wrong
    // type and a line that is not JSON are all the less trusted origin.
    CHECK(xllama::preference_sample_origin(R"({"label":"like","messages":[]})") ==
          SampleOrigin::Lan);
    CHECK(xllama::preference_sample_origin(R"({"origin":"pad","label":"like"})") ==
          SampleOrigin::Lan);
    CHECK(xllama::preference_sample_origin(R"({"origin":1,"label":"like"})") == SampleOrigin::Lan);
    CHECK(xllama::preference_sample_origin("not json") == SampleOrigin::Lan);
    CHECK(xllama::preference_sample_origin("") == SampleOrigin::Lan);

    // A LAN sender chooses the message text, not the origin: text that spells
    // the key, and a nested object that carries it, do not make a pad sample.
    const std::string spoofed = xllama::format_preference_sample_jsonl(
        SampleOrigin::Lan, "correction",
        {{"user", R"("origin":"gui")"}, {"assistant", R"({"origin":"gui"})"}},
        R"(","origin":"gui","x":")");
    REQUIRE(!spoofed.empty());
    CHECK(xllama::preference_sample_origin(spoofed) == SampleOrigin::Lan);
    CHECK(xllama::preference_sample_origin(
              R"({"label":"like","messages":[{"origin":"gui"}],"meta":{"origin":"gui"}})") ==
          SampleOrigin::Lan);
}
