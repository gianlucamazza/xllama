// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/dialogue.h"

#include <chrono>
#include <cstdlib>
#include <doctest/doctest.h>
#include <stdexcept>

namespace {
using namespace xllama;
using namespace std::chrono_literals;

struct Fake : Session {
    std::atomic<bool> entered{false};
    std::vector<std::string> prompts;
    int context_length() const override {
        return 512;
    }
    int count_tokens(const std::string& p) override {
        return static_cast<int>(p.size());
    }
    InferenceResult generate(const GenerateParams& p) override {
        prompts.push_back(p.prompt);
        if (p.prompt.find("exception") != std::string::npos)
            throw std::runtime_error("decode error");
        if (p.prompt.find("interrupt") != std::string::npos) {
            if (p.prompt.find("decode") != std::string::npos) {
                std::string part = "partial";
                p.on_token(part);
                part.assign("changed");
            }
            entered = true;
            while (!*p.abort_flag)
                std::this_thread::sleep_for(1ms);
            p.on_token("late");
        }
        InferenceResult result;
        result.success = true;
        result.output_text = "reply";
        return result;
    }
};

struct Fixture {
    SessionHub hub;
    Fake* fake;
    Fixture() {
        auto model = std::make_unique<Fake>();
        fake = model.get();
        hub.session = std::move(model);
        hub.model = hub.params.model_path = "fake.gguf";
    }
    void wait_entered() {
        auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!fake->entered && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(1ms);
        REQUIRE(fake->entered.load());
    }
};

DialogueUpdate finish(Dialogue& d, std::chrono::seconds timeout = 5s) {
    auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        auto u = d.poll();
        if (u && u->state != DialogueState::Streaming)
            return *u;
        std::this_thread::sleep_for(1ms);
    }
    throw std::runtime_error("dialogue timeout");
}

TEST_CASE_FIXTURE(Fixture, "dialogue cancels prefill or decode and ignores late tokens") {
    Dialogue d(hub, hub.params, 8);
    REQUIRE(d.start("guard", "first"));
    REQUIRE(finish(d).state == DialogueState::Completed);
    bool stream = false;
    SUBCASE("prefill") {}
    SUBCASE("decode") {
        stream = true;
    }
    auto id = d.start("guard", stream ? "interrupt decode" : "interrupt prefill");
    REQUIRE(id);
    wait_entered();
    CHECK_FALSE(d.start("", "busy"));
    CHECK_FALSE(d.cancel(id - 1));
    if (stream) {
        auto piece = d.poll();
        REQUIRE(piece.has_value());
        CHECK(piece->turn == id);
        CHECK(piece->text == "partial");
    }
    REQUIRE(d.cancel(id));
    CHECK_FALSE(d.start("", "unread"));
    auto end = finish(d);
    CHECK(end.turn == id);
    CHECK(end.state == DialogueState::Cancelled);
    CHECK_FALSE(d.poll().has_value());
    REQUIRE(d.start("guard", "next"));
    CHECK(finish(d).text == "reply");
    CHECK(fake->prompts.back().find("first") != std::string::npos);
    CHECK(fake->prompts.back().find("interrupt") == std::string::npos);
    CHECK(hub.generation == 0);
}

TEST_CASE_FIXTURE(Fixture, "dialogue recovers from errors and trims old turns") {
    Dialogue d(hub, hub.params, 8);
    REQUIRE(d.start("", "exception"));
    CHECK(finish(d).text == "decode error");
    REQUIRE(d.start("", std::string(512, 'x')));
    CHECK(finish(d).state == DialogueState::Failed);
    CHECK(fake->prompts.size() == 1);
    for (int i = 0; i < 10; ++i) {
        REQUIRE(d.start("guard", "question-" + std::to_string(i)));
        REQUIRE(finish(d).state == DialogueState::Completed);
    }
    CHECK(fake->prompts.back().find("question-0") == std::string::npos);
    CHECK(fake->prompts.back().find("question-9") != std::string::npos);
}

TEST_CASE_FIXTURE(Fixture, "dialogue shutdown aborts and joins an active worker") {
    {
        Dialogue d(hub, hub.params, 8);
        REQUIRE(d.start("", "interrupt"));
        wait_entered();
    }
    std::unique_lock lock(hub.mtx, std::try_to_lock);
    CHECK(lock.owns_lock());
}

TEST_CASE("dialogue reports failed load without leaving a resident model") {
    SessionHub hub;
    SessionParams params;
    params.model_path = "missing-dialogue-fixture.gguf";
    Dialogue d(hub, params, 8);
    REQUIRE(d.start("", "hello"));
    CHECK(finish(d).state == DialogueState::Failed);
    CHECK_FALSE(hub.session);
}

TEST_CASE("dialogue generates with an optional local GGUF") {
    const char* model = std::getenv("XLLAMA_TEST_DIALOGUE_MODEL");
    if (!model)
        return;
    SessionHub hub;
    SessionParams params;
    params.model_path = model;
    params.n_ctx = 512;
    params.n_threads = 2;
    Dialogue d(hub, params, 8);
    REQUIRE(d.start("You guard the gate.", "Hello"));
    auto result = finish(d, 120s);
    INFO(result.text);
    CHECK(result.state == DialogueState::Completed);
    CHECK_FALSE(result.text.empty());
}
} // namespace
