// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/chat_turn_outcome.h"
#include "xllama/prompt_budget.h"

#include <doctest/doctest.h>

using xllama::chat_turn_outcome;
using xllama::TurnStatusKind;

TEST_CASE("chat_turn_outcome: a completed turn is Done and keeps the message") {
    const auto o = chat_turn_outcome(true, false, false, false, true, "");
    CHECK(o.status == "Done");
    CHECK(o.kind == TurnStatusKind::Success);
    CHECK_FALSE(o.withdraw_message);
}

TEST_CASE("chat_turn_outcome: reasoning that used the whole budget is not an error") {
    const auto o = chat_turn_outcome(true, false, true, false, true, "");
    CHECK(o.status == "Reasoning cut off — raise Max new tokens");
    CHECK(o.kind == TurnStatusKind::Info);
    CHECK_FALSE(o.withdraw_message);
}

TEST_CASE("chat_turn_outcome: a cancel keeps the message even with no output") {
    const auto o = chat_turn_outcome(false, true, false, false, false, "aborted during prefill");
    CHECK(o.status == "Cancelled");
    CHECK(o.kind == TurnStatusKind::Info);
    CHECK_FALSE(o.withdraw_message);
}

TEST_CASE("chat_turn_outcome: both budget refusals say what to change and hand the text back") {
    const std::string budget =
        xllama::prompt_too_long_message("final user message", 3000, 512, 2048);
    const std::string overflow = xllama::context_overflow_message(5000, 4096);
    for (const std::string& err : {budget, overflow}) {
        CAPTURE(err);
        CHECK(xllama::is_prompt_too_long_error(err));
        const auto o = chat_turn_outcome(false, false, false, false, false, err);
        CHECK(o.kind == TurnStatusKind::Error);
        CHECK(o.withdraw_message);
        CHECK(o.status.find("too long") != std::string::npos);
        CHECK(o.status.find("Max new tokens") != std::string::npos);
        // Never the bare word the status line used to show.
        CHECK(o.status != "Error");
    }
}

TEST_CASE("chat_turn_outcome: other failures without output hand the text back") {
    const auto stall = chat_turn_outcome(false, false, false, true, false,
                                         "inference stalled: phase=prefill prompt=0/10 decode=0");
    CHECK(stall.status == "The model stopped responding — press Run to try again");
    CHECK(stall.withdraw_message);

    const auto backend = chat_turn_outcome(false, false, false, false, false, "backend failure");
    CHECK(backend.status == "Reply failed — press Run to try again");
    CHECK(backend.kind == TurnStatusKind::Error);
    CHECK(backend.withdraw_message);

    const auto empty = chat_turn_outcome(false, false, false, false, false, "");
    CHECK(empty.withdraw_message);
}

TEST_CASE("chat_turn_outcome: a failure after some output keeps it as incomplete") {
    const auto o = chat_turn_outcome(false, false, false, false, true, "no KV slot for batch");
    CHECK(o.kind == TurnStatusKind::Error);
    CHECK_FALSE(o.withdraw_message);
    CHECK(o.status == "Reply failed before it finished — press Run to try again");
}

TEST_CASE("is_prompt_too_long_error matches the prefix only") {
    CHECK(xllama::is_prompt_too_long_error("prompt too long: 1 tokens exceed n_ctx=0"));
    CHECK_FALSE(xllama::is_prompt_too_long_error("the prompt too long"));
    CHECK_FALSE(xllama::is_prompt_too_long_error("prompt too"));
    CHECK_FALSE(xllama::is_prompt_too_long_error(""));
}
