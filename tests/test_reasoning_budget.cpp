// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// #680: the per-request reasoning budget. The meter the decode loop drives
// (counting, the injection point, a close tag split over tokens, budget 0),
// the value and room rules, which models take a budget, and the request
// decision the LAN API makes before admission.
#include "xllama/reasoning_budget.h"
#include "xllama/reasoning_control.h"
#include "xllama/thinking_split.h"

#include <doctest/doctest.h>

#include <string>
#include <vector>

using namespace xllama;
using State = ReasoningBudgetMeter::State;

namespace {

// Feeds |pieces| one token each and returns the index of the first token
// after which due() turned true, or -1.
int due_after(ReasoningBudgetMeter& meter, const std::vector<std::string>& pieces) {
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        meter.push(pieces[i]);
        if (meter.due())
            return static_cast<int>(i);
    }
    return -1;
}

ReasoningDecision decide(const std::string& model, const std::string& body) {
    return decide_reasoning(model, read_reasoning_fields(body));
}

} // namespace

TEST_CASE("reasoning budget: no budget never fires") {
    ReasoningBudgetMeter meter(kReasoningBudgetOff, true);
    CHECK(meter.state() == State::Off);
    for (int i = 0; i < 100; ++i)
        meter.push("word ");
    CHECK_FALSE(meter.due());
    CHECK_FALSE(meter.holds_drafting());
    CHECK(meter.counted() == 0);
}

TEST_CASE("reasoning budget: counts tokens inside the block and fires at the budget") {
    ReasoningBudgetMeter meter(3, false);
    CHECK(meter.state() == State::Idle);
    CHECK(meter.holds_drafting());
    meter.push("Hello");
    CHECK(meter.state() == State::Idle); // text before the block is not reasoning
    meter.push("<think>");
    CHECK(meter.state() == State::Counting);
    CHECK(meter.counted() == 0); // the opening tag's token is not counted
    meter.push("one");
    meter.push(" two");
    CHECK_FALSE(meter.due());
    meter.push(" three");
    CHECK(meter.counted() == 3);
    CHECK(meter.due());
    meter.closed();
    CHECK(meter.state() == State::Done);
    CHECK(meter.fired());
    CHECK_FALSE(meter.due());
    CHECK_FALSE(meter.holds_drafting());
    meter.push("<think>"); // a later block is not re-armed
    meter.push("x");
    CHECK_FALSE(meter.due());
}

TEST_CASE("reasoning budget: a prompt that opened the block counts from the first token") {
    ReasoningBudgetMeter meter(2, true);
    CHECK(meter.state() == State::Counting);
    CHECK(due_after(meter, {"a", "b", "c"}) == 1);
}

TEST_CASE("reasoning budget: budget 0 closes at once") {
    ReasoningBudgetMeter inside(0, true);
    CHECK(inside.due()); // before any token is sampled

    ReasoningBudgetMeter opened(0, false);
    CHECK_FALSE(opened.due());
    opened.push("<think>\n");
    CHECK(opened.due()); // right after the opening tag
}

TEST_CASE("reasoning budget: the model's own close ends counting, even split over tokens") {
    ReasoningBudgetMeter whole(5, true);
    CHECK(due_after(whole, {"a", "b", "</think>", "answer", "more", "text", "and", "more"}) == -1);
    CHECK(whole.state() == State::Done);
    CHECK_FALSE(whole.fired());
    CHECK(whole.counted() == 3);

    ReasoningBudgetMeter split(10, true);
    for (const char* piece : {"a", "</", "thi", "nk", ">", "\n\nanswer"})
        split.push(piece);
    CHECK(split.state() == State::Done);
    CHECK_FALSE(split.fired());

    // The open and the close in one piece: no reasoning to budget.
    ReasoningBudgetMeter both(1, false);
    both.push("<think></think>");
    CHECK(both.state() == State::Done);
    CHECK_FALSE(both.due());
}

TEST_CASE("reasoning budget: an open tag split over tokens arms the meter") {
    ReasoningBudgetMeter meter(1, false);
    meter.push("<");
    meter.push("thi");
    CHECK(meter.state() == State::Idle);
    meter.push("nk>");
    CHECK(meter.state() == State::Counting);
    meter.push("x");
    CHECK(meter.due());
}

TEST_CASE("reasoning budget: the injection waits for a close in progress") {
    // The budget runs out while the model is writing its own close: let it
    // finish rather than inject a second one.
    ReasoningBudgetMeter meter(2, true);
    meter.push("a");
    meter.push("</");
    CHECK_FALSE(meter.due());
    meter.push("think");
    CHECK_FALSE(meter.due());
    meter.push(">");
    CHECK(meter.state() == State::Done);
    CHECK_FALSE(meter.due());

    // A "<" that turns out to be text is only held for the next token.
    ReasoningBudgetMeter text(2, true);
    text.push("a");
    text.push(" x <");
    CHECK_FALSE(text.due());
    text.push(" y");
    CHECK(text.due());
}

TEST_CASE("reasoning budget: the injection waits for a whole UTF-8 character") {
    ReasoningBudgetMeter meter(2, true);
    meter.push("a");
    meter.push("\xE2\x82"); // the first two bytes of the euro sign
    CHECK_FALSE(meter.due());
    meter.push("\xAC");
    CHECK(meter.due());
}

TEST_CASE("reasoning budget: a held injection is bounded") {
    ReasoningBudgetMeter meter(1, true);
    meter.push("<");
    int held = 0;
    while (!meter.due() && held < 100) {
        meter.push("<"); // always a partial close tag
        ++held;
    }
    CHECK(held == ReasoningBudgetMeter::kMaxOverrun);
}

TEST_CASE("reasoning budget: the close text is one line and the close tag") {
    const std::string text = reasoning_budget_close_text();
    CHECK(text.find(std::string(kReasoningBudgetMessage)) != std::string::npos);
    CHECK(text.size() > kThinkCloseTag.size());
    CHECK(text.compare(text.size() - kThinkCloseTag.size(), kThinkCloseTag.size(),
                       std::string(kThinkCloseTag)) == 0);
    CHECK(text.find(kThinkOpenTag) == std::string::npos);
    // The closed text splits as reasoning, with nothing left over as content.
    const ThinkingSplit split = split_thinking("<think>partial" + text);
    CHECK(split.content.empty());
    CHECK(split.reasoning.find(std::string(kReasoningBudgetMessage)) != std::string::npos);
}

TEST_CASE("reasoning budget: value range and room inside the reply limit") {
    CHECK(reasoning_budget_value_error(0).empty());
    CHECK(reasoning_budget_value_error(-1).empty());
    CHECK(reasoning_budget_value_error(kMaxReasoningBudget).empty());
    CHECK_FALSE(reasoning_budget_value_error(-2).empty());
    CHECK_FALSE(reasoning_budget_value_error(0.5).empty());
    CHECK_FALSE(reasoning_budget_value_error(kMaxReasoningBudget + 1).empty());

    CHECK(reasoning_budget_room_error(kReasoningBudgetOff, 16).empty());
    CHECK(reasoning_budget_room_error(0, 1).empty());
    CHECK(reasoning_budget_room_error(511, 512).empty());
    CHECK(reasoning_budget_room_error(512, 512).find("max_tokens 512") != std::string::npos);
    CHECK_FALSE(reasoning_budget_room_error(4096, 1024).empty());
}

TEST_CASE("reasoning budget: which models take one") {
    CHECK(model_supports_reasoning_budget("lfm25-8b-a1b"));     // thinking-only
    CHECK(model_supports_reasoning_budget("qwen3-1.7b"));       // switchable
    CHECK(model_supports_reasoning_budget("granite42-3b"));     // switchable, <think>
    CHECK_FALSE(model_supports_reasoning_budget("lfm25-350m")); // no reasoning
    CHECK_FALSE(model_supports_reasoning_budget("llama32-3b"));
    CHECK_FALSE(model_supports_reasoning_budget("qwen25-coder-1.5b"));
    CHECK_FALSE(model_supports_reasoning_budget("gemma4-e2b")); // thought channel, not <think>
}

TEST_CASE("reasoning budget: the request decision") {
    // Thinking-only model: a budget alone is enough.
    ReasoningDecision d = decide("lfm25-8b-a1b", R"({"reasoning_budget_tokens":512})");
    CHECK(d.error.empty());
    CHECK(d.thinking);
    CHECK(d.budget == 512);
    CHECK(std::string(d.budget_param) == "reasoning_budget_tokens");

    // llama-server's alias, and both spellings agreeing.
    d = decide("lfm25-8b-a1b", R"({"thinking_budget_tokens":0})");
    CHECK(d.error.empty());
    CHECK(d.budget == 0);
    CHECK(std::string(d.budget_param) == "thinking_budget_tokens");
    d = decide("lfm25-8b-a1b", R"({"reasoning_budget_tokens":64,"thinking_budget_tokens":64})");
    CHECK(d.error.empty());
    CHECK(d.budget == 64);

    // Absent, null and -1 all mean no budget, on any model.
    for (const char* body :
         {R"({})", R"({"reasoning_budget_tokens":null})", R"({"reasoning_budget_tokens":-1})"}) {
        d = decide("llama32-3b", body);
        CHECK(d.error.empty());
        CHECK(d.budget == kReasoningBudgetOff);
    }

    // A switchable model needs reasoning on for the request.
    d = decide("qwen3-1.7b", R"({"reasoning_budget_tokens":512})");
    CHECK(std::string(d.code) == kReasoningBudgetUnsupportedCode);
    CHECK(std::string(d.param) == "reasoning_budget_tokens");
    d = decide("qwen3-1.7b", R"({"reasoning_effort":"high","reasoning_budget_tokens":512})");
    CHECK(d.error.empty());
    CHECK(d.thinking);
    CHECK(d.budget == 512);
    d = decide("qwen3-1.7b",
               R"({"chat_template_kwargs":{"enable_thinking":false},"reasoning_budget_tokens":8})");
    CHECK(std::string(d.code) == kReasoningBudgetUnsupportedCode);

    // A model that cannot reason, or not in <think> tags.
    d = decide("llama32-3b", R"({"reasoning_budget_tokens":512})");
    CHECK(std::string(d.code) == kReasoningBudgetUnsupportedCode);
    CHECK(d.error.find("capabilities.reasoning_budget") != std::string::npos);
    d = decide("gemma4-e2b", R"({"reasoning_effort":"high","reasoning_budget_tokens":64})");
    CHECK(std::string(d.code) == kReasoningBudgetUnsupportedCode);

    // Wrong values are the client's error before anything else.
    for (const char* body :
         {R"({"reasoning_budget_tokens":"512"})", R"({"reasoning_budget_tokens":1.5})",
          R"({"reasoning_budget_tokens":-2})", R"({"reasoning_budget_tokens":true})",
          R"({"thinking_budget_tokens":99999999})"}) {
        CAPTURE(body);
        d = decide("lfm25-8b-a1b", body);
        CHECK(std::string(d.code) == "invalid_value");
        CHECK_FALSE(d.error.empty());
    }
    d = decide("lfm25-8b-a1b", R"({"reasoning_budget_tokens":64,"thinking_budget_tokens":32})");
    CHECK(d.error.find("disagree") != std::string::npos);
    d = decide("lfm25-8b-a1b", R"({"reasoning_budget_tokens":64,"thinking_budget_tokens":"64"})");
    CHECK(d.error.find("disagree") != std::string::npos);
}

TEST_CASE("reasoning budget: the GUI applies the Settings value only to a reasoning turn") {
    // Thinking-only model on llama.cpp: the setting applies.
    CHECK(chat_reasoning_budget(512, "lfm25-8b-a1b", true, true) == 512);
    CHECK(chat_reasoning_budget(0, "lfm25-8b-a1b", true, true) == 0);
    // Off stays off.
    CHECK(chat_reasoning_budget(kReasoningBudgetOff, "lfm25-8b-a1b", true, true) ==
          kReasoningBudgetOff);
    // A turn that does not reason (the GUI renders Qwen3 no-think), a model
    // without reasoning, the thought channel, or an ORT session: none.
    CHECK(chat_reasoning_budget(512, "qwen3-1.7b", false, true) == kReasoningBudgetOff);
    CHECK(chat_reasoning_budget(512, "lfm25-350m", false, true) == kReasoningBudgetOff);
    CHECK(chat_reasoning_budget(512, "gemma4-e2b", true, true) == kReasoningBudgetOff);
    CHECK(chat_reasoning_budget(512, "lfm25-8b-a1b", true, false) == kReasoningBudgetOff);
}
