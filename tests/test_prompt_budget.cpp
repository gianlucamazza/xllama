// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/api_policy.h"
#include "xllama/inference_params.h" // kDefaultNCtx
#include "xllama/prompt_budget.h"
#include "xllama/routing_policy.h" // kReservedGenerationTokens

#include <nlohmann/json.hpp>

#include <climits>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace xllama;

namespace {

// A deterministic stand-in for a tokenizer: 4 chars per token. The point of
// fit_prompt is that it does not care what the ratio is — it asks.
int fake_count(const std::string& s) {
    return static_cast<int>((s.size() + 3) / 4);
}

std::vector<ChatTurn> make_turns(int n, size_t chars_each) {
    std::vector<ChatTurn> turns;
    for (int i = 0; i < n; ++i)
        turns.push_back({std::string(chars_each, 'u'), std::string(chars_each, 'a')});
    return turns;
}

} // namespace

TEST_CASE("fit_prompt: a prompt that fits is returned untouched") {
    const auto fmt = chat_format_for("lfm25-350m");
    const auto fit =
        fit_prompt(fmt, "sys", make_turns(2, 40), "hello", kDefaultNCtx, 512, fake_count);
    CHECK(fit.fits);
    CHECK(fit.dropped == 0);
    CHECK(fit.n_tokens > 0);
    CHECK(fit.prompt.find("hello") != std::string::npos);
}

TEST_CASE("fit_prompt: drops the oldest turns until the reply fits") {
    const auto fmt = chat_format_for("lfm25-350m");
    // 40 turns of 400 chars: ~8000 tokens by the fake counter, far past 2048.
    const auto fit =
        fit_prompt(fmt, "sys", make_turns(40, 400), "and now?", kDefaultNCtx, 512, fake_count);
    CHECK(fit.fits);
    CHECK(fit.dropped > 0);
    // The invariant the whole file exists for: prompt + requested reply fits.
    CHECK(fit.n_tokens + 512 + 1 <= kDefaultNCtx);
    // The newest message always survives.
    CHECK(fit.prompt.find("and now?") != std::string::npos);
}

TEST_CASE("fit_prompt: the reserve is floored, not taken at face value") {
    const auto fmt = chat_format_for("lfm25-350m");
    const auto tiny = fit_prompt(fmt, "sys", make_turns(40, 400), "q", kDefaultNCtx, 1, fake_count);
    REQUIRE(tiny.fits);
    // n_predict=1 must still leave the floor: a low request cannot smuggle a
    // context-filling prompt past the budget.
    CHECK(tiny.n_tokens + kReservedGenerationTokens + 1 <= kDefaultNCtx);

    // A bigger reply demands a shorter prompt.
    const auto big =
        fit_prompt(fmt, "sys", make_turns(40, 400), "q", kDefaultNCtx, 1024, fake_count);
    REQUIRE(big.fits);
    CHECK(big.n_tokens + 1024 + 1 <= kDefaultNCtx);
    CHECK(big.n_tokens < tiny.n_tokens);
    CHECK(big.dropped > tiny.dropped);
}

TEST_CASE("fit_prompt: an oversized single message does not fit and says so") {
    const auto fmt = chat_format_for("lfm25-350m");
    const std::string huge(40000, 'x'); // ~10000 tokens
    const auto fit =
        fit_prompt(fmt, "sys", make_turns(3, 100), huge, kDefaultNCtx, 512, fake_count);
    CHECK_FALSE(fit.fits);
    CHECK(fit.dropped == 3); // every turn was dropped trying
    // The caller must not generate — but the rendered prompt is still returned so
    // the session can report the real numbers.
    CHECK(fit.prompt.find(huge) != std::string::npos);
}

TEST_CASE("fit_prompt: an oversized message with NO history still comes back rendered") {
    // The bisection's not-found path once returned an empty prompt here: with no
    // turns the exponential probe never runs, so nothing had rendered yet. A fresh
    // chat with one huge paste is exactly that shape — the console gate caught it
    // because the app then generated from an empty prompt instead of reporting
    // "prompt too long".
    const auto fmt = chat_format_for("qwen25-coder-0.5b");
    const std::string huge(40000, 'x');
    const auto fit = fit_prompt(fmt, "sys", {}, huge, 4096, 128, fake_count);
    CHECK_FALSE(fit.fits);
    CHECK(fit.dropped == 0);
    CHECK(fit.n_tokens > 4096);
    CHECK(fit.prompt.find(huge) != std::string::npos);
}

TEST_CASE("fit_prompt: the returned prompt is never empty") {
    const auto fmt = chat_format_for("lfm25-350m");
    for (int n_turns : {0, 1, 5, 40}) {
        for (const char* user : {"q", "x"}) {
            const auto fit =
                fit_prompt(fmt, "sys", make_turns(n_turns, 400), user, 512, 256, fake_count);
            CHECK_FALSE(fit.prompt.empty());
            CHECK(fit.n_tokens > 0);
        }
    }
}

TEST_CASE("fit_prompt: a larger context keeps more history") {
    const auto fmt = chat_format_for("qwen25-coder-0.5b");
    const auto small = fit_prompt(fmt, "sys", make_turns(40, 400), "q", 2048, 512, fake_count);
    const auto large = fit_prompt(fmt, "sys", make_turns(40, 400), "q", 4096, 512, fake_count);
    REQUIRE(small.fits);
    REQUIRE(large.fits);
    CHECK(large.dropped < small.dropped);
    CHECK(large.n_tokens > small.n_tokens);
    CHECK(large.n_tokens + 512 + 1 <= 4096);
}

TEST_CASE("fit_prompt: drops the MINIMUM number of turns, and counts O(log n) times") {
    const auto fmt = chat_format_for("lfm25-350m");
    const auto turns = make_turns(60, 300);
    int calls = 0;
    const auto counted = [&calls](const std::string& s) {
        ++calls;
        return fake_count(s);
    };
    const auto fit = fit_prompt(fmt, "sys", turns, "q", kDefaultNCtx, 512, counted);
    REQUIRE(fit.fits);
    REQUIRE(fit.dropped > 0);
    // Minimality: keeping one more turn must NOT fit, or the bisection overshot.
    const std::vector<ChatTurn> one_more(turns.begin() + fit.dropped - 1, turns.end());
    const std::string bigger = fmt.render_prompt("sys", one_more, "q");
    CHECK(fake_count(bigger) + 512 + 1 > kDefaultNCtx);
    // Bisection, not a walk: 60 turns must not cost 60 tokenizations.
    CHECK(calls <= 16);
}

TEST_CASE("fit_prompt: no counter means no verdict, not an unverified prompt") {
    const auto fmt = chat_format_for("lfm25-350m");
    const auto fit = fit_prompt(fmt, "sys", make_turns(2, 40), "hello", kDefaultNCtx, 512, nullptr);
    CHECK_FALSE(fit.fits);
    CHECK(fit.n_tokens == -1);
    CHECK(fit.dropped == 0);
}

TEST_CASE("fit_prompt: the rendered prompt is exactly what the format produces") {
    // No second rendering path may creep in: whatever survives the drop must be
    // byte-identical to render_prompt on the surviving turns (#169 pins the
    // system prefix byte-for-byte, and a context shift counts on it).
    const auto fmt = chat_format_for("lfm25-350m");
    auto turns = make_turns(3, 50);
    const auto fit = fit_prompt(fmt, "sys", turns, "last", kDefaultNCtx, 512, fake_count);
    REQUIRE(fit.fits);
    REQUIRE(fit.dropped == 0);
    CHECK(fit.prompt == fmt.render_prompt("sys", turns, "last"));
    CHECK(fit.prompt.compare(0, fmt.render_system_prefix("sys").size(),
                             fmt.render_system_prefix("sys")) == 0);
}

TEST_CASE("budget_fits: 64-bit arithmetic at the boundaries (F01)") {
    const int floor = kReservedGenerationTokens;
    // Exact fit and one-token overflow: prompt + reserve + 1 == n_ctx fits.
    CHECK(budget_fits(2048 - floor - 1, 0, 2048));
    CHECK_FALSE(budget_fits(2048 - floor, 0, 2048));
    CHECK(budget_fits(2048 - 1000 - 1, 1000, 2048));
    CHECK_FALSE(budget_fits(2048 - 1000, 1000, 2048));
    // INT_MAX reservations and counts cannot overflow into "fits".
    CHECK_FALSE(budget_fits(10, INT_MAX, 2048));
    CHECK_FALSE(budget_fits(INT_MAX, INT_MAX, INT_MAX));
    CHECK_FALSE(budget_fits(INT_MAX, 0, 2048));
    // A failed tokenizer (negative count) never fits.
    CHECK_FALSE(budget_fits(-1, 0, 2048));
    CHECK_FALSE(budget_fits(INT_MIN, 0, 2048));
}

TEST_CASE("trained context admits short chat replies and preserves explicit limits") {
    const int n_ctx = bound_gguf_n_ctx(kDefaultNCtx, 256);
    const auto fmt = chat_format_for("smollm2-360m");
    const auto count = [](const std::string&) { return 29; };
    CHECK(gui_max_tokens(512, n_ctx) == 128);
    CHECK(gui_max_tokens(32, n_ctx) == 32);
    CHECK(gui_max_tokens(227, n_ctx) == 227);
    CHECK(gui_max_tokens(512, 512) == 512);
    for (int reply : {gui_max_tokens(512, n_ctx), default_max_tokens(n_ctx),
                      validate_max_tokens("max_tokens", 32, n_ctx).value}) {
        CHECK(fit_prompt(fmt, "", {}, "Say hi", n_ctx, reply, count).fits);
    }
    CHECK(budget_fits(127, 32, n_ctx));
    CHECK_FALSE(budget_fits(128, 32, n_ctx));
    CHECK(prompt_too_long_message("final user message", 128, 32, n_ctx)
              .find("129 tokens are reserved for generation") != std::string::npos);
    CHECK_FALSE(fit_prompt(fmt, "", {}, "Say hi", n_ctx, 227, count).fits);
    CHECK_FALSE(validate_max_tokens("max_tokens", 512, n_ctx).error.empty());
}

TEST_CASE("fit_prompt: an INT_MAX reply does not fit and does not overflow (F01)") {
    const auto fmt = chat_format_for("lfm25-350m");
    // The audit reproduced signed overflow here under UBSan with a ten-token counter.
    const auto fit =
        fit_prompt(fmt, "", {}, "hi", 2048, INT_MAX, [](const std::string&) { return 10; });
    CHECK_FALSE(fit.fits);
    CHECK(fit.n_tokens == 10);
}

TEST_CASE("prompt-too-long messages: one wording for every surface") {
    // validate-api.sh, validate-console.sh and the docs grep for these texts.
    CHECK(xllama::prompt_too_long_message("final user message", 3000, 512, 2048) ==
          "prompt too long: the final user message needs 3000 tokens plus 512 for the reply, "
          "but n_ctx is 2048");
    CHECK(xllama::prompt_too_long_message("request", 8123, 512, 2048) ==
          "prompt too long: the request needs 8123 tokens plus 512 for the reply, but n_ctx is "
          "2048");
    CHECK(xllama::context_overflow_message(600, 512) ==
          "prompt too long: 600 tokens exceed n_ctx=512");
}

TEST_CASE("GUI and API reply defaults agree: one value behind gui_max_tokens") {
    // gui_max_tokens treats the untouched GUI setting (kDefaultNPredict) as
    // "no limit set" and asks default_max_tokens instead; both read the one
    // constant in inference_params.h.
    for (int n_ctx : {32, 128, 256, 511}) {
        CAPTURE(n_ctx);
        CHECK(gui_max_tokens(kDefaultNPredict, n_ctx) == default_max_tokens(n_ctx));
    }
    // From the catalogue floor up, the GUI keeps its setting; the API default
    // is the same value once the context is above 1024.
    for (int n_ctx : {kMinSessionNCtx, kDefaultNCtx, 8192}) {
        CAPTURE(n_ctx);
        CHECK(gui_max_tokens(kDefaultNPredict, n_ctx) == kDefaultNPredict);
    }
    CHECK(default_max_tokens(kDefaultNCtx) == kDefaultNPredict);
}

// #1124: what LFM3's catalogue reply limit leaves for the prompt. The reserve is
// n_predict + 1, so at n_ctx 2048 an n_predict of 1792 leaves 255 tokens for the
// system prompt, the history and the new message; the catalogue n_ctx went to
// 4096 for that reason (probed on Series S, #1124), then to 8192 (#816). Realistic GUI turns: a
// user message of ~150 tokens and an answer of ~500 with the reasoning already stripped from
// history (the GUI keeps only the answer of a thinking model).
TEST_CASE("fit_prompt: LFM3's catalogue n_predict 1792 against n_ctx 2048, 4096 and 8192") {
    int n_predict = 0;
    int catalogue_n_ctx = 0;
    {
        std::ifstream in(MANIFEST_JSON_PATH);
        REQUIRE(in);
        std::stringstream text;
        text << in.rdbuf();
        const nlohmann::json root = nlohmann::json::parse(text.str());
        for (const auto& e : root.at("models"))
            if (e.value("name", std::string()) == "lfm3-1.7b") {
                n_predict = e.value("n_predict", 0);
                catalogue_n_ctx = e.value("n_ctx", 0);
            }
    }
    REQUIRE(n_predict == 1792);
    REQUIRE(catalogue_n_ctx == 8192);
    CHECK(prompt_reply_reserve(n_predict, 2048) == 1793);

    const auto fmt = chat_format_for("lfm3-1.7b");
    const std::string user(600, 'u');    // ~150 tokens by fake_count
    const std::string answer(2000, 'a'); // ~500 tokens
    const std::vector<ChatTurn> two = {{user, answer}, {user, answer}};
    const std::vector<ChatTurn> one = {{user, answer}};
    const auto fit = [&](const std::vector<ChatTurn>& turns, int n_ctx) {
        return fit_prompt(fmt, kDefaultSystemPrompt, turns, user, n_ctx, n_predict, fake_count);
    };

    // n_ctx 2048 (the catalogue default): the first turn fits, and every later
    // turn drops all of its history. The model sees no earlier exchange.
    const PromptFit t1 = fit({}, 2048);
    CHECK(t1.fits);
    CHECK(t1.n_tokens + 1793 <= 2048);
    const PromptFit t2 = fit(one, 2048);
    CHECK(t2.fits);
    CHECK(t2.dropped == 1);
    const PromptFit t3 = fit(two, 2048);
    CHECK(t3.fits);
    CHECK(t3.dropped == 2);
    // A single message of ~300 tokens does not fit at all: "prompt too long".
    CHECK_FALSE(fit_prompt(fmt, kDefaultSystemPrompt, {}, std::string(1200, 'u'), 2048, n_predict,
                           fake_count)
                    .fits);

    // n_ctx 4096: the third turn keeps both earlier exchanges, a fifth does not.
    const PromptFit wide = fit(two, 4096);
    CHECK(wide.fits);
    CHECK(wide.dropped == 0);
    CHECK(wide.n_tokens + 1793 <= 4096);
    const std::vector<ChatTurn> four(4, ChatTurn{user, answer});
    CHECK(fit(four, 4096).dropped > 0);

    // The catalogue n_ctx 8192: the fifth turn keeps all four.
    const PromptFit catalogue = fit(four, catalogue_n_ctx);
    CHECK(catalogue.fits);
    CHECK(catalogue.dropped == 0);
    CHECK(catalogue.n_tokens + 1793 <= 8192);
}
