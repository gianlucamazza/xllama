// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Per-request reasoning budget (#680): the most tokens a thinking model may
// spend inside <think> before the decode loop closes the block for it and the
// model answers with what is left of the reply limit. One rule for every
// surface: the LAN API (reasoning_budget_tokens, reasoning_control.h reads and
// validates it), the GUI (Settings reasoning_budget, app_settings.h) and the
// CLI (--reasoning-budget). The decode loop (src/bridge/decode_loop.h) drives
// ReasoningBudgetMeter; this header holds no llama.cpp type, so the state
// machine is host-tested on text pieces.
//
// Accounting: the budget counts inside the reply limit (max_tokens, the GUI's
// n_predict). Reasoning tokens, the injected close and the answer all come out
// of that one limit, so a budget must be smaller than it. The injected close
// tokens are reasoning tokens in usage.completion_tokens_details.
#pragma once

#include <string>
#include <string_view>

namespace xllama {

// No budget: the model reasons until it closes the block or the reply limit.
inline constexpr int kReasoningBudgetOff = -1;

// The largest budget a request or the Settings value may name. A budget is
// also bounded by the reply limit (reasoning_budget_room_error), which a
// context caps far below this; the constant only rejects absurd input early.
inline constexpr int kMaxReasoningBudget = 32768;

// The line injected when the budget runs out, Qwen3's own wording (Qwen3
// technical report, thinking budget). One short line: the upstream notes on
// #680 found longer or softer messages left more replies without an answer.
// The host GSM8K evidence on #981 used the same text through llama.cpp's
// --reasoning-budget-message.
inline constexpr std::string_view kReasoningBudgetMessage =
    "Considering the limited time by the user, I have to give the solution based on the thinking "
    "directly now.";

// What the decode loop forces, token by token, when the budget is reached:
// a blank line, kReasoningBudgetMessage, then the close tag on its own line
// ("\n\n<message>\n</think>"). Tokenized with special tokens parsed, so
// "</think>" is the model's own close token where it has one. What follows
// the tag (the blank line before the answer, or a tool call) is the model's
// own: a tool template's grammar decides it, not this text.
std::string reasoning_budget_close_text();

// True when a request may set a budget for |model_id|: the model reasons in
// <think> tags, by default (model_is_thinking) or on request
// (model_supports_reasoning_control). False for a model without reasoning and
// for the Gemma thought channel, which this loop does not close. Backend is
// the caller's check: only the llama.cpp decode loop enforces a budget.
bool model_supports_reasoning_budget(const std::string& model_id);

// The GUI's budget for one chat turn (Settings reasoning_budget): |setting|
// when the turn renders reasoning (|thinking|, the chat format's choice) for a
// model that takes a budget on the llama.cpp backend; kReasoningBudgetOff
// otherwise, so a non-thinking model or an ORT session is never handed one.
int chat_reasoning_budget(int setting, const std::string& model_id, bool thinking,
                          bool llama_backend);

// Only the llama.cpp decode loop enforces a budget; an ORT run or session that
// is given one fails with this text instead of ignoring it.
inline constexpr const char* kOrtReasoningBudgetError =
    "a reasoning budget needs a GGUF model (the ONNX Runtime path has none)";

// A budget is an integer in [0, kMaxReasoningBudget]; -1 (kReasoningBudgetOff)
// means none. Empty when |value| is one of those, else the error text.
std::string reasoning_budget_value_error(double value);

// The budget must leave room for the answer: budget < max_tokens. Empty when it
// does (or when |budget| is off), else the error text naming |max_tokens|.
std::string reasoning_budget_room_error(int budget, int max_tokens);

// The budget's state machine over the generated text. The decode loop calls
// push() with each sampled token's rendered piece and asks due() before it
// samples the next one; when due() is true it injects the close tokens and
// calls closed().
//
//   Off      — no budget; nothing happens.
//   Idle     — waiting for "<think>" in the reply (the prompt did not open it).
//   Counting — inside the block: every token counts.
//   Done     — the block closed (by the model, or forced); passthrough.
//
// Close detection runs on text, so a "</think>" split over several tokens is
// found. When the budget is reached while the text ends in a partial close
// tag or a partial UTF-8 character, due() waits for the next tokens to finish
// it (at most kMaxOverrun tokens), so the injection never cuts a character or
// the model's own close in half.
class ReasoningBudgetMeter {
  public:
    enum class State { Off, Idle, Counting, Done };

    static constexpr int kMaxOverrun = 8;

    // |budget|: kReasoningBudgetOff, or the token cap. |starts_inside|: the
    // prompt already opened the block (thinking_prefill_at_end non-empty).
    ReasoningBudgetMeter(int budget, bool starts_inside);

    void push(std::string_view piece);
    bool due() const;
    void closed();

    State state() const {
        return m_state;
    }
    // Generated tokens counted inside the block (the opening tag's token not
    // included).
    int counted() const {
        return m_count;
    }
    // True once the loop forced the close.
    bool fired() const {
        return m_fired;
    }
    // Speculative drafting stays off until the block is done: a draft could
    // run past the injection point.
    bool holds_drafting() const {
        return m_state == State::Idle || m_state == State::Counting;
    }

  private:
    int m_budget;
    State m_state;
    int m_count = 0;
    bool m_fired = false;
    std::string m_tail; // the last bytes seen, enough to find a split tag
};

} // namespace xllama
