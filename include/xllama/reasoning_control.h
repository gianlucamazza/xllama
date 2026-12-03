// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Per-request reasoning control (#648): whether a request may turn a model's
// reasoning on or off, and the one effective decision that plain chat
// (chat_format_for) and a tool proposal (the template's enable_thinking)
// both render. The model's own behaviour stays model_is_thinking
// (chat_prompt.h); a request overrides it only where the template has both
// paths. The LAN API reads OpenAI `reasoning_effort` and
// `chat_template_kwargs.enable_thinking`, and Ollama `think` maps onto them
// (api_ollama.h). WinRT-free: the GUI can call the same decision.
//
// The per-request reasoning budget (#680) is read and decided here too:
// `reasoning_budget_tokens` (llama-server's name; `thinking_budget_tokens` is
// its alias) needs the request's effective reasoning to be on. The budget
// rule itself (range, room inside max_tokens, the injected close, the decode
// loop's state machine) is reasoning_budget.h.
#pragma once

#include "xllama/reasoning_budget.h"

#include <string>
#include <string_view>

namespace xllama {

// True when a request can switch this model's reasoning both ways: a model
// that does not reason by default (model_is_thinking false) whose template
// has a thinking path and a no-think path that chat_format_for renders —
// Qwen3 and Qwen3.5 hybrids (not Qwen3 Coder or Instruct ids, which have no
// thinking path), MiniCPM5, SmolLM3, Granite 4.2 and the catalogue Gemma 4 E2B
// IT checkpoint; and LFM3, which reasons by default and can be turned off.
// False for a thinking-only model
// (LFM2.5 Thinking, lfm25-8b-a1b: no off switch), for a model without
// reasoning, and for unqualified Gemma checkpoints.
// /v1/models reports it as capabilities.reasoning_control.
bool model_supports_reasoning_control(const std::string& model_id);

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

// One requested switch, as the JSON parser saw it.
enum class ReasoningSwitch {
    Absent,  // not given, or null
    Off,     // reasoning_effort "none", enable_thinking false
    On,      // reasoning_effort "low" / "medium" / "high", enable_thinking true
    Invalid, // wrong type or unknown value
};

// reasoning_effort: "none" is Off; "low", "medium" and "high" are On (the
// level itself is not modelled: an On model reasons as its template does).
// Anything else is Invalid.
ReasoningSwitch reasoning_effort_switch(std::string_view value);

// reasoning_budget_tokens / thinking_budget_tokens as the JSON parser saw them.
struct ReasoningBudgetField {
    const char* key = "";    // the field the request used; "" = absent (or null)
    bool not_number = false; // present, not null, not a JSON number
    bool conflict = false;   // both spellings with different values
    double value = kReasoningBudgetOff;
};

// The reasoning fields of a chat request body.
struct ReasoningFields {
    ReasoningSwitch effort = ReasoningSwitch::Absent;          // reasoning_effort
    ReasoningSwitch enable_thinking = ReasoningSwitch::Absent; // chat_template_kwargs.…
    bool kwargs_not_object = false; // chat_template_kwargs present, not null, not an object
    std::string kwargs_unknown_key; // first chat_template_kwargs key other than enable_thinking
    ReasoningBudgetField budget;
};

// Reads the fields from an OpenAI-shaped chat body (the canonical body for
// the Ollama routes too). A body that is not a JSON object yields no fields:
// the chat handler reports it.
ReasoningFields read_reasoning_fields(std::string_view body);

inline constexpr const char* kReasoningUnsupportedCode = "reasoning_control_unsupported";
inline constexpr const char* kReasoningBudgetUnsupportedCode = "reasoning_budget_unsupported";

struct ReasoningDecision {
    bool thinking = false; // render the thinking path (valid when error is empty)
    // The request's reasoning budget (reasoning_budget.h); kReasoningBudgetOff
    // when it named none. budget_param is the field it used.
    int budget = kReasoningBudgetOff;
    const char* budget_param = "";
    std::string error;     // non-empty: 400 with this message
    const char* code = ""; // OpenAI error code
    const char* param = "";
};

// Effective thinking for |model_id|: the request's switch when it is
// honoured, else model_is_thinking(model_id). A switch that restates the
// model's own behaviour is always honoured; one that changes it needs
// model_supports_reasoning_control, otherwise 400 with
// kReasoningUnsupportedCode. reasoning_effort and enable_thinking given
// together must agree. Checked before compute admission.
//
// A budget must be an integer in reasoning_budget_value_error's range, and the
// two spellings must agree. A budget other than kReasoningBudgetOff needs the
// effective reasoning on and model_supports_reasoning_budget, otherwise 400
// with kReasoningBudgetUnsupportedCode. Its room inside max_tokens and the
// backend (llama.cpp only) are checked once those are known
// (reasoning_budget_room_error).
ReasoningDecision decide_reasoning(const std::string& model_id, const ReasoningFields& fields);

} // namespace xllama
