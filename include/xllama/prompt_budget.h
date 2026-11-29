// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Exact context budgeting. Plain chat uses fit_prompt; a tool proposal uses
// fit_tool_transcript. Both ask the resident tokenizer. Neither estimates from
// characters. Kept WinRT-free so it is host-testable.
#pragma once

#include "xllama/chat_prompt.h"
#include "xllama/tool_template.h"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// Counts tokens the way the model that will GENERATE counts them —
// Session::count_tokens bound to the resident session. Nothing here estimates
// from character counts: the trimmer used to, and the estimate silently paid for
// itself out of the reply, because the generation loop clamps n_predict to
// whatever the context has left (session.cpp, #173). A char/token constant
// cannot be made safe (measured on console: prose 4.6, dense C++ 2.5 real
// chars/token against one estimator), so the budget is enforced where the
// tokenizer is, once. The chars-per-token estimate survives only in
// routing_policy.h, for the EP decision, where being wrong costs a routing
// choice and not an answer.
using TokenCounter = std::function<int(const std::string&)>;

struct PromptFit {
    std::string prompt; // rendered, ready for Session::generate
    int n_tokens = 0;   // exact count of `prompt` (-1 when no counter was given)
    int dropped = 0;    // oldest turns dropped to make it fit
    // False when even the trailing user message does not fit: the caller must
    // NOT generate — Session reports it as "prompt too long" with the numbers.
    bool fits = false;
};

// The Settings default adapts to a session below the catalogue floor, where
// the usual 512-token reply cannot fit. Other Settings values stay explicit.
int gui_max_tokens(int setting, int n_ctx);

// Reply reservation including the decode loop's extra token. The usual floor
// is capped at half the actual context so a short trained context admits input.
std::int64_t prompt_reply_reserve(int n_predict, int n_ctx);
// SDK overload using the normal-context floor.
std::int64_t prompt_reply_reserve(int n_predict);

// The one admission test both trimmers use: |prompt_tokens| plus the reply's
// room (prompt_reply_reserve) fits |n_ctx|. Computed in 64 bits so an INT_MAX
// n_predict cannot overflow it (F01). A failed token count never fits.
bool budget_fits(int prompt_tokens, int n_predict, int n_ctx);

// The budget refusal every surface reports when |subject| ("final user
// message" for chat, "request" for a tool proposal) plus the reply's room does
// not fit: "prompt too long: the <subject> needs N tokens plus M for the reply,
// but n_ctx is C". The LAN API returns it as a 400; the GUI shows it instead of
// generating a silently shortened reply. validate-api.sh, validate-console.sh
// and the docs grep for this exact text: do not reword it.
std::string prompt_too_long_message(std::string_view subject, int n_tokens, int n_predict,
                                    int n_ctx);

// Tool diagnostics always include the number of reserved slots.
std::string prompt_too_long_message(std::string_view subject, int n_tokens, int n_predict,
                                    int n_ctx, bool always_show_reserve);

// The hard refusal when the prompt alone cannot be decoded in the context
// ("prompt too long: N tokens exceed n_ctx=C"): Session::generate and the CLI.
std::string context_overflow_message(int n_tokens, int n_ctx);

// Render (system, turns, user_text) through |fmt|, dropping the OLDEST turns
// until the prompt plus prompt_reply_reserve fits |n_ctx|.
//
// The trailing user_text is never dropped — a single oversized message is a
// user-visible error, not something to silently truncate. |count| must be valid;
// with a null counter the result is {fits=false, n_tokens=-1} rather than an
// unverified prompt.
// Cost: O(log n) renders and tokenizations in the number of turns, not O(dropped)
// — "fits" is monotone in how much history is dropped, so the smallest fitting
// prompt is bisected. This runs on the turn's critical path.
PromptFit fit_prompt(const ChatFormat& fmt, const std::string& system,
                     const std::vector<ChatTurn>& turns, const std::string& user_text, int n_ctx,
                     int n_predict, const TokenCounter& count);

// Renders the tool transcript the way the GGUF template will. Tests pass a
// stand-in; the LAN handler passes the template bridge. The schema is an
// argument, not a message, so a trimmer cannot drop it by dropping history.
using ToolPromptRenderer = std::function<std::string(const std::vector<ChatMessage>& messages,
                                                     const std::vector<ToolSpec>& tools)>;

struct ToolTranscriptFit {
    std::string prompt;
    std::vector<ChatMessage> messages; // what `prompt` was rendered from
    int n_tokens = 0;                  // exact count of `prompt` (-1 with no counter)
    int dropped = 0;                   // messages removed, not groups
    bool fits = false;
};

// Drop the oldest non-system messages until the prompt plus room for the reply
// fits `n_ctx`, using the same prompt_reply_reserve as fit_prompt. The tool
// schema, every system message, and the final user or tool message stay. An assistant that
// carries tool_calls and the tool messages that follow it drop together. A
// tool whose assistant was dropped is not left behind. When schema + system +
// the protected tail still do not fit, `fits` is false and `n_tokens` is that
// minimal prompt. A null counter returns fits=false and n_tokens=-1.
ToolTranscriptFit fit_tool_transcript(const std::vector<ChatMessage>& messages,
                                      const std::vector<ToolSpec>& tools, int n_ctx, int n_predict,
                                      const ToolPromptRenderer& render, const TokenCounter& count);

// Render through the GGUF template and keep the generation metadata with the
// selected prompt. Both fit functions use this same search.
using ToolTemplateRenderer = std::function<ToolTemplateResult(
    const std::vector<ChatMessage>& messages, const std::vector<ToolSpec>& tools)>;

struct ToolTemplateFit {
    ToolTemplateResult rendered;       // prompt and metadata from the same template render
    std::vector<ChatMessage> messages; // what the prompt was rendered from
    int n_tokens = -1;
    int n_tokens_without_tools = -1; // counted only on overflow, when the baseline is available
    int dropped = 0;                 // messages removed, not groups
    bool fits = false;
};

// Drop the oldest non-system messages until the prompt plus room for the reply
// fits `n_ctx`, using the same prompt_reply_reserve as fit_prompt. The tool
// schema, every system message, and the final user or tool message stay. An assistant that
// carries tool_calls and the tool messages that follow it drop together. A
// tool whose assistant was dropped is not left behind. When schema + system +
// the protected tail still do not fit, `fits` is false and `n_tokens` is that
// shortest valid probe. A rejected suffix can be skipped. On overflow, tokenize
// the no-tools baseline from that same render when it exists.
ToolTemplateFit fit_tool_template(const std::vector<ChatMessage>& messages,
                                  const std::vector<ToolSpec>& tools, int n_ctx, int n_predict,
                                  const ToolTemplateRenderer& render, const TokenCounter& count);

} // namespace xllama
