// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// What the pad UI says when a chat turn ends, and whether it hands the message
// back.
//
// The status line is the one place the user looks after pressing Run (18 px,
// header). A failed turn used to set it to a bare "Error" and put the reason
// in the metrics line in the footer (16 px, dimmed, one line, trimmed). The
// message was already cleared from the prompt box, so a refused "prompt too
// long" left the user with nothing to shorten and a pad keyboard to retype it
// on. The unanswered message also stayed in the conversation, so sending it
// again recorded it twice.
//
// The decision does not depend on XAML, so it lives here and is tested on the
// host. The raw error stays in the metrics line and xllama.log for diagnosis.
// The status line says what to do next.
#pragma once

#include <string>
#include <string_view>

namespace xllama {

enum class TurnStatusKind { Success, Info, Error };

struct ChatTurnOutcome {
    std::string status; // the status line text
    TurnStatusKind kind = TurnStatusKind::Error;
    // The turn produced nothing and was not cancelled: drop the user message
    // from the conversation and put its text back in the prompt box, so it can
    // be edited and sent again without being recorded twice.
    bool withdraw_message = false;
};

// prompt_budget.h's refusals both start with this text ("prompt too long: the
// final user message needs ..." and "prompt too long: N tokens exceed n_ctx").
inline bool is_prompt_too_long_error(std::string_view error_msg) {
    constexpr std::string_view kPrefix = "prompt too long";
    return error_msg.substr(0, kPrefix.size()) == kPrefix;
}

// |completed| and |cancelled| are InferenceResult::completed_reply and
// user_cancelled; |thinking_only| is a completed turn whose answer was empty
// after the reasoning block was stripped; |has_output| is whether any reply
// text is kept for the conversation.
inline ChatTurnOutcome chat_turn_outcome(bool completed, bool cancelled, bool thinking_only,
                                         bool stalled, bool has_output,
                                         std::string_view error_msg) {
    ChatTurnOutcome out;
    if (cancelled) {
        out.status = "Cancelled";
        out.kind = TurnStatusKind::Info;
        return out;
    }
    if (completed) {
        if (thinking_only) {
            out.status = "Reasoning cut off — raise Max new tokens";
            out.kind = TurnStatusKind::Info;
        } else {
            out.status = "Done";
            out.kind = TurnStatusKind::Success;
        }
        return out;
    }
    out.kind = TurnStatusKind::Error;
    out.withdraw_message = !has_output;
    if (is_prompt_too_long_error(error_msg)) {
        // Only the final message and the reply's room must fit (older turns
        // are dropped first), so a new chat would not help. A shorter message
        // or a lower Max new tokens does.
        out.status = "Message too long for this model — shorten it, or lower Max new tokens "
                     "in Settings";
    } else if (stalled) {
        out.status = "The model stopped responding — press Run to try again";
    } else if (has_output) {
        out.status = "Reply failed before it finished — press Run to try again";
    } else {
        out.status = "Reply failed — press Run to try again";
    }
    return out;
}

} // namespace xllama
