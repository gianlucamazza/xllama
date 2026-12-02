// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/reasoning_budget.h"

#include "xllama/chat_prompt.h"
#include "xllama/reasoning_control.h"
#include "xllama/thinking_split.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace xllama {
namespace {

// Bytes kept between pieces: a tag split over tokens, and the end of a UTF-8
// character (at most 3 continuation bytes after its lead).
constexpr std::size_t kTailBytes = std::max(kThinkOpenTag.size(), kThinkCloseTag.size()) + 4;

void keep_tail(std::string& tail) {
    if (tail.size() > kTailBytes)
        tail.erase(0, tail.size() - kTailBytes);
}

// The text ends inside a UTF-8 sequence: a lead byte whose continuation bytes
// have not all arrived.
bool ends_in_partial_utf8(std::string_view text) {
    std::size_t n = 0; // continuation bytes at the end
    for (auto it = text.rbegin(); it != text.rend() && n < 4; ++it) {
        const auto c = static_cast<unsigned char>(*it);
        if ((c & 0xC0) == 0x80) {
            ++n;
            continue;
        }
        std::size_t need = 0;
        if ((c & 0xE0) == 0xC0)
            need = 1;
        else if ((c & 0xF0) == 0xE0)
            need = 2;
        else if ((c & 0xF8) == 0xF0)
            need = 3;
        return n < need;
    }
    return false;
}

// The text ends with a proper, non-empty prefix of |tag| ("</thi").
bool ends_in_partial_tag(std::string_view text, std::string_view tag) {
    for (std::size_t len = std::min(text.size(), tag.size() - 1); len > 0; --len) {
        if (text.substr(text.size() - len) == tag.substr(0, len))
            return true;
    }
    return false;
}

} // namespace

std::string reasoning_budget_close_text() {
    std::string text = "\n\n";
    text += kReasoningBudgetMessage;
    text += '\n';
    text += kThinkCloseTag;
    return text;
}

bool model_supports_reasoning_budget(const std::string& model_id) {
    if (!model_is_thinking(model_id) && !model_supports_reasoning_control(model_id))
        return false;
    return chat_format_for(model_id, /*thinking=*/true).thinking_markup ==
           ThinkingMarkup::ThinkTags;
}

int chat_reasoning_budget(int setting, const std::string& model_id, bool thinking,
                          bool llama_backend) {
    if (setting < 0 || !thinking || !llama_backend || !model_supports_reasoning_budget(model_id))
        return kReasoningBudgetOff;
    return setting;
}

std::string reasoning_budget_value_error(double value) {
    if (!std::isfinite(value) || value != std::floor(value) || value < kReasoningBudgetOff ||
        value > kMaxReasoningBudget)
        return "must be an integer from 0 to " + std::to_string(kMaxReasoningBudget) +
               ", or -1 for no budget";
    return {};
}

std::string reasoning_budget_room_error(int budget, int max_tokens) {
    if (budget < 0 || budget < max_tokens)
        return {};
    return "must be smaller than the reply limit (max_tokens " + std::to_string(max_tokens) +
           "): the budget counts inside it and the answer needs the rest";
}

ReasoningBudgetMeter::ReasoningBudgetMeter(int budget, bool starts_inside)
    : m_budget(budget), m_state(budget < 0      ? State::Off
                                : starts_inside ? State::Counting
                                                : State::Idle) {}

void ReasoningBudgetMeter::push(std::string_view piece) {
    if (m_state == State::Idle) {
        m_tail += piece;
        const std::size_t open = m_tail.find(kThinkOpenTag);
        if (open == std::string::npos) {
            keep_tail(m_tail);
            return;
        }
        // The token that opened the block is not a reasoning token; text after
        // the tag in the same piece is only kept for close detection.
        m_tail.erase(0, open + kThinkOpenTag.size());
        m_state = State::Counting;
        if (m_tail.find(kThinkCloseTag) != std::string::npos)
            m_state = State::Done;
        keep_tail(m_tail);
        return;
    }
    if (m_state != State::Counting)
        return;
    ++m_count;
    m_tail += piece;
    if (m_tail.find(kThinkCloseTag) != std::string::npos) {
        m_state = State::Done;
        m_tail.clear();
        return;
    }
    keep_tail(m_tail);
}

bool ReasoningBudgetMeter::due() const {
    if (m_state != State::Counting || m_count < m_budget)
        return false;
    if (m_count - m_budget >= kMaxOverrun)
        return true;
    return !ends_in_partial_utf8(m_tail) && !ends_in_partial_tag(m_tail, kThinkCloseTag);
}

void ReasoningBudgetMeter::closed() {
    m_state = State::Done;
    m_fired = true;
    m_tail.clear();
}

} // namespace xllama
