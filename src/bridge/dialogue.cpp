// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/dialogue.h"
#include "xllama/prompt_budget.h"

#include <exception>
#include <utility>

namespace xllama {

Dialogue::Dialogue(SessionHub& hub, SessionParams params, int max_tokens)
    : hub_(hub), params_(std::move(params)), max_tokens_(max_tokens),
      worker_(&Dialogue::run, this) {}

Dialogue::~Dialogue() {
    {
        std::lock_guard lock(mutex_);
        closing_ = true;
        abort_ = true;
    }
    ready_.notify_one();
    worker_.join();
}

uint64_t Dialogue::start(std::string system, std::string user) {
    std::lock_guard lock(mutex_);
    if (active_ || terminal_)
        return 0;
    system_ = std::move(system);
    user_ = std::move(user);
    abort_ = false;
    active_ = true;
    ++turn_;
    ready_.notify_one();
    return turn_;
}

void Dialogue::reset_history() {
    std::lock_guard lock(mutex_);
    reset_history_ = true;
}

bool Dialogue::cancel(uint64_t turn) {
    std::lock_guard lock(mutex_);
    if (!active_ || turn != turn_)
        return false;
    abort_ = true;
    preview_.clear();
    return true;
}

std::optional<DialogueUpdate> Dialogue::poll() {
    std::lock_guard lock(mutex_);
    if (terminal_)
        return std::exchange(terminal_, std::nullopt);
    if (preview_.empty())
        return std::nullopt;
    return DialogueUpdate{turn_, DialogueState::Streaming, std::exchange(preview_, {})};
}

InferenceResult Dialogue::generate(int& dropped) {
    InferenceResult result;
    std::unique_lock resident(hub_.mtx, std::try_to_lock);
    if (!resident) {
        result.error_msg = "Session busy";
        return result;
    }
    if (max_tokens_ <= 0) {
        result.error_msg = "Dialogue needs a positive token limit";
        return result;
    }
    auto* session = hub_.ensure_locked(params_.model_path, params_, &result.error_msg);
    if (!session || abort_)
        return result;

    const auto fmt = chat_format_for(params_.model_path, false);
    const int ctx = session->context_length();
    auto fit = fit_prompt(fmt, system_, history_, user_, ctx, max_tokens_,
                          [&](const std::string& p) { return session->count_tokens(p); });
    if (!fit.fits) {
        result.error_msg =
            prompt_too_long_message("final user message", fit.n_tokens, max_tokens_, ctx);
        return result;
    }
    dropped = fit.dropped;
    GenerateParams request;
    request.prompt = std::move(fit.prompt);
    request.stop_sequences = fmt.stop_sequences;
    request.n_predict = max_tokens_;
    request.abort_flag = &abort_;
    request.on_token = [this, full = false](std::string_view bytes) mutable {
        std::lock_guard lock(mutex_);
        // Coalesce into one bounded preview. A slow reader still gets the
        // authoritative reply at completion. Never block decode on a reader.
        constexpr size_t capacity = 64 * 1024;
        if (abort_ || full)
            return;
        full = bytes.size() > capacity - preview_.size();
        if (!full)
            preview_.append(bytes);
    };
    if (abort_)
        return result;
    return session->generate(request);
}

void Dialogue::run() {
    std::unique_lock lock(mutex_);
    for (;;) {
        ready_.wait(lock, [&] { return active_ || closing_; });
        if (closing_)
            return;
        const bool reset = std::exchange(reset_history_, false);
        lock.unlock();
        if (reset)
            history_.clear();
        InferenceResult result;
        int dropped = 0;
        try {
            if (!abort_)
                result = generate(dropped);
        } catch (const std::exception& e) {
            result.error_msg = e.what();
        } catch (...) {
            result.error_msg = "Dialogue generation failed";
        }
        lock.lock();
        if (closing_)
            return;
        preview_.clear();
        active_ = false;
        if (!result.stalled && (result.user_cancelled(abort_) || (abort_ && result.success) ||
                                (abort_ && result.error_msg.empty()))) {
            terminal_ = DialogueUpdate{turn_, DialogueState::Cancelled, {}};
        } else if (!result.success ||
                   result.output_text.find_first_not_of(" \r\n\t") == std::string::npos) {
            if (result.error_msg.empty())
                result.error_msg = "No dialogue reply";
            terminal_ = DialogueUpdate{turn_, DialogueState::Failed, std::move(result.error_msg)};
            terminal_->empty_reply = result.success;
        } else {
            history_.erase(history_.begin(), history_.begin() + dropped);
            history_.push_back({std::move(user_), result.output_text});
            terminal_ =
                DialogueUpdate{turn_, DialogueState::Completed, std::move(result.output_text)};
        }
        terminal_->finished_at = std::chrono::steady_clock::now();
    }
}

} // namespace xllama
