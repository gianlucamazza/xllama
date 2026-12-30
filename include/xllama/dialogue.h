// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "xllama/chat_prompt.h"
#include "xllama/session_hub.h"

#include <chrono>
#include <condition_variable>
#include <optional>
#include <thread>

namespace xllama {

enum class DialogueState { Streaming, Completed, Cancelled, Failed };

struct DialogueUpdate {
    uint64_t turn;
    DialogueState state;
    // Streaming carries new bytes. Replace the preview with the complete reply on
    // Completed, or discard it on cancellation or failure (text is the diagnostic).
    std::string text;
    // Terminal publication time, independent of the next UI poll.
    std::chrono::steady_clock::time_point finished_at{};
    bool empty_reply = false;
};

// One conversation. The hub must outlive the worker. Only the worker touches
// the hub and history. Callers keep polling until they consume a terminal update.
class Dialogue {
  public:
    Dialogue(SessionHub& hub, SessionParams params, int max_tokens);
    ~Dialogue();

    // Returns zero if busy, including an unread terminal update.
    uint64_t start(std::string system, std::string user);
    bool cancel(uint64_t turn);
    // Drop prior turns before the next request, even if an old turn is
    // draining. The caller still cancels and polls that turn as usual.
    void reset_history();
    std::optional<DialogueUpdate> poll();

  private:
    void run();
    InferenceResult generate(int& dropped);

    SessionHub& hub_;
    const SessionParams params_;
    const int max_tokens_;
    std::vector<ChatTurn> history_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::atomic<bool> abort_{false};
    bool reset_history_ = false;
    bool closing_ = false;
    bool active_ = false;
    uint64_t turn_ = 0;
    std::string system_, user_, preview_;
    std::optional<DialogueUpdate> terminal_;
    std::thread worker_;
};

} // namespace xllama
