// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "courtyard.h"
#include "trace.h"

#include "xllama/dialogue.h"
#include "xllama/utf8_utils.h"

#include <chrono>
#include <cstdlib>

namespace xllama::lantern_gate {

struct Input {
    Direction move = Direction::Still;
    int menu = 0;
    bool confirm = false;
    bool cancel = false;
};

// XInput's vertical axis is positive toward the north. Use the dominant
// component to prevent a diagonal push from taking two grid steps.
inline Input controller_input(short x, short y, bool up, bool down, bool a, bool b) {
    Input input{Direction::Still, int(down) - int(up), a, b};
    const int horizontal = std::abs(int(x));
    const int vertical = std::abs(int(y));
    if (horizontal >= 13500 || vertical >= 13500) {
        if (horizontal > vertical)
            input.move = x > 0 ? Direction::East : Direction::West;
        else
            input.move = y > 0 ? Direction::North : Direction::South;
    }
    return input;
}

enum class Panel { Explore, Questions, Reply, Locked };

struct Scene {
    using Clock = std::chrono::steady_clock;
    explicit Scene(Dialogue* worker = nullptr, Trace* trace = nullptr)
        : worker_(worker), trace_(trace) {}

    void drawn(Clock::time_point now) const {
        if (trace_)
            trace_->drawn(now, panel == Panel::Reply &&
                                       generated_.find_first_not_of(" \r\n\t") != std::string::npos
                                   ? reply_id_
                                   : 0);
    }
    void close(Clock::time_point now) {
        dismiss(now);
        if (trace_)
            trace_->mark(now, "close");
    }

    Courtyard world;
    Panel panel = Panel::Explore;
    int choice = 0;
    static constexpr std::string_view questions[] = {"Where is the key?", "What lies beyond?",
                                                     "Let me through."};

    bool generating() const {
        return turn_ != 0;
    }
    bool has_generated_reply() const {
        return !turn_ && !generated_.empty();
    }
    bool draining() const {
        return draining_ != 0;
    }

    std::string_view source() const {
        if (!worker_)
            return "SCRIPTED DIALOGUE";
        if (panel == Panel::Reply && !turn_ && generated_.empty())
            return "SCRIPTED FALLBACK";
        return turn_ ? "LOCAL AI    /    GENERATING" : "LOCAL AI";
    }

    std::string_view reply() const {
        if (!generated_.empty())
            return generated_;
        if (turn_)
            return "Mara is thinking...";

        return authored_reply();
    }

    std::string_view authored_reply() const {
        if (world.gate_open()) {
            constexpr std::string_view lines[] = {
                "The key stays in the lock. Leave it for the dawn patrol.",
                "Follow the high road. You'll see the harbour before sunrise.",
                "The way is clear. Go north, and mind the wet stones."};
            return lines[choice];
        }
        if (world.has_key()) {
            constexpr std::string_view lines[] = {
                "In your hand, traveller. Try it in the lock to the north.",
                "A winding path to the harbour. That key is your way out.",
                "You've earned your passage. Use the key at the north gate."};
            return lines[choice];
        }
        constexpr std::string_view lines[] = {
            "I left it on the stones by the west well. Look for the blue lantern.",
            "The harbour road. I can hear the bells from here on still nights.",
            "Even I need that key. Look beside the blue lantern to the west."};
        return lines[choice];
    }

    // One tick at 60 Hz. Keep button edges across panel transitions.
    void tick(Input input, Clock::time_point now = Clock::now()) {
        const bool confirm = input.confirm && !previous_.confirm;
        const bool cancel = input.cancel && !previous_.cancel;
        const bool select = input.menu && input.menu != previous_.menu;
        const bool changed = input.move != previous_.move;
        previous_ = input;
        if (panel == Panel::Questions || panel == Panel::Locked)
            world.step(Direction::Still, false); // Release the interaction that opened the panel.
        if (panel != Panel::Explore && cancel) {
            dismiss(now);
        } else if (panel == Panel::Questions) {
            if (select)
                choice = (choice + input.menu + 3) % 3;
            if (confirm) {
                panel = Panel::Reply;
                if (worker_) {
                    turn_ = worker_->start(
                        prompt(),
                        std::string(questions[choice]) +
                            "\nReply as Mara. Rephrase only this fact in one short line: " +
                            std::string(authored_reply()));
                    reply_id_ = turn_;
                    if (trace_)
                        trace_->mark(now, turn_ ? "accepted" : "fallback_busy", turn_);
                    deadline_ = now + std::chrono::seconds(90);
                } else if (trace_)
                    trace_->mark(now, "scripted");
            }
        } else if (panel == Panel::Reply && confirm) {
            dismiss(now);
            panel = Panel::Questions;
        } else if (panel == Panel::Locked) {
            if (confirm)
                dismiss(now);
        } else {
            // Moving away from Mara dismisses her reply but never waits for decode.
            Direction direction = Direction::Still;
            if (changed || delay_ == 0) {
                direction = input.move;
                delay_ = 8;
            } else {
                --delay_;
            }
            const auto action = world.step(direction, confirm);
            if (panel == Panel::Reply && world.interaction() != Action::Talk)
                dismiss(now);
            switch (action) {
            case Action::Talk:
                choice = 0;
                panel = Panel::Questions;
                break;
            case Action::Locked:
                panel = Panel::Locked;
                break;
            case Action::Restart:
                dismiss(now);
                choice = 0;
                if (worker_)
                    worker_->reset_history();
                break;
            default:
                break;
            }
        }
        if (worker_)
            poll(now);
    }

  private:
    std::string prompt() const {
        std::string role =
            "You are Mara, the night watch. Answer the traveller in one short sentence. "
            "Beyond the north gate lies the harbour road. ";
        if (world.gate_open())
            role += "The gate is open. The key is in the lock. ";
        else if (world.has_key())
            role += "The gate is locked. The traveller carries the brass key. ";
        else
            role += "The gate is locked. The traveller has no key. ";
        role += world.objective();
        return role;
    }

    void dismiss(Clock::time_point now) {
        if (turn_) {
            draining_ = turn_;
            const bool accepted = worker_->cancel(turn_);
            if (trace_)
                trace_->mark(now, accepted ? "cancel" : "dismiss", turn_);
        }
        turn_ = 0;
        generated_.clear();
        partial_.clear();
        panel = Panel::Explore;
    }

    void poll(Clock::time_point now) {
        if (turn_ && now >= deadline_) {
            if (trace_)
                trace_->mark(now, "fallback_timeout", turn_);
            dismiss(now);
            panel = Panel::Reply; // Keep the authored line until the player closes it.
        }
        // Poll while walking too. A cancelled turn owns the worker until drained.
        auto update = worker_->poll();
        if (update && trace_ && update->state != DialogueState::Streaming) {
            trace_->mark(update->finished_at, "worker_finished", update->turn);
            trace_->mark(now, "worker_released", update->turn);
        }
        if (update && update->turn == draining_ && update->state != DialogueState::Streaming)
            draining_ = 0;
        if (!update || update->turn != turn_)
            return;
        if (update->state == DialogueState::Streaming) {
            partial_ += update->text;
            auto n = partial_.size();
            while (n && ends_in_partial_utf8(std::string_view(partial_).substr(0, n)))
                --n;
            generated_.append(partial_, 0, n);
            partial_.erase(0, n);
            return;
        }
        turn_ = 0;
        partial_.clear();
        generated_.clear();
        if (update->state == DialogueState::Completed) {
            generated_ = std::move(update->text);
            while (ends_in_partial_utf8(generated_))
                generated_.pop_back();
        }
        if (trace_) {
            const char* event = "completed";
            if (generated_.empty())
                event = update->state == DialogueState::Cancelled ? "fallback_cancelled"
                        : update->state == DialogueState::Failed && !update->empty_reply
                            ? "fallback_error"
                            : "fallback_empty";
            trace_->mark(now, event, update->turn);
        }
    }

    Dialogue* worker_;
    Trace* trace_;
    uint64_t reply_id_ = 0;
    uint64_t turn_ = 0;
    uint64_t draining_ = 0;
    Clock::time_point deadline_{};
    std::string generated_, partial_;
    Input previous_;
    int delay_ = 0;
};

} // namespace xllama::lantern_gate
