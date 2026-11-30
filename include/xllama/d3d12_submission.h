// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// D3D12 submission protocol, free of D3D12 types so the host suite runs it:
// what a fence counter establishes after ExecuteCommandLists, the marker that
// a queue must accept before it can prove completion, and the slot that keeps
// a probe campaign alive while its submission is unresolved. The native half
// is src/bridge/d3d12_compute.h.
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>

namespace xllama::d3d12c {

enum class FenceResult { complete, removed, pending, signal_rejected };

inline FenceResult fence_result(std::uint64_t target, std::uint64_t completed) {
    if (completed == (std::numeric_limits<std::uint64_t>::max)())
        return FenceResult::removed;
    return completed >= target ? FenceResult::complete : FenceResult::pending;
}

// The queue has accepted this marker. An event is a wakeup hint. Only the
// fence counter establishes completion; UINT64_MAX denotes device removal.
template <typename Read, typename Arm, typename Wait, typename Poll, typename Expired>
FenceResult wait_accepted_fence_until(std::uint64_t target, bool spin, Read read, Arm arm,
                                      Wait wait, Poll poll, Expired expired) {
    bool try_event = !spin;
    bool armed = false;
    for (;;) {
        const auto result = fence_result(target, read());
        if (result != FenceResult::pending || expired())
            return result;
        if (try_event) {
            if (!armed)
                armed = arm();
            if (armed && wait())
                continue;
            try_event = false;
        }
        poll();
    }
}

template <typename Read, typename Arm, typename Wait, typename Poll>
bool wait_accepted_fence(std::uint64_t target, bool spin, Read read, Arm arm, Wait wait,
                         Poll poll) {
    return wait_accepted_fence_until(target, spin, read, arm, wait, poll, [] { return false; }) ==
           FenceResult::complete;
}

// One queue and one private fence. A rejected Signal may be retried on the
// same queue. Only an accepted marker may establish normal completion.
class SubmissionMarker {
  public:
    bool pending() const {
        return state_ != State::idle;
    }

    template <typename Execute> bool submit(Execute execute) {
        if (pending())
            return false;
        ++target_;
        state_ = State::unmarked;
        execute();
        return true;
    }

    template <typename Signal, typename Read, typename Observe>
    FenceResult retire(Signal signal, Read read, Observe observe) {
        if (!pending())
            return FenceResult::complete;
        if (state_ == State::unmarked) {
            if (!signal(target_)) {
                if (fence_result(target_, read()) != FenceResult::removed)
                    return FenceResult::signal_rejected;
                state_ = State::idle;
                return FenceResult::removed;
            }
            state_ = State::marked;
        }
        const auto result = observe(target_);
        if (result == FenceResult::complete || result == FenceResult::removed)
            state_ = State::idle;
        return result;
    }

  private:
    enum class State { idle, unmarked, marked };
    State state_ = State::idle;
    std::uint64_t target_ = 0;
};

// Own the whole campaign before it can execute. A retry checks the old
// marker once before allocating another campaign or allowing any new work.
template <typename Commands> class ProbeSlot {
  public:
    template <typename Concrete, typename Run> bool try_run(Run run) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock || (owner_ && !owner_->try_retire()))
            return false;
        owner_.reset();
        // Transfer only an unresolved submission, including during unwinding.
        struct Campaign {
            std::unique_ptr<Commands>& retained;
            std::unique_ptr<Concrete> work = std::make_unique<Concrete>();
            ~Campaign() {
                if (work->pending())
                    retained = std::move(work);
            }
        } campaign{owner_};
        run(*campaign.work);
        return true;
    }

  private:
    std::mutex mutex_;
    std::unique_ptr<Commands> owner_;
};

} // namespace xllama::d3d12c
