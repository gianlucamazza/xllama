// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// D3D12 submission protocol, free of D3D12 types so the host suite runs it:
// what a fence counter establishes after ExecuteCommandLists, the marker that
// a queue must accept before it can prove completion, and the slot that keeps
// a probe campaign alive while its submission is unresolved. The native half
// is src/bridge/d3d12_compute.h.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

namespace xllama::d3d12c {

// The time between two GPU timestamp ticks (ID3D12GraphicsCommandList::EndQuery
// on a TIMESTAMP heap) at `frequency` ticks per second
// (ID3D12CommandQueue::GetTimestampFrequency). No value when the pair does not
// increase or the frequency is unknown: such a reading is not a zero time and
// the caller must not record it as one.
inline std::optional<double> timestamp_seconds(std::uint64_t begin, std::uint64_t end,
                                               std::uint64_t frequency) {
    if (end <= begin || frequency == 0)
        return std::nullopt;
    return static_cast<double>(end - begin) / static_cast<double>(frequency);
}
inline std::optional<double> timestamp_ms(std::uint64_t begin, std::uint64_t end,
                                          std::uint64_t frequency) {
    if (end <= begin || frequency == 0)
        return std::nullopt;
    return 1000.0 * static_cast<double>(end - begin) / static_cast<double>(frequency);
}

// Size of the readback buffer ResolveQueryData fills for `queries` timestamps:
// 8 bytes each, rounded up to 256, and never empty.
inline std::uint64_t timestamp_readback_bytes(std::uint32_t queries) {
    const std::uint64_t bytes = std::uint64_t(queries) * 8;
    return bytes == 0 ? 256 : (bytes + 255) & ~std::uint64_t(255);
}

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

// One queue and one private fence. A rejected Signal may be retried on the
// same queue. Only an accepted marker may establish normal completion.
class SubmissionMarker {
  public:
    explicit SubmissionMarker(std::uint64_t issued = 0) : target_(issued) {}

    bool pending() const {
        return state_ != State::idle;
    }
    // The next target would be the removal sentinel: no further submission.
    bool exhausted() const {
        return target_ == (std::numeric_limits<std::uint64_t>::max)() - 1;
    }
    // The queue took the signal for the pending marker.
    bool accepted() const {
        return state_ == State::marked;
    }
    // The fence value of the last submission.
    std::uint64_t target() const {
        return target_;
    }

    template <typename Execute> bool submit(Execute execute) {
        if (pending() || exhausted())
            return false;
        ++target_;
        state_ = State::unmarked;
        execute();
        return true;
    }

    // `removed` asks the device. A queue that rejects the signal is live unless
    // the fence counter or the device says otherwise; either one is enough.
    template <typename Signal, typename Read, typename Removed, typename Observe>
    FenceResult retire(Signal signal, Read read, Removed removed, Observe observe) {
        if (!pending())
            return FenceResult::complete;
        if (state_ == State::unmarked) {
            if (!signal(target_)) {
                if (fence_result(target_, read()) != FenceResult::removed && !removed())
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

enum class WaitPolicy {
    event,           // sleep on the fence event in slices; 1 ms sleeps if it cannot be armed
    spin,            // yield every iteration (lowest wake-up latency, burns one core)
    spin_then_sleep, // yield for kSubmissionSpin, then 1 ms sleeps
};

// A submission still unknown after this long is reported pending. Its owner
// keeps whatever the GPU was given until a later poll establishes the outcome.
constexpr std::chrono::seconds kSubmissionWaitLimit{5};
constexpr std::chrono::microseconds kSubmissionSpin{200};
constexpr std::chrono::milliseconds kSubmissionEventSlice{100};

// The one decision after ExecuteCommandLists: complete, removed, or still
// outstanding. `Native` supplies the queue, fence, device and clock:
//   bool signal(uint64 target); uint64 completed(); bool device_removed();
//   bool arm(uint64 target); bool wait_event(milliseconds); void yield();
//   void sleep(); steady_clock::time_point now();
// It is a template parameter so the wait loop makes the native calls directly.
// The owner serialises calls and holds what the submission references while
// pending() is true. One Submission belongs to one fence for that fence's
// life: it counts the targets, and a fresh one would reuse values the fence
// has already passed and report work complete before it ran.
class Submission {
  public:
    explicit Submission(std::uint64_t issued = 0) : marker_(issued) {}

    bool pending() const {
        return marker_.pending();
    }
    bool exhausted() const {
        return marker_.exhausted();
    }
    bool accepted() const {
        return marker_.accepted();
    }
    std::uint64_t target() const {
        return marker_.target();
    }
    // A wait gave up, or the queue rejected the signal, and the marker is
    // still pending. Readable without the owner's lock.
    bool unresolved() const {
        return unresolved_.load(std::memory_order_relaxed);
    }

    // False while a marker is pending or once the targets are exhausted.
    template <typename Execute> bool submit(Execute execute) {
        return marker_.submit(execute);
    }

    // One look. Signals first when the queue has not accepted the marker yet.
    template <typename Native> FenceResult poll(Native& native) {
        return settle(retire(native, [&](std::uint64_t target) {
            return fence_result(target, native.completed());
        }));
    }

    // poll() until the outcome is known or kSubmissionWaitLimit has passed.
    template <typename Native> FenceResult wait(Native& native, WaitPolicy policy) {
        const auto start = native.now();
        const auto deadline = start + kSubmissionWaitLimit;
        auto now = start;
        const auto result = retire(native, [&](std::uint64_t target) {
            return wait_accepted_fence_until(
                target, policy != WaitPolicy::event, [&] { return native.completed(); },
                [&] { return native.arm(target); },
                [&] {
                    const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - now);
                    return native.wait_event((std::min)(left, kSubmissionEventSlice));
                },
                [&] {
                    if (policy == WaitPolicy::spin ||
                        (policy == WaitPolicy::spin_then_sleep && now - start < kSubmissionSpin))
                        native.yield();
                    else
                        native.sleep();
                },
                [&] {
                    now = native.now();
                    return now >= deadline;
                });
        });
        if (result == FenceResult::pending || result == FenceResult::signal_rejected)
            unresolved_.store(true, std::memory_order_relaxed);
        return settle(result);
    }

  private:
    template <typename Native, typename Observe>
    FenceResult retire(Native& native, Observe observe) {
        return marker_.retire([&](std::uint64_t target) { return native.signal(target); },
                              [&] { return native.completed(); },
                              [&] { return native.device_removed(); }, observe);
    }
    FenceResult settle(FenceResult result) {
        if (!marker_.pending())
            unresolved_.store(false, std::memory_order_relaxed);
        return result;
    }

    SubmissionMarker marker_;
    std::atomic<bool> unresolved_{false};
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
