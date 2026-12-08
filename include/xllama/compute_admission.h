// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Process-wide admission for resource-heavy UWP jobs.

#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace xllama {

// Bounded first-request wait while startup pre-load owns the slot. 150 × 100 ms
// matches the existing LAN API warm-up window (docs/api-endpoint.md).
inline constexpr int kComputePreloadWaitAttempts = 150;
inline constexpr int kComputePreloadWaitSliceMs = 100;

// A single-slot gate for compute work that competes for console resources but
// does not necessarily use the resident Session (for example, diffusion and
// device training). Permit destruction may happen on a different thread from
// acquisition; the shared token keeps the lease alive across async callbacks.
class ComputeJobAdmission {
    struct State {
        std::atomic<bool> active{false};
        // Guards on_release, and the release itself against on_next_release, so
        // a callback armed while the slot is held is never lost. try_acquire
        // does not take it.
        std::mutex release_mtx;
        std::function<void()> on_release;
    };

  public:
    class Permit {
      public:
        Permit(const Permit&) = delete;
        Permit& operator=(const Permit&) = delete;
        ~Permit() {
            std::function<void()> released;
            {
                std::lock_guard<std::mutex> lock(m_state->release_mtx);
                m_state->active.store(false, std::memory_order_release);
                released.swap(m_state->on_release);
            }
            run_release_callback(released);
        }

      private:
        friend class ComputeJobAdmission;
        explicit Permit(std::shared_ptr<State> state) : m_state(std::move(state)) {}
        std::shared_ptr<State> m_state;
    };

    using Handle = std::shared_ptr<Permit>;

    Handle try_acquire() {
        bool expected = false;
        if (!m_state->active.compare_exchange_strong(expected, true, std::memory_order_acquire,
                                                     std::memory_order_relaxed))
            return {};
        Permit* permit;
        try {
            permit = new Permit(m_state);
        } catch (...) {
            m_state->active.store(false, std::memory_order_release);
            throw;
        }
        // shared_ptr deletes permit itself if allocating its control block fails.
        return Handle(permit);
    }

    // Run |fn| once, when the permit held now is released; at once if the slot
    // is already free. This is how a job that found the slot busy tries again
    // without polling. There is one waiter slot: a later call replaces an
    // earlier one that has not run. |fn| runs on the thread that releases the
    // permit (a LAN worker or the UI thread) after the slot is free, so it must
    // not block: hand the work to another thread or a dispatcher. It gets no
    // permit and must acquire one itself; another job may win the slot first.
    // An exception from |fn| is swallowed, because it runs in a destructor.
    void on_next_release(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lock(m_state->release_mtx);
            if (m_state->active.load(std::memory_order_acquire)) {
                m_state->on_release = std::move(fn);
                return;
            }
        }
        run_release_callback(fn);
    }

  private:
    static void run_release_callback(const std::function<void()>& fn) noexcept {
        if (!fn)
            return;
        try {
            fn();
        } catch (...) {
        }
    }

    std::shared_ptr<State> m_state = std::make_shared<State>();
};

inline ComputeJobAdmission& process_compute_job_admission() {
    static ComputeJobAdmission admission;
    return admission;
}

inline ComputeJobAdmission::Handle try_acquire_compute_job() {
    return process_compute_job_admission().try_acquire();
}

// Only the first caller may advertise the startup-wait state. A failed second
// admission must not clear a still-running preload's flag.
inline bool claim_session_preload(std::atomic<bool>& preloading) {
    bool expected = false;
    return preloading.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                              std::memory_order_acquire);
}

// Retry try_acquire while `preloading` is set. Any other occupied slot returns
// empty immediately so callers can report busy. `sleep_fn` is injected so the
// host suite can cover wait, timeout, and no-wait without sleeping 15 s.
template <typename SleepFn>
ComputeJobAdmission::Handle try_acquire_while_preloading(ComputeJobAdmission& admission,
                                                         const std::atomic<bool>& preloading,
                                                         int max_attempts, SleepFn&& sleep_fn) {
    for (int i = 0; i < max_attempts; ++i) {
        if (auto permit = admission.try_acquire())
            return permit;
        if (!preloading.load(std::memory_order_acquire))
            return {};
        sleep_fn();
    }
    return admission.try_acquire();
}

// Retry try_acquire while another admitted job holds the slot, up to
// `max_attempts` sleeps (#1168, ADR 0008 amendment). It does not run while
// `preloading` is set: the pre-load wait above owns that case, and this returns
// empty at once so the caller does not wait twice. `sleep_fn` is injected as
// above.
template <typename SleepFn>
ComputeJobAdmission::Handle try_acquire_within_wait(ComputeJobAdmission& admission,
                                                    const std::atomic<bool>& preloading,
                                                    int max_attempts, SleepFn&& sleep_fn) {
    if (preloading.load(std::memory_order_acquire))
        return {};
    for (int i = 0; i < max_attempts; ++i) {
        if (auto permit = admission.try_acquire())
            return permit;
        sleep_fn();
    }
    return admission.try_acquire();
}

inline ComputeJobAdmission::Handle
try_acquire_compute_job_while_preloading(const std::atomic<bool>& preloading,
                                         int max_attempts = kComputePreloadWaitAttempts) {
    return try_acquire_while_preloading(
        process_compute_job_admission(), preloading, max_attempts,
        [] { std::this_thread::sleep_for(std::chrono::milliseconds(kComputePreloadWaitSliceMs)); });
}

} // namespace xllama
