// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Bounded LAN connection slots and the HTTP mapping for compute admission.
// WinRT-free so the host suite can test overlap without StreamSocketListener.

#pragma once

#include "xllama/compute_admission.h"

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace xllama {

// One SSE reply plus a concurrent busy probe, health checks, and a little slack.
// The UWP listener takes a slot before dispatching a work item.
inline constexpr int kApiMaxInFlightConnections = 8;

inline constexpr int kApiHttpOk = 200;
inline constexpr int kApiHttpBusy = 503;
inline constexpr const char* kApiBusyStatus = "503 Service Unavailable";

// Bounded API admission wait (#1168). Design limits set in the ADR 0008
// amendment, not measurements: change them there first.
// The same budget as the pre-load wait, below common client timeouts.
inline constexpr int kApiBusyWaitMs = 15000;
// The holder plus three waiters is half of kApiMaxInFlightConnections, which
// leaves four slots for /health, /api/ps and probes.
inline constexpr int kApiBusyMaxWaiters = 3;
static_assert(1 + kApiBusyMaxWaiters < kApiMaxInFlightConnections,
              "API waiters must leave connection slots for health and probes");
// Polls at the pre-load wait slice.
inline constexpr int kApiBusyWaitAttempts = kApiBusyWaitMs / kComputePreloadWaitSliceMs;
// Retry-After on every API 503 busy: ceil(kApiBusyWaitMs / 1000), at least 1.
inline constexpr int kApiBusyRetryAfterSeconds = (kApiBusyWaitMs + 999) / 1000 > 0
                                                     ? (kApiBusyWaitMs + 999) / 1000
                                                     : 1;

// N-slot RAII gate for accepted TCP clients. Separate from the single compute
// permit: a connection can be admitted here and still get HTTP 503 if compute
// is occupied. Permit destruction may happen on a different thread.
class ApiConnectionGate {
    struct State {
        std::atomic<int> in_flight{0};
    };

  public:
    class Permit {
      public:
        Permit(const Permit&) = delete;
        Permit& operator=(const Permit&) = delete;
        ~Permit() {
            m_state->in_flight.fetch_sub(1, std::memory_order_acq_rel);
        }

      private:
        friend class ApiConnectionGate;
        explicit Permit(std::shared_ptr<State> state) : m_state(std::move(state)) {}
        std::shared_ptr<State> m_state;
    };

    using Handle = std::shared_ptr<Permit>;

    Handle try_acquire() {
        int cur = m_state->in_flight.load(std::memory_order_acquire);
        while (cur < kApiMaxInFlightConnections) {
            if (m_state->in_flight.compare_exchange_weak(cur, cur + 1, std::memory_order_acquire,
                                                         std::memory_order_relaxed)) {
                Permit* permit;
                try {
                    permit = new Permit(m_state);
                } catch (...) {
                    m_state->in_flight.fetch_sub(1, std::memory_order_release);
                    throw;
                }
                // shared_ptr deletes permit itself if allocating its control block fails.
                return Handle(permit);
            }
        }
        return {};
    }

    int in_flight() const {
        return m_state->in_flight.load(std::memory_order_acquire);
    }

  private:
    std::shared_ptr<State> m_state = std::make_shared<State>();
};

inline ApiConnectionGate& process_api_connection_gate() {
    static ApiConnectionGate gate;
    return gate;
}

enum class ApiSessionAdmission { Ready, HubBusy, ServerStopped };

// The JSON payload is owned by the request. A buffered write needs only its connection slot.
inline void release_api_session(std::unique_lock<std::mutex>& hub_lock,
                                ComputeJobAdmission::Handle& permit) {
    hub_lock.unlock();
    permit.reset();
}

// Check listener identity under the admitted hub lock. A rejected request owns no
// model resources by the time the caller writes its buffered error response.
template <typename IsCurrent>
ApiSessionAdmission check_api_session_admission(std::unique_lock<std::mutex>& hub_lock,
                                                ComputeJobAdmission::Handle& permit,
                                                IsCurrent&& is_current) {
    if (!hub_lock.owns_lock()) {
        permit.reset();
        return ApiSessionAdmission::HubBusy;
    }
    if (is_current())
        return ApiSessionAdmission::Ready;
    release_api_session(hub_lock, permit);
    return ApiSessionAdmission::ServerStopped;
}

// One compute request's HTTP outcome. A held permit is 200 (caller serves the
// request); an empty permit is 503 busy. A stream keeps its permit while
// generating tokens.
struct ApiComputeOutcome {
    int http_code = kApiHttpBusy;
    ComputeJobAdmission::Handle permit;
};

inline ApiComputeOutcome admit_api_compute(ComputeJobAdmission& admission) {
    ApiComputeOutcome out;
    out.permit = admission.try_acquire();
    if (out.permit)
        out.http_code = kApiHttpOk;
    return out;
}

// The count of API requests waiting for the compute permit. A request that
// cannot take a waiter slot gets 503 at once.
class ApiBusyWaiters {
  public:
    explicit ApiBusyWaiters(int max_waiters = kApiBusyMaxWaiters) : m_max(max_waiters) {}

    bool try_enter() {
        int cur = m_waiting.load(std::memory_order_acquire);
        while (cur < m_max) {
            if (m_waiting.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel,
                                                std::memory_order_acquire))
                return true;
        }
        return false;
    }
    void leave() {
        m_waiting.fetch_sub(1, std::memory_order_acq_rel);
    }
    int waiting() const {
        return m_waiting.load(std::memory_order_acquire);
    }

  private:
    const int m_max;
    std::atomic<int> m_waiting{0};
};

inline ApiBusyWaiters& process_api_busy_waiters() {
    static ApiBusyWaiters waiters;
    return waiters;
}

// One API compute admission: the startup pre-load wait, then, if another
// admitted job holds the permit, a bounded wait in one of the waiter slots.
// It runs before any response head is written. `sleep_fn` is injected so the
// host suite covers wait, timeout and the waiter cap without sleeping.
template <typename SleepFn>
ApiComputeOutcome admit_api_compute_waiting(ComputeJobAdmission& admission,
                                            const std::atomic<bool>& preloading,
                                            ApiBusyWaiters& waiters, int preload_attempts,
                                            int busy_attempts, SleepFn&& sleep_fn) {
    ApiComputeOutcome out;
    out.permit = try_acquire_while_preloading(admission, preloading, preload_attempts, sleep_fn);
    if (!out.permit && !preloading.load(std::memory_order_acquire) && waiters.try_enter()) {
        struct Leave {
            ApiBusyWaiters& w;
            ~Leave() {
                w.leave();
            }
        } leave{waiters};
        out.permit = try_acquire_within_wait(admission, preloading, busy_attempts, sleep_fn);
    }
    if (out.permit)
        out.http_code = kApiHttpOk;
    return out;
}

inline ApiComputeOutcome admit_process_api_compute(const std::atomic<bool>& preloading) {
    return admit_api_compute_waiting(
        process_compute_job_admission(), preloading, process_api_busy_waiters(),
        kComputePreloadWaitAttempts, kApiBusyWaitAttempts,
        [] { std::this_thread::sleep_for(std::chrono::milliseconds(kComputePreloadWaitSliceMs)); });
}

} // namespace xllama
