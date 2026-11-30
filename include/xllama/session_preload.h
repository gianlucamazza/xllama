// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Background pre-load of the resident session: admission, the retry when the
// compute permit is busy, and the log lines (#850).
//
// A pre-load that finds the permit held (a LAN request, an image, training)
// does not load and does not wait. It logs one line and asks the permit to call
// |retry| when it is released, so the model still becomes resident with no
// user action. The caller's |retry| must only schedule a new pre-load (for the
// model selected at that time) and return; see ComputeJobAdmission::
// on_next_release for the thread it runs on.

#pragma once

#include "xllama/compute_admission.h"

#include <atomic>
#include <functional>
#include <string>
#include <utility>

namespace xllama {

enum class SessionPreload {
    Loaded,            // the session is resident
    LoadFailed,        // admitted, but the load failed; the next Run loads and reports
    AlreadyPreloading, // another pre-load owns hub.preloading; nothing was scheduled
    Deferred,          // permit busy; |retry| runs when it is released
};

inline std::string preload_done_log_line(const std::string& model) {
    return "[xllama] session preload done: model '" + model + "'\n";
}

inline std::string preload_failed_log_line(const std::string& err) {
    return "[xllama] session preload failed (non-fatal): " + err + "\n";
}

inline std::string preload_deferred_log_line(const std::string& model) {
    return "[xllama] session preload skipped: model '" + model +
           "': compute permit busy, retrying when it is released\n";
}

inline std::string preload_already_running_log_line(const std::string& model) {
    return "[xllama] session preload skipped: model '" + model + "': another preload is running\n";
}

// |load| is bool(std::string* err) and runs with the permit held and
// |preloading| set; it takes the SessionHub mutex itself (lock order: permit,
// then mutex). |log| takes one complete line. Call from a worker thread: |load|
// blocks for the whole model load.
template <typename LoadFn, typename LogFn>
SessionPreload run_session_preload(ComputeJobAdmission& admission, std::atomic<bool>& preloading,
                                   const std::string& model, LoadFn&& load,
                                   std::function<void()> retry, LogFn&& log) {
    if (!claim_session_preload(preloading)) {
        log(preload_already_running_log_line(model));
        return SessionPreload::AlreadyPreloading;
    }
    // Clears the startup-wait state on every exit, after the permit is gone:
    // a waiter that sees the slot busy must still see |preloading| set.
    struct Claim {
        std::atomic<bool>& flag;
        bool held = true;
        void release() {
            if (held)
                flag.store(false, std::memory_order_release);
            held = false;
        }
        ~Claim() {
            release();
        }
    } claim{preloading};

    auto permit = admission.try_acquire();
    if (!permit) {
        // Not a pre-load any more: a request that arrives now must report busy,
        // not wait for a load that is not running. Released once: another
        // preload may claim the flag before this call returns, and its claim
        // must survive this one's exit.
        claim.release();
        log(preload_deferred_log_line(model));
        admission.on_next_release(std::move(retry));
        return SessionPreload::Deferred;
    }

    bool ok = false;
    std::string err;
    try {
        ok = load(&err);
    } catch (...) {
        err = "exception during load";
    }
    permit.reset();
    log(ok ? preload_done_log_line(model) : preload_failed_log_line(err));
    return ok ? SessionPreload::Loaded : SessionPreload::LoadFailed;
}

} // namespace xllama
