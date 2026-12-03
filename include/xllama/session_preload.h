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
//
// A pre-load that finds another pre-load running does not load either. It
// leaves |retry| in the PreloadFollowUp, and the running pre-load calls it when
// it gives the claim back (#878). Only the latest refused retry is kept: it
// reads the model selected when it runs, so older ones add nothing.

#pragma once

#include "xllama/compute_admission.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace xllama {

enum class SessionPreload {
    Loaded,            // the session is resident
    LoadFailed,        // admitted, but the load failed; the next Run loads and reports
    AlreadyPreloading, // another pre-load owns hub.preloading; |retry| runs when it ends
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
    return "[xllama] session preload skipped: model '" + model +
           "': another preload is running, retrying when it ends\n";
}

// The pre-load claim (hub.preloading) and the one retry waiting for it. Claim,
// queue and release take one mutex, so a retry queued while the owner releases
// is either run by that release or finds the claim free; it is never lost.
class PreloadFollowUp {
  public:
    // Claims |preloading|, or keeps |retry| (replacing an older one) for the
    // owner's release. True when this caller now owns the claim.
    bool claim_or_queue(std::atomic<bool>& preloading, std::function<void()> retry) {
        std::lock_guard<std::mutex> lk(mu_);
        if (claim_session_preload(preloading))
            return true;
        pending_ = std::move(retry);
        return false;
    }

    // Gives the claim back and runs the queued retry, if any, outside the lock.
    void release(std::atomic<bool>& preloading) {
        std::function<void()> next;
        {
            std::lock_guard<std::mutex> lk(mu_);
            preloading.store(false, std::memory_order_release);
            next = std::move(pending_);
            pending_ = nullptr;
        }
        if (next)
            next();
    }

  private:
    std::mutex mu_;
    std::function<void()> pending_;
};

// How the pre-loads of each model ended, for a caller that must not race the
// pre-load a model selection starts (#1123). The autopilot's set_model returns
// once the model is ready, but the ready path starts the pre-load on its own
// thread, which then holds the compute permit for the whole load; an action
// that takes the permit without waiting (generate_image, gpu_selftest,
// dump_logits) found it busy. A pre-load has settled when it Loaded, failed
// (LoadFailed), or Deferred to a permit someone else holds. AlreadyPreloading
// has not: its retry, for the model selected by then, is still to come.
class PreloadOutcomes {
  public:
    // Finished pre-loads so far: read it before the selection, pass it to
    // settled_since after.
    std::uint64_t epoch() const {
        std::lock_guard<std::mutex> lk(mu_);
        return epoch_;
    }

    void record(const std::string& model, SessionPreload result) {
        std::lock_guard<std::mutex> lk(mu_);
        ++epoch_;
        if (result != SessionPreload::AlreadyPreloading)
            settled_[model] = epoch_;
    }

    // A pre-load of |model| settled after the epoch was |since|.
    bool settled_since(std::uint64_t since, const std::string& model) const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = settled_.find(model);
        return it != settled_.end() && it->second > since;
    }

  private:
    mutable std::mutex mu_;
    std::uint64_t epoch_ = 0;
    std::map<std::string, std::uint64_t> settled_; // model -> epoch of its last settled pre-load
};

// |load| is bool(std::string* err) and runs with the permit held and
// |preloading| set; it takes the SessionHub mutex itself (lock order: permit,
// then mutex). |log| takes one complete line. Call from a worker thread: |load|
// blocks for the whole model load.
template <typename LoadFn, typename LogFn>
SessionPreload run_session_preload(ComputeJobAdmission& admission, std::atomic<bool>& preloading,
                                   PreloadFollowUp& follow_up, const std::string& model,
                                   LoadFn&& load, std::function<void()> retry, LogFn&& log) {
    if (!follow_up.claim_or_queue(preloading, retry)) {
        log(preload_already_running_log_line(model));
        return SessionPreload::AlreadyPreloading;
    }
    // Clears the startup-wait state on every exit, after the permit is gone:
    // a waiter that sees the slot busy must still see |preloading| set.
    // Releasing also runs a retry that a newer pre-load queued meanwhile.
    struct Claim {
        PreloadFollowUp& follow_up;
        std::atomic<bool>& flag;
        bool held = true;
        void release() {
            if (held)
                follow_up.release(flag);
            held = false;
        }
        ~Claim() {
            release();
        }
    } claim{follow_up, preloading};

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
