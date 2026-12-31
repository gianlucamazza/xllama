// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Single process-wide owner of the loaded model Session.
//
// Before this existed the GUI (MainPageController::m_session) and the LAN API
// (api-server.cpp g_session) each owned an independent Session: both could
// hold a model at the same time, silently breaking the "never 2x model in
// RAM" invariant EnsureSession enforced only within the GUI. The hub is the
// one owner; both surfaces lock it for the duration of a turn.
//
// SDK usage:
//   xllama::SessionHub hub;           // explicit instance (SDK)
//   auto* s = hub.ensure_locked(...); // same API as session_hub().ensure_locked()
//
// The global session_hub() function remains for backward compatibility;
// it returns a reference to a static SessionHub instance.
//
// Locking contract:
//   - Take `mtx` before touching `session` / `model`, and HOLD it across
//     ensure_locked() + generate() so a concurrent surface cannot swap the
//     resident model mid-turn. The GUI blocks on the lock (its turns are
//     serialized anyway); the API uses try_lock and reports busy.
//   - `generation` increments every time the resident session changes. A
//     surface that keeps per-conversation state tied to the live session
//     (the GUI's KV-reuse flag) must record it and drop that state when it
//     no longer matches — the other surface may have swapped models between
//     turns.
//   - `residency` records who loaded or last used the session (GUI or API)
//     and any Ollama keep_alive lease on it (session_residency.h). Every path
//     that ensures or uses the session says who it is: ensure_locked's
//     |owner| (default Gui, the fail-safe: a GUI-owned session never expires)
//     and use_locked. reset_locked releases it.
#pragma once

#include "xllama/session.h"
#include "xllama/session_preload.h"
#include "xllama/session_residency.h"
#include "xllama/session_spec.h" // same_load

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace xllama {

// SessionHub owns one resident Session at a time.
// It is a plain, constructible struct — no singleton pattern.
// The global session_hub() function provides a static instance for
// backward compatibility; SDK users may create their own instance.
// A GUI model selection frees the model switched away from on its own thread,
// which waits for SessionHub::mtx (a pre-load holds it for the whole load).
// By the time it runs the user may have selected again, so a release decides
// against the latest selection, not the one that started it (#987).
class ModelSelection {
  public:
    // A new selection; returns its number.
    std::uint64_t begin() {
        return ++latest_;
    }
    bool latest(std::uint64_t selection) const {
        return latest_.load(std::memory_order_acquire) == selection;
    }

  private:
    std::atomic<std::uint64_t> latest_{0};
};

// Whether a selection's release frees the resident model: only the latest
// selection decides, and only a model other than the one it selected.
inline bool release_switched_away(bool has_session, const std::string& resident,
                                  const std::string& selected, bool latest) {
    return latest && has_session && resident != selected;
}

// The owner worker destroys this object only after draining all graph and
// reader leases. ready() must also verify clean context and held binding.
class StreamedSession : public Session {
  public:
    explicit StreamedSession(StreamedLoad identity) : load(std::move(identity)) {}
    const StreamedLoad load;
    const std::thread::id worker = std::this_thread::get_id();
    bool usable() const noexcept override = 0;
    virtual bool ready() const noexcept = 0;
};

struct SessionHub {
    std::mutex mtx;
    std::unique_ptr<Session> session; // guarded by mtx
    std::string model;                // model id loaded into `session`; guarded by mtx
    SessionParams params;             // what `session` was loaded with; guarded by mtx
    uint64_t generation = 0;          // bumps on every resident-session change; guarded by mtx

    // True while a background pre-load owns compute admission and is loading
    // the session. Lets the LAN API and the first GUI send distinguish
    // "warming up, wait briefly" from "another job is active, report busy"
    // before they attempt mtx (observed on-console during Phase C validation).
    std::atomic<bool> preloading{false};
    // The retry of a pre-load that found |preloading| taken (session_preload.h).
    PreloadFollowUp preload_follow_up;
    // The GUI's model selections, for the release that follows each (#987).
    ModelSelection model_selection;

    SessionResidency residency; // guarded by mtx

    // Under mtx: return the resident session for |model_id|, creating it (and
    // destroying any other model's session FIRST — never 2x model in RAM) if
    // needed. On creation failure the hub is left empty and nullptr returns.
    // |owner| is the surface asking: a new session is that surface's, and a
    // GUI reuse takes an API-loaded one over (session_residency.h).
    Session* ensure_locked(const std::string& model_id, const SessionParams& sp,
                           std::string* err = nullptr, SessionOwner owner = SessionOwner::Gui) {
        if (streamed_job_ || idle_stream_) {
            if (err)
                *err = "streamed job busy";
            return nullptr;
        }
        // Reuse only the same load (ADR 0007): another adapter, context or
        // GPU-layer split is a different model in RAM, so it reloads like a
        // model switch. Matching the id alone let the first surface's load
        // win (audit F03: the API reused or skipped the GUI's LoRA).
        if (Session* resident = reusable_locked(model_id, sp)) {
            residency.used(owner);
            return resident;
        }
        session.reset(); // release the old model before loading the new one
        model.clear();
        residency.released();
        ++generation;
        auto s = Session::create(sp, err);
        if (!s)
            return nullptr;
        session = std::move(s);
        model = model_id;
        params = sp;
        residency.loaded(owner);
        ++generation;
        return session.get();
    }

    // Under mtx: the resident session if |model_id| with |sp| may reuse it, else
    // null. The one reuse decision, for ensure_locked and the GUI's fast path.
    Session* reusable_locked(const std::string& model_id, const SessionParams& sp) const {
        if (session && model == model_id && reusable_load(params, sp, session->usable()))
            return session.get();
        return nullptr;
    }

    // Under mtx: |owner| uses the resident session without ensure_locked (the
    // GUI's same-load fast path).
    void use_locked(SessionOwner owner) {
        residency.used(owner);
    }

    // Under mtx: the files behind |model_id| changed (pull, import, promotion),
    // so a resident session of it is stale even with the same parameters.
    void invalidate_locked(const std::string& model_id) {
        if ((session && model == model_id) || (streamed_job_ && stream_model_ == model_id) ||
            (idle_stream_ && idle_stream_->load.model == model_id))
            reset_locked();
    }

    // Under mtx: drop the resident session (e.g. to free RAM on demand).
    void reset_locked() {
        // Synchronous callers may invalidate reuse but cannot wait for the
        // owner under mtx. The next worker transition retires the stream.
        if (idle_stream_ || streamed_job_) {
            discard_stream_ = true;
            return;
        }
        residency.released();
        if (session) {
            session.reset();
            model.clear();
            ++generation;
        }
    }

  private:
    friend class StreamedJob;
    std::unique_ptr<StreamedSession> idle_stream_; // mutually exclusive with session
    std::string stream_model_;                     // checked out or opening, under mtx
    std::atomic<bool> discard_stream_{false};      // worker checks outside mtx
    bool streamed_job_ = false; // under mtx, reserved even while teardown waits outside mtx
};

// The process-wide hub (defined in session.cpp).
// SDK users may create their own SessionHub instance instead.
SessionHub& session_hub();

} // namespace xllama
