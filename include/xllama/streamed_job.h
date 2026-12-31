// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "xllama/compute_admission.h"
#include "xllama/model_write.h"
#include "xllama/session_hub.h"
#include <optional>

namespace xllama {

// One worker transition (ADR 0020). No requested load means a synchronous
// probe or retirement. A matching stream is checked out for one turn.
// Unpublished owners drain on this worker before either permit is released.
class StreamedJob {
  public:
    StreamedJob(SessionHub& hub, ComputeJobAdmission& compute, ModelWriteGate& writers,
                uint64_t selection, std::optional<StreamedLoad> requested = std::nullopt)
        : hub_(hub), selection_(selection), requested_(std::move(requested)) {
        if (requested_ && !requested_->valid())
            return;
        auto permit = compute.try_acquire();
        if (!permit)
            return;
        auto writer = writers.try_acquire();
        if (!writer.owns_lock())
            return;
        std::unique_ptr<Session> previous;
        std::unique_ptr<StreamedSession> retired;
        {
            std::unique_lock<std::mutex> lock(hub.mtx, std::try_to_lock);
            if (!lock || hub.preloading || hub.streamed_job_ ||
                !hub.model_selection.latest(selection))
                return;
            if (hub.idle_stream_ && hub.idle_stream_->worker != std::this_thread::get_id())
                return;
            hub.stream_model_ = requested_ ? requested_->model : std::string{};
            hub.streamed_job_ = true;
            if (hub.idle_stream_ && !hub.discard_stream_ && requested_ &&
                requested_->matches(hub.idle_stream_->load)) {
                active_ = std::move(hub.idle_stream_);
                reused_ = true;
            } else {
                retired = std::move(hub.idle_stream_);
                previous = std::move(hub.session);
                hub.model.clear();
                hub.residency.released();
                ++hub.generation;
            }
            hub.discard_stream_ = false;
        }
        permit_ = std::move(permit);
        writer_ = std::move(writer);
        // Release outside mtx, before the caller can allocate a replacement.
        previous.reset();
        retired.reset();
        if (active_ && (!active_->ready() || !active_->usable())) {
            active_.reset();
            reused_ = false;
            std::lock_guard<std::mutex> lock(hub.mtx);
            hub.residency.released();
            ++hub.generation;
        }
    }
    StreamedJob(const StreamedJob&) = delete;
    StreamedJob& operator=(const StreamedJob&) = delete;
    bool current() const {
        return permit_ && !hub_.discard_stream_ && hub_.model_selection.latest(selection_);
    }
    StreamedSession* session() const {
        return current() ? active_.get() : nullptr;
    }
    // Invoke the factory only after retirement and admission. In particular
    // a busy or reused job must never allocate a second model.
    template <class Factory> bool open(Factory&& create) {
        if (!current() || active_ || parked_ || !requested_ || attempted_)
            return false;
        attempted_ = true;
        auto candidate = create();
        if (!candidate || !current() || candidate->worker != std::this_thread::get_id() ||
            !requested_->matches(candidate->load) || !candidate->usable())
            return false;
        active_ = std::move(candidate);
        return true;
    }
    bool park(SessionOwner by) {
        if (!active_ || !current() || by == SessionOwner::None || !active_->ready() ||
            !active_->usable())
            return false;
        std::lock_guard<std::mutex> lock(hub_.mtx);
        if (!current())
            return false;
        if (reused_)
            hub_.residency.used(by);
        else
            hub_.residency.loaded(by);
        hub_.idle_stream_ = std::move(active_);
        parked_ = true;
        return true;
    }
    ~StreamedJob() {
        if (!permit_)
            return;
        active_.reset();
        std::lock_guard<std::mutex> lock(hub_.mtx);
        hub_.streamed_job_ = false;
        hub_.stream_model_.clear();
        if (!parked_) {
            hub_.residency.released();
            ++hub_.generation;
        }
        // The lock drops before writer_, then permit_ (its callback may re-enter).
    }

  private:
    SessionHub& hub_;
    uint64_t selection_;
    std::optional<StreamedLoad> requested_;
    bool attempted_ = false;
    bool reused_ = false;
    bool parked_ = false;
    ComputeJobAdmission::Handle permit_;
    ModelWriteGate::Permit writer_;
    std::unique_ptr<StreamedSession> active_;
};

} // namespace xllama
