// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "xllama/compute_admission.h"
#include "xllama/model_write.h"
#include "xllama/session_hub.h"

namespace xllama {

// One synchronous Developer Mode job. The worker must keep this guard outside
// the entire lifetime of its reader, graph and terminal drain. An idle,
// reusable interactive session would need separate ownership (ADR 0020).
class StreamedJob {
  public:
    StreamedJob(SessionHub& hub, ComputeJobAdmission& compute, ModelWriteGate& writers,
                uint64_t selection)
        : hub_(hub), selection_(selection) {
        auto permit = compute.try_acquire();
        if (!permit)
            return;
        auto writer = writers.try_acquire();
        if (!writer.owns_lock())
            return;
        std::unique_ptr<Session> previous;
        {
            std::unique_lock<std::mutex> lock(hub.mtx, std::try_to_lock);
            if (!lock || hub.preloading || hub.streamed_job_ ||
                !hub.model_selection.latest(selection))
                return;
            hub.streamed_job_ = true;
            previous = std::move(hub.session);
            hub.model.clear();
            hub.residency.released();
            ++hub.generation;
        }
        permit_ = std::move(permit);
        writer_ = std::move(writer);
        // Release outside mtx, before the caller can allocate a replacement.
        previous.reset();
    }
    StreamedJob(const StreamedJob&) = delete;
    StreamedJob& operator=(const StreamedJob&) = delete;
    bool current() const {
        return permit_ && hub_.model_selection.latest(selection_);
    }
    ~StreamedJob() {
        if (!permit_)
            return;
        std::lock_guard<std::mutex> lock(hub_.mtx);
        hub_.streamed_job_ = false;
        ++hub_.generation;
        // The lock drops before writer_, then permit_ (its callback may re-enter).
    }

  private:
    SessionHub& hub_;
    uint64_t selection_;
    ComputeJobAdmission::Handle permit_;
    ModelWriteGate::Permit writer_;
};

} // namespace xllama
