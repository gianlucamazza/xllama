// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Whether a transient job can run next to the resident chat model: the one
// fit-or-release rule for every model that loads per use (an image, a
// transcription), shared by the GUI, the LAN API and the headless flags.
//
// History (#548): image generation used to run with the chat session always
// kept resident. Measured on a Series S
// (bench/results/2026-11-25-diffusion-coexistence/), SD-Turbo adds 2.5-3.2 GB
// to the working set over whatever is resident, inside an app limit of
// 5120 MB; with lfm25-8b-a1b resident (3574 MB after context) the UNet load
// failed with "bad allocation". Always releasing the session costs every
// small model a reload after each job; never releasing fails the large ones.
// So the decision is the memory: release the resident session first only when
// the job's measured headroom does not fit, the same way device training
// frees it.
//
// The headroom is data, not code: the catalogue entry of the job's model
// carries it (ManifestEntry::headroom_mb, catalogue.h), measured on a Series S
// as the largest working-set increase the job adds over the process. A model
// without a measurement (0) always releases: an unmeasured job must not be the
// one that fails a resident model with "bad allocation".
//
// Memory is not the only reason. ONNX Runtime GenAI holds one process-wide set
// of DirectML objects and closes it when any DirectML model is destroyed, so a
// second one leaves the first with a dead device: every later chat turn failed
// with SEH 0xC0000005 until the model was loaded again. Two GenAI DirectML
// models are therefore never loaded together, whatever the memory.
#pragma once

#include "xllama/routing_policy.h"
#include "xllama/session_hub.h"

#include <cstddef>
#include <mutex>
#include <string_view>

namespace xllama {

// True when a job with |headroom_mb| would not fit next to the resident
// session at |working_set_mb| under |app_limit_mb|. An unknown limit (0: a
// host build) never releases; an unmeasured headroom (0) always does.
inline constexpr bool transient_job_needs_release(std::size_t headroom_mb,
                                                  std::size_t working_set_mb,
                                                  std::size_t app_limit_mb) {
    return app_limit_mb != 0 && (headroom_mb == 0 || working_set_mb + headroom_mb > app_limit_mb);
}

// True when |job_model| and |resident_model| (catalogue ids) are both GenAI
// DirectML models, which cannot be loaded at the same time (see above). The
// image pipeline uses ONNX Runtime without GenAI and is not one.
inline constexpr bool transient_job_shares_dml(std::string_view job_model,
                                               std::string_view resident_model) {
    return model_is_dml(job_model) && model_is_dml(resident_model);
}

// Apply the decision before the job loads |job_model|. The caller holds hub.mtx
// (lock order: compute permit, then hub.mtx). Returns true when the resident
// session was released; the next chat turn reloads it, and hub.generation
// tells the GUI its KV-reuse state is gone.
inline bool make_room_for_transient_job_locked(SessionHub& hub, std::string_view job_model,
                                               std::size_t headroom_mb, std::size_t working_set_mb,
                                               std::size_t app_limit_mb) {
    if (!hub.session || !(transient_job_shares_dml(job_model, hub.model) ||
                          transient_job_needs_release(headroom_mb, working_set_mb, app_limit_mb)))
        return false;
    hub.reset_locked();
    return true;
}

// make_room_for_transient_job_locked for callers that do not hold hub.mtx yet
// (they must already hold the compute permit, which comes first).
inline bool make_room_for_transient_job(SessionHub& hub, std::string_view job_model,
                                        std::size_t headroom_mb, std::size_t working_set_mb,
                                        std::size_t app_limit_mb) {
    std::lock_guard<std::mutex> lk(hub.mtx);
    return make_room_for_transient_job_locked(hub, job_model, headroom_mb, working_set_mb,
                                              app_limit_mb);
}

} // namespace xllama
