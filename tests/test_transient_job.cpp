// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/transient_job.h"

#include <memory>
#include <string>

namespace {
struct StubSession final : xllama::Session {
    xllama::InferenceResult generate(const xllama::GenerateParams&) override {
        return {};
    }
    int count_tokens(const std::string&) override {
        return 0;
    }
};

constexpr std::size_t kLimit = 5120;   // Series S, Game designation
constexpr std::size_t kSdTurbo = 3250; // catalogue headroom_mb, sd-turbo-fp16
constexpr std::size_t kWhisper = 650;  // catalogue headroom_mb, whisper-base-cpu-fp32
} // namespace

TEST_CASE("transient job: release the chat session only when the job would not fit") {
    using xllama::transient_job_needs_release;
    // SD-Turbo next to the working sets after context of the 2026-11-25 receipt.
    CHECK_FALSE(transient_job_needs_release(kSdTurbo, 345, kLimit));  // lfm25-350m: generated
    CHECK_FALSE(transient_job_needs_release(kSdTurbo, 1838, kLimit)); // llama32-3b: generated
    CHECK(transient_job_needs_release(kSdTurbo, 3574, kLimit)); // lfm25-8b-a1b: bad allocation
    // Whisper fits next to the largest catalogue chat model.
    CHECK_FALSE(transient_job_needs_release(kWhisper, 3574, kLimit));
    // The boundary: exactly at the limit fits, one MB over releases.
    CHECK_FALSE(transient_job_needs_release(kSdTurbo, kLimit - kSdTurbo, kLimit));
    CHECK(transient_job_needs_release(kSdTurbo, kLimit - kSdTurbo + 1, kLimit));
    // An unmeasured job always releases; a host build (no limit) never does.
    CHECK(transient_job_needs_release(0, 345, kLimit));
    CHECK_FALSE(transient_job_needs_release(kSdTurbo, 100000, 0));
    CHECK_FALSE(transient_job_needs_release(0, 100000, 0));
}

TEST_CASE("transient job: make_room releases through the hub and bumps its generation") {
    using xllama::make_room_for_transient_job_locked;
    xllama::SessionHub hub;
    CHECK_FALSE(make_room_for_transient_job_locked(hub, kSdTurbo, 4000, kLimit)); // none resident
    hub.session = std::make_unique<StubSession>();
    hub.model = "lfm25-8b-a1b";
    const auto gen = hub.generation;
    CHECK_FALSE(make_room_for_transient_job_locked(hub, kSdTurbo, 1000, kLimit)); // fits
    CHECK(hub.session);
    CHECK(make_room_for_transient_job_locked(hub, kSdTurbo, 3574, kLimit));
    CHECK_FALSE(hub.session);
    CHECK(hub.model.empty());
    CHECK(hub.generation == gen + 1);
}

TEST_CASE("transient job: the unlocked form takes the hub lock itself") {
    xllama::SessionHub hub;
    hub.session = std::make_unique<StubSession>();
    hub.model = "lfm25-350m";
    CHECK(xllama::make_room_for_transient_job(hub, 0, 345, kLimit));
    CHECK_FALSE(hub.session);
    CHECK(hub.mtx.try_lock()); // released on return
    hub.mtx.unlock();
}
