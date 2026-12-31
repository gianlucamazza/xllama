// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/streamed_job.h"
#include "xllama/transient_job.h"
#include <future>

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

TEST_CASE("streamed job excludes preload, stale selection and competing writers") {
    using namespace xllama;
    SessionHub hub;
    ModelWriteGate writers;
    ComputeJobAdmission compute;
    const auto old = hub.model_selection.begin();
    const auto selected = hub.model_selection.begin();
    hub.session = std::make_unique<StubSession>();
    hub.model = "old";
    CHECK_FALSE(StreamedJob(hub, compute, writers, old).current());
    hub.preloading = true;
    CHECK_FALSE(StreamedJob(hub, compute, writers, selected).current());
    hub.preloading = false;
    {
        auto permit = writers.try_acquire();
        CHECK_FALSE(StreamedJob(hub, compute, writers, selected).current());
    }
    {
        auto permit = compute.try_acquire();
        CHECK_FALSE(StreamedJob(hub, compute, writers, selected).current());
    }
    CHECK(hub.session);
    CHECK(hub.generation == 0);
    CHECK_FALSE(writers.busy());
}

TEST_CASE("streamed job holds the empty slot during delayed drain and failed open") {
    using namespace xllama;
    SessionHub hub;
    ModelWriteGate writers;
    ComputeJobAdmission compute;
    const auto selected = hub.model_selection.begin();
    hub.session = std::make_unique<StubSession>();
    hub.model = "old";
    hub.residency.loaded(SessionOwner::Api);
    std::promise<void> entered, terminal;
    auto worker = std::async(std::launch::async, [&] {
        StreamedJob job(hub, compute, writers, selected);
        entered.set_value();
        terminal.get_future().wait();
        return job.current();
    });
    entered.get_future().wait();
    CHECK_FALSE(compute.try_acquire());
    CHECK_FALSE(writers.try_acquire().owns_lock());
    {
        std::lock_guard<std::mutex> lock(hub.mtx);
        CHECK_FALSE(hub.session);
        CHECK(hub.model.empty());
        CHECK(hub.residency.owner == SessionOwner::None);
        std::string err;
        CHECK_FALSE(hub.ensure_locked("replacement", {}, &err, SessionOwner::Api));
        CHECK(err == "streamed job busy");
        hub.reset_locked();
        CHECK(hub.generation == 1);
    }
    const auto latest = hub.model_selection.begin();
    terminal.set_value();
    CHECK_FALSE(worker.get());
    CHECK(hub.generation == 2);
    CHECK_FALSE(writers.busy());
    const auto fail = [&] {
        StreamedJob job(hub, compute, writers, latest);
        CHECK(job.current());
        throw std::runtime_error("admission");
    };
    CHECK_THROWS_AS(fail(), std::runtime_error);
    CHECK(hub.generation == 4);
    CHECK(StreamedJob(hub, compute, writers, latest).current());
    CHECK(hub.generation == 6);
}
