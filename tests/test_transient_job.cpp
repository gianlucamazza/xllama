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
    CHECK_FALSE(make_room_for_transient_job_locked(hub, "sd-turbo-fp16", kSdTurbo, 4000,
                                                   kLimit)); // none resident
    hub.session = std::make_unique<StubSession>();
    hub.model = "lfm25-8b-a1b";
    const auto gen = hub.generation;
    CHECK_FALSE(
        make_room_for_transient_job_locked(hub, "sd-turbo-fp16", kSdTurbo, 1000, kLimit)); // fits
    CHECK(hub.session);
    CHECK(make_room_for_transient_job_locked(hub, "sd-turbo-fp16", kSdTurbo, 3574, kLimit));
    CHECK_FALSE(hub.session);
    CHECK(hub.model.empty());
    CHECK(hub.generation == gen + 1);
}

TEST_CASE("transient job: two GenAI DirectML models are never loaded together") {
    constexpr std::size_t kWhisperSmall = 1150; // catalogue headroom_mb, whisper-small-dml-fp16
    const auto released = [&](const char* job, const char* resident, std::size_t limit) {
        xllama::SessionHub hub;
        hub.session = std::make_unique<StubSession>();
        hub.model = resident;
        return xllama::make_room_for_transient_job_locked(hub, job, kWhisperSmall, 345, limit);
    };
    const char* const dml = "whisper-small-dml-fp16";
    CHECK(released(dml, "smollm2-360m-dml-fp16-v2", kLimit)); // fits, and still goes
    CHECK(released(dml, "smollm2-360m-dml-fp16-v2", 0));      // also with no known limit
    CHECK_FALSE(released(dml, "smollm2-360m-cpu-int4", kLimit));
    CHECK_FALSE(released(dml, "lfm25-350m", kLimit));
    CHECK_FALSE(released("whisper-base-cpu-fp32", "smollm2-360m-dml-fp16-v2", kLimit));
    CHECK_FALSE(released("sd-turbo-fp16", "smollm2-360m-dml-fp16-v2", kLimit));
}

TEST_CASE("transient job: the unlocked form takes the hub lock itself") {
    xllama::SessionHub hub;
    hub.session = std::make_unique<StubSession>();
    hub.model = "lfm25-350m";
    CHECK(xllama::make_room_for_transient_job(hub, "unmeasured", 0, 345, kLimit));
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

namespace {
struct TestStream final : xllama::StreamedSession {
    bool terminal = true;
    bool enabled = true;
    bool usable() const noexcept override {
        return enabled;
    }
    std::function<void()> closing;
    explicit TestStream(xllama::StreamedLoad load) : StreamedSession(std::move(load)) {}
    ~TestStream() override {
        if (closing)
            closing();
    }
    bool ready() const noexcept override {
        return terminal;
    }
    xllama::InferenceResult generate(const xllama::GenerateParams&) override {
        return {};
    }
    int count_tokens(const std::string&) override {
        return 0;
    }
};
} // namespace

TEST_CASE("streamed owner: idle retains one verified load without reserving compute") {
    using namespace xllama;
    SessionHub hub;
    ModelWriteGate writers;
    ComputeJobAdmission compute;
    const auto selected = hub.model_selection.begin();
    StreamedLoad load{"8b", {}, "volume:file", 2};
    load.params.model_path = "8b.gguf";
    uint64_t generation = 0;
    {
        StreamedJob job(hub, compute, writers, selected, load);
        REQUIRE(job.current());
        CHECK_FALSE(job.session());
        REQUIRE(job.open([&] { return std::make_unique<TestStream>(load); }));
        REQUIRE(job.park(SessionOwner::Gui));
        CHECK_FALSE(job.session());
        generation = hub.generation;
    }
    CHECK(compute.try_acquire());
    CHECK_FALSE(writers.busy());
    CHECK(hub.residency.owner == SessionOwner::Gui);
    {
        std::lock_guard<std::mutex> lock(hub.mtx);
        CHECK_FALSE(hub.reusable_locked("8b", load.params));
        CHECK_FALSE(hub.ensure_locked("8b", load.params));
    }
    bool reuse = false;
    SUBCASE("same held file and profile") {
        reuse = true;
    }
    SUBCASE("different binding") {
        load.binding = "volume:other";
    }
    SUBCASE("different cache") {
        load.slots = 512;
    }
    SUBCASE("different context") {
        ++load.params.n_ctx;
    }
    {
        StreamedJob job(hub, compute, writers, selected, load);
        REQUIRE(job.current());
        CHECK((job.session() != nullptr) == reuse);
        CHECK((hub.generation == generation) == reuse);
        if (reuse) {
            REQUIRE(job.park(SessionOwner::Api));
            CHECK(hub.residency.owner == SessionOwner::Gui);
        }
    }
    // A worker without a reuse request retires the idle stream first.
    {
        StreamedJob retire(hub, compute, writers, selected);
    }
    CHECK(hub.residency.owner == SessionOwner::None);
    CHECK(hub.generation > generation);
}

TEST_CASE("streamed owner: failed handoff drains outside the hub before releasing permits") {
    using namespace xllama;
    SessionHub hub;
    ModelWriteGate writers;
    ComputeJobAdmission compute;
    const auto selected = hub.model_selection.begin();
    StreamedLoad load{"8b", {}, "volume:file", 2};
    load.params.model_path = "8b.gguf";
    std::promise<void> entered, terminal;
    bool stale = false;
    SUBCASE("selection changed") {
        stale = true;
    }
    SUBCASE("unfinished turn") {
        stale = false;
    }
    auto worker = std::async(std::launch::async, [&] {
        StreamedJob job(hub, compute, writers, selected, load);
        auto session = std::make_unique<TestStream>(load);
        session->terminal = stale;
        session->closing = [&] {
            entered.set_value();
            terminal.get_future().wait();
        };
        const bool adopted = job.open([&] { return std::move(session); });
        if (stale)
            hub.model_selection.begin();
        return adopted && job.park(SessionOwner::Api);
    });
    if (entered.get_future().wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
        terminal.set_value();
        FAIL("worker did not retire the stream");
    }
    CHECK_FALSE(compute.try_acquire());
    CHECK_FALSE(writers.try_acquire().owns_lock());
    {
        std::unique_lock<std::mutex> lock(hub.mtx, std::try_to_lock);
        CHECK(lock.owns_lock());
        if (lock)
            CHECK_FALSE(hub.ensure_locked("other", {}));
    }
    terminal.set_value();
    CHECK_FALSE(worker.get());
    CHECK(compute.try_acquire());
    CHECK_FALSE(writers.busy());
    CHECK(hub.residency.owner == SessionOwner::None);
}

TEST_CASE("streamed owner: refuse invalid opens before allocation and retire on invalidation") {
    using namespace xllama;
    SessionHub hub;
    ModelWriteGate writers;
    ComputeJobAdmission compute;
    const auto selected = hub.model_selection.begin();
    StreamedLoad load{"8b", {}, "volume:file", 2};
    load.params.model_path = "8b.gguf";
    int allocations = 0;
    auto create = [&] {
        ++allocations;
        return std::make_unique<TestStream>(load);
    };
    {
        hub.session = std::make_unique<StubSession>();
        auto invalid = load;
        invalid.binding.clear();
        StreamedJob job(hub, compute, writers, selected, invalid);
        CHECK_FALSE(job.open(create));
        CHECK(allocations == 0);
        CHECK(hub.session);
        CHECK(hub.generation == 0);
    }
    {
        StreamedJob job(hub, compute, writers, selected, load);
        REQUIRE(job.open(create));
        CHECK_FALSE(job.open(create));
        CHECK(job.park(SessionOwner::Api));
        CHECK_FALSE(job.open(create));
        CHECK(allocations == 1);
    }
    auto competing = std::async(std::launch::async, [&] {
        StreamedJob job(hub, compute, writers, selected, load);
        return job.current();
    });
    CHECK_FALSE(competing.get());
    {
        std::lock_guard<std::mutex> lock(hub.mtx);
        hub.invalidate_locked(load.model);
    }
    {
        StreamedJob next(hub, compute, writers, selected, load);
        REQUIRE(next.current());
        CHECK_FALSE(next.session());
        CHECK_FALSE(next.open([&] {
            hub.model_selection.begin();
            return create();
        }));
        CHECK_FALSE(next.session());
    }
    CHECK(allocations == 2);
    CHECK_FALSE(writers.busy());
}

TEST_CASE("streamed owner: stale or unusable loads cannot reach the next turn") {
    using namespace xllama;
    SessionHub hub;
    ModelWriteGate writers;
    ComputeJobAdmission compute;
    StreamedLoad load{"8b", {}, "volume:file", 2};
    load.params.model_path = "8b.gguf";
    StreamedJob job(hub, compute, writers, hub.model_selection.begin(), load);
    auto invalidate = [&](const std::string& id) {
        std::lock_guard<std::mutex> lock(hub.mtx);
        hub.invalidate_locked(id);
    };
    SUBCASE("writer invalidation during open") {
        CHECK_FALSE(job.open([&] {
            invalidate(load.model);
            return std::make_unique<TestStream>(load);
        }));
        CHECK_FALSE(job.session());
    }
    SUBCASE("writer invalidation during checkout") {
        REQUIRE(job.open([&] { return std::make_unique<TestStream>(load); }));
        invalidate("unrelated");
        CHECK(job.session());
        invalidate(load.model);
        CHECK_FALSE(job.session());
        CHECK_FALSE(job.park(SessionOwner::Gui));
    }
    SUBCASE("disabled backend") {
        CHECK_FALSE(job.open([&] {
            auto result = std::make_unique<TestStream>(load);
            result->enabled = false;
            return result;
        }));
        CHECK_FALSE(job.session());
    }
}
