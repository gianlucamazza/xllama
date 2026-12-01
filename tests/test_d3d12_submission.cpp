// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/d3d12_submission.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace xllama;

namespace {

using d3d12c::FenceResult;
constexpr auto removed_counter = (std::numeric_limits<std::uint64_t>::max)();

struct ProbeQueueDouble {
    bool accepts = false;
    std::uint64_t completed = 0;
    std::vector<std::uint64_t> signals;
    int executed = 0;
    int reads = 0;
};

struct ProbeOwnerDouble {
    virtual ~ProbeOwnerDouble() = default;
    d3d12c::SubmissionMarker marker;
    ProbeQueueDouble* queue = nullptr;
    std::shared_ptr<int> allocator = std::make_shared<int>(0);
    std::shared_ptr<int> list = std::make_shared<int>(0);

    bool pending() const {
        return marker.pending();
    }
    bool try_retire() {
        observe();
        return !pending();
    }
    FenceResult observe() {
        auto read = [&] {
            ++queue->reads;
            return queue->completed;
        };
        return marker.retire(
            [&](std::uint64_t target) {
                queue->signals.push_back(target);
                return queue->accepts;
            },
            read, [] { return false; },
            [&](std::uint64_t target) { return d3d12c::fence_result(target, read()); });
    }
};

struct ProbeWithBuffers : ProbeOwnerDouble {
    std::shared_ptr<int> heap = std::make_shared<int>(0);
    std::shared_ptr<int> staging = std::make_shared<int>(0);
    std::shared_ptr<int> readback = std::make_shared<int>(0);
};

} // namespace

TEST_CASE("D3D12 probes retain a rejected submission through retries and release its whole owner") {
    for (const bool remove_while_unmarked : {false, true}) {
        ProbeQueueDouble queue;
        // A normal counter alone cannot certify a marker that the queue rejected.
        queue.completed = 7;
        d3d12c::ProbeSlot<ProbeOwnerDouble> slot;
        std::array<std::weak_ptr<int>, 5> resources;
        int readbacks = 0;
        REQUIRE(slot.try_run<ProbeWithBuffers>([&](auto& owner) {
            owner.queue = &queue;
            resources = {owner.allocator, owner.list, owner.heap, owner.staging, owner.readback};
            REQUIRE(owner.marker.submit([&] { ++queue.executed; }));
            const auto result = owner.observe();
            CHECK(result == FenceResult::signal_rejected);
            if (result == FenceResult::complete)
                ++readbacks;
            CHECK_FALSE(owner.marker.submit([&] { ++queue.executed; }));
        }));

        auto unexpected = [](auto&) { FAIL("allocated new work while the submission is live"); };
        for (int i = 0; i < 8; ++i)
            CHECK_FALSE(slot.try_run<ProbeWithBuffers>(unexpected));
        CHECK(queue.signals == std::vector<std::uint64_t>(9, 1));
        CHECK(queue.reads == 9);
        for (const auto& resource : resources)
            CHECK_FALSE(resource.expired());

        if (!remove_while_unmarked) {
            queue.accepts = true;
            queue.completed = 0;
            CHECK_FALSE(slot.try_run<ProbeWithBuffers>(unexpected));
            for (int i = 0; i < 8; ++i)
                CHECK_FALSE(slot.try_run<ProbeWithBuffers>(unexpected));
            CHECK(queue.signals == std::vector<std::uint64_t>(10, 1));
            CHECK(queue.reads == 18);
            queue.completed = 1;
        } else {
            queue.completed = removed_counter;
        }
        CHECK(slot.try_run<ProbeWithBuffers>([&](auto&) {
            for (const auto& resource : resources)
                CHECK(resource.expired());
        }));
        CHECK(queue.executed == 1);
        CHECK(readbacks == 0);
    }
}

TEST_CASE("D3D12 probes time out an accepted marker and poll the same marker on retry") {
    for (const bool notify : {false, true}) {
        for (const auto terminal : {std::uint64_t{1}, removed_counter}) {
            d3d12c::SubmissionMarker marker;
            int executions = 0, signals = 0, arms = 0, elapsed = 0;
            std::uint64_t completed = 0;
            auto signal = [&](std::uint64_t) {
                ++signals;
                return true;
            };
            auto read = [&] { return completed; };
            auto live = [] { return false; };
            REQUIRE(marker.submit([&] { ++executions; }));
            const auto initial = marker.retire(signal, read, live, [&](std::uint64_t target) {
                return d3d12c::wait_accepted_fence_until(
                    target, false, read,
                    [&] {
                        ++arms;
                        return notify;
                    },
                    [&] {
                        ++elapsed;
                        return true;
                    },
                    [&] { ++elapsed; }, [&] { return elapsed >= 5; });
            });
            CHECK(initial == FenceResult::pending);
            CHECK(elapsed == 5);
            CHECK(arms == 1);
            CHECK_FALSE(marker.submit([&] { ++executions; }));
            completed = terminal;
            const auto status = marker.retire(signal, read, live, [&](std::uint64_t target) {
                return d3d12c::fence_result(target, completed);
            });
            CHECK(status ==
                  (terminal == removed_counter ? FenceResult::removed : FenceResult::complete));
            CHECK_FALSE(marker.pending());
            CHECK(signals == 1);
            CHECK(executions == 1);
        }
    }
}

TEST_CASE("D3D12 probes reject simultaneous admission before allocating a second campaign") {
    d3d12c::ProbeSlot<ProbeOwnerDouble> slot;
    bool other_admitted = true, other_started = false;
    REQUIRE(slot.try_run<ProbeWithBuffers>([&](auto&) {
        std::thread contender([&] {
            other_admitted = slot.try_run<ProbeWithBuffers>([&](auto&) { other_started = true; });
        });
        contender.join();
    }));
    CHECK_FALSE(other_admitted);
    CHECK_FALSE(other_started);
    CHECK(slot.try_run<ProbeWithBuffers>([](auto&) {}));
}

TEST_CASE("D3D12 probe unwinding releases unsubmitted work and retains submitted work") {
    d3d12c::ProbeSlot<ProbeOwnerDouble> slot;
    ProbeQueueDouble queue;
    std::weak_ptr<int> backing;
    for (const bool submitted : {false, true}) {
        auto run = [&](auto& owner) {
            owner.queue = &queue;
            backing = owner.staging;
            if (submitted)
                REQUIRE(owner.marker.submit([&] { ++queue.executed; }));
            throw std::runtime_error("injected after setup");
        };
        CHECK_THROWS_AS(slot.try_run<ProbeWithBuffers>(run), std::runtime_error);
        CHECK(backing.expired() == !submitted);
    }
    queue.completed = removed_counter;
    CHECK(slot.try_run<ProbeWithBuffers>([&](auto&) { CHECK(backing.expired()); }));
    CHECK(queue.executed == 1);
}

namespace {

// The accepted-marker wait with no deadline: true only when the counter says so.
template <typename Read, typename Arm, typename Wait, typename Poll>
bool waits_to_completion(std::uint64_t target, bool spin, Read read, Arm arm, Wait wait,
                         Poll poll) {
    return d3d12c::wait_accepted_fence_until(target, spin, read, arm, wait, poll,
                                             [] { return false; }) == FenceResult::complete;
}

} // namespace

TEST_CASE("D3D12 submission: only the observed D3D12 fence counter completes a submitted marker") {
    constexpr std::uint64_t removed = (std::numeric_limits<std::uint64_t>::max)();
    for (const bool spin : {false, true}) {
        for (const bool arm_ok : {false, true}) {
            for (const bool wait_ok : {false, true}) {
                for (const std::uint64_t end : {std::uint64_t{6}, removed}) {
                    const std::uint64_t counter[] = {2, 3, end};
                    int reads = 0, arms = 0, waits = 0, polls = 0;
                    auto read = [&] {
                        REQUIRE(reads < 3);
                        return counter[reads++];
                    };
                    auto arm = [&] {
                        ++arms;
                        return arm_ok;
                    };
                    auto wait = [&] {
                        ++waits;
                        return wait_ok;
                    };
                    CHECK(waits_to_completion(5, spin, read, arm, wait, [&] { ++polls; }) ==
                          (end != removed));
                    CHECK(reads == 3);
                    CHECK(arms == (spin ? 0 : 1));
                    CHECK(waits == ((spin || !arm_ok) ? 0 : (wait_ok ? 2 : 1)));
                    CHECK(polls == ((!spin && arm_ok && wait_ok) ? 0 : 2));
                }
            }
        }
    }
    auto unexpected = []() {
        FAIL("already terminal fence must not wait");
        return false;
    };
    CHECK_FALSE(
        waits_to_completion(2, false, [&] { return removed; }, unexpected, unexpected, unexpected));
    CHECK(waits_to_completion(2, false, [] { return 2u; }, unexpected, unexpected, unexpected));
}

TEST_CASE("D3D12 submission: a stalled spin wait expires and leaves the accepted marker pending") {
    int polls = 0;
    auto unexpected_event = [] {
        FAIL("spin wait must not use event APIs");
        return false;
    };
    const auto result = d3d12c::wait_accepted_fence_until(
        1, true, [] { return 0u; }, unexpected_event, unexpected_event, [&] { ++polls; },
        [&] { return polls == 8; });
    CHECK(result == d3d12c::FenceResult::pending);
    CHECK(polls == 8);
}

namespace {

using d3d12c::Submission;
using d3d12c::WaitPolicy;
using std::chrono::microseconds;
using std::chrono::milliseconds;

// A queue and fence on a manual clock: a yield costs 50 us, a sleep 1 ms and an
// event wait the slice it was given, so a five second stall runs instantly.
struct NativeDouble {
    bool accepts = true, device_lost = false, arms_ok = true, wakes = true;
    std::uint64_t counter = 0;
    int signals = 0, reads = 0, arms = 0, waits = 0, yields = 0, sleeps = 0;
    milliseconds longest_wait{0};
    std::chrono::steady_clock::time_point clock{};

    bool signal(std::uint64_t) {
        ++signals;
        return accepts;
    }
    std::uint64_t completed() {
        ++reads;
        return counter;
    }
    bool device_removed() const {
        return device_lost;
    }
    bool arm(std::uint64_t) {
        ++arms;
        return arms_ok;
    }
    bool wait_event(milliseconds slice) {
        ++waits;
        longest_wait = (std::max)(longest_wait, slice);
        clock += slice;
        return wakes;
    }
    void yield() {
        ++yields;
        clock += microseconds(50);
    }
    void sleep() {
        ++sleeps;
        clock += milliseconds(1);
    }
    std::chrono::steady_clock::time_point now() const {
        return clock;
    }
};

} // namespace

TEST_CASE("D3D12 submission: a rejected signal on a removed device is removal on either evidence") {
    for (const bool by_counter : {false, true}) {
        Submission submission;
        NativeDouble native;
        native.accepts = false;
        native.counter = by_counter ? removed_counter : 7;
        native.device_lost = !by_counter;
        int executed = 0;
        REQUIRE(submission.submit([&] { ++executed; }));
        CHECK(submission.wait(native, WaitPolicy::spin) == FenceResult::removed);
        CHECK_FALSE(submission.pending());
        CHECK_FALSE(submission.unresolved());
        CHECK(native.signals == 1);
        CHECK(native.yields == 0);
    }
}

TEST_CASE("D3D12 submission: a rejected signal on a live queue stays pending and is retried") {
    Submission submission;
    NativeDouble native;
    native.accepts = false;
    native.counter = 7; // an ordinary counter cannot certify a marker the queue rejected
    int executed = 0;
    REQUIRE(submission.submit([&] { ++executed; }));
    CHECK(submission.wait(native, WaitPolicy::spin) == FenceResult::signal_rejected);
    CHECK(submission.pending());
    CHECK(submission.unresolved());
    CHECK_FALSE(submission.submit([&] { ++executed; }));
    CHECK(submission.poll(native) == FenceResult::signal_rejected);
    CHECK(submission.unresolved());

    native.accepts = true;
    native.counter = 0;
    CHECK(submission.poll(native) == FenceResult::pending);
    CHECK(submission.unresolved());
    native.counter = 1;
    CHECK(submission.poll(native) == FenceResult::complete);
    CHECK_FALSE(submission.pending());
    CHECK_FALSE(submission.unresolved());
    CHECK(native.signals == 3);
    CHECK(executed == 1);
    CHECK(submission.submit([&] { ++executed; }));
}

TEST_CASE("D3D12 submission: every policy gives up after the wait limit and keeps the marker") {
    const auto limit = std::chrono::duration_cast<milliseconds>(d3d12c::kSubmissionWaitLimit);
    for (const auto policy : {WaitPolicy::spin, WaitPolicy::spin_then_sleep, WaitPolicy::event}) {
        Submission submission;
        NativeDouble native;
        REQUIRE(submission.submit([] {}));
        CHECK(submission.wait(native, policy) == FenceResult::pending);
        CHECK(submission.pending());
        CHECK(submission.unresolved());
        CHECK(native.signals == 1);
        const auto elapsed = native.clock - std::chrono::steady_clock::time_point{};
        CHECK(elapsed >= limit);
        CHECK(elapsed < limit + milliseconds(101));
        switch (policy) {
        case WaitPolicy::spin:
            CHECK(native.sleeps == 0);
            CHECK(native.arms == 0);
            break;
        case WaitPolicy::spin_then_sleep:
            CHECK(native.yields == 4); // 200 us of 50 us yields, then 1 ms sleeps
            CHECK(native.sleeps >= 4999);
            CHECK(native.arms == 0);
            break;
        case WaitPolicy::event:
            CHECK(native.arms == 1);
            CHECK(native.waits == 50);
            CHECK(native.longest_wait == milliseconds(100));
            CHECK(native.yields + native.sleeps == 0);
            break;
        }
        // The same marker completes later; it is never signalled twice.
        native.counter = 1;
        CHECK(submission.poll(native) == FenceResult::complete);
        CHECK(native.signals == 1);
        CHECK_FALSE(submission.unresolved());
    }
}

TEST_CASE("D3D12 submission: an event that cannot be armed or fails falls back to sleeping") {
    for (const bool arms_ok : {false, true}) {
        Submission submission;
        NativeDouble native;
        native.arms_ok = arms_ok;
        native.wakes = false;
        REQUIRE(submission.submit([] {}));
        CHECK(submission.wait(native, WaitPolicy::event) == FenceResult::pending);
        CHECK(native.arms == 1);
        CHECK(native.waits == (arms_ok ? 1 : 0));
        CHECK(native.yields == 0);
        CHECK(native.sleeps >= 4900);
    }
}

TEST_CASE("D3D12 submission: the removal sentinel ends an accepted marker without completing it") {
    Submission submission;
    NativeDouble native;
    native.counter = removed_counter;
    REQUIRE(submission.submit([] {}));
    CHECK(submission.wait(native, WaitPolicy::spin_then_sleep) == FenceResult::removed);
    CHECK_FALSE(submission.pending());
    CHECK_FALSE(submission.unresolved());
    CHECK(native.yields + native.sleeps == 0);
}

TEST_CASE("D3D12 submission: the target never reaches the removal sentinel") {
    Submission submission(removed_counter - 2);
    NativeDouble native;
    int executed = 0;
    REQUIRE(submission.submit([&] { ++executed; }));
    native.counter = removed_counter - 1;
    CHECK(submission.wait(native, WaitPolicy::spin) == FenceResult::complete);
    CHECK(submission.exhausted());
    CHECK_FALSE(submission.submit([&] { ++executed; }));
    CHECK(executed == 1);
}

TEST_CASE("D3D12 timestamps: a pair of ticks is a time only when it increases") {
    using namespace xllama::d3d12c;
    const std::uint64_t hz = 10'000'000; // a round frequency; the Series S queue reports 99.75 MHz
    REQUIRE(timestamp_seconds(1'000, 26'000, hz).has_value());
    CHECK(*timestamp_seconds(1'000, 26'000, hz) == doctest::Approx(0.0025));
    CHECK(*timestamp_ms(1'000, 26'000, hz) == doctest::Approx(2.5));
    // The expressions the callers used, bit for bit.
    CHECK(*timestamp_seconds(7, 1'000'003, hz) ==
          static_cast<double>(1'000'003 - 7) / static_cast<double>(hz));
    CHECK(*timestamp_ms(7, 1'000'003, hz) ==
          1000.0 * static_cast<double>(1'000'003 - 7) / static_cast<double>(hz));
    // Not a time: equal ticks, ticks that went back, an unknown frequency.
    CHECK_FALSE(timestamp_seconds(5, 5, hz).has_value());
    CHECK_FALSE(timestamp_ms(9, 5, hz).has_value());
    CHECK_FALSE(timestamp_seconds(1, 2, 0).has_value());
    CHECK_FALSE(timestamp_ms(1, 2, 0).has_value());
    // At the console's measured frequency (capability receipt, 1 December 2026).
    CHECK(*timestamp_ms(0, 99'750'000, 99'750'000) == 1000.0);
    // A difference above 2^53 ticks still converts without wrapping.
    CHECK(*timestamp_seconds(0, 1ull << 60, 1ull << 30) == doctest::Approx(1073741824.0));
}

TEST_CASE("D3D12 timestamps: the resolve buffer holds 8 bytes a query, in 256-byte steps") {
    using namespace xllama::d3d12c;
    CHECK(timestamp_readback_bytes(2) == 256);
    CHECK(timestamp_readback_bytes(32) == 256);
    CHECK(timestamp_readback_bytes(33) == 512);
    CHECK(timestamp_readback_bytes(256) == 2048);
    CHECK(timestamp_readback_bytes(0) == 256); // never a zero-sized buffer
}
