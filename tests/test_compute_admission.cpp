// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/compute_admission.h"

#include <atomic>
#include <doctest/doctest.h>
#include <stdexcept>
#include <string>
#include <thread>

using xllama::claim_session_preload;
using xllama::ComputeJobAdmission;
using xllama::try_acquire_while_preloading;
using xllama::try_acquire_within_wait;

static bool held(const ComputeJobAdmission::Handle& handle) {
    return static_cast<bool>(handle);
}

TEST_CASE("compute admission grants one permit and releases it on destruction") {
    ComputeJobAdmission admission;
    auto first = admission.try_acquire();
    REQUIRE(held(first));
    CHECK_FALSE(held(admission.try_acquire()));

    first.reset();
    CHECK(held(admission.try_acquire()));
}

TEST_CASE("compute admission stays held while an async owner retains the permit") {
    ComputeJobAdmission admission;
    auto worker = admission.try_acquire();
    REQUIRE(held(worker));
    auto completion = worker;
    worker.reset();
    CHECK_FALSE(held(admission.try_acquire()));

    completion.reset();
    CHECK(held(admission.try_acquire()));
}

TEST_CASE("compute admission is exclusive in either entry order") {
    ComputeJobAdmission admission;

    auto gui = admission.try_acquire();
    REQUIRE(held(gui));
    CHECK_FALSE(held(admission.try_acquire()));
    gui.reset();
    auto api = admission.try_acquire();
    REQUIRE(held(api));
    CHECK_FALSE(held(admission.try_acquire()));
    api.reset();

    api = admission.try_acquire();
    REQUIRE(held(api));
    CHECK_FALSE(held(admission.try_acquire()));
    api.reset();
    gui = admission.try_acquire();
    CHECK(held(gui));
}

TEST_CASE("compute admission releases on cancellation") {
    ComputeJobAdmission admission;
    auto permit = admission.try_acquire();
    REQUIRE(held(permit));
    permit.reset();
    CHECK(held(admission.try_acquire()));
}

TEST_CASE("compute admission releases the slot when the job throws") {
    ComputeJobAdmission admission;
    try {
        auto permit = admission.try_acquire();
        REQUIRE(held(permit));
        throw std::runtime_error("job failed");
    } catch (const std::runtime_error& ex) {
        CHECK(std::string(ex.what()) == "job failed");
    }
    CHECK(held(admission.try_acquire()));
}

TEST_CASE("compute admission stays held for a copied stream handle") {
    ComputeJobAdmission admission;
    auto request = admission.try_acquire();
    REQUIRE(held(request));
    auto stream = request;
    request.reset();
    CHECK_FALSE(held(admission.try_acquire()));
    stream.reset();
    CHECK(held(admission.try_acquire()));
}

TEST_CASE("preload wait retries until the startup job releases") {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{true};
    auto occupant = admission.try_acquire();
    REQUIRE(held(occupant));

    int sleeps = 0;
    auto waiter = try_acquire_while_preloading(admission, preloading, 5, [&] {
        ++sleeps;
        occupant.reset();
        preloading.store(false);
    });
    CHECK(held(waiter));
    CHECK(sleeps == 1);
}

TEST_CASE("preload wait does not sleep when another job holds the slot") {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{false};
    auto occupant = admission.try_acquire();
    REQUIRE(held(occupant));

    int sleeps = 0;
    auto waiter = try_acquire_while_preloading(admission, preloading, 5, [&] { ++sleeps; });
    CHECK_FALSE(held(waiter));
    CHECK(sleeps == 0);
}

TEST_CASE("preload wait times out while preloading stays set") {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{true};
    auto occupant = admission.try_acquire();
    REQUIRE(held(occupant));

    int sleeps = 0;
    auto waiter = try_acquire_while_preloading(admission, preloading, 3, [&] { ++sleeps; });
    CHECK_FALSE(held(waiter));
    CHECK(sleeps == 3);
}

TEST_CASE("bounded wait admits when the holder releases within the budget") {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{false};
    auto occupant = admission.try_acquire();
    REQUIRE(held(occupant));

    int sleeps = 0;
    auto waiter = try_acquire_within_wait(admission, preloading, 5, [&] {
        if (++sleeps == 2)
            occupant.reset();
    });
    CHECK(held(waiter));
    CHECK(sleeps == 2);
}

TEST_CASE("bounded wait returns empty after the budget while the holder stays") {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{false};
    auto occupant = admission.try_acquire();
    REQUIRE(held(occupant));

    int sleeps = 0;
    auto waiter = try_acquire_within_wait(admission, preloading, 4, [&] { ++sleeps; });
    CHECK_FALSE(held(waiter));
    CHECK(sleeps == 4);
}

TEST_CASE("bounded wait does not run while preloading; the preload wait owns that case") {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{true};
    auto occupant = admission.try_acquire();
    REQUIRE(held(occupant));

    int sleeps = 0;
    auto waiter = try_acquire_within_wait(admission, preloading, 4, [&] { ++sleeps; });
    CHECK_FALSE(held(waiter));
    CHECK(sleeps == 0);
}

TEST_CASE("claim_session_preload is exclusive and only the owner may advertise") {
    std::atomic<bool> preloading{false};
    CHECK(claim_session_preload(preloading));
    CHECK(preloading.load());
    CHECK_FALSE(claim_session_preload(preloading));
    CHECK(preloading.load());
    preloading.store(false);
    CHECK(claim_session_preload(preloading));
}

TEST_CASE("opposite-order threads cannot both hold the process slot") {
    ComputeJobAdmission admission;
    std::atomic<int> winners{0};
    std::atomic<int> tried{0};
    // Each thread keeps what it got until both have tried. A fixed sleep let a
    // thread that started late on a loaded host find the slot free again, so
    // both won one after the other (2 of 10 runs at load average 32).
    auto race = [&] {
        auto permit = admission.try_acquire();
        if (permit)
            ++winners;
        ++tried;
        while (tried.load() < 2)
            std::this_thread::yield();
    };
    std::thread gui(race);
    std::thread api(race);
    gui.join();
    api.join();
    CHECK(winners == 1);
    CHECK(held(admission.try_acquire()));
}

TEST_CASE("on_next_release runs the callback once, when the holder releases") {
    ComputeJobAdmission admission;
    auto holder = admission.try_acquire();
    REQUIRE(held(holder));
    int calls = 0;
    bool slot_free_in_callback = false;
    admission.on_next_release([&] {
        ++calls;
        slot_free_in_callback = held(admission.try_acquire());
    });
    CHECK(calls == 0);

    holder.reset();
    CHECK(calls == 1);
    CHECK(slot_free_in_callback); // the waiter can take the permit it waited for

    auto next = admission.try_acquire();
    REQUIRE(held(next));
    next.reset();
    CHECK(calls == 1); // one-shot
}

TEST_CASE("on_next_release runs at once when the slot is free") {
    ComputeJobAdmission admission;
    int calls = 0;
    admission.on_next_release([&] { ++calls; });
    CHECK(calls == 1);
    auto holder = admission.try_acquire();
    holder.reset();
    CHECK(calls == 1);
}

TEST_CASE("on_next_release keeps one waiter: the later call replaces the earlier") {
    ComputeJobAdmission admission;
    auto holder = admission.try_acquire();
    int first = 0;
    int second = 0;
    admission.on_next_release([&] { ++first; });
    admission.on_next_release([&] { ++second; });
    holder.reset();
    CHECK(first == 0);
    CHECK(second == 1);
}

TEST_CASE("on_next_release runs on the releasing thread and survives a throwing callback") {
    ComputeJobAdmission admission;
    auto holder = admission.try_acquire();
    std::thread::id ran_on;
    admission.on_next_release([&] {
        ran_on = std::this_thread::get_id();
        throw std::runtime_error("callback failed");
    });
    std::thread::id worker_id;
    std::thread worker([&, permit = std::move(holder)]() mutable {
        worker_id = std::this_thread::get_id();
        permit.reset();
    });
    worker.join();
    const bool on_releasing_thread = ran_on == worker_id;
    CHECK(on_releasing_thread);
    CHECK(held(admission.try_acquire()));
}
