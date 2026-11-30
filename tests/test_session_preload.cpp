// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/session_preload.h"

#include <atomic>
#include <doctest/doctest.h>
#include <stdexcept>
#include <string>
#include <vector>

using xllama::ComputeJobAdmission;
using xllama::run_session_preload;
using xllama::SessionPreload;

namespace {

struct Harness {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{false};
    std::vector<std::string> log;
    int loads = 0;
    int retries = 0;
    bool load_ok = true;

    SessionPreload run(const std::string& model) {
        return run_session_preload(
            admission, preloading, model,
            [&](std::string* err) {
                ++loads;
                // The load runs admitted and advertised as a pre-load.
                CHECK(preloading.load());
                CHECK_FALSE(static_cast<bool>(admission.try_acquire()));
                if (!load_ok)
                    *err = "no such model";
                return load_ok;
            },
            [&] { ++retries; }, [&](const std::string& line) { log.push_back(line); });
    }
};

} // namespace

TEST_CASE("session preload loads when the compute permit is free") {
    Harness h;
    CHECK(h.run("lfm25-350m") == SessionPreload::Loaded);
    CHECK(h.loads == 1);
    CHECK(h.retries == 0);
    CHECK_FALSE(h.preloading.load());
    CHECK(static_cast<bool>(h.admission.try_acquire()));
    REQUIRE(h.log.size() == 1);
    CHECK(h.log[0] == "[xllama] session preload done: model 'lfm25-350m'\n");
}

TEST_CASE("session preload behind a busy permit logs the skip and retries on release (#850)") {
    Harness h;
    auto lan_request = h.admission.try_acquire();
    REQUIRE(static_cast<bool>(lan_request));

    CHECK(h.run("qwen3-4b") == SessionPreload::Deferred);
    CHECK(h.loads == 0);
    // Not a pre-load: a second LAN request must report busy, not wait 15 s.
    CHECK_FALSE(h.preloading.load());
    REQUIRE(h.log.size() == 1);
    CHECK(h.log[0] == "[xllama] session preload skipped: model 'qwen3-4b': compute permit busy, "
                      "retrying when it is released\n");
    // Nothing runs, and nothing polls, while the request still holds the permit.
    CHECK(h.retries == 0);

    lan_request.reset();
    CHECK(h.retries == 1);

    // The retry is a new pre-load; the slot is free now, so it loads.
    CHECK(h.run("qwen3-4b") == SessionPreload::Loaded);
    CHECK(h.loads == 1);
    CHECK(h.retries == 1);
    CHECK(h.log.size() == 2);
}

TEST_CASE("a retry that loses the slot again defers again, once per release") {
    Harness h;
    auto first = h.admission.try_acquire();
    CHECK(h.run("m") == SessionPreload::Deferred);
    first.reset();
    REQUIRE(h.retries == 1);

    auto second = h.admission.try_acquire(); // another request won the slot
    CHECK(h.run("m") == SessionPreload::Deferred);
    CHECK(h.retries == 1);
    second.reset();
    CHECK(h.retries == 2);
    CHECK(h.loads == 0);
    CHECK(h.log.size() == 2);
}

TEST_CASE("session preload does not run next to another preload") {
    Harness h;
    h.preloading.store(true); // the other pre-load's claim
    CHECK(h.run("m") == SessionPreload::AlreadyPreloading);
    CHECK(h.loads == 0);
    CHECK(h.retries == 0);
    CHECK(h.preloading.load()); // only the owner clears it
    REQUIRE(h.log.size() == 1);
    CHECK(h.log[0] == "[xllama] session preload skipped: model 'm': another preload is running\n");
}

TEST_CASE("a failed or throwing load releases the permit and the preload state") {
    Harness h;
    h.load_ok = false;
    CHECK(h.run("m") == SessionPreload::LoadFailed);
    CHECK_FALSE(h.preloading.load());
    CHECK(static_cast<bool>(h.admission.try_acquire()));
    REQUIRE(h.log.size() == 1);
    CHECK(h.log[0] == "[xllama] session preload failed (non-fatal): no such model\n");

    std::vector<std::string> log;
    const auto r = run_session_preload(
        h.admission, h.preloading, "m",
        [](std::string*) -> bool { throw std::runtime_error("boom"); }, [] {},
        [&](const std::string& line) { log.push_back(line); });
    CHECK(r == SessionPreload::LoadFailed);
    CHECK_FALSE(h.preloading.load());
    CHECK(static_cast<bool>(h.admission.try_acquire()));
    REQUIRE(log.size() == 1);
    CHECK(log[0] == "[xllama] session preload failed (non-fatal): exception during load\n");
}

TEST_CASE("a deferred preload does not clear the claim of a preload that started meanwhile") {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{false};
    auto holder = admission.try_acquire();
    REQUIRE(static_cast<bool>(holder));
    // The deferred attempt gives its claim back before it returns. Another
    // preload can take the flag in that window; this one's exit must leave it.
    const auto outcome = run_session_preload(
        admission, preloading, "m", [](std::string*) { return true; }, [] {},
        [&](const std::string&) { CHECK(xllama::claim_session_preload(preloading)); });
    CHECK(outcome == SessionPreload::Deferred);
    CHECK(preloading.load());
}
