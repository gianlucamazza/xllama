// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/session_preload.h"

#include <atomic>
#include <doctest/doctest.h>
#include <stdexcept>
#include <string>
#include <vector>

using xllama::ComputeJobAdmission;
using xllama::PreloadFollowUp;
using xllama::run_session_preload;
using xllama::SessionPreload;

namespace {

struct Harness {
    ComputeJobAdmission admission;
    std::atomic<bool> preloading{false};
    PreloadFollowUp follow_up;
    std::vector<std::string> log;
    int loads = 0;
    int retries = 0;
    bool load_ok = true;

    SessionPreload run(const std::string& model) {
        return run_session_preload(
            admission, preloading, follow_up, model,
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

TEST_CASE("session preload does not run next to another preload, and queues its retry") {
    Harness h;
    h.preloading.store(true); // the other pre-load's claim
    CHECK(h.run("m") == SessionPreload::AlreadyPreloading);
    CHECK(h.loads == 0);
    CHECK(h.retries == 0);      // nothing runs while the other pre-load holds the claim
    CHECK(h.preloading.load()); // only the owner clears it
    REQUIRE(h.log.size() == 1);
    CHECK(h.log[0] == "[xllama] session preload skipped: model 'm': another preload is running, "
                      "retrying when it ends\n");
}

TEST_CASE("a preload refused by a running preload is retried when that preload ends (#878)") {
    Harness h;
    // The first pre-load is loading when the user selects a second model.
    std::vector<SessionPreload> second;
    const auto first = run_session_preload(
        h.admission, h.preloading, h.follow_up, "first",
        [&](std::string*) {
            ++h.loads;
            second.push_back(h.run("second"));
            CHECK(h.retries == 0); // queued, not run, while "first" still loads
            return true;
        },
        [&] { ++h.retries; }, [&](const std::string& line) { h.log.push_back(line); });
    CHECK(first == SessionPreload::Loaded);
    REQUIRE(second.size() == 1);
    CHECK(second[0] == SessionPreload::AlreadyPreloading);
    // One retry, run when "first" released its claim, and the claim is free for it.
    CHECK(h.retries == 1);
    CHECK_FALSE(h.preloading.load());
    // The retry is a new pre-load for the model selected now; it loads.
    CHECK(h.run("second") == SessionPreload::Loaded);
    CHECK(h.loads == 2);
    CHECK(h.retries == 1);
}

TEST_CASE("only the latest refused preload is retried") {
    Harness h;
    h.preloading.store(true);
    int older = 0;
    run_session_preload(
        h.admission, h.preloading, h.follow_up, "a", [](std::string*) { return true; },
        [&] { ++older; }, [](const std::string&) {});
    CHECK(h.run("b") == SessionPreload::AlreadyPreloading);
    h.follow_up.release(h.preloading); // the other pre-load ends
    CHECK(older == 0);
    CHECK(h.retries == 1);
    CHECK_FALSE(h.preloading.load());
    h.follow_up.release(h.preloading); // nothing queued: nothing runs twice
    CHECK(h.retries == 1);
}

TEST_CASE("a preload that defers on the permit also hands over a queued retry") {
    Harness h;
    auto lan_request = h.admission.try_acquire();
    std::vector<SessionPreload> second;
    // While the deferring pre-load still holds the claim, a newer selection queues.
    h.preloading.store(true);
    CHECK(h.run("newer") == SessionPreload::AlreadyPreloading);
    h.preloading.store(false);
    CHECK(h.run("older") == SessionPreload::Deferred);
    // The deferral released the claim and ran the queued retry at once.
    CHECK(h.retries == 1);
    lan_request.reset();
    CHECK(h.retries == 2); // and the permit's release retries the deferred one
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
        h.admission, h.preloading, h.follow_up, "m",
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
    PreloadFollowUp follow_up;
    auto holder = admission.try_acquire();
    REQUIRE(static_cast<bool>(holder));
    // The deferred attempt gives its claim back before it returns. Another
    // preload can take the flag in that window; this one's exit must leave it.
    const auto outcome = run_session_preload(
        admission, preloading, follow_up, "m", [](std::string*) { return true; }, [] {},
        [&](const std::string&) { CHECK(xllama::claim_session_preload(preloading)); });
    CHECK(outcome == SessionPreload::Deferred);
    CHECK(preloading.load());
}

// #1123: set_model waits for the pre-load its selection started, and only for
// that one.
TEST_CASE("PreloadOutcomes: a selection settles on its own model's pre-load, not another's") {
    xllama::PreloadOutcomes outcomes;
    const auto since = outcomes.epoch();
    CHECK_FALSE(outcomes.settled_since(since, "lfm25-350m"));

    // The previous model's pre-load ends after the selection: not ours.
    outcomes.record("qwen25-coder-1.5b", xllama::SessionPreload::Loaded);
    CHECK_FALSE(outcomes.settled_since(since, "lfm25-350m"));
    // Ours found that pre-load running: its retry is still to come.
    outcomes.record("lfm25-350m", xllama::SessionPreload::AlreadyPreloading);
    CHECK_FALSE(outcomes.settled_since(since, "lfm25-350m"));
    // The retry loads it.
    outcomes.record("lfm25-350m", xllama::SessionPreload::Loaded);
    CHECK(outcomes.settled_since(since, "lfm25-350m"));
    // A later pre-load of another model does not unsettle it.
    outcomes.record("gemma3-270m", xllama::SessionPreload::Loaded);
    CHECK(outcomes.settled_since(since, "lfm25-350m"));
    // An outcome from before the selection does not count.
    CHECK_FALSE(outcomes.settled_since(outcomes.epoch(), "lfm25-350m"));
}

TEST_CASE("PreloadOutcomes: a failed load and a permit held by someone else both settle") {
    for (const auto result :
         {xllama::SessionPreload::LoadFailed, xllama::SessionPreload::Deferred}) {
        xllama::PreloadOutcomes outcomes;
        const auto since = outcomes.epoch();
        outcomes.record("m", result);
        CHECK(outcomes.settled_since(since, "m"));
        CHECK(outcomes.epoch() == since + 1);
    }
}
