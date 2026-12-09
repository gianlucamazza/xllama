// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/download_attempt.h"

#include <chrono>

using xllama::DownloadFault;
using xllama::DownloadStallWatch;
using namespace std::chrono_literals;

namespace {
const DownloadStallWatch::Clock::time_point t0{};
} // namespace

TEST_CASE("download stall: response headers that never come trip the watch once") {
    DownloadStallWatch watch(60s);
    watch.arm(t0);
    CHECK_FALSE(watch.trip(t0 + 5s));
    CHECK_FALSE(watch.trip(t0 + 59s));
    CHECK(watch.trip(t0 + 60s));
    CHECK(watch.tripped());
    // The timer keeps polling until the wait returns; it cancels once.
    CHECK_FALSE(watch.trip(t0 + 65s));
    CHECK(watch.tripped());
}

TEST_CASE("download stall: a body that stops after some chunks trips") {
    DownloadStallWatch watch(60s);
    watch.arm(t0); // first read
    watch.disarm();
    watch.arm(t0 + 1s); // second read, data within a second
    watch.disarm();
    watch.arm(t0 + 2s); // third read: the connection goes quiet
    CHECK_FALSE(watch.trip(t0 + 61s));
    CHECK(watch.trip(t0 + 62s));
}

TEST_CASE("download stall: a slow body that keeps moving never trips") {
    DownloadStallWatch watch(60s);
    auto now = t0;
    for (int chunk = 0; chunk < 100; ++chunk) {
        watch.arm(now);
        now += 55s; // each chunk takes 55 s: slow, but under the deadline
        CHECK_FALSE(watch.trip(now));
        watch.disarm();
    }
    CHECK_FALSE(watch.tripped());
}

TEST_CASE("download stall: no wait in progress never trips") {
    DownloadStallWatch watch(60s);
    CHECK_FALSE(watch.trip(t0 + 1h)); // never armed
    watch.arm(t0);
    watch.disarm(); // a disk write or hash check follows, not the network
    CHECK_FALSE(watch.trip(t0 + 1h));
    CHECK_FALSE(watch.tripped());
}

TEST_CASE("download stall: the next wait clears an earlier trip") {
    DownloadStallWatch watch(60s);
    watch.arm(t0);
    CHECK(watch.trip(t0 + 60s));
    watch.disarm();
    watch.arm(t0 + 70s); // retry
    CHECK_FALSE(watch.tripped());
    CHECK_FALSE(watch.trip(t0 + 100s));
}

TEST_CASE("download stall: the shipped deadline and its error text") {
    CHECK(xllama::kDownloadStallTimeout == 60s);
    CHECK(xllama::kDownloadStallPoll < xllama::kDownloadStallTimeout);
    CHECK(xllama::download_stall_error("model.gguf") ==
          "Download stalled: no data for 60 s (model.gguf)");
}

TEST_CASE("download retry: a SHA-256 mismatch uses the attempts left") {
    // Mismatch on attempt 1, match on attempt 2.
    CHECK(xllama::download_should_retry(DownloadFault::HashMismatch, 1));
    // Mismatch on every attempt: the last one fails the download.
    CHECK(xllama::download_should_retry(DownloadFault::HashMismatch, 2));
    CHECK_FALSE(xllama::download_should_retry(DownloadFault::HashMismatch, 3));
}

TEST_CASE("download retry: transient faults retry, console-side faults do not") {
    CHECK(xllama::download_should_retry(DownloadFault::Stalled, 1));
    CHECK(xllama::download_should_retry(DownloadFault::Network, 1));
    CHECK(xllama::download_should_retry(DownloadFault::BodyRead, 2));
    CHECK_FALSE(
        xllama::download_should_retry(DownloadFault::Stalled, xllama::kDownloadMaxAttempts));
    CHECK_FALSE(xllama::download_should_retry(DownloadFault::LocalIo, 1));
}

TEST_CASE("download retry: only 429 and 5xx statuses retry") {
    CHECK(xllama::download_should_retry(DownloadFault::HttpStatus, 1, 429));
    CHECK(xllama::download_should_retry(DownloadFault::HttpStatus, 1, 503));
    CHECK_FALSE(xllama::download_should_retry(DownloadFault::HttpStatus, 1, 404));
    CHECK_FALSE(xllama::download_should_retry(DownloadFault::HttpStatus, 1, 403));
    CHECK_FALSE(xllama::download_should_retry(DownloadFault::HttpStatus, 3, 503));
}

TEST_CASE("download retry: backoff before each attempt") {
    CHECK(xllama::download_backoff_seconds(1) == 0);
    CHECK(xllama::download_backoff_seconds(2) == 1);
    CHECK(xllama::download_backoff_seconds(3) == 2);
}
