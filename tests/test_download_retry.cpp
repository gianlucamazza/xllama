// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/download_retry.h"

#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

using xllama::DownloadFault;
using xllama::kDownloadMaxAttempts;
using xllama::kDownloadStallSeconds;

namespace {

// The watchdog's view of one operation: it polls every kDownloadWatchdogSeconds
// and cancels once no progress has arrived for kDownloadStallSeconds. |gaps_ms|
// are the times between successive progress events (headers, then each read).
// Returns the index of the gap the watchdog cuts, or -1 when none.
int watchdog_cuts(const std::vector<std::int64_t>& gaps_ms) {
    const std::int64_t poll = static_cast<std::int64_t>(xllama::kDownloadWatchdogSeconds) * 1000;
    for (std::size_t i = 0; i < gaps_ms.size(); ++i)
        for (std::int64_t t = poll; t <= gaps_ms[i]; t += poll)
            if (xllama::download_stalled(t))
                return static_cast<int>(i);
    return -1;
}

// One file: each attempt's fault, or the empty optional for success. Returns
// how many attempts ran and whether the file ended up downloaded.
struct Outcome {
    int attempts = 0;
    bool ok = false;
    int waited_s = 0;
};
Outcome run(const std::vector<int>& faults /* -1 = success, else DownloadFault */) {
    Outcome out;
    for (int attempt = 1; attempt <= kDownloadMaxAttempts; ++attempt) {
        out.attempts = attempt;
        const int f = attempt <= static_cast<int>(faults.size()) ? faults[attempt - 1] : -1;
        if (f < 0) {
            out.ok = true;
            return out;
        }
        const auto next = xllama::download_after_fault(static_cast<DownloadFault>(f), 0, attempt);
        if (!next.retry)
            return out;
        out.waited_s += next.backoff_seconds;
    }
    return out;
}

constexpr int kMismatch = static_cast<int>(DownloadFault::HashMismatch);

} // namespace

TEST_CASE("download stall: headers or body that never come are cut (#1192)") {
    const std::int64_t stall = static_cast<std::int64_t>(kDownloadStallSeconds) * 1000;
    CHECK_FALSE(xllama::download_stalled(stall - 1));
    CHECK(xllama::download_stalled(stall));

    // Stalled headers: the first wait never ends.
    CHECK(watchdog_cuts({10 * stall}) == 0);
    // Stalled body: headers in 200 ms, a few reads, then silence.
    CHECK(watchdog_cuts({200, 300, 250, 10 * stall}) == 3);
    // Slow but progressing: one read every 50 s for 20 minutes is never cut,
    // though the whole transfer runs far past the stall time.
    CHECK(watchdog_cuts(std::vector<std::int64_t>(24, stall - 10000)) == -1);
}

TEST_CASE("download stall: a stall is a transient fault and retries (#1192)") {
    const auto first = xllama::download_after_fault(DownloadFault::Stall, 0, 1);
    CHECK(first.retry);
    CHECK(first.backoff_seconds == 1);
    const auto second = xllama::download_after_fault(DownloadFault::Stall, 0, 2);
    CHECK(second.retry);
    CHECK(second.backoff_seconds == 2);
    CHECK_FALSE(xllama::download_after_fault(DownloadFault::Stall, 0, kDownloadMaxAttempts).retry);
}

TEST_CASE("download retry: a hash mismatch uses the attempts left (#1192)") {
    const Outcome then_match = run({kMismatch});
    CHECK(then_match.ok);
    CHECK(then_match.attempts == 2);
    CHECK(then_match.waited_s == 1);

    const Outcome always = run({kMismatch, kMismatch, kMismatch});
    CHECK_FALSE(always.ok);
    CHECK(always.attempts == kDownloadMaxAttempts);
    CHECK(always.waited_s == 1 + 2);
    CHECK(xllama::download_fault_text(DownloadFault::HashMismatch, "model.gguf") ==
          "SHA-256 mismatch for model.gguf");
}

TEST_CASE("download body: complete once the pinned size is written (#1192)") {
    using xllama::download_body_complete;
    constexpr std::uint64_t pin = 400u * 1024u * 1024u;
    // A server that keeps the connection open after the last byte: the body is
    // complete at the pin and the hash decides, rather than a stall.
    CHECK(download_body_complete(pin, pin, true));
    CHECK_FALSE(download_body_complete(pin - 1, pin, true));
    // More than the pin is complete too; the hash check then rejects it.
    CHECK(download_body_complete(pin + 4096, pin, true));
    // Without a size or a hash pinned, only the end of the stream completes it.
    CHECK_FALSE(download_body_complete(pin, 0, true));
    CHECK_FALSE(download_body_complete(pin, pin, false));
    CHECK_FALSE(download_body_complete(0, 0, false));
}

TEST_CASE("download retry: which faults retry (#1192)") {
    for (const auto f : {DownloadFault::Network, DownloadFault::Read, DownloadFault::Stall,
                         DownloadFault::HashMismatch})
        CHECK(xllama::download_after_fault(f, 0, 1).retry);
    CHECK(xllama::download_after_fault(DownloadFault::HttpStatus, 503, 1).retry);
    CHECK(xllama::download_after_fault(DownloadFault::HttpStatus, 429, 1).retry);
    CHECK_FALSE(xllama::download_after_fault(DownloadFault::HttpStatus, 404, 1).retry);
    CHECK_FALSE(xllama::download_after_fault(DownloadFault::Write, 0, 1).retry);
    CHECK_FALSE(xllama::download_after_fault(DownloadFault::Local, 0, 1).retry);
    CHECK(xllama::download_backoff_seconds(1) == 0);
    CHECK(xllama::download_backoff_seconds(2) == 1);
    CHECK(xllama::download_backoff_seconds(3) == 2);
}

TEST_CASE("download retry: every error text names the file (#1192)") {
    const std::string file = "unet/model.onnx";
    for (const auto f : {DownloadFault::Network, DownloadFault::Stall, DownloadFault::HttpStatus,
                         DownloadFault::Read, DownloadFault::HashMismatch, DownloadFault::Write,
                         DownloadFault::Local})
        CHECK(xllama::download_fault_text(f, file, f == DownloadFault::HttpStatus ? "503" : "")
                  .find(file) != std::string::npos);
    CHECK(xllama::download_fault_text(DownloadFault::Stall, file) ==
          "Download stalled on unet/model.onnx: no data for 60 s");
    CHECK(xllama::download_fault_text(DownloadFault::HttpStatus, file, "503") ==
          "HTTP 503 for unet/model.onnx");
}
