// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// xllama::download_attempt — when a model file download tries again, and when a
// network wait counts as stalled (#1192). WinRT-free; the UWP downloader
// (uwp/model-downloader.cpp) applies it to SendRequestAsync and every body
// ReadAsync. Windows.Web.Http has no timeout of its own, so without a deadline
// a quiet connection never fails and never reaches the retry.

#pragma once

#include <chrono>
#include <mutex>
#include <string>

namespace xllama {

// Attempts per file, the first included.
inline constexpr int kDownloadMaxAttempts = 3;

// A network wait (response headers, or the next body chunk) with no data for
// this long is cancelled and counts as a stalled attempt. Each body read
// returns as soon as any bytes arrive, so a slow transfer that keeps moving
// never reaches it.
inline constexpr std::chrono::seconds kDownloadStallTimeout{60};

// How often the downloader's timer checks the stall deadline.
inline constexpr std::chrono::seconds kDownloadStallPoll{5};

enum class DownloadFault {
    Network,      // the request failed before a response
    Stalled,      // no data within kDownloadStallTimeout
    HttpStatus,   // a response with a non-success status
    BodyRead,     // the body stream failed mid-transfer
    HashMismatch, // the complete body does not match the pinned SHA-256
    LocalIo,      // create, write, back up or rename on the console
};

// 429 and 5xx are worth another request; any other status will not change.
inline bool http_status_retryable(int status) {
    return status == 429 || status >= 500;
}

// A fault on the way from the server is transient: a quiet or dropped
// connection, a server error, a body a proxy or CDN corrupted in transit. A
// console-side failure (disk full, a locked target) would fail the same way.
inline bool download_fault_retryable(DownloadFault fault, int http_status = 0) {
    switch (fault) {
    case DownloadFault::Network:
    case DownloadFault::Stalled:
    case DownloadFault::BodyRead:
    case DownloadFault::HashMismatch:
        return true;
    case DownloadFault::HttpStatus:
        return http_status_retryable(http_status);
    case DownloadFault::LocalIo:
        return false;
    }
    return false;
}

// After attempt `attempt` (1-based) failed with `fault`: try once more?
inline bool download_should_retry(DownloadFault fault, int attempt, int http_status = 0) {
    return attempt < kDownloadMaxAttempts && download_fault_retryable(fault, http_status);
}

// Pause before attempt `attempt` (2-based): 1 s, then 2 s.
inline int download_backoff_seconds(int attempt) {
    return attempt <= 1 ? 0 : 1 << (attempt - 2);
}

// "Download stalled: no data for 60 s (model.gguf)".
inline std::string download_stall_error(const std::string& filename,
                                        std::chrono::seconds limit = kDownloadStallTimeout) {
    return "Download stalled: no data for " + std::to_string(limit.count()) + " s (" + filename +
           ")";
}

// The deadline of one network wait. The downloader arms it when it starts a
// wait, disarms it when the wait returns, and a timer thread calls trip(): the
// first trip past the deadline returns true, and the caller cancels the wait.
// Thread-safe: arm/disarm run on the download coroutine, trip on the timer.
class DownloadStallWatch {
  public:
    using Clock = std::chrono::steady_clock;

    explicit DownloadStallWatch(Clock::duration limit = kDownloadStallTimeout) : m_limit(limit) {}

    // A wait starts now. Clears an earlier trip: it belonged to a wait that
    // has returned.
    void arm(Clock::time_point now) {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_armed = true;
        m_tripped = false;
        m_since = now;
    }

    // The wait returned (data, end of body, or an error).
    void disarm() {
        std::lock_guard<std::mutex> lock(m_mtx);
        m_armed = false;
    }

    // True once, for an armed wait that has passed the deadline.
    bool trip(Clock::time_point now) {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (!m_armed || m_tripped || now - m_since < m_limit)
            return false;
        m_tripped = true;
        return true;
    }

    // Whether the current (or last) wait was cancelled for a stall. Read it
    // after the wait failed, before the next arm().
    bool tripped() const {
        std::lock_guard<std::mutex> lock(m_mtx);
        return m_tripped;
    }

  private:
    mutable std::mutex m_mtx;
    Clock::duration m_limit;
    Clock::time_point m_since{};
    bool m_armed = false;
    bool m_tripped = false;
};

} // namespace xllama
