// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// When a model download gives up and when it tries again (#1192). The UWP
// downloader (uwp/model-downloader.cpp) streams each catalogue file over
// Windows.Web.Http, which has no timeout of its own: a server that never sends
// headers, or a body that goes quiet, would keep the download waiting with no
// exception for the retry to catch. A watchdog there cancels the operation in
// flight once download_stalled() holds; this header decides the rest.
// WinRT-free so the decisions are host-tested (tests/test_download_retry.cpp).
#pragma once

#include <cstdint>
#include <string>

namespace xllama {

// No headers and no body bytes for this long: the operation in flight is
// cancelled and the attempt fails as a stall. A slow transfer that keeps
// delivering bytes never reaches it, because every read that returns data
// restarts the count.
inline constexpr int kDownloadStallSeconds = 60;

// How often the watchdog looks. A stall is noticed between
// kDownloadStallSeconds and kDownloadStallSeconds + this.
inline constexpr int kDownloadWatchdogSeconds = 5;

// Attempts per file, the first included.
inline constexpr int kDownloadMaxAttempts = 3;

constexpr bool download_stalled(std::int64_t ms_since_progress) {
    return ms_since_progress >= static_cast<std::int64_t>(kDownloadStallSeconds) * 1000;
}

// The catalogue pins every file's exact size and SHA-256 (model_file_plan.h).
// Once that many bytes are written the body is complete: stop reading and let
// the hash decide, instead of waiting for an end of stream that a server which
// keeps the connection open never sends. Without this, such a body would sit
// in the stall watchdog and fail a complete download on every attempt. With no
// size or no hash pinned, only the end of the stream completes the body.
constexpr bool download_body_complete(std::uint64_t written, std::uint64_t pinned_bytes,
                                      bool hash_pinned) {
    return hash_pinned && pinned_bytes > 0 && written >= pinned_bytes;
}

enum class DownloadFault {
    Network,      // the request failed before any response
    Stall,        // no progress for kDownloadStallSeconds (headers or body)
    HttpStatus,   // a response with a status that is not success
    Read,         // the body failed mid-transfer
    HashMismatch, // the complete .part does not match the catalogue SHA-256
    Write,        // the .part could not be written (disk full)
    Local,        // creating, opening or replacing a local file failed
};

struct DownloadRetry {
    bool retry = false;
    int backoff_seconds = 0; // wait before the next attempt, when retry
};

// The wait before attempt |next_attempt| (2, 3, …): 1 s, then 2 s, doubling.
constexpr int download_backoff_seconds(int next_attempt) {
    return next_attempt <= 1 ? 0 : 1 << (next_attempt - 2);
}

// A transient fault retries while attempts are left: a network error, a stall,
// a read error, HTTP 429 or 5xx, and a hash mismatch (a body corrupted in
// transit is as transient as a dropped connection). A write error (the volume
// will not have grown), another HTTP status, or a local file failure does not.
constexpr DownloadRetry download_after_fault(DownloadFault fault, int http_status,
                                             int failed_attempt) {
    bool transient = false;
    switch (fault) {
    case DownloadFault::Network:
    case DownloadFault::Stall:
    case DownloadFault::Read:
    case DownloadFault::HashMismatch:
        transient = true;
        break;
    case DownloadFault::HttpStatus:
        transient = http_status == 429 || http_status >= 500;
        break;
    case DownloadFault::Write:
    case DownloadFault::Local:
        transient = false;
        break;
    }
    if (!transient || failed_attempt >= kDownloadMaxAttempts)
        return {};
    return {true, download_backoff_seconds(failed_attempt + 1)};
}

// The error the user sees for the last fault on |file| (UTF-8). It always
// names the file. |detail| is the HTTP status for HttpStatus, the system
// message for Write, and the whole text for Local (which file operation
// failed); the other faults ignore it.
inline std::string download_fault_text(DownloadFault fault, const std::string& file,
                                       const std::string& detail = {}) {
    switch (fault) {
    case DownloadFault::Network:
        return "Network error downloading " + file;
    case DownloadFault::Stall:
        return "Download stalled on " + file + ": no data for " +
               std::to_string(kDownloadStallSeconds) + " s";
    case DownloadFault::HttpStatus:
        return "HTTP " + detail + " for " + file;
    case DownloadFault::Read:
        return "Read error on " + file;
    case DownloadFault::HashMismatch:
        return "SHA-256 mismatch for " + file;
    case DownloadFault::Write:
        return detail.empty() ? "Write error on " + file : "Write error on " + file + ": " + detail;
    case DownloadFault::Local:
        break;
    }
    return detail.empty() ? "Cannot write " + file : detail;
}

} // namespace xllama
