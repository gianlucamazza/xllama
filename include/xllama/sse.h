// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Server-Sent Events framing for the streamed chat completion
// (docs/api-endpoint.md). WinRT-free so the host suite can test it; the UWP
// transport only owns the socket and moves the bytes.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

namespace xllama {

// One SSE event: "data: <payload>\n\n". The OpenAI streaming convention puts one
// JSON object per event and closes the stream with sse_done().
std::string sse_event(std::string_view payload);

// The terminal event of a streamed completion.
std::string sse_done();

// An SSE comment line, ": <text>\n\n". Clients skip it (the SSE spec, and the
// OpenAI SDKs' parsers), so it carries bytes without carrying an event.
std::string sse_comment(std::string_view text);

// How long a stream may stay silent before SseKeepalive writes a comment.
inline constexpr std::chrono::milliseconds kSseKeepaliveInterval{5000};

// How long a LAN client may wait, after it drops a stream, for the session to
// serve its next request: kClientGoneRecoveryIntervals keepalive intervals. The
// server notices the closed socket within about two keepalive writes (the first
// write after the peer closed usually still succeeds), then the prefill or decode
// step in flight returns; console runs recover in 8-10 s (docs/api-endpoint.md). Not a server
// timeout: the LAN harnesses (validate-api.sh disconnect, validate-api-compat.py,
// check-sdk-chat-journey.py) read it through scripts/lan_api_defaults.py.
inline constexpr int kClientGoneRecoveryIntervals = 6;
inline constexpr std::chrono::milliseconds kClientGoneRecoveryLimit =
    kClientGoneRecoveryIntervals * kSseKeepaliveInterval;
// Two intervals to notice the client left, plus twice the measured 10 s worst case.
static_assert(kClientGoneRecoveryLimit >= 2 * kSseKeepaliveInterval + std::chrono::seconds(20),
              "the recovery limit must cover detection plus margin over the measured 10 s");

// Writes a comment when a stream has been silent for |interval| (#581). A long
// prefill sends nothing, and a dead socket is noticed only when a write fails,
// so a client that left kept the session prefilling. |write| sends the comment
// and returns false when the client is gone; the keepalive then stops for
// good. touch() records any other write. The thread runs until stop() or the
// destructor, which join it; |write| must not call either.
class SseKeepalive {
  public:
    SseKeepalive(std::chrono::milliseconds interval, std::function<bool()> write);
    ~SseKeepalive();
    SseKeepalive(const SseKeepalive&) = delete;
    SseKeepalive& operator=(const SseKeepalive&) = delete;

    void touch();
    void stop();

  private:
    void run();

    const std::chrono::milliseconds m_interval;
    std::function<bool()> m_write;
    std::mutex m_mu;
    std::condition_variable m_cv;
    std::chrono::steady_clock::time_point m_last;
    bool m_stopped = false;
    std::thread m_thread; // last: starts after the state above exists
};

// False when the payload holds a byte that would break the framing: an event is
// one line, so CR, LF and NUL are refused instead of emitted. JSON encoding
// escapes them, so this catches a builder that forgot to escape.
bool sse_payload_is_safe(std::string_view payload);

// One HTTP/1.1 chunked-transfer frame: "<hex size>\r\n<payload>\r\n". A
// streamed response carries no Content-Length, so every event travels in a chunk.
std::string chunk_frame(std::string_view payload);

// The last chunk of a chunked response.
std::string chunk_final();

enum class ChatWire { OpenAI, OllamaChat, OllamaGenerate };

// Ollama uses the same flat error object in JSON replies and NDJSON streams.
std::string ollama_error_json(const std::string& message);

// Last HTTP chunks after an optional error. Only OpenAI SSE sends [DONE].
std::string chat_terminal_frames(ChatWire wire, const std::string* error = nullptr);

// One step over the bytes buffered between token callbacks. A token piece from
// llama_token_to_piece() can end midway through a multibyte character, so the
// streamed writer holds the trailing bytes until the next piece completes them.
//
// `take` bytes end on a code-point boundary and can be emitted as text. When
// `replace` is true the first byte cannot start a valid sequence (or the stream
// ended there): the writer emits U+FFFD, drops that one byte and scans again, so
// malformed input advances instead of stalling the rest of the reply. `wait`
// means the buffer ends with a valid but truncated sequence and `finishing` is
// false.
struct SseUtf8Step {
    std::size_t take = 0;
    bool replace = false;
    bool wait = false;
};

SseUtf8Step sse_utf8_step(std::string_view pending, bool finishing);

// Response head for a streamed completion.
std::string sse_response_head();

} // namespace xllama
