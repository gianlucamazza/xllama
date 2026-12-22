// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// HTTP/1.1 request framing for the LAN API (ADR 0006, audit F02), and the
// heads of its non-SSE replies. WinRT-free so the host suite can test it; the
// UWP transport only moves bytes and enforces the deadlines below. The SSE
// head is sse_response_head (sse.h).
#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <string_view>

namespace xllama {

inline constexpr size_t kHttpMaxHead = 64 * 1024;       // request line + headers
inline constexpr size_t kHttpMaxBody = 8 * 1024 * 1024; // larger is 413, not clamped
// Measured on Series S (2026-10-14): an 8 MiB body arrives in 1.3–1.4 s over
// the LAN. The body deadline is about 10× that, enough for a ~5 Mbit/s client;
// the head is a few hundred bytes. Past either, the request is 408.
inline constexpr std::chrono::seconds kHttpHeadDeadline{10};
inline constexpr std::chrono::seconds kHttpBodyDeadline{15};

struct HttpHead {
    // 0 when the head is valid; otherwise the HTTP status to answer with
    // (400, 411, 413 or 431) and `error` says why.
    int status = 0;
    std::string error;
    std::string method;
    std::string path; // query string removed
    size_t content_length = 0;
    size_t body_start = 0;    // offset of the body in the bytes parsed
    std::string content_type; // the Content-Type value as sent; empty when absent
    // The Host header as sent (#1273). HTTP/1.1 needs exactly one (RFC 9112
    // section 3.2); only an HTTP/1.0 request may have none.
    bool has_host = false;
    std::string host;
    // The Origin header a browser adds to a cross-origin request (#968), as
    // sent; repeats must agree. Absent for curl, SDK and daemon clients.
    bool has_origin = false;
    std::string origin;
    // The Authorization header as sent (#968: the LAN API token); repeats
    // must agree.
    bool has_authorization = false;
    std::string authorization;
};

// Offset just past "\r\n\r\n", or npos while the head is incomplete.
size_t http_head_end(std::string_view data);

// Parses the request line and headers of `data`, which must contain the whole
// head. Exact framing: complete header names (case-insensitive), one decimal
// Content-Length (repeats must agree), one Host, no Transfer-Encoding, and a
// body no larger than `max_body`.
HttpHead parse_http_head(std::string_view data, size_t max_body = kHttpMaxBody);

// Status line text for a refusal from parse_http_head, from check_api_host
// (403) or from the transport's deadlines (408). Any other code is "400 Bad Request".
const char* http_framing_status(int code);

// A complete JSON reply: head and body. `status` is the code and reason, for
// example "200 OK"; Content-Length is the body's size in bytes.
std::string http_json_response(std::string_view status, std::string_view json);

// The same reply with `Retry-After: <retry_after_seconds>`, for a 503 busy
// (#1168). Other replies carry no Retry-After.
std::string http_json_response(std::string_view status, std::string_view json,
                               int retry_after_seconds);

// "401 Unauthorized" with `WWW-Authenticate: Bearer` (RFC 6750), for a request
// the LAN API token refuses (#968).
std::string http_unauthorized_response(std::string_view json);

// The same reply with any media type, for a route that can answer in plain
// text (POST /v1/audio/transcriptions with response_format=text).
std::string http_response(std::string_view status, std::string_view content_type,
                          std::string_view body);

// The 200 head of a native Ollama stream (pull progress, chat and generate):
// NDJSON lines in chunked transfer.
std::string ndjson_response_head();

// The whole reply to a CORS preflight. Browser clients send one before a JSON
// POST with an Authorization header; Allow-Private-Network answers a page on a
// public origin that calls the console.
std::string cors_preflight_response();

} // namespace xllama
