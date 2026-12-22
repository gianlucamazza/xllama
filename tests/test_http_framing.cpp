// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/http_framing.h"

#include <string>

using xllama::parse_http_head;

namespace {
std::string head(const std::string& fields) {
    return "POST /v1/preferences?x=1 HTTP/1.1\r\nHost: xbox\r\n" + fields + "\r\n";
}
} // namespace

TEST_CASE("http head: a well-formed request parses exactly") {
    const std::string req = head("Content-Length: 5\r\n") + "hello";
    const auto h = parse_http_head(req);
    CHECK(h.status == 0);
    CHECK(h.method == "POST");
    CHECK(h.path == "/v1/preferences");
    CHECK(h.content_length == 5);
    CHECK(req.substr(h.body_start) == "hello");
    // Case-insensitive name, optional whitespace, a repeat that agrees.
    CHECK(parse_http_head(head("content-length:   7  \r\nCONTENT-LENGTH: 7\r\n")).content_length ==
          7);
    // No Content-Length: an empty body (GET, or a POST with nothing to send).
    CHECK(parse_http_head("GET / HTTP/1.1\r\nHost: x\r\n\r\n").status == 0);
    CHECK(parse_http_head("GET / HTTP/1.1\r\nHost: x\r\n\r\n").content_length == 0);
}

TEST_CASE("http head: Content-Length is one exact decimal (F02)") {
    // The audit sent a negative length and got 200.
    for (const char* bad :
         {"-1", "+5", "5x", " ", "", "0x10", "1e3", "5, 5", "99999999999999999999999"})
        CHECK_MESSAGE(
            parse_http_head(head(std::string("Content-Length: ") + bad + "\r\n")).status == 400,
            bad);
    CHECK(parse_http_head(head("Content-Length: 5\r\nContent-Length: 6\r\n")).error ==
          "conflicting Content-Length");
    // A substring is not the header: the old reader matched "x-content-length:".
    CHECK(parse_http_head(head("X-Content-Length: 9\r\n")).content_length == 0);
}

TEST_CASE("http head: limits are refusals, not clamps") {
    CHECK(parse_http_head(head("Content-Length: 8388608\r\n")).status == 0);
    CHECK(parse_http_head(head("Content-Length: 8388609\r\n")).status == 413);
    CHECK(parse_http_head(head("Content-Length: 5\r\n"), 4).status == 413);
    CHECK(parse_http_head(head("Transfer-Encoding: chunked\r\n")).status == 411);
    CHECK(parse_http_head(head("Transfer-Encoding: gzip\r\n")).status == 411);
    const std::string huge =
        "GET / HTTP/1.1\r\nHost: x\r\nX: " + std::string(xllama::kHttpMaxHead, 'a');
    CHECK(parse_http_head(huge).status == 431);
}

TEST_CASE("http head: malformed request lines and fields are 400") {
    for (const char* bad :
         {"GET /\r\n\r\n", "GET  / HTTP/1.1\r\nHost: x\r\n\r\n",
          "GET / HTTP/1.1 x\r\nHost: x\r\n\r\n", " GET / HTTP/1.1\r\nHost: x\r\n\r\n",
          "GET / FTP/1.1\r\n\r\n", "GET / HTTP/1.1\r\nHost: x\r\nNoColon\r\n\r\n",
          "GET / HTTP/1.1\r\nHost: x\r\nContent-Length : 3\r\n\r\n",
          "GET / HTTP/1.1\r\nHost: x\r\n folded: x\r\n\r\n", "GET / HTTP/1.1\r\nHost: x\r\n"})
        CHECK_MESSAGE(parse_http_head(bad).status == 400, bad);
}

TEST_CASE("http_head_end finds the terminator or reports an incomplete head") {
    CHECK(xllama::http_head_end("GET / HTTP/1.1\r\n\r\nbody") == 18);
    CHECK(xllama::http_head_end("GET / HTTP/1.1\r\n") == std::string::npos);
}

TEST_CASE("http reply: a framing refusal's status line carries the code it was refused with") {
    // Every code parse_http_head and the transport's deadlines produce.
    for (const int code : {400, 408, 411, 413, 431}) {
        const std::string line = xllama::http_framing_status(code);
        CAPTURE(code);
        CHECK(line.rfind(std::to_string(code) + " ", 0) == 0);
        CHECK(line.size() > 4);
    }
    CHECK(std::string(xllama::http_framing_status(413)) == "413 Payload Too Large");
    // Anything else is a plain bad request, never an empty or foreign status.
    CHECK(std::string(xllama::http_framing_status(0)) == "400 Bad Request");
    CHECK(std::string(xllama::http_framing_status(500)) == "400 Bad Request");

    const std::string req =
        "POST /v1/preferences HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";
    CHECK(std::string(xllama::http_framing_status(parse_http_head(req).status)) ==
          "411 Length Required");
}

TEST_CASE("http reply: a JSON reply is one head and the body, with its length in bytes") {
    CHECK(xllama::http_json_response("200 OK", "{}") ==
          "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n"
          "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}");

    // Content-Length counts bytes: "è" is two in UTF-8.
    const std::string body = "{\"error\":\"modello non è qui\"}";
    const std::string reply = xllama::http_json_response("404 Not Found", body);
    const size_t end = xllama::http_head_end(reply);
    REQUIRE(end != std::string::npos);
    CHECK(reply.substr(end) == body);
    CHECK(reply.find("\r\nContent-Length: " + std::to_string(body.size()) + "\r\n") !=
          std::string::npos);
    CHECK(reply.rfind("HTTP/1.1 404 Not Found\r\n", 0) == 0);

    const std::string empty = xllama::http_json_response("503 Service Unavailable", "");
    CHECK(empty.find("\r\nContent-Length: 0\r\n") != std::string::npos);
    CHECK(xllama::http_head_end(empty) == empty.size());
}

TEST_CASE("http reply: a busy reply carries Retry-After, other replies do not (#1168)") {
    CHECK(xllama::http_json_response("503 Service Unavailable", "{}", 15) ==
          "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
          "Content-Length: 2\r\nRetry-After: 15\r\n"
          "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}");
    // A non-positive value still tells the client to retry, after a second.
    CHECK(xllama::http_json_response("503 Service Unavailable", "{}", 0)
              .find("\r\nRetry-After: 1\r\n") != std::string::npos);
    CHECK(xllama::http_json_response("503 Service Unavailable", "{}").find("Retry-After") ==
          std::string::npos);
}

TEST_CASE("http reply: the NDJSON head opens a chunked stream and nothing else") {
    const std::string head = xllama::ndjson_response_head();
    CHECK(head == "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n"
                  "Transfer-Encoding: chunked\r\nConnection: close\r\n"
                  "Access-Control-Allow-Origin: *\r\n\r\n");
    CHECK(xllama::http_head_end(head) == head.size());
    CHECK(head.find("Content-Length") == std::string::npos); // chunked: never both
}

TEST_CASE("http reply: the CORS preflight is a complete bodyless 204") {
    const std::string reply = xllama::cors_preflight_response();
    CHECK(reply.rfind("HTTP/1.1 204 No Content\r\n", 0) == 0);
    CHECK(xllama::http_head_end(reply) == reply.size());
    for (const char* field : {"\r\nAccess-Control-Allow-Origin: *\r\n",
                              "\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n",
                              "\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\n",
                              "\r\nAccess-Control-Allow-Private-Network: true\r\n",
                              "\r\nAccess-Control-Max-Age: 86400\r\n", "\r\nContent-Length: 0\r\n",
                              "\r\nConnection: close\r\n"})
        CHECK_MESSAGE(reply.find(field) != std::string::npos, field);
}

TEST_CASE("parse_http_head: Origin is kept for the origin check (#968)") {
    const std::string none =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n";
    xllama::HttpHead h = parse_http_head(none);
    REQUIRE(h.status == 0);
    CHECK_FALSE(h.has_origin);
    h = parse_http_head("POST /api/pull HTTP/1.1\r\nHost: x\r\norigin:  https://evil.example \r\n"
                        "Content-Type: text/plain\r\nContent-Length: 0\r\n\r\n");
    REQUIRE(h.status == 0);
    CHECK(h.has_origin);
    CHECK(h.origin == "https://evil.example");
    // A repeat must agree, like Content-Length: two origins are not one request.
    h = parse_http_head("POST / HTTP/1.1\r\nHost: x\r\nOrigin: app://a\r\nOrigin: app://a\r\n\r\n");
    CHECK(h.status == 0);
    h = parse_http_head("POST / HTTP/1.1\r\nHost: x\r\nOrigin: vscode-webview://a\r\nOrigin: "
                        "https://evil.example\r\n\r\n");
    CHECK(h.status == 400);
    CHECK(h.error == "conflicting Origin");
}

TEST_CASE("http head: Content-Type is kept as sent, for multipart routes") {
    const std::string req = "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\n"
                            "content-type: multipart/form-data; boundary=\"x;y\"\r\n"
                            "Content-Length: 4\r\n\r\nbody";
    const xllama::HttpHead head = xllama::parse_http_head(req);
    CHECK(head.status == 0);
    CHECK(head.content_type == "multipart/form-data; boundary=\"x;y\"");
    CHECK(xllama::parse_http_head("GET / HTTP/1.1\r\nHost: x\r\n\r\n").content_type.empty());
}

TEST_CASE("http reply: any media type, same framing as JSON") {
    CHECK(xllama::http_response("200 OK", "text/plain; charset=utf-8", "Ciao") ==
          "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: 4\r\n"
          "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\nCiao");
    CHECK(xllama::http_json_response("200 OK", "{}") ==
          xllama::http_response("200 OK", "application/json", "{}"));
}

TEST_CASE("http head: HTTP/1.1 needs exactly one Host (RFC 9112 section 3.2)") {
    auto h = parse_http_head("GET / HTTP/1.1\r\nHOST:  xbox:11434 \r\n\r\n");
    CHECK(h.status == 0);
    CHECK(h.has_host);
    CHECK(h.host == "xbox:11434");
    h = parse_http_head("GET / HTTP/1.1\r\n\r\n");
    CHECK(h.status == 400);
    CHECK(h.error == "missing Host header");
    h = parse_http_head("GET / HTTP/1.0\r\n\r\n");
    CHECK(h.status == 0);
    CHECK_FALSE(h.has_host);
    // A second Host is refused even when it agrees, in either version.
    for (const char* second : {"xbox", "attacker.example"})
        for (const char* version : {"1.0", "1.1"}) {
            h = parse_http_head(std::string("GET / HTTP/") + version +
                                "\r\nHost: xbox\r\nhost: " + second + "\r\n\r\n");
            CHECK(h.status == 400);
            CHECK(h.error == "more than one Host header");
        }
    // An empty value is present; check_api_host refuses it.
    h = parse_http_head("GET / HTTP/1.1\r\nHost:\r\n\r\n");
    CHECK(h.status == 0);
    CHECK(h.has_host);
    CHECK(h.host.empty());
}
