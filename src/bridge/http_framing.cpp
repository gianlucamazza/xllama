// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/http_framing.h"

#include <cctype>
#include <limits>

namespace xllama {
namespace {

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
        s.remove_suffix(1);
    return s;
}

// A token character (RFC 9110 tchar): header names are made only of these.
bool tchar(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) ||
           std::string_view("!#$%&'*+-.^_`|~").find(c) != std::string_view::npos;
}

// Strictly decimal, no sign, no overflow.
bool parse_length(std::string_view s, size_t* out) {
    if (s.empty())
        return false;
    size_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9')
            return false;
        const size_t d = static_cast<size_t>(c - '0');
        if (v > (std::numeric_limits<size_t>::max() - d) / 10)
            return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

HttpHead fail(int status, const char* error) {
    HttpHead h;
    h.status = status;
    h.error = error;
    return h;
}

} // namespace

size_t http_head_end(std::string_view data) {
    const size_t at = data.find("\r\n\r\n");
    return at == std::string_view::npos ? std::string_view::npos : at + 4;
}

HttpHead parse_http_head(std::string_view data, size_t max_body) {
    const size_t end = http_head_end(data);
    if (end == std::string_view::npos)
        return data.size() >= kHttpMaxHead ? fail(431, "request head too large")
                                           : fail(400, "incomplete request head");
    if (end > kHttpMaxHead)
        return fail(431, "request head too large");

    HttpHead head;
    head.body_start = end;
    const std::string_view text = data.substr(0, end - 4);
    const size_t line_end = text.find("\r\n");
    const std::string_view line = text.substr(0, line_end);

    // METHOD SP target SP HTTP/x.y, exactly three parts.
    const size_t sp1 = line.find(' ');
    const size_t sp2 = sp1 == std::string_view::npos ? sp1 : line.find(' ', sp1 + 1);
    if (sp1 == 0 || sp2 == std::string_view::npos || sp2 == sp1 + 1 ||
        line.find(' ', sp2 + 1) != std::string_view::npos ||
        line.substr(sp2 + 1).substr(0, 5) != "HTTP/")
        return fail(400, "malformed request line");
    for (char c : line.substr(0, sp1))
        if (!tchar(c))
            return fail(400, "malformed request line");
    head.method = std::string(line.substr(0, sp1));
    head.path = std::string(line.substr(sp1 + 1, sp2 - sp1 - 1));
    if (const size_t q = head.path.find('?'); q != std::string::npos)
        head.path.erase(q);

    bool have_length = false;
    size_t pos = line_end == std::string_view::npos ? text.size() : line_end + 2;
    while (pos < text.size()) {
        size_t eol = text.find("\r\n", pos);
        if (eol == std::string_view::npos)
            eol = text.size();
        const std::string_view field = text.substr(pos, eol - pos);
        pos = eol + 2;
        const size_t colon = field.find(':');
        if (colon == 0 || colon == std::string_view::npos)
            return fail(400, "malformed header field");
        const std::string_view name = field.substr(0, colon);
        for (char c : name)
            if (!tchar(c)) // also rejects "Content-Length :" and folded lines
                return fail(400, "malformed header field");
        const std::string key = lower(name);
        const std::string_view value = trim(field.substr(colon + 1));
        if (key == "transfer-encoding")
            return fail(411, "chunked transfer-encoding not supported; send Content-Length");
        if (key == "content-length") {
            size_t length = 0;
            if (!parse_length(value, &length))
                return fail(400, "invalid Content-Length");
            if (have_length && length != head.content_length)
                return fail(400, "conflicting Content-Length");
            have_length = true;
            head.content_length = length;
        } else if (key == "content-type") {
            head.content_type = std::string(value);
        }
        if (key == "host") {
            if (head.has_host) // equal repeats too: RFC 9112 section 3.2
                return fail(400, "more than one Host header");
            head.has_host = true;
            head.host = std::string(value);
        }
        if (key == "origin") {
            if (head.has_origin && value != head.origin)
                return fail(400, "conflicting Origin");
            head.has_origin = true;
            head.origin = std::string(value);
        }
        if (key == "authorization") {
            if (head.has_authorization && value != head.authorization)
                return fail(400, "conflicting Authorization");
            head.has_authorization = true;
            head.authorization = std::string(value);
        }
    }
    if (!head.has_host && line.substr(sp2 + 1) != "HTTP/1.0")
        return fail(400, "missing Host header");
    if (head.content_length > max_body)
        return fail(413, "request body too large");
    return head;
}

const char* http_framing_status(int code) {
    switch (code) {
    case 403:
        return "403 Forbidden";
    case 408:
        return "408 Request Timeout";
    case 411:
        return "411 Length Required";
    case 413:
        return "413 Payload Too Large";
    case 431:
        return "431 Request Header Fields Too Large";
    default:
        return "400 Bad Request";
    }
}

namespace {

std::string response_with(std::string_view status, std::string_view content_type,
                          std::string_view body, int retry_after_seconds,
                          std::string_view extra_header = {}) {
    std::string out = "HTTP/1.1 ";
    out += status;
    out += "\r\nContent-Type: ";
    out += content_type;
    out += "\r\nContent-Length: ";
    out += std::to_string(body.size());
    if (retry_after_seconds > 0) {
        out += "\r\nRetry-After: ";
        out += std::to_string(retry_after_seconds);
    }
    if (!extra_header.empty()) {
        out += "\r\n";
        out += extra_header;
    }
    // Allow-Origin alone is not enough for browser clients: they send a custom
    // Authorization header + application/json, which triggers a CORS preflight
    // (cors_preflight_response).
    out += "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    out += body;
    return out;
}

} // namespace

std::string http_json_response(std::string_view status, std::string_view json) {
    return response_with(status, "application/json", json, 0);
}

std::string http_json_response(std::string_view status, std::string_view json,
                               int retry_after_seconds) {
    return response_with(status, "application/json", json,
                         retry_after_seconds > 0 ? retry_after_seconds : 1);
}

std::string http_unauthorized_response(std::string_view json) {
    return response_with("401 Unauthorized", "application/json", json, 0,
                         "WWW-Authenticate: Bearer");
}

std::string http_response(std::string_view status, std::string_view content_type,
                          std::string_view body) {
    return response_with(status, content_type, body, 0);
}

std::string ndjson_response_head() {
    return "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n"
           "Transfer-Encoding: chunked\r\nConnection: close\r\n"
           "Access-Control-Allow-Origin: *\r\n\r\n";
}

std::string cors_preflight_response() {
    return "HTTP/1.1 204 No Content\r\n"
           "Access-Control-Allow-Origin: *\r\n"
           "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
           "Access-Control-Allow-Private-Network: true\r\n"
           "Access-Control-Max-Age: 86400\r\n"
           "Content-Length: 0\r\nConnection: close\r\n\r\n";
}

} // namespace xllama
