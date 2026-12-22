// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Which Host names the LAN API answers to (#1273). A DNS-rebinding page loads
// from its own name, repoints that name at the console, and then reads the API
// as same-origin: the browser sends no Origin on such a GET, so api_origin.h
// cannot see it. The request still carries the page's name in Host, and a page
// cannot change that, so the server refuses a DNS name it does not know before
// it reads the body or routes anything. An IP literal cannot be rebound.
//
// Defence in depth, not authentication: any client that is not a browser can
// send the Host it likes. The API token (api_auth.h) is what limits those.
// Nothing here resolves a name. Written from RFC 9110 section 7.2 and RFC 3986
// section 3.2.2. WinRT-free; the UWP server applies it.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// LocalState file with extra host names, read when the listener starts.
inline constexpr std::string_view kApiHostsFile = "api-hosts.txt";

struct ApiHostPolicy {
    std::vector<std::string> names; // extra DNS names: lower-case, no trailing dot
    std::size_t ignored = 0;        // lines that are not a DNS name
};

// The file's text: one DNS name per line, without scheme or port; '#' starts a
// comment and blank lines are ignored. Names are added to the built-in rule
// below, and match exactly: no wildcard, no subdomains. A line that is not a
// DNS name is counted in `ignored` and allows nothing.
ApiHostPolicy parse_api_hosts(std::string_view text);

// The answer for one request. status 0 serves it; otherwise reply with the
// status (400 malformed value, 403 name not allowed), `error` as the message
// and `log` as the log line's text. Neither repeats a malformed value.
struct ApiHostVerdict {
    int status = 0;
    std::string error;
    std::string log;
};

// Served: no Host (HTTP/1.0 only; parse_http_head refuses HTTP/1.1 without
// one), an IPv4 or bracketed IPv6 literal, localhost, a single-label name, a
// name under .local, or a name in the policy; each with an optional port,
// which is checked for syntax and not compared to the listener's. Names compare
// case-insensitively and one trailing dot is ignored.
ApiHostVerdict check_api_host(const ApiHostPolicy& policy, bool has_host, std::string_view host);

// One log line describing the policy in force, for xllama.log.
std::string describe_api_host_policy(const ApiHostPolicy& policy);

} // namespace xllama
