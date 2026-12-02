// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Which browser origins may call the LAN API (#968). A web page can make a
// browser send a "simple" cross-origin POST (Content-Type text/plain, no
// custom header) without a CORS preflight; hiding the response does not stop
// the request, so inference, /api/pull and /v1/preferences would run for any
// page open on the LAN. Browsers always send Origin on such a request, and a
// page cannot forge it, so the server refuses a request whose Origin is not
// allowed before it routes anything. Clients that send no Origin (curl, SDKs,
// daemons) are unaffected. WinRT-free; the UWP server applies it.
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// LocalState file with the allowed origins, read when the listener starts.
inline constexpr std::string_view kApiOriginsFile = "api-origins.txt";

struct ApiOriginPolicy {
    bool any = false;                 // "*": every origin (the behaviour before #968)
    std::vector<std::string> exact;   // "http://192.168.1.20:8080", lower-case
    std::vector<std::string> schemes; // "vscode-webview" from "vscode-webview://*"
};

// Without the file: the schemes of editor webviews and desktop app shells
// (Continue.dev runs in a VS Code webview), which no web page can claim. No
// http or https origin, and not "null" (a sandboxed iframe can send it).
ApiOriginPolicy api_origin_policy_default();

// The file's text: one entry per line, '#' starts a comment, blank lines are
// ignored. "*" allows every origin; "scheme://*" every origin of that scheme;
// anything else is one exact origin (scheme://host[:port], compared
// case-insensitively). An empty file allows no browser origin at all.
ApiOriginPolicy parse_api_origins(std::string_view text);

// The policy for a listener start: the file's when it exists, else the default.
ApiOriginPolicy api_origin_policy(bool file_present, std::string_view text);

// True when a request may be served: no Origin header, or an allowed one.
bool api_origin_allowed(const ApiOriginPolicy& policy, bool has_origin, std::string_view origin);

// One log line describing the policy in force, for xllama.log.
std::string describe_api_origin_policy(const ApiOriginPolicy& policy, bool file_present);

} // namespace xllama
