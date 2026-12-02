// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// #968: which browser origins may call the LAN API.

#include <doctest/doctest.h>

#include "xllama/api_origin.h"

using namespace xllama;

TEST_CASE("api_origin: a request without Origin is always served") {
    // curl, SDKs and daemons send no Origin; no policy refuses them.
    CHECK(api_origin_allowed(api_origin_policy_default(), false, ""));
    CHECK(api_origin_allowed(parse_api_origins(""), false, ""));
}

TEST_CASE("api_origin: the default allows app and webview schemes, never a web page") {
    const ApiOriginPolicy p = api_origin_policy(/*file_present=*/false, "");
    CHECK(api_origin_allowed(p, true, "vscode-webview://0a1b2c3d"));
    CHECK(api_origin_allowed(p, true, "vscode-file://vscode-app"));
    CHECK(api_origin_allowed(p, true, "app://obsidian.md"));
    CHECK(api_origin_allowed(p, true, "tauri://localhost"));
    // A page anywhere on the web or the LAN, and the forgeable "null".
    CHECK_FALSE(api_origin_allowed(p, true, "https://evil.example"));
    CHECK_FALSE(api_origin_allowed(p, true, "http://192.168.1.20:8080"));
    CHECK_FALSE(api_origin_allowed(p, true, "http://localhost:3000"));
    CHECK_FALSE(api_origin_allowed(p, true, "null"));
    CHECK_FALSE(api_origin_allowed(p, true, ""));
}

TEST_CASE("api_origin: api-origins.txt entries") {
    const ApiOriginPolicy p = parse_api_origins("# web UI on the PC\n"
                                                "http://192.168.1.20:8080\r\n"
                                                "  HTTP://Desk.Local:3000  # case-insensitive\n"
                                                "\n"
                                                "chrome-extension://*\n");
    CHECK(api_origin_allowed(p, true, "http://192.168.1.20:8080"));
    CHECK(api_origin_allowed(p, true, "http://desk.local:3000"));
    CHECK(api_origin_allowed(p, true, "chrome-extension://abcdef"));
    // An exact entry is exact: another port or scheme is a different origin.
    CHECK_FALSE(api_origin_allowed(p, true, "http://192.168.1.20:8081"));
    CHECK_FALSE(api_origin_allowed(p, true, "https://192.168.1.20:8080"));
    // The file replaces the default, it does not add to it.
    CHECK_FALSE(api_origin_allowed(p, true, "vscode-webview://0a1b2c3d"));
    CHECK(describe_api_origin_policy(p, true) ==
          "api-origins.txt: chrome-extension://* http://192.168.1.20:8080 http://desk.local:3000");
}

TEST_CASE("api_origin: '*' restores the old open policy; an empty file allows no browser") {
    const ApiOriginPolicy any = parse_api_origins("*\n");
    CHECK(api_origin_allowed(any, true, "https://evil.example"));
    CHECK(describe_api_origin_policy(any, true) == "api-origins.txt: any origin");
    const ApiOriginPolicy none = api_origin_policy(/*file_present=*/true, "# nothing\n");
    CHECK_FALSE(api_origin_allowed(none, true, "vscode-webview://x"));
    CHECK(api_origin_allowed(none, false, ""));
    CHECK(describe_api_origin_policy(none, true) == "api-origins.txt: no browser origin");
    CHECK(describe_api_origin_policy(api_origin_policy_default(), false) ==
          "default: vscode-webview://* vscode-file://* app://* tauri://*");
}
