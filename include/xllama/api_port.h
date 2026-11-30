// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The LAN API port: its default and which ports the console can bind. The one
// home for the value; the server, the autopilot `set_api` op, the Settings
// page and the LAN harnesses (scripts/lan_api_defaults.py) all read it here.
#pragma once

#include "xllama/local_knob.h"

#include <optional>
#include <string_view>

namespace xllama::api {

// Ollama's default port, familiar to clients.
inline constexpr int kDefaultApiPort = 11434;

// An unprivileged, non-ephemeral port other than the Device Portal's 11443.
inline constexpr bool port_bindable(int port) {
    return port >= 1025 && port <= 49151 && port != 11443;
}

static_assert(port_bindable(kDefaultApiPort), "the default LAN API port must be bindable");

// The port LocalState\api-port.txt asks for, as the server binds it and the
// Settings page shows it: a whole integer that port_bindable accepts, else the
// default. One decision, so the page cannot show a port the server refuses.
inline int configured_api_port(std::string_view text) {
    const std::optional<int> p = ::xllama::parse_knob_int(text);
    return (p && port_bindable(*p)) ? *p : kDefaultApiPort;
}

// The port typed in Settings: a whole integer that port_bindable accepts, or
// nothing. The dialog stays open on nothing instead of closing and dropping
// every other change the user made in it.
inline std::optional<int> typed_api_port(std::string_view text) {
    const std::optional<int> p = ::xllama::parse_knob_int(text);
    if (p && port_bindable(*p))
        return p;
    return std::nullopt;
}

} // namespace xllama::api
