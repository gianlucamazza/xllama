// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// What the console GUI shows for the LAN API address. The on/off indicator
// stays visible; the host:port stays on its own line, hidden until the user
// presses Address in the bottom bar (Narrator: Show address). Pressing it
// again (Hide; Narrator: Hide address), focus leaving the control, or the
// reveal-window Tick conceals it again. Header-only and WinRT-free so it is
// host-testable (tests/test_lan_address_display.cpp).
#pragma once

#include <string>
#include <string_view>

namespace xllama {

// How long a revealed address stays on screen while the reveal control holds
// focus. The UWP hide timer uses this as its interval; the Tick always hides
// and does not re-check elapsed seconds.
inline constexpr int kLanAddressRevealSeconds = 30;

// Bottom-bar labels: short, so the bar keeps the shared button width. The
// accessible names carry the full action and are also the Settings dialog's
// text-button labels.
inline constexpr std::string_view kShowAddressLabel = "Address";
inline constexpr std::string_view kShowAddressAccessibleName = "Show address";
inline constexpr std::string_view kHideAddressLabel = "Hide";
inline constexpr std::string_view kHideAddressAccessibleName = "Hide address";

// Shown in place of a missing host (the resolver found no IPv4). Not an address.
inline constexpr std::string_view kLanAddressUnknownHost = "<console IP>";

// Bullet + name. Always on the header, independent of reveal. The URL is a
// separate line so a long address is not ellipsized.
inline constexpr std::string_view kLanApiIndicator = "\u25CF LAN API";

// Click on the address button: hide if shown, show if hidden. Never restarts
// the reveal window while the address is already on screen.
inline constexpr bool lan_address_after_button_press(bool currently_revealed) {
    return !currently_revealed;
}

inline constexpr std::string_view lan_address_button_label(bool revealed) {
    return revealed ? kHideAddressLabel : kShowAddressLabel;
}

inline constexpr std::string_view lan_address_button_accessible_name(bool revealed) {
    return revealed ? kHideAddressAccessibleName : kShowAddressAccessibleName;
}

// A hide-timer Tick always conceals the address. Do not re-check elapsed
// seconds: a tick at 29.x s with truncated integer seconds would otherwise
// leave the URL visible with the timer already stopped.
inline constexpr bool lan_address_after_timeout_tick() {
    return false;
}

// `http://host[:port]/v1`. Empty host uses kLanAddressUnknownHost; port is
// omitted when it is not yet known (0).
inline std::string format_lan_address_url(std::string_view host, int port) {
    std::string url = "http://";
    url += host.empty() ? kLanAddressUnknownHost : host;
    if (port > 0) {
        url += ':';
        url += std::to_string(port);
    }
    url += "/v1";
    return url;
}

// Settings status while the listener is running. The URL is never in this
// line; it has its own line under the status, behind Show address.
inline std::string format_lan_settings_listening() {
    return "Status: listening. Trusted LAN only; no authentication.";
}

} // namespace xllama
