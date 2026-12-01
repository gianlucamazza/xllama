// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// What the console GUI shows for the LAN API address. The on/off indicator
// stays visible; the host:port stays hidden until the user presses Show
// address, then hides again when focus leaves that control or the reveal
// window elapses. Header-only and WinRT-free so it is host-testable
// (tests/test_lan_address_display.cpp).
#pragma once

#include <string>
#include <string_view>

namespace xllama {

// How long a revealed address stays on screen while the reveal control holds
// focus. "About 30 s" on the pad; the UWP timer uses this value.
inline constexpr int kLanAddressRevealSeconds = 30;

inline constexpr std::string_view kShowAddressLabel = "Show address";
inline constexpr std::string_view kShowAddressAccessibleName = "Show address";

// Shown in place of a missing host (the resolver found no IPv4). Not an address.
inline constexpr std::string_view kLanAddressUnknownHost = "<console IP>";

// Bullet + name. Always on the header, independent of reveal.
inline constexpr std::string_view kLanApiIndicator = "\u25CF LAN API";

// The address is on screen only while the user has revealed it, the Show
// address control still holds focus, and the reveal window has not elapsed.
inline constexpr bool lan_address_visible(bool revealed, bool reveal_control_focused,
                                          int seconds_since_reveal) {
    return revealed && reveal_control_focused && seconds_since_reveal >= 0 &&
           seconds_since_reveal < kLanAddressRevealSeconds;
}

inline constexpr bool lan_address_reveal_expired(int seconds_since_reveal) {
    return seconds_since_reveal >= kLanAddressRevealSeconds;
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

// Header first line. Masked: the indicator only. Revealed: indicator, two
// spaces, then the URL — the same spacing the line had when the URL was always
// on.
inline std::string format_lan_endpoint_label(bool revealed, std::string_view host, int port) {
    if (!revealed)
        return std::string(kLanApiIndicator);
    return std::string(kLanApiIndicator) + "  " + format_lan_address_url(host, port);
}

// Settings status while the listener is running. Masked omits the URL; the
// trusted-LAN sentence stays either way.
inline std::string format_lan_settings_listening(bool revealed, std::string_view host, int port) {
    std::string text = "Status: listening";
    if (revealed)
        text += " at " + format_lan_address_url(host, port);
    text += ". Trusted LAN only; no authentication.";
    return text;
}

} // namespace xllama
