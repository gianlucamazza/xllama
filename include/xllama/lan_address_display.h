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
// line; it has its own line under the status, behind Show address. Whether a
// client needs a token is the API token line under it (api_auth.h).
inline std::string format_lan_settings_listening() {
    return "Status: listening. Trusted LAN only.";
}

// What the autopilot logs about the address UI, so a host check reads the
// state without pixels. The URL itself is never in it: url_present says
// whether the address line has text and is visible.
struct LanAddressUiState {
    bool revealed{false};
    std::string label;           // the bar button's visible label
    std::string accessible_name; // its Narrator name
    bool enabled{false};
    bool url_present{false};
    std::string focused;   // bar target name holding focus, or "other"
    std::string bar_order; // bar targets left to right, comma-separated
    double cancel_right{0};
    double window_width{0};
};

// One line: `address revealed=1 label=Hide name="Hide address" enabled=1
// url_present=1 focused=address bar=settings,...,cancel cancel_right=912
// window=960 cancel_visible=1`. Widths are effective pixels, rounded.
inline std::string format_lan_address_ui_state(const LanAddressUiState& s) {
    auto flag = [](bool b) { return b ? "1" : "0"; };
    auto px = [](double v) { return std::to_string(static_cast<long long>(v + 0.5)); };
    std::string line = "address revealed=";
    line += flag(s.revealed);
    line += " label=" + s.label;
    line += " name=\"" + s.accessible_name + "\"";
    line += " enabled=";
    line += flag(s.enabled);
    line += " url_present=";
    line += flag(s.url_present);
    line += " focused=" + (s.focused.empty() ? std::string("other") : s.focused);
    line += " bar=" + s.bar_order;
    line += " cancel_right=" + px(s.cancel_right);
    line += " window=" + px(s.window_width);
    line += " cancel_visible=";
    line += flag(s.cancel_right > 0 && s.cancel_right <= s.window_width);
    return line;
}

} // namespace xllama
