// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/lan_address_display.h"

#include <doctest/doctest.h>

#include <string>
#include <string_view>

using xllama::format_lan_address_ui_state;
using xllama::format_lan_address_url;
using xllama::format_lan_settings_listening;
using xllama::kHideAddressAccessibleName;
using xllama::kHideAddressLabel;
using xllama::kLanAddressRevealSeconds;
using xllama::kLanAddressUnknownHost;
using xllama::kLanApiIndicator;
using xllama::kShowAddressAccessibleName;
using xllama::kShowAddressLabel;
using xllama::lan_address_after_button_press;
using xllama::lan_address_after_timeout_tick;
using xllama::lan_address_button_accessible_name;
using xllama::lan_address_button_label;

// RFC 5737 documentation address. Tests must not use a real console address.
static constexpr std::string_view kDocHost = "192.0.2.10";
static constexpr int kDocPort = 11434;

TEST_CASE("the bar reads Address and Narrator says Show address until revealed") {
    CHECK(kShowAddressLabel == "Address");
    CHECK(kShowAddressAccessibleName == "Show address");
    CHECK(lan_address_button_label(false) == kShowAddressLabel);
    CHECK(lan_address_button_accessible_name(false) == kShowAddressAccessibleName);
}

TEST_CASE("the bar reads Hide and Narrator says Hide address while shown") {
    CHECK(kHideAddressLabel == "Hide");
    CHECK(kHideAddressAccessibleName == "Hide address");
    CHECK(lan_address_button_label(true) == kHideAddressLabel);
    CHECK(lan_address_button_accessible_name(true) == kHideAddressAccessibleName);
}

TEST_CASE("bar labels are no longer than the accessible names they shorten") {
    CHECK(kShowAddressLabel.size() <= kShowAddressAccessibleName.size());
    CHECK(kHideAddressLabel.size() <= kHideAddressAccessibleName.size());
    CHECK(kShowAddressLabel.size() <= std::string_view("Settings").size());
}

TEST_CASE("a button press toggles reveal and does not restart while shown") {
    CHECK(lan_address_after_button_press(false));
    CHECK_FALSE(lan_address_after_button_press(true));
    CHECK_FALSE(lan_address_after_button_press(lan_address_after_button_press(false)));
}

TEST_CASE("a hide-timer Tick always conceals, including at truncated 29 s") {
    CHECK(kLanAddressRevealSeconds == 30);
    CHECK_FALSE(lan_address_after_timeout_tick());
}

TEST_CASE("the header indicator never includes the address") {
    CHECK(std::string(kLanApiIndicator).find("LAN API") != std::string::npos);
    CHECK(std::string(kLanApiIndicator).find("http://") == std::string::npos);
    CHECK(std::string(kLanApiIndicator).find(kDocHost) == std::string::npos);
}

TEST_CASE("the address line is its own URL") {
    const std::string url = format_lan_address_url(kDocHost, kDocPort);
    CHECK(url == "http://192.0.2.10:11434/v1");
    CHECK(url.find(std::string(kLanApiIndicator)) == std::string::npos);
}

TEST_CASE("empty host uses the placeholder, not a guessed address") {
    CHECK(format_lan_address_url({}, kDocPort) ==
          "http://" + std::string(kLanAddressUnknownHost) + ":11434/v1");
}

TEST_CASE("port 0 omits the colon so a starting listener has no fake port") {
    CHECK(format_lan_address_url(kDocHost, 0) == "http://192.0.2.10/v1");
    CHECK(format_lan_address_url(kDocHost, 0).find(":0") == std::string::npos);
}

TEST_CASE("the settings listening line never includes the URL") {
    const std::string line = format_lan_settings_listening();
    CHECK(line == "Status: listening. Trusted LAN only; no authentication.");
    CHECK(line.find(kDocHost) == std::string::npos);
    CHECK(line.find("http://") == std::string::npos);
}

TEST_CASE("the autopilot state line reports the address UI without the URL") {
    xllama::LanAddressUiState st;
    st.revealed = true;
    st.label = std::string(kHideAddressLabel);
    st.accessible_name = std::string(kHideAddressAccessibleName);
    st.enabled = true;
    st.url_present = true;
    st.focused = "address";
    st.bar_order = "settings,new,history,image,address,run,cancel";
    st.cancel_right = 911.6;
    st.window_width = 960;
    const std::string line = format_lan_address_ui_state(st);
    CHECK(line == "address revealed=1 label=Hide name=\"Hide address\" enabled=1 url_present=1 "
                  "focused=address bar=settings,new,history,image,address,run,cancel "
                  "cancel_right=912 window=960 cancel_visible=1");
    CHECK(line.find("http://") == std::string::npos);
}

TEST_CASE("the state line flags a Cancel button past the window edge") {
    xllama::LanAddressUiState st;
    st.label = std::string(kShowAddressLabel);
    st.cancel_right = 1000;
    st.window_width = 960;
    const std::string line = format_lan_address_ui_state(st);
    CHECK(line.find("cancel_visible=0") != std::string::npos);
    CHECK(line.find("focused=other") != std::string::npos);
    CHECK(line.find("label=Address ") != std::string::npos);
}
