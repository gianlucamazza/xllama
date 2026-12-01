// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/lan_address_display.h"

#include <doctest/doctest.h>

#include <string>
#include <string_view>

using xllama::format_lan_address_url;
using xllama::format_lan_endpoint_label;
using xllama::format_lan_settings_listening;
using xllama::kLanAddressRevealSeconds;
using xllama::kLanAddressUnknownHost;
using xllama::kLanApiIndicator;
using xllama::kShowAddressAccessibleName;
using xllama::kShowAddressLabel;
using xllama::lan_address_reveal_expired;
using xllama::lan_address_visible;

// RFC 5737 documentation address. Tests must not use a real console address.
static constexpr std::string_view kDocHost = "192.0.2.10";
static constexpr int kDocPort = 11434;

TEST_CASE("Show address label is the pad-facing name and the Narrator name") {
    CHECK(kShowAddressLabel == "Show address");
    CHECK(kShowAddressAccessibleName == "Show address");
}

TEST_CASE("masked header keeps the LAN API indicator and omits the address") {
    const std::string line = format_lan_endpoint_label(false, kDocHost, kDocPort);
    CHECK(line == std::string(kLanApiIndicator));
    CHECK(line.find("LAN API") != std::string::npos);
    CHECK(line.find(kDocHost) == std::string::npos);
    CHECK(line.find("http://") == std::string::npos);
    CHECK(line.find(std::to_string(kDocPort)) == std::string::npos);
}

TEST_CASE("revealed header is the indicator, then the documentation URL") {
    const std::string url = format_lan_address_url(kDocHost, kDocPort);
    CHECK(url == "http://192.0.2.10:11434/v1");
    const std::string line = format_lan_endpoint_label(true, kDocHost, kDocPort);
    CHECK(line == std::string(kLanApiIndicator) + "  " + url);
    CHECK(line.find(kDocHost) != std::string::npos);
}

TEST_CASE("empty host uses the placeholder, not a guessed address") {
    CHECK(format_lan_address_url({}, kDocPort) ==
          "http://" + std::string(kLanAddressUnknownHost) + ":11434/v1");
    const std::string masked = format_lan_endpoint_label(false, {}, kDocPort);
    CHECK(masked.find("http://") == std::string::npos);
    CHECK(masked.find(kLanAddressUnknownHost) == std::string::npos);
}

TEST_CASE("port 0 omits the colon so a starting listener has no fake port") {
    CHECK(format_lan_address_url(kDocHost, 0) == "http://192.0.2.10/v1");
    CHECK(format_lan_endpoint_label(true, kDocHost, 0).find(":0") == std::string::npos);
}

TEST_CASE("masked settings listening line omits the URL") {
    const std::string line = format_lan_settings_listening(false, kDocHost, kDocPort);
    CHECK(line == "Status: listening. Trusted LAN only; no authentication.");
    CHECK(line.find(kDocHost) == std::string::npos);
    CHECK(line.find("http://") == std::string::npos);
}

TEST_CASE("revealed settings listening line includes the documentation URL") {
    const std::string line = format_lan_settings_listening(true, kDocHost, kDocPort);
    CHECK(line == "Status: listening at http://192.0.2.10:11434/v1. Trusted LAN only; no "
                  "authentication.");
}

TEST_CASE("reveal stays on while focused until the window elapses") {
    CHECK(kLanAddressRevealSeconds == 30);
    CHECK(lan_address_visible(true, true, 0));
    CHECK(lan_address_visible(true, true, kLanAddressRevealSeconds - 1));
    CHECK_FALSE(lan_address_visible(true, true, kLanAddressRevealSeconds));
    CHECK_FALSE(lan_address_visible(true, true, kLanAddressRevealSeconds + 1));
    CHECK_FALSE(lan_address_reveal_expired(kLanAddressRevealSeconds - 1));
    CHECK(lan_address_reveal_expired(kLanAddressRevealSeconds));
}

TEST_CASE("reveal is off until the user asks, and off when focus leaves") {
    CHECK_FALSE(lan_address_visible(false, true, 0));
    CHECK_FALSE(lan_address_visible(true, false, 0));
    CHECK_FALSE(lan_address_visible(true, true, -1));
    CHECK_FALSE(lan_address_visible(false, false, 0));
}
