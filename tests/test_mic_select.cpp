// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/mic_select.h"

#include <vector>

using xllama::CaptureDevice;
using xllama::choose_capture_device;

namespace {
const std::vector<CaptureDevice> kDevices = {
    {"\\\\?\\SWD#MMDEVAPI#{0.0.1.00000000}.{headset}", "Headset Microphone (Xbox Wireless)", true},
    {"\\\\?\\SWD#MMDEVAPI#{0.0.1.00000000}.{usb}", "Microphone (USB Audio Device)", false},
};
} // namespace

TEST_CASE("mic select: no pin follows the system default") {
    const auto c = choose_capture_device(kDevices, "");
    CHECK(c.id.empty()); // the default endpoint, not a frozen device id
    CHECK(c.name == "Headset Microphone (Xbox Wireless)");
    CHECK_FALSE(c.fell_back);
}

TEST_CASE("mic select: a pinned device that is present is used") {
    const auto c = choose_capture_device(kDevices, kDevices[1].id);
    CHECK(c.id == kDevices[1].id);
    CHECK(c.name == "Microphone (USB Audio Device)");
    CHECK_FALSE(c.fell_back);
}

TEST_CASE("mic select: a pinned device that is gone falls back to the default, and says so") {
    const auto c = choose_capture_device(kDevices, "\\\\?\\SWD#MMDEVAPI#{gone}");
    CHECK(c.id.empty());
    CHECK(c.name == "Headset Microphone (Xbox Wireless)");
    CHECK(c.fell_back);
}

TEST_CASE("mic select: no device listed still opens the default endpoint") {
    const auto none = choose_capture_device({}, "");
    CHECK(none.id.empty());
    CHECK(none.name.empty());
    CHECK_FALSE(none.fell_back);
    CHECK(choose_capture_device({}, "pinned").fell_back);
}
