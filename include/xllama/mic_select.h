// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Which microphone speech input records from (speech-to-text P3, ADR 0016).
//
// The console can have several capture devices at once: the Xbox Wireless
// headset, a USB microphone. The rule is the one desktop dictation follows:
// record from the system default unless the user pinned a device, and fall
// back to the default, saying so, when the pinned one is gone. The device list
// itself comes from WinRT (uwp/mic-capture.cpp); the choice is made here so it
// is host-tested.
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace xllama {

struct CaptureDevice {
    std::string id;   // DeviceInformation::Id, stable across launches
    std::string name; // DeviceInformation::Name, for the settings list
    bool is_default = false;
};

struct CaptureChoice {
    // The device to open. Empty means the system default capture endpoint,
    // which is what AudioGraph opens without a DeviceInformation.
    std::string id;
    std::string name;       // empty when the default has no listed device
    bool fell_back = false; // a pinned device was not found: tell the user
};

// |pinned| is the settings value: empty for "system default".
CaptureChoice choose_capture_device(const std::vector<CaptureDevice>& devices,
                                    std::string_view pinned);

} // namespace xllama
