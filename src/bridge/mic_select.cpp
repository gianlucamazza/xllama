// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/mic_select.h"

#include <algorithm>

namespace xllama {

CaptureChoice choose_capture_device(const std::vector<CaptureDevice>& devices,
                                    std::string_view pinned) {
    CaptureChoice out;
    if (!pinned.empty()) {
        const auto it = std::find_if(devices.begin(), devices.end(),
                                     [&](const CaptureDevice& d) { return d.id == pinned; });
        if (it != devices.end()) {
            out.id = it->id;
            out.name = it->name;
            return out;
        }
        out.fell_back = true;
    }
    // The system default: no id, so AudioGraph follows the default endpoint
    // (and a later change of default) rather than freezing the current one.
    const auto def = std::find_if(devices.begin(), devices.end(),
                                  [](const CaptureDevice& d) { return d.is_default; });
    if (def != devices.end())
        out.name = def->name;
    return out;
}

} // namespace xllama
