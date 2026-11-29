// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "xllama/local_knob.h"

#include <istream>
#include <string>

namespace xllama {

// An operator declaration is not hardware detection. Unknown stays explicit.
inline std::string declared_benchmark_host(const std::string& hardware) {
    if (hardware == "xbox-series-s" || hardware == "xbox-series-x")
        return hardware + "-declared";
    return "xbox-unknown";
}

// The one-shot selftest flag holds a single SKU name, optionally followed by a line ending.
// Reject an oversized flag in full, including one starting with a legitimate declaration.
inline std::string read_benchmark_hardware_flag(std::istream& flag) {
    char bytes[32];
    flag.read(bytes, sizeof(bytes));
    if (!flag.eof() || flag.bad())
        return {};
    return normalize_knob_text({bytes, static_cast<std::size_t>(flag.gcount())});
}

} // namespace xllama
