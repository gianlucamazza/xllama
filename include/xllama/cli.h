// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include "xllama/inference_params.h"

#include <string>

namespace xllama {

// Parse command-line arguments into InferenceParams.
// Returns true on success and false if parsing fails.
// On --help, prints usage to stdout and exits successfully.
bool parse_cli_args(int argc, char** argv, InferenceParams& out);

// The --help text. Its defaults are rendered from a default InferenceParams,
// so they are the values an omitted flag gets.
std::string cli_help_text(const char* prog);

} // namespace xllama
