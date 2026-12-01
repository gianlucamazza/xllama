// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Preference capture — LocalState training samples for host retrain (hybrid loop).
// Pure helpers (no WinRT) so host unit tests cover formatting.
#pragma once

#include <string>
#include <vector>

namespace xllama {

// like | dislike | correction | implicit
bool preference_label_valid(const std::string& label);

// Where a sample came from. The pad's Like / Dislike / Correct writes Gui; the
// LAN route POST /v1/preferences writes Lan. The LAN API has no authentication,
// and a LAN sample is whatever its sender wrote (including the correction text a
// model is trained on), so in-app training uses Gui samples unless the user
// opts in to Lan ones.
enum class SampleOrigin { Gui, Lan };

// "gui" | "lan".
const char* sample_origin_name(SampleOrigin origin);

// Origin of one samples.jsonl line: Gui only when the line is a JSON object
// whose top-level "origin" is "gui". Anything else is Lan, the less trusted
// origin: a line with no origin (written before origins were recorded), an
// unknown value, or a line that does not parse.
SampleOrigin preference_sample_origin(const std::string& jsonl_line);

// One JSON object per line (JSONL), newline-free. Keys: ts, origin, label,
// messages and, for a correction, preferred_assistant. Empty when the label is
// invalid, there are no messages, or a correction has no text.
std::string
format_preference_sample_jsonl(SampleOrigin origin, const std::string& label,
                               const std::vector<std::pair<std::string, std::string>>& messages,
                               const std::string& preferred_assistant = {},
                               const std::string& ts_iso = {});

// Append one line + newline to path (create parent dirs not handled here).
// Returns false on I/O error.
bool append_preference_sample_file(const std::string& path, const std::string& jsonl_line);

// Default relative path under LocalState.
inline const char* kPreferenceSamplesRelPath = "training/samples.jsonl";

} // namespace xllama
