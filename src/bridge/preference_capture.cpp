// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/preference_capture.h"
#include "xllama/json_utils.h"
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <sstream>

namespace xllama {
namespace {

std::string now_iso_utc() {
    using clock = std::chrono::system_clock;
    const auto t = clock::to_time_t(clock::now());
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

} // namespace

bool preference_label_valid(const std::string& label) {
    return label == "like" || label == "dislike" || label == "correction" || label == "implicit";
}

const char* sample_origin_name(SampleOrigin origin) {
    return origin == SampleOrigin::Gui ? "gui" : "lan";
}

SampleOrigin preference_sample_origin(const std::string& jsonl_line) {
    // A real parse, not a substring search: message text is the sender's, and
    // only the top-level key counts.
    const nlohmann::json line =
        nlohmann::json::parse(jsonl_line, nullptr, /*allow_exceptions=*/false);
    if (!line.is_object())
        return SampleOrigin::Lan;
    const auto origin = line.find("origin");
    if (origin == line.end() || !origin->is_string() || origin->get<std::string>() != "gui")
        return SampleOrigin::Lan;
    return SampleOrigin::Gui;
}

bool parse_preference_sample(const std::string& jsonl_line, PreferenceSample& out,
                             std::string* err) {
    out = PreferenceSample{};
    const auto fail = [err](const char* why) {
        if (err)
            *err = why;
        return false;
    };
    const nlohmann::json line =
        nlohmann::json::parse(jsonl_line, nullptr, /*allow_exceptions=*/false);
    if (!line.is_object())
        return fail("not a JSON object (or not valid UTF-8 JSON)");
    const auto optional_string = [&line](const char* key, std::string& dst) {
        const auto it = line.find(key);
        if (it == line.end())
            return true;
        if (!it->is_string())
            return false;
        dst = it->get<std::string>();
        return true;
    };
    std::string origin;
    if (!optional_string("label", out.label))
        return fail("\"label\" is not a string");
    if (!optional_string("origin", origin))
        return fail("\"origin\" is not a string");
    if (!optional_string("preferred_assistant", out.preferred_assistant))
        return fail("\"preferred_assistant\" is not a string");
    if (!out.label.empty() && !preference_label_valid(out.label))
        return fail("unknown \"label\"");
    if (out.label == "correction" &&
        out.preferred_assistant.find_first_not_of(" \t\r\n") == std::string::npos)
        return fail("a correction has no \"preferred_assistant\" text");
    out.origin = origin == "gui" ? SampleOrigin::Gui : SampleOrigin::Lan;

    const auto messages = line.find("messages");
    if (messages == line.end() || !messages->is_array() || messages->empty())
        return fail("\"messages\" is missing, not an array, or empty");
    for (const auto& m : *messages) {
        if (!m.is_object())
            return fail("a message is not an object");
        const auto role = m.find("role");
        const auto content = m.find("content");
        if (role == m.end() || !role->is_string() || content == m.end() || !content->is_string())
            return fail("a message has no string \"role\" and \"content\"");
        out.messages.emplace_back(role->get<std::string>(), content->get<std::string>());
    }
    return true;
}

std::string
format_preference_sample_jsonl(SampleOrigin origin, const std::string& label,
                               const std::vector<std::pair<std::string, std::string>>& messages,
                               const std::string& preferred_assistant, const std::string& ts_iso) {
    if (!preference_label_valid(label) || messages.empty() ||
        (label == "correction" &&
         preferred_assistant.find_first_not_of(" \t\r\n") == std::string::npos))
        return {};
    std::ostringstream os;
    os << "{\"ts\":\"" << json_escape(ts_iso.empty() ? now_iso_utc() : ts_iso) << "\","
       << "\"origin\":\"" << sample_origin_name(origin) << "\","
       << "\"label\":\"" << json_escape(label) << "\",\"messages\":[";
    for (size_t i = 0; i < messages.size(); ++i) {
        if (i)
            os << ',';
        os << "{\"role\":\"" << json_escape(messages[i].first) << "\",\"content\":\""
           << json_escape(messages[i].second) << "\"}";
    }
    os << ']';
    if (!preferred_assistant.empty())
        os << ",\"preferred_assistant\":\"" << json_escape(preferred_assistant) << '"';
    os << '}';
    return os.str();
}

bool append_preference_sample_file(const std::string& path, const std::string& jsonl_line) {
    if (jsonl_line.empty())
        return false;
    std::ofstream out(path, std::ios::app | std::ios::binary);
    if (!out)
        return false;
    out << jsonl_line;
    if (jsonl_line.back() != '\n')
        out << '\n';
    return static_cast<bool>(out);
}

} // namespace xllama
