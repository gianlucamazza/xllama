// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/api_origin.h"

#include <algorithm>
#include <cctype>

namespace xllama {
namespace {

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.remove_suffix(1);
    return s;
}

} // namespace

ApiOriginPolicy api_origin_policy_default() {
    ApiOriginPolicy p;
    p.schemes = {"vscode-webview", "vscode-file", "app", "tauri"};
    return p;
}

ApiOriginPolicy parse_api_origins(std::string_view text) {
    ApiOriginPolicy p;
    while (!text.empty()) {
        const size_t eol = text.find('\n');
        std::string_view line = text.substr(0, eol);
        text = eol == std::string_view::npos ? std::string_view{} : text.substr(eol + 1);
        if (const size_t hash = line.find('#'); hash != std::string_view::npos)
            line = line.substr(0, hash);
        line = trim(line);
        if (line.empty())
            continue;
        if (line == "*") {
            p.any = true;
            continue;
        }
        const std::string entry = lower(line);
        constexpr std::string_view kWild = "://*";
        if (entry.size() > kWild.size() &&
            entry.compare(entry.size() - kWild.size(), kWild.size(), kWild) == 0)
            p.schemes.push_back(entry.substr(0, entry.size() - kWild.size()));
        else
            p.exact.push_back(entry);
    }
    return p;
}

ApiOriginPolicy api_origin_policy(bool file_present, std::string_view text) {
    return file_present ? parse_api_origins(text) : api_origin_policy_default();
}

bool api_origin_allowed(const ApiOriginPolicy& policy, bool has_origin, std::string_view origin) {
    if (!has_origin)
        return true;
    if (policy.any)
        return true;
    const std::string o = lower(trim(origin));
    if (std::find(policy.exact.begin(), policy.exact.end(), o) != policy.exact.end())
        return true;
    const size_t sep = o.find("://");
    if (sep == std::string::npos || sep == 0)
        return false; // "null" and anything that is not scheme://...
    const std::string scheme = o.substr(0, sep);
    return std::find(policy.schemes.begin(), policy.schemes.end(), scheme) != policy.schemes.end();
}

std::string describe_api_origin_policy(const ApiOriginPolicy& policy, bool file_present) {
    std::string out = file_present ? "api-origins.txt:" : "default:";
    if (policy.any)
        return out + " any origin";
    if (policy.exact.empty() && policy.schemes.empty())
        return out + " no browser origin";
    for (const std::string& s : policy.schemes)
        out += " " + s + "://*";
    for (const std::string& e : policy.exact)
        out += " " + e;
    return out;
}

} // namespace xllama
