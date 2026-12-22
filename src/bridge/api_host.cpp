// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/api_host.h"

#include <algorithm>

namespace xllama {
namespace {

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

bool is_hex(char c) {
    return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

std::string_view trim(std::string_view s) {
    const auto space = [](char c) { return c == ' ' || c == '\t' || c == '\r'; };
    while (!s.empty() && space(s.front()))
        s.remove_prefix(1);
    while (!s.empty() && space(s.back()))
        s.remove_suffix(1);
    return s;
}

// RFC 3986 port is *DIGIT, so an empty one is valid.
bool valid_port(std::string_view s) {
    unsigned value = 0;
    for (const char c : s) {
        if (!is_digit(c))
            return false;
        value = value * 10 + static_cast<unsigned>(c - '0');
        if (value > 65535)
            return false;
    }
    return true;
}

// Four decimal octets without leading zeros (RFC 3986 dec-octet).
bool valid_ipv4(std::string_view s) {
    for (int octet = 0; octet < 4; ++octet) {
        const std::size_t dot = s.find('.');
        if ((octet < 3) == (dot == std::string_view::npos))
            return false;
        const std::string_view part = s.substr(0, dot);
        if (part.empty() || part.size() > 3 || (part.size() > 1 && part.front() == '0'))
            return false;
        int value = 0;
        for (const char c : part) {
            if (!is_digit(c))
                return false;
            value = value * 10 + (c - '0');
        }
        if (value > 255)
            return false;
        if (octet < 3)
            s.remove_prefix(dot + 1);
    }
    return true;
}

// The number of 16-bit groups in a colon-separated run, or -1. The last group
// may be an IPv4 address (two groups) when `ipv4_tail`.
int ipv6_groups(std::string_view s, bool ipv4_tail) {
    if (s.empty())
        return 0;
    int groups = 0;
    while (true) {
        const std::size_t colon = s.find(':');
        const std::string_view part = s.substr(0, colon);
        if (colon == std::string_view::npos && ipv4_tail &&
            part.find('.') != std::string_view::npos)
            return valid_ipv4(part) ? groups + 2 : -1;
        if (part.empty() || part.size() > 4 || !std::all_of(part.begin(), part.end(), is_hex))
            return -1;
        ++groups;
        if (colon == std::string_view::npos)
            return groups;
        s.remove_prefix(colon + 1);
    }
}

// An IPv6 address without brackets. A zone identifier is refused: it means
// nothing to another host.
bool valid_ipv6(std::string_view s) {
    const std::size_t gap = s.find("::");
    if (gap == std::string_view::npos)
        return ipv6_groups(s, true) == 8;
    const int before = ipv6_groups(s.substr(0, gap), false);
    const int after = ipv6_groups(s.substr(gap + 2), true); // a second "::" is an empty group
    return before >= 0 && after >= 0 && before + after <= 7;
}

// A last label browsers read as a number (WHATWG URL, "ends in a number"): the
// host is then an IPv4 address or nothing, never a DNS name.
bool numeric_label(std::string_view label) {
    if (std::all_of(label.begin(), label.end(), is_digit))
        return true;
    return label.size() >= 2 && label[0] == '0' && label[1] == 'x' &&
           std::all_of(label.begin() + 2, label.end(), is_hex);
}

// The DNS name in lower case without its trailing dot, or empty when `s` is not
// one. Underscore is accepted because Windows host names may have it.
std::string normalize_name(std::string_view s) {
    if (!s.empty() && s.back() == '.')
        s.remove_suffix(1);
    if (s.empty() || s.size() > 253)
        return {};
    std::string name(s);
    std::size_t start = 0;
    for (std::size_t i = 0; i <= name.size(); ++i) {
        if (i == name.size() || name[i] == '.') {
            const std::size_t length = i - start;
            if (length == 0 || length > 63 || name[start] == '-' || name[i - 1] == '-')
                return {};
            if (i == name.size() && numeric_label(std::string_view(name).substr(start)))
                return {};
            start = i + 1;
            continue;
        }
        char& c = name[i];
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
        if (!((c >= 'a' && c <= 'z') || is_digit(c) || c == '-' || c == '_'))
            return {};
    }
    return name;
}

ApiHostVerdict malformed() {
    return {400, "invalid Host header", "malformed value"};
}

} // namespace

ApiHostPolicy parse_api_hosts(std::string_view text) {
    ApiHostPolicy policy;
    while (!text.empty()) {
        const std::size_t eol = text.find('\n');
        std::string_view line = text.substr(0, eol);
        text = eol == std::string_view::npos ? std::string_view{} : text.substr(eol + 1);
        line = trim(line.substr(0, line.find('#')));
        if (line.empty())
            continue;
        std::string name = normalize_name(line);
        if (name.empty())
            ++policy.ignored;
        else
            policy.names.push_back(std::move(name));
    }
    return policy;
}

ApiHostVerdict check_api_host(const ApiHostPolicy& policy, bool has_host, std::string_view host) {
    if (!has_host)
        return {};
    if (!host.empty() && host.front() == '[') {
        const std::size_t close = host.find(']');
        if (close == std::string_view::npos || !valid_ipv6(host.substr(1, close - 1)))
            return malformed();
        const std::string_view rest = host.substr(close + 1);
        if (!rest.empty() && (rest.front() != ':' || !valid_port(rest.substr(1))))
            return malformed();
        return {};
    }
    const std::size_t colon = host.find(':');
    if (colon != std::string_view::npos && !valid_port(host.substr(colon + 1)))
        return malformed();
    host = host.substr(0, colon);
    if (valid_ipv4(host))
        return {};
    const std::string name = normalize_name(host);
    if (name.empty())
        return malformed();
    constexpr std::string_view kLocal = ".local";
    if (name.find('.') == std::string::npos || // localhost and other single labels
        (name.size() > kLocal.size() &&
         name.compare(name.size() - kLocal.size(), kLocal.size(), kLocal) == 0) ||
        std::find(policy.names.begin(), policy.names.end(), name) != policy.names.end())
        return {};
    return {403, "host not allowed: " + name + " (add it to LocalState\\api-hosts.txt)", name};
}

std::string describe_api_host_policy(const ApiHostPolicy& policy) {
    std::string out = "IP addresses, single-label and .local names";
    for (const std::string& name : policy.names)
        out += ", " + name;
    if (policy.ignored > 0)
        out += " (api-hosts.txt: " + std::to_string(policy.ignored) + " invalid line" +
               (policy.ignored == 1 ? "" : "s") + " ignored)";
    return out;
}

} // namespace xllama
