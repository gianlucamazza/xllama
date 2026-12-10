// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/api_auth.h"

#include "xllama/api_chat_wire.h"
#include "xllama/local_knob.h"
#include "xllama/path_utils.h"
#include "xllama/sse.h"

#include <filesystem>
#include <system_error>

namespace xllama {

namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r'))
        s.remove_suffix(1);
    return s;
}

// RFC 6750 b64token / RFC 7235 token68: 1*( ALPHA / DIGIT / "-" / "." / "_" /
// "~" / "+" / "/" ) *"=".
bool is_token68(std::string_view s) {
    std::size_t i = 0;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        const bool body = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                          (c >= '0' && c <= '9') || c == '-' || c == '.' || c == '_' || c == '~' ||
                          c == '+' || c == '/';
        if (!body)
            break;
    }
    if (i == 0)
        return false;
    for (; i < s.size(); ++i)
        if (s[i] != '=')
            return false;
    return true;
}

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z')
            x = static_cast<char>(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z')
            y = static_cast<char>(y - 'A' + 'a');
        if (x != y)
            return false;
    }
    return true;
}

// Every byte of the expected token is read whatever the input, so the time
// depends on the expected length only, not on where a guess first differs.
bool equals_constant_time(std::string_view expected, std::string_view given) {
    unsigned char diff = expected.size() == given.size() ? 0 : 1;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const unsigned char g =
            i < given.size() ? static_cast<unsigned char>(given[i]) : static_cast<unsigned char>(0);
        diff |= static_cast<unsigned char>(static_cast<unsigned char>(expected[i]) ^ g);
    }
    return diff == 0;
}

ApiTokenPolicy invalid(std::string why) {
    ApiTokenPolicy policy;
    policy.state = ApiTokenPolicy::State::Invalid;
    policy.error = std::move(why);
    return policy;
}

} // namespace

ApiTokenPolicy api_token_policy(bool file_present, std::string_view text) {
    if (!file_present)
        return {};
    std::string_view token;
    std::size_t tokens = 0;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        std::size_t eol = text.find('\n', pos);
        if (eol == std::string_view::npos)
            eol = text.size();
        const std::string_view line = trim(text.substr(pos, eol - pos));
        pos = eol + 1;
        if (line.empty() || line.front() == '#')
            continue;
        if (++tokens == 1)
            token = line;
    }
    if (tokens == 0)
        return invalid("no token in the file");
    if (tokens > 1)
        return invalid("more than one token line");
    if (!is_token68(token))
        return invalid("the token has a character outside A-Z a-z 0-9 - . _ ~ + / and trailing =");
    if (token.size() < kApiTokenMinLength)
        return invalid("the token is shorter than " + std::to_string(kApiTokenMinLength) +
                       " characters");
    ApiTokenPolicy policy;
    policy.state = ApiTokenPolicy::State::On;
    policy.token = std::string(token);
    return policy;
}

bool api_route_open(ApiRoute route) {
    switch (route) {
    case ApiRoute::Preflight:
    case ApiRoute::Health:
    case ApiRoute::Models:
    case ApiRoute::Tags:
    case ApiRoute::OllamaVersion:
        return true;
    default:
        return false;
    }
}

ApiAuthResult api_authorize(const ApiTokenPolicy& policy, ApiRoute route, bool has_authorization,
                            std::string_view authorization) {
    if (policy.state == ApiTokenPolicy::State::Off || api_route_open(route))
        return ApiAuthResult::Allowed;
    if (policy.state == ApiTokenPolicy::State::Invalid)
        return ApiAuthResult::PolicyInvalid;
    if (!has_authorization)
        return ApiAuthResult::Missing;
    const std::string_view value = trim(authorization);
    const std::size_t space = value.find(' ');
    if (space == std::string_view::npos || !iequals(value.substr(0, space), "bearer"))
        return ApiAuthResult::Missing;
    const std::string_view given = trim(value.substr(space + 1));
    return equals_constant_time(policy.token, given) ? ApiAuthResult::Allowed
                                                     : ApiAuthResult::Wrong;
}

std::string api_auth_refusal_json(ApiAuthResult result, std::string_view path) {
    std::string message;
    switch (result) {
    case ApiAuthResult::Allowed:
        return {};
    case ApiAuthResult::Missing:
        message = "this console requires an API token: send Authorization: Bearer <token>";
        break;
    case ApiAuthResult::Wrong:
        message = "invalid API token";
        break;
    case ApiAuthResult::PolicyInvalid:
        message = "the API token file on the console is invalid (LocalState\\api-token.txt); "
                  "every route but discovery is refused until it is fixed";
        break;
    }
    if (path.substr(0, 5) == "/api/")
        return ollama_error_json(message);
    return openai_error_json(message, "invalid_api_key");
}

std::string describe_api_token_policy(const ApiTokenPolicy& policy) {
    switch (policy.state) {
    case ApiTokenPolicy::State::Off:
        return "off (no api-token.txt)";
    case ApiTokenPolicy::State::On:
        return "on (" + std::to_string(policy.token.size()) + "-character token)";
    case ApiTokenPolicy::State::Invalid:
        break;
    }
    return "invalid, protected routes refused: " + policy.error;
}

std::string
format_generated_api_token(const std::array<std::uint8_t, kApiTokenRandomBytes>& random) {
    static constexpr char kCrockford[] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
    std::string out;
    std::uint32_t buffer = 0;
    int bits = 0;
    std::size_t written = 0;
    for (const std::uint8_t byte : random) {
        buffer = (buffer << 8) | byte;
        bits += 8;
        while (bits >= 5) {
            bits -= 5;
            if (written > 0 && written % kApiTokenGroupLength == 0)
                out += '-';
            out += kCrockford[(buffer >> bits) & 0x1F];
            ++written;
        }
    }
    return out; // 160 bits are exactly 32 characters: no partial group, no padding
}

std::string api_token_file_text(std::string_view token) {
    return "# made in Settings > LAN API; Show token displays it\n" + std::string(token) + "\n";
}

std::string api_token_settings_status(const ApiTokenPolicy& policy) {
    switch (policy.state) {
    case ApiTokenPolicy::State::Off:
        return "API token: off. Any device on your network can use the API.";
    case ApiTokenPolicy::State::On:
        return "API token: on. Clients send it as Authorization: Bearer <token>.";
    case ApiTokenPolicy::State::Invalid:
        break;
    }
    return "API token: the file is invalid (" + policy.error +
           "). Only discovery is served; make a new token or remove it.";
}

namespace {
std::filesystem::path token_path(const std::string& name) {
    return std::filesystem::u8path(resolve_local_path(name));
}
} // namespace

ApiTokenPolicy read_api_token_policy(const std::string& name) {
    const std::optional<std::string> text = read_local_file(name);
    if (text)
        return api_token_policy(true, *text);
    std::error_code ec;
    const bool exists = std::filesystem::exists(token_path(name), ec);
    if (!exists && !ec)
        return {};
    return invalid("the file could not be read");
}

bool write_api_token_file(std::string_view token, const std::string& name) {
    const std::string part = name + ".part";
    if (!write_local_text(part, api_token_file_text(token))) {
        std::error_code ignored;
        std::filesystem::remove(token_path(part), ignored);
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(token_path(part), token_path(name), ec); // replaces the old file
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(token_path(part), ignored);
        return false;
    }
    return true;
}

bool remove_api_token_file(const std::string& name) {
    std::error_code ec;
    std::filesystem::remove(token_path(name), ec);
    return !std::filesystem::exists(token_path(name), ec) && !ec;
}

} // namespace xllama
