// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// An optional shared token for the LAN API (#968). The API is opt-in and has
// no account system; once LocalState\api-token.txt holds a token, every route
// except discovery needs `Authorization: Bearer <token>` (RFC 6750), the header
// OpenAI-compatible clients already send for an API key. Without the file the
// API behaves as before. A file that holds no valid token refuses every
// protected route (fail closed) rather than falling back to no token.
//
// The token travels in the clear: a UWP listener cannot serve TLS
// (StreamSocket.UpgradeToSslAsync is client-only), so it keeps other LAN hosts
// and pages from using the console, not an observer on the same network.
// WinRT-free; uwp/api-server.cpp applies it.
#pragma once

#include "xllama/api_route.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace xllama {

// LocalState file with the token, read when the listener starts (as
// api-origins.txt is): a new token takes effect when the API restarts.
inline constexpr std::string_view kApiTokenFile = "api-token.txt";

// The shortest token accepted: 16 characters. Generate a longer random one
// (docs/api-endpoint.md suggests 32 bytes as hex); the floor only refuses a
// token short enough to guess.
inline constexpr std::size_t kApiTokenMinLength = 16;

struct ApiTokenPolicy {
    enum class State {
        Off,     // no file: no token, as before #968
        On,      // a valid token
        Invalid, // a file without exactly one valid token: protected routes refused
    };
    State state = State::Off;
    std::string token; // set when On
    std::string error; // why the file is invalid, for the log; never contains the file's text
};

// The policy for a listener start. The file's text: one token on a line, '#'
// starts a comment line, blank lines are ignored, surrounding spaces and CR are
// trimmed. The token is RFC 6750 token68 (letters, digits, - . _ ~ + / and
// trailing =) of at least kApiTokenMinLength characters. A present file with
// no token, more than one, or an invalid one is Invalid.
ApiTokenPolicy api_token_policy(bool file_present, std::string_view text);

// Discovery stays open so a client can find the console and learn that a token
// is required: GET /health (and /), /v1/models, /api/tags, /api/version, and
// the CORS preflight. Every other route, unknown paths included, is protected,
// so a route added later is protected without a change here.
bool api_route_open(ApiRoute route);

enum class ApiAuthResult {
    Allowed,
    Missing,      // no Authorization header, or not a Bearer credential
    Wrong,        // a Bearer token that is not the one set
    PolicyInvalid // the token file is invalid: nothing protected is served
};

// The decision for one request. `authorization` is the header's value as
// sent; the scheme is case-insensitive and the token compared in constant time
// for a given token length.
ApiAuthResult api_authorize(const ApiTokenPolicy& policy, ApiRoute route, bool has_authorization,
                            std::string_view authorization);

// The 401 body for a refusal, in the route family's error shape: Ollama's
// {"error":"…"} under /api/, OpenAI's {"error":{…,"code":"invalid_api_key"}}
// elsewhere. The text never repeats the token.
std::string api_auth_refusal_json(ApiAuthResult result, std::string_view path);

// One log line describing the policy in force, for xllama.log: the token's
// length, never the token.
std::string describe_api_token_policy(const ApiTokenPolicy& policy);

// A token made in Settings (#1195). The random bytes come from the platform
// CSPRNG (the UWP app uses CryptographicBuffer); this part only spells them.
// 20 bytes are 160 bits, written as 32 Crockford base32 characters (digits and
// capitals without I, L, O, U, so none is mistaken for another across a room)
// in 8 groups of 4 joined by '-': `7K3Q-M0XA-…`. The hyphens are part of the
// token, so what the screen shows is exactly what a client sends.
inline constexpr std::size_t kApiTokenRandomBytes = 20;
inline constexpr std::size_t kApiTokenGroupLength = 4;
std::string
format_generated_api_token(const std::array<std::uint8_t, kApiTokenRandomBytes>& random);

// The api-token.txt body for a generated token: a comment line saying where it
// came from, then the token. api_token_policy reads it back as that token.
std::string api_token_file_text(std::string_view token);

// The token file in LocalState, for the listener and Settings. |name| is
// resolved as resolve_local_path does (tests pass an absolute path).
//
// read_api_token_policy: the policy for the file now. A file that exists but
// cannot be read is Invalid, not Off, so a read failure never opens the API.
// write_api_token_file: writes api_token_file_text(token) beside the file and
// renames it over, so a failed write leaves the previous token in place.
// remove_api_token_file: true when no file is left.
ApiTokenPolicy read_api_token_policy(const std::string& name = std::string(kApiTokenFile));
bool write_api_token_file(std::string_view token,
                          const std::string& name = std::string(kApiTokenFile));
bool remove_api_token_file(const std::string& name = std::string(kApiTokenFile));

// The Settings line for the policy read from the file: whether a client needs
// the token, without the token itself.
std::string api_token_settings_status(const ApiTokenPolicy& policy);

} // namespace xllama
