// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The generation fields that the LAN chat, tool-proposal and embedding routes
// read from a request body: model, reply limit (max_completion_tokens /
// max_tokens), options.num_ctx, the sampling numbers, stop, stream,
// stream_options, response_format and the OpenAI fields this server refuses. Parsed once with
// the core JSON parser, so the rules are host-tested instead of living in
// WinRT JsonObject accessors in uwp/api-server.cpp.
//
// A field set to null counts as absent. A field of the wrong JSON type is the
// client's error: type_error() names it before compute admission, where the
// WinRT accessors used to throw later as a generic "malformed request body".
//
// WinRT-free, host-testable.
#pragma once

#include "xllama/api_policy.h"
#include "xllama/api_sampling.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// What stream_options does to a streamed OpenAI reply: Legacy (absent or null:
// the usage rides on the finish chunk), Omit (include_usage false) or Separate
// (include_usage true: usage null on every chunk, then a usage-only chunk).
enum class ApiStreamUsage { Legacy, Omit, Separate };

class ApiRequestFields {
  public:
    // Parses |body|. ok() is false when it is not a JSON object; every reader
    // then reports the field as absent.
    static ApiRequestFields parse(std::string_view body);

    bool ok() const {
        return m_doc != nullptr;
    }

    // The first generation field with the wrong JSON type, as a client error
    // message ("max_tokens must be a number"). Empty when every field present
    // has a usable type. Checked fields: model, max_completion_tokens,
    // max_tokens, the sampling numbers (api_sampling.h) and their alias,
    // options (object) and options.num_ctx, stop (string or array of strings).
    std::string type_error() const;

    // The "model" string; empty when absent, null or not a string.
    std::string model() const;

    // The reply limit: max_completion_tokens, else max_tokens, validated
    // against |n_ctx| (validate_max_tokens). Absent = default_max_tokens.
    // A native Ollama request carried it as options.num_predict
    // (api_ollama.h), so its errors name that field when |native|.
    ApiTokenLimit max_tokens(int n_ctx, bool native = false) const;

    // options.num_ctx, which may only reduce |configured|
    // (validate_context_override). Sets |value| when present and valid;
    // returns the client error otherwise. Other option keys are not read.
    std::string context_override(int configured, std::optional<int>& value) const;

    // Top-level number fields, for the sampling table (api_sampling.h). A key
    // that is absent, null or not a number reads as nullopt. The lookup
    // shares this object's parsed body, so it may outlive the object.
    ApiNumberLookup numbers() const;

    // Client stop sequences: a string, or the strings of an array, appended
    // to |stops|. Other element types are skipped.
    void append_stops(std::vector<std::string>& stops) const;

    // "stream": absent or null is false. nullopt when it has another type,
    // which the route refuses ("'stream' must be boolean").
    std::optional<bool> stream() const;

    // response_format, decided by decide_response_format (api_policy.h):
    // text, a JSON object, a JSON schema, or the 400 that refuses it.
    ResponseFormatDecision response_format() const;

    // The first OpenAI generation field set to a value this server cannot
    // honour (unsupported_openai_generation_field), or nullptr.
    const char* unsupported_generation_field() const;

    // stream_options for a reply that streams when |stream|. Absent or null is
    // Legacy. nullopt when it is set on a non-streamed request, is not an
    // object, or has an include_usage that is not a boolean. Other keys (the
    // SDKs' include_obfuscation, future ones) are ignored, as
    // OpenAI-compatible servers do.
    std::optional<ApiStreamUsage> stream_usage(bool stream) const;

  private:
    struct Doc;
    std::shared_ptr<const Doc> m_doc;
};

} // namespace xllama
