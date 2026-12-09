// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include "xllama/inference_params.h" // kDefaultNPredict

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <variant>

namespace xllama {

// The chat response formats (#1169). "text" is the only one every backend
// satisfies; the JSON formats constrain a GGUF reply with a grammar derived
// from a JSON schema (response_format.h). /health lists them under
// "response_formats".
inline constexpr char kTextResponseFormat[] = "text";
inline constexpr char kJsonObjectResponseFormat[] = "json_object";
inline constexpr char kJsonSchemaResponseFormat[] = "json_schema";
// The schema a {"type":"json_object"} request is held to: any JSON object.
inline constexpr char kJsonObjectSchema[] = R"({"type":"object"})";

// A chat request's `response_format`, as the JSON parser saw it.
struct ApiResponseFormat {
    enum class Kind { Absent, Null, Object, Other };
    // A member of an object: absent (or null), an object, or another type.
    enum class Member { Absent, Object, Other };
    Kind kind = Kind::Absent;
    std::size_t members = 0;     // keys of the object
    bool type_is_string = false; // `type` present and a string
    std::string type;
    // json_schema only.
    Member json_schema = Member::Absent; // response_format.json_schema
    Member schema = Member::Absent;      // response_format.json_schema.schema
    std::string schema_text;             // the schema object, serialized
    bool name_not_string = false;        // json_schema.name present, not a string
    bool strict_not_bool = false;        // json_schema.strict present, not a boolean
};

// What a request's response_format asks for, or why it is refused (400).
struct ResponseFormatDecision {
    enum class Kind { Text, JsonObject, JsonSchema };
    Kind kind = Kind::Text;
    std::string schema; // JSON text the reply is held to (JSON kinds only)
    std::string error;  // non-empty: 400 with this message
    const char* code = "";
    const char* param = "";
    bool json() const {
        return kind != Kind::Text;
    }
};

// Absent, null or exactly {"type":"text"} is plain text. {"type":"json_object"}
// holds the reply to any JSON object; {"type":"json_schema","json_schema":
// {"schema":{…}}} to that schema, with `name` (a string) and `strict` (a
// boolean, which does not change enforcement) optional and other keys of
// json_schema ignored. Any other type, a non-object, or an extra top-level key
// next to the type (a constraint this server would silently drop) is refused.
inline ResponseFormatDecision decide_response_format(const ApiResponseFormat& f) {
    using Kind = ApiResponseFormat::Kind;
    using Member = ApiResponseFormat::Member;
    ResponseFormatDecision d;
    const auto refuse = [&d](std::string message, const char* code, const char* param) {
        d.kind = ResponseFormatDecision::Kind::Text;
        d.error = std::move(message);
        d.code = code;
        d.param = param;
        return d;
    };
    if (f.kind == Kind::Absent || f.kind == Kind::Null)
        return d;
    const char* unsupported = "unsupported_response_format";
    if (f.kind != Kind::Object || !f.type_is_string)
        return refuse("response_format must be an object whose type is 'text', 'json_object' or "
                      "'json_schema'",
                      unsupported, "response_format");
    if (f.type == kTextResponseFormat || f.type == kJsonObjectResponseFormat) {
        if (f.members != 1)
            return refuse("response_format type '" + f.type + "' takes no other member",
                          unsupported, "response_format");
        if (f.type == kJsonObjectResponseFormat) {
            d.kind = ResponseFormatDecision::Kind::JsonObject;
            d.schema = kJsonObjectSchema;
        }
        return d;
    }
    if (f.type != kJsonSchemaResponseFormat)
        return refuse("response_format type must be 'text', 'json_object' or 'json_schema'",
                      unsupported, "response_format");
    if (f.members != 2 || f.json_schema != Member::Object)
        return refuse("response_format type 'json_schema' needs a json_schema object and no "
                      "other member",
                      "invalid_value", "response_format.json_schema");
    if (f.schema != Member::Object)
        return refuse("response_format.json_schema.schema must be a JSON schema object",
                      "invalid_value", "response_format.json_schema.schema");
    if (f.name_not_string)
        return refuse("response_format.json_schema.name must be a string", "invalid_value",
                      "response_format.json_schema.name");
    if (f.strict_not_bool)
        return refuse("response_format.json_schema.strict must be a boolean", "invalid_value",
                      "response_format.json_schema.strict");
    d.kind = ResponseFormatDecision::Kind::JsonSchema;
    d.schema = f.schema_text;
    return d;
}

// Values of OpenAI generation fields. Absent and JSON null both map to nullptr.
// Strings, arrays and objects map to monostate so they cannot match a default.
using ApiGenerationValue = std::variant<std::nullptr_t, bool, double, std::monostate>;

// Reasoning budget fields (#680). /v1/chat/completions accepts the first two,
// llama-server's names (reasoning_control.h validates them); the proposed
// OpenAI-style max_reasoning_tokens has no settled meaning and stays refused
// there. The native Ollama routes have no budget option and refuse all three.
inline constexpr const char* kReasoningBudgetFields[] = {
    "reasoning_budget_tokens", "thinking_budget_tokens", "max_reasoning_tokens"};
inline constexpr const char* kUnsupportedReasoningBudgetField = "max_reasoning_tokens";

template <typename Lookup> const char* unsupported_openai_generation_field(Lookup lookup) {
    static constexpr struct {
        const char* key;
        ApiGenerationValue value;
    } defaults[] = {{"n", 1.0},
                    {"logprobs", false},
                    {"top_logprobs", 0.0},
                    {"presence_penalty", 0.0},
                    {"frequency_penalty", 0.0}};
    for (const auto& field : defaults) {
        const ApiGenerationValue value = lookup(field.key);
        if (!std::holds_alternative<std::nullptr_t>(value) && value != field.value)
            return field.key;
    }
    if (!std::holds_alternative<std::nullptr_t>(lookup(kUnsupportedReasoningBudgetField)))
        return kUnsupportedReasoningBudgetField;
    return nullptr;
}

// How a chat request names tools. The JSON parser fills this; the classifier
// stays free of WinRT and of llama.cpp so host tests can pin it.
enum class ApiToolChoice {
    Absent,
    None,
    Auto,
    Required,
    Named,
    Invalid,
};

// Presence of the OpenAI tool keys. Empty arrays are present and empty:
// `tools: []` is not a proposal.
struct ApiToolFields {
    bool has_tools = false;
    bool tools_empty = true;
    bool has_functions = false;
    bool functions_empty = true;
    ApiToolChoice choice = ApiToolChoice::Absent;
};

// What the chat handler should do. xllama still has no tool executor: a
// proposal is text in the HTTP response, and the client runs the tool.
enum class ApiToolDisposition {
    None,     // plain chat (no schema to offer, or tool_choice "none")
    Proposal, // `tools` to render and parse
    Legacy,   // `functions` translated into tools, then the same path
    Invalid,  // both keys, or a choice that names nothing
};

struct ApiToolClass {
    ApiToolDisposition disposition = ApiToolDisposition::None;
    // Static string when disposition is Invalid. Empty otherwise.
    const char* error = "";
};

// `tools` and `functions` together are invalid. `tool_choice: none` and an
// empty tool list fall through to plain chat. `required` or a named function
// with no schema is invalid.
inline ApiToolClass classify_api_tools(const ApiToolFields& fields) {
    ApiToolClass out;
    if (fields.has_tools && fields.has_functions) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "tools and functions cannot be combined";
        return out;
    }
    if (fields.choice == ApiToolChoice::Invalid) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "invalid tool_choice";
        return out;
    }
    if (fields.choice == ApiToolChoice::None)
        return out;

    const bool tools = fields.has_tools && !fields.tools_empty;
    const bool functions = fields.has_functions && !fields.functions_empty;
    const bool forcing =
        fields.choice == ApiToolChoice::Required || fields.choice == ApiToolChoice::Named;
    if (forcing && !tools && !functions) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "tool_choice requires a tool";
        return out;
    }
    if (functions) {
        out.disposition = ApiToolDisposition::Legacy;
        return out;
    }
    if (tools)
        out.disposition = ApiToolDisposition::Proposal;
    return out;
}

// A JSON response format is a full grammar over the whole reply; a tool
// proposal has its template's own grammar (ADR 0005). The two are never mixed.
inline constexpr char kResponseFormatToolsError[] =
    "response_format json_object/json_schema cannot be combined with tools";

// The 400 message for a request that asks for both, or "" when it does not.
// `tool_choice: none` and an empty tool list are plain chat (disposition
// None), so the JSON format applies there.
inline const char* response_format_tools_conflict(const ResponseFormatDecision& format,
                                                  ApiToolDisposition disposition) {
    const bool proposal =
        disposition == ApiToolDisposition::Proposal || disposition == ApiToolDisposition::Legacy;
    return format.json() && proposal ? kResponseFormatToolsError : "";
}

// max_tokens / max_completion_tokens as the JSON parser hands them over (a
// double), checked before any model load (F01). A whole number from 1 to
// n_ctx - 1: the reply plus at least one prompt token must fit the context.
// `error` is empty when `value` is usable.
struct ApiTokenLimit {
    int value = 0;
    std::string error;
};

inline ApiTokenLimit validate_max_tokens(const char* key, double v, int n_ctx) {
    ApiTokenLimit out;
    const std::string name(key);
    if (!std::isfinite(v) || v != std::floor(v))
        out.error = name + " must be a whole number";
    else if (v < 1)
        out.error = name + " must be at least 1";
    else if (v >= n_ctx)
        out.error =
            name + " must be less than the model context (n_ctx " + std::to_string(n_ctx) + ")";
    else
        out.value = static_cast<int>(v);
    return out;
}

// A sampling number from the JSON body, checked before any model load (F01):
// finite and inside [lo, hi], and whole when `whole`. Converting an
// out-of-range double to an integer is undefined behaviour, so the range check
// comes before any cast.
inline std::string validate_api_number(const char* key, double v, double lo, double hi,
                                       bool whole) {
    const std::string name(key);
    if (!std::isfinite(v) || (whole && v != std::floor(v)))
        return name + (whole ? " must be a whole number" : " must be a finite number");
    if (v < lo || v > hi) {
        auto text = [](double x) {
            std::string s = std::to_string(x);
            s.erase(s.find_last_not_of('0') + 1);
            if (!s.empty() && s.back() == '.')
                s.pop_back();
            return s;
        };
        return name + " must be between " + text(lo) + " and " + text(hi);
    }
    return std::string();
}

// The smallest context a request may load (options.num_ctx, chat and
// embeddings alike).
inline constexpr int kMinContextOverride = 32;

// options.num_ctx only reduces a load: a whole number from 32 to the
// catalogue context |configured| (catalogue_n_ctx), which it never raises.
// A different value is a different load (same_load), so the hub reloads.
inline std::string validate_context_override(double value, int configured) {
    return validate_api_number("options.num_ctx", value, kMinContextOverride, configured, true);
}

// The reply limit of a request that sets none: kDefaultNPredict
// (inference_params.h, shared with the GUI setting), or half the context when
// a reduced context is 1024 or less, so the reply reserve (prompt_budget.h)
// still leaves the prompt room.
inline int default_max_tokens(int n_ctx) {
    return n_ctx > 1024 ? kDefaultNPredict : std::max(1, n_ctx / 2);
}

} // namespace xllama
