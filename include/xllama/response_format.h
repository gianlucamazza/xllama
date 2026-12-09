// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Structured output on the LAN chat routes (#1169): what a JSON response
// format (api_policy.h, decide_response_format) needs before generation.
//
// - The grammar: llama.cpp's json_schema_to_grammar, used as it is (no local
//   GBNF), converted once per request before compute admission. The reply is
//   held to that grammar from its first token (a full grammar, not lazy);
//   the schema is not put into the prompt. Keywords the converter does not
//   support are not enforced.
// - Reasoning: a reasoning block would be outside the grammar, so a JSON
//   request needs reasoning off.
// - Backends: only the llama.cpp sampler takes a grammar; an ONNX model is
//   refused before it loads.
//
// WinRT-free, host-testable.
#pragma once

#include "xllama/reasoning_control.h"

#include <string>

namespace xllama {

inline constexpr char kInvalidJsonSchemaCode[] = "invalid_json_schema";
inline constexpr char kResponseFormatUnsupportedForModelCode[] =
    "response_format_unsupported_for_model";

// A JSON schema's grammar, or why the converter refused it.
struct ResponseFormatGrammar {
    std::string gbnf;  // non-empty on success
    std::string error; // the converter's message (no stack, no paths)
};

// The GBNF grammar for |schema_json| (a JSON object, serialized). An exception
// from the converter, or an empty grammar, is an error rather than an
// unconstrained reply. Without llama.cpp in the build, always an error.
ResponseFormatGrammar response_format_grammar(const std::string& schema_json);

// Applies a JSON response format to |decision| (decide_reasoning's result for
// |model_id|). A request that turns reasoning on, or sets a reasoning budget,
// is refused ("structured output needs reasoning off"). Otherwise a model
// whose reasoning a request can switch off has it switched off for this
// request; a model that always reasons is refused. Returns the 400 message,
// or "" when the request may go on (|decision| updated).
std::string structured_output_reasoning(const std::string& model_id, const ReasoningFields& fields,
                                        ReasoningDecision& decision);

// The 400 message for a JSON response format on a backend without a grammar
// sampler (ORT GenAI).
std::string response_format_backend_error(const std::string& model_id);

} // namespace xllama
