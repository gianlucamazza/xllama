// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The LAN API's chat reply bodies: the OpenAI chat.completion and
// chat.completion.chunk objects, the native Ollama /api/chat and
// /api/generate objects, their usage and timing fields, and the OpenAI error
// object. uwp/api-server.cpp decides what a reply says and moves the bytes;
// the shapes live here so they are host-tested (docs/api-endpoint.md).
//
// WinRT-free, host-testable.
#pragma once

#include "xllama/inference_params.h"
#include "xllama/sse.h"
#include "xllama/tool_transcript.h"

#include <cstdint>
#include <ctime>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// The token counts of a chat reply's usage object, JSON and SSE alike.
struct ChatUsage {
    int prompt = 0;     // the prompt's length (n_prompt)
    int completion = 0; // generated tokens (n_eval)
    // The part of completion spent inside the reasoning (#585); 0 for a model
    // that does not reason.
    int reasoning = 0;
    // Prompt tokens the session did not prefill because its resident KV already
    // held them (#170a prefix reuse, #595): n_prompt - n_p_eval, within
    // [0, n_prompt]. An ORT session prefills the whole prompt, so it is 0 there.
    int cached = 0;
};

ChatUsage chat_usage(const InferenceResult& result, int reasoning_tokens);

// The assistant message of a reply, or one streamed delta of it. Each wire
// renders it under its own keys: OpenAI sends the reasoning as
// reasoning_content and tool arguments as a JSON string; native Ollama sends
// `thinking`, always a content string, and tool arguments as an object.
struct ChatReplyMessage {
    enum class Content { Absent, Null, Text };

    bool role = false; // "role": "assistant"
    Content content = Content::Absent;
    std::string text;      // the content when Text
    std::string reasoning; // omitted when empty
    // Native Ollama needs each arguments_json to be a JSON object
    // (tool_arguments_are_objects); the builders throw std::invalid_argument
    // otherwise, so check before the reply is committed.
    std::vector<ToolCall> tool_calls;
};

// True when every call's arguments_json parses as a JSON object, as the native
// Ollama wire requires.
bool tool_arguments_are_objects(const std::vector<ToolCall>& calls);

// What every OpenAI chat body of one reply shares.
struct ChatCompletionHead {
    std::string id; // "chatcmpl-xllama-<time>-<n>"
    std::time_t created = 0;
    std::string model;
};

// One chat.completion body; |message| is choices[0].message.
std::string openai_completion_json(const ChatCompletionHead& head, const ChatReplyMessage& message,
                                   std::string_view finish_reason, const ChatUsage& usage);

// One chat.completion.chunk. With |delta| a single choice carries it, and
// |finish_reason| (null when nullptr). Without it `choices` is empty: the
// separate usage chunk of stream_options.include_usage. |usage| is sent when
// given; otherwise `usage` is null when |usage_null| and absent when not.
std::string openai_chunk_json(const ChatCompletionHead& head, const ChatReplyMessage* delta,
                              const std::string* finish_reason, const ChatUsage* usage,
                              bool usage_null);

// {"error": {"message", "type": "xllama_error", "code"?, "param"?}}; a null or
// empty code or param is omitted.
std::string openai_error_json(const std::string& message, const char* code = nullptr,
                              const char* param = nullptr);

// The counts and durations a final native Ollama object reports.
struct OllamaFinal {
    std::int64_t total_ns = 0; // since the request started
    double load_ms = 0;        // the model load this request paid, if any
    const InferenceResult* result = nullptr;
};

// One native Ollama reply object. /api/chat carries `message` (role,
// content, thinking, tool_calls); /api/generate flattens it to `response` and
// `thinking`. A non-empty |done_reason| makes it the final object (done: true),
// and |final| adds its counts and durations in nanoseconds. |wire| must not be
// OpenAI.
std::string ollama_reply_json(ChatWire wire, const std::string& model, std::time_t created,
                              const ChatReplyMessage& message, std::string_view done_reason = {},
                              const OllamaFinal* final = nullptr);

// Ollama has no tool-call finish: a reply that proposes calls is "stop".
std::string_view ollama_done_reason(std::string_view finish_reason);

// RFC 3339 UTC, second precision: "2026-11-29T12:00:00Z".
std::string utc_timestamp(std::time_t time);

} // namespace xllama
