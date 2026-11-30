// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/api_chat_wire.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace xllama {

namespace {

// Insertion order is the documented field order (docs/api-endpoint.md).
using json = nlohmann::ordered_json;

// Model text can hold bytes that are not UTF-8 (a token piece split inside a
// character is buffered by the stream, but a model can still emit garbage):
// they become U+FFFD instead of failing the whole reply.
std::string dump(const json& value) {
    return value.dump(-1, ' ', false, json::error_handler_t::replace);
}

json usage_object(const ChatUsage& u) {
    json usage;
    usage["prompt_tokens"] = u.prompt;
    usage["completion_tokens"] = u.completion;
    usage["total_tokens"] = u.prompt + u.completion;
    // Both details objects are always sent, with zeros when nothing applies,
    // as OpenAI does.
    usage["prompt_tokens_details"] = {{"cached_tokens", u.cached}};
    usage["completion_tokens_details"] = {{"reasoning_tokens", u.reasoning}};
    return usage;
}

json parse_arguments(const std::string& arguments_json) {
    json arguments = json::parse(arguments_json, nullptr, /*allow_exceptions=*/false);
    if (!arguments.is_object())
        throw std::invalid_argument("tool arguments are not a JSON object");
    return arguments;
}

// OpenAI: content (string or null), reasoning_content, tool_calls whose
// arguments are a string; a streamed call also carries its index.
json openai_message(const ChatReplyMessage& m, bool stream) {
    json out = json::object();
    if (m.role)
        out["role"] = "assistant";
    if (m.content == ChatReplyMessage::Content::Text)
        out["content"] = m.text;
    else if (m.content == ChatReplyMessage::Content::Null)
        out["content"] = nullptr;
    if (!m.reasoning.empty())
        out["reasoning_content"] = m.reasoning;
    if (!m.tool_calls.empty()) {
        json calls = json::array();
        for (const ToolCall& call : m.tool_calls) {
            json tool_call;
            if (stream)
                tool_call["index"] = calls.size();
            tool_call["id"] = call.id;
            tool_call["type"] = "function";
            tool_call["function"] = {{"name", call.name}, {"arguments", call.arguments_json}};
            calls.push_back(std::move(tool_call));
        }
        out["tool_calls"] = std::move(calls);
    }
    return out;
}

// Native Ollama: content is always a string (empty beside tool calls), the
// reasoning is `thinking`, and a call's arguments are an object.
json ollama_message(const ChatReplyMessage& m) {
    json out;
    out["role"] = "assistant";
    out["content"] = m.content == ChatReplyMessage::Content::Text ? m.text : std::string();
    if (!m.reasoning.empty())
        out["thinking"] = m.reasoning;
    if (!m.tool_calls.empty()) {
        json calls = json::array();
        for (const ToolCall& call : m.tool_calls) {
            json function;
            function["name"] = call.name;
            function["index"] = calls.size();
            function["arguments"] = parse_arguments(call.arguments_json);
            calls.push_back({{"type", "function"}, {"function", std::move(function)}});
        }
        out["tool_calls"] = std::move(calls);
    }
    return out;
}

json completion_head(const ChatCompletionHead& head, const char* object) {
    json out;
    out["id"] = head.id;
    out["object"] = object;
    out["created"] = static_cast<std::int64_t>(head.created);
    out["model"] = head.model;
    return out;
}

std::int64_t ms_to_ns(double ms) {
    return static_cast<std::int64_t>(std::llround(ms * 1e6));
}

} // namespace

ChatUsage chat_usage(const InferenceResult& result, int reasoning_tokens) {
    ChatUsage u;
    u.prompt = result.n_prompt;
    u.completion = result.n_eval;
    u.reasoning = reasoning_tokens;
    u.cached = std::clamp(result.n_prompt - result.n_p_eval, 0, std::max(result.n_prompt, 0));
    return u;
}

bool tool_arguments_are_objects(const std::vector<ToolCall>& calls) {
    for (const ToolCall& call : calls)
        if (!json::parse(call.arguments_json, nullptr, /*allow_exceptions=*/false).is_object())
            return false;
    return true;
}

std::string openai_completion_json(const ChatCompletionHead& head, const ChatReplyMessage& message,
                                   std::string_view finish_reason, const ChatUsage& usage) {
    json choice;
    choice["index"] = 0;
    choice["message"] = openai_message(message, /*stream=*/false);
    // openai-python / LangChain deserialize into Pydantic models and choke when
    // logprobs is absent; it is sent explicitly as null.
    choice["logprobs"] = nullptr;
    choice["finish_reason"] = std::string(finish_reason);
    json out = completion_head(head, "chat.completion");
    out["choices"] = json::array({std::move(choice)});
    out["usage"] = usage_object(usage);
    return dump(out);
}

std::string openai_chunk_json(const ChatCompletionHead& head, const ChatReplyMessage* delta,
                              const std::string* finish_reason, const ChatUsage* usage,
                              bool usage_null) {
    json out = completion_head(head, "chat.completion.chunk");
    json choices = json::array();
    if (delta) {
        json choice;
        choice["index"] = 0;
        choice["delta"] = openai_message(*delta, /*stream=*/true);
        choice["logprobs"] = nullptr;
        choice["finish_reason"] = finish_reason ? json(*finish_reason) : json(nullptr);
        choices.push_back(std::move(choice));
    }
    out["choices"] = std::move(choices);
    if (usage)
        out["usage"] = usage_object(*usage);
    else if (usage_null)
        out["usage"] = nullptr;
    return dump(out);
}

std::string openai_error_json(const std::string& message, const char* code, const char* param) {
    json error;
    error["message"] = message;
    error["type"] = "xllama_error";
    if (code && *code)
        error["code"] = code;
    if (param && *param)
        error["param"] = param;
    json out;
    out["error"] = std::move(error);
    return dump(out);
}

std::string ollama_reply_json(ChatWire wire, const std::string& model, std::time_t created,
                              const ChatReplyMessage& message, std::string_view done_reason,
                              const OllamaFinal* final) {
    if (wire == ChatWire::OpenAI)
        throw std::invalid_argument("ollama_reply_json: not a native wire");
    json out;
    out["model"] = model;
    out["created_at"] = utc_timestamp(created);
    if (wire == ChatWire::OllamaChat) {
        out["message"] = ollama_message(message);
    } else {
        out["response"] =
            message.content == ChatReplyMessage::Content::Text ? message.text : std::string();
        if (!message.reasoning.empty())
            out["thinking"] = message.reasoning;
    }
    out["done"] = !done_reason.empty();
    if (!done_reason.empty())
        out["done_reason"] = std::string(done_reason);
    if (final) {
        out["total_duration"] = final->total_ns;
        out["load_duration"] = ms_to_ns(final->load_ms);
        if (final->result) {
            out["prompt_eval_count"] = final->result->n_prompt;
            out["prompt_eval_duration"] = ms_to_ns(final->result->t_p_eval_ms);
            out["eval_count"] = final->result->n_eval;
            out["eval_duration"] = ms_to_ns(final->result->t_eval_ms);
        }
    }
    return dump(out);
}

std::string_view ollama_done_reason(std::string_view finish_reason) {
    return finish_reason == "length" ? "length" : "stop";
}

std::string utc_timestamp(std::time_t time) {
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &time) != 0)
        return {};
#else
    if (gmtime_r(&time, &utc) == nullptr)
        return {};
#endif
    char text[32]{};
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return text;
}

} // namespace xllama
