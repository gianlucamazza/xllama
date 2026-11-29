// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// api_chat_wire.h: the LAN API's chat reply bodies on both wires.

#include "xllama/api_chat_wire.h"

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <string>

using xllama::ChatReplyMessage;
using xllama::ChatUsage;
using xllama::ChatWire;
using json = nlohmann::json;

namespace {

const xllama::ChatCompletionHead kHead{"chatcmpl-xllama-1-1", 1764417600, "smollm2"};

ChatReplyMessage text_message(std::string text, bool role = true) {
    ChatReplyMessage m;
    m.role = role;
    m.content = ChatReplyMessage::Content::Text;
    m.text = std::move(text);
    return m;
}

xllama::ToolCall call(std::string id, std::string name, std::string arguments) {
    return {std::move(id), std::move(name), std::move(arguments)};
}

} // namespace

TEST_CASE("chat wire: usage counts the cached prefix within the prompt") {
    xllama::InferenceResult r;
    r.n_prompt = 100;
    r.n_p_eval = 30;
    r.n_eval = 12;
    ChatUsage u = xllama::chat_usage(r, 4);
    CHECK(u.prompt == 100);
    CHECK(u.completion == 12);
    CHECK(u.reasoning == 4);
    CHECK(u.cached == 70);
    r.n_p_eval = 130; // more prefilled than the prompt holds
    CHECK(xllama::chat_usage(r, 0).cached == 0);
    r.n_p_eval = -5;
    CHECK(xllama::chat_usage(r, 0).cached == 100);
}

TEST_CASE("chat wire: OpenAI chat.completion") {
    ChatReplyMessage m = text_message("Ciao");
    m.reasoning = "thought";
    const std::string body =
        xllama::openai_completion_json(kHead, m, "stop", ChatUsage{10, 5, 2, 3});
    // Field order is the documented one.
    CHECK(body.rfind(R"({"id":"chatcmpl-xllama-1-1","object":"chat.completion",)"
                     R"("created":1764417600,"model":"smollm2","choices":[)",
                     0) == 0);
    const json j = json::parse(body);
    const json& choice = j["choices"][0];
    CHECK(choice["index"] == 0);
    CHECK(choice["message"] ==
          json{{"role", "assistant"}, {"content", "Ciao"}, {"reasoning_content", "thought"}});
    CHECK(choice.contains("logprobs"));
    CHECK(choice["logprobs"].is_null());
    CHECK(choice["finish_reason"] == "stop");
    CHECK(j["usage"] == json::parse(R"({"prompt_tokens":10,"completion_tokens":5,
        "total_tokens":15,"prompt_tokens_details":{"cached_tokens":3},
        "completion_tokens_details":{"reasoning_tokens":2}})"));
}

TEST_CASE("chat wire: OpenAI tool calls") {
    ChatReplyMessage m;
    m.role = true;
    m.content = ChatReplyMessage::Content::Null;
    m.tool_calls = {call("call_1", "get_weather", R"({"city":"Roma"})")};
    const json reply =
        json::parse(xllama::openai_completion_json(kHead, m, "tool_calls", ChatUsage{}));
    const json& message = reply["choices"][0]["message"];
    CHECK(message["content"].is_null());
    CHECK(message["tool_calls"] == json::parse(R"([{"id":"call_1","type":"function",
        "function":{"name":"get_weather","arguments":"{\"city\":\"Roma\"}"}}])"));

    // A streamed delta leaves content out and numbers the calls.
    m.role = false;
    m.content = ChatReplyMessage::Content::Absent;
    m.tool_calls.push_back(call("call_2", "noop", "{}"));
    const json chunk =
        json::parse(xllama::openai_chunk_json(kHead, &m, nullptr, nullptr, /*usage_null=*/false));
    const json& delta = chunk["choices"][0]["delta"];
    CHECK_FALSE(delta.contains("content"));
    CHECK_FALSE(delta.contains("role"));
    REQUIRE(delta["tool_calls"].size() == 2);
    CHECK(delta["tool_calls"][0]["index"] == 0);
    CHECK(delta["tool_calls"][1]["index"] == 1);
    CHECK(delta["tool_calls"][1]["id"] == "call_2");
}

TEST_CASE("chat wire: OpenAI chunks and usage modes") {
    const ChatReplyMessage piece = text_message("He", /*role=*/false);
    const json delta =
        json::parse(xllama::openai_chunk_json(kHead, &piece, nullptr, nullptr, false));
    CHECK(delta["object"] == "chat.completion.chunk");
    CHECK(delta["created"] == 1764417600);
    CHECK(delta["choices"][0]["delta"] == json{{"content", "He"}});
    CHECK(delta["choices"][0]["finish_reason"].is_null());
    CHECK_FALSE(delta.contains("usage"));

    // include_usage: true. Every chunk says usage: null, then one chunk with no
    // choices carries it.
    const json with_null =
        json::parse(xllama::openai_chunk_json(kHead, &piece, nullptr, nullptr, true));
    CHECK(with_null["usage"].is_null());
    const ChatUsage usage{7, 3, 0, 0};
    const json summary =
        json::parse(xllama::openai_chunk_json(kHead, nullptr, nullptr, &usage, true));
    CHECK(summary["choices"] == json::array());
    CHECK(summary["usage"]["total_tokens"] == 10);

    // The legacy finish chunk carries the usage beside the finish reason.
    const ChatReplyMessage empty;
    const std::string reason = "length";
    const json finish =
        json::parse(xllama::openai_chunk_json(kHead, &empty, &reason, &usage, false));
    CHECK(finish["choices"][0]["delta"] == json::object());
    CHECK(finish["choices"][0]["finish_reason"] == "length");
    CHECK(finish["usage"]["prompt_tokens"] == 7);
}

TEST_CASE("chat wire: native Ollama objects") {
    ChatReplyMessage m = text_message("Ciao");
    m.reasoning = "thought";
    const json partial =
        json::parse(xllama::ollama_reply_json(ChatWire::OllamaChat, "smollm2", 0, m));
    CHECK(partial["model"] == "smollm2");
    CHECK(partial["created_at"] == "1970-01-01T00:00:00Z");
    CHECK(partial["message"] ==
          json{{"role", "assistant"}, {"content", "Ciao"}, {"thinking", "thought"}});
    CHECK(partial["done"] == false);
    CHECK_FALSE(partial.contains("done_reason"));

    // An empty message still has a string content; a load reply is final.
    const json load = json::parse(
        xllama::ollama_reply_json(ChatWire::OllamaChat, "m", 0, ChatReplyMessage{}, "load"));
    CHECK(load["message"]["content"] == "");
    CHECK(load["done"] == true);
    CHECK(load["done_reason"] == "load");
    CHECK_FALSE(load.contains("eval_count"));

    // /api/generate flattens the message.
    const json generate =
        json::parse(xllama::ollama_reply_json(ChatWire::OllamaGenerate, "m", 0, m));
    CHECK(generate["response"] == "Ciao");
    CHECK(generate["thinking"] == "thought");
    CHECK_FALSE(generate.contains("message"));

    CHECK_THROWS_AS(xllama::ollama_reply_json(ChatWire::OpenAI, "m", 0, m), std::invalid_argument);
}

TEST_CASE("chat wire: the final native object reports nanoseconds") {
    xllama::InferenceResult r;
    r.n_prompt = 12;
    r.n_eval = 4;
    r.t_p_eval_ms = 1.5;
    r.t_eval_ms = 20.25;
    const xllama::OllamaFinal final{123456789, 2.0, &r};
    const json done = json::parse(xllama::ollama_reply_json(ChatWire::OllamaChat, "m", 0,
                                                            ChatReplyMessage{}, "stop", &final));
    CHECK(done["done_reason"] == "stop");
    CHECK(done["total_duration"] == 123456789);
    CHECK(done["load_duration"] == 2000000);
    CHECK(done["prompt_eval_count"] == 12);
    CHECK(done["prompt_eval_duration"] == 1500000);
    CHECK(done["eval_count"] == 4);
    CHECK(done["eval_duration"] == 20250000);
    CHECK(done["eval_duration"].is_number_integer());
}

TEST_CASE("chat wire: native tool calls need object arguments") {
    ChatReplyMessage m;
    m.tool_calls = {call("call_1", "get_weather", R"({"city":"Roma"})")};
    CHECK(xllama::tool_arguments_are_objects(m.tool_calls));
    const json reply =
        json::parse(xllama::ollama_reply_json(ChatWire::OllamaChat, "m", 0, m, "stop"));
    CHECK(reply["message"]["content"] == "");
    CHECK(reply["message"]["tool_calls"] == json::parse(R"([{"type":"function",
        "function":{"name":"get_weather","index":0,"arguments":{"city":"Roma"}}}])"));

    for (const char* bad : {"[1]", "\"x\"", "not json", ""}) {
        CAPTURE(bad);
        m.tool_calls = {call("call_1", "f", bad)};
        CHECK_FALSE(xllama::tool_arguments_are_objects(m.tool_calls));
        CHECK_THROWS_AS(xllama::ollama_reply_json(ChatWire::OllamaChat, "m", 0, m),
                        std::invalid_argument);
    }
    CHECK(xllama::tool_arguments_are_objects({}));
}

TEST_CASE("chat wire: error objects and finish reasons") {
    CHECK(xllama::openai_error_json("busy") ==
          R"({"error":{"message":"busy","type":"xllama_error"}})");
    CHECK(xllama::openai_error_json("bad", "invalid_value", "options.num_ctx") ==
          R"({"error":{"message":"bad","type":"xllama_error","code":"invalid_value",)"
          R"("param":"options.num_ctx"}})");
    CHECK(xllama::openai_error_json("bad", "", nullptr) ==
          R"({"error":{"message":"bad","type":"xllama_error"}})");

    CHECK(xllama::ollama_done_reason("length") == "length");
    CHECK(xllama::ollama_done_reason("stop") == "stop");
    CHECK(xllama::ollama_done_reason("tool_calls") == "stop");
}

TEST_CASE("chat wire: model text that is not UTF-8 is replaced, never fatal") {
    const ChatReplyMessage m = text_message("a\xFFz", false);
    const std::string body = xllama::openai_chunk_json(kHead, &m, nullptr, nullptr, false);
    const json j = json::parse(body);
    CHECK(j["choices"][0]["delta"]["content"] == "a\xEF\xBF\xBDz");
    // A control character is escaped, so the SSE and NDJSON framing holds.
    const ChatReplyMessage line = text_message("one\ntwo", false);
    CHECK(
        xllama::sse_payload_is_safe(xllama::ollama_reply_json(ChatWire::OllamaChat, "m", 0, line)));
}

TEST_CASE("chat wire: timestamps") {
    CHECK(xllama::utc_timestamp(0) == "1970-01-01T00:00:00Z");
    CHECK(xllama::utc_timestamp(1764417600) == "2025-11-29T12:00:00Z");
}
