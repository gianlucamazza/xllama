// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Render and parse a tool-proposal turn through the resident GGUF chat
// template. The implementation is the only translation unit that includes
// llama.cpp `common/chat.h`. A null model with a Jinja override is the host
// test seam; production passes Session::resident_llama_model().
#pragma once

#include "xllama/grammar_spec.h"
#include "xllama/tool_transcript.h"

#include <optional>
#include <string>
#include <vector>

namespace xllama {

struct ToolTemplateResult {
    bool ok = false;
    std::string prompt;
    std::string error;
    std::vector<std::string> stop_sequences;
    // Special tokens the template's parser reads (LFM2 <|tool_call_start|>,
    // ...). The decode must emit them as text or the parser never sees a call.
    std::vector<std::string> preserved_tokens;
    // The template's grammar for this request (ADR 0005); empty when the
    // template has none for it.
    GrammarSpec grammar;
    // Same transcript rendered in auto mode with an empty tool list.
    std::optional<std::string> prompt_without_tools;
};

struct ToolParseResult {
    // The template's parser rejected the output. The caller returns the raw
    // generation as text; this is not an HTTP error and not a second sample.
    bool parser_threw = false;
    std::string content;
    std::string reasoning; // the parser's reasoning_content (templates that extract it)
    std::vector<IncomingCall> calls;
};

// enable_thinking is the template's `enable_thinking`: the request's
// effective reasoning (decide_reasoning in reasoning_control.h, #648), which
// defaults to model_is_thinking, the decision plain chat renders too (#655).
// Pass the same value to parse_tool_generation so the parser matches the
// prompt. parallel_tool_calls is the template's flag of the same name (the
// request's, ToolRequest): false builds a grammar and a parser for at most one
// call. Render and parse must receive the same value.
ToolTemplateResult render_tool_prompt(const void* llama_model, bool enable_thinking,
                                      const std::string& jinja_override,
                                      const std::vector<ChatMessage>& messages,
                                      const std::vector<ToolSpec>& tools, ToolChoice choice,
                                      const std::string& forced_name,
                                      bool parallel_tool_calls = true);

ToolParseResult parse_tool_generation(const void* llama_model, bool enable_thinking,
                                      const std::string& jinja_override,
                                      const std::vector<ChatMessage>& messages,
                                      const std::vector<ToolSpec>& tools, ToolChoice choice,
                                      const std::string& forced_name, const std::string& raw_text,
                                      bool hit_cap, bool parallel_tool_calls = true);

// A supervised training sample rendered the way a tool proposal renders its
// request. `prompt` is the transcript before the last message, with the
// generation prompt, exactly what a request ending there would send (tool
// choice auto). `target` is what the template writes for that last assistant
// message after it, end-of-turn marker included. The sample fails when the
// rendered request is not a prefix of the rendered sample.
struct TrainSampleRender {
    bool ok = false;
    std::string error;
    std::string prompt;
    std::string target;
};

TrainSampleRender render_tool_train_sample(const void* llama_model, bool enable_thinking,
                                           const std::string& jinja_override,
                                           const std::vector<ChatMessage>& messages,
                                           const std::vector<ToolSpec>& tools);

// Whether a chat template renders a tool schema: the same check a tool
// proposal makes before it generates ("model chat template does not render
// tools"), on a one-message probe. False for an empty template.
bool chat_template_renders_tools(const std::string& jinja);

// The chat template stored in a GGUF file (tokenizer.chat_template), read
// from its header only, no tensor data. Empty when the file has none or
// cannot be read.
std::string gguf_chat_template(const std::string& gguf_path);

} // namespace xllama
