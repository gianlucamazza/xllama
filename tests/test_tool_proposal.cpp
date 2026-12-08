// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include <cmath>

#include "llama.h"

#include "xllama/api_policy.h"
#include "xllama/chat_prompt.h"
#include "xllama/prompt_budget.h"
#include "xllama/routing_policy.h"
#include "xllama/session.h"
#include "xllama/tool_budget.h"
#include "xllama/tool_request.h"
#include "xllama/tool_template.h"
#include "xllama/tool_transcript.h"
#include "xllama/train_render.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace {

xllama::ChatMessage message(xllama::ChatRole role, std::string content) {
    xllama::ChatMessage out;
    out.role = role;
    out.content = std::move(content);
    return out;
}

xllama::ToolSpec ping_tool() {
    xllama::ToolSpec tool;
    tool.name = "ping";
    tool.description = "reply";
    tool.parameters_json = R"({"type":"object","properties":{"text":{"type":"string"}}})";
    return tool;
}

const char* kToolTemplate = R"({%- if tools -%}
{%- for tool in tools -%}
{{ tool.function.name }}
{%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
<|im_start|>{{ message.role }}
{{ message.content }}
{%- if message.tool_calls -%}
{%- for tc in message.tool_calls -%}
<tool_call>
{"name": "{{ tc.function.name }}", "arguments": {%- if tc.function.arguments is mapping -%}{{ tc.function.arguments | tojson }}{%- else -%}{{ tc.function.arguments }}{%- endif -%}}
</tool_call>
{%- endfor -%}
{%- endif -%}
<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{%- endif -%})";

// LFM2-2.6B's GGUF template, reduced: it prints the schema and the tool result but
// not the assistant's calls.
const char* kNoCallsTemplate = R"({%- if tools -%}
{%- for tool in tools -%}
{{ tool.function.name }}
{%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{%- endif -%})";

// Phi-4-mini's GGUF template (unsloth Q4_K_M) reads the schema from a system
// message field, never from `tools`.
const char* kPhi4Template =
    "{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message "
    "and message['tools'] is not none %}{{ '<|' + message['role'] + '|>' + message['content'] "
    "+ '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}{% else %}{{ '<|' + "
    "message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}{% if "
    "add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}";

// A replayed call to ping, answered by a tool message that names it.
std::vector<xllama::ChatMessage> replayed_ping() {
    xllama::ChatMessage assistant = message(xllama::ChatRole::Assistant, "");
    xllama::ToolCall call;
    call.id = "call_1";
    call.name = "ping";
    call.arguments_json = R"({"text":"hi"})";
    assistant.tool_calls.push_back(call);
    xllama::ChatMessage tool = message(xllama::ChatRole::Tool, "pong-result");
    tool.tool_call_id = "call_1";
    tool.name = "ping";
    return {message(xllama::ChatRole::User, "go"), assistant, tool};
}

std::string render_marked(const std::vector<xllama::ChatMessage>& messages,
                          const std::vector<xllama::ToolSpec>& tools) {
    std::string out = "TOOLS";
    for (const xllama::ToolSpec& tool : tools)
        out += tool.name;
    for (const xllama::ChatMessage& message : messages) {
        out += "|";
        out += xllama::chat_role_name(message.role);
        out += ":";
        out += message.content;
        for (const xllama::ToolCall& call : message.tool_calls)
            out += call.name;
    }
    return out;
}

// Includes the schema body so a 39-tool fixture can match the ~7.5k-token
// Open WebUI shape without copying that client's text.
std::string render_schema(const std::vector<xllama::ChatMessage>& messages,
                          const std::vector<xllama::ToolSpec>& tools) {
    std::string out;
    for (const xllama::ToolSpec& tool : tools) {
        out += tool.name;
        out += tool.description;
        out += tool.parameters_json;
    }
    for (const xllama::ChatMessage& message : messages) {
        out += "|";
        out += xllama::chat_role_name(message.role);
        out += ":";
        out += message.content;
    }
    return out;
}

std::vector<xllama::ToolSpec> synthetic_tools(int n) {
    std::vector<xllama::ToolSpec> tools;
    tools.reserve(static_cast<size_t>(n));
    const std::string pad(160, 'x');
    for (int i = 0; i < n; ++i) {
        xllama::ToolSpec tool;
        tool.name = "synth_" + std::to_string(i);
        tool.description = pad;
        tool.parameters_json = R"({"type":"object","properties":{"arg":{"type":"string"}}})";
        tools.push_back(std::move(tool));
    }
    return tools;
}

std::string synthetic_tools_json(int n) {
    std::string out = "[";
    for (int i = 0; i < n; ++i) {
        if (i)
            out += ",";
        out += R"({"type":"function","function":{"name":"synth_)" + std::to_string(i) +
               R"(","description":")" + std::string(160, 'x') +
               R"(","parameters":{"type":"object","properties":{"arg":{"type":"string"}}}}})";
    }
    out += "]";
    return out;
}

} // namespace

TEST_CASE("tool policy classifies proposals instead of rejecting every key") {
    xllama::ApiToolFields absent;
    CHECK(xllama::classify_api_tools(absent).disposition == xllama::ApiToolDisposition::None);

    xllama::ApiToolFields empty_tools;
    empty_tools.has_tools = true;
    empty_tools.tools_empty = true;
    CHECK(xllama::classify_api_tools(empty_tools).disposition == xllama::ApiToolDisposition::None);

    xllama::ApiToolFields choice_none;
    choice_none.has_tools = true;
    choice_none.tools_empty = false;
    choice_none.choice = xllama::ApiToolChoice::None;
    CHECK(xllama::classify_api_tools(choice_none).disposition == xllama::ApiToolDisposition::None);

    xllama::ApiToolFields proposal;
    proposal.has_tools = true;
    proposal.tools_empty = false;
    CHECK(xllama::classify_api_tools(proposal).disposition == xllama::ApiToolDisposition::Proposal);

    xllama::ApiToolFields legacy;
    legacy.has_functions = true;
    legacy.functions_empty = false;
    CHECK(xllama::classify_api_tools(legacy).disposition == xllama::ApiToolDisposition::Legacy);

    xllama::ApiToolFields both;
    both.has_tools = true;
    both.tools_empty = false;
    both.has_functions = true;
    both.functions_empty = false;
    const xllama::ApiToolClass invalid = xllama::classify_api_tools(both);
    CHECK(invalid.disposition == xllama::ApiToolDisposition::Invalid);
    CHECK(std::string(invalid.error) == "tools and functions cannot be combined");
}

TEST_CASE("tool request admits text content and rejects a transcript that cannot be completed") {
    const char* tools =
        R"("tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}]})";

    const xllama::ToolRequest parts = xllama::parse_tool_request(
        std::string(
            R"({"messages":[{"role":"user","content":[{"type":"text","text":"ab"},{"type":"text","text":"c"}]}],)") +
        tools);
    CHECK(parts.disposition == xllama::ApiToolDisposition::Proposal);
    REQUIRE(parts.messages.size() == 1);
    CHECK(parts.messages[0].content == "abc");

    const xllama::ToolRequest empty = xllama::parse_tool_request(
        std::string(R"({"messages":[{"role":"user","content":null}],)") + tools);
    CHECK(empty.error.empty());
    REQUIRE(empty.messages.size() == 1);
    CHECK(empty.messages[0].content.empty());

    const xllama::ToolRequest image = xllama::parse_tool_request(
        std::string(
            R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}],)") +
        tools);
    CHECK(image.disposition == xllama::ApiToolDisposition::Invalid);
    CHECK(image.error == "unsupported message content");

    const xllama::ToolRequest unnamed = xllama::parse_tool_request(
        R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"parameters":{}}}]})");
    CHECK(unnamed.error == "tool is missing a name");

    const xllama::ToolRequest no_id = xllama::parse_tool_request(
        std::string(R"({"messages":[{"role":"tool","content":"x"}],)") + tools);
    CHECK(no_id.error == "tool message requires tool_call_id");

    const xllama::ToolRequest trailing_assistant = xllama::parse_tool_request(
        std::string(R"({"messages":[{"role":"assistant","content":"x"}],)") + tools);
    CHECK(trailing_assistant.error == "last message must be user or tool");

    const xllama::ToolRequest legacy = xllama::parse_tool_request(
        R"({"messages":[{"role":"user","content":"hi"}],"functions":[{"name":"ping","parameters":{"type":"object"}}]})");
    CHECK(legacy.disposition == xllama::ApiToolDisposition::Legacy);
    REQUIRE(legacy.tools.size() == 1);
    CHECK(legacy.tools[0].name == "ping");

    const xllama::ToolRequest both = xllama::parse_tool_request(
        R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ping","parameters":{}}}],"functions":[{"name":"ping"}]})");
    CHECK(both.error == "tools and functions cannot be combined");
}

TEST_CASE("options.num_ctx only reduces a load, and a reduced context halves the default reply") {
    CHECK(xllama::validate_context_override(32, 4096).empty());
    CHECK(xllama::validate_context_override(4096, 4096).empty());
    CHECK(xllama::validate_context_override(31, 4096) ==
          "options.num_ctx must be between 32 and 4096");
    CHECK(xllama::validate_context_override(8192, 4096) ==
          "options.num_ctx must be between 32 and 4096");
    CHECK(xllama::validate_context_override(256.5, 4096) ==
          "options.num_ctx must be a whole number");
    CHECK(xllama::default_max_tokens(4096) == 512);
    CHECK(xllama::default_max_tokens(1025) == 512);
    CHECK(xllama::default_max_tokens(1024) == 512);
    CHECK(xllama::default_max_tokens(512) == 256);
    CHECK(xllama::default_max_tokens(32) == 16);
    CHECK(xllama::default_max_tokens(1) == 1);
}

TEST_CASE("the developer role is a system message on both chat paths") {
    const xllama::ToolRequest proposal = xllama::parse_tool_request(
        R"({"messages":[{"role":"developer","content":"be brief"},{"role":"user","content":"hi"}],)"
        R"("tools":[{"type":"function","function":{"name":"ping"}}]})");
    REQUIRE_MESSAGE(proposal.error.empty(), proposal.error);
    REQUIRE(proposal.messages.size() == 2);
    CHECK(proposal.messages[0].role == xllama::ChatRole::System);
    CHECK(proposal.messages[0].content == "be brief");

    const xllama::PlainChatRequest plain = xllama::parse_plain_chat(
        R"({"messages":[{"role":"system","content":"a"},{"role":"developer","content":"b"},)"
        R"({"role":"user","content":"hi"}]})");
    REQUIRE_MESSAGE(plain.error.empty(), plain.error);
    CHECK(plain.system == "a\nb");
    CHECK(plain.final_user == "hi");
}

TEST_CASE("plain chat reads text parts and refuses any other content") {
    const xllama::PlainChatRequest parts = xllama::parse_plain_chat(
        R"({"messages":[{"role":"system","content":[{"type":"text","text":"sys"}]},)"
        R"({"role":"user","content":[{"type":"text","text":"ab"},{"type":"text","text":"c"}]},)"
        R"({"role":"assistant","content":[{"type":"text","text":"reply"}]},)"
        R"({"role":"user","content":"next"}]})");
    REQUIRE_MESSAGE(parts.error.empty(), parts.error);
    CHECK(parts.system == "sys");
    REQUIRE(parts.history.size() == 1);
    CHECK(parts.history[0].user == "abc");
    CHECK(parts.history[0].assistant == "reply");
    CHECK(parts.final_user == "next");

    // Null content is an empty turn, as on the tool path; consecutive user
    // turns close the earlier one unanswered.
    const xllama::PlainChatRequest empty = xllama::parse_plain_chat(
        R"({"messages":[{"role":"user","content":null},{"role":"user","content":"x"}]})");
    REQUIRE(empty.error.empty());
    REQUIRE(empty.history.size() == 1);
    CHECK(empty.history[0].user.empty());
    CHECK(empty.final_user == "x");

    const xllama::PlainChatRequest image = xllama::parse_plain_chat(
        R"({"messages":[{"role":"user","content":[{"type":"text","text":"see"},)"
        R"({"type":"image_url","image_url":{"url":"data:,"}}]}]})");
    CHECK(image.error == "unsupported message content");
    CHECK(xllama::parse_plain_chat(R"({"messages":[{"role":"user","content":7}]})").error ==
          "unsupported message content");
    CHECK(xllama::parse_plain_chat(R"({"messages":[{"content":"no role"}]})").error ==
          "unknown message role");
    CHECK(xllama::parse_plain_chat(R"({"messages":"hi"})").error ==
          "missing or non-array 'messages'");

    // Roles plain chat cannot render are skipped, not refused.
    const xllama::PlainChatRequest tool = xllama::parse_plain_chat(
        R"({"messages":[{"role":"tool","content":"r"},{"role":"user","content":"q"}]})");
    CHECK(tool.error.empty());
    CHECK(tool.history.empty());
    CHECK(tool.final_user == "q");
    const xllama::PlainChatRequest trailing = xllama::parse_plain_chat(
        R"({"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]})");
    CHECK(trailing.error.empty());
    CHECK(trailing.final_user.empty());
}

TEST_CASE("tool choice assembly emits calls, synthesized ids, and drops a truncated call") {
    xllama::IncomingCall call;
    call.name = "think";
    call.arguments = R"({ "observation" : "x" })";
    const xllama::ChoiceAssembly one = xllama::assemble_choice("", "", {call}, false);
    CHECK(one.finish_reason == "tool_calls");
    CHECK(one.content_null);
    REQUIRE(one.tool_calls.size() == 1);
    CHECK(one.tool_calls[0].id == "call_1");
    CHECK(one.tool_calls[0].name == "think");
    CHECK(one.tool_calls[0].arguments_json == R"({"observation":"x"})");

    xllama::IncomingCall named = call;
    named.id = "keep";
    xllama::IncomingCall second;
    second.name = "ping";
    second.arguments = R"({"text":"pong"})";
    const xllama::ChoiceAssembly two =
        xllama::assemble_choice("note", "note", {named, second}, false);
    CHECK(two.finish_reason == "tool_calls");
    CHECK_FALSE(two.content_null);
    CHECK(two.content == "note");
    REQUIRE(two.tool_calls.size() == 2);
    CHECK(two.tool_calls[0].id == "keep");
    CHECK(two.tool_calls[1].id == "call_1");

    const xllama::ChoiceAssembly text = xllama::assemble_choice("hello", "", {}, false);
    CHECK(text.finish_reason == "stop");
    CHECK(text.content == "hello");
    CHECK(text.tool_calls.empty());

    xllama::IncomingCall cut = call;
    cut.complete = false;
    const xllama::ChoiceAssembly truncated = xllama::assemble_choice("PARTIAL", "", {cut}, true);
    CHECK(truncated.finish_reason == "length");
    CHECK(truncated.content == "PARTIAL");
    CHECK_FALSE(truncated.content_null);
    CHECK(truncated.tool_calls.empty());
}

namespace {
xllama::ToolTemplateRenderer
budget_renderer(std::string (*render)(const std::vector<xllama::ChatMessage>&,
                                      const std::vector<xllama::ToolSpec>&)) {
    return [render](const auto& messages, const auto& tools) {
        xllama::ToolTemplateResult result;
        result.ok = true;
        result.prompt = render(messages, tools);
        result.prompt_without_tools = render(messages, {});
        return result;
    };
}
} // namespace

TEST_CASE("tool transcript budget drops an old call pair and keeps the schema and the final turn") {
    std::vector<xllama::ChatMessage> messages;
    messages.push_back(message(xllama::ChatRole::System, "S"));
    messages.push_back(message(xllama::ChatRole::User, "U1"));
    xllama::ChatMessage assistant = message(xllama::ChatRole::Assistant, "");
    xllama::ToolCall think;
    think.id = "call_9";
    think.name = "think";
    think.arguments_json = "{}";
    assistant.tool_calls.push_back(think);
    messages.push_back(assistant);
    xllama::ChatMessage tool = message(xllama::ChatRole::Tool, "R");
    tool.tool_call_id = "call_9";
    messages.push_back(tool);
    messages.push_back(message(xllama::ChatRole::User, "U2"));
    const std::vector<xllama::ToolSpec> tools{ping_tool()};

    const auto count = [](const std::string& text) { return static_cast<int>(text.size()); };
    const std::string full = render_marked(messages, tools);
    std::vector<xllama::ChatMessage> minimal{messages.front(), messages.back()};
    const std::string minimal_prompt = render_marked(minimal, tools);
    const int room = xllama::kReservedGenerationTokens + 1;

    const xllama::ToolTemplateFit kept = xllama::fit_tool_template(
        messages, tools, static_cast<int>(full.size()) + room, xllama::kReservedGenerationTokens,
        budget_renderer(render_marked), count);
    CHECK(kept.fits);
    CHECK(kept.dropped == 0);
    CHECK(kept.rendered.prompt.find("think") != std::string::npos);
    CHECK(kept.rendered.prompt.find("ping") != std::string::npos);
    CHECK(kept.n_tokens_without_tools == -1); // tool count is only computed on overflow

    const xllama::ToolTemplateFit trimmed = xllama::fit_tool_template(
        messages, tools, static_cast<int>(minimal_prompt.size()) + room,
        xllama::kReservedGenerationTokens, budget_renderer(render_marked), count);
    CHECK(trimmed.fits);
    CHECK(trimmed.rendered.prompt.find("ping") != std::string::npos);
    CHECK(trimmed.rendered.prompt.find("system:S") != std::string::npos);
    CHECK(trimmed.rendered.prompt.find("user:U2") != std::string::npos);
    CHECK(trimmed.rendered.prompt.find("think") == std::string::npos);
    CHECK(trimmed.rendered.prompt.find("|tool:") == std::string::npos);
    CHECK(trimmed.dropped == 3);
    CHECK(trimmed.n_tokens_without_tools == -1);

    // Four droppable messages make the search probe 0, 1, 2, 4, then 3.
    // Probe 3 fails. The selected render and its metadata must come from 4.
    std::vector<xllama::ChatMessage> history{
        message(xllama::ChatRole::User, "U1"), message(xllama::ChatRole::Assistant, "A1"),
        message(xllama::ChatRole::User, "U2"), message(xllama::ChatRole::Assistant, "A2"),
        message(xllama::ChatRole::User, "U3")};
    const auto render_with_metadata = [](const auto& kept, const auto&) {
        xllama::ToolTemplateResult render;
        render.ok = true;
        render.prompt = std::string(kept.size(), 'x');
        render.grammar.generation_prompt = std::to_string(kept.size());
        render.stop_sequences = {render.grammar.generation_prompt};
        render.preserved_tokens = {render.grammar.generation_prompt};
        return render;
    };
    const auto selected = xllama::fit_tool_template(
        history, tools, room + 1, xllama::kReservedGenerationTokens, render_with_metadata, count);
    REQUIRE(selected.fits);
    CHECK(selected.dropped == 4);
    CHECK(selected.rendered.prompt == "x");
    CHECK(selected.rendered.grammar.generation_prompt == "1");
    CHECK(selected.rendered.stop_sequences == std::vector<std::string>{"1"});
    CHECK(selected.rendered.preserved_tokens == std::vector<std::string>{"1"});

    const auto strict_renderer = [&](const auto& kept, const auto& offered) {
        auto rendered = render_with_metadata(kept, offered);
        if (kept.front().role == xllama::ChatRole::Assistant) {
            rendered.ok = false;
            rendered.error = "template requires the first turn to be user";
        }
        return rendered;
    };
    const auto strict = xllama::fit_tool_template(
        history, tools, room + 1, xllama::kReservedGenerationTokens, strict_renderer, count);
    REQUIRE(strict.fits);
    CHECK(strict.rendered.grammar.generation_prompt == "1");

    // The shortest suffix is a protected call and result that needs the user
    // turn before it. Dropping six messages fits; dropping seven is invalid.
    history.push_back(message(xllama::ChatRole::Assistant, "A3"));
    history.push_back(message(xllama::ChatRole::User, "U4"));
    history.push_back(assistant);
    history.push_back(tool);
    const auto tool_tail = xllama::fit_tool_template(
        history, tools, room + 3, xllama::kReservedGenerationTokens, strict_renderer, count);
    REQUIRE(tool_tail.fits);
    CHECK(tool_tail.dropped == 6);
    CHECK(tool_tail.rendered.grammar.generation_prompt == "3");
    REQUIRE(tool_tail.messages.size() == 3);
    CHECK(tool_tail.messages.front().content == "U4");
    CHECK(tool_tail.messages.back().tool_call_id == "call_9");

    const xllama::ToolTemplateFit overflow = xllama::fit_tool_template(
        messages, tools, static_cast<int>(minimal_prompt.size()) + room - 1,
        xllama::kReservedGenerationTokens, budget_renderer(render_marked), count);
    CHECK_FALSE(overflow.fits);
    CHECK(overflow.n_tokens == static_cast<int>(minimal_prompt.size()));
    CHECK(overflow.rendered.prompt.find("ping") != std::string::npos);
    const int tool_delta = static_cast<int>(render_marked(overflow.messages, tools).size() -
                                            render_marked(overflow.messages, {}).size());
    CHECK(overflow.n_tokens - overflow.n_tokens_without_tools == tool_delta);
    CHECK(overflow.n_tokens > overflow.n_tokens_without_tools);
}

TEST_CASE("a generated 39-tool fixture overflows with the schema kept and param tools") {
    const std::vector<xllama::ToolSpec> tools = synthetic_tools(39);
    const std::vector<xllama::ChatMessage> messages{message(xllama::ChatRole::User, "hi")};
    const auto count = [](const std::string& text) { return static_cast<int>(text.size()); };
    const std::string full = render_schema(messages, tools);
    const std::string without_tools = render_schema(messages, {});
    const int tool_delta = static_cast<int>(full.size() - without_tools.size());
    REQUIRE(tools.size() == 39);
    REQUIRE(tool_delta > 0);
    const int room = xllama::kReservedGenerationTokens + 1;
    const int n_ctx = tool_delta + room - 1;

    const xllama::ToolTemplateFit overflow =
        xllama::fit_tool_template(messages, tools, n_ctx, xllama::kReservedGenerationTokens,
                                  budget_renderer(render_schema), count);
    CHECK_FALSE(overflow.fits);
    CHECK(overflow.n_tokens - overflow.n_tokens_without_tools == tool_delta);
    CHECK(overflow.n_tokens == static_cast<int>(full.size()));
    CHECK(overflow.rendered.prompt.find("synth_0") != std::string::npos);
    CHECK(overflow.rendered.prompt.find("synth_38") != std::string::npos);
    CHECK(overflow.dropped == 0);

    const xllama::ToolBudgetError err =
        xllama::tool_prompt_too_long(overflow.n_tokens, overflow.n_tokens_without_tools,
                                     xllama::kReservedGenerationTokens, n_ctx);
    const std::string prefix = xllama::prompt_too_long_message(
        "request", overflow.n_tokens, xllama::kReservedGenerationTokens, n_ctx);
    CHECK(err.message.compare(0, prefix.size(), prefix) == 0);
    CHECK(std::string(err.param) == xllama::kToolBudgetParamTools);
    CHECK(std::string(err.code) == xllama::kContextLengthExceeded);
    CHECK(err.message.find("more tool definitions than fit") != std::string::npos);

    const std::string body =
        std::string(R"({"messages":[{"role":"user","content":"hi"}],"tools":)") +
        synthetic_tools_json(39) + "}";
    const xllama::ToolRequest parsed = xllama::parse_tool_request(body);
    CHECK(parsed.error.empty());
    CHECK(parsed.disposition == xllama::ApiToolDisposition::Proposal);
    CHECK(parsed.choice == xllama::ToolChoice::Auto);
    REQUIRE(parsed.messages.size() == 1);
    CHECK(parsed.messages[0].role == xllama::ChatRole::User);
    CHECK(parsed.tools.size() == 39);
}

TEST_CASE("a fitting tool request keeps every schema token and drops nothing") {
    const std::vector<xllama::ChatMessage> messages{message(xllama::ChatRole::User, "hi")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const auto count = [](const std::string& text) { return static_cast<int>(text.size()); };
    const std::string full = render_marked(messages, tools);
    const int room = xllama::kReservedGenerationTokens + 1;
    const xllama::ToolTranscriptFit fit =
        xllama::fit_tool_transcript(messages, tools, static_cast<int>(full.size()) + room,
                                    xllama::kReservedGenerationTokens, render_marked, count);
    CHECK(fit.fits);
    CHECK(fit.dropped == 0);
    CHECK(fit.prompt == full);
    CHECK(fit.prompt.find("ping") != std::string::npos);
}

TEST_CASE("tool_choice none and an empty tools array stay on the plain chat path") {
    const xllama::ToolRequest none = xllama::parse_tool_request(
        R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}],"tool_choice":"none"})");
    CHECK(none.error.empty());
    CHECK(none.disposition == xllama::ApiToolDisposition::None);

    const xllama::ToolRequest empty =
        xllama::parse_tool_request(R"({"messages":[{"role":"user","content":"hi"}],"tools":[]})");
    CHECK(empty.error.empty());
    CHECK(empty.disposition == xllama::ApiToolDisposition::None);
}

TEST_CASE("fit_tool_transcript: no counter means no verdict") {
    const std::vector<xllama::ChatMessage> messages{message(xllama::ChatRole::User, "hi")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const xllama::ToolTemplateFit fit = xllama::fit_tool_template(
        messages, tools, 2048, 512, budget_renderer(render_marked), nullptr);
    CHECK_FALSE(fit.fits);
    CHECK(fit.n_tokens == -1);
    CHECK(fit.n_tokens_without_tools == -1);
}

TEST_CASE("GGUF jinja template renders a tool name and parses a call") {
    xllama::ChatMessage user = message(xllama::ChatRole::User, "ping please");
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const xllama::ToolTemplateResult rendered = xllama::render_tool_prompt(
        nullptr, false, kToolTemplate, {user}, tools, xllama::ToolChoice::Auto, "");
    REQUIRE_MESSAGE(rendered.ok, rendered.error);
    CHECK(rendered.prompt.find("ping") != std::string::npos);

    const std::string output =
        "<tool_call>\n{\"name\": \"ping\", \"arguments\": {\"text\": \"pong\"}}\n</tool_call>";
    const xllama::ToolParseResult parsed = xllama::parse_tool_generation(
        nullptr, false, kToolTemplate, {user}, tools, xllama::ToolChoice::Auto, "", output, false);
    REQUIRE_FALSE(parsed.parser_threw);
    REQUIRE(parsed.calls.size() == 1);
    CHECK(parsed.calls[0].name == "ping");
    CHECK(parsed.calls[0].complete);
    const xllama::ChoiceAssembly choice =
        xllama::assemble_choice(output, parsed.content, parsed.calls, false);
    CHECK(choice.finish_reason == "tool_calls");
    REQUIRE(choice.tool_calls.size() == 1);
    CHECK(choice.tool_calls[0].name == "ping");
    CHECK(choice.tool_calls[0].arguments_json.find("pong") != std::string::npos);
}

TEST_CASE("parallel_tool_calls: absent, null and true keep parallel calls; false is read") {
    const std::string head =
        R"({"messages":[{"role":"user","content":"q"}],"tools":[{"type":"function",)"
        R"("function":{"name":"ping","parameters":{"type":"object"}}}])";
    const auto parse = [&](const std::string& field) {
        return xllama::parse_tool_request(head + field + "}");
    };
    for (const std::string field :
         {"", R"(,"parallel_tool_calls":null)", R"(,"parallel_tool_calls":true)"}) {
        const xllama::ToolRequest request = parse(field);
        CHECK_MESSAGE(request.error.empty(), field);
        CHECK(request.disposition == xllama::ApiToolDisposition::Proposal);
        CHECK(request.parallel_tool_calls);
    }
    const xllama::ToolRequest off = parse(R"(,"parallel_tool_calls":false)");
    CHECK(off.error.empty());
    CHECK(off.disposition == xllama::ApiToolDisposition::Proposal);
    CHECK_FALSE(off.parallel_tool_calls);

    for (const std::string field :
         {R"(,"parallel_tool_calls":"no")", R"(,"parallel_tool_calls":0)",
          R"(,"parallel_tool_calls":[])", R"(,"parallel_tool_calls":{})"}) {
        const xllama::ToolRequest bad = parse(field);
        CHECK(bad.disposition == xllama::ApiToolDisposition::Invalid);
        CHECK(bad.error == "parallel_tool_calls must be a boolean");
        REQUIRE(bad.error_code != nullptr);
        CHECK(std::string(bad.error_code) == "invalid_type");
        REQUIRE(bad.error_param != nullptr);
        CHECK(std::string(bad.error_param) == "parallel_tool_calls");
    }

    // Plain chat ignores the field, whatever its type.
    const xllama::ToolRequest plain = xllama::parse_tool_request(
        R"({"messages":[{"role":"user","content":"q"}],"parallel_tool_calls":"no"})");
    CHECK(plain.error.empty());
    CHECK(plain.disposition == xllama::ApiToolDisposition::None);
}

TEST_CASE("parallel_tool_calls false renders a template grammar for one call") {
    xllama::ChatMessage user = message(xllama::ChatRole::User, "ping twice");
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const xllama::ToolTemplateResult parallel = xllama::render_tool_prompt(
        nullptr, false, kToolTemplate, {user}, tools, xllama::ToolChoice::Auto, "", true);
    const xllama::ToolTemplateResult single = xllama::render_tool_prompt(
        nullptr, false, kToolTemplate, {user}, tools, xllama::ToolChoice::Auto, "", false);
    REQUIRE_MESSAGE(parallel.ok, parallel.error);
    REQUIRE_MESSAGE(single.ok, single.error);
    CHECK_FALSE(parallel.grammar.gbnf.empty());
    CHECK_FALSE(single.grammar.gbnf.empty());
    CHECK(parallel.grammar.gbnf != single.grammar.gbnf);

    const std::string output =
        "<tool_call>\n{\"name\": \"ping\", \"arguments\": {\"text\": \"a\"}}\n</tool_call>\n"
        "<tool_call>\n{\"name\": \"ping\", \"arguments\": {\"text\": \"b\"}}\n</tool_call>";
    const xllama::ToolParseResult two =
        xllama::parse_tool_generation(nullptr, false, kToolTemplate, {user}, tools,
                                      xllama::ToolChoice::Auto, "", output, false, true);
    REQUIRE_FALSE(two.parser_threw);
    CHECK(two.calls.size() == 2);
    // The pinned autoparser repeats a per-call `<tool_call>` block whatever the
    // flag (chat-auto-parser-generator.cpp, one_or_more), so its parse can still
    // hold two calls; assemble_choice keeps the wire at one.
    const xllama::ToolParseResult one =
        xllama::parse_tool_generation(nullptr, false, kToolTemplate, {user}, tools,
                                      xllama::ToolChoice::Auto, "", output, false, false);
    REQUIRE_FALSE(one.parser_threw);
    const xllama::ChoiceAssembly wire =
        xllama::assemble_choice(output, one.content, one.calls, false, false, "",
                                xllama::ThinkingMarkup::ThinkTags, {}, false);
    CHECK(wire.finish_reason == "tool_calls");
    REQUIRE(wire.tool_calls.size() == 1);
    CHECK(wire.tool_calls[0].arguments_json.find("\"a\"") != std::string::npos);
}

TEST_CASE("assemble_choice keeps one call when parallel tool calls are off") {
    xllama::IncomingCall first;
    first.name = "ping";
    first.arguments = R"({"text":"a"})";
    xllama::IncomingCall second;
    second.name = "ping";
    second.arguments = R"({"text":"b"})";
    const xllama::ChoiceAssembly kept = xllama::assemble_choice(
        "", "", {first, second}, false, false, "", xllama::ThinkingMarkup::ThinkTags, {}, false);
    CHECK(kept.finish_reason == "tool_calls");
    REQUIRE(kept.tool_calls.size() == 1);
    CHECK(kept.tool_calls[0].id == "call_1");
    CHECK(kept.tool_calls[0].arguments_json == R"({"text":"a"})");

    const xllama::ChoiceAssembly both = xllama::assemble_choice(
        "", "", {first, second}, false, false, "", xllama::ThinkingMarkup::ThinkTags, {}, true);
    CHECK(both.tool_calls.size() == 2);
}

TEST_CASE("LFM2.5 tool calls need their special-token markers in the decoded text") {
    // Console regression (1.6.0.1208): lfm25-350m emitted a correct call, but the
    // decode dropped <|tool_call_start|> as a special token, so the parser saw
    // plain text. The template names the markers; the decode must keep them.
    std::ifstream file(std::string(LLAMA_TEMPLATES_DIR) + "/LFM2.5-Instruct.jinja");
    REQUIRE(file.good());
    const std::string jinja((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
    xllama::ChatMessage user = message(xllama::ChatRole::User, "ping please");
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const xllama::ToolTemplateResult rendered = xllama::render_tool_prompt(
        nullptr, false, jinja, {user}, tools, xllama::ToolChoice::Auto, "");
    REQUIRE_MESSAGE(rendered.ok, rendered.error);
    const auto& kept = rendered.preserved_tokens;
    CHECK(std::find(kept.begin(), kept.end(), "<|tool_call_start|>") != kept.end());
    CHECK(std::find(kept.begin(), kept.end(), "<|tool_call_end|>") != kept.end());

    const xllama::ToolParseResult marked = xllama::parse_tool_generation(
        nullptr, false, jinja, {user}, tools, xllama::ToolChoice::Auto, "",
        "<|tool_call_start|>[ping(text=\"pong\")]<|tool_call_end|>", false);
    REQUIRE(marked.calls.size() == 1);
    CHECK(marked.calls[0].name == "ping");

    const xllama::ToolParseResult stripped =
        xllama::parse_tool_generation(nullptr, false, jinja, {user}, tools,
                                      xllama::ToolChoice::Auto, "", "[ping(text=\"pong\")]", false);
    CHECK(stripped.calls.empty());
}

TEST_CASE("a thinking model's reasoning stays out of a tool proposal's content") {
    xllama::IncomingCall call;
    call.name = "ping";
    call.arguments = "{}";
    const std::string reasoning = "<think>the user wants ping</think>";

    const xllama::ChoiceAssembly with_call =
        xllama::assemble_choice("", reasoning, {call}, false, true);
    CHECK(with_call.tool_calls.size() == 1);
    CHECK(with_call.content_null);
    CHECK(with_call.content.empty());

    const xllama::ChoiceAssembly answer =
        xllama::assemble_choice(reasoning + "pong", "", {}, false, true);
    CHECK(answer.content == "pong");
    CHECK(answer.finish_reason == "stop");

    const xllama::ChoiceAssembly cut_off =
        xllama::assemble_choice("<think>still going", "", {}, true, true);
    CHECK(cut_off.content.empty());
    CHECK(cut_off.finish_reason == "length");

    // Other models keep their text as it is.
    const xllama::ChoiceAssembly other = xllama::assemble_choice(reasoning, "", {}, false);
    CHECK(other.content == reasoning);
}

TEST_CASE("a template that ignores tools is refused instead of answering without the schema") {
    // Rendering Phi-4's template succeeds and the model answers in prose (console,
    // 1.6.0.1209); the proposal must be a 400 instead.
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    // The user names the tool: a mention in the transcript is not the schema.
    const xllama::ToolTemplateResult refused = xllama::render_tool_prompt(
        nullptr, false, kPhi4Template, {message(xllama::ChatRole::User, "call ping please")}, tools,
        xllama::ToolChoice::Auto, "");
    CHECK_FALSE(refused.ok);
    CHECK(refused.error == "model chat template does not render tools");

    const xllama::ToolTemplateResult rendered = xllama::render_tool_prompt(
        nullptr, false, kToolTemplate, {message(xllama::ChatRole::User, "call ping please")}, tools,
        xllama::ToolChoice::Auto, "");
    CHECK_MESSAGE(rendered.ok, rendered.error);
}

TEST_CASE("chat_template_renders_tools is the proposal's own template check") {
    CHECK(xllama::chat_template_renders_tools(kToolTemplate));
    CHECK_FALSE(xllama::chat_template_renders_tools(kPhi4Template));
    CHECK_FALSE(xllama::chat_template_renders_tools(""));
}

TEST_CASE("gguf_chat_template reads the template from the file header (opt-in: "
          "XLLAMA_TOOL_MODEL)") {
    CHECK(xllama::gguf_chat_template("/nonexistent/model.gguf").empty());
    const char* model = std::getenv("XLLAMA_TOOL_MODEL");
    if (!model)
        return;
    const std::string jinja = xllama::gguf_chat_template(model);
    CHECK_FALSE(jinja.empty());
    CHECK(xllama::chat_template_renders_tools(jinja));
}

TEST_CASE("replaying a tool call is not mistaken for a template that ignores tools") {
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const std::vector<xllama::ChatMessage> replay = replayed_ping();

    SUBCASE("the tool message's name is not printed") {
        const xllama::ToolTemplateResult rendered = xllama::render_tool_prompt(
            nullptr, false, kToolTemplate, replay, tools, xllama::ToolChoice::Auto, "");
        REQUIRE_MESSAGE(rendered.ok, rendered.error);
        CHECK(rendered.prompt.find("pong-result") != std::string::npos);
    }
    SUBCASE("the template does not print the assistant's calls") {
        const xllama::ToolTemplateResult rendered = xllama::render_tool_prompt(
            nullptr, false, kNoCallsTemplate, replay, tools, xllama::ToolChoice::Auto, "");
        REQUIRE_MESSAGE(rendered.ok, rendered.error);
        CHECK(rendered.prompt.find("pong-result") != std::string::npos);
    }
    SUBCASE("a template that ignores tools is still refused") {
        const xllama::ToolTemplateResult refused = xllama::render_tool_prompt(
            nullptr, false, kPhi4Template, replay, tools, xllama::ToolChoice::Auto, "");
        CHECK_FALSE(refused.ok);
    }
}

namespace {
std::string read_template(const char* name) {
    std::ifstream file(std::string(LLAMA_TEMPLATES_DIR) + "/" + name);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}
} // namespace

// #655: a tool proposal rendered every template with enable_thinking=true, so
// qwen3-4b (reasoning:false in /v1/models, no-think prefill in plain chat)
// reasoned through max_tokens on every tool turn. The model id now decides it,
// through the same model_is_thinking plain chat uses.
TEST_CASE("a tool proposal's thinking follows the model, as plain chat does (#655)") {
    const std::vector<xllama::ChatMessage> msgs{message(xllama::ChatRole::User, "ping please")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const std::string no_think = "<think>\n\n</think>\n\n";
    const auto render = [&](const std::string& jinja, const std::string& model_id) {
        const xllama::ToolTemplateResult r =
            xllama::render_tool_prompt(nullptr, xllama::model_is_thinking(model_id), jinja, msgs,
                                       tools, xllama::ToolChoice::Auto, "");
        REQUIRE_MESSAGE(r.ok, r.error);
        return r.prompt;
    };

    SUBCASE("Qwen3: a no-think id gets the empty think block plain chat prefills") {
        const std::string jinja = read_template("Qwen-Qwen3-0.6B.jinja");
        REQUIRE_FALSE(jinja.empty());
        const std::string plain = render(jinja, "qwen3-4b");
        CHECK(ends_with(plain, "<|im_start|>assistant\n" + no_think));
        CHECK(ends_with(plain, xllama::chat_format_for("qwen3-4b").gen_suffix));
        const std::string thinking = render(jinja, "qwen3-4b-thinking");
        CHECK_FALSE(ends_with(thinking, no_think));
        CHECK(thinking.find("</think>") == std::string::npos);

        // The parser is built from the same decision: a plain answer is content.
        const xllama::ToolParseResult parsed = xllama::parse_tool_generation(
            nullptr, false, jinja, msgs, tools, xllama::ToolChoice::Auto, "", "pong", false);
        CHECK_FALSE(parsed.parser_threw);
        CHECK(parsed.content == "pong");
        CHECK(parsed.reasoning.empty());
    }
    SUBCASE("Qwen3.5: the same, where the thinking side opens <think>") {
        const std::string jinja = read_template("Qwen3.5-4B.jinja");
        REQUIRE_FALSE(jinja.empty());
        CHECK(ends_with(render(jinja, "qwen35-0.8b"), no_think));
        CHECK_FALSE(ends_with(render(jinja, "qwen35-0.8b-thinking"), no_think));
    }
    SUBCASE("MiniCPM5 gets the prefill plain chat gives it") {
        const std::string jinja = read_template("openbmb-MiniCPM5-1B.jinja");
        REQUIRE_FALSE(jinja.empty());
        CHECK(ends_with(render(jinja, "minicpm5-1b-Q4_K_M.gguf"), no_think));
        CHECK_FALSE(ends_with(render(jinja, "minicpm5-1b-thinking"), no_think));
    }
    SUBCASE("a thinking model keeps reasoning, and a template without a switch is unaffected") {
        const std::string a1b = read_template("LFM2.5-8B-A1B.jinja");
        REQUIRE_FALSE(a1b.empty());
        CHECK(xllama::model_is_thinking("lfm25-8b-a1b"));
        CHECK_FALSE(ends_with(render(a1b, "lfm25-8b-a1b"), no_think));

        const std::string lfm = read_template("LFM2.5-Instruct.jinja");
        REQUIRE_FALSE(lfm.empty());
        CHECK(render(lfm, "lfm25-350m") == render(lfm, "lfm25-1.2b-thinking"));
    }
}

TEST_CASE("Qwen3.5 and Llama-3.2 templates count overflowing tools as param tools") {
    // These templates raise on an empty message list. The tool-token delta must
    // use the kept transcript (system + protected tail), not render({}, tools).
    const char* names[] = {"Qwen3.5-4B.jinja", "meta-llama-Llama-3.2-3B-Instruct.jinja"};
    for (const char* name : names) {
        const std::string jinja = read_template(name);
        REQUIRE_FALSE(jinja.empty());
        const xllama::ToolTemplateResult empty_msgs = xllama::render_tool_prompt(
            nullptr, false, jinja, {}, synthetic_tools(1), xllama::ToolChoice::Auto, "");
        CHECK_FALSE(empty_msgs.ok);

        const auto render = [&](const std::vector<xllama::ChatMessage>& msgs,
                                const std::vector<xllama::ToolSpec>& tools) {
            return xllama::render_tool_prompt(nullptr, false, jinja, msgs, tools,
                                              xllama::ToolChoice::Auto, "");
        };
        const std::vector<xllama::ToolSpec> tools = synthetic_tools(39);
        const std::vector<xllama::ChatMessage> messages{message(xllama::ChatRole::User, "hi")};
        const auto count = [](const std::string& text) { return static_cast<int>(text.size()); };
        const std::string with = render(messages, tools).prompt;
        const std::string without = render(messages, {}).prompt;
        const int tool_delta = static_cast<int>(with.size() - without.size());
        REQUIRE(tool_delta > 0);
        const int room = xllama::kReservedGenerationTokens + 1;
        const int n_ctx = tool_delta + room - 1;

        const xllama::ToolTemplateFit overflow = xllama::fit_tool_template(
            messages, tools, n_ctx, xllama::kReservedGenerationTokens, render, count);
        CHECK_FALSE(overflow.fits);
        CHECK(overflow.n_tokens - overflow.n_tokens_without_tools == tool_delta);
        CHECK(overflow.rendered.prompt.find("synth_0") != std::string::npos);

        const xllama::ToolBudgetError err =
            xllama::tool_prompt_too_long(overflow.n_tokens, overflow.n_tokens_without_tools,
                                         xllama::kReservedGenerationTokens, n_ctx);
        CHECK(std::string(err.param) == xllama::kToolBudgetParamTools);
        CHECK(err.message.find("more tool definitions than fit") != std::string::npos);
        CHECK(err.message.find("built-in tools") != std::string::npos);

        const auto named = xllama::render_tool_prompt(nullptr, false, jinja, messages, tools,
                                                      xllama::ToolChoice::Named, "synth_0");
        REQUIRE(named.ok);
        REQUIRE(named.prompt_without_tools.has_value());
        CHECK(*named.prompt_without_tools == without);
        CHECK(named.prompt.find("synth_0") != std::string::npos);
        CHECK(named.prompt.find("synth_1") == std::string::npos);
    }
}

TEST_CASE("the template's grammar travels with the prompt: lazy for auto, full when forced") {
    // ADR 0005: the grammar comes from the same parser as the parse step, with
    // llama-server's trigger form (a WORD escaped into a regex).
    const std::string jinja = read_template("LFM2.5-Instruct.jinja");
    REQUIRE_FALSE(jinja.empty());
    const std::vector<xllama::ChatMessage> msgs{message(xllama::ChatRole::User, "ping please")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};

    const xllama::ToolTemplateResult automatic = xllama::render_tool_prompt(
        nullptr, false, jinja, msgs, tools, xllama::ToolChoice::Auto, "");
    REQUIRE_MESSAGE(automatic.ok, automatic.error);
    CHECK_FALSE(automatic.grammar.empty());
    CHECK(automatic.grammar.lazy);
    const auto& patterns = automatic.grammar.trigger_patterns;
    CHECK(std::find(patterns.begin(), patterns.end(), "<\\|tool_call_start\\|>") != patterns.end());
    CHECK(automatic.grammar.gbnf.find("ping") != std::string::npos);

    const xllama::ToolTemplateResult forced = xllama::render_tool_prompt(
        nullptr, false, jinja, msgs, tools, xllama::ToolChoice::Named, "ping");
    REQUIRE_MESSAGE(forced.ok, forced.error);
    CHECK_FALSE(forced.grammar.empty());
    CHECK_FALSE(forced.grammar.lazy);
}

TEST_CASE("a grammar-constrained tool call stops at its end marker (opt-in: XLLAMA_TOOL_MODEL)") {
    // A real LFM2.5 GGUF: the call must parse and nothing may follow it, which
    // is what lfm25-1.2b-instruct did unconstrained on the console (1.6.0.1210).
    const char* model_env = std::getenv("XLLAMA_TOOL_MODEL");
    if (!model_env)
        return;
    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 2048;
    std::string err;
    auto session = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(session, err);

    std::vector<xllama::ChatMessage> msgs{
        message(xllama::ChatRole::System, "You are a helpful assistant."),
        message(xllama::ChatRole::User, "Call ping with the text pong, then explain it.")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const void* model = session->resident_llama_model();
    for (const xllama::ToolChoice choice : {xllama::ToolChoice::Auto, xllama::ToolChoice::Named}) {
        const xllama::ToolTemplateResult rendered = xllama::render_tool_prompt(
            model, xllama::model_is_thinking(model_env), "", msgs, tools, choice, "ping");
        REQUIRE_MESSAGE(rendered.ok, rendered.error);
        xllama::GenerateParams gp;
        gp.prompt = rendered.prompt;
        gp.n_predict = 96;
        gp.temperature = 0.0f;
        gp.stop_sequences = rendered.stop_sequences;
        gp.preserved_tokens = rendered.preserved_tokens;
        gp.grammar = rendered.grammar;
        const xllama::InferenceResult r = session->generate(gp);
        REQUIRE_MESSAGE(r.success, r.error_msg);
        MESSAGE("output: " << r.output_text);
        const xllama::ToolParseResult parsed =
            xllama::parse_tool_generation(model, xllama::model_is_thinking(model_env), "", msgs,
                                          tools, choice, "ping", r.output_text, false);
        CHECK_FALSE(parsed.parser_threw);
        REQUIRE(parsed.calls.size() == 1);
        CHECK(parsed.calls[0].name == "ping");
        CHECK(r.n_eval < gp.n_predict); // stopped at the call, not at the cap
    }
}

// #563: with tool_choice required or a named function the reply must be a call.
// The template grammar decides that, not the sampler: before the fix the LFM2
// REQUIRED grammar was content(until <|tool_call_start|>) + calls, so free text
// was a legal start. On the console lfm25-1.2b-instruct then spent max_tokens
// 60 on "Ho controllato la directory…" and returned no call (2 of 4 named
// requests), while host CPU logits happened to start with the call. This
// checks the grammar itself: after the generation prompt, a text token must be
// rejected and the call marker accepted. Vocabulary only, no weights.
TEST_CASE("a required or named tool choice admits no text before the call (opt-in: "
          "XLLAMA_TOOL_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TOOL_MODEL");
    if (!model_env)
        return;
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* vocab_model = llama_model_load_from_file(model_env, mp);
    REQUIRE(vocab_model);
    const llama_vocab* vocab = llama_model_get_vocab(vocab_model);
    const char* tmpl = llama_model_chat_template(vocab_model, nullptr);
    REQUIRE(tmpl);
    const std::string jinja = tmpl;
    const auto token_of = [&](const std::string& text) {
        std::vector<llama_token> toks(8);
        const int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                     toks.data(), static_cast<int32_t>(toks.size()), false, true);
        REQUIRE(n >= 1);
        return toks[0];
    };
    const std::vector<xllama::ChatMessage> msgs{
        message(xllama::ChatRole::System, "Reply in Italian."),
        message(xllama::ChatRole::User, "quali file ci sono qui?")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    for (const auto choice : {xllama::ToolChoice::Required, xllama::ToolChoice::Named}) {
        const auto rendered =
            xllama::render_tool_prompt(nullptr, false, jinja, msgs, tools, choice, "ping");
        REQUIRE_MESSAGE(rendered.ok, rendered.error);
        REQUIRE_FALSE(rendered.grammar.lazy);
        REQUIRE(rendered.preserved_tokens.size() >= 1);
        llama_sampler* grammar =
            llama_sampler_init_grammar(vocab, rendered.grammar.gbnf.c_str(), "root");
        REQUIRE(grammar);
        std::vector<llama_token> prefix(64);
        const std::string& gen = rendered.grammar.generation_prompt;
        const int n =
            llama_tokenize(vocab, gen.c_str(), static_cast<int32_t>(gen.size()), prefix.data(),
                           static_cast<int32_t>(prefix.size()), false, true);
        REQUIRE(n >= 0);
        for (int i = 0; i < n; ++i)
            llama_sampler_accept(grammar, prefix[static_cast<size_t>(i)]);
        const llama_token text = token_of("Ho");
        const llama_token call = token_of(rendered.preserved_tokens.front());
        std::vector<llama_token_data> cand{{text, 1.0f, 0.0f}, {call, 1.0f, 0.0f}};
        llama_token_data_array arr{cand.data(), cand.size(), -1, false};
        llama_sampler_apply(grammar, &arr);
        CHECK_MESSAGE(std::isinf(cand[0].logit), "text token admitted before the call");
        CHECK_FALSE(std::isinf(cand[1].logit));
        llama_sampler_free(grammar);
    }
    llama_model_free(vocab_model);
}

// parallel_tool_calls false: the LFM2.5 template's grammar ends the reply after
// one call, so a second <|tool_call_start|> is rejected once the first call has
// closed. Vocabulary only, no weights.
TEST_CASE("parallel_tool_calls false admits no second LFM2.5 call (opt-in: XLLAMA_TOOL_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TOOL_MODEL");
    if (!model_env)
        return;
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* vocab_model = llama_model_load_from_file(model_env, mp);
    REQUIRE(vocab_model);
    const llama_vocab* vocab = llama_model_get_vocab(vocab_model);
    const char* tmpl = llama_model_chat_template(vocab_model, nullptr);
    REQUIRE(tmpl);
    const std::string jinja = tmpl;
    const auto tokens_of = [&](const std::string& text) {
        std::vector<llama_token> toks(text.size() + 8);
        const int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                     toks.data(), static_cast<int32_t>(toks.size()), false, true);
        REQUIRE(n >= 0);
        toks.resize(static_cast<size_t>(n));
        return toks;
    };
    const std::vector<xllama::ChatMessage> msgs{
        message(xllama::ChatRole::User, "Call ping with the text pong.")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    {
        const auto rendered = xllama::render_tool_prompt(nullptr, false, jinja, msgs, tools,
                                                         xllama::ToolChoice::Required, "", false);
        REQUIRE_MESSAGE(rendered.ok, rendered.error);
        REQUIRE_FALSE(rendered.grammar.lazy);
        REQUIRE(rendered.preserved_tokens.size() >= 1);
        const std::string& start = rendered.preserved_tokens.front();
        REQUIRE(start == "<|tool_call_start|>");
        llama_sampler* grammar =
            llama_sampler_init_grammar(vocab, rendered.grammar.gbnf.c_str(), "root");
        REQUIRE(grammar);
        const std::string first =
            rendered.grammar.generation_prompt + start + "[ping(text=\"pong\")]<|tool_call_end|>";
        for (const llama_token token : tokens_of(first))
            llama_sampler_accept(grammar, token);
        const std::vector<llama_token> again = tokens_of(start);
        REQUIRE(again.size() == 1);
        std::vector<llama_token_data> cand{{again[0], 1.0f, 0.0f}};
        llama_token_data_array arr{cand.data(), cand.size(), -1, false};
        llama_sampler_apply(grammar, &arr);
        CHECK_MESSAGE(std::isinf(cand[0].logit), "second call admitted with parallel off");
        llama_sampler_free(grammar);
    }
    llama_model_free(vocab_model);
}

// The console reproduction from #563 run end to end on host (lfm25-1.2b-instruct,
// temperature 0.1, max_tokens 60, two Italian chat turns). Host logits start
// with the call either way; this guards the pipeline (render, grammar, parse).
TEST_CASE("tool_choice required or named returns a call, not text first (opt-in: "
          "XLLAMA_TOOL_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TOOL_MODEL");
    if (!model_env)
        return;
    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 2048;
    std::string err;
    auto session = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(session, err);
    auto tool = [](const char* name, const char* desc, const char* params) {
        xllama::ToolSpec t;
        t.name = name;
        t.description = desc;
        t.parameters_json = params;
        return t;
    };
    const std::vector<xllama::ToolSpec> tools{
        tool("list_dir", "List a directory.",
             R"({"type":"object","properties":{"path":{"type":"string","description":)"
             R"("directory path, default ."}},"required":[]})"),
        tool("read_file", "Read a text file. Returns numbered lines.",
             R"({"type":"object","properties":{"path":{"type":"string"},"offset":)"
             R"({"type":"integer"}},"required":["path"]})")};
    const std::string system = "You are a helpful assistant. Use tools only when the request "
                               "needs files or commands; otherwise just answer. Reply in Italian.";
    const std::vector<std::vector<xllama::ChatMessage>> transcripts{
        {message(xllama::ChatRole::System, system),
         message(xllama::ChatRole::User, "quali file ci sono qui?")},
        {message(xllama::ChatRole::System, system), message(xllama::ChatRole::User, "ciao"),
         message(xllama::ChatRole::Assistant, "Ciao! Come posso aiutarti oggi?"),
         message(xllama::ChatRole::User, "quali file ci sono qui?")}};
    const void* model = session->resident_llama_model();
    int calls = 0, runs = 0;
    for (const auto& msgs : transcripts) {
        for (const auto choice : {xllama::ToolChoice::Required, xllama::ToolChoice::Named}) {
            const auto rendered = xllama::render_tool_prompt(
                model, xllama::model_is_thinking(model_env), "", msgs, tools, choice, "list_dir");
            REQUIRE_MESSAGE(rendered.ok, rendered.error);
            for (uint32_t seed = 1; seed <= 4; ++seed) {
                xllama::GenerateParams gp;
                gp.prompt = rendered.prompt;
                gp.n_predict = 60;
                gp.temperature = 0.1f;
                gp.seed = seed;
                gp.stop_sequences = rendered.stop_sequences;
                gp.preserved_tokens = rendered.preserved_tokens;
                gp.grammar = rendered.grammar;
                const auto r = session->generate(gp);
                REQUIRE_MESSAGE(r.success, r.error_msg);
                const bool cap = r.n_eval >= gp.n_predict;
                const auto parsed = xllama::parse_tool_generation(
                    model, xllama::model_is_thinking(model_env), "", msgs, tools, choice,
                    "list_dir", r.output_text, cap);
                ++runs;
                if (!parsed.calls.empty())
                    ++calls;
                else
                    MESSAGE("no call (" << msgs.size() << " messages, seed " << seed
                                        << "): " << r.output_text);
                if (choice == xllama::ToolChoice::Named && !parsed.calls.empty())
                    CHECK(parsed.calls[0].name == "list_dir");
            }
        }
    }
    MESSAGE("calls " << calls << "/" << runs);
    CHECK(calls == runs);
}

TEST_CASE("a thinking model's reasoning is returned beside the content, not dropped (#564)") {
    xllama::IncomingCall call;
    call.name = "ping";
    call.arguments = "{}";
    const xllama::ChoiceAssembly with_call =
        xllama::assemble_choice("", "<think>the user wants ping</think>", {call}, false, true);
    CHECK(with_call.content_null);
    CHECK(with_call.reasoning == "the user wants ping");

    const xllama::ChoiceAssembly answer =
        xllama::assemble_choice("<think>easy</think>pong", "", {}, false, true);
    CHECK(answer.content == "pong");
    CHECK(answer.reasoning == "easy");

    // The template's parser already extracted it: kept first, nothing duplicated.
    const xllama::ChoiceAssembly parsed =
        xllama::assemble_choice("", "", {call}, false, true, "parsed plan");
    CHECK(parsed.reasoning == "parsed plan");

    const xllama::ChoiceAssembly other =
        xllama::assemble_choice("<think>x</think>y", "", {}, false);
    CHECK(other.reasoning.empty());
}

// #664: LFM2.5-Instruct.jinja and LFM2-8B-A1B.jinja (the lfm2-2.6b GGUF's
// template) print an assistant message's content and never its tool_calls, so
// a replayed tool turn showed the result with no call before it.
TEST_CASE("an LFM template that drops tool_calls renders the replayed call before the result") {
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    for (const char* name : {"LFM2.5-Instruct.jinja", "LFM2-8B-A1B.jinja"}) {
        INFO("template: " << name);
        const std::string jinja = read_template(name);
        REQUIRE_FALSE(jinja.empty());
        REQUIRE(jinja.find("tool_calls") == std::string::npos);
        for (const auto choice : {xllama::ToolChoice::Auto, xllama::ToolChoice::Required}) {
            const xllama::ToolTemplateResult rendered =
                xllama::render_tool_prompt(nullptr, "", jinja, replayed_ping(), tools, choice, "");
            REQUIRE_MESSAGE(rendered.ok, rendered.error);
            const std::string expected =
                "<|im_start|>assistant\n<|tool_call_start|>[ping(text='hi')]<|tool_call_end|>"
                "<|im_end|>";
            const size_t call = rendered.prompt.find(expected);
            const size_t result = rendered.prompt.find("pong-result");
            REQUIRE(call != std::string::npos);
            REQUIRE(result != std::string::npos);
            CHECK(call < result);
            CHECK(rendered.prompt.find("<|tool_call_start|>", call + expected.size()) ==
                  std::string::npos);
        }
    }
}

TEST_CASE("a template that renders tool_calls itself gets no reconstructed call (#664)") {
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const std::vector<xllama::ChatMessage> replay = replayed_ping();
    for (const char* name : {"Qwen-Qwen3-0.6B.jinja", "meta-llama-Llama-3.2-3B-Instruct.jinja",
                             "LFM2.5-8B-A1B.jinja"}) {
        INFO("template: " << name);
        const std::string jinja = read_template(name);
        REQUIRE_FALSE(jinja.empty());
        const xllama::ToolTemplateResult rendered = xllama::render_tool_prompt(
            nullptr, "", jinja, replay, tools, xllama::ToolChoice::Auto, "");
        REQUIRE_MESSAGE(rendered.ok, rendered.error);
        // A JSON-call template never gains the LFM marker; the LFM2.5-8B-A1B
        // template writes its own call once, not twice.
        const size_t first = rendered.prompt.find("<|tool_call_start|>");
        if (std::string(name) == "LFM2.5-8B-A1B.jinja") {
            REQUIRE(first != std::string::npos);
            CHECK(rendered.prompt.find("<|tool_call_start|>", first + 1) == std::string::npos);
        } else {
            CHECK(first == std::string::npos);
        }
        CHECK(rendered.prompt.find("ping") < rendered.prompt.find("pong-result"));
    }
    // Content that already holds the call (a client that replays raw text) is
    // not given a second one.
    std::vector<xllama::ChatMessage> raw = replay;
    raw[1].content = "<|tool_call_start|>[ping(text='hi')]<|tool_call_end|>";
    const xllama::ToolTemplateResult once =
        xllama::render_tool_prompt(nullptr, "", read_template("LFM2.5-Instruct.jinja"), raw, tools,
                                   xllama::ToolChoice::Auto, "");
    REQUIRE_MESSAGE(once.ok, once.error);
    const size_t first = once.prompt.find("<|tool_call_start|>");
    REQUIRE(first != std::string::npos);
    CHECK(once.prompt.find("<|tool_call_start|>", first + 1) == std::string::npos);
}

TEST_CASE("an LFM replay refuses call arguments that are not a JSON object (#664)") {
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    for (const char* args : {"[1,2]", "\"hi\"", "42", "not json"}) {
        CAPTURE(args);
        std::vector<xllama::ChatMessage> replay = replayed_ping();
        replay[1].tool_calls[0].arguments_json = args;
        const xllama::ToolTemplateResult refused =
            xllama::render_tool_prompt(nullptr, "", read_template("LFM2.5-Instruct.jinja"), replay,
                                       tools, xllama::ToolChoice::Auto, "");
        CHECK_FALSE(refused.ok);
        CHECK(refused.error == "tool call arguments must be a JSON object for this model");
    }
    // Empty arguments are an empty object, as everywhere else.
    std::vector<xllama::ChatMessage> empty = replayed_ping();
    empty[1].tool_calls[0].arguments_json.clear();
    const xllama::ToolTemplateResult rendered =
        xllama::render_tool_prompt(nullptr, "", read_template("LFM2.5-Instruct.jinja"), empty,
                                   tools, xllama::ToolChoice::Auto, "");
    REQUIRE_MESSAGE(rendered.ok, rendered.error);
    CHECK(rendered.prompt.find("<|tool_call_start|>[ping()]<|tool_call_end|>") !=
          std::string::npos);
}

TEST_CASE("a reconstructed LFM call parses back to the same name and arguments (#664)") {
    xllama::ToolSpec search;
    search.name = "search";
    search.description = "search";
    search.parameters_json =
        R"({"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},)"
        R"("ratio":{"type":"number"},"exact":{"type":"boolean"},"cursor":{},)"
        R"("filter":{"type":"object"},"tags":{"type":"array"}}})";
    const std::vector<xllama::ToolSpec> tools{search, ping_tool()};
    const std::vector<std::string> arguments{
        R"({"query":"it's \"quoted\"\nC:\\path\r\tend ünï","limit":-3,"ratio":0.25,)"
        R"("exact":false,"cursor":null,"filter":{"lang":"it","min":1.5,"ok":true,"none":null},)"
        R"("tags":["a'b",2,[true]]})",
        R"({"text":""})",
        R"({})",
    };
    const std::vector<std::string> names{"search", "ping", "ping"};

    for (const char* name : {"LFM2.5-Instruct.jinja", "LFM2-8B-A1B.jinja"}) {
        INFO("template: " << name);
        const std::string jinja = read_template(name);
        REQUIRE_FALSE(jinja.empty());
        std::vector<xllama::ChatMessage> replay = replayed_ping();
        replay[1].tool_calls.clear();
        for (size_t i = 0; i < names.size(); ++i) {
            xllama::ToolCall call;
            call.id = "call_" + std::to_string(i + 1);
            call.name = names[i];
            call.arguments_json = arguments[i];
            replay[1].tool_calls.push_back(call);
        }
        const xllama::ToolTemplateResult rendered = xllama::render_tool_prompt(
            nullptr, "", jinja, replay, tools, xllama::ToolChoice::Auto, "");
        REQUIRE_MESSAGE(rendered.ok, rendered.error);
        const size_t start = rendered.prompt.find("<|tool_call_start|>");
        const std::string end_marker = "<|tool_call_end|>";
        const size_t end = rendered.prompt.find(end_marker, start);
        REQUIRE(start != std::string::npos);
        REQUIRE(end != std::string::npos);
        const std::string call_text =
            rendered.prompt.substr(start, end + end_marker.size() - start);
        MESSAGE("rendered: " << call_text);

        // The same text, as the model would generate it on the next turn.
        const std::vector<xllama::ChatMessage> user{message(xllama::ChatRole::User, "go")};
        const xllama::ToolParseResult parsed = xllama::parse_tool_generation(
            nullptr, "", jinja, user, tools, xllama::ToolChoice::Auto, "", call_text, false);
        REQUIRE_FALSE(parsed.parser_threw);
        REQUIRE(parsed.calls.size() == names.size());
        for (size_t i = 0; i < names.size(); ++i) {
            CAPTURE(i);
            CHECK(parsed.calls[i].name == names[i]);
            CHECK(parsed.calls[i].complete);
            const auto got = nlohmann::json::parse(parsed.calls[i].arguments, nullptr, false);
            CHECK(got == nlohmann::json::parse(arguments[i]));
        }
    }
}

// A real LFM2.5 GGUF. Its own template renders tool_calls, so the reconstruction
// must write the call exactly as that template does; then the model answers a
// replayed turn rendered through the template that drops the calls.
TEST_CASE("a replayed LFM call matches the GGUF template and the model answers it (opt-in: "
          "XLLAMA_TOOL_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TOOL_MODEL");
    if (!model_env)
        return;
    const std::string own = xllama::gguf_chat_template(model_env);
    REQUIRE_FALSE(own.empty());
    if (own.find("List of tools: [") == std::string::npos)
        return; // not an LFM2.5 GGUF
    xllama::ToolSpec weather;
    weather.name = "get_weather";
    weather.description = "Current weather for a city.";
    weather.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"},)"
                              R"("days":{"type":"integer"},"metric":{"type":"boolean"}},)"
                              R"("required":["city"]})";
    const std::vector<xllama::ToolSpec> tools{weather};
    xllama::ChatMessage assistant = message(xllama::ChatRole::Assistant, "");
    xllama::ToolCall call;
    call.id = "call_1";
    call.name = "get_weather";
    call.arguments_json = R"({"city":"Rome","days":1,"metric":true})";
    assistant.tool_calls.push_back(call);
    xllama::ChatMessage result = message(xllama::ChatRole::Tool, "Sunny, 21 C");
    result.tool_call_id = "call_1";
    const std::vector<xllama::ChatMessage> msgs{
        message(xllama::ChatRole::System, "You are a helpful assistant."),
        message(xllama::ChatRole::User, "What is the weather in Rome?"), assistant, result};

    const auto assistant_turn = [](const std::string& prompt) {
        const std::string open = "<|im_start|>assistant\n";
        const size_t at = prompt.find(open);
        REQUIRE(at != std::string::npos);
        return prompt.substr(at, prompt.find("<|im_end|>", at) - at);
    };
    const auto with_own =
        xllama::render_tool_prompt(nullptr, "", own, msgs, tools, xllama::ToolChoice::Auto, "");
    REQUIRE_MESSAGE(with_own.ok, with_own.error);
    const std::string dropping = read_template("LFM2.5-Instruct.jinja");
    const auto rebuilt = xllama::render_tool_prompt(nullptr, "", dropping, msgs, tools,
                                                    xllama::ToolChoice::Auto, "");
    REQUIRE_MESSAGE(rebuilt.ok, rebuilt.error);
    MESSAGE("GGUF template: " << assistant_turn(with_own.prompt));
    MESSAGE("rebuilt:       " << assistant_turn(rebuilt.prompt));
    CHECK(assistant_turn(rebuilt.prompt) == assistant_turn(with_own.prompt));

    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 2048;
    std::string err;
    auto session = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(session, err);
    xllama::GenerateParams gp;
    gp.prompt = rebuilt.prompt;
    gp.n_predict = 64;
    gp.temperature = 0.0f;
    gp.stop_sequences = rebuilt.stop_sequences;
    gp.preserved_tokens = rebuilt.preserved_tokens;
    gp.grammar = rebuilt.grammar;
    const xllama::InferenceResult r = session->generate(gp);
    REQUIRE_MESSAGE(r.success, r.error_msg);
    MESSAGE("answer: " << r.output_text);
    const xllama::ToolParseResult parsed = xllama::parse_tool_generation(
        nullptr, "", dropping, msgs, tools, xllama::ToolChoice::Auto, "", r.output_text, false);
    CHECK_FALSE(parsed.parser_threw);
    CHECK(parsed.calls.empty()); // it answers the result instead of calling again
    CHECK(parsed.content.find("21") != std::string::npos);
}

// xllama #610: two upstream LFM2 parser fixes the pin predates (patches/0006, 0007).
TEST_CASE("LFM2.5: a raw control character in a string argument still parses (0006)") {
    const std::string jinja = read_template("LFM2.5-Instruct.jinja");
    REQUIRE_FALSE(jinja.empty());
    const std::vector<xllama::ChatMessage> msgs{message(xllama::ChatRole::User, "ping please")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const xllama::ToolParseResult parsed = xllama::parse_tool_generation(
        nullptr, false, jinja, msgs, tools, xllama::ToolChoice::Auto, "",
        "<|tool_call_start|>[ping(text='a\nb')]<|tool_call_end|>", false);
    REQUIRE(parsed.calls.size() == 1);
    CHECK(parsed.calls[0].name == "ping");
    CHECK(parsed.calls[0].arguments.find("a\\nb") != std::string::npos); // valid JSON escape
}

TEST_CASE("LFM2.5: an undeclared tool call is a call in auto mode, never under required (0007)") {
    const std::string jinja = read_template("LFM2.5-Instruct.jinja");
    REQUIRE_FALSE(jinja.empty());
    const std::vector<xllama::ChatMessage> msgs{message(xllama::ChatRole::User, "reseat the sim")};
    const std::vector<xllama::ToolSpec> tools{ping_tool()};
    const std::string undeclared = "<|tool_call_start|>[reseat_sim_card()]<|tool_call_end|>";

    // auto: surfaced as the call the model made, not forced onto `ping`.
    const xllama::ToolParseResult automatic = xllama::parse_tool_generation(
        nullptr, false, jinja, msgs, tools, xllama::ToolChoice::Auto, "", undeclared, false);
    REQUIRE(automatic.calls.size() == 1);
    CHECK(automatic.calls[0].name == "reseat_sim_card");
    const xllama::ToolTemplateResult auto_prompt = xllama::render_tool_prompt(
        nullptr, false, jinja, msgs, tools, xllama::ToolChoice::Auto, "");
    REQUIRE_MESSAGE(auto_prompt.ok, auto_prompt.error);
    CHECK(auto_prompt.grammar.gbnf.find("tool-undeclared") != std::string::npos);

    // required and named: the strict grammar admits declared tools only, so a
    // request that must call a tool it offered still gets one of them.
    for (const xllama::ToolChoice choice :
         {xllama::ToolChoice::Required, xllama::ToolChoice::Named}) {
        const xllama::ToolTemplateResult strict =
            xllama::render_tool_prompt(nullptr, false, jinja, msgs, tools, choice, "ping");
        REQUIRE_MESSAGE(strict.ok, strict.error);
        CHECK_FALSE(strict.grammar.lazy);
        CHECK(strict.grammar.gbnf.find("tool-undeclared") == std::string::npos);
        CHECK(strict.grammar.gbnf.find("ping") != std::string::npos);
    }
}

namespace {
// A greeting, then a request the model should answer with a call: the shape of
// the samples a tool-calling fine-tune learns from.
const char* kTrainSample =
    R"({"tools":[{"type":"function","function":{"name":"ping","description":"reply",)"
    R"("parameters":{"type":"object","properties":{"text":{"type":"string"}}}}}],)"
    R"("messages":[{"role":"user","content":"ciao"},{"role":"assistant","content":"ciao"},)"
    R"({"role":"user","content":"fai ping"},)"
    R"({"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",)"
    R"("function":{"name":"ping","arguments":"{\"text\":\"hi\"}"}}]}]})";
} // namespace

TEST_CASE("parse_tool_sample reads a transcript that ends on the assistant turn to learn") {
    const xllama::ToolSample sample = xllama::parse_tool_sample(kTrainSample);
    REQUIRE_MESSAGE(sample.error.empty(), sample.error);
    REQUIRE(sample.messages.size() == 4);
    REQUIRE(sample.tools.size() == 1);
    CHECK(sample.tools[0].name == "ping");
    REQUIRE(sample.messages.back().tool_calls.size() == 1);
    CHECK(sample.messages.back().tool_calls[0].arguments_json == R"({"text":"hi"})");
}

TEST_CASE("parse_tool_sample refuses what a fine-tune must not learn from") {
    using nlohmann::json;
    const json base = json::parse(kTrainSample);

    json no_target = base;
    no_target["messages"].erase(no_target["messages"].end() - 1);
    CHECK(xllama::parse_tool_sample(no_target.dump()).error ==
          "the last message is not the assistant turn to learn");

    json unoffered = base;
    unoffered["messages"].back()["tool_calls"][0]["function"]["name"] = "pong";
    CHECK(xllama::parse_tool_sample(unoffered.dump()).error ==
          "the assistant turn calls a tool that is not offered: pong");

    json empty_turn = base;
    empty_turn["messages"].back().erase("tool_calls");
    CHECK(xllama::parse_tool_sample(empty_turn.dump()).error ==
          "the assistant turn to learn has no text and no calls");

    // Two assistant turns in a row: the request before the target ends on an
    // assistant message, which no tool proposal admits.
    json not_a_request = base;
    not_a_request["messages"].erase(not_a_request["messages"].begin() + 2);
    CHECK(xllama::parse_tool_sample(not_a_request.dump())
              .error.rfind("the transcript before the assistant turn: ", 0) == 0);

    json no_messages = base;
    no_messages["messages"] = json::array();
    CHECK_FALSE(xllama::parse_tool_sample(no_messages.dump()).error.empty());
    CHECK(xllama::parse_tool_sample("[]").error == "not a JSON object");
    CHECK(xllama::parse_tool_sample("{").error == "not a JSON object");
}

TEST_CASE("a training sample's prompt is the request a tool proposal renders") {
    const xllama::ToolSample sample = xllama::parse_tool_sample(kTrainSample);
    REQUIRE(sample.error.empty());
    const std::vector<xllama::ChatMessage> request(sample.messages.begin(),
                                                   sample.messages.end() - 1);
    // LFM2.5-8B-A1B writes calls itself; LFM2.5-Instruct drops them and the
    // bridge adds the model's call syntax (#664). Both must train on what
    // inference sends and on the call syntax the parser reads back.
    for (const char* name : {"LFM2.5-8B-A1B.jinja", "LFM2.5-Instruct.jinja"}) {
        INFO("template: " << name);
        const std::string jinja = read_template(name);
        REQUIRE_FALSE(jinja.empty());
        const xllama::TrainSampleRender rendered =
            xllama::render_tool_train_sample(nullptr, false, jinja, sample.messages, sample.tools);
        REQUIRE_MESSAGE(rendered.ok, rendered.error);
        const xllama::ToolTemplateResult served = xllama::render_tool_prompt(
            nullptr, false, jinja, request, sample.tools, xllama::ToolChoice::Auto, "");
        REQUIRE_MESSAGE(served.ok, served.error);
        CHECK(rendered.prompt == served.prompt);
        CHECK(rendered.target.find("<|tool_call_start|>[ping(text=") == 0);
        CHECK(ends_with(rendered.target, "<|im_end|>\n"));

        const xllama::ToolParseResult parsed = xllama::parse_tool_generation(
            nullptr, false, jinja, request, sample.tools, xllama::ToolChoice::Auto, "",
            rendered.target.substr(0, rendered.target.find("<|im_end|>")), false);
        REQUIRE(parsed.calls.size() == 1);
        CHECK(parsed.calls[0].name == "ping");
        CHECK(nlohmann::json::parse(parsed.calls[0].arguments) ==
              nlohmann::json::parse(R"({"text":"hi"})"));
    }
}

TEST_CASE("a training sample can teach the answer after a tool result") {
    std::vector<xllama::ChatMessage> messages = replayed_ping();
    messages.push_back(message(xllama::ChatRole::Assistant, "pong ricevuto"));
    const xllama::TrainSampleRender rendered = xllama::render_tool_train_sample(
        nullptr, false, read_template("LFM2.5-8B-A1B.jinja"), messages, {ping_tool()});
    REQUIRE_MESSAGE(rendered.ok, rendered.error);
    CHECK(rendered.prompt.find("pong-result") != std::string::npos);
    CHECK(rendered.target == "pong ricevuto<|im_end|>\n");
}

TEST_CASE("a template whose history differs from its generation prompt cannot be split") {
    // The generation prompt opens the turn one way, a rendered assistant turn
    // another: there is no target that follows the request the model is served.
    const std::string jinja = R"({%- for tool in tools -%}{{ tool.function.name }}{%- endfor -%}
{%- for message in messages -%}
{%- if message.role == 'assistant' -%}A: {{ message.content }}
{%- else -%}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{%- endif -%})";
    const std::vector<xllama::ChatMessage> messages{message(xllama::ChatRole::User, "go"),
                                                    message(xllama::ChatRole::Assistant, "ok")};
    const xllama::TrainSampleRender rendered =
        xllama::render_tool_train_sample(nullptr, false, jinja, messages, {ping_tool()});
    CHECK_FALSE(rendered.ok);
    CHECK(rendered.error == "the rendered request is not a prefix of the rendered sample");

    const xllama::TrainSampleRender no_target = xllama::render_tool_train_sample(
        nullptr, false, jinja, {message(xllama::ChatRole::User, "go")}, {ping_tool()});
    CHECK(no_target.error == "a training sample ends on an assistant message");
}

TEST_CASE("render_train_samples masks exactly the request's tokens (opt-in: XLLAMA_TOOL_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TOOL_MODEL");
    if (!model_env)
        return;
    const std::string path = "render-train-samples-test.jsonl";
    {
        std::ofstream out(path, std::ios::binary);
        out << kTrainSample << "\n\n" << kTrainSample << "\n";
    }
    std::ostringstream rows;
    const xllama::TrainRenderSummary summary =
        xllama::render_train_samples(model_env, path, false, rows);
    std::remove(path.c_str());
    REQUIRE_MESSAGE(summary.ok, summary.error);
    CHECK(summary.samples == 2);
    std::istringstream lines(rows.str());
    std::string line;
    std::getline(lines, line);
    const nlohmann::json row = nlohmann::json::parse(line);
    CHECK(row["line"] == 1);
    const size_t n_prompt = row["n_prompt"].get<size_t>();
    const auto& tokens = row["tokens"];
    REQUIRE(tokens.size() > n_prompt);
    CHECK(summary.target_tokens == 2 * (tokens.size() - n_prompt));

    // The bad line is named, and nothing after it is rendered.
    {
        std::ofstream out(path, std::ios::binary);
        out << kTrainSample << "\n" << R"({"messages":[{"role":"user","content":"x"}]})" << "\n";
    }
    std::ostringstream ignored;
    const xllama::TrainRenderSummary bad =
        xllama::render_train_samples(model_env, path, false, ignored);
    std::remove(path.c_str());
    CHECK_FALSE(bad.ok);
    CHECK(bad.error == path + ":2: the last message is not the assistant turn to learn");
}
