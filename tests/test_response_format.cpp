// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Structured output (#1169): the schema-to-grammar conversion, the reasoning
// rule, and (opt-in, a real GGUF vocabulary) the grammar the sampler builds.
#include <doctest/doctest.h>

#include "xllama/api_policy.h"
#include "xllama/chat_prompt.h"
#include "xllama/llama_raii.h"
#include "xllama/reasoning_control.h"
#include "xllama/response_format.h"
#include "xllama/session.h"

#include "../src/bridge/sampler_chain.h"

#include "llama.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <string>
#include <vector>

TEST_CASE("response_format: json_object converts to a non-empty object grammar") {
    const xllama::ResponseFormatGrammar g =
        xllama::response_format_grammar(xllama::kJsonObjectSchema);
    REQUIRE_MESSAGE(g.error.empty(), g.error);
    CHECK_FALSE(g.gbnf.empty());
    CHECK(g.gbnf.find("root ::=") != std::string::npos);
}

TEST_CASE("response_format: a schema with required properties converts") {
    const xllama::ResponseFormatGrammar g = xllama::response_format_grammar(
        R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},)"
        R"("required":["city"]})");
    REQUIRE_MESSAGE(g.error.empty(), g.error);
    CHECK(g.gbnf.find("city") != std::string::npos);
}

TEST_CASE("response_format: an unconvertible schema is an error, not an empty grammar") {
    // An invalid regex is an error at the pin (an unsupported one is only a
    // warning that accepts any string), and so is a $ref to nowhere.
    for (const char* schema :
         {R"({"type":"string","pattern":"^(ab$"})", R"({"$ref":"#/definitions/missing"})"}) {
        CAPTURE(schema);
        const xllama::ResponseFormatGrammar g = xllama::response_format_grammar(schema);
        CHECK_FALSE(g.error.empty());
        CHECK(g.gbnf.empty());
    }
}

TEST_CASE("response_format: a JSON request needs reasoning off") {
    xllama::ReasoningFields none;

    SUBCASE("a model without reasoning goes on unchanged") {
        xllama::ReasoningDecision d = xllama::decide_reasoning("lfm25-350m", none);
        CHECK(xllama::structured_output_reasoning("lfm25-350m", none, d).empty());
        CHECK_FALSE(d.thinking);
    }
    SUBCASE("a model that reasons by default and can stop has it switched off") {
        xllama::ReasoningDecision d = xllama::decide_reasoning("lfm3-1.7b", none);
        REQUIRE(d.thinking);
        CHECK(xllama::structured_output_reasoning("lfm3-1.7b", none, d).empty());
        CHECK_FALSE(d.thinking);
    }
    SUBCASE("a model that always reasons is refused") {
        xllama::ReasoningDecision d = xllama::decide_reasoning("lfm25-1.2b-thinking", none);
        CHECK(xllama::structured_output_reasoning("lfm25-1.2b-thinking", none, d) ==
              "model 'lfm25-1.2b-thinking' always reasons first; structured output is not "
              "available for it");
    }
    SUBCASE("a request that turns reasoning on is refused") {
        xllama::ReasoningFields on;
        on.effort = xllama::ReasoningSwitch::On;
        xllama::ReasoningDecision d = xllama::decide_reasoning("qwen3-4b", on);
        REQUIRE(d.error.empty());
        CHECK(xllama::structured_output_reasoning("qwen3-4b", on, d) ==
              "structured output needs reasoning off");
        xllama::ReasoningFields kwargs;
        kwargs.enable_thinking = xllama::ReasoningSwitch::On;
        d = xllama::decide_reasoning("qwen3-4b", kwargs);
        CHECK(xllama::structured_output_reasoning("qwen3-4b", kwargs, d) ==
              "structured output needs reasoning off");
    }
    SUBCASE("a request that turns reasoning off goes on") {
        xllama::ReasoningFields off;
        off.effort = xllama::ReasoningSwitch::Off;
        xllama::ReasoningDecision d = xllama::decide_reasoning("qwen3-4b", off);
        CHECK(xllama::structured_output_reasoning("qwen3-4b", off, d).empty());
        CHECK_FALSE(d.thinking);
    }
}

TEST_CASE("response_format: the backend refusal names the model") {
    CHECK(xllama::response_format_backend_error("smollm2-360m-cpu-int4")
              .find("'smollm2-360m-cpu-int4'") != std::string::npos);
}

namespace {

llama_token single_token(const llama_vocab* vocab, const std::string& text) {
    llama_token id = 0;
    const int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), &id, 1,
                                 false, false);
    return n == 1 ? id : LLAMA_TOKEN_NULL;
}

// Whether the grammar sampler, in its current state, lets |token| through.
bool allows(llama_sampler* grammar, llama_token token) {
    llama_token_data one{token, 1.0f, 0.0f};
    llama_token_data_array arr{&one, 1, -1, false};
    llama_sampler_apply(grammar, &arr);
    return one.logit > -1e30f;
}

} // namespace

TEST_CASE("response_format grammar: what the sampler accepts first (opt-in: XLLAMA_TOOL_MODEL)") {
    const char* path = std::getenv("XLLAMA_TOOL_MODEL");
    if (!path)
        return;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    xllama::LlamaModelPtr model(llama_model_load_from_file(path, mp));
    REQUIRE(model);
    const llama_vocab* vocab = llama_model_get_vocab(model.get());

    const llama_token brace = single_token(vocab, "{");
    const llama_token close = single_token(vocab, "}");
    const llama_token hello = single_token(vocab, "Hello");
    REQUIRE(brace != LLAMA_TOKEN_NULL);
    REQUIRE(close != LLAMA_TOKEN_NULL);
    REQUIRE(hello != LLAMA_TOKEN_NULL);

    SUBCASE("json_object: no text before the object") {
        const auto g = xllama::response_format_grammar(xllama::kJsonObjectSchema);
        REQUIRE_MESSAGE(g.error.empty(), g.error);
        xllama::GrammarSpec spec;
        spec.gbnf = g.gbnf;
        xllama::LlamaSamplerPtr sampler(xllama::make_grammar_sampler(vocab, spec));
        REQUIRE(sampler);
        CHECK_FALSE(allows(sampler.get(), hello));
        CHECK(allows(sampler.get(), brace));
    }
    SUBCASE("a required key comes before the object can close") {
        const auto g = xllama::response_format_grammar(
            R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})");
        REQUIRE_MESSAGE(g.error.empty(), g.error);
        xllama::GrammarSpec spec;
        spec.gbnf = g.gbnf;
        xllama::LlamaSamplerPtr sampler(xllama::make_grammar_sampler(vocab, spec));
        REQUIRE(sampler);
        REQUIRE(allows(sampler.get(), brace));
        llama_sampler_accept(sampler.get(), brace);
        CHECK_FALSE(allows(sampler.get(), close));
        const llama_token quote = single_token(vocab, "\"");
        if (quote != LLAMA_TOKEN_NULL)
            CHECK(allows(sampler.get(), quote));
    }
}

TEST_CASE("response_format grammar: a plain chat reply is the JSON object, then it ends (opt-in: "
          "XLLAMA_TOOL_MODEL)") {
    // The API's plain-chat path: ChatFormat prompt, the schema's grammar on
    // GenerateParams, nothing else. The reply must parse and stop at the end
    // of the object instead of running to the token cap.
    const char* path = std::getenv("XLLAMA_TOOL_MODEL");
    if (!path)
        return;
    xllama::SessionParams sp;
    sp.model_path = path;
    sp.n_ctx = 2048;
    std::string err;
    auto session = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(session, err);

    const auto g = xllama::response_format_grammar(
        R"({"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"}},)"
        R"("required":["city","country"]})");
    REQUIRE_MESSAGE(g.error.empty(), g.error);
    const xllama::ChatFormat fmt = xllama::chat_format_for(path, false);
    xllama::GenerateParams gp;
    gp.prompt = fmt.render_prompt("You are a helpful assistant.", {},
                                  "Name the capital of Italy and its country.");
    gp.stop_sequences = fmt.stop_sequences;
    gp.n_predict = 160;
    gp.temperature = 0.0f;
    gp.grammar.gbnf = g.gbnf;
    const xllama::InferenceResult r = session->generate(gp);
    REQUIRE_MESSAGE(r.success, r.error_msg);
    MESSAGE("output: " << r.output_text);
    const nlohmann::json reply = nlohmann::json::parse(r.output_text, nullptr, false);
    REQUIRE(reply.is_object());
    CHECK(reply.contains("city"));
    CHECK(reply.contains("country"));
    CHECK(r.n_eval < gp.n_predict);
}
