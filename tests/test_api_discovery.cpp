// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "test_tmpdir.h"
#include "xllama/api_discovery.h"
#include "xllama/chat_prompt.h"
#include "xllama/llama_patches.h"
#include "xllama/reasoning_control.h"

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#ifdef XLLAMA_USE_LLAMA
    #include "gguf.h"
#endif

using nlohmann::json;

TEST_CASE("health_json keeps the original fields first and adds version, api, capabilities") {
    xllama::ApiCapabilities caps;
    caps.tools = true;
    caps.images = false;
    const std::string body = xllama::health_json("1.8.1.1805", caps, "d812350");
    CHECK(body.rfind("{\"status\":\"ok\",\"service\":\"xllama\",", 0) == 0);
    const json j = json::parse(body);
    CHECK(j["version"] == "1.8.1.1805");
    CHECK(j["api"] == xllama::kApiContractVersion);
    CHECK(j["capabilities"]["tools"] == true);
    CHECK(j["capabilities"]["images"] == false);
    CHECK(j["capabilities"]["transcriptions"] == false);
    CHECK(j["capabilities"]["reasoning_content"] == false);
    CHECK(j["capabilities"]["reasoning_tokens"] == false);
    CHECK(j["capabilities"]["cached_tokens"] == false);
    CHECK(j["capabilities"]["model_sampling"] == false);
    CHECK(j["capabilities"]["ollama_chat"] == false);
    CHECK(j["capabilities"]["ollama_keep_alive"] == false);
    CHECK(j["capabilities"]["chat_context"] == false);
    CHECK(j["capabilities"]["reasoning_control"] == false);
    CHECK(j["capabilities"]["reasoning_budget"] == false);
    CHECK(j["capabilities"]["catalog"] == false);
    CHECK(j["capabilities"]["delete"] == false);
    CHECK(j["capabilities"]["rerank"] == false);
    CHECK(j["capabilities"]["ollama_show"] == false);
    CHECK(j["capabilities"]["api_token"] == false);
    CHECK(j["capabilities"].size() == 22);
    // The accepted sampling fields, from the same table the request is checked against.
    CHECK(j["sampling"] ==
          json::array({"temperature", "top_p", "top_k", "repetition_penalty", "seed"}));
    CHECK(j["response_formats"] == json::array({"text"}));
    // The pin and every applied patch (#611), so a client can tell which upstream fixes it has.
    CHECK(j["runtime"]["llama_cpp"] == "d812350");
    REQUIRE(j["runtime"]["patches"].size() == xllama::kLlamaPatches.size());
    CHECK(j["runtime"]["patches"][0] == "0001-uwp-appcontainer-guards");
}

TEST_CASE("health_json leaves runtime out of a build without llama.cpp") {
    const json j = json::parse(xllama::health_json("1.9.0.1", xllama::ApiCapabilities{}, ""));
    CHECK_FALSE(j.contains("runtime"));
}

#ifdef XLLAMA_USE_LLAMA
TEST_CASE("build_llama_cpp is the compiled pin's commit, not a build number") {
    const std::string pin = xllama::build_llama_cpp();
    REQUIRE_FALSE(pin.empty());
    CHECK(pin.find_first_not_of("0123456789abcdef") == std::string::npos);
}
#endif

TEST_CASE("build_api_capabilities follows the compiled backends") {
    const xllama::ApiCapabilities caps = xllama::build_api_capabilities();
#ifdef XLLAMA_USE_LLAMA
    CHECK(caps.tools);
    CHECK(caps.embeddings);
#endif
#ifndef XLLAMA_USE_ORT
    CHECK_FALSE(caps.images);
    CHECK_FALSE(caps.transcriptions);
#endif
    CHECK(caps.pull);
    CHECK(caps.reasoning_content);
    CHECK(caps.reasoning_tokens);
    CHECK(caps.cached_tokens);
    CHECK(caps.model_sampling);
    CHECK(caps.chat_context);
    CHECK(caps.reasoning_control);
#ifdef XLLAMA_USE_LLAMA
    CHECK(caps.ollama_chat);
    CHECK(caps.ollama_keep_alive);
    CHECK(caps.rerank);
    CHECK(caps.structured_output);
#else
    CHECK_FALSE(caps.rerank);
    CHECK_FALSE(caps.structured_output);
#endif
    CHECK(caps.catalog);
    CHECK(caps.delete_trained);
    CHECK(caps.ollama_show);
    CHECK(caps.api_token);
}

TEST_CASE("catalog_lists_entry leaves out withdrawn ids and diffusion assets") {
    CHECK(xllama::catalog_lists_entry("lfm25-350m", "gguf"));
    CHECK(xllama::catalog_lists_entry("smollm2-360m-cpu-int4", "ort-genai"));
    CHECK(xllama::catalog_lists_entry("embed-bge-m3", "gguf"));
    CHECK_FALSE(xllama::catalog_lists_entry("qwen25-coder-3b", "gguf"));
    CHECK_FALSE(xllama::catalog_lists_entry("sd-turbo", "diffusion"));
    CHECK_FALSE(xllama::catalog_lists_entry("", "gguf"));
}

TEST_CASE("catalog_json lists downloadable entries with size, install and pull state") {
    xllama::CatalogEntryInfo chat;
    chat.id = "lfm25-1.2b-thinking";
    chat.display = "LFM2.5 1.2B Thinking";
    chat.kind = "gguf";
    chat.n_ctx = 4096;
    chat.size_bytes = 5000000000ULL; // past 32 bits: a whole number, not a float
    chat.installed = true;
    chat.pullable = true;
    chat.reasoning = true;
    chat.recommended = true;
    chat.suggested_for = "balanced_chat";
    chat.decode_tps = 36.74;
    chat.prefill_tps = 130.4;
    chat.peak_mib = 811;
    xllama::SamplingOverrides card;
    card.temperature = 0.05f;
    chat.has_sampling = true;
    chat.sampling = xllama::resolve_sampling(card);
    xllama::CatalogEntryInfo embed;
    embed.id = "embed-bge-m3";
    embed.display = "BGE-M3";
    embed.kind = "gguf";
    embed.role = "embedding";
    embed.n_ctx = 8192;
    embed.embedding = true;
    const std::string body = xllama::catalog_json({chat, embed});
    const json j = json::parse(body);
    CHECK(j["object"] == "list");
    REQUIRE(j["data"].size() == 2);
    const json& a = j["data"][0];
    CHECK(a["id"] == "lfm25-1.2b-thinking");
    CHECK(a["display"] == "LFM2.5 1.2B Thinking");
    CHECK(a["kind"] == "gguf");
    CHECK(a["role"] == "");
    CHECK(a["n_ctx"] == 4096);
    CHECK(body.find("\"size_bytes\":5000000000,") != std::string::npos);
    CHECK(a["size_bytes"].get<std::uint64_t>() == 5000000000ULL);
    CHECK(a["installed"] == true);
    CHECK(a["pullable"] == true);
    CHECK(a["recommended"] == true);
    CHECK(a["suggested_for"] == "balanced_chat");
    CHECK(body.find("\"decode_tps\":36.7,") != std::string::npos);
    CHECK(a["measured"] == json({{"hardware", "xbox-series-s"},
                                 {"decode_tps", 36.7},
                                 {"prefill_tps", 130.4},
                                 {"peak_mib", 811}}));
    CHECK(a["capabilities"] ==
          json({{"reasoning", true}, {"embedding", false}, {"rerank", false}}));
    // The same sampling object /v1/models reports, sources included.
    CHECK(a["sampling"]["temperature"].get<double>() == doctest::Approx(0.05));
    CHECK(a["sampling"]["source"]["temperature"] == "model");
    CHECK(a["sampling"]["source"]["top_k"] == "default");
    // Not an OpenAI model object: a catalogue entry is not a servable model.
    CHECK_FALSE(a.contains("object"));
    const json& b = j["data"][1];
    CHECK(b["role"] == "embedding");
    CHECK(b["size_bytes"] == 0);
    CHECK(b["installed"] == false);
    CHECK(b["pullable"] == false);
    CHECK(b["recommended"] == false);
    CHECK_FALSE(b.contains("suggested_for"));
    CHECK_FALSE(b.contains("measured"));
    CHECK_FALSE(b.contains("sampling"));
    CHECK(b["capabilities"]["embedding"] == true);
    CHECK(b["capabilities"]["rerank"] == false);
    CHECK(json::parse(xllama::catalog_json({})) ==
          json({{"object", "list"}, {"data", json::array()}}));
}

TEST_CASE("models_list_json is an OpenAI list with xllama's per-model fields") {
    xllama::ModelInfo chat;
    chat.id = "lfm25-1.2b-instruct";
    chat.display = "LFM2.5 1.2B \"Instruct\"";
    chat.kind = "gguf";
    chat.n_ctx = 4096;
    chat.active = true;
    chat.tools = true;
    chat.ollama_chat = true;
    xllama::SamplingOverrides card;
    card.temperature = 0.1f;
    card.top_k = 50;
    chat.has_sampling = true;
    chat.sampling = xllama::resolve_sampling(card);
    xllama::ModelInfo raw;
    raw.id = "C:\\models\\x.gguf"; // a model.txt path outside the catalogue
    const json j = json::parse(xllama::models_list_json({chat, raw}, 1700000000));
    CHECK(j["object"] == "list");
    REQUIRE(j["data"].size() == 2);
    const json& a = j["data"][0];
    CHECK(a["id"] == "lfm25-1.2b-instruct");
    CHECK(a["object"] == "model");
    CHECK(a["created"] == 1700000000);
    CHECK(a["owned_by"] == "xllama");
    CHECK(a["active"] == true);
    CHECK(a["display"] == "LFM2.5 1.2B \"Instruct\"");
    CHECK(a["kind"] == "gguf");
    CHECK(a["role"] == "");
    CHECK(a["n_ctx"] == 4096);
    CHECK(a["capabilities"]["tools"] == true);
    CHECK(a["capabilities"]["reasoning"] == false);
    CHECK(a["capabilities"]["reasoning_control"] == false);
    CHECK(a["capabilities"]["reasoning_budget"] == false);
    CHECK(a["capabilities"]["ollama_chat"] == true);
    // The values a request that sets none of them gets, written as short decimals.
    const json& s = a["sampling"];
    CHECK(a.dump().find("\"temperature\":0.1,") != std::string::npos);
    CHECK(s["temperature"].get<double>() == doctest::Approx(0.1));
    CHECK(s["top_p"].get<double>() == doctest::Approx(xllama::sampling_defaults::kTopP));
    CHECK(s["top_k"] == 50);
    CHECK(s["repetition_penalty"].get<double>() ==
          doctest::Approx(xllama::sampling_defaults::kRepetitionPenalty));
    CHECK(s["source"] == json({{"temperature", "model"},
                               {"top_p", "default"},
                               {"top_k", "model"},
                               {"repetition_penalty", "default"}}));
    const json& b = j["data"][1];
    CHECK(b["id"] == "C:\\models\\x.gguf");
    CHECK_FALSE(b.contains("active"));
    CHECK_FALSE(b.contains("display"));
    CHECK_FALSE(b.contains("n_ctx"));
    CHECK_FALSE(b.contains("sampling"));
    CHECK(b["capabilities"]["tools"] == false);
    CHECK(b["capabilities"]["ollama_chat"] == false);
    CHECK(b["origin"] == "custom");
    CHECK_FALSE(b.contains("trained"));
}

TEST_CASE("models_list_json says where each model comes from, and what a trained one is from") {
    xllama::ModelInfo cat;
    cat.id = "lfm25-350m";
    cat.origin = "catalogue";
    xllama::ModelInfo mine;
    mine.id = "personalized";
    mine.origin = "trained";
    xllama::TrainedModel t;
    t.id = "personalized";
    t.base.id = "lfm25-350m";
    t.base.source = "catalogue";
    t.method = "partial_ft";
    t.created = "2026-12-01T21:00:00Z";
    t.samples = 12;
    mine.trained = t;
    xllama::ModelInfo uploaded_base = mine;
    uploaded_base.id = "from-file";
    uploaded_base.trained->base.id.clear();
    uploaded_base.trained->base.source = "hf:HuggingFaceTB/SmolLM2-360M-Instruct";
    xllama::ModelInfo lora = mine;
    lora.id = "coach-lora";
    lora.trained->adapter = true;
    const json j =
        json::parse(xllama::models_list_json({cat, mine, uploaded_base, lora}, 1700000000));
    CHECK(j["data"][0]["origin"] == "catalogue");
    CHECK_FALSE(j["data"][0].contains("trained"));
    CHECK(j["data"][1]["origin"] == "trained");
    CHECK(j["data"][1]["trained"] == json({{"base", "lfm25-350m"},
                                           {"base_source", "catalogue"},
                                           {"method", "partial_ft"},
                                           {"created", "2026-12-01T21:00:00Z"},
                                           {"samples", 12},
                                           {"adapter", false}}));
    CHECK(j["data"][2]["trained"]["base"].is_null());
    CHECK(j["data"][2]["trained"]["base_source"] == "hf:HuggingFaceTB/SmolLM2-360M-Instruct");
    CHECK(j["data"][3]["trained"]["adapter"] == true);
}

// #648: each chat model says whether a request may switch its reasoning; the
// value is the policy's, never a list kept here.
TEST_CASE("models_list_json reports capabilities.reasoning_control from the policy") {
    std::vector<xllama::ModelInfo> models;
    for (const char* id : {"qwen3-4b", "lfm25-8b-a1b", "lfm25-350m"}) {
        xllama::ModelInfo m;
        m.id = id;
        m.kind = "gguf";
        m.reasoning = xllama::model_is_thinking(id);
        m.reasoning_control = xllama::model_supports_reasoning_control(id);
        m.reasoning_budget = xllama::model_supports_reasoning_budget(id); // #680
        models.push_back(std::move(m));
    }
    const json j = json::parse(xllama::models_list_json(models, 0));
    REQUIRE(j["data"].size() == 3);
    const auto caps = [&](std::size_t i) { return j["data"][i]["capabilities"]; };
    CHECK(caps(0)["reasoning"] == false);
    CHECK(caps(0)["reasoning_control"] == true);
    CHECK(caps(1)["reasoning"] == true);
    CHECK(caps(1)["reasoning_control"] == false);
    CHECK(caps(2)["reasoning"] == false);
    CHECK(caps(2)["reasoning_control"] == false);
    CHECK(caps(0).size() == 8);
    // #680: a budget where the model reasons in <think>, switchable or not.
    CHECK(caps(0)["reasoning_budget"] == true);
    CHECK(caps(1)["reasoning_budget"] == true);
    CHECK(caps(2)["reasoning_budget"] == false);
    CHECK(caps(0)["response_format"] == false); // not set by this fixture
}

// #1169: the three response formats when the build constrains replies with a
// grammar, "text" alone otherwise; per model, capabilities.response_format.
TEST_CASE("health_json and models_list_json report structured output") {
    xllama::ApiCapabilities caps;
    CHECK(json::parse(xllama::health_json("1", caps, ""))["response_formats"] ==
          json::array({"text"}));
    caps.structured_output = true;
    CHECK(json::parse(xllama::health_json("1", caps, ""))["response_formats"] ==
          json::array({"text", "json_object", "json_schema"}));
    // It is a response format list, not a new capability key.
    CHECK(json::parse(xllama::health_json("1", caps, ""))["capabilities"].size() ==
          json::parse(xllama::health_json("1", xllama::ApiCapabilities{}, ""))["capabilities"]
              .size());

    xllama::ModelInfo m;
    m.id = "lfm25-350m";
    m.kind = "gguf";
    m.response_format = true;
    const json j = json::parse(xllama::models_list_json({m}, 0));
    CHECK(j["data"][0]["capabilities"]["response_format"] == true);
}

TEST_CASE("discovery reports a model's bare name and maker beside display, when known") {
    // `display` carries packaging details ("… (GGUF · CPU · 3.57 GB, experimental)").
    // A client that tells the model its own name needs the name alone (#961).
    xllama::ModelInfo known;
    known.id = "lfm25-8b-a1b";
    known.display = "LFM2.5 8B-A1B MoE (GGUF · CPU · 3.57 GB, experimental)";
    known.model_name = "LFM2.5 8B-A1B";
    known.maker = "Liquid AI";
    xllama::ModelInfo unknown;
    unknown.id = "C:\\models\\x.gguf";
    const json models = json::parse(xllama::models_list_json({known, unknown}, 1));
    CHECK(models["data"][0]["display"] == known.display);
    CHECK(models["data"][0]["model_name"] == "LFM2.5 8B-A1B");
    CHECK(models["data"][0]["maker"] == "Liquid AI");
    CHECK_FALSE(models["data"][1].contains("model_name"));
    CHECK_FALSE(models["data"][1].contains("maker"));

    xllama::CatalogEntryInfo entry;
    entry.id = "gemma4-e2b";
    entry.display = "Gemma 4 E2B (GGUF · CPU · 2.45 GB, advanced)";
    entry.kind = "gguf";
    entry.model_name = "Gemma 4 E2B";
    entry.maker = "Google DeepMind";
    xllama::CatalogEntryInfo bare;
    bare.id = "x";
    bare.display = "X";
    bare.kind = "gguf";
    const json catalog = json::parse(xllama::catalog_json({entry, bare}));
    CHECK(catalog["data"][0]["display"] == entry.display);
    CHECK(catalog["data"][0]["model_name"] == "Gemma 4 E2B");
    CHECK(catalog["data"][0]["maker"] == "Google DeepMind");
    CHECK_FALSE(catalog["data"][1].contains("model_name"));
    CHECK_FALSE(catalog["data"][1].contains("maker"));
    // One of the two alone is reported as it is.
    known.maker.clear();
    const json partial = json::parse(xllama::models_list_json({known}, 1));
    CHECK(partial["data"][0]["model_name"] == "LFM2.5 8B-A1B");
    CHECK_FALSE(partial["data"][0].contains("maker"));
}

TEST_CASE("a reranker reports capabilities.rerank in /v1/models and /api/catalog (#558)") {
    xllama::ModelInfo model;
    model.id = "rerank-bge-v2-m3";
    model.kind = "gguf";
    model.role = "rerank";
    model.rerank = true;
    const json m = json::parse(xllama::models_list_json({model}, 1))["data"][0];
    CHECK(m["role"] == "rerank");
    CHECK(m["capabilities"]["rerank"] == true);
    CHECK(m["capabilities"]["embedding"] == false);
    CHECK_FALSE(m.contains("sampling"));

    xllama::CatalogEntryInfo entry;
    entry.id = "rerank-bge-v2-m3";
    entry.kind = "gguf";
    entry.role = "rerank";
    entry.rerank = true;
    const json c = json::parse(xllama::catalog_json({entry}))["data"][0];
    CHECK(c["capabilities"] ==
          json({{"reasoning", false}, {"embedding", false}, {"rerank", true}}));
}

TEST_CASE("ollama_version_json reports the package version, not an Ollama version") {
    const json j = json::parse(xllama::ollama_version_json("1.13.0.3683"));
    CHECK(j == json({{"version", "1.13.0.3683"}}));
}

TEST_CASE("parse_ollama_show_request takes model, else the legacy name") {
    CHECK(xllama::parse_ollama_show_request(R"({"model":"lfm25-350m"})").model == "lfm25-350m");
    CHECK(xllama::parse_ollama_show_request(R"({"name":"lfm25-350m","verbose":true})").model ==
          "lfm25-350m");
    // "model" wins when both are present, even if it is invalid.
    CHECK_FALSE(
        xllama::parse_ollama_show_request(R"({"model":7,"name":"lfm25-350m"})").error.empty());
    for (const char* bad : {"", "{", "[]", R"({})", R"({"model":""})", R"({"model":null})"}) {
        CAPTURE(bad);
        const auto r = xllama::parse_ollama_show_request(bad);
        CHECK_FALSE(r.error.empty());
        CHECK(r.model.empty());
    }
}

TEST_CASE("ollama_show_json lists only the capabilities a model has") {
    xllama::ModelInfo chat;
    chat.id = "lfm25-350m";
    chat.kind = "gguf";
    chat.role = "chat";
    chat.tools = true;
    json j = json::parse(xllama::ollama_show_json(chat, {}));
    CHECK(j["capabilities"] == json::array({"completion", "tools"}));
    CHECK(j["details"] == json({{"format", "gguf"}}));

    xllama::ModelInfo thinker = chat;
    thinker.tools = false;
    thinker.reasoning_control = true;
    CHECK(json::parse(xllama::ollama_show_json(thinker, {}))["capabilities"] ==
          json::array({"completion", "thinking"}));

    xllama::ModelInfo embed;
    embed.kind = "gguf";
    embed.role = "embedding";
    embed.embedding = true;
    CHECK(json::parse(xllama::ollama_show_json(embed, {}))["capabilities"] ==
          json::array({"embedding"}));

    xllama::ModelInfo rerank;
    rerank.kind = "gguf";
    rerank.role = "rerank";
    rerank.rerank = true;
    CHECK(json::parse(xllama::ollama_show_json(rerank, {}))["capabilities"] == json::array());

    xllama::ModelInfo image;
    image.kind = "diffusion";
    image.role = "image";
    CHECK(json::parse(xllama::ollama_show_json(image, {}))["capabilities"] == json::array());

    xllama::ModelInfo onnx;
    onnx.kind = "ort-genai";
    onnx.role = "chat";
    j = json::parse(xllama::ollama_show_json(onnx, {}));
    CHECK(j["details"] == json::object());
    CHECK_FALSE(j.contains("model_info"));
    for (const char* absent : {"modelfile", "template", "license", "system", "modified_at"})
        CHECK_FALSE(j.contains(absent));
}

TEST_CASE("ollama_show_json omits model_info keys it cannot read") {
    xllama::ModelInfo m;
    m.kind = "gguf";
    m.role = "chat";
    CHECK(json::parse(xllama::ollama_show_json(m, {}))["model_info"] == json::object());
    xllama::GgufHeaderInfo arch_only;
    arch_only.architecture = "lfm2";
    CHECK(json::parse(xllama::ollama_show_json(m, arch_only))["model_info"] ==
          json({{"general.architecture", "lfm2"}}));
    xllama::GgufHeaderInfo full;
    full.architecture = "lfm2";
    full.context_length = 128000;
    CHECK(json::parse(xllama::ollama_show_json(m, full))["model_info"] ==
          json({{"general.architecture", "lfm2"}, {"lfm2.context_length", 128000}}));
}

TEST_CASE("ollama_show_json parameters carries num_ctx from the session context") {
    xllama::ModelInfo m;
    m.kind = "gguf";
    m.role = "chat";
    CHECK_FALSE(json::parse(xllama::ollama_show_json(m, {})).contains("parameters"));
    m.n_ctx = 4096;
    CHECK(json::parse(xllama::ollama_show_json(m, {}))["parameters"] == "num_ctx 4096");
}

TEST_CASE("gguf_header_info reads the architecture and trained context, else nothing") {
    const TestTmpDir tmp;
    CHECK(xllama::gguf_header_info((tmp.path / "missing.gguf").string()).architecture.empty());
#ifdef XLLAMA_USE_LLAMA
    const auto write = [&](const char* name, bool with_ctx) {
        gguf_context* g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "lfm2");
        if (with_ctx)
            gguf_set_val_u32(g, "lfm2.context_length", 128000);
        const std::string path = (tmp.path / name).string();
        const bool ok = gguf_write_to_file(g, path.c_str(), /*only_meta=*/true);
        gguf_free(g);
        REQUIRE(ok);
        return path;
    };
    const auto full = xllama::gguf_header_info(write("full.gguf", true));
    CHECK(full.architecture == "lfm2");
    CHECK(full.context_length == 128000);
    const auto bare = xllama::gguf_header_info(write("bare.gguf", false));
    CHECK(bare.architecture == "lfm2");
    CHECK(bare.context_length == 0);
#endif
}
