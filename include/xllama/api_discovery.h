// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// What the LAN API tells a client before it sends a request: GET /health
// (build version, contract version, the routes this build serves) and the
// per-model fields of GET /v1/models (context, kind, role, capabilities), and
// GET /api/catalog (the trusted catalogue a client may download from).
// WinRT-free so the shapes are host-tested; uwp/api-server.cpp fills the
// values from the package identity and the catalogue.
#pragma once

#include "xllama/model_sampling.h"
#include "xllama/trained_model.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// Bumped when a documented response shape or status mapping changes in a way
// a client must branch on (docs/api-endpoint.md, Discovery).
inline constexpr int kApiContractVersion = 1;

// Routes and response features this build serves.
struct ApiCapabilities {
    bool tools = false;             // tool proposals on /v1/chat/completions
    bool tools_stream = false;      // the same, with "stream": true
    bool embeddings = false;        // /api/embed, /api/embeddings, /v1/embeddings
    bool images = false;            // /v1/images/generations
    bool pull = false;              // /api/pull
    bool delete_trained = false;    // "delete": DELETE /api/delete (trained models only)
    bool preferences = false;       // /v1/preferences
    bool training_status = false;   // /v1/training/status
    bool reasoning_content = false; // message.reasoning_content on chat replies
    bool reasoning_tokens = false;  // usage.completion_tokens_details.reasoning_tokens
    bool cached_tokens = false;     // usage.prompt_tokens_details.cached_tokens
    bool model_sampling = false;    // /v1/models "sampling"; omitted fields take it
    bool ollama_chat = false;       // native /api/chat and /api/generate (api_ollama.h)
    bool ollama_keep_alive = false; // keep_alive preload, lease and unload; GET /api/ps
    bool chat_context = false;      // options.num_ctx on chat requests (reduction only)
    bool reasoning_control = false; // reasoning_effort / enable_thinking / think (#648)
    bool reasoning_budget = false;  // reasoning_budget_tokens on chat (#680; GGUF, per model)
    bool catalog = false;           // /api/catalog
    bool transcriptions = false;    // /v1/audio/transcriptions (ADR 0016)
    bool rerank = false;            // /v1/rerank (#558)
    bool ollama_show = false;       // GET /api/version and POST /api/show (#1167)
    // response_format json_object / json_schema and Ollama `format` (#1169):
    // /health lists the three response_formats instead of "text" alone.
    bool structured_output = false;
    bool api_token = false; // LocalState\api-token.txt is enforced (#968, api_auth.h)
};

// The capabilities of the compiled build: GGUF paths need XLLAMA_USE_LLAMA,
// images and transcriptions need ORT GenAI (XLLAMA_USE_ORT). Rerank runs
// through llama.cpp rank pooling (XLLAMA_USE_LLAMA).
ApiCapabilities build_api_capabilities();

// The llama.cpp commit this build compiles (common/build-info.h); empty
// without XLLAMA_USE_LLAMA. Only the commit: the build number counts the
// submodule's history, and a shallow checkout (CI) has one commit, so
// llama_build_info() reads "b1-<commit>" whatever the pin.
std::string build_llama_cpp();

// {"status":"ok","service":"xllama","version":…,"api":…,"capabilities":{…},
//  "sampling":[…],"runtime":{"llama_cpp":…,"patches":[…]}}. The first two
// fields are the original body and stay first. "sampling" lists the chat
// fields of api_sampling.h (#609). "runtime" (#611) names the llama.cpp pin
// and the patches applied to it (llama_patches.h); it is left out when
// |llama_cpp| is empty (a build without llama.cpp). "token_required" (#968)
// says whether routes other than discovery need the API token now.
std::string health_json(const std::string& version, const ApiCapabilities& caps,
                        const std::string& llama_cpp, bool token_required = false);

struct ModelInfo {
    std::string id;
    std::string display;            // catalogue display name; empty when not catalogued
    std::string model_name;         // the model as its card names it; empty when unknown
    std::string maker;              // who trained it; empty when unknown
    std::string kind;               // "gguf", "ort-genai" or "diffusion"; empty when unknown
    std::string role;               // catalogue role (routing_policy.h role_is_*)
    int n_ctx = 0;                  // context the session uses (resident one, else catalogue)
    bool active = false;            // the resident session's model
    bool tools = false;             // its chat template renders a tool schema
    bool reasoning = false;         // reasons by default (model_is_thinking)
    bool reasoning_control = false; // a request may switch it (model_supports_reasoning_control)
    bool reasoning_budget = false;  // a GGUF chat model that takes reasoning_budget_tokens (#680)
    bool embedding = false;
    bool rerank = false;      // role_is_rerank(role): /v1/rerank serves it
    bool ollama_chat = false; // /api/chat and /api/generate serve it (ollama_chat_model)
    // A JSON response format can constrain its replies: a GGUF chat model (#1169).
    bool response_format = false;
    // The sampling a request that sets none of the fields gets, and where each
    // value came from (model_sampling.h). Written for chat models only.
    bool has_sampling = false;
    ResolvedSampling sampling;
    // Where the model comes from: "catalogue" (downloaded from the signed
    // catalogue), "override" (the operator's LocalState manifest), "trained"
    // (trained on this console, trained_model.h) or "custom" (files the
    // catalogue does not describe).
    std::string origin = "custom";
    // Trained models only: what provenance.json says.
    std::optional<TrainedModel> trained;
};

// OpenAI {"object":"list","data":[…]}: id/object/created/owned_by first,
// then xllama's non-standard fields (clients ignore unknown keys). "display" is
// the catalogue label with its packaging details; "model_name" and "maker" are
// the bare name and the trainer from the model card, present only when the
// catalogue states them. A chat
// model's "sampling" is {"temperature":…,"top_p":…,"top_k":…,
// "repetition_penalty":…,"source":{<field>:"default"|"model"}}. "origin"
// is always present; a trained model adds "trained":{"base":<catalogue id or
// null>,"base_source":…,"method":…,"created":…,"samples":…,"adapter":<bool>}
// (adapter: a LoRA applied at load to the base catalogue model).
std::string models_list_json(const std::vector<ModelInfo>& models, std::int64_t created);

// GET /api/catalog lists a bundled catalogue entry unless its id is withdrawn
// (withdrawn_models.h) or it is a diffusion asset, which the image dialog owns
// and /api/pull never fetches.
bool catalog_lists_entry(const std::string& id, const std::string& kind);

// One entry of the package's trusted catalogue. /v1/models stays "servable"
// (on the console now); /api/catalog is "downloadable".
struct CatalogEntryInfo {
    std::string id;
    std::string display;
    std::string model_name; // as in ModelInfo; empty when unknown
    std::string maker;
    std::string kind;             // "gguf" or "ort-genai"
    std::string role;             // catalogue role (routing_policy.h role_is_*)
    int n_ctx = 0;                // what a session of this entry opens with (catalogue_n_ctx)
    std::uint64_t size_bytes = 0; // sum of files[].approx_bytes; 0 when unknown
    bool installed = false;       // /v1/models lists it
    bool pullable = false;        // POST /api/pull passes its catalogue checks
    bool reasoning = false;       // model_is_thinking(id)
    bool embedding = false;       // role_is_embedding(role)
    bool rerank = false;          // role_is_rerank(role)
    // Chat models only, as in ModelInfo: the sampling a request that sets
    // none of the fields gets once the model is installed.
    bool has_sampling = false;
    ResolvedSampling sampling;
    // The catalogue's recommended chat model (model_recommendation.h).
    bool recommended = false;
    std::string suggested_for;
    // Catalogue `measured` figures, Series S; decode_tps 0 = not measured.
    double decode_tps = 0;
    double prefill_tps = 0;
    int peak_mib = 0;
};

// Ollama GET /api/version (#1167): {"version":<package version>}, the string
// /health reports. It is xllama's package version, never an Ollama version.
std::string ollama_version_json(const std::string& package_version);

// The model POST /api/show asks about: "model", or the legacy "name" when
// "model" is absent. A non-empty |error| is 400: invalid JSON, a body that is
// not an object, or a missing, empty or non-string id. "verbose" is ignored.
struct OllamaShowRequest {
    std::string model;
    std::string error;
};
OllamaShowRequest parse_ollama_show_request(std::string_view body);

// What /api/show reports from a GGUF header, read without tensors. An empty
// |architecture| or a 0 |context_length| was not readable and is omitted.
struct GgufHeaderInfo {
    std::string architecture;         // general.architecture
    std::uint64_t context_length = 0; // <architecture>.context_length (trained context)
};
// Reads |path|'s header; all fields empty in a build without llama.cpp or
// when the file is not a readable GGUF.
GgufHeaderInfo gguf_header_info(const std::string& path);

// POST /api/show reply for a model /api/tags lists, only these fields:
//  "capabilities": "completion" (a chat model, not an image model), "tools", "thinking" (reasons
//    by default or on request), "embedding", each only when |m| has it;
//  "details": {"format":"gguf"} for a GGUF model, else {};
//  "model_info" (GGUF only): "general.architecture" and
//    "<arch>.context_length", each only when |header| has it;
//  "parameters": "num_ctx <n>" with the session context of /v1/models, when
//    known.
// No modelfile, template, license, system or modified_at.
std::string ollama_show_json(const ModelInfo& m, const GgufHeaderInfo& header);

// {"object":"list","data":[{"id":…,"display":…,"kind":…,"role":…,"n_ctx":…,
//  "size_bytes":…,"installed":…,"pullable":…,"recommended":…,"sampling":{…},
//  "measured":{"hardware":"xbox-series-s","decode_tps":…,"prefill_tps":…,
//  "peak_mib":…},"capabilities":{"reasoning":…,"embedding":…,"rerank":…}}]}. "sampling"
// has the /v1/models shape and is absent for an embedding model. "measured"
// is absent when the catalogue has no figures, and "prefill_tps" when the row
// has none. "capabilities" holds only what is known without the file: no
// "tools", which reads the GGUF.
std::string catalog_json(const std::vector<CatalogEntryInfo>& entries);

} // namespace xllama
