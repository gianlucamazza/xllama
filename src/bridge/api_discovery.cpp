// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/api_discovery.h"

#include "xllama/api_sampling.h"
#include "xllama/json_utils.h"
#include "xllama/llama_patches.h"
#include "xllama/routing_policy.h"
#include "xllama/withdrawn_models.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <cstdio>

#ifdef XLLAMA_USE_LLAMA
    #include "build-info.h"
    #include "gguf.h"
#endif

namespace xllama {

namespace {

std::string quoted(const std::string& s) {
    return "\"" + json_escape(s) + "\"";
}

// The shortest text that reads back as |f|: 0.9f is written 0.9.
std::string number(float f) {
    char buf[32];
    const auto res = std::to_chars(buf, buf + sizeof(buf), f);
    return std::string(buf, res.ptr);
}

std::string sampling_json(const ResolvedSampling& s) {
    auto source = [](SamplingSource from) { return quoted(sampling_source_name(from)); };
    return "{\"temperature\":" + number(s.temperature) + ",\"top_p\":" + number(s.top_p) +
           ",\"top_k\":" + std::to_string(s.top_k) +
           ",\"repetition_penalty\":" + number(s.repetition_penalty) +
           ",\"source\":{\"temperature\":" + source(s.temperature_source) +
           ",\"top_p\":" + source(s.top_p_source) + ",\"top_k\":" + source(s.top_k_source) +
           ",\"repetition_penalty\":" + source(s.repetition_penalty_source) + "}}";
}

std::string one_decimal(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f", v);
    return buf;
}

const char* boolean(bool b) {
    return b ? "true" : "false";
}

} // namespace

ApiCapabilities build_api_capabilities() {
    ApiCapabilities caps;
#ifdef XLLAMA_USE_LLAMA
    caps.tools = true;
    caps.tools_stream = true;
    caps.embeddings = true;
    caps.ollama_chat = true;       // /api/chat and /api/generate serve GGUF models
    caps.ollama_keep_alive = true; // session_residency.h: the console app wins
    caps.rerank = true;            // #558: rank pooling, a transient job
    caps.reasoning_budget = true;  // #680: the llama.cpp decode loop; per model in /v1/models
    caps.structured_output = true; // #1169: JSON schema grammars on GGUF chat models
#endif
#ifdef XLLAMA_USE_ORT
    caps.images = true;
    caps.transcriptions = true; // Whisper through ORT GenAI (ADR 0016)
#endif
    caps.pull = true;
    caps.delete_trained = true; // #1075: a model trained on this console
    caps.preferences = true;
    caps.training_status = true;
    caps.reasoning_content = true; // #564: JSON, SSE and tool replies
    caps.reasoning_tokens = true;  // #585: the same replies' usage
    caps.cached_tokens = true;     // #595: prompt tokens the KV prefix reuse skipped
    caps.model_sampling = true;    // catalogue "sampling" applies to omitted fields
    caps.chat_context = true;      // options.num_ctx reduces a chat load
    caps.reasoning_control = true; // #648: per model, capabilities.reasoning_control
    caps.catalog = true;           // #658: the trusted catalogue, installed or not
    caps.ollama_show = true;       // #1167: GET /api/version and POST /api/show
    caps.api_token = true;         // #968: api-token.txt, when present, protects the routes
    return caps;
}

std::string build_llama_cpp() {
#ifdef XLLAMA_USE_LLAMA
    return llama_commit();
#else
    return {};
#endif
}

std::string health_json(const std::string& version, const ApiCapabilities& caps,
                        const std::string& llama_cpp, bool token_required) {
    std::string out = "{\"status\":\"ok\",\"service\":\"xllama\",\"version\":" + quoted(version) +
                      ",\"api\":" + std::to_string(kApiContractVersion) + ",\"capabilities\":{";
    out += "\"tools\":" + std::string(boolean(caps.tools));
    out += ",\"tools_stream\":" + std::string(boolean(caps.tools_stream));
    out += ",\"embeddings\":" + std::string(boolean(caps.embeddings));
    out += ",\"images\":" + std::string(boolean(caps.images));
    out += ",\"pull\":" + std::string(boolean(caps.pull));
    out += ",\"preferences\":" + std::string(boolean(caps.preferences));
    out += ",\"training_status\":" + std::string(boolean(caps.training_status));
    out += ",\"reasoning_content\":" + std::string(boolean(caps.reasoning_content));
    out += ",\"reasoning_tokens\":" + std::string(boolean(caps.reasoning_tokens));
    out += ",\"cached_tokens\":" + std::string(boolean(caps.cached_tokens));
    out += ",\"model_sampling\":" + std::string(boolean(caps.model_sampling));
    out += ",\"ollama_chat\":" + std::string(boolean(caps.ollama_chat));
    out += ",\"ollama_keep_alive\":" + std::string(boolean(caps.ollama_keep_alive));
    out += ",\"chat_context\":" + std::string(boolean(caps.chat_context));
    out += ",\"reasoning_control\":" + std::string(boolean(caps.reasoning_control));
    out += ",\"reasoning_budget\":" + std::string(boolean(caps.reasoning_budget));
    out += ",\"catalog\":" + std::string(boolean(caps.catalog));
    out += ",\"transcriptions\":" + std::string(boolean(caps.transcriptions));
    out += ",\"delete\":" + std::string(boolean(caps.delete_trained));
    out += ",\"rerank\":" + std::string(boolean(caps.rerank));
    out += ",\"ollama_show\":" + std::string(boolean(caps.ollama_show));
    out += ",\"api_token\":" + std::string(boolean(caps.api_token));
    // The sampling fields a chat request may set (api_sampling.h, #609); a
    // client sends only these instead of assuming them per version.
    out += "},\"sampling\":[";
    for (std::size_t i = 0; i < kApiSamplingFields.size(); ++i)
        out += std::string(i ? "," : "") + quoted(kApiSamplingFields[i].key);
    out += "]";
    out += ",\"response_formats\":[" + quoted(kTextResponseFormat);
    if (caps.structured_output)
        out += "," + quoted(kJsonObjectResponseFormat) + "," + quoted(kJsonSchemaResponseFormat);
    out += "]";
    out += ",\"token_required\":" + std::string(boolean(token_required));
    if (!llama_cpp.empty()) {
        out += ",\"runtime\":{\"llama_cpp\":" + quoted(llama_cpp) + ",\"patches\":[";
        for (std::size_t i = 0; i < kLlamaPatches.size(); ++i)
            out += std::string(i ? "," : "") + quoted(kLlamaPatches[i]);
        out += "]}";
    }
    out += "}";
    return out;
}

std::string models_list_json(const std::vector<ModelInfo>& models, std::int64_t created) {
    std::string out = "{\"object\":\"list\",\"data\":[";
    for (std::size_t i = 0; i < models.size(); ++i) {
        const ModelInfo& m = models[i];
        if (i)
            out += ',';
        out += "{\"id\":" + quoted(m.id) +
               ",\"object\":\"model\",\"created\":" + std::to_string(created) +
               ",\"owned_by\":\"xllama\"";
        if (m.active)
            out += ",\"active\":true";
        if (!m.display.empty())
            out += ",\"display\":" + quoted(m.display);
        if (!m.model_name.empty())
            out += ",\"model_name\":" + quoted(m.model_name);
        if (!m.maker.empty())
            out += ",\"maker\":" + quoted(m.maker);
        if (!m.kind.empty())
            out += ",\"kind\":" + quoted(m.kind);
        out += ",\"role\":" + quoted(m.role);
        if (m.n_ctx > 0)
            out += ",\"n_ctx\":" + std::to_string(m.n_ctx);
        if (m.has_sampling)
            out += ",\"sampling\":" + sampling_json(m.sampling);
        out += ",\"origin\":" + quoted(m.origin);
        if (m.trained) {
            const TrainedModel& t = *m.trained;
            out += ",\"trained\":{\"base\":" + (t.base.id.empty() ? "null" : quoted(t.base.id)) +
                   ",\"base_source\":" + quoted(t.base.source) + ",\"method\":" + quoted(t.method) +
                   ",\"created\":" + quoted(t.created) +
                   ",\"samples\":" + std::to_string(t.samples) +
                   ",\"adapter\":" + boolean(t.adapter) + "}";
        }

        out += ",\"capabilities\":{\"tools\":" + std::string(boolean(m.tools)) +
               ",\"reasoning\":" + boolean(m.reasoning) +
               ",\"reasoning_control\":" + boolean(m.reasoning_control) +
               ",\"reasoning_budget\":" + boolean(m.reasoning_budget) +
               ",\"embedding\":" + boolean(m.embedding) + ",\"rerank\":" + boolean(m.rerank) +
               ",\"ollama_chat\":" + boolean(m.ollama_chat) +
               ",\"response_format\":" + boolean(m.response_format) + "}}";
    }
    out += "]}";
    return out;
}

bool catalog_lists_entry(const std::string& id, const std::string& kind) {
    return !id.empty() && kind != "diffusion" && !model_id_is_withdrawn(id);
}

std::string catalog_json(const std::vector<CatalogEntryInfo>& entries) {
    std::string out = "{\"object\":\"list\",\"data\":[";
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const CatalogEntryInfo& e = entries[i];
        if (i)
            out += ',';
        out += "{\"id\":" + quoted(e.id) + ",\"display\":" + quoted(e.display);
        if (!e.model_name.empty())
            out += ",\"model_name\":" + quoted(e.model_name);
        if (!e.maker.empty())
            out += ",\"maker\":" + quoted(e.maker);
        out += ",\"kind\":" + quoted(e.kind) + ",\"role\":" + quoted(e.role) +
               ",\"n_ctx\":" + std::to_string(e.n_ctx) +
               ",\"size_bytes\":" + std::to_string(e.size_bytes) +
               ",\"installed\":" + boolean(e.installed) + ",\"pullable\":" + boolean(e.pullable) +
               ",\"recommended\":" + boolean(e.recommended);
        if (!e.suggested_for.empty())
            out += ",\"suggested_for\":" + quoted(e.suggested_for);
        if (e.has_sampling)
            out += ",\"sampling\":" + sampling_json(e.sampling);
        if (e.decode_tps > 0) {
            out += ",\"measured\":{\"hardware\":\"xbox-series-s\",\"decode_tps\":" +
                   one_decimal(e.decode_tps);
            if (e.prefill_tps > 0)
                out += ",\"prefill_tps\":" + one_decimal(e.prefill_tps);
            out += ",\"peak_mib\":" + std::to_string(e.peak_mib) + "}";
        }
        out += ",\"capabilities\":{\"reasoning\":" + std::string(boolean(e.reasoning)) +
               ",\"embedding\":" + boolean(e.embedding) + ",\"rerank\":" + boolean(e.rerank) + "}}";
    }
    out += "]}";
    return out;
}

std::string ollama_version_json(const std::string& package_version) {
    return "{\"version\":" + quoted(package_version) + "}";
}

OllamaShowRequest parse_ollama_show_request(std::string_view body) {
    OllamaShowRequest out;
    const nlohmann::json root = nlohmann::json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (root.is_discarded() || !root.is_object()) {
        out.error = "invalid JSON body";
        return out;
    }
    const char* key = root.contains("model") ? "model" : "name";
    const auto it = root.find(key);
    if (it == root.end() || !it->is_string() || it->get_ref<const std::string&>().empty()) {
        out.error = "missing 'model'";
        return out;
    }
    out.model = it->get<std::string>();
    return out;
}

GgufHeaderInfo gguf_header_info(const std::string& path) {
    GgufHeaderInfo info;
#ifdef XLLAMA_USE_LLAMA
    gguf_init_params params = {};
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), params);
    if (!g)
        return info;
    const int64_t arch = gguf_find_key(g, "general.architecture");
    if (arch >= 0 && gguf_get_kv_type(g, arch) == GGUF_TYPE_STRING) {
        info.architecture = gguf_get_val_str(g, arch);
        const int64_t k = gguf_find_key(g, (info.architecture + ".context_length").c_str());
        if (k >= 0) {
            switch (gguf_get_kv_type(g, k)) {
            case GGUF_TYPE_UINT32:
                info.context_length = gguf_get_val_u32(g, k);
                break;
            case GGUF_TYPE_UINT64:
                info.context_length = gguf_get_val_u64(g, k);
                break;
            case GGUF_TYPE_INT32: {
                const int32_t v = gguf_get_val_i32(g, k);
                info.context_length = v > 0 ? static_cast<std::uint64_t>(v) : 0;
                break;
            }
            case GGUF_TYPE_INT64: {
                const int64_t v = gguf_get_val_i64(g, k);
                info.context_length = v > 0 ? static_cast<std::uint64_t>(v) : 0;
                break;
            }
            default:
                break;
            }
        }
    }
    gguf_free(g);
#else
    (void)path;
#endif
    return info;
}

std::string ollama_show_json(const ModelInfo& m, const GgufHeaderInfo& header) {
    std::vector<const char*> caps;
    if (role_is_chat(m.role) && m.kind != "diffusion")
        caps.push_back("completion");
    if (m.tools)
        caps.push_back("tools");
    if (m.reasoning || m.reasoning_control)
        caps.push_back("thinking");
    if (m.embedding)
        caps.push_back("embedding");
    std::string out = "{\"capabilities\":[";
    for (std::size_t i = 0; i < caps.size(); ++i)
        out += std::string(i ? "," : "") + quoted(caps[i]);
    out += "]";
    const bool gguf = m.kind == "gguf";
    out += gguf ? ",\"details\":{\"format\":\"gguf\"}" : ",\"details\":{}";
    if (gguf) {
        out += ",\"model_info\":{";
        if (!header.architecture.empty()) {
            out += "\"general.architecture\":" + quoted(header.architecture);
            if (header.context_length > 0)
                out += "," + quoted(header.architecture + ".context_length") + ":" +
                       std::to_string(header.context_length);
        }
        out += "}";
    }
    if (m.n_ctx > 0)
        out += ",\"parameters\":" + quoted("num_ctx " + std::to_string(m.n_ctx));
    out += "}";
    return out;
}

} // namespace xllama
