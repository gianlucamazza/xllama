// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include "xllama/withdrawn_models.h"

#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace xllama {

struct PullModelDescriptor {
    std::string name;
    std::string kind;
    std::string role;
    std::string source_url;
    bool trusted_catalogue = false;
    std::vector<std::string> sha256_pins;
};

inline std::string resolve_pull_model_name(const std::string& name) {
    if (name == "bge-m3")
        return "embed-bge-m3";
    if (name == "nomic-embed-text-v2-moe")
        return "embed-nomic-v2-moe";
    if (name == "qwen3-embedding:4b")
        return "embed-qwen3-4b";
    return name;
}

inline bool valid_pull_sha256(const std::string& pin) {
    if (pin.size() != 64)
        return false;
    for (const char c : pin) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            return false;
    }
    return true;
}

inline bool api_pull_model_allowed(const PullModelDescriptor& model) {
    if (!model.trusted_catalogue || model.name.empty() ||
        model.source_url.rfind("https://", 0) != 0 || model.sha256_pins.empty())
        return false;
    if (model.kind != "gguf" && model.kind != "ort-genai")
        return false;
    if (model.role == "diffusion" || model.role == "image")
        return false;
    if (model.role == "embedding" && model.kind != "gguf")
        return false;
    // Whisper runs through ORT GenAI only (ADR 0016); the route that serves it,
    // POST /v1/audio/transcriptions, ships in the same change (#912).
    if (model.role == "transcription" && model.kind != "ort-genai")
        return false;
    // A reranker runs through llama.cpp rank pooling only (#558).
    if (model.role == "rerank" && model.kind != "gguf")
        return false;
    // Defence in depth: /api/pull reads the bundled list today; the same
    // withdrawn list is dropped from LocalState overrides in LoadModelManifest.
    if (model_id_is_withdrawn(model.name))
        return false;
    if (!model.role.empty() && model.role != "coding" && model.role != "embedding" &&
        model.role != "transcription" && model.role != "rerank")
        return false;
    for (const auto& pin : model.sha256_pins) {
        if (!valid_pull_sha256(pin))
            return false;
    }
    return true;
}

// Whether a completed pull loads the model into the resident session. A
// transcription model (ADR 0016 §3) and a reranker (#558) are transient jobs:
// each request loads and frees them, so the pull ends at the download and the
// chat model stays.
inline bool api_pull_loads_session(const std::string& role) {
    return role != "transcription" && role != "rerank";
}

class ApiPullGate {
  public:
    std::unique_lock<std::mutex> try_acquire() {
        return std::unique_lock<std::mutex>(m_mutex, std::try_to_lock);
    }

  private:
    std::mutex m_mutex;
};

} // namespace xllama
