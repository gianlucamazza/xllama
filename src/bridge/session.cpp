// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// xllama::Session — persistent model session for multi-turn applications.
// ORT GenAI path (UWP): model + tokenizer loaded once, reused per generate().
// llama.cpp path (Linux): model kept alive; context rebuilt per generate().

// Backends live in session_ort.cpp and session_llama.cpp; this file holds
// the public factory that dispatches between them.

#include "xllama/session.h"
#include "xllama/chat_prompt.h"
#include "xllama/context_shift.h"
#include "xllama/inference_params.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/prefix_snapshot.h"
#include "xllama/prompt_budget.h"
#include "xllama/routing_policy.h"
#include "xllama/session_hub.h"
#include "xllama/utf8_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <new>
#include <optional>
#include <string>

#include "session_backend.h"

#include <atomic>

// ---------------------------------------------------------------------------
// Public factory: dispatch to the compiled backend(s).
// ---------------------------------------------------------------------------
namespace xllama {

namespace {
// Process-wide so an epoch is never reused by a later Session instance.
std::atomic<uint64_t> g_next_kv_epoch{1};
} // namespace

Session::Session() : m_kv_epoch(g_next_kv_epoch.fetch_add(1, std::memory_order_relaxed)) {}

void Session::touch_kv() {
    m_kv_epoch = g_next_kv_epoch.fetch_add(1, std::memory_order_relaxed);
}

Backend Session::backend_for(const SessionParams& sp) {
#if defined(XLLAMA_USE_ORT) && defined(XLLAMA_USE_LLAMA)
    if (sp.backend != Backend::Auto)
        return sp.backend;
    // Bare catalogue IDs can resolve to a directory containing a GGUF.
    return model_uses_llama_backend(sp.model_path) ? Backend::LlamaCpp : Backend::OrtGenAI;
#elif defined(XLLAMA_USE_ORT)
    (void)sp;
    return Backend::OrtGenAI;
#else // XLLAMA_USE_LLAMA
    (void)sp;
    return Backend::LlamaCpp;
#endif
}

std::optional<SessionMemory> Session::estimate_memory(const SessionParams& sp, std::string* err) {
#if defined(XLLAMA_USE_LLAMA)
    if (backend_for(sp) == Backend::LlamaCpp)
        return detail::estimate_llama(sp, err);
#endif
    if (err)
        *err = "memory estimate is available for GGUF sessions only";
    return std::nullopt;
}

std::unique_ptr<Session> Session::create(const SessionParams& sp, std::string* err) {
#if defined(XLLAMA_USE_ORT) && defined(XLLAMA_USE_LLAMA)
    return backend_for(sp) == Backend::LlamaCpp ? detail::create_llama(sp, err)
                                                : detail::create_ort(sp, err);
#elif defined(XLLAMA_USE_ORT)
    return detail::create_ort(sp, err);
#else // XLLAMA_USE_LLAMA
    return detail::create_llama(sp, err);
#endif
}

SessionHub& session_hub() {
    static SessionHub hub;
    return hub;
}

} // namespace xllama
