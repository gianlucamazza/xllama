// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Consolidated ORT GenAI decode loop. Replaces the two near-identical loops
// in run_inference_ort (inference.cpp:317–349) and OrtSession::run_decode
// (session.cpp:138–190).
//
// Key fix: the stateless path (run_inference_ort) now checks stop sequences
// just like the chat path — previously it silently ignored them.
//
// Header-only, WinRT-free by design (declares OgaGenerator* / OgaTokenizerStream*
// raw pointers; callers create/destroy the objects). Host-testable with mocks.

#pragma once

// Opaque forward declarations — the function takes raw pointers only.
// Callers (session.cpp, inference.cpp) include ort_genai_c.h before this
// header, so the full definitions are available in the TU.
#ifdef XLLAMA_USE_ORT
struct OgaGenerator;
struct OgaTokenizerStream;
#endif

#include "xllama/ort_raii.h" // oga_check (includes ort_genai_c.h)

#include "xllama/chat_prompt.h"        // apply_stop_sequences
#include "xllama/inference.h"          // InferenceResult
#include "xllama/inference_progress.h" // stall watchdog / decode progress
#include "xllama/platform.h"           // peak_working_set_mb

#include <chrono>
#include <string_view>

namespace xllama {
namespace detail {

// Run the ORT GenAI decode loop. Fills InferenceResult fields:
// n_p_eval, t_p_eval_ms, n_eval, t_eval_ms, ended_with_stop, peak_ws_mb, success.
// Does NOT write log_output or GPU mem info — those are caller-specific.
//
// Params is templated: both InferenceParams (CLI/bench) and GenerateParams
// (Session/GUI) expose abort_flag, on_token, and stop_sequences.
template <typename Params>
inline void
run_decode_loop_ort(OgaGenerator* gen, OgaTokenizerStream* stream, const Params& gp,
                    InferenceResult& res, std::chrono::steady_clock::time_point t_prefill_start,
                    int n_prompt_tok, int n_predict_cap, InferenceWatchdog* wd = nullptr) {
    auto t_prefill_end = t_prefill_start;
    int n_generated = 0;
    bool stopped_by_seq = false;
    bool first = true;

    res.token_times.clear();
    if (wd)
        wd->enter_decode(n_predict_cap);
    while (!OgaGenerator_IsDone(gen)) {
        if (gp.abort_flag && gp.abort_flag->load())
            break;
        if (wd && wd->aborted())
            break;
        if (n_predict_cap > 0 && n_generated >= n_predict_cap)
            break;

        oga_check(OgaGenerator_GenerateNextToken(gen), "GenerateNextToken");
        // One instant per generated token (InferenceResult::token_times), taken
        // before the tokenizer stream: it can hold a piece back until a UTF-8
        // sequence completes, so the streamed pieces are not one per token.
        res.token_times.push_back(std::chrono::steady_clock::now());

        if (first) {
            t_prefill_end = res.token_times.back();
            first = false;
        }

        const size_t new_from = res.output_text.size();
        const int32_t* next_toks = nullptr;
        size_t n_next = 0;
        oga_check(OgaGenerator_GetNextTokens(gen, &next_toks, &n_next), "GetNextTokens");

        for (size_t i = 0; i < n_next; ++i) {
            const char* piece = nullptr;
            oga_check(OgaTokenizerStreamDecode(stream, next_toks[i], &piece),
                      "TokenizerStreamDecode");
            if (piece && *piece) {
                res.output_text += piece;
                if (gp.on_token)
                    gp.on_token(std::string_view(piece));
            }
        }
        ++n_generated;
        if (wd)
            wd->on_decode_token(n_generated);

        // Stop sequences checked after each full iteration (same as llama.cpp
        // decode_loop.h: the stop-triggering token IS counted).
        if (apply_stop_sequences(res.output_text, gp.stop_sequences, new_from)) {
            stopped_by_seq = true;
            break;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    res.n_p_eval = n_prompt_tok;
    res.n_prompt = n_prompt_tok;
    res.t_p_eval_ms =
        std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    // Decode excludes the first token (produced by the prefill step), matching
    // the bench convention so interactive and CSV tok/s are comparable.
    res.n_eval = n_generated > 0 ? n_generated - 1 : 0;
    res.t_eval_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill_end).count();
    res.t_first_token_ms =
        n_generated > 0
            ? std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count()
            : 0.0;
    res.ended_with_stop = stopped_by_seq;
    res.peak_ws_mb = peak_working_set_mb();
    res.success = true;
}

} // namespace detail
} // namespace xllama
