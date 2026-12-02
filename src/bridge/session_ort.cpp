// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// xllama::Session, ONNX Runtime GenAI backend (UWP / Xbox Series S):
// model + tokenizer loaded once, reused per generate().

#include "xllama/chat_prompt.h"
#include "xllama/context_shift.h"
#include "xllama/inference_params.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/prefix_snapshot.h"
#include "xllama/prompt_budget.h"
#include "xllama/reasoning_budget.h"
#include "xllama/routing_policy.h"
#include "xllama/session.h"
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

// ---------------------------------------------------------------------------
// ONNX Runtime GenAI path (UWP / Xbox Series S)
// ---------------------------------------------------------------------------
#ifdef XLLAMA_USE_ORT

// clang-format off
#include "ort_common.h" // ORT GenAI C API, after windows.h on Windows
#include "decode_loop_ort.h"
#include "ort_sampling.h" // shared ORT search-param builder (#125); needs ort_genai_c.h
#include "xllama/ort_raii.h"
// clang-format on

namespace xllama {

class OrtSession final : public Session {
  public:
    OgaModelPtr m_model;
    OgaTokenizerPtr m_tok;
    int m_n_ctx;

    // Persistent chat state for KV-cache reuse (continuous decoding). Kept alive
    // between generate() calls when GenerateParams::reuse_kv is set. m_chat_params
    // must outlive m_chat_gen.
    OgaGeneratorParamsPtr m_chat_params;
    OgaGeneratorPtr m_chat_gen;
    OgaTokenizerStreamPtr m_chat_stream;
    bool m_chat_valid = false;
    // Sampling signature bound into m_chat_gen — the generator can only be reused
    // while these are unchanged (ORT binds sampling at generator creation).
    float m_b_temp = 0.0f, m_b_top_p = 0.0f, m_b_rep = 0.0f;
    int m_b_top_k = 0;

    explicit OrtSession(OgaModelPtr model, OgaTokenizerPtr tok, int n_ctx)
        : m_model(std::move(model)), m_tok(std::move(tok)), m_n_ctx(n_ctx) {}

    void reset_chat_state() {
        m_chat_gen.reset(); // generator before its params
        m_chat_params.reset();
        m_chat_stream.reset();
        m_chat_valid = false;
        touch_kv(); // the chat generator, i.e. the resident KV, is gone
    }

    bool sampling_matches(const GenerateParams& gp) const {
        return m_chat_valid && m_b_temp == gp.temperature && m_b_top_p == gp.top_p &&
               m_b_top_k == gp.top_k && m_b_rep == gp.repetition_penalty;
    }

    OgaGeneratorParamsPtr make_params(const GenerateParams& gp) {
        OgaGeneratorParams* raw_params = nullptr;
        oga_check(OgaCreateGeneratorParams(m_model.get(), &raw_params), "OgaCreateGeneratorParams");
        OgaGeneratorParamsPtr gparams(raw_params);
        // Session ALWAYS saturates max_length to n_ctx via the shared #130
        // ladder (resolve_max_length, inference_params.h) — the interior band
        // is a measured DirectML valley (§5c; table at the stateless caller).
        // The n_predict bound is enforced by run_decode's cap instead.
        const int max_length = resolve_max_length(m_n_ctx, 0, 0, /*override_v=*/-1);
        oga_check(OgaGeneratorParamsSetSearchNumber(gparams.get(), "max_length",
                                                    static_cast<double>(max_length)),
                  "SetSearchNumber max_length");
        // #125 follow-up: temperature and the greedy guard via the shared helper,
        // so this path and run_inference cannot drift apart again. This is the
        // fix for the greedy gap — make_params used to set the full chain
        // unconditionally, running the repetition penalty before argmax at
        // temperature 0.
        apply_ort_sampling(gparams.get(), gp.sampling());
        return gparams;
    }

    // Decode loop shared by the stateless and chat paths. The caller has already
    // appended the prompt tokens and captured t_prefill_start immediately before
    // AppendTokenSequences; prefill-end is marked after the first
    // GenerateNextToken (in ORT GenAI the prompt prefill runs during the first
    // compute step), so decode timing excludes prefill. n_predict_cap > 0 caps
    // per-turn generation (chat mode); 0 relies on max_length (stateless mode).
    //
    // Consolidated into decode_loop_ort.h to eliminate duplication with
    // run_inference_ort (inference.cpp).
    void run_decode(OgaGenerator* gen, OgaTokenizerStream* stream, const GenerateParams& gp,
                    InferenceResult& res, std::chrono::steady_clock::time_point t_prefill_start,
                    int n_prompt_tok, int n_predict_cap, InferenceWatchdog* wd = nullptr) {
        detail::run_decode_loop_ort(gen, stream, gp, res, t_prefill_start, n_prompt_tok,
                                    n_predict_cap, wd);
    }

    // Legacy stateless turn: fresh generator, full prompt, destroyed at return.
    void generate_stateless(const GenerateParams& gp, InferenceResult& res) {
        if (gp.on_status)
            gp.on_status("tokenizing");

        OgaTokenizerStream* raw_stream = nullptr;
        oga_check(OgaCreateTokenizerStream(m_tok.get(), &raw_stream), "OgaCreateTokenizerStream");
        OgaTokenizerStreamPtr stream(raw_stream);

        OgaSequences* raw_seqs = nullptr;
        oga_check(OgaCreateSequences(&raw_seqs), "OgaCreateSequences");
        OgaSequencesPtr seqs(raw_seqs);
        oga_check(OgaTokenizerEncode(m_tok.get(), gp.prompt.c_str(), seqs.get()),
                  "OgaTokenizerEncode");
        int n_prompt_tok = static_cast<int>(OgaSequencesGetSequenceCount(seqs.get(), 0));

        // #130: request the FULL context as max_length and bound generation with
        // the n_predict cap in run_decode — exactly what generate_chat already
        // does. The obvious alternative, max_length = min(n_ctx, prompt +
        // n_predict), is what this used to do, and on DirectML it is 3-4x slower.
        //
        // Measured 2026-07-21, Series S, one byte-identical 1289-token prompt,
        // only n_predict varied (bench/results/phase12-maxlen-band.csv):
        //
        //   max_length  1297  1400  1545  1650  1801  1950  2048
        //   prefill t/s   515   475   170   215   130   212   611
        //
        // There is a valley in max_length between ~1400 and n_ctx, deepest near
        // 1800, with both edges clean. The prompt never changed, so this is not a
        // prompt-length effect. A control run at n_ctx 3072 holding max_length at
        // 1801 reproduced the slow figure (132 t/s), so n_ctx has no effect of its
        // own — max_length alone controls it. Saturating also costs LESS memory
        // here (1968 MB against 2483 at max_length 1950).
        //
        // The shipping default (n_predict 256) landed at 1545 — inside the valley.
        // Mechanism still unknown; suspected shape-bucketed DML kernel selection.
        OgaGeneratorParamsPtr gparams = make_params(gp);
        OgaGenerator* raw_gen = nullptr;
        oga_check(OgaCreateGenerator(m_model.get(), gparams.get(), &raw_gen), "OgaCreateGenerator");
        OgaGeneratorPtr gen(raw_gen);

        if (gp.on_status)
            gp.on_status("generating");
        InferenceWatchdog wd(gp.progress(), gp.abort_flag);
        wd.enter_prefill(n_prompt_tok);
        auto t0 = std::chrono::steady_clock::now();
        oga_check(OgaGenerator_AppendTokenSequences(gen.get(), seqs.get()), "AppendTokenSequences");
        wd.prefill_done(n_prompt_tok, std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count());
        // Reproduce the old allowance exactly. The previous max_length of
        // min(n_ctx, prompt + n_predict) permitted min(n_ctx - prompt, n_predict)
        // new tokens; max_length is no longer the bound, so the cap has to carry
        // that arithmetic or a long prompt would now generate past the context.
        // Clamped to >= 1 because run_decode treats a cap of 0 as "no cap": a
        // prompt at or beyond the context would otherwise flip from a hard stop
        // to unbounded generation. Such a prompt fails inside ORT first
        // ("input_ids size exceeds max length"), which is the intended error.
        const int n_predict_cap = std::max(1, std::min(m_n_ctx - n_prompt_tok, gp.n_predict));
        run_decode(gen.get(), stream.get(), gp, res, t0, n_prompt_tok, n_predict_cap, &wd);
        res.abort_reason = wd.abort_reason(gp.abort_reason);
        if (wd.stalled()) {
            res.success = false;
            res.stalled = true;
            res.error_msg = format_abort_error(res.abort_reason, wd.stall_error());
            log_output("[xllama] session generate: " + res.error_msg + "\n");
            return;
        }
        log_abort(res);
        log_gen(res, false);
    }

    // Continuation turn: append `gp.prompt` (the new turn's tokens) to the
    // persistent generator; on reset_kv or a sampling change, rebuild it first
    // (then `gp.prompt` is the full context).
    void generate_chat(const GenerateParams& gp, InferenceResult& res) {
        if (!gp.reset_kv && gp.expected_kv_epoch != 0 && gp.expected_kv_epoch != kv_epoch()) {
            // The persistent generator is not the one the caller left (see
            // GenerateParams::expected_kv_epoch); the caller retries in full.
            res.retry_full_prompt = true;
            res.error_msg = "the resident context changed since the last turn";
            log_output("[xllama] session generate: " + res.error_msg + " — continuation refused\n");
            return;
        }
        const bool reuse = !gp.reset_kv;
        if (reuse && !sampling_matches(gp)) {
            res.retry_full_prompt = true;
            res.error_msg = "the resident generator cannot accept this continuation";
            return;
        }
        if (!reuse) {
            reset_chat_state();
            m_chat_params = make_params(gp);
            OgaGenerator* raw_gen = nullptr;
            oga_check(OgaCreateGenerator(m_model.get(), m_chat_params.get(), &raw_gen),
                      "OgaCreateGenerator(chat)");
            m_chat_gen.reset(raw_gen);
            OgaTokenizerStream* raw_stream = nullptr;
            oga_check(OgaCreateTokenizerStream(m_tok.get(), &raw_stream),
                      "OgaCreateTokenizerStream(chat)");
            m_chat_stream.reset(raw_stream);
            m_b_temp = gp.temperature;
            m_b_top_p = gp.top_p;
            m_b_top_k = gp.top_k;
            m_b_rep = gp.repetition_penalty;
            m_chat_valid = true;
        }

        if (gp.on_status)
            gp.on_status("tokenizing");
        OgaSequences* raw_seqs = nullptr;
        oga_check(OgaCreateSequences(&raw_seqs), "OgaCreateSequences");
        OgaSequencesPtr seqs(raw_seqs);
        oga_check(OgaTokenizerEncode(m_tok.get(), gp.prompt.c_str(), seqs.get()),
                  "OgaTokenizerEncode");
        int n_prompt_tok = static_cast<int>(OgaSequencesGetSequenceCount(seqs.get(), 0));

        // #173: a continuation that cannot fit (KV + delta + >=1 generated token
        // over n_ctx) is predictable from state we already hold — fail before
        // touching the generator. The caller can refit the full conversation.
        if (reuse) {
            const int kv = static_cast<int>(OgaGenerator_GetSequenceCount(m_chat_gen.get(), 0));
            if (kv + n_prompt_tok + 1 > m_n_ctx) {
                res.retry_full_prompt = true;
                res.error_msg = "context full: kv=" + std::to_string(kv) +
                                " + delta=" + std::to_string(n_prompt_tok) +
                                " exceeds n_ctx=" + std::to_string(m_n_ctx);
                return;
            }
        }

        if (gp.on_status)
            gp.on_status("generating");
        InferenceWatchdog wd(gp.progress(), gp.abort_flag);
        wd.enter_prefill(n_prompt_tok);
        auto t0 = std::chrono::steady_clock::now();
        oga_check(OgaGenerator_AppendTokenSequences(m_chat_gen.get(), seqs.get()),
                  "AppendTokenSequences(chat)");
        wd.prefill_done(n_prompt_tok, std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count());
        run_decode(m_chat_gen.get(), m_chat_stream.get(), gp, res, t0, n_prompt_tok, gp.n_predict,
                   &wd);
        res.abort_reason = wd.abort_reason(gp.abort_reason);
        if (wd.stalled()) {
            res.success = false;
            reset_chat_state();
            res.stalled = true;
            res.error_msg = format_abort_error(res.abort_reason, wd.stall_error());
            log_output("[xllama] session generate: " + res.error_msg + "\n");
            return;
        }
        log_abort(res);

        size_t kv = OgaGenerator_GetSequenceCount(m_chat_gen.get(), 0);
        char lb[192];
        snprintf(lb, sizeof(lb),
                 "[xllama] chat turn: reuse=%d prefill=%d tok decode=%d tok kv_len=%zu\n",
                 reuse ? 1 : 0, res.n_p_eval, res.n_eval, kv);
        log_output(lb);
    }

    // A Stop or a disconnect between two tokens keeps the partial reply, so
    // only the log says why the run was short (abort_reason.h, #826).
    void log_abort(const InferenceResult& res) {
        if (res.abort_reason != AbortReason::None)
            log_output("[xllama] session generate: " + format_abort_error(res.abort_reason) + "\n");
    }

    void log_gen(const InferenceResult& res, bool chat) {
        double dt =
            (res.n_eval > 0 && res.t_eval_ms > 0) ? res.n_eval / (res.t_eval_ms / 1000.0) : 0.0;
        // Prefill rate too: without it the per-turn TTFT (and the #130
        // cold-vs-warm gap) cannot be reconstructed from the log.
        double pt = (res.n_p_eval > 0 && res.t_p_eval_ms > 0)
                        ? res.n_p_eval / (res.t_p_eval_ms / 1000.0)
                        : 0.0;
        char log_buf[256];
        snprintf(log_buf, sizeof(log_buf),
                 "[xllama] session generate%s: prefill=%.1f tok/s (%d tok, %.0f ms) "
                 "decode=%.1f tok/s n=%d\n",
                 chat ? " (chat)" : "", pt, res.n_p_eval, res.t_p_eval_ms, dt, res.n_eval);
        log_output(log_buf);
    }

    InferenceResult generate(const GenerateParams& gp) override {
        InferenceResult res;
        if (gp.reasoning_budget >= 0) {
            res.error_msg = kOrtReasoningBudgetError;
            return res;
        }
        install_se_translator();
        try {
            if (gp.reuse_kv)
                generate_chat(gp, res);
            else
                generate_stateless(gp, res);
        } catch (const std::exception& e) {
            res.success = false;
            res.error_msg = e.what();
            if (gp.reuse_kv)
                reset_chat_state(); // poisoned generator — force a fresh one next turn
            log_output(("[xllama] session generate error: " + res.error_msg + "\n").c_str());
            if (gp.on_status)
                gp.on_status("error: " + res.error_msg);
        }
        return res;
    }

    int count_tokens(const std::string& prompt) override {
        OgaSequences* raw_seqs = nullptr;
        oga_check(OgaCreateSequences(&raw_seqs), "OgaCreateSequences");
        OgaSequencesPtr seqs(raw_seqs);
        oga_check(OgaTokenizerEncode(m_tok.get(), prompt.c_str(), seqs.get()),
                  "OgaTokenizerEncode");
        return static_cast<int>(OgaSequencesGetSequenceCount(seqs.get(), 0));
    }

    int context_length() const override {
        return m_n_ctx;
    }
};

namespace detail {
std::unique_ptr<Session> create_ort(const SessionParams& sp, std::string* err) {
    install_se_translator();

    const std::string model_dir = resolve_model_path(sp.model_path);
    try {
        // Redirect ORT GenAI internal log messages into xllama.log.
        register_oga_logging();

        OgaModel* raw_model = nullptr;
        oga_check(OgaCreateModel(model_dir.c_str(), &raw_model), "OgaCreateModel");
        OgaModelPtr model(raw_model);

        OgaTokenizer* raw_tok = nullptr;
        oga_check(OgaCreateTokenizer(model.get(), &raw_tok), "OgaCreateTokenizer");
        OgaTokenizerPtr tok(raw_tok);

        log_output("[xllama] Session: model loaded (persistent)\n");
        GpuMemInfo gpu = gpu_mem_info();
        if (gpu.available) {
            char gpu_buf[128];
            snprintf(gpu_buf, sizeof(gpu_buf),
                     "[xllama] gpu-mem post-load: current=%zuMB budget=%zuMB\n", gpu.current_mb,
                     gpu.budget_mb);
            log_output(gpu_buf);
        }
        // No memory admission on ORT: the fixed cap is its KV bound (#570).
        const int n_ctx = bound_unadmitted_n_ctx(sp.n_ctx);

        // #130: DirectML pays a large one-time per-process cost on the first
        // generate (§5e: cold→warm prefill 1.64-1.72×; CPU control 1.00× —
        // suspected lazy kernel compilation). Pay it here, inside the load
        // phase the UI already presents as such, instead of on the user's
        // first turn. The throwaway generator uses max_length = n_ctx exactly
        // like every real turn: the §5c valley is keyed by max_length, so
        // warming a smaller shape could warm the wrong regime. Failure is
        // non-fatal — the session is still usable, just cold.
        if (sp.dml_warmup && model_is_dml(sp.model_path)) {
            try {
                const auto t_w0 = std::chrono::steady_clock::now();
                OgaGeneratorParams* raw_wp = nullptr;
                oga_check(OgaCreateGeneratorParams(model.get(), &raw_wp),
                          "OgaCreateGeneratorParams warmup");
                OgaGeneratorParamsPtr wparams(raw_wp);
                oga_check(OgaGeneratorParamsSetSearchNumber(wparams.get(), "max_length",
                                                            static_cast<double>(n_ctx)),
                          "SetSearchNumber warmup");
                OgaSequences* raw_wseqs = nullptr;
                oga_check(OgaCreateSequences(&raw_wseqs), "OgaCreateSequences warmup");
                OgaSequencesPtr wseqs(raw_wseqs);
                // A ~2-token warm-up left turn-1 at ~76% of the warm prefill
                // rate (validated on-console, PR #158 build 678): a tiny
                // prompt never exercises the long-sequence prefill GEMMs. A
                // few hundred tokens lands in the same regime as real turns.
                std::string wtext;
                wtext.reserve(2048);
                for (int i = 0; i < 256; ++i)
                    wtext += "warmup ";
                oga_check(OgaTokenizerEncode(tok.get(), wtext.c_str(), wseqs.get()),
                          "OgaTokenizerEncode warmup");
                OgaGenerator* raw_wgen = nullptr;
                oga_check(OgaCreateGenerator(model.get(), wparams.get(), &raw_wgen),
                          "OgaCreateGenerator warmup");
                OgaGeneratorPtr wgen(raw_wgen);
                oga_check(OgaGenerator_AppendTokenSequences(wgen.get(), wseqs.get()),
                          "AppendTokenSequences warmup");
                // 3 steps: the first IS the prefill compute; only later ones
                // run the seq=1 decode kernels (turn-1 decode stayed 17% slow
                // with a single step — decode was never warmed).
                for (int i = 0; i < 3; ++i)
                    oga_check(OgaGenerator_GenerateNextToken(wgen.get()),
                              "GenerateNextToken warmup");
                const double w_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_w0)
                                        .count();
                char w_buf[96];
                snprintf(w_buf, sizeof(w_buf), "[xllama] Session: DML warm-up %.0f ms\n", w_ms);
                log_output(w_buf);
            } catch (const std::exception& we) {
                log_output(("[xllama] Session: DML warm-up failed (non-fatal): " +
                            std::string(we.what()) + "\n")
                               .c_str());
            }
        }
        return std::make_unique<OrtSession>(std::move(model), std::move(tok), n_ctx);

    } catch (const std::exception& e) {
        if (err)
            *err = e.what();
        log_output(("[xllama] Session::create error: " + std::string(e.what()) + "\n").c_str());
        return nullptr;
    }
}
} // namespace detail

} // namespace xllama

#endif // XLLAMA_USE_ORT
