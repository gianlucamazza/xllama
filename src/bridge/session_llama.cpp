// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// xllama::Session, llama.cpp backend (Linux + UWP llamacpp/unified):
// model kept alive; context rebuilt per generate().

#include "xllama/atomic_file.h"
#include "xllama/chat_prompt.h"
#include "xllama/context_shift.h"
#include "xllama/inference_params.h"
#include "xllama/kv_store.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/prefix_snapshot.h"
#include "xllama/prompt_budget.h"
#include "xllama/routing_policy.h"
#include "xllama/session.h"
#include "xllama/session_hub.h"
#include "xllama/utf8_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <new>
#include <optional>
#include <string>

#include "session_backend.h"

// ---------------------------------------------------------------------------
// llama.cpp path (Linux dev + UWP llamacpp/unified)
// ---------------------------------------------------------------------------
#ifdef XLLAMA_USE_LLAMA

    #include "llama.h"
    #include "llama_transfer.h"

    #include "decode_loop.h" // shared prefill + generation loops; needs llama.h
    #include "llama_gpu.h"
    #include "sampler_chain.h" // shared sampler chain (#125); needs llama.h
    #include "xllama/llama_raii.h"
    #include "xllama/memory_admission.h"
    #include "xllama/session_spec.h"

// llama_get_memory_breakdown (llama-ext.h) comes in through llama_gpu.h.

    #include <vector>

namespace xllama {

static_assert(kGgufNThreadsMax == GGML_MAX_N_THREADS,
              "session_spec.h kGgufNThreadsMax must track the llama.cpp pin");

// The one place a GGUF context's parameters are decided: the session's own
// context (ensure_ctx) and the memory dry run (estimate_session_memory) both
// build them here, so the admission measures the context that will be made.
// |rank| (#558) is an embedding context with rank pooling: a reranker's GGUF
// may not declare it, and llama.cpp would open it with none.
llama_context_params make_context_params(int n_ctx, int n_threads, int n_batch, int n_ubatch,
                                         int gpu_layers, bool kv_q8, bool prompt_lookup,
                                         bool for_embedding, bool rank = false) {
    for_embedding = for_embedding || rank;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_threads = n_threads;
    // Prefill (any ubatch > 1 token) runs on n_threads_batch, whose default is
    // GGML_DEFAULT_N_THREADS (4) regardless of n_threads — left unset it caps
    // prefill at 4 threads while decode gets 6 (#168).
    cparams.n_threads_batch = n_threads;
    if (n_batch > 0)
        cparams.n_batch = static_cast<uint32_t>(n_batch);
    if (n_ubatch > 0)
        cparams.n_ubatch = static_cast<uint32_t>(n_ubatch);
    apply_gguf_gpu_context(gpu_layers, cparams, gguf_gpu_outputs_max(for_embedding, prompt_lookup));
    if (for_embedding) {
        // Non-causal embedding graphs cannot split a sequence into physical
        // micro-batches (llama.cpp asserts instead of failing).
        cparams.n_batch = std::min(cparams.n_batch, cparams.n_ctx);
        cparams.n_ubatch = cparams.n_batch;
        cparams.embeddings = true;
    }
    if (rank)
        cparams.pooling_type = LLAMA_POOLING_TYPE_RANK;
    if (kv_q8) {
        // #171: quantized V requires flash attention (the pin throws at context
        // creation with FA disabled, and AUTO may resolve to disabled) — force
        // it; ensure_ctx falls back to the default types if the arch refuses.
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    return cparams;
}

class LlamaSession final : public Session {
    // Prefix checkpoints hold only the partial (recurrent / SWA) state.
    static constexpr llama_state_seq_flags kPartialState = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

  public:
    LlamaModelPtr m_model;
    LlamaAdapterLoraPtr m_adapter; // optional runtime LoRA (freed before model)
    float m_lora_scale = 1.0f;
    int m_n_ctx;
    int m_n_threads;
    int m_n_batch;  // 0 = llama.cpp default
    int m_n_ubatch; // 0 = llama.cpp default
    // Persistent context across turns: the KV cache lives here so a reuse turn
    // (reuse_kv && !reset_kv) can append only the delta instead of re-prefilling
    // the whole conversation. Created lazily on the first generate().
    GgufCpuThreadpools m_cpu_pools; // declared before m_ctx: must outlive it
    LlamaContextPtr m_ctx;
    // #175 decision: sampler state follows the KV lifecycle, mirroring the ORT
    // persistent generator — the penalty window (and the dist RNG) live as long
    // as the conversation, so the tail of the previous reply stays penalized at
    // the start of the next turn. Rebuilt on reset_kv or a sampling change
    // (same_chain guard). The 64-token window itself is a deliberate divergence
    // from ORT's whole-sequence penalty — see sampling.h.
    LlamaSamplerPtr m_sampler;
    SamplingConfig m_sampler_cfg;

    // #170a: the tokens whose KV is currently resident (prefilled + generated,
    // in position order). A full-prompt turn diffs its tokenization against
    // this and rewinds only the divergent tail (llama_memory_seq_rm) instead
    // of clearing — regenerate, an edited last message, and LAN-API requests
    // that extend the previous one re-prefill only the difference. Cleared
    // whenever the KV state stops being trustworthy (decode failure).
    std::vector<llama_token> m_kv_tokens;

    // Hybrid/recurrent caches refuse a partial tail erase. Partial-state
    // checkpoints taken during a prefill (prefix_checkpoint_positions: a grid
    // and a slacked head) let a later full-prompt turn restore the longest
    // prefix it shares instead of prefilling from scratch (#601). Ascending by
    // n; each is a prefix of m_prefix_tokens, itself a prefix of m_kv_tokens.
    // Grid checkpoints accumulate within kPrefixCheckpointGridBytes; one head
    // (the slacked head of a long prefill, or the end of a short one or of a
    // continuation) is always held, and a new head replaces it. A head is a
    // head even when its n happens to be a grid point. Unused until
    // llama_model_is_hybrid/is_recurrent is true.
    struct PrefixCheckpoint {
        size_t n = 0;
        bool head = false;
        std::vector<uint8_t> blob;
    };
    std::vector<llama_token> m_prefix_tokens;
    std::vector<PrefixCheckpoint> m_checkpoints;
    bool m_needs_prefix_snapshot = false;

    std::string m_model_path;     // the .gguf the session loaded, for the memory dry run
    llama_model_params m_mparams; // as loaded (GPU placement included)
    bool m_resident_flash_kv = false;
    bool m_context_has_resident_flash_kv = false;
    bool m_kv_q8 = false;           // #171: q8_0 KV + forced flash attention
    bool m_prompt_lookup = false;   // #210: draft-free speculative decoding
    bool m_prefix_snapshots = true; // hybrid prefix snapshots; false = opt out
    int m_gpu_layers = 0;    // layers asked of the d3d12 backend (llama_gpu.h); > 0 = GPU path
    int m_placed_layers = 0; // layers llama.cpp placed there (gguf_placed_gpu_layers)
    std::uint64_t m_d3d12_weight_bytes = 0; // measured once the context exists

    // #169 / #723: whether the resident KV supports front-drop eviction + RoPE
    // shift (InPlace for attention-only; Rebuild for hybrid/recurrent). Known
    // once the lazy context exists. Gated on llama_memory_can_shift — seq_add
    // on an unsupported arch (mrope) is a GGML_ASSERT abort, not an error —
    // and on the model not using SWA, where the resident window is not
    // [0, kv_len) and the shift arithmetic below would lie.
    ContextShiftMode m_shift_mode = ContextShiftMode::None;
    bool m_can_shift = false;

    bool m_rerank = false; // #558: a rank-pooling context, served by rerank() only

    explicit LlamaSession(LlamaModelPtr model, LlamaAdapterLoraPtr adapter, float lora_scale,
                          int n_ctx, int n_threads, int n_batch, int n_ubatch, bool kv_q8,
                          bool prompt_lookup, bool prefix_snapshots, int gpu_layers,
                          std::string model_path, const llama_model_params& mparams, bool rerank,
                          bool resident_flash_kv)
        : m_model(std::move(model)), m_adapter(std::move(adapter)), m_lora_scale(lora_scale),
          m_n_ctx(n_ctx), m_n_threads(n_threads), m_n_batch(n_batch), m_n_ubatch(n_ubatch),
          m_model_path(std::move(model_path)), m_mparams(mparams),
          m_resident_flash_kv(resident_flash_kv), m_kv_q8(kv_q8), m_prompt_lookup(prompt_lookup),
          m_prefix_snapshots(prefix_snapshots), m_gpu_layers(gpu_layers),
          m_placed_layers(gguf_placed_gpu_layers(gpu_layers, m_model.get())), m_rerank(rerank) {}

    // Embedding and default-KV fallback can allocate a different context than
    // the one admitted on load. Current process and GPU usage include weights.
    bool admit_new_context(const llama_context_params& cparams, std::string* err) const {
        const auto need =
            estimate_session_memory(m_model_path, m_mparams, cparams, /*weights_resident=*/true);
        MemoryVerdict v;
        if (need) {
            v = admit_memory(need, static_cast<int>(cparams.n_ctx));
        } else if (app_memory_limit_mb() != 0 ||
                   (m_gpu_layers > 0 && gpu_mem_info().budget_mb != 0) ||
                   m_n_ctx > bound_unadmitted_n_ctx(m_n_ctx)) {
            v.ok = false;
            v.message = std::string(kMemoryRefusalPrefix) +
                        "cannot size the replacement context at n_ctx " + std::to_string(m_n_ctx);
        }
        if (!v.ok) {
            if (err)
                *err = v.message;
            log_output("[xllama] session: " + v.message + "\n");
        }
        return v.ok;
    }

    const void* resident_llama_model() const override {
        return m_model.get();
    }

    // Weights placed on the d3d12 backend are unreachable once it has switched
    // itself off; a CPU-only session is unaffected.
    bool usable() const override {
        return !(m_gpu_layers > 0 && ggml_d3d12_disabled());
    }

    int gpu_layers() const override {
        return m_placed_layers;
    }

    std::uint64_t gpu_weight_bytes() const override {
        return m_d3d12_weight_bytes;
    }

    // Lazy context creation, shared by generate() and the state-file entry
    // points (#170b needs a context before the first turn). Returns false and
    // sets *err on failure; m_ctx stays null.
    bool ensure_ctx(std::string* err, bool for_embedding = false) {
        if (m_gpu_layers > 0 && !ggml_d3d12_register()) {
            if (err)
                *err = "D3D12 backend disabled after a failed submission; load the model "
                       "again to run it on the CPU (the session hub does on the next request)";
            return false;
        }
        if (m_ctx)
            return true;
        m_context_has_resident_flash_kv = false;
        {
            llama_context_params cparams =
                make_context_params(m_n_ctx, m_n_threads, m_n_batch, m_n_ubatch, m_gpu_layers,
                                    m_kv_q8, m_prompt_lookup, for_embedding, m_rerank);
            if (m_resident_flash_kv && !for_embedding) {
                cparams.offload_kqv = true;
                const auto need = estimate_session_memory(m_model_path, m_mparams, cparams,
                                                          /*weights_resident=*/true);
                const auto verdict = admit_resident_flash_kv(
                    need, m_n_ctx, working_set_mb(), app_memory_limit_mb(), gpu_mem_info(), 0);
                if (verdict.ok)
                    m_ctx.reset(llama_init_from_model(m_model.get(), cparams));
                const auto bytes = m_ctx ? gguf_d3d12_context_memory(m_ctx.get()).context : 0;
                if (bytes != 0) {
                    m_context_has_resident_flash_kv = true;
                    log_output("[xllama] session: resident Flash KV context_bytes=" +
                               std::to_string(bytes) + "\n");
                } else {
                    m_ctx.reset();
                    cparams.offload_kqv = false;
                    log_output(
                        "[xllama] session: resident Flash KV fallback: " +
                        (verdict.ok ? std::string("D3D12 context unavailable") : verdict.message) +
                        "\n");
                    if (!admit_new_context(cparams, err))
                        return false;
                }
            } else if (for_embedding && !admit_new_context(cparams, err)) {
                return false;
            }
            if (!m_ctx)
                m_ctx.reset(llama_init_from_model(m_model.get(), cparams));
            if (!m_ctx && m_kv_q8) {
                log_output("[xllama] session: q8_0 KV context failed — falling back "
                           "to default cache types (#171)\n");
                cparams =
                    make_context_params(m_n_ctx, m_n_threads, m_n_batch, m_n_ubatch, m_gpu_layers,
                                        /*kv_q8=*/false, m_prompt_lookup, for_embedding, m_rerank);
                if (!admit_new_context(cparams, err))
                    return false;
                m_ctx.reset(llama_init_from_model(m_model.get(), cparams));
                if (m_ctx)
                    m_kv_q8 = false;
            }
            m_cpu_pools.attach(m_gpu_layers, m_ctx.get(), m_n_threads, m_n_threads);
            log_gguf_ws("after context");
            if (!m_ctx) {
                if (err)
                    *err = "failed to create context";
                log_output("[xllama] session: failed to create context\n");
                return false;
            }
            if (m_gpu_layers > 0) {
                m_d3d12_weight_bytes = gguf_d3d12_weight_bytes(m_ctx.get());
                log_gguf_gpu_placement(m_placed_layers, m_gpu_layers, m_d3d12_weight_bytes);
                const auto memory = gguf_d3d12_context_memory(m_ctx.get());
                const auto gpu = gpu_mem_info();
                char log_buf[256];
                snprintf(log_buf, sizeof(log_buf),
                         "[xllama] session D3D12 memory: n_ctx=%u context_bytes=%zu "
                         "compute_bytes=%zu dxgi_available=%d dxgi_current_mb=%zu "
                         "dxgi_budget_mb=%zu\n",
                         llama_n_ctx(m_ctx.get()), memory.context, memory.compute, gpu.available,
                         gpu.current_mb, gpu.budget_mb);
                log_output(log_buf);
            }
            const bool is_hybrid = llama_model_is_hybrid(m_model.get());
            const bool is_recurrent = llama_model_is_recurrent(m_model.get());
            m_shift_mode = context_shift_mode(llama_memory_can_shift(llama_get_memory(m_ctx.get())),
                                              static_cast<int>(llama_model_n_swa(m_model.get())),
                                              is_hybrid, is_recurrent);
            m_can_shift = m_shift_mode != ContextShiftMode::None;
            m_needs_prefix_snapshot = m_prefix_snapshots && (is_hybrid || is_recurrent);
            // Logged because it is a per-ARCH capability that decides whether a long
            // chat shifts (#169) or fail-fasts (#173), and docs used to state it from
            // assumption: imrope and SWA architectures cannot shift, and which is
            // which is not something to guess per model. One line makes it a
            // measurement anyone can read off the device log.
            {
                char cb[192];
                snprintf(cb, sizeof(cb),
                         "[xllama] session: can_shift=%d (memory_can_shift=%d n_swa=%d) "
                         "prefix_snapshot=%d\n",
                         m_can_shift ? 1 : 0,
                         llama_memory_can_shift(llama_get_memory(m_ctx.get())) ? 1 : 0,
                         (int)llama_model_n_swa(m_model.get()), m_needs_prefix_snapshot ? 1 : 0);
                log_output(cb);
            }
            // Apply runtime LoRA after context exists (llama_set_adapters_lora is
            // context-scoped). Must re-apply if context is ever recreated.
            if (m_adapter) {
                llama_adapter_lora* arr[1] = {m_adapter.get()};
                float scales[1] = {m_lora_scale};
                if (llama_set_adapters_lora(m_ctx.get(), arr, 1, scales) != 0) {
                    if (err)
                        *err = "llama_set_adapters_lora failed";
                    log_output("[xllama] session: set_adapters_lora failed\n");
                    m_ctx.reset();
                    return false;
                }
                log_output("[xllama] session: runtime LoRA adapter applied\n");
            }
        }
        return true;
    }

    InferenceResult generate(const GenerateParams& gp) override try {
        InferenceResult res;
        res.gpu_layers = m_placed_layers;
        if (m_rerank) {
            res.error_msg = "a reranker session does not generate text; use rerank()";
            return res;
        }

        if (!ensure_ctx(&res.error_msg))
            return res;
        res.gpu_weight_bytes = m_d3d12_weight_bytes;
        llama_context* ctx = m_ctx.get();
        res.n_ctx = static_cast<int>(llama_n_ctx(ctx));

        // KV-cache reuse: a continuation turn (reuse_kv && !reset_kv) keeps the
        // existing cache and appends the delta; otherwise re-prefill the full
        // prompt — rewinding to the common token prefix when one is resident
        // (#170a) instead of always clearing. add_bos only on a full prompt —
        // a delta must not carry a BOS mid-conversation.
        const bool full_prompt = gp.reset_kv || !gp.reuse_kv;
        if (!full_prompt && gp.expected_kv_epoch != 0 && gp.expected_kv_epoch != kv_epoch()) {
            // Someone else rewrote the resident context since the caller's last
            // turn (kv_epoch). Appending this delta would continue THEIR
            // conversation; refuse before touching anything so the caller's
            // full-prompt retry rebuilds its own context.
            res.retry_full_prompt = true;
            res.error_msg = "the resident context changed since the last turn";
            log_output("[xllama] session generate: " + res.error_msg + " — continuation refused\n");
            return res;
        }

        const llama_vocab* vocab = llama_model_get_vocab(m_model.get());

        // parse_special=true: every Session caller (chat UI, API endpoint, bench)
        // passes a TEMPLATED prompt, whose <|im_start|>/<|im_end|> markers must
        // become the special ids the model was trained on. As plain text the
        // model sees an alien template and its next-token distribution goes flat
        // (LFM2.5: top-2 gap 0.52 vs 3.91 with specials) — flat enough that the
        // Zen2-vs-desktop kernel jitter (max |Δlogit| ~1.6 measured) flipped the
        // greedy token on-device ("User\n\n<|end|>" instead of a greeting).
        int32_t n_tokens =
            llama_tokenize(vocab, gp.prompt.c_str(), static_cast<int32_t>(gp.prompt.size()),
                           nullptr, 0, full_prompt, true);
        if (n_tokens == INT32_MIN) {
            res.error_msg = "tokenize overflow";
            return res;
        }
        // Size query returns the negated required count (see llama.h) — not an error.
        n_tokens = -n_tokens;

        std::vector<llama_token> tokens(static_cast<size_t>(n_tokens));
        n_tokens = llama_tokenize(vocab, gp.prompt.c_str(), static_cast<int32_t>(gp.prompt.size()),
                                  tokens.data(), n_tokens, full_prompt, true);
        if (n_tokens < 0) {
            res.error_msg = "tokenize failed";
            return res;
        }
        tokens.resize(static_cast<size_t>(n_tokens));

        if (full_prompt && static_cast<int>(tokens.size()) + 1 > m_n_ctx) {
            // A full prompt has nothing older to evict: fit_prompt in the caller
            // owns that. Refuse BEFORE the #170a rewind below, so a rejected
            // request leaves the resident KV (and its owner) as it was. Reaching
            // llama_decode with more tokens than the context is not an error
            // code but a GGML_ASSERT abort.
            res.error_msg = context_overflow_message(static_cast<int>(tokens.size()), m_n_ctx);
            log_output("[xllama] session generate: " + res.error_msg + "\n");
            return res;
        }

        // #170a: on a full prompt, rewind the resident KV to the common token
        // prefix and prefill only the divergent tail. Capped at size-1 so at
        // least one token is prefilled — the last token's logits seed the first
        // sample. Regenerate keeps everything but the final token; an edited
        // last message keeps everything before the edit; an unrelated prompt
        // diverges immediately and degrades to the old full clear.
        //
        // Hybrid caches (LFM2) refuse that tail erase. When the prefix
        // checkpoint (partial state at n tokens) is a strict prefix of the new
        // prompt and the attention cells [0, n) are still resident, restore
        // the recurrent state, truncate the attention to n and prefill only
        // the suffix. The checkpoint sits a few tokens before the previous
        // prompt end, so a turn that diverges only in that tail — an exact
        // regenerate included — still restores. Non-hybrid still rewinds.
        llama_memory_t mem = llama_get_memory(ctx);
        size_t kv_keep = 0;
        if (full_prompt) {
            touch_kv(); // new content from here on, whatever the planner keeps
            const size_t common = common_kv_prefix(m_kv_tokens, tokens);
            bool can_rewind = true;
            if (common > 0 && common < m_kv_tokens.size()) {
                can_rewind = llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(common), -1);
            }
            // Offer the planner only the checkpoints whose tokens this prompt
            // still starts with.
            size_t shared = 0;
            while (shared < m_prefix_tokens.size() && shared < tokens.size() &&
                   m_prefix_tokens[shared] == tokens[shared])
                ++shared;
            std::vector<size_t> offered, offered_index;
            for (size_t i = 0; i < m_checkpoints.size(); ++i) {
                if (m_checkpoints[i].n <= shared) {
                    offered.push_back(m_checkpoints[i].n);
                    offered_index.push_back(i);
                }
            }
            const PrefixSnapshotPlan plan = plan_prefix_snapshot(
                common, m_kv_tokens.size(), tokens.size(), offered, can_rewind);
            kv_keep = plan.kv_keep;
            switch (plan.action) {
            case PrefixSnapshotAction::KeepResident:
            case PrefixSnapshotAction::RewindTail: {
                char pb[128];
                snprintf(pb, sizeof(pb),
                         "[xllama] session: KV prefix reuse — kept %zu of %zu tokens (#170)\n",
                         kv_keep, tokens.size());
                log_output(pb);
                break;
            }
            case PrefixSnapshotAction::RestoreSnapshot: {
                if (restore_prefix_snapshot(offered_index[plan.checkpoint])) {
                    char rb[192];
                    snprintf(rb, sizeof(rb),
                             "[xllama] session: KV prefix snapshot restored — %zu of %zu "
                             "tokens (hybrid)\n",
                             kv_keep, tokens.size());
                    log_output(rb);
                } else {
                    log_output("[xllama] session: KV prefix snapshot restore failed — "
                               "full re-prefill\n");
                    llama_memory_clear(mem, true);
                    kv_keep = 0;
                    drop_prefix_snapshot();
                }
                break;
            }
            case PrefixSnapshotAction::Clear:
                if (!can_rewind && common > 0) {
                    char rb[256];
                    snprintf(rb, sizeof(rb),
                             "[xllama] session: KV rewind unsupported (hybrid cache) — "
                             "full re-prefill (#170): common=%zu resident=%zu prompt=%zu\n",
                             common, m_kv_tokens.size(), tokens.size());
                    log_output(rb);
                } else if (!m_kv_tokens.empty()) {
                    // #216: when a #170b restore just landed, "restored" + full
                    // re-prefill means the saved token list and the re-rendered
                    // prompt share no common prefix — log enough to diagnose.
                    char pb[192];
                    snprintf(pb, sizeof(pb),
                             "[xllama] session: KV prefix reuse none — resident %zu tok, "
                             "prompt %zu tok (first mismatch at 0) (#170)\n",
                             m_kv_tokens.size(), tokens.size());
                    log_output(pb);
                }
                llama_memory_clear(mem, true);
                kv_keep = 0;
                drop_prefix_snapshot(); // no attention cells left to restore onto
                break;
            }
            if (plan.action == PrefixSnapshotAction::RestoreSnapshot && kv_keep > 0) {
                m_kv_tokens = m_prefix_tokens;
                if (m_kv_tokens.size() > kv_keep)
                    m_kv_tokens.resize(kv_keep);
            } else {
                m_kv_tokens.resize(kv_keep);
            }
            // Whatever the planner chose, only kv_keep tokens of the old
            // sequence stay. A checkpoint past them describes a sequence that
            // is no longer resident: after a successful hybrid rewind (inside
            // the recurrent snapshot window) it would otherwise survive and,
            // once the next capture moves m_prefix_tokens to the new sequence,
            // pass as a prefix of it.
            retain_checkpoints_upto(kv_keep);
        }

        // #173: the KV length is exact and free to read (seq_pos_max is -1 on
        // an empty cache). Predict the overflow — KV + delta + at least one
        // generated token — and fail before the decode attempt; the caller
        // retries with the trimmed full prompt. The same arithmetic clamps the
        // generation loop below so hitting the context end is a clean stop,
        // not a mid-generation decode failure.
        int kv_len = full_prompt ? static_cast<int>(kv_keep)
                                 : static_cast<int>(llama_memory_seq_pos_max(mem, 0)) + 1;
        // The slice that is not yet resident: the divergent tail on a full
        // prompt, the whole delta on a continuation.
        llama_token* pf = tokens.data() + (full_prompt ? kv_keep : 0);
        int n_pf = static_cast<int>(tokens.size()) - (full_prompt ? (int)kv_keep : 0);
        if (n_pf < 0) {
            res.error_msg = "nothing to prefill";
            log_output("[xllama] session generate: nothing to prefill\n");
            return res;
        }
        if (n_pf == 0 && kv_keep == 0) {
            // Both callers always render at least one token (a delta carries the
            // turn close + user turn; a full prompt keeps size-1 at most), so
            // this is a programming error, not a user-reachable state. Fail
            // rather than sample on whatever logits the last decode left.
            res.error_msg = "nothing to prefill";
            log_output("[xllama] session generate: nothing to prefill\n");
            return res;
        }
        bool shift_rebuilt = false;
        int rebuild_keep = 0;
        std::vector<llama_token> rebuild_tokens;
        if (!full_prompt && kv_len + n_pf + 1 > m_n_ctx) {
            // #169: context shift — evict the oldest tokens past the pinned
            // head (gp.n_keep, the system prompt) so a long chat stays in the
            // reuse regime instead of falling back to trimmed ~n_ctx re-prefills
            // every turn. Eviction is upstream-style (server-context.cpp): at
            // least half the movable region, or more when the delta + requested
            // generation need it.
            //
            // Attention-only caches shift in-place (seq_rm + seq_add). Hybrid
            // and recurrent caches (#723) rebuild instead: restore the longest
            // prefix checkpoint <= keep (or clear) and re-prefill the kept
            // window + delta, so evicted turns do not linger in the SSM/conv
            // state.
            //
            // The eviction ends on a turn boundary (gp.turn_close): it drops
            // whole turns, never half a message or a template marker. No
            // boundary that frees enough room, or no turn structure at all,
            // means fail-fast below, and the caller's full-prompt retry drops
            // whole turns through fit_prompt.
            bool shifted = false;
            if (m_can_shift && kv_len > 0 && static_cast<int>(m_kv_tokens.size()) == kv_len &&
                !gp.turn_close.empty()) {
                const int keep = std::min(std::max(gp.n_keep, 0), kv_len - 1);
                const int movable = kv_len - keep;
                const int need = kv_len + n_pf + std::max(gp.n_predict, 1) - m_n_ctx;
                // At least room for the delta plus one generated token; the
                // generation loop clamps the rest to what is left.
                const int must = kv_len + n_pf + 1 - m_n_ctx;
                const std::vector<llama_token> close = tokenize_special(gp.turn_close);
                const std::optional<std::size_t> aligned = turn_aligned_discard(
                    m_kv_tokens, static_cast<std::size_t>(keep),
                    static_cast<std::size_t>(std::min(std::max(need, movable / 2), movable)),
                    static_cast<std::size_t>(std::max(must, 1)), close);
                const int n_discard = aligned ? static_cast<int>(*aligned) : 0;
                if (n_discard > 0 && kv_len + n_pf + 1 - n_discard <= m_n_ctx) {
                    if (m_shift_mode == ContextShiftMode::InPlace) {
                        if (llama_memory_seq_rm(mem, 0, keep, keep + n_discard)) {
                            llama_memory_seq_add(mem, 0, keep + n_discard, -1, -n_discard);
                            // Positions moved: a checkpoint of the old layout no
                            // longer lines up with the attention cells it would
                            // be restored on.
                            drop_prefix_snapshot();
                            m_kv_tokens.erase(m_kv_tokens.begin() + keep,
                                              m_kv_tokens.begin() + keep + n_discard);
                            kv_len -= n_discard;
                            shifted = true;
                            char sb[160];
                            snprintf(sb, sizeof(sb),
                                     "[xllama] session: context shift — evicted %d tokens past "
                                     "keep=%d, kv now %d of %d (#169)\n",
                                     n_discard, keep, kv_len, m_n_ctx);
                            log_output(sb);
                        }
                    } else if (m_shift_mode == ContextShiftMode::Rebuild) {
                        const auto first = m_kv_tokens.begin();
                        rebuild_tokens.reserve(m_kv_tokens.size() - n_discard + tokens.size());
                        rebuild_tokens.insert(rebuild_tokens.end(), first, first + keep);
                        rebuild_tokens.insert(rebuild_tokens.end(), first + keep + n_discard,
                                              m_kv_tokens.end());
                        rebuild_tokens.insert(rebuild_tokens.end(), tokens.begin(), tokens.end());
                        std::vector<size_t> ckpt_ns;
                        ckpt_ns.reserve(m_checkpoints.size());
                        for (const PrefixCheckpoint& c : m_checkpoints)
                            ckpt_ns.push_back(c.n);
                        size_t resume_from = 0;
                        const std::optional<size_t> ckpt_idx =
                            shift_rebuild_checkpoint(ckpt_ns, static_cast<size_t>(keep));
                        llama_synchronize(ctx);
                        if (ckpt_idx) {
                            const size_t ckpt_n = ckpt_ns[*ckpt_idx];
                            if (restore_prefix_snapshot(*ckpt_idx))
                                resume_from = ckpt_n;
                        }
                        if (resume_from == 0) {
                            llama_memory_clear(mem, true);
                            drop_prefix_snapshot();
                        }
                        m_kv_tokens.resize(resume_from);
                        kv_keep = resume_from;
                        kv_len = static_cast<int>(resume_from);
                        pf = rebuild_tokens.data() + resume_from;
                        n_pf = static_cast<int>(rebuild_tokens.size() - resume_from);
                        rebuild_keep = keep;
                        shift_rebuilt = true;
                        shifted = true;
                        char sb[192];
                        snprintf(sb, sizeof(sb),
                                 "[xllama] session: context shift — evicted %d tokens past "
                                 "keep=%d, kv now %d of %d (rebuilt from %zu) (#169/#723)\n",
                                 n_discard, keep,
                                 static_cast<int>(rebuild_tokens.size() - tokens.size()), m_n_ctx,
                                 resume_from);
                        log_output(sb);
                    }
                }
            }
            if (!shifted) {
                // #173 fail-fast: the caller retries with the trimmed full
                // prompt. Reached when the cache cannot shift, the bookkeeping
                // is out of sync, or even a full eviction would not fit.
                res.retry_full_prompt = true;
                res.error_msg = "context full: kv=" + std::to_string(kv_len) +
                                " + delta=" + std::to_string(n_pf) +
                                " exceeds n_ctx=" + std::to_string(m_n_ctx);
                log_output(("[xllama] session generate: " + res.error_msg + "\n").c_str());
                return res;
            }
        }

        // Prefill: positions continue automatically from the KV cache end, so a
        // reuse turn appends after the retained context.
        //
        // Chunked at llama_n_batch: llama_decode does not return an error for an
        // oversized batch, it ASSERTS (GGML_ASSERT(n_tokens_all <= n_batch) in
        // llama-context.cpp → abort, Release included). n_batch defaults to
        // min(n_ctx, 2048) while the trimmer ceiling of a 4096-token coding
        // session is 3846, so a long paste used to kill the process. This is the
        // LOGICAL batch only — the physical ubatch stays 512 (#172 optimum),
        // which is what the prefill rate was measured on.
        //
        // Hybrid checkpoints (#601): when the full prompt (or a #723 shift
        // rebuild) is long enough, prefill up to each capture point (keep if
        // not yet covered, the grid, then a head a few tokens short of the end),
        // capture, and go on. A later prompt that shares only part of this one
        // restores the longest point it shares; one that diverges only in the
        // tail restores the head. Short prefills, opt-out, and in-place
        // continuations stay a single prefill.
        const std::vector<llama_token>& seq_tokens = shift_rebuilt ? rebuild_tokens : tokens;
        const size_t seq_n = seq_tokens.size();
        // The grid splits prefills on this context's ubatch boundaries.
        const size_t ubatch = llama_n_ubatch(m_ctx.get());
        const size_t capture_at = ((full_prompt || shift_rebuilt) && m_needs_prefix_snapshot)
                                      ? prefix_snapshot_capture_n(seq_n)
                                      : seq_n;
        const std::vector<size_t> capture_points =
            ((full_prompt || shift_rebuilt) && m_needs_prefix_snapshot)
                ? (shift_rebuilt
                       ? shift_rebuild_capture_points(kv_keep, static_cast<size_t>(rebuild_keep),
                                                      seq_n, kPrefixSnapshotTailSlack, ubatch)
                       : prefix_checkpoint_positions(kv_keep, seq_n, kPrefixSnapshotTailSlack,
                                                     ubatch))
                : std::vector<size_t>{};
        const bool split_snapshot = !capture_points.empty();

        InferenceWatchdog wd(gp.progress(), gp.abort_flag);
        // Same bracket as run_inference_llama (llama_gpu.h). Backend work since
        // the previous turn (the load, a KV snapshot, an embedding) is dropped
        // here instead of being counted as this turn's prefill.
        D3d12PhaseMeter d3d12_meter(m_gpu_layers);
        const auto t_prefill0 = std::chrono::steady_clock::now();
        int n_prefilled = 0;
        bool captured_head = false;

        int prefill_rc = 0;
        auto prefill_failure = [&]() {
            fail_prefill(res, prefill_rc, wd, gp.abort_reason);
            log_output("[xllama] session generate: " + res.error_msg + "\n");
            invalidate_cache();
            return res;
        };

        if (split_snapshot) {
            n_prefilled = static_cast<int>(seq_n - kv_keep);
            wd.enter_prefill(n_prefilled);
            size_t at = kv_keep;
            for (const size_t point : capture_points) {
                const bool head = point == capture_points.back();
                const int n_seg = static_cast<int>(point - at);
                if (n_seg > 0 && !prefill_chunked(ctx, seq_tokens.data() + at, n_seg, &wd,
                                                  static_cast<int>(at - kv_keep), &prefill_rc))
                    return prefill_failure();
                at = point;
                m_kv_tokens.assign(seq_tokens.begin(),
                                   seq_tokens.begin() + static_cast<std::ptrdiff_t>(at));
                capture_prefix_snapshot(head);
            }
            captured_head = true;
            {
                size_t bytes = 0;
                for (const PrefixCheckpoint& c : m_checkpoints)
                    bytes += c.blob.size();
                char cb[200];
                snprintf(cb, sizeof(cb),
                         "[xllama] session: prefix checkpoints captured to %zu of %zu tokens "
                         "(hybrid, %zu held, %zu KiB partial state)\n",
                         at, seq_n, m_checkpoints.size(), bytes / 1024);
                log_output(cb);
            }
            const int n_tail = static_cast<int>(seq_n - at);
            if (!prefill_chunked(ctx, seq_tokens.data() + at, n_tail, &wd,
                                 static_cast<int>(at - kv_keep), &prefill_rc))
                return prefill_failure();
        } else if (n_pf > 0) {
            n_prefilled = n_pf;
            wd.enter_prefill(n_pf);
            if (!prefill_chunked(ctx, pf, n_pf, &wd, 0, &prefill_rc))
                return prefill_failure();
        }
        if (n_prefilled > 0) {
            res.t_p_eval_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_prefill0)
                                  .count();
            wd.prefill_done(n_prefilled, res.t_p_eval_ms);
        }
        res.d3d12_prefill = d3d12_meter.take("prefill");
        res.n_p_eval = n_prefilled;
        res.n_prompt = static_cast<int>(tokens.size());

        // The resident-token record now covers everything prefilled.
        if (full_prompt || shift_rebuilt)
            m_kv_tokens.assign(seq_tokens.begin(), seq_tokens.end());
        else
            m_kv_tokens.insert(m_kv_tokens.end(), tokens.begin(), tokens.end());
        if (!captured_head) {
            // A restore/keep already at or past capture_at must not add the full
            // prompt as a checkpoint in place of the slacked head. Short
            // prefills and continuations capture at their end;
            // opt-out/non-hybrid drop.
            const bool keep_slacked_head =
                (full_prompt || shift_rebuilt) && m_needs_prefix_snapshot && capture_at < seq_n;
            if (!keep_slacked_head)
                capture_prefix_snapshot(/*head=*/true);
        }

        // Shared with run_inference — see src/bridge/sampler_chain.h and #125.
        // SamplingConfig::is_greedy() also covers temperature 0, where the full
        // chain must not run (the repetition penalty can flip the argmax).
        // #175: reuse the chain on a continuation turn with unchanged sampling,
        // so penalty/RNG state crosses turn boundaries exactly as the KV does.
        const SamplingConfig sc = gp.sampling();
        if (full_prompt || !m_sampler || !same_chain(m_sampler_cfg, sc)) {
            const llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
            m_sampler.reset(llama_sampler_chain_init(sparams));
            add_sampler_stages(m_sampler.get(), sc, vocab);
            m_sampler_cfg = sc;
        }
        llama_sampler* sampler_chain = m_sampler.get();

        // A tool proposal carries its template's grammar (ADR 0005), a JSON
        // response format its schema's (#1169). It lives for this generate
        // only; a grammar that does not parse fails the request.
        LlamaSamplerPtr grammar(make_grammar_sampler(vocab, gp.grammar));
        if (!gp.grammar.empty()) {
            if (!grammar) {
                res.error_msg = "grammar did not parse";
                log_output("[xllama] session generate: " + res.error_msg + "\n");
                return res;
            }
            if (!gp.grammar.lazy &&
                !prefill_grammar(grammar.get(), vocab, gp.grammar.generation_prompt)) {
                res.error_msg = "grammar rejected the generation prompt";
                log_output("[xllama] session generate: " + res.error_msg + "\n");
                return res;
            }
        }

        const auto t_decode0 = std::chrono::steady_clock::now();

        // Clean stop at the context end (#173): each generated token needs a KV
        // slot, so the loop must not outrun n_ctx - (kv_len + prompt). Clamped
        // at 0 — an oversized full prompt yields a clean zero-token result.
        const int n_predict_eff = generation_room(gp.n_predict, m_n_ctx, kv_len + n_pf);

        // The loop itself lives in decode_loop.h, shared with run_inference —
        // see there for why. What stays here is what is genuinely this session's:
        // keeping m_kv_tokens in step with the KV cells, which the #170a prefix
        // diff and the #170b snapshot fingerprint both read.
        // A preserved string counts only when it is one token (llama-server rule).
        std::unordered_set<llama_token> preserved;
        for (const std::string& text : gp.preserved_tokens) {
            llama_token id = 0;
            if (llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), &id, 1,
                               false, true) == 1)
                preserved.insert(id);
        }

        DecodeLoopParams dlp;
        dlp.ctx = ctx;
        dlp.sampler = sampler_chain;
        dlp.vocab = vocab;
        dlp.n_predict = n_predict_eff;
        dlp.stop_sequences = &gp.stop_sequences;
        dlp.preserved_tokens = preserved.empty() ? nullptr : &preserved;
        dlp.grammar = grammar.get();
        dlp.abort_flag = gp.abort_flag;
        dlp.on_token = gp.on_token;
        dlp.on_accepted = [this](llama_token t) { m_kv_tokens.push_back(t); };
        dlp.decode_start = t_decode0;
        // W2: seed + live history is m_kv_tokens (prefill already recorded above).
        dlp.prompt_lookup = m_prompt_lookup;
        dlp.token_history = &m_kv_tokens;
        dlp.watchdog = &wd;
        // #680: the reasoning budget, armed inside the block when the prompt
        // already opened it (a template's thinking prefill).
        ReasoningBudgetMeter budget(
            gp.reasoning_budget,
            !thinking_prefill_at_end(gp.prompt, ThinkingMarkup::ThinkTags).empty());
        const std::vector<llama_token> reasoning_close =
            gp.reasoning_budget >= 0 ? tokenize_reasoning_close(vocab) : std::vector<llama_token>{};
        if (gp.reasoning_budget >= 0) {
            dlp.reasoning_budget = &budget;
            dlp.reasoning_close = &reasoning_close;
        }
        wd.enter_decode(n_predict_eff);
        DecodeLoopResult dlr = decode_loop(dlp, res.output_text);
        res.d3d12_decode = d3d12_meter.take("decode");
        const int n_generated = dlr.n_generated;

        res.t_eval_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0)
                .count();
        res.t_first_token_ms =
            dlr.first_token_ms > 0.0 ? res.t_p_eval_ms + dlr.first_token_ms : 0.0;
        // read res, not dlr, from here on
        finish_decode(std::move(dlr), res, wd, gp.abort_reason);
        // Process-wide peak, as the one-shot path and the ORT session report it.
        res.peak_ws_mb = peak_working_set_mb();
        // A cancelled verify batch may have advanced the sampler farther
        // than the retained prefix. A partial reply can still be displayed.
        if (!res.success || res.termination == DecodeTermination::Cancelled)
            invalidate_cache();
        if (!res.success) {
            log_output("[xllama] session generate: " + res.error_msg + "\n");
            return res;
        }
        if (const std::string note = decode_abort_note(res); !note.empty())
            log_output("[xllama] session generate: " + note + "\n");

        char log_buf[320];
        snprintf(log_buf, sizeof(log_buf),
                 "[xllama] session generate: n=%d prefill=%.1fms (%d tok) reuse=%d "
                 "drafted=%d spec_accept=%d ttft=%.1fms decode=%.1fms peak_ws_mb=%zu n_ctx=%d\n",
                 n_generated, res.t_p_eval_ms, res.n_p_eval, gp.reuse_kv && !gp.reset_kv,
                 res.n_drafted, res.n_spec_accepted, res.t_first_token_ms, res.t_eval_ms,
                 res.peak_ws_mb, res.n_ctx);
        log_output(log_buf);

        return res;
    } catch (const std::bad_alloc&) {
        if (m_ctx)
            invalidate_cache();
        InferenceResult res;
        res.error_msg = "out of memory";
        return res;
    }

    void invalidate_cache() {
        llama_synchronize(m_ctx.get());
        m_sampler.reset();
        m_kv_tokens.clear();
        drop_prefix_snapshot();
        llama_memory_clear(llama_get_memory(m_ctx.get()), true);
        touch_kv();
    }

    int count_tokens(const std::string& prompt) override {
        const llama_vocab* vocab = llama_model_get_vocab(m_model.get());
        // parse_special=true to match generate(): counting template markers as
        // plain text overcounts a chat prompt by ~70% (50 vs 29 tokens on a
        // 2-turn ChatML render), which skews the routing threshold.
        int32_t n = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                                   nullptr, 0, true, true);
        if (n == INT32_MIN)
            return 0;
        return -n;
    }

    EmbeddingResult embed(const EmbeddingParams& params) override {
        EmbeddingResult result;
        if (params.input.empty()) {
            result.error_msg = "input must not be empty";
            return result;
        }
        std::string ctx_error;
        if (!ensure_ctx(&ctx_error, true)) {
            result.error_msg = "failed to create embedding context: " + ctx_error;
            return result;
        }

        if (llama_model_has_encoder(m_model.get()) && llama_model_has_decoder(m_model.get())) {
            result.error_msg = "encoder-decoder models do not provide supported text embeddings";
            return result;
        }
        const llama_vocab* vocab = llama_model_get_vocab(m_model.get());
        int32_t n =
            llama_tokenize(vocab, params.input.data(), static_cast<int32_t>(params.input.size()),
                           nullptr, 0, true, true);
        if (n == INT32_MIN || n == 0) {
            result.error_msg = "input tokenization failed";
            return result;
        }
        std::vector<llama_token> tokens(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, params.input.data(), static_cast<int32_t>(params.input.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
        if (n <= 0) {
            result.error_msg = "input tokenization failed";
            return result;
        }
        tokens.resize(static_cast<size_t>(n));
        result.n_tokens = n;

        llama_context* ctx = m_ctx.get();
        const enum llama_pooling_type pooling = llama_pooling_type(ctx);
        if (pooling == LLAMA_POOLING_TYPE_RANK) {
            result.error_msg = "ranking GGUF models do not provide text embeddings";
            return result;
        }

        // Append EOS if the GGUF requests it and the sequence does not already end
        // in SEP or EOS. llama.cpp/examples/embedding/embedding.cpp warns when the
        // last token is neither. The tokenizer.ggml.add_eos_token flag is
        // authoritative; we append only when the tokenizer didn't already.
        const llama_token sep_token = llama_vocab_sep(vocab);
        const llama_token eos_token = llama_vocab_eos(vocab);
        if (llama_vocab_get_add_eos(vocab) && !tokens.empty()) {
            const llama_token last = tokens.back();
            if (last != sep_token && last != eos_token) {
                // Only append if it still fits in context after truncation.
                if (static_cast<int>(tokens.size()) < m_n_ctx) {
                    tokens.push_back(eos_token);
                }
            }
        }

        const int max_input_tokens = std::min(m_n_ctx, static_cast<int>(llama_n_batch(ctx)));
        if (static_cast<int>(tokens.size()) > max_input_tokens) {
            if (!params.truncate) {
                result.error_msg = "input exceeds embedding batch/context limit of " +
                                   std::to_string(max_input_tokens) +
                                   " tokens and truncate is false";
                return result;
            }
            // Trim to fit, keeping the tokens that matter for this pooling type.
            const PoolingType pool = static_cast<PoolingType>(static_cast<int>(pooling));
            trim_tokens_for_pooling(tokens, pool, max_input_tokens);
        }
        result.n_tokens = static_cast<int>(tokens.size());

        // Embedding requests share this context with chat. Drop any chat KV and
        // invalidate its token mirror; the next chat turn will prefill cleanly.
        m_kv_tokens.clear();
        drop_prefix_snapshot();
        llama_memory_clear(llama_get_memory(ctx), true);
        touch_kv();
        llama_set_embeddings(ctx, true);
        struct EmbeddingContextReset {
            llama_context* ctx;
            ~EmbeddingContextReset() {
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_set_embeddings(ctx, false);
            }
        } context_reset{ctx};

        llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
        if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
            llama_batch_free(batch);
            result.error_msg = "failed to allocate embedding batch";
            return result;
        }
        batch.n_tokens = static_cast<int32_t>(tokens.size());
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = tokens[static_cast<size_t>(i)];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i == batch.n_tokens - 1) ? 1 : 0;
        }
        const int32_t rc = llama_model_has_encoder(m_model.get()) ? gguf_encode_checked(ctx, batch)
                                                                  : gguf_decode_checked(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            result.error_msg =
                "llama.cpp failed to encode the embedding input (code " + std::to_string(rc) + ")";
            return result;
        }

        const int n_embd = llama_model_n_embd_out(m_model.get());
        const float* values = pooling == LLAMA_POOLING_TYPE_NONE
                                  ? llama_get_embeddings_ith(ctx, batch.n_tokens - 1)
                                  : llama_get_embeddings_seq(ctx, 0);
        if (!values || n_embd <= 0) {
            result.error_msg = "model/backend did not produce a sequence embedding";
            return result;
        }
        result.embedding.assign(values, values + n_embd);
        if (!normalize_embedding(result.embedding, params.dimensions, &result.error_msg))
            return result;
        result.success = true;
        return result;
    }

    // The text's tokens without special tokens: the pair's specials come from
    // build_rerank_pair, as llama-server tokenizes each side (rerank.h).
    std::vector<llama_token> tokenize_plain(const std::string& text) const {
        const llama_vocab* vocab = llama_model_get_vocab(m_model.get());
        const int32_t n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                                         nullptr, 0, /*add_special=*/false,
                                         /*parse_special=*/false);
        if (n == INT32_MIN || n >= 0)
            return {};
        std::vector<llama_token> out(static_cast<size_t>(-n));
        if (llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), out.data(), -n,
                           /*add_special=*/false, /*parse_special=*/false) < 0)
            return {};
        return out;
    }

    // One pair through the rank-pooling context: its relevance logit, or
    // nullopt with *err.
    std::optional<float> score_pair(const std::vector<llama_token>& pair, std::string* err) {
        llama_context* ctx = m_ctx.get();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_init(static_cast<int32_t>(pair.size()), 0, 1);
        struct BatchFree {
            llama_batch& batch;
            ~BatchFree() {
                llama_batch_free(batch);
            }
        } batch_free{batch};
        if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
            *err = "failed to allocate the rerank batch";
            return std::nullopt;
        }
        batch.n_tokens = static_cast<int32_t>(pair.size());
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = pair[static_cast<size_t>(i)];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i == batch.n_tokens - 1) ? 1 : 0;
        }
        const int32_t rc = llama_model_has_encoder(m_model.get()) ? gguf_encode_checked(ctx, batch)
                                                                  : gguf_decode_checked(ctx, batch);
        if (rc != 0) {
            *err = "llama.cpp failed to score a pair (code " + std::to_string(rc) + ")";
            return std::nullopt;
        }
        // Rank pooling: float[n_cls_out] per sequence; the first is the score.
        const float* score = llama_get_embeddings_seq(ctx, 0);
        if (!score || !std::isfinite(score[0])) {
            *err = "model did not produce a finite relevance score";
            return std::nullopt;
        }
        return score[0];
    }

    RerankResult rerank(const RerankParams& params) override {
        RerankResult result;
        if (!m_rerank) {
            result.error_msg = "this session was not opened as a reranker";
            return result;
        }
        if (params.query.empty() || params.documents.empty()) {
            result.error_msg =
                params.query.empty() ? "query must not be empty" : "documents must not be empty";
            return result;
        }
        std::string ctx_error;
        if (!ensure_ctx(&ctx_error, true)) {
            result.error_msg = "failed to create rerank context: " + ctx_error;
            return result;
        }
        llama_context* ctx = m_ctx.get();
        if (llama_pooling_type(ctx) != LLAMA_POOLING_TYPE_RANK ||
            llama_model_n_cls_out(m_model.get()) < 1) {
            result.error_msg = "model has no classifier head for rank pooling";
            return result;
        }

        const llama_vocab* vocab = llama_model_get_vocab(m_model.get());
        RerankPairSpecials specials;
        specials.bos = llama_vocab_bos(vocab);
        specials.eos = llama_vocab_eos(vocab);
        specials.sep = llama_vocab_sep(vocab);
        specials.add_bos = llama_vocab_get_add_bos(vocab);
        specials.add_eos = llama_vocab_get_add_eos(vocab);
        specials.add_sep = llama_vocab_get_add_sep(vocab);
        // Non-causal: a pair must fit one physical micro-batch (make_context_params).
        const int max_pair = std::min(m_n_ctx, static_cast<int>(llama_n_ubatch(ctx)));
        result.max_pair_tokens = max_pair;

        const std::vector<llama_token> query = tokenize_plain(params.query);
        if (query.empty()) {
            result.input_error = true;
            result.error_msg = "query tokenization failed";
            return result;
        }

        m_kv_tokens.clear();
        drop_prefix_snapshot();
        touch_kv();
        std::vector<float> scores;
        scores.reserve(params.documents.size());
        for (const std::string& document : params.documents) {
            bool truncated = false;
            const auto pair = build_rerank_pair(query, tokenize_plain(document), specials, max_pair,
                                                params.truncate, &truncated, &result.error_msg);
            if (!pair) {
                result.input_error = true;
                return result;
            }
            const std::optional<float> score = score_pair(*pair, &result.error_msg);
            if (!score)
                return result;
            scores.push_back(*score);
            result.n_tokens += static_cast<int>(pair->size());
            if (truncated)
                ++result.truncated_pairs;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        result.scores = std::move(scores);
        result.success = true;
        return result;
    }

    int context_length() const override {
        return m_n_ctx;
    }

    bool can_context_shift() const override {
        return m_can_shift;
    }

    void drop_prefix_snapshot() {
        m_prefix_tokens.clear();
        m_checkpoints.clear();
    }

    // Keeps the checkpoints of at most |n| tokens, and m_prefix_tokens to
    // those n, so it stays a prefix of m_kv_tokens.
    void retain_checkpoints_upto(size_t n) {
        m_checkpoints.erase(std::remove_if(m_checkpoints.begin(), m_checkpoints.end(),
                                           [n](const PrefixCheckpoint& k) { return k.n > n; }),
                            m_checkpoints.end());
        if (m_checkpoints.empty())
            m_prefix_tokens.clear();
        else if (m_prefix_tokens.size() > n)
            m_prefix_tokens.resize(n);
    }

    // Token ids of a template fragment (special tokens parsed, no BOS), as they
    // appear inside a rendered prompt.
    std::vector<llama_token> tokenize_special(const std::string& text) const {
        const llama_vocab* vocab = llama_model_get_vocab(m_model.get());
        int32_t n = -llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr,
                                    0, /*add_special=*/false, /*parse_special=*/true);
        if (n <= 0)
            return {};
        std::vector<llama_token> out(static_cast<size_t>(n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), out.data(), n,
                           false, true);
        if (n < 0)
            return {};
        out.resize(static_cast<size_t>(n));
        return out;
    }

    // A partial-state checkpoint (llama-server's "context checkpoint"): only the
    // state seq_rm cannot rebuild — the recurrent / conv cells of a hybrid —
    // at the current end of the KV. The attention KV is not copied: it stays
    // resident, and a restore truncates it back to the checkpoint instead.
    // For LFM2 that is a few hundred KiB instead of a copy of the whole KV.
    // A |head| replaces the previous head and is always taken, so a long
    // conversation holds one head, and a model whose state is too large for
    // the grid keeps the head as it did before #601. A grid checkpoint is
    // taken only while the grid fits kPrefixCheckpointGridBytes. A capture that
    // fails leaves the others: they are still valid prefixes.
    void capture_prefix_snapshot(bool head) {
        if (!m_needs_prefix_snapshot || !m_ctx || m_kv_tokens.empty()) {
            drop_prefix_snapshot();
            return;
        }
        const size_t n = m_kv_tokens.size();
        if (!m_checkpoints.empty() && m_checkpoints.back().n >= n)
            return; // already held, or the sequence is no longer this one's
        PrefixCheckpoint c;
        c.n = n;
        c.head = head;
        try {
            const size_t size = llama_state_seq_get_size_ext(m_ctx.get(), 0, kPartialState);
            if (!head) {
                size_t held = 0;
                for (const PrefixCheckpoint& k : m_checkpoints)
                    if (!k.head)
                        held += k.blob.size();
                if (!prefix_checkpoint_fits(held, size))
                    return; // over the grid budget: the head is still captured
            }
            c.blob.resize(size);
            const size_t used =
                llama_state_seq_get_data_ext(m_ctx.get(), c.blob.data(), size, 0, kPartialState);
            if (used == 0)
                return;
            c.blob.resize(used);
        } catch (const std::exception&) {
            return;
        }
        if (head) {
            m_checkpoints.erase(std::remove_if(m_checkpoints.begin(), m_checkpoints.end(),
                                               [](const PrefixCheckpoint& k) { return k.head; }),
                                m_checkpoints.end());
        }
        m_checkpoints.push_back(std::move(c));
        m_prefix_tokens = m_kv_tokens;
    }

    // Put the recurrent state back to checkpoint |index|, then drop the
    // attention cells from its n on, and the checkpoints past it, which no
    // longer match the cache. Requires the attention KV [0, n) to be the
    // checkpoint's (plan_prefix_snapshot checks common >= n). Once the
    // recurrent cell sits at n-1, the hybrid seq_rm(n, -1) is a plain tail
    // erase and succeeds; a false return means the cache is not what the
    // checkpoint assumed, and the caller clears and re-prefills.
    bool restore_prefix_snapshot(size_t index) {
        if (!m_ctx || index >= m_checkpoints.size())
            return false;
        const PrefixCheckpoint& c = m_checkpoints[index];
        if (c.blob.empty() || c.n > m_prefix_tokens.size())
            return false;
        try {
            const size_t used = llama_state_seq_set_data_ext(m_ctx.get(), c.blob.data(),
                                                             c.blob.size(), 0, kPartialState);
            if (used == 0)
                return false;
            if (!llama_memory_seq_rm(llama_get_memory(m_ctx.get()), 0, static_cast<llama_pos>(c.n),
                                     -1))
                return false;
        } catch (const std::exception&) {
            return false;
        }
        retain_checkpoints_upto(c.n);
        return true;
    }

    // --- #170b: KV state files ---------------------------------------------
    //
    // Layout: one text header line, then the resident token ids, then the raw
    // sequence state. Everything the pin does NOT check lives in the header —
    // it validates cache shape only, so a re-quantized build of the same model
    // or the same model with a LoRA applied would load this file and generate
    // silent garbage.

    static constexpr const char* kStateMagic = "xllama-kv";
    static constexpr int kStateVersion = 1;
    // Optional trailer after the state blob (format unchanged for old readers).
    static constexpr const char* kCheckpointMagic = "xllama-ckpt";
    // AppContainer dislikes very large single reads: ORT's 1 GB
    // ReadFileIntoBuffer had to come down to 16 MB before errcode 1450
    // (ERROR_NO_SYSTEM_RESOURCES) stopped appearing (uwp-constraints §9), and
    // llama_file's own path would move this blob in 64 MB slices. Stay well
    // under the known-good bound.
    static constexpr size_t kIoChunk = 8u << 20;
    // A sane ceiling for a declared blob size: refuse to allocate for a
    // corrupt or hostile header instead of trying and dying (kv_store.h).
    static constexpr size_t kMaxStateBytes = static_cast<size_t>(kKvStateMaxBytes);

    static FILE* open_state_file(const std::string& path, const char* mode) {
    #ifdef XLLAMA_UWP
        const std::string m(mode);
        return _wfopen(utf8_to_wstring(path).c_str(), std::wstring(m.begin(), m.end()).c_str());
    #else
        return std::fopen(path.c_str(), mode);
    #endif
    }

    static bool io_chunked(FILE* fp, void* data, size_t n, bool write) {
        auto* p = static_cast<uint8_t*>(data);
        for (size_t off = 0; off < n;) {
            const size_t want = std::min(kIoChunk, n - off);
            const size_t got =
                write ? std::fwrite(p + off, 1, want, fp) : std::fread(p + off, 1, want, fp);
            if (got != want)
                return false;
            off += want;
        }
        return true;
    }

    // Identity of the weights + context this cache was built on. Computed
    // after ensure_ctx() so it reflects the kv_q8 fallback (#171), not the
    // request.
    std::string state_fingerprint() const {
        char desc[192] = {};
        llama_model_desc(m_model.get(), desc, sizeof(desc) - 1);
        char buf[320];
        snprintf(buf, sizeof(buf), "v%d n_ctx=%d kv_q8=%d lora=%.4f params=%llu %s", kStateVersion,
                 m_n_ctx, m_kv_q8 ? 1 : 0, m_adapter ? m_lora_scale : 0.0f,
                 static_cast<unsigned long long>(llama_model_n_params(m_model.get())), desc);
        return std::string(buf) + (m_context_has_resident_flash_kv ? " resident_flash_kv=1" : "");
    }

    bool save_state(const std::string& path, std::string* err, std::size_t max_bytes) override {
        if (!ensure_ctx(err))
            return false;
        if (m_kv_tokens.empty()) {
            if (err)
                *err = "no resident KV to save";
            return false;
        }

        std::vector<uint8_t> blob;
        size_t n_state = 0;
        try {
            // Size first: the reader refuses anything past kMaxStateBytes, and a
            // long dense context can hold gigabytes, so check before copying.
            const size_t want = llama_state_seq_get_size(m_ctx.get(), 0);
            const size_t cap = max_bytes > 0 ? std::min(max_bytes, kMaxStateBytes) : kMaxStateBytes;
            if (want > cap) {
                if (err)
                    *err = "KV state " + std::to_string(want >> 20) + " MB for " +
                           std::to_string(m_kv_tokens.size()) + " tokens is over the " +
                           std::to_string(cap >> 20) + " MB snapshot cap";
                return false;
            }
            blob.resize(want);
            n_state = llama_state_seq_get_data(m_ctx.get(), blob.data(), blob.size(), 0);
        } catch (const std::exception& e) {
            if (err)
                *err = std::string("state_seq_get_data threw: ") + e.what();
            return false;
        }
        if (n_state == 0) {
            if (err)
                *err = "llama_state_seq_get_data failed";
            return false;
        }

        // Write to a sibling temp and rename: a half-written file is tens of
        // MB of garbage that the loader can only reject after reading it all,
        // and a crash mid-write must not leave one behind.
        const std::string tmp = path + ".tmp";
        FILE* fp = open_state_file(tmp, "wb");
        if (!fp) {
            if (err)
                *err = "cannot open " + tmp;
            return false;
        }
        char hdr[512];
        const int hn = snprintf(hdr, sizeof(hdr), "%s\t%zu\t%zu\t%s\n", kStateMagic, n_state,
                                m_kv_tokens.size(), state_fingerprint().c_str());
        bool ok = hn > 0 && static_cast<size_t>(hn) < sizeof(hdr) &&
                  std::fwrite(hdr, 1, static_cast<size_t>(hn), fp) == static_cast<size_t>(hn);
        ok = ok && io_chunked(fp, m_kv_tokens.data(), m_kv_tokens.size() * sizeof(llama_token),
                              /*write=*/true);
        ok = ok && io_chunked(fp, blob.data(), n_state, /*write=*/true);
        // Optional trailer: the hybrid prefix checkpoint (partial state at n
        // tokens), so a conversation restored from disk can still restore its
        // head when the next prompt diverges in the tail, instead of
        // re-prefilling everything (the upstream slot-save pattern, #26004).
        // Readers that predate it stop after the state blob and never see it.
        // Only the longest checkpoint is written, so the format older builds
        // read is unchanged; the grid is rebuilt by the next long prefill.
        PrefixCheckpoint* last = m_checkpoints.empty() ? nullptr : &m_checkpoints.back();
        const bool write_ckpt = last != nullptr && !last->blob.empty() &&
                                last->n <= m_prefix_tokens.size() &&
                                tokens_are_prefix(m_prefix_tokens, m_kv_tokens);
        if (ok && write_ckpt) {
            char ck[96];
            const int cn = snprintf(ck, sizeof(ck), "%s\t%zu\t%zu\n", kCheckpointMagic, last->n,
                                    last->blob.size());
            ok = cn > 0 && static_cast<size_t>(cn) < sizeof(ck) &&
                 std::fwrite(ck, 1, static_cast<size_t>(cn), fp) == static_cast<size_t>(cn) &&
                 io_chunked(fp, last->blob.data(), last->blob.size(), /*write=*/true);
        }
        // Flush to the device before the rename publishes it (atomic_file.h).
        ok = ok && std::fflush(fp) == 0 && flush_file_to_device(fp);
        ok = (std::fclose(fp) == 0) && ok;

        std::error_code ec;
        if (!ok) {
            std::filesystem::remove(tmp, ec);
            if (err)
                *err = "write failed (disk full?)";
            return false;
        }
        // Not replace_file_checked: a snapshot is tens of MB, and holding the
        // shared writer mutex for it would stall chat saves.
        bool moved = false;
        if (!durable_rename(std::filesystem::u8path(tmp), std::filesystem::u8path(path), ec,
                            &moved)) {
            std::error_code ignored;
            if (!moved)
                std::filesystem::remove(std::filesystem::u8path(tmp), ignored);
            if (err)
                *err = (moved ? "saved but not flushed: " : "rename failed: ") + ec.message();
            return false;
        }
        char lb[160];
        snprintf(lb, sizeof(lb), "[xllama] session: KV state saved — %zu tokens, %.1f MB (#170b)\n",
                 m_kv_tokens.size(), (double)n_state / (1024.0 * 1024.0));
        log_output(lb);
        return true;
    }

    bool load_state(const std::string& path, std::string* err) override {
        if (!ensure_ctx(err))
            return false;
        FILE* fp = open_state_file(path, "rb");
        if (!fp) {
            if (err)
                *err = "no state file at " + path;
            return false;
        }
        struct Closer {
            FILE* f;
            ~Closer() {
                if (f)
                    std::fclose(f);
            }
        } closer{fp};

        char hdr[512] = {};
        if (!std::fgets(hdr, sizeof(hdr), fp)) {
            if (err)
                *err = "empty state file";
            return false;
        }
        std::string line(hdr);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
            line.pop_back();
        // magic \t n_state \t n_tokens \t fingerprint(rest of line)
        std::string field[3];
        size_t pos = 0;
        for (auto& f : field) {
            const size_t t = line.find('\t', pos);
            if (t == std::string::npos) {
                if (err)
                    *err = "malformed state header";
                return false;
            }
            f = line.substr(pos, t - pos);
            pos = t + 1;
        }
        if (field[0] != kStateMagic) {
            if (err)
                *err = "not an xllama KV state file";
            return false;
        }
        if (line.substr(pos) != state_fingerprint()) {
            // The common, expected case: model / n_ctx / KV-quant / LoRA
            // changed since the file was written. Not an error worth shouting
            // about — the caller just prefills.
            if (err)
                *err = "state file belongs to a different model or context";
            return false;
        }
        size_t n_state = 0, n_tokens = 0;
        try {
            n_state = std::stoull(field[1]);
            n_tokens = std::stoull(field[2]);
        } catch (const std::exception&) {
            if (err)
                *err = "malformed state header";
            return false;
        }
        if (n_state == 0 || n_state > kMaxStateBytes || n_tokens == 0 ||
            n_tokens > static_cast<size_t>(m_n_ctx)) {
            if (err)
                *err = "state header out of range";
            return false;
        }

        std::vector<llama_token> tokens;
        size_t used = 0;
        {
            // Release the serialized sequence before reading the optional checkpoint.
            std::vector<uint8_t> blob;
            try {
                tokens.resize(n_tokens);
                blob.resize(n_state);
            } catch (const std::bad_alloc&) {
                if (err)
                    *err = "out of memory";
                return false;
            }
            if (!io_chunked(fp, tokens.data(), n_tokens * sizeof(llama_token), /*write=*/false) ||
                !io_chunked(fp, blob.data(), n_state, /*write=*/false)) {
                if (err)
                    *err = "state file truncated";
                return false;
            }
            try {
                used = llama_state_seq_set_data(m_ctx.get(), blob.data(), blob.size(), 0);
            } catch (const std::exception& e) {
                if (err)
                    *err = std::string("state_seq_set_data threw: ") + e.what();
            }
        }
        touch_kv(); // the cells are the file's now, or cleared below
        if (used == 0) {
            // The pin rolls its own read back, but the bookkeeping is ours.
            llama_memory_clear(llama_get_memory(m_ctx.get()), true);
            m_kv_tokens.clear();
            drop_prefix_snapshot();
            if (err && err->empty())
                *err = "llama_state_seq_set_data rejected the file";
            return false;
        }
        m_kv_tokens = std::move(tokens);
        // The file's state includes generated tokens, so it is not itself a
        // prefix checkpoint. The optional trailer is: a partial state taken at
        // n <= n_tokens tokens of this same sequence. A missing or malformed
        // trailer only means no checkpoint — the load itself stands.
        drop_prefix_snapshot();
        read_checkpoint_trailer(fp);
        char lb[200];
        snprintf(lb, sizeof(lb),
                 "[xllama] session: KV state loaded — %zu tokens, %.1f MB, checkpoint %zu "
                 "tokens (#170b)\n",
                 m_kv_tokens.size(), (double)n_state / (1024.0 * 1024.0), m_prefix_tokens.size());
        log_output(lb);
        return true;
    }

    // Reads the optional "xllama-ckpt\t<n>\t<bytes>\n" + blob after the state.
    void read_checkpoint_trailer(FILE* fp) {
        if (!m_needs_prefix_snapshot)
            return;
        char line[96] = {};
        if (!std::fgets(line, sizeof(line), fp))
            return; // a file without a checkpoint
        unsigned long long n = 0, bytes = 0;
        char magic[16] = {};
        if (std::sscanf(line, "%15[^\t]\t%llu\t%llu", magic, &n, &bytes) != 3 ||
            std::string(magic) != kCheckpointMagic || n == 0 || n > m_kv_tokens.size() ||
            bytes == 0 || bytes > kMaxStateBytes)
            return;
        try {
            PrefixCheckpoint c;
            c.n = static_cast<size_t>(n);
            c.head = true;
            c.blob.resize(static_cast<size_t>(bytes));
            if (!io_chunked(fp, c.blob.data(), c.blob.size(), /*write=*/false))
                return;
            m_prefix_tokens.assign(m_kv_tokens.begin(),
                                   m_kv_tokens.begin() + static_cast<std::ptrdiff_t>(n));
            m_checkpoints.push_back(std::move(c));
        } catch (const std::bad_alloc&) {
            // The full sequence has been restored. A future branch can prefill again.
            drop_prefix_snapshot();
        }
    }
};

namespace detail {
// Everything a GGUF load is decided from, built once for both the load and
// the memory estimate.
struct LlamaLoadPlan {
    std::string path; // the .gguf file
    llama_model_params mparams;
    int gpu_layers = 0;
    int n_threads = 0;
    int n_ctx = 0;                     // bound_gguf_n_ctx(request, n_ctx_train)
    int n_ctx_train = 0;               // the model's trained context; 0 when unknown
    llama_context_params chat_cparams; // the context ensure_ctx() will create
};

std::optional<LlamaLoadPlan> plan_llama_load(const SessionParams& sp, std::string* err) {
    // resolve_model_path yields a FILE path on Linux (a direct .gguf) but the
    // model DIRECTORY on UWP (catalogue layout LocalState\models\<name>\). llama
    // loads a file, so descend into a directory and pick the single .gguf inside.
    // Exclude LoRA basename so dirs with model.gguf + adapter.gguf load the base.
    std::string lora_base;
    if (!sp.lora_path.empty())
        lora_base = std::filesystem::path(sp.lora_path).filename().string();
    LlamaLoadPlan plan;
    std::string pick_err;
    plan.path = first_gguf_in_dir(resolve_model_path(sp.model_path), lora_base, &pick_err);
    if (plan.path.empty()) {
        if (err)
            *err = !pick_err.empty()
                       ? pick_err
                       : "no .gguf file in model dir: " + resolve_model_path(sp.model_path);
        return std::nullopt;
    }
    plan.mparams = llama_model_default_params();
    plan.gpu_layers = apply_gguf_gpu_layers(sp.n_gpu_layers, plan.mparams, plan.path);
    plan.n_threads = sp.n_threads > 0 ? sp.n_threads : detect_threads_llama();
    // #570: the model's trained context bounds n_ctx; memory is the
    // admission's decision (admit_memory, below in create_llama).
    plan.n_ctx_train = gguf_context_length(plan.path);
    plan.n_ctx = bound_gguf_n_ctx(sp.n_ctx, plan.n_ctx_train);
    if (plan.n_ctx < session_n_ctx(sp.n_ctx))
        log_output("[xllama] Session: n_ctx " + std::to_string(session_n_ctx(sp.n_ctx)) +
                   " capped at the model's trained context " + std::to_string(plan.n_ctx) + "\n");
    // A reranker opens only its rank-pooling context, so that is what the load
    // admits (#558).
    plan.chat_cparams =
        make_context_params(plan.n_ctx, plan.n_threads, sp.n_batch, sp.n_ubatch, plan.gpu_layers,
                            sp.kv_q8, sp.prompt_lookup, /*for_embedding=*/false, sp.rerank);
    plan.chat_cparams.offload_kqv |=
        sp.resident_flash_kv && !sp.rerank && sp.lora_path.empty() && plan.gpu_layers > 0 &&
        ggml_d3d12_flash_decode_ready() &&
        d3d12_flash_context_supported(plan.path, plan.n_ctx,
                                      plan.chat_cparams.flash_attn_type ==
                                          LLAMA_FLASH_ATTN_TYPE_ENABLED,
                                      plan.chat_cparams.type_k, plan.chat_cparams.type_v);
    return plan;
}

std::optional<SessionMemory> estimate_llama(const SessionParams& sp, std::string* err) {
    const std::optional<LlamaLoadPlan> plan = plan_llama_load(sp, err);
    if (!plan)
        return std::nullopt;
    install_llama_log();
    return estimate_session_memory(plan->path, plan->mparams, plan->chat_cparams);
}

std::unique_ptr<Session> create_llama(const SessionParams& sp, std::string* err) {
    const std::optional<LlamaLoadPlan> plan = plan_llama_load(sp, err);
    if (!plan)
        return nullptr;
    const std::string& abs_path = plan->path;
    llama_model_params mparams = plan->mparams;
    auto chat_cparams = plan->chat_cparams;
    const bool resident_requested =
        sp.resident_flash_kv && plan->gpu_layers > 0 && chat_cparams.offload_kqv;
    bool resident_admitted = false;
    const int gpu_layers = plan->gpu_layers;
    const int n_threads = plan->n_threads;
    int n_ctx = plan->n_ctx;

    install_llama_log();
    // Admission before any weight is read: the dry run sizes weights, context
    // (the real per-layer KV and recurrent state) and compute buffers for the
    // context this session will create, against the app's memory limit and
    // the GPU budget.
    {
        auto need = estimate_session_memory(abs_path, mparams, chat_cparams);
        if (resident_requested) {
            const auto v = admit_resident_flash_kv(need, n_ctx, working_set_mb(),
                                                   app_memory_limit_mb(), gpu_mem_info(), 0);
            resident_admitted = v.ok;
            if (!v.ok) {
                log_output("[xllama] session: resident Flash KV fallback: " + v.message + "\n");
                chat_cparams.offload_kqv = false;
                need = estimate_session_memory(abs_path, mparams, chat_cparams);
            }
        }
        if (need)
            log_output("[xllama] Session: memory estimate n_ctx=" + std::to_string(n_ctx) +
                       " (n_ctx_train " + std::to_string(plan->n_ctx_train) + ") host " +
                       std::to_string(need->host_mb()) + " MB (weights " +
                       std::to_string(need->host_model_mb) + ", context " +
                       std::to_string(need->host_context_mb) + ", compute " +
                       std::to_string(need->host_compute_mb) + "), device " +
                       std::to_string(need->device_mb) + " MB, " +
                       std::to_string(working_set_mb()) + " MB in use\n");
        else {
            // No admission without the estimate: keep the fixed bound that
            // held before the dry run existed (#570).
            const int bounded = bound_unadmitted_n_ctx(n_ctx);
            log_output("[xllama] Session: memory dry run failed; loading without admission" +
                       (bounded < n_ctx ? std::string(", n_ctx ") + std::to_string(n_ctx) +
                                              " bounded to " + std::to_string(bounded)
                                        : std::string()) +
                       "\n");
            n_ctx = bounded;
        }
        const ::xllama::MemoryVerdict v =
            resident_admitted ? MemoryVerdict{} : admit_memory(need, n_ctx);
        if (!v.ok) {
            log_output("[xllama] Session: " + v.message + "\n");
            if (err)
                *err = v.message;
            return nullptr;
        }
    }
    llama_model* raw_model = gguf_load_checked(abs_path.c_str(), mparams);
    log_gguf_ws("after model load");
    if (!raw_model) {
        if (err)
            *err = "failed to load model: " + abs_path;
        return nullptr;
    }

    LlamaAdapterLoraPtr adapter;
    if (!sp.lora_path.empty()) {
        llama_adapter_lora* raw_ad = gguf_adapter_checked(raw_model, sp.lora_path.c_str());
        if (!raw_ad) {
            llama_model_free(raw_model);
            if (err)
                *err = "failed to load LoRA adapter: " + sp.lora_path;
            return nullptr;
        }
        adapter.reset(raw_ad);
        log_output("[xllama] Session: GGUF LoRA adapter loaded (runtime)\n");
    }

    log_output("[xllama] Session: GGUF model loaded via llama.cpp (persistent)\n");
    return std::make_unique<LlamaSession>(
        LlamaModelPtr(raw_model), std::move(adapter), sp.lora_scale, n_ctx, n_threads, sp.n_batch,
        sp.n_ubatch, sp.kv_q8, sp.prompt_lookup, sp.prefix_snapshots, gpu_layers, abs_path, mparams,
        sp.rerank, resident_admitted);
}
} // namespace detail

} // namespace xllama

#endif // XLLAMA_USE_LLAMA
