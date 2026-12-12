// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include "xllama/inference_progress.h"
#include "xllama/memory_admission.h"
#include "xllama/sampling.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

/// The shipping context size.
///
/// Every surface that opens a context (chat UI, LAN API, Session default, CLI
/// default) reads this constant. The trimmer budget `kMaxPromptTokens`
/// (routing_policy.h) is sized against it.
inline constexpr int kDefaultNCtx = 2048;

/// The reply limit when nothing sets one: the GUI setting's default
/// (app_settings.h) and the LAN API default at a full context
/// (default_max_tokens, api_policy.h). gui_max_tokens recognises an untouched
/// GUI setting by this value, so both surfaces read this one constant.
inline constexpr int kDefaultNPredict = 512;

// ---------------------------------------------------------------------------
// Inference configuration
// ---------------------------------------------------------------------------

/// Configuration for a single inference call.
///
/// Used by the CLI, benchmarks, and the `run_inference()` function. Most fields
/// have defaults so callers only set what they want to change.
struct InferenceParams {
    /// Path to model. Linux: absolute path; UWP: filename in LocalFolder.
    std::string model_path;

    /// Input prompt text.
    std::string prompt;

    /// Max tokens to generate (default: 128).
    int n_predict = 128;

    /// Context size (default: kDefaultNCtx = 2048).
    int n_ctx = kDefaultNCtx;

    /// Override for the engine's max_length.
    ///   0  = derive as min(n_ctx, n_prompt + n_predict) (bench default)
    ///  -1  = saturate to n_ctx (what Session::generate ships)
    ///  >0  = explicit, clamped to (n_prompt+1, n_ctx]
    int max_length_override = 0;

    /// Thread count (0 = auto-detect).
    int n_threads = 0;

    /// Which repetition of a repeated bench this run is (0 = not a bench).
    /// Written verbatim into the bench CSV's run_index column.
    int run_index = 0;

    /// llama.cpp prefill batching (GGUF path only; 0 = default).
    int n_batch = 0;
    int n_ubatch = 0;

    /// Quantize KV cache to q8_0 (GGUF path only).
    bool kv_q8 = false;

    /// Flash attention for the GGUF context: -1 = llama.cpp's auto (enabled
    /// where the backend supports it, the CPU included), 0 = off, 1 = on.
    /// kv_q8 forces it on. A bench knob (#582); sessions keep auto.
    int flash_attn = -1;
    bool resident_flash_kv = false;               // diagnostic inference and logits only
    std::size_t resident_flash_budget_cap_mb = 0; // zero uses the DXGI budget

    /// GGUF layers whose weight matmuls run on the d3d12 backend (0 = CPU,
    /// docs/gguf-gpu-decode.md). Ignored where D3D12 is unavailable.
    int n_gpu_layers = 0;

    /// Bench only: decode exactly n_predict tokens, through end-of-generation
    /// (stop sequences should be cleared too). Default off.
    bool ignore_eog = false;

    /// Sampling defaults from `xllama/sampling.h`.
    float temperature = sampling_defaults::kTemperature;
    float top_p = sampling_defaults::kTopP;
    int top_k = sampling_defaults::kTopK;
    float repetition_penalty = sampling_defaults::kRepetitionPenalty;
    uint32_t seed = sampling_defaults::kSeed;

    /// Deterministic argmax decode (prerequisite for cross-backend logit parity).
    bool greedy = false;

    /// Build a `SamplingConfig` from the sampling fields.
    SamplingConfig sampling() const {
        return SamplingConfig{temperature, top_p, top_k, repetition_penalty, seed, greedy};
    }

    /// System message for chat template (empty = built-in default).
    std::string system_prompt;

    /// Dump last prefill-token logit vector to this path (+ `.json` sidecar).
    std::string dump_logits_path;

    /// With dump_logits_path: also dump the logits of every `stride`-th prompt
    /// position (and the last) to `<path>.positions.bin` (+ `.json`), for the
    /// ADR 0010 distribution comparison. 0 = last token only. llama.cpp path;
    /// not combined with tensor capture.
    int dump_logits_stride = 0;

    /// #420 diagnostic: capture matching intermediate tensors of the prompt
    /// prefill into this directory (llama.cpp path only). Both fields must be
    /// set; see tensor_capture.h for the spec syntax and the record format.
    std::string tensor_capture_dir;
    std::string tensor_capture_spec;

    /// Stop strings; generation ends when output ends with any of these.
    std::vector<std::string> stop_sequences;

    /// `prompt` is the model's rendered chat template, so its markers are
    /// tokenised as special tokens. Set by apply_chat_template (chat_prompt.h),
    /// which does the rendering; `--chat` sets it to ask the CLI for that call.
    /// False = a raw prompt, whose markers stay plain text.
    bool chat_template = false;

    /// --think: apply_chat_template renders the thinking path (chat_format_for
    /// with thinking on) instead of the model's default. CLI only.
    bool chat_thinking = false;

    /// GGUF LoRA adapter path (llama.cpp path only; empty = off).
    std::string lora_path;
    float lora_scale = 1.0f;

    /// Draft-free prompt-lookup speculative decoding (GGUF path only; default OFF).
    bool prompt_lookup = false;

    /// Reasoning budget in tokens (#680, reasoning_budget.h): -1 = none. The
    /// decode loop closes a <think> block that reaches it. GGUF path only; the
    /// ORT path refuses a run that sets one.
    int reasoning_budget = -1;

    /// Probe CPU memory bandwidth and exit (no model load).
    bool run_membw = false;

    /// Probe disk (NVMe) read bandwidth and exit (no model load).
    bool run_diskbw = false;

    /// Probe GPU STREAM bandwidth and exit (D3D12; non-Windows reports unavailable).
    bool run_gpubw = false;

    /// Probe Q4_K GEMV density and exit (D3D12 CS; not a backend).
    bool run_gpugemv = false;

    /// GGUF GPU decode probe D1: print the cost-model projection and exit.
    bool run_gpustep = false;

    /// Evaluate this gpustep CSV against the D1 gates and exit (empty = off).
    std::string gpustep_verdict_csv;
    std::string gpubw_verdict_csv;   // --gpubw-verdict <csv>
    std::string gpugemv_verdict_csv; // --gpugemv-verdict <csv>

    /// Probe heap ceiling and exit (no model load).
    bool run_ramceil = false;

    /// Validate a TrainingJob JSON and exit (no model).
    bool run_validate_train_job = false;

    /// Shell out to the host training runner (from a TrainingJob JSON).
    bool run_train_job = false;

    /// Print training capability matrix and exit.
    bool run_training_capabilities = false;

    /// Render tool training samples (JSONL) through -m's chat template and
    /// tokenizer to stdout, and exit (train_render.h).
    std::string train_samples_path;

    /// Run embedding smoke test and exit (load model, embed inputs, report metrics).
    bool run_embed = false;

    /// Embedding input strings for --embed mode.
    std::vector<std::string> embed_inputs;

    /// Requested embedding dimensions for --embed mode (0 = native).
    int embed_dimensions = 0;

    /// Path to TrainingJob JSON (for --train-job / --validate-train-job).
    std::string train_job_path;

    /// UI callback: status changes (e.g. "loading model"). Called from inference thread.
    std::function<void(const std::string&)> on_status;

    /// UI callback: per-token text piece. Called from inference thread; copy before return.
    std::function<void(std::string_view)> on_token;

    /// Stream generated pieces to stdout (interactive CLI; off by default).
    bool echo_stdout = false;

    /// Atomic flag set from UI thread to request early termination.
    std::atomic<bool>* abort_flag = nullptr;

    /// What the owner of abort_flag means by setting it; the log and error_msg
    /// name it ("aborted (stop requested)", abort_reason.h).
    AbortReason abort_reason = AbortReason::Requested;

    /// Decode progress log cadence (tokens). 0 = disable token cadence.
    int decode_log_every_n = kDefaultDecodeLogEveryN;
    /// Decode progress log cadence (milliseconds). 0 = disable time cadence.
    int decode_log_every_ms = kDefaultDecodeLogEveryMs;
    /// Stall watchdog (seconds). 0 = disable. See inference_progress.h.
    int stall_timeout_s = kDefaultInferStallTimeoutS;

    InferenceProgressConfig progress() const {
        return InferenceProgressConfig{decode_log_every_n, decode_log_every_ms, stall_timeout_s};
    }
};

/// Resolve the max_length for inference.
///
/// @param n_ctx        Session context size.
/// @param n_prompt     Number of prompt tokens.
/// @param n_predict    Max tokens to generate.
/// @param override_v   Override value (<0=saturate to n_ctx, 0=derive, >0=explicit).
/// @return             The effective max_length.
inline int resolve_max_length(int n_ctx, int n_prompt, int n_predict, int override_v) {
    if (override_v < 0)
        return n_ctx;
    if (override_v > 0)
        return std::clamp(override_v, n_prompt + 1, n_ctx);
    // 64-bit: an INT_MAX n_predict (CLI, bench) must saturate to n_ctx (F01).
    return static_cast<int>(std::min<int64_t>(n_ctx, int64_t{n_prompt} + n_predict));
}

/// Terminal reason reported by the GGUF backend.
enum class DecodeTermination {
    Unspecified, // backend did not report a decode outcome
    TokenLimit,
    EndOfGeneration,
    StopSequence,
    Cancelled, // caller stopped between steps, with a consistent prefix
    NoKvSlot,
    BackendAbort,
    InvalidBatch,
    BackendFailure,
    RewindFailure,
    Stalled,
};

/// D3D12 backend work in one phase of a GGUF run (#833): the dispatch and
/// submission counters of ggml_d3d12_take_stats (ggml_d3d12.h, D3d12PhaseStats),
/// copied without the timings so this header stays free of the backend.
struct D3d12PhaseTotals {
    std::uint64_t dispatches = 0;  // MUL_MAT + GET_ROWS
    std::uint64_t submissions = 0; // ExecuteCommandLists + fence wait
};

/// Tokens a run may generate: the request, bounded by what is left of the
/// context after the tokens already in it. Never negative. One rule for
/// LlamaSession::generate and run_inference.
inline constexpr int generation_room(int n_predict, int n_ctx, int n_used) {
    const int room = n_ctx - n_used;
    const int want = n_predict < room ? n_predict : room;
    return want > 0 ? want : 0;
}

/// Result of an inference call.
struct InferenceResult {
    /// Whether generation succeeded.
    bool success = false;

    /// The context the run used, in tokens, as the backend reports it after
    /// creating it: the request bounded by the model's trained context
    /// (bound_gguf_n_ctx), and raised to llama.cpp's minimum when smaller.
    /// 0 when the backend did not report it.
    int n_ctx = 0;

    /// What the session's memory admission says about this load
    /// (memory_admission.h). run_inference computes and reports it and does
    /// not refuse on it: the GUI and the LAN API are where a load is refused,
    /// and a benchmark row must stay reproducible. Unset when it was not
    /// computed (ORT, or the dry run failed).
    std::optional<MemoryVerdict> memory_admission;

    /// Model load time (ms).
    double t_load_ms = 0.0;

    /// Prefill time (ms).
    double t_p_eval_ms = 0.0;

    /// Decode time (ms).
    double t_eval_ms = 0.0;

    /// Time from the start of prefill until the first generated token is ready.
    /// This is the interactive time-to-first-token (TTFT), in milliseconds.
    double t_first_token_ms = 0.0;

    /// Number of prefill tokens evaluated. Smaller than n_prompt when a session
    /// reuses a resident KV prefix (#170a); use it for prefill throughput.
    int n_p_eval = 0;

    /// Length of the prompt passed to this call, in tokens, whatever was reused.
    /// This is what an API reports as usage.prompt_tokens (#335).
    int n_prompt = 0;

    /// Number of decode tokens generated.
    int n_eval = 0;

    /// True if stopped on a stop sequence; false if capped by n_predict/EOS.
    bool ended_with_stop = false;

    /// Max length actually requested of the engine.
    /// On DirectML this controls prefill throughput. 0 = N/A (GGUF).
    int max_length = 0;

    /// Peak working set size (MB).
    size_t peak_ws_mb = 0;

    /// Per-process GPU memory usage after model load (0 = N/A).
    size_t gpu_mem_mb = 0;

    /// OS-granted GPU budget for this process (0 = N/A).
    size_t gpu_budget_mb = 0;

    /// GGUF layers llama.cpp placed on the d3d12 backend (0 = CPU run): the
    /// request capped at the model's layers + 1 (the output layer), as the load
    /// log's "offloaded N/M". A layer count does not prove GPU execution; see
    /// gpu_weight_bytes and the D3D12 phase counters below.
    int gpu_layers = 0;

    /// Weight bytes in the d3d12 backend's D3D12_Weights buffer type, measured
    /// from llama.cpp's buffer breakdown (0 = CPU run or nothing moved).
    std::uint64_t gpu_weight_bytes = 0;

    /// D3D12 counters for prefill and decode, set only when the backend ran and
    /// reported that phase. Unset means not measured, which the bench CSV writes
    /// as an empty cell; a measured phase with no GPU work is {0, 0}.
    std::optional<D3d12PhaseTotals> d3d12_prefill;
    std::optional<D3d12PhaseTotals> d3d12_decode;

    /// Speculative drafts generated (0 when prompt_lookup is off).
    int n_drafted = 0;

    /// Speculative drafts accepted.
    int n_spec_accepted = 0;

    /// The decode loop closed the <think> block because the reasoning budget
    /// ran out (#680). False with no budget, or when the model closed it.
    bool reasoning_budget_closed = false;

    /// One steady_clock instant per generated token, first token included, taken
    /// when the decode loop counts it. The source of the bench ITL columns; see
    /// latency_stats.h for what a gap between two instants measures.
    std::vector<std::chrono::steady_clock::time_point> token_times;

    /// Generated text output.
    std::string output_text;

    /// Error description on failure.
    std::string error_msg;

    /// True when the stall watchdog ended the run (see inference_progress.h).
    bool stalled = false;

    /// Why the run was aborted (abort_reason.h); None when no requested abort
    /// ended it. An abort status nobody asked for stays None and is a failure.
    AbortReason abort_reason = AbortReason::None;

    DecodeTermination termination = DecodeTermination::Unspecified;
    int decode_rc = 0; // raw llama_decode status, including unknown backend errors

    bool hit_token_limit(int requested) const {
        if (termination == DecodeTermination::Unspecified)
            return !ended_with_stop && n_eval >= requested;
        return termination == DecodeTermination::TokenLimit;
    }

    /// A continuation precondition refused the delta before generation. Its caller
    /// may retry once with the complete conversation if the request is still live.
    bool retry_full_prompt = false;

    bool user_cancelled(bool requested) const noexcept {
        if (termination == DecodeTermination::Cancelled)
            return true;
        // Preserve voluntary cancellation for ORT and a native abort callback.
        // A racing Cancel cannot relabel a fatal decode or watchdog stall.
        return requested && !stalled &&
               (termination == DecodeTermination::BackendAbort ||
                (termination == DecodeTermination::Unspecified && success));
    }

    bool completed_reply(bool cancel_requested) const noexcept {
        return success && !user_cancelled(cancel_requested);
    }
};

} // namespace xllama
