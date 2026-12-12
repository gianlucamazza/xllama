// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The one place that turns an n_gpu_layers request into llama.cpp params for
// the d3d12 backend (docs/gguf-gpu-decode.md, D2b). Used by run_inference_llama
// (CLI, headless bench) and the persistent LlamaSession (GUI, LAN API).
#pragma once

#include "ggml-cpu.h"
#include "ggml_transfer.h"
#include "gguf.h"
#include "llama.h"
#include "llama_transfer.h"
// llama_get_memory_breakdown: exported by libllama, declared outside include/
// (common/fit.cpp includes it the same way). Upstream calls this header a WIP
// staging API, so it is used only through gguf_d3d12_weight_bytes below.
#include "../src/llama-ext.h"
#include "xllama/ggml_d3d12.h"
#include "xllama/inference_params.h"
#include "xllama/llama_raii.h"
#include "xllama/local_knob.h"
#include "xllama/memory_admission.h"
#include "xllama/platform.h"
#include "xllama/speculative.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace xllama {

// D3D12_Host is CPU-accessible and backed by a committed L0 resource. On the
// integrated GPU it shares the local GPU budget with D3D12_Weights.
inline void add_gguf_buffer_memory(SessionMemoryEstimate& estimate, enum ggml_backend_dev_type type,
                                   bool host_accessible, std::size_t model, std::size_t context,
                                   std::size_t compute) {
    const bool device_only = type == GGML_BACKEND_DEVICE_TYPE_GPU && !host_accessible;
    estimate.add_buffer(model, context, compute, /*on_host=*/!device_only,
                        /*on_device=*/device_only || type == GGML_BACKEND_DEVICE_TYPE_IGPU);
}

// llama/ggml log lines worth keeping in xllama.log on every GGUF load, CPU or
// d3d12: placement and buffer sizes, graph splits, how flash attention's auto
// setting resolved (#582), and every warning or error.
// Before this was installed for all loads, a CPU-only load's warnings went to
// llama's default stderr logger, which UWP never shows (found in a community
// fork, SamirCharleston/xllama). Runs on llama.cpp's threads through a C
// callback, so nothing may escape it.
inline void llama_bridge_log(ggml_log_level level, const char* text, void*) noexcept {
    if (!text)
        return;
    const bool keep = level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR ||
                      std::strstr(text, "buffer size") || std::strstr(text, "offload") ||
                      std::strstr(text, "graph splits") || std::strstr(text, "D3D12") ||
                      std::strstr(text, "Flash Attention");
    if (!keep)
        return;
    try {
        log_output(std::string("[llama] ") + text);
    } catch (...) {
    }
}

// llama_log_set writes process-global llama and ggml state without a lock, so
// it is set exactly once, before the first model load on any path (session,
// run_inference, device train), and never swapped afterwards.
inline void install_llama_log() {
    static std::once_flag once;
    std::call_once(once, [] { llama_log_set(llama_bridge_log, nullptr); });
}

// Working set at a load stage, for every GGUF load: the CPU and d3d12 runs log
// the same stages, so a peak difference can be attributed (#309).
inline void log_gguf_ws(const char* stage) {
    log_output(std::string("[xllama] ws ") + stage + ": " + std::to_string(working_set_mb()) +
               " MB\n");
}

// token_embd's type and whether the model has its own output.weight, read from
// the GGUF header only (no tensor data). False when the header cannot be read.
inline bool gguf_embedding_info(const std::string& path, ggml_type* embd_type, bool* has_output) {
    gguf_init_params gp = {};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g)
        return false;
    const int64_t embd = gguf_find_tensor(g, "token_embd.weight");
    const bool ok = embd >= 0;
    if (ok) {
        *embd_type = gguf_get_tensor_type(g, embd);
        *has_output = gguf_find_tensor(g, "output.weight") >= 0;
    }
    gguf_free(g);
    return ok;
}

// The model's trained context (`<arch>.context_length`), read from the GGUF
// header only. 0 when the header or the key cannot be read.
inline int gguf_context_length(const std::string& path) {
    gguf_init_params gp = {};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g)
        return 0;
    int n = 0;
    const int64_t arch = gguf_find_key(g, "general.architecture");
    if (arch >= 0 && gguf_get_kv_type(g, arch) == GGUF_TYPE_STRING) {
        const std::string key = std::string(gguf_get_val_str(g, arch)) + ".context_length";
        const int64_t k = gguf_find_key(g, key.c_str());
        if (k >= 0) {
            uint64_t v = 0;
            switch (gguf_get_kv_type(g, k)) {
            case GGUF_TYPE_UINT32:
                v = gguf_get_val_u32(g, k);
                break;
            case GGUF_TYPE_UINT64:
                v = gguf_get_val_u64(g, k);
                break;
            case GGUF_TYPE_INT32:
                v = static_cast<uint64_t>(std::max<int32_t>(0, gguf_get_val_i32(g, k)));
                break;
            default:
                break;
            }
            n = static_cast<int>(std::min<uint64_t>(v, static_cast<uint64_t>(INT32_MAX)));
        }
    }
    gguf_free(g);
    return n;
}

// Sets mparams.devices / n_gpu_layers and returns the layers it asked
// llama.cpp to offload: the request, or 0 when none were asked for or the
// device is unavailable, in which case the model loads exactly as before (CPU,
// no GPU device listed). This runs before the load, so it is not what was
// placed: gguf_placed_gpu_layers and gguf_d3d12_weight_bytes report that.
inline int apply_gguf_gpu_layers(int requested, llama_model_params& mparams,
                                 const std::string& model_path) {
    static ggml_backend_dev_t no_devices[] = {nullptr};
    mparams.n_gpu_layers = 0;
    mparams.devices = no_devices;
    if (requested <= 0) {
        poll_ggml_submission_retirement();
        return 0;
    }
    log_gguf_ws("before d3d12");
    auto* weights = ggml_d3d12_weights_buft();
    if (!weights) {
        log_output("[xllama] gguf gpu layers: d3d12 backend unavailable, using the CPU\n");
        return 0;
    }
    static ggml_backend_dev_t d3d12[] = {ggml_backend_dev_by_name("D3D12"), nullptr};
    if (!d3d12[0]) {
        log_output("[xllama] gguf gpu layers: no D3D12 device registered, using the CPU\n");
        return 0;
    }
    mparams.devices = d3d12;
    mparams.n_gpu_layers = requested;
    // D3D12_Host is also the device's host buft, so llama.cpp puts the CPU
    // backend's compute buffer there and splits share activations in place.
    // Keep it out of the CPU *weight* list: weights left on the CPU stay in the
    // CPU / repack bufts exactly as on a CPU-only load.
    mparams.no_host = true;
    // A tied token_embd also serves as the lm_head: llama.cpp would keep the
    // input copy on the CPU and duplicate it into D3D12_Weights (244 MiB on
    // Coder-3B). Placing it in D3D12_Weights, where GET_ROWS also runs, leaves
    // one copy: the duplicate finds the original in the same buffer context.
    ggml_type embd_type = GGML_TYPE_COUNT;
    bool has_output = true;
    if (gguf_embedding_info(model_path, &embd_type, &has_output) &&
        d3d12_place_tied_embedding(embd_type, has_output)) {
        // The weight buft is a process-lifetime object. An immutable override
        // stays valid if another request disables new GPU work during this load.
        static const llama_model_tensor_buft_override embd_on_gpu[] = {
            {"^token_embd\\.weight$", weights}, {nullptr, nullptr}};
        mparams.tensor_buft_overrides = embd_on_gpu;
        log_output("[xllama] gguf gpu layers: tied token_embd in D3D12_Weights\n");
    }
    log_gguf_ws("after d3d12 init");
    log_output("[xllama] gguf gpu layers: " + std::to_string(requested) + " on D3D12\n");
    return requested;
}

// The layers llama.cpp places on the device for an offload request: the same
// arithmetic as llama_model::load_tensors at the pin (the output layer counts
// as one more, the input layer stays on the CPU), so it equals the load log's
// "offloaded N/M layers to GPU". A layer count does not prove that a weight
// ran on the GPU: a type the d3d12 backend cannot read stays in a CPU buffer
// inside a "GPU" layer. gguf_d3d12_weight_bytes measures what moved.
inline int gguf_placed_gpu_layers(int enabled, int n_layer, int n_layer_nextn) {
    if (enabled <= 0 || n_layer < 0 || n_layer_nextn < 0)
        return 0;
    return std::min(enabled, n_layer + n_layer_nextn + 1);
}

inline int gguf_placed_gpu_layers(int enabled, const llama_model* model) {
    if (!model)
        return 0;
    return gguf_placed_gpu_layers(enabled, llama_model_n_layer(model),
                                  llama_model_n_layer_nextn(model));
}

// Weight bytes llama.cpp put in D3D12_Weights for this context's model:
// measured placement, true for a partial or per-tensor fallback too. 0 for a
// CPU load or when the backend is unavailable.
inline std::uint64_t gguf_d3d12_weight_bytes(const llama_context* ctx) {
    const ggml_backend_buffer_type_t weights = ggml_d3d12_weights_buft();
    if (!ctx || !weights)
        return 0;
    std::uint64_t bytes = 0;
    for (const auto& [buft, mb] : llama_get_memory_breakdown(ctx))
        if (buft == weights)
            bytes += mb.model;
    return bytes;
}

// One log line per GPU load, read by console checks next to llama.cpp's own
// "offloaded N/M layers" and "D3D12_Weights model buffer size" lines.
inline void log_gguf_gpu_placement(int placed, int requested, std::uint64_t weight_bytes) {
    log_output("[xllama] gguf gpu layers placed: " + std::to_string(placed) + " (requested " +
               std::to_string(requested) + "), " + std::to_string(weight_bytes) +
               " bytes in D3D12_Weights\n");
}

// Most logits rows a context will request per ubatch, for n_outputs_max: one
// for prefill and decode, 1 + draft for a prompt-lookup verify batch
// (decode_loop.h), unlimited (0 = llama.cpp's default) for embeddings, which
// output every token. llama.cpp asserts in output_reserve when a batch asks
// for more, so this must cover every batch the context will see.
inline uint32_t gguf_gpu_outputs_max(bool embeddings, bool prompt_lookup) {
    if (embeddings)
        return 0;
    return 1u + (prompt_lookup ? static_cast<uint32_t>(kSpecDraftKDefault) : 0u);
}

// KV cache and attention stay on the CPU in ordinary memory: the backend only
// runs weight matmuls. Flash Attention AUTO would resolve to disabled here:
// llama.cpp compares each layer's device (D3D12) with the FA node's (the CPU,
// beside the KV cache), and any mismatch turns FA off. The CPU supports FA and
// the CPU-only path resolves AUTO to enabled, so the GPU path asks for it
// explicitly and keeps the same attention (#310).
// n_outputs_max also sizes the compute reserve: llama.cpp
// reserves the prefill graph for that many logits rows (n_ubatch by default:
// 512 x 151936 x 4 B = 297 MiB on Coder-3B), and on the GPU path the reserve
// is a committed D3D12_Host buffer, where the CPU's malloc'd one only counts
// the pages it touches (#309).
inline void apply_gguf_gpu_context(int applied_layers, llama_context_params& cparams,
                                   uint32_t outputs_max) {
    if (applied_layers > 0) {
        cparams.offload_kqv = false;
#ifdef _WIN32
        static const bool flash_projection_first =
            read_local_int("d3d12-lfm2-flash-order.txt", 0) == 1;
        cparams.xllama_lfm2_attn_projection_first = flash_projection_first;
#endif
        if (cparams.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO)
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (outputs_max > 0)
            cparams.n_outputs_max = outputs_max;
    }
}

// Persistent CPU threadpools for a context that alternates CPU and d3d12
// splits. Without one attached, ggml-cpu builds and joins a disposable pool on
// every graph_compute (ggml-cpu.c) — once per token on a CPU-only graph, but
// ~50-70 times per token once matmuls run on the GPU: lfm25-350m decoded at
// 26.7 tok/s with 6 threads and 66.9 with 1 (D2b smoke, CI 1.6.0.1130). The
// CPU-only path keeps llama's default so its baseline does not move. Must
// outlive every context it is attached to (declare it before the context).
class GgufCpuThreadpools {
  public:
    GgufCpuThreadpools() = default;
    GgufCpuThreadpools(const GgufCpuThreadpools&) = delete;
    GgufCpuThreadpools& operator=(const GgufCpuThreadpools&) = delete;
    ~GgufCpuThreadpools() {
        reset();
    }

    void attach(int applied_layers, llama_context* ctx, int n_threads, int n_threads_batch) {
        if (applied_layers <= 0 || !ctx || n_threads <= 0)
            return;
        if (!tp_) {
            ggml_threadpool_params p = ggml_threadpool_params_default(n_threads);
            tp_ = ggml_threadpool_new(&p);
            if (n_threads_batch > 0 && n_threads_batch != n_threads) {
                ggml_threadpool_params pb = ggml_threadpool_params_default(n_threads_batch);
                tp_batch_ = ggml_threadpool_new(&pb);
            }
        }
        if (tp_)
            llama_attach_threadpool(ctx, tp_, tp_batch_ ? tp_batch_ : tp_);
    }

    void reset() {
        if (tp_batch_)
            ggml_threadpool_free(tp_batch_);
        if (tp_)
            ggml_threadpool_free(tp_);
        tp_ = tp_batch_ = nullptr;
    }

  private:
    ggml_threadpool_t tp_ = nullptr;
    ggml_threadpool_t tp_batch_ = nullptr;
};

// D3D12 work of one generation, by phase (#421, #833): the one bracket around
// prefill and decode for run_inference_llama and LlamaSession::generate.
// Construct it before the prefill and call take() once at the end of each
// phase. A run with no layer on the backend never asks it and reports nothing
// rather than zeros; so does a backend that cannot report.
//
// The counters behind ggml_d3d12_take_stats are process-wide, with no owner.
// The constructor drops whatever was counted since the last take (a model
// load, a KV snapshot, an embedding, another session's turn), so none of it is
// reported as this run's prefill. That is only sound while no other graph runs
// on the backend between the constructor and the last take: the caller
// serialises GPU sessions. The app does, with SessionHub::mtx held across every
// Session call.
class D3d12PhaseMeter {
  public:
    using Take = bool (*)(D3d12PhaseStats*);

    explicit D3d12PhaseMeter(int applied_layers, Take take = &ggml_d3d12_take_stats)
        : take_(applied_layers > 0 ? take : nullptr) {
        if (take_)
            take_(nullptr);
    }

    // The totals since the previous boundary, also written to the log.
    std::optional<D3d12PhaseTotals> take(const char* phase) {
        D3d12PhaseStats stats;
        if (!take_ || !take_(&stats))
            return std::nullopt;
        log_output(format_d3d12_phase(phase, stats));
        const std::string per = format_d3d12_dispatch_profile(phase, stats.dispatch);
        if (!per.empty())
            log_output(per);
        if (!stats.layer.empty())
            log_output(format_d3d12_layer_profile(phase, stats.layer));
        return D3d12PhaseTotals{stats.dispatches, stats.submissions};
    }

  private:
    Take take_;
};

// The memory a load would need, from a dry run, and what the admission says
// about it. LlamaSession refuses a load on the verdict; run_inference_llama
// reports it (InferenceResult::memory_admission). Defined here, inline: the
// WARP bench-row harness links inference.cpp without session_llama.cpp.
// `weights_resident`: the model is already loaded, so its weights are in the
// working set and not charged again.
//
// llama.cpp's dry run: the model and a context are created with no_alloc, and
// llama_get_memory_breakdown reports the bytes every buffer would take. Not
// common_get_device_memory_data (common/fit.h): it drops buffers whose device is
// the CPU but that are not host buffers (CPU_REPACK holds most Q4_0 weights on
// AVX2: 105 of ~700 MB counted for LFM2.5-1.2B) and it swaps the process-wide
// logger, which install_llama_log sets once. nullopt when the dry run fails;
// the real load then reports why.
inline std::optional<SessionMemory> estimate_session_memory(const std::string& path,
                                                            const llama_model_params& mparams,
                                                            const llama_context_params& cparams,
                                                            bool weights_resident = false) {
    llama_model_params dry = mparams;
    dry.no_alloc = true;
    dry.load_mode = LLAMA_LOAD_MODE_NONE;
    LlamaModelPtr model(gguf_load_checked(path.c_str(), dry));
    if (!model)
        return std::nullopt;
    LlamaContextPtr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx)
        return std::nullopt;
    SessionMemoryEstimate estimate(weights_resident);
    for (const auto& [buft, mb] : llama_get_memory_breakdown(ctx.get())) {
        const ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        const enum ggml_backend_dev_type type =
            dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
        add_gguf_buffer_memory(estimate, type, ggml_backend_buft_is_host(buft), mb.model,
                               mb.context, mb.compute);
    }
    return estimate.charges();
}

inline MemoryVerdict admit_resident_flash_kv(const std::optional<SessionMemory>& need, int n_ctx,
                                             std::size_t working_mb, std::size_t app_limit_mb,
                                             GpuMemInfo gpu, std::size_t budget_cap_mb) {
    if (!need)
        return {false, "memory dry run failed"};
    if (!gpu.available || gpu.budget_mb == 0)
        return {false, "DXGI local budget unavailable"};
    const auto budget_mb =
        budget_cap_mb == 0 ? gpu.budget_mb : std::min(gpu.budget_mb, budget_cap_mb);
    return admit_session_memory(*need, n_ctx, working_mb, app_limit_mb, gpu.current_mb, budget_mb);
}

struct GgufD3d12ContextMemory {
    std::size_t context = 0;
    std::size_t compute = 0;
};

inline GgufD3d12ContextMemory gguf_d3d12_context_memory(const llama_context* ctx) {
    GgufD3d12ContextMemory total;
    for (const auto& [buft, memory] : llama_get_memory_breakdown(ctx)) {
        if (std::string_view(ggml_backend_buft_name(buft)) == "D3D12_Host") {
            total.context += memory.context;
            total.compute += memory.compute;
        }
    }
    return total;
}

inline MemoryVerdict admit_memory(const std::optional<SessionMemory>& need, int n_ctx) {
    if (!need)
        return {};
    const GpuMemInfo gpu = gpu_mem_info();
    return admit_session_memory(*need, n_ctx, working_set_mb(), app_memory_limit_mb(),
                                gpu.available ? gpu.current_mb : 0,
                                gpu.available ? gpu.budget_mb : 0);
}

} // namespace xllama
