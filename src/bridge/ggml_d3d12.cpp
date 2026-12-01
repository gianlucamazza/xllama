// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// Built only with the llama.cpp backend (it links ggml); the ORT-only UWP
// variant compiles this file to nothing.
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/ggml_d3d12.h"
    #include "ggml_transfer.h"
    #include "xllama/d3d12_quant_cache.h"

    #include "ggml-cpu.h"

    #include <algorithm>
    #include <atomic>
    #include <cmath>
    #include <cstdio>
    #include <cstring>
    #include <ctime>
    #include <limits>
    #include <optional>
    #include <string>
    #include <string_view>
    #include <vector>

    #if defined(_WIN32) // the backend itself; the portable parts are ggml_d3d12_*.cpp

        #include <atomic>
        #include <chrono>
        #include <cstdint>
        #include <memory>
        #include <mutex>
        #include <new>
        #include <random>
        #include <thread>
        #include <utility>

        #include <dxgi1_4.h>

        #include "d3d12_cache_selftest.h"
        #include "d3d12_capabilities.h"
        #include "d3d12_compute.h"
        #include "ggml-alloc.h"
        #include "ggml-backend-impl.h"
        #include "ggml-backend.h"
        #include "ggml_d3d12_add_bias_f32_dxil.h"
        #include "ggml_d3d12_get_rows_q6_k_dxil.h"
        #include "ggml_d3d12_internal.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t64_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q5_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q5_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_t64_dxil.h"
        #include "ggml_d3d12_rope_f32_dxil.h"
        #include "ggml_d3d12_transfer.h"
        #include "xllama/d3d12_dyn.h"
        #include "xllama/d3d12_queue_probe.h"
        #include "xllama/local_knob.h"
        #include "xllama/platform.h"

namespace xllama {
namespace {

using d3d12c::ComPtr;

enum Pso {
    kPsoQ40 = 0,
    kPsoQ4K = 1,
    kPsoQ6K = 2,
    kPsoRequiredCount = 3, // Q4_0 / Q4_K / Q6_K: a failed PSO takes the backend down
    kPsoQ5K = 3,
    kPsoIq4Xs = 4,
    kPsoIq3Xxs = 5,
    kPsoCount = 6
};

int pso_for(ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q4_0:
        return kPsoQ40;
    case GGML_TYPE_Q4_K:
        return kPsoQ4K;
    case GGML_TYPE_Q6_K:
        return kPsoQ6K;
    case GGML_TYPE_Q5_K:
        return kPsoQ5K;
    case GGML_TYPE_IQ4_XS:
        return kPsoIq4Xs;
    case GGML_TYPE_IQ3_XXS:
        return kPsoIq3Xxs;
    default:
        return -1;
    }
}

struct BoundResource {
    ComPtr<ID3D12Resource> resource;
    const std::uint8_t* host = nullptr;
    std::size_t bytes = 0;
};

// Process-wide D3D12 state behind the ggml device. One queue, serialised. The
// device, queue, allocator, list and fence are the CommandContext.
struct Gpu : d3d12c::CommandContext {
    std::optional<D3D12_FEATURE_DATA_ARCHITECTURE1> architecture;
    D3d12ShaderModelResult shader_model; // the one SHADER_MODEL query (#796)
    std::optional<HRESULT> direct_queue_create_hr;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso[kPsoCount][2]; // [type][0 = 64 threads, 1 = 128]
    unsigned optional_mmv = 0;                     // kD3d12OptionalMmv* bits that created
    // #778 opt-in four-column prefill (d3d12-prefill-columns.txt = 4): Q4_0 /
    // Q4_K / Q6_K only, indexed like pso. Not created unless the knob is set.
    ComPtr<ID3D12PipelineState> pso_c4[kPsoRequiredCount][2];
    int prefill_columns = 1;
    ComPtr<ID3D12PipelineState> pso_get_rows; // Q6_K
    ComPtr<ID3D12PipelineState> pso_add_bias; // F32 bias ADD
    ComPtr<ID3D12PipelineState> pso_rope;     // F32 ROPE
    // d3d12-bias-add.txt = 1: supports_op accepts the bias ADD, so llama.cpp
    // places biases in D3D12_Weights and keeps them in the projection's split.
    bool bias_add = false;
    bool rope = false;
    ComPtr<ID3D12QueryHeap> ts;
    ComPtr<ID3D12Resource> ts_rb;
    // #421 per-dispatch timing (d3d12-dispatch-timing.txt): one timestamp
    // before the first dispatch and one after each, grown on demand.
    bool dispatch_timing = false;
    ComPtr<ID3D12QueryHeap> dts;
    ComPtr<ID3D12Resource> dts_rb;
    UINT dts_cap = 0;
    ComPtr<ID3D12Resource> staging;  // weight upload ring (kStagingBytes)
    ComPtr<ID3D12Resource> readback; // get_tensor on weights (kStagingBytes)
    std::uint8_t* staging_ptr = nullptr;
    std::uint8_t* readback_ptr = nullptr;
    // q8 activations for the next submission (CPU-written, GPU-read; grows on
    // demand to the largest single input, ~6 MiB for a 512-token ubatch).
    ComPtr<ID3D12Resource> xq;
    std::uint8_t* xq_ptr = nullptr;
    std::size_t xq_bytes = 0;
    // One list at a time. The singleton owns the command objects, pipelines,
    // scratch and timestamp buffers. Pin the additional tensor allocations
    // named by root GPU addresses and weight copies before executing the list.
    // `submission` says whether the last list is complete, removed or still
    // outstanding; bound_resources is released only when it is settled.
    d3d12c::Submission submission;
    std::vector<BoundResource> bound_resources;
    std::atomic<bool> disabled{false};
    UINT64 ts_freq = 0;
    LUID luid = {};
    double last_gpu_ms = 0.0;
    // Per-backend-lifetime counters, logged when the backend is freed.
    std::uint64_t n_calls = 0;
    std::uint64_t n_dispatches = 0; // MUL_MAT + GET_ROWS + ADD
    std::uint64_t n_c4_dispatches = 0;
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    // #421: activity since the last ggml_d3d12_take_stats(), guarded by mu.
    D3d12PhaseStats phase;
    std::mutex mu;
    bool ok = false;
    std::atomic<bool> removed_reason_logged{false}; // see log_device_removed_once
    std::string error;
    // init_gpu's stages completed, and how many it may run: all of them unless
    // the init queue probe asked for fewer (ggml_d3d12_init_through).
    std::size_t init_stages = 0;
    std::size_t init_stage_limit = kD3d12InitGpuStageCount;
};

// Weight upload / readback ring. Mapped for the process lifetime and counted in
// its working set, so it stays small: 64 MiB each put the first GPU-layer
// smoke at 640 MB peak vs 311 MB on the CPU (D2b); 8 MiB costs a few more
// round trips at load only.
constexpr UINT64 kStagingBytes = 8ull << 20;

struct BufCtx {
    ComPtr<ID3D12Resource> res;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    std::uint8_t* host = nullptr; // mapped pointer (D3D12_Host only)
    bool is_host = false;
};

Gpu& gpu();
// Set once gpu() has run. A caller that must not create the device asks this.
std::atomic<Gpu*> ready_gpu{nullptr};
// A device, and optionally a queue, supplied through ggml_d3d12_set_device
// before the first use. Read once, by init_gpu.
std::mutex supplied_device_mu;
D3d12BackendDevice supplied_device;
// How many of init_gpu's stages to run (kD3d12InitStages order): all of them
// unless ggml_d3d12_init_through asks for fewer. Guarded by
// supplied_device_mu and read once by init_gpu, like supplied_device.
std::size_t init_stage_limit = kD3d12InitGpuStageCount;

// The native description D3d12Transfer is instantiated with.
struct NativeBackend {
    using Gpu = xllama::Gpu;
    using BufCtx = xllama::BufCtx;
    using CommandList = ID3D12GraphicsCommandList;
    using SubmittedList = ID3D12CommandList;
    using Resource = ID3D12Resource;
    using GpuAddress = D3D12_GPU_VIRTUAL_ADDRESS;
    using Result = HRESULT;
    static constexpr Result kOk = S_OK;
    static constexpr UINT64 kStagingBytes = xllama::kStagingBytes;
    static bool failed(Result hr) {
        return FAILED(hr);
    }
    static Gpu& gpu() {
        return xllama::gpu();
    }
    static Gpu* gpu_if_ready() {
        return ready_gpu.load(std::memory_order_acquire);
    }
    static d3d12c::QueueFence::Native native(Gpu& g) {
        return g.native();
    }
    static void log(const char* message) {
        log_output(message);
    }
};
using Transfer = D3d12Transfer<NativeBackend>;
using Op = Transfer::Op;

// Records that init_gpu completed `stage` and says whether it stops there:
// only when ggml_d3d12_init_through lowered the limit, never on the normal
// path, and never after the last stage, which completes the init.
bool stop_after(Gpu& g, D3d12InitStage stage) {
    g.init_stages = static_cast<std::size_t>(stage) + 1;
    if (g.init_stages < g.init_stage_limit || g.init_stages == kD3d12InitGpuStageCount)
        return false;
    g.error = std::string("init stopped after ") + kD3d12InitStages[g.init_stages - 1] +
              " (init queue probe)";
    return true;
}

bool init_gpu(Gpu& g) {
    std::string& err = g.error;
    {
        std::lock_guard<std::mutex> lock(supplied_device_mu);
        g.device = supplied_device.device;
        g.queue = supplied_device.queue;
        supplied_device = {};
        g.init_stage_limit = init_stage_limit;
    }
    if (!g.device) {
        g.queue.Reset(); // a queue belongs to the device it came with
        g.device = d3d12c::create_device(&err);
    }
    if (!g.device)
        return false;
    g.luid = g.device->GetAdapterLuid();
    g.shader_model = d3d12c::query_shader_model(g.device.Get());
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch = {};
    const HRESULT arch_hr =
        g.device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch));
    if (FAILED(arch_hr)) {
        err = d3d12c::hr_message("CheckFeatureSupport(ARCHITECTURE1)", arch_hr);
        return false;
    }
    g.architecture = arch;
    if (!arch.CacheCoherentUMA) {
        // D3D12_Host relies on a CPU-cached GPU-visible heap (D1: cc_uma=1 on Series S).
        err = "adapter is not cache-coherent UMA";
        return false;
    }
    // Every kernel is cs_6_4 (dot4add_i8packed): decline before any PSO work.
    err = d3d12_shader_model_decline_reason(g.shader_model);
    if (!err.empty())
        return false;
    if (stop_after(g, D3d12InitStage::device))
        return false;
    const bool creates_queue = !g.queue;
    HRESULT queue_hr = S_OK;
    const bool queue_ready = g.init_queue(&err, &queue_hr);
    if (creates_queue)
        g.direct_queue_create_hr = queue_hr;
    if (!queue_ready)
        return false;
    if (stop_after(g, D3d12InitStage::queue))
        return false;
    if (!g.init_list(&err))
        return false;
    HRESULT hr = g.cl->Close();
    if (FAILED(hr)) {
        err = d3d12c::hr_message("Close(initial command list)", hr);
        return false;
    }
    if (stop_after(g, D3d12InitStage::list))
        return false;
    g.rope = d3d12_flag_enabled(read_local_text("d3d12-rope.txt"));
    g.root = d3d12c::create_backend_root_sig(g.device.Get(), g.rope, &err);
    if (!g.root && g.rope) {
        // The opt-in must not take the backend down: fall back to the
        // four-parameter signature every other kernel was built against.
        log_output("[xllama] d3d12: ROPE unavailable: " + err + "\n");
        g.rope = false;
        err.clear();
        g.root = d3d12c::create_backend_root_sig(g.device.Get(), false, &err);
    }
    if (!g.root)
        return false;
    if (stop_after(g, D3d12InitStage::root))
        return false;
    const void* blobs[kPsoCount][2] = {{kGgmlD3d12MmvQ40T64Dxil, kGgmlD3d12MmvQ40T128Dxil},
                                       {kGgmlD3d12MmvQ4KT64Dxil, kGgmlD3d12MmvQ4KT128Dxil},
                                       {kGgmlD3d12MmvQ6KT64Dxil, kGgmlD3d12MmvQ6KT128Dxil},
                                       {kGgmlD3d12MmvQ5KT64Dxil, kGgmlD3d12MmvQ5KT128Dxil},
                                       {kGgmlD3d12MmvIq4XsT64Dxil, kGgmlD3d12MmvIq4XsT128Dxil},
                                       {kGgmlD3d12MmvIq3XxsT64Dxil, kGgmlD3d12MmvIq3XxsT128Dxil}};
    const size_t sizes[kPsoCount][2] = {
        {kGgmlD3d12MmvQ40T64DxilSize, kGgmlD3d12MmvQ40T128DxilSize},
        {kGgmlD3d12MmvQ4KT64DxilSize, kGgmlD3d12MmvQ4KT128DxilSize},
        {kGgmlD3d12MmvQ6KT64DxilSize, kGgmlD3d12MmvQ6KT128DxilSize},
        {kGgmlD3d12MmvQ5KT64DxilSize, kGgmlD3d12MmvQ5KT128DxilSize},
        {kGgmlD3d12MmvIq4XsT64DxilSize, kGgmlD3d12MmvIq4XsT128DxilSize},
        {kGgmlD3d12MmvIq3XxsT64DxilSize, kGgmlD3d12MmvIq3XxsT128DxilSize}};
    const char* pso_names[kPsoCount] = {"q4_0", "q4_k", "q6_k", "q5_k", "iq4_xs", "iq3_xxs"};
    g.optional_mmv = 0;
    for (int i = 0; i < kPsoCount; ++i) {
        bool both = true;
        for (int wd = 0; wd < 2; ++wd) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = blobs[i][wd];
            pd.CS.BytecodeLength = sizes[i][wd];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso[i][wd]));
            if (FAILED(hr)) {
                if (i < kPsoRequiredCount) {
                    err = d3d12c::hr_message("CreateComputePipelineState", hr);
                    return false;
                }
                log_output("[xllama] d3d12: optional " + std::string(pso_names[i]) +
                           (wd ? " t128" : " t64") + " pipeline unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr) +
                           " — type stays on CPU\n");
                both = false;
                break;
            }
        }
        if (i >= kPsoRequiredCount) {
            if (both) {
                g.optional_mmv |= 1u << (i - kPsoRequiredCount);
            } else {
                g.pso[i][0].Reset();
                g.pso[i][1].Reset();
            }
        }
    }
    if (stop_after(g, D3d12InitStage::pipelines_mmv))
        return false;
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12GetRowsQ6KDxil;
        pd.CS.BytecodeLength = kGgmlD3d12GetRowsQ6KDxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_get_rows));
        if (FAILED(hr)) {
            err = d3d12c::hr_message("CreateComputePipelineState", hr);
            return false;
        }
    }
    g.prefill_columns = d3d12_prefill_columns(read_local_text("d3d12-prefill-columns.txt"));
    if (g.prefill_columns == 4) {
        const void* c4_blobs[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40C4T64Dxil, kGgmlD3d12MmvQ40C4T128Dxil},
            {kGgmlD3d12MmvQ4KC4T64Dxil, kGgmlD3d12MmvQ4KC4T128Dxil},
            {kGgmlD3d12MmvQ6KC4T64Dxil, kGgmlD3d12MmvQ6KC4T128Dxil}};
        const size_t c4_sizes[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40C4T64DxilSize, kGgmlD3d12MmvQ40C4T128DxilSize},
            {kGgmlD3d12MmvQ4KC4T64DxilSize, kGgmlD3d12MmvQ4KC4T128DxilSize},
            {kGgmlD3d12MmvQ6KC4T64DxilSize, kGgmlD3d12MmvQ6KC4T128DxilSize}};
        for (int i = 0; i < kPsoRequiredCount && g.prefill_columns == 4; ++i) {
            for (int wd = 0; wd < 2; ++wd) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
                pd.pRootSignature = g.root.Get();
                pd.CS.pShaderBytecode = c4_blobs[i][wd];
                pd.CS.BytecodeLength = c4_sizes[i][wd];
                hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_c4[i][wd]));
                if (FAILED(hr)) {
                    // The experiment must not take the backend down: keep the
                    // single-column kernels for every column count.
                    log_output("[xllama] d3d12: four-column prefill unavailable: " +
                               d3d12c::hr_message("CreateComputePipelineState(c4)", hr) + "\n");
                    g.prefill_columns = 1;
                    break;
                }
            }
        }
        if (g.prefill_columns != 4)
            for (auto& row : g.pso_c4)
                for (auto& p : row)
                    p.Reset();
    }
    log_output("[xllama] d3d12: prefill_columns=" + std::to_string(g.prefill_columns) + "\n");
    g.bias_add = d3d12_flag_enabled(read_local_text("d3d12-bias-add.txt"));
    if (g.bias_add) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12AddBiasF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12AddBiasF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_add_bias));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: bias ADD unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.bias_add = false;
        }
    }
    log_output(std::string("[xllama] d3d12: bias_add=") + (g.bias_add ? "1" : "0") + "\n");
    if (g.rope) { // knob read before the root signature, which it shapes
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12RopeF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12RopeF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_rope));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: ROPE unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.rope = false;
        }
    }
    log_output(std::string("[xllama] d3d12: rope=") + (g.rope ? "1" : "0") + "\n");
    if (stop_after(g, D3d12InitStage::pipelines_other))
        return false;
    if (SUCCEEDED(g.queue->GetTimestampFrequency(&g.ts_freq)) && g.ts_freq > 0) {
        D3D12_QUERY_HEAP_DESC qhd = {};
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhd.Count = 2;
        g.device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&g.ts));
        g.ts_rb = d3d12c::create_buffer(g.device.Get(), 256, D3D12_HEAP_TYPE_READBACK,
                                        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
                                        "ts_rb", &err);
        if (!g.ts || !g.ts_rb) {
            g.ts.Reset();
            g.ts_rb.Reset();
            err.clear();
        }
    }
    if (stop_after(g, D3d12InitStage::timestamps))
        return false;
    g.dispatch_timing = d3d12_flag_enabled(read_local_text("d3d12-dispatch-timing.txt"));
    log_output(std::string("[xllama] d3d12: dispatch_timing=") + (g.dispatch_timing ? "1" : "0") +
               "\n");
    g.staging = d3d12c::create_buffer(g.device.Get(), kStagingBytes, D3D12_HEAP_TYPE_UPLOAD,
                                      D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
                                      "staging", &err);
    g.readback = d3d12c::create_buffer(g.device.Get(), kStagingBytes, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
                                       "readback", &err);
    if (!g.staging || !g.readback) {
        Transfer::log_device_removed_once(g);
        return false;
    }
    void* p = nullptr;
    if (FAILED(g.staging->Map(0, nullptr, &p)))
        return false;
    g.staging_ptr = static_cast<std::uint8_t*>(p);
    if (FAILED(g.readback->Map(0, nullptr, &p)))
        return false;
    g.readback_ptr = static_cast<std::uint8_t*>(p);
    if (stop_after(g, D3d12InitStage::staging))
        return false;
    return true;
}

Gpu& gpu() {
    // Ordinary shutdown releases the backend. A process with an unresolved
    // transfer must leave the queue, command objects and buffers to OS teardown.
    struct Owner {
        alignas(Gpu) unsigned char storage[sizeof(Gpu)];
        Gpu* state = new (storage) Gpu;
        ~Owner() {
            if (!state->submission.pending()) {
                // Later static destructors must not reach a destroyed state.
                ready_gpu.store(nullptr, std::memory_order_release);
                state->~Gpu();
            }
        }
    };
    static Owner owner;
    Gpu& g = *owner.state;
    static std::once_flag once;
    std::call_once(once, [&g] {
        g.ok = init_gpu(g);
        ready_gpu.store(&g, std::memory_order_release);
    });
    return g;
}

// --- Buffers ---

const ggml_backend_buffer_i kHostBufIface = {
    /* .free_buffer   = */ Transfer::buf_free,
    /* .get_base      = */ Transfer::buf_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ Transfer::host_memset,
    /* .set_tensor    = */ Transfer::host_set,
    /* .get_tensor    = */ Transfer::host_get,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ Transfer::host_cpy,
    /* .clear         = */ Transfer::host_clear,
    /* .reset         = */ nullptr,
};

void weights_memset(ggml_backend_buffer_t b, ggml_tensor* t, uint8_t v, size_t off, size_t size) {
    Transfer::weights_write(b, Transfer::tensor_offset(t) + off, nullptr, size, v);
}
void weights_clear(ggml_backend_buffer_t b, uint8_t v) {
    Transfer::weights_write(b, 0, nullptr, b->size, v);
}

const ggml_backend_buffer_i kWeightsBufIface = {
    /* .free_buffer   = */ Transfer::buf_free,
    /* .get_base      = */ Transfer::buf_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ weights_memset,
    /* .set_tensor    = */ Transfer::weights_set,
    /* .get_tensor    = */ Transfer::weights_get,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ weights_clear,
    /* .reset         = */ nullptr,
};

// --- Buffer types ---

ggml_backend_dev_t device_ptr();

const char* host_buft_name(ggml_backend_buffer_type_t) {
    return "D3D12_Host";
}
const char* weights_buft_name(ggml_backend_buffer_type_t) {
    return "D3D12_Weights";
}
size_t buft_alignment(ggml_backend_buffer_type_t) {
    return 256;
}
bool buft_is_host_true(ggml_backend_buffer_type_t) {
    return true;
}
// The Q4_0/Q6_K kernels read whole aligned dwords, up to 2 bytes past a
// tensor's last block; root descriptors have no bounds check, so pad.
size_t weights_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor* t) {
    return ggml_nbytes(t) + 16;
}

ggml_backend_buffer_t alloc_buf(ggml_backend_buffer_type_t buft, size_t size, bool host) {
    Gpu& g = gpu();
    if (!g.ok || g.disabled)
        return nullptr;
    size = std::max<size_t>(size, 256);
    auto* c = new BufCtx;
    c->is_host = host;
    std::string err;
    if (host) {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_CUSTOM;
        hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        c->res = d3d12c::create_buffer_props(
            g.device.Get(), size, hp, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "D3D12_Host", &err);
        void* p = nullptr;
        if (c->res && SUCCEEDED(c->res->Map(0, nullptr, &p)))
            c->host = static_cast<std::uint8_t*>(p);
    } else {
        c->res = d3d12c::create_buffer(g.device.Get(), size, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON,
                                       "D3D12_Weights", &err);
    }
    if (!c->res || (host && !c->host)) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "[xllama] d3d12: allocation of %zu bytes failed: %s\n",
                      size, err.c_str());
        log_output(msg);
        Transfer::log_device_removed_once(g);
        delete c;
        return nullptr;
    }
    c->va = c->res->GetGPUVirtualAddress();
    if (size >= (1u << 20)) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "[xllama] d3d12: %s buffer %.1f MiB\n",
                      host ? "D3D12_Host" : "D3D12_Weights", static_cast<double>(size) / 1048576.0);
        log_output(msg);
    }
    return ggml_backend_buffer_init(buft, host ? kHostBufIface : kWeightsBufIface, c, size);
}

ggml_backend_buffer_t host_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return alloc_buf(buft, size, true);
}
ggml_backend_buffer_t weights_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return alloc_buf(buft, size, false);
}

ggml_backend_buffer_type kHostBuft = {
    /* .iface = */
    {
        /* .get_name         = */ host_buft_name,
        /* .alloc_buffer     = */ host_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ buft_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ nullptr,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ buft_is_host_true,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};
ggml_backend_buffer_type kWeightsBuft = {
    /* .iface = */
    {
        /* .get_name         = */ weights_buft_name,
        /* .alloc_buffer     = */ weights_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ buft_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ weights_alloc_size,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ nullptr,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

bool is_ours(ggml_backend_buffer_type_t buft) {
    return buft == &kHostBuft || buft == &kWeightsBuft;
}

// --- Backend ---

const char* backend_name(ggml_backend_t) {
    return "D3D12";
}
void backend_free(ggml_backend_t b) {
    Gpu& g = gpu();
    {
        std::lock_guard<std::mutex> lock(g.mu);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12: %llu graph_compute calls, %llu dispatches, %.1f ms wall "
                      "(%.1f ms GPU), %llu c4 dispatches\n",
                      static_cast<unsigned long long>(g.n_calls),
                      static_cast<unsigned long long>(g.n_dispatches), g.wall_ms, g.gpu_ms,
                      static_cast<unsigned long long>(g.n_c4_dispatches));
        log_output(msg);
        g.n_calls = g.n_dispatches = g.n_c4_dispatches = 0;
        g.wall_ms = g.gpu_ms = 0.0;
    }
    delete b;
}

// Grow the q8 activation scratch. Caller holds g.mu and has nothing in flight.
bool ensure_xq(Gpu& g, std::size_t bytes) {
    if (bytes <= g.xq_bytes)
        return true;
    const std::size_t want = std::max<std::size_t>(bytes, std::size_t(1) << 20);
    g.xq.Reset();
    g.xq_ptr = nullptr;
    g.xq_bytes = 0;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_CUSTOM;
    hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    std::string err;
    g.xq = d3d12c::create_buffer_props(g.device.Get(), want, hp,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "D3D12_Xq", &err);
    void* p = nullptr;
    if (!g.xq || FAILED(g.xq->Map(0, nullptr, &p))) {
        log_output("[xllama] d3d12: q8 activation scratch allocation failed: " + err + "\n");
        Transfer::log_device_removed_once(g);
        g.xq.Reset();
        return false;
    }
    g.xq_ptr = static_cast<std::uint8_t*>(p);
    g.xq_bytes = want;
    return true;
}

// Room for `count` per-dispatch timestamps. Caller holds g.mu, nothing in flight.
bool ensure_dts(Gpu& g, UINT count) {
    if (count <= g.dts_cap)
        return true;
    const UINT want = std::max<UINT>(count, 256);
    g.dts.Reset();
    g.dts_rb.Reset();
    g.dts_cap = 0;
    D3D12_QUERY_HEAP_DESC qhd = {};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = want;
    std::string err;
    if (FAILED(g.device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&g.dts))))
        return false;
    g.dts_rb =
        d3d12c::create_buffer(g.device.Get(), ((std::size_t(want) * 8) + 255) & ~std::size_t(255),
                              D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_COPY_DEST, "dts_rb", &err);
    if (!g.dts_rb) {
        g.dts.Reset();
        return false;
    }
    g.dts_cap = want;
    return true;
}

const char* dispatch_op_name(const ggml_tensor* node) {
    switch (node->op) {
    case GGML_OP_GET_ROWS:
        return "get_rows";
    case GGML_OP_ADD:
        return "add";
    case GGML_OP_ROPE:
        return "rope";
    default:
        return "mul_mat";
    }
}

// Columns of a dispatch for the profile: tokens. A ROPE node is [head_dim,
// heads, tokens], so its ne[1] is the head count.
std::int64_t dispatch_columns(const ggml_tensor* node) {
    return node->op == GGML_OP_ROPE ? node->ne[2] : node->ne[1];
}

// What a dispatch is, for the per-dispatch profile.
D3d12DispatchKind dispatch_kind(const ggml_tensor* node) {
    const ggml_tensor* w = Transfer::dispatch_weight(node);
    D3d12DispatchKind k;
    k.type = ggml_type_name(w->type);
    k.cols = d3d12_cols_class(dispatch_columns(node));
    if (node->op == GGML_OP_ADD) {
        k.op = "add";
        k.threads = kD3d12AddThreads;
    } else if (node->op == GGML_OP_ROPE) {
        k.op = "rope";
        k.threads = kD3d12RopeThreads;
    } else if (node->op == GGML_OP_GET_ROWS) {
        k.op = "get_rows";
    } else {
        k.op = "mul_mat";
        k.threads = d3d12_mm_threads(w->ne[0]);
        k.columns_per_group =
            d3d12_mm_columns_per_group(w->type, node->ne[1], gpu().prefill_columns);
    }
    return k;
}

D3d12LayerKey dispatch_layer_key(const ggml_tensor* node) {
    D3d12LayerKey k;
    k.op = dispatch_op_name(node);
    const ggml_tensor* w = Transfer::dispatch_weight(node);
    const char* weight = w ? w->name : "";
    k.layer = d3d12_layer_from_names(weight, node->name);
    return k;
}

// Record and run one submission. Caller holds g.mu.
bool submit_ops(Gpu& g, const std::vector<Op>& ops) {
    const bool ts = g.ts && g.ts_rb;
    const bool dt = ts && g.dispatch_timing && ensure_dts(g, static_cast<UINT>(ops.size() + 1));
    // A UAV barrier before each timestamp waits for the dispatch to finish, so
    // the interval between two timestamps belongs to one dispatch.
    D3D12_RESOURCE_BARRIER uav = {};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = nullptr;
    const double exec_before = g.phase.exec_wait_ms;
    // Charged with n_dispatches, only once the list has run.
    std::uint64_t c4_dispatches = 0;
    const bool ran = Transfer::run_now(
        g,
        [&](ID3D12GraphicsCommandList* cl) {
            cl->SetComputeRootSignature(g.root.Get());
            if (ts)
                cl->EndQuery(g.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            if (dt)
                cl->EndQuery(g.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            const D3D12_GPU_VIRTUAL_ADDRESS xq_va = g.xq ? g.xq->GetGPUVirtualAddress() : 0;
            UINT stamp = 0;
            const auto after_dispatch = [&]() {
                if (!dt)
                    return;
                cl->ResourceBarrier(1, &uav);
                cl->EndQuery(g.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ++stamp);
            };
            // Matmuls and GET_ROWS in one submission are independent. A bias
            // ADD reads its projection's output and may hand its input's memory
            // to a later dispatch (gallocr reuse), so it is fenced by a UAV
            // barrier on both sides (dt already puts one after each dispatch).
            bool prev = false, prev_add = false;
            for (const Op& op : ops) {
                const ggml_tensor* node = op.node;
                const ggml_tensor* w = node->src[0];
                const bool is_rope = node->op == GGML_OP_ROPE;
                const bool is_add = node->op == GGML_OP_ADD;
                const bool fenced = is_add || is_rope;
                if (prev && !dt && (fenced || prev_add))
                    cl->ResourceBarrier(1, &uav);
                prev = true;
                prev_add = fenced;
                Transfer::bind_dispatch(g, cl, op, xq_va);
                if (is_rope) {
                    const ggml_tensor* x = node->src[0];
                    const std::uint32_t nd = static_cast<std::uint32_t>(op.n_dims);
                    const std::uint32_t xr = op.staged ? static_cast<std::uint32_t>(x->ne[0])
                                                       : static_cast<std::uint32_t>(x->nb[1] / 4);
                    const std::uint32_t xt = op.staged ? xr * static_cast<std::uint32_t>(x->ne[1])
                                                       : static_cast<std::uint32_t>(x->nb[2] / 4);
                    const std::uint32_t c[8] = {static_cast<std::uint32_t>(node->ne[0]),
                                                nd,
                                                static_cast<std::uint32_t>(op.mode),
                                                xr,
                                                xt,
                                                static_cast<std::uint32_t>(node->nb[1] / 4),
                                                static_cast<std::uint32_t>(node->nb[2] / 4),
                                                0};
                    cl->SetPipelineState(g.pso_rope.Get());
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                    const std::int64_t span = d3d12_rope_span(nd, node->ne[0]);
                    cl->Dispatch(
                        static_cast<UINT>((span + kD3d12RopeThreads - 1) / kD3d12RopeThreads),
                        static_cast<UINT>(node->ne[1]), static_cast<UINT>(node->ne[2]));
                    after_dispatch();
                    continue;
                }
                if (is_add) {
                    const std::uint32_t c[8] = {
                        static_cast<std::uint32_t>(node->ne[0]),
                        static_cast<std::uint32_t>(op.staged ? node->ne[0]
                                                             : w->nb[1] / sizeof(float)),
                        static_cast<std::uint32_t>(node->nb[1] / sizeof(float)),
                        0,
                        0,
                        0,
                        0,
                        0};
                    cl->SetPipelineState(g.pso_add_bias.Get());
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                    cl->Dispatch(
                        static_cast<UINT>((node->ne[0] + kD3d12AddThreads - 1) / kD3d12AddThreads),
                        static_cast<UINT>(node->ne[1]), 1);
                    after_dispatch();
                    continue;
                }
                if (node->op == GGML_OP_GET_ROWS) {
                    const std::uint32_t c[8] = {
                        static_cast<std::uint32_t>(node->ne[1]),
                        static_cast<std::uint32_t>(w->ne[0]),
                        static_cast<std::uint32_t>(w->ne[0] / kD3d12Chunk),
                        static_cast<std::uint32_t>(w->nb[1]),
                        0,
                        static_cast<std::uint32_t>(node->nb[1] / sizeof(float)),
                        0,
                        0};
                    cl->SetPipelineState(g.pso_get_rows.Get());
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                    cl->Dispatch(static_cast<UINT>(w->ne[0] / kD3d12Chunk),
                                 static_cast<UINT>(node->ne[1]), 1);
                    after_dispatch();
                    continue;
                }
                const int cpg = d3d12_mm_columns_per_group(w->type, node->ne[1], g.prefill_columns);
                const D3d12Dispatch d = d3d12_mm_dispatch(node->ne[0], node->ne[1], cpg);
                // Slot 6 bounds the four-column kernel's last tile; the
                // single-column kernels leave it as padding.
                const std::uint32_t c[8] = {static_cast<std::uint32_t>(w->ne[1]),
                                            static_cast<std::uint32_t>(w->ne[0]),
                                            static_cast<std::uint32_t>(w->ne[0] / kD3d12Chunk),
                                            static_cast<std::uint32_t>(w->nb[1]),
                                            op.xq_row,
                                            static_cast<std::uint32_t>(node->nb[1] / sizeof(float)),
                                            cpg == 4 ? static_cast<std::uint32_t>(node->ne[1]) : 0u,
                                            0};
                const int wide = d3d12_mm_threads(w->ne[0]) == kD3d12MmvThreadsLong ? 1 : 0;
                const int pi = pso_for(w->type);
                ID3D12PipelineState* pso = nullptr;
                if (pi >= 0)
                    pso = cpg == 4 ? g.pso_c4[pi][wide].Get() : g.pso[pi][wide].Get();
                if (!pso)
                    return false;
                if (cpg == 4)
                    ++c4_dispatches;
                cl->SetPipelineState(pso);
                cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                cl->Dispatch(d.groups_x, d.groups_y, 1);
                after_dispatch();
            }
            if (dt)
                cl->ResolveQueryData(g.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                                     static_cast<UINT>(ops.size() + 1), g.dts_rb.Get(), 0);
            if (ts) {
                cl->EndQuery(g.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
                cl->ResolveQueryData(g.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, g.ts_rb.Get(),
                                     0);
            }
            return true;
        },
        &g.phase);
    if (!ran)
        return false;
    bool ts_ok = false;
    double submission_gpu_ms = 0.0;
    if (ts && g.ts_freq > 0) {
        void* p = nullptr;
        if (SUCCEEDED(g.ts_rb->Map(0, nullptr, &p))) {
            const auto* t = static_cast<const std::uint64_t*>(p);
            const double ms = t[1] > t[0] ? 1000.0 * static_cast<double>(t[1] - t[0]) /
                                                static_cast<double>(g.ts_freq)
                                          : 0.0;
            g.last_gpu_ms += ms;
            ts_ok = t[1] > t[0];
            if (ts_ok) {
                g.phase.gpu_ms += ms;
                submission_gpu_ms = ms;
            }
            g.ts_rb->Unmap(0, nullptr);
        }
    }
    ++(ts_ok ? g.phase.ts_valid : g.phase.ts_missing);
    // A valid submission can still contribute its wait when the per-dispatch
    // query heap/readback is unavailable. Compute the equal split once.
    const std::optional<double> wait_share =
        g.dispatch_timing && ts_ok && !ops.empty()
            ? std::optional<double>((g.phase.exec_wait_ms - exec_before - submission_gpu_ms) /
                                    static_cast<double>(ops.size()))
            : std::nullopt;
    const bool mapped = d3d12_read_dispatch_times(
        g.dispatch_timing, dt, ops.size(), g.ts_freq,
        [&]() -> const std::uint64_t* {
            void* p = nullptr;
            const D3D12_RANGE range = {0, (ops.size() + 1) * sizeof(std::uint64_t)};
            return SUCCEEDED(g.dts_rb->Map(0, &range, &p)) ? static_cast<const std::uint64_t*>(p)
                                                           : nullptr;
        },
        [&](std::size_t i, const std::optional<double>& ms) {
            const ggml_tensor* node = ops[i].node;
            g.phase.layer.add(dispatch_layer_key(node), ms, wait_share);
            if (!ms) {
                g.phase.dispatch.note_missing();
                return;
            }
            const ggml_tensor* w = Transfer::dispatch_weight(node);
            const double bytes = node->op == GGML_OP_ADD || node->op == GGML_OP_ROPE
                                     ? static_cast<double>(ggml_nbytes(w))
                                 : node->op == GGML_OP_GET_ROWS
                                     ? static_cast<double>(w->nb[1]) * node->ne[1]
                                     : static_cast<double>(w->nb[1]) * w->ne[1];
            g.phase.dispatch.add(dispatch_kind(node), *ms, bytes, dispatch_columns(node));
        });
    if (mapped) {
        const D3D12_RANGE none = {0, 0};
        g.dts_rb->Unmap(0, &none);
    }
    g.n_dispatches += ops.size();
    g.n_c4_dispatches += c4_dispatches;
    g.phase.dispatches += ops.size();
    return true;
}

ggml_status backend_graph_compute(ggml_backend_t, ggml_cgraph* cgraph) {
    Gpu& g = gpu();
    if (g.disabled)
        return GGML_STATUS_FAILED;
    std::vector<const ggml_tensor*> mm;
    for (int i = 0; i < ggml_graph_n_nodes(cgraph); ++i) {
        const ggml_tensor* node = ggml_graph_node(cgraph, i);
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)
            continue;
        switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_GET_ROWS:
        case GGML_OP_ADD:
        case GGML_OP_ROPE:
            mm.push_back(node);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            break;
        default:
            GGML_ABORT("d3d12: unsupported op %s", ggml_op_desc(node));
        }
    }
    if (mm.empty())
        return GGML_STATUS_SUCCESS;

    std::lock_guard<std::mutex> lock(g.mu);
    if (g.disabled)
        return GGML_STATUS_FAILED;
    const auto t0 = std::chrono::steady_clock::now();
    g.last_gpu_ms = 0.0;
    // Activations are quantized on the CPU before the GPU reads them, so a
    // matmul whose input another matmul of the same batch produces (a LoRA
    // chain) waits for that batch. Matmuls sharing an input (q/k/v, gate/up)
    // share one quantized copy.
    std::vector<Op> ops;
    D3d12QuantCache done;
    struct RopeTable { // a cos/sin table staged in this submission
        const void* pos;
        std::int64_t n;
        D3d12RopeParams p;
        std::size_t off;
    };
    std::vector<RopeTable> tables;
    std::size_t used = 0;
    auto flush = [&]() -> bool {
        if (ops.empty())
            return true;
        const bool ok = submit_ops(g, ops);
        ops.clear();
        done.clear();
        tables.clear();
        used = 0;
        return ok;
    };
    for (const ggml_tensor* node : mm) {
        if (node->op == GGML_OP_ROPE) {
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* pos = node->src[1];
            GGML_ASSERT(a->buffer && node->buffer && is_ours(node->buffer->buft));
            GGML_ASSERT(pos->buffer && ggml_backend_buffer_is_host(pos->buffer));
            if (ggml_nelements(node) == 0)
                continue;
            const std::int32_t* op_params = node->op_params;
            D3d12RopeParams rp;
            rp.n_dims = op_params[1];
            std::memcpy(&rp.freq_base, op_params + 5, sizeof(float));
            std::memcpy(&rp.freq_scale, op_params + 6, sizeof(float));
            std::memcpy(&rp.attn_factor, op_params + 8, sizeof(float));
            const std::int64_t nt = node->ne[2];
            const std::size_t tab_bytes = static_cast<std::size_t>(nt) * rp.n_dims * sizeof(float);
            const bool direct = a->buffer->buft == &kHostBuft;
            std::size_t xbytes = 0;
            if (!direct) {
                GGML_ASSERT(ggml_backend_buffer_is_host(a->buffer));
                xbytes = static_cast<std::size_t>(ggml_nbytes(a));
            }
            // Same positions and rope parameters share one table (q and k of a
            // layer) within this graph evaluation; the next layer's starts anew.
            const auto find_table = [&]() -> const RopeTable* {
                for (const RopeTable& t : tables)
                    if (t.pos == pos->data && t.n == nt && t.p.n_dims == rp.n_dims &&
                        t.p.freq_base == rp.freq_base && t.p.freq_scale == rp.freq_scale &&
                        t.p.attn_factor == rp.attn_factor)
                        return &t;
                return nullptr;
            };
            const auto need_bytes = [&](bool has_table) {
                return ((xbytes + 255) & ~std::size_t(255)) +
                       (has_table ? 0 : ((tab_bytes + 255) & ~std::size_t(255)));
            };
            const RopeTable* tab = find_table();
            if (used + need_bytes(tab != nullptr) > g.xq_bytes) {
                if (!flush())
                    return GGML_STATUS_FAILED;
                tab = nullptr; // flush() dropped the staged tables
            }
            Op o{node, 0, 0, true};
            o.n_dims = rp.n_dims;
            o.mode = op_params[2];
            if (!ensure_xq(g, used + need_bytes(tab != nullptr)))
                return GGML_STATUS_FAILED;
            if (!direct) {
                // Another host buffer: a dense copy (contiguous, so one memcpy).
                std::memcpy(g.xq_ptr + used, a->data, xbytes);
                o.xq_off = used;
                used += (xbytes + 255) & ~std::size_t(255);
            } else {
                o.staged = false;
            }
            if (!tab) {
                const auto* ids = static_cast<const std::int32_t*>(pos->data);
                auto* t = reinterpret_cast<float*>(g.xq_ptr + used);
                for (std::int64_t i = 0; i < nt; ++i)
                    d3d12_rope_cache(rp, ids[i], t + i * rp.n_dims);
                tables.push_back({pos->data, nt, rp, used});
                tab = &tables.back();
                used += (tab_bytes + 255) & ~std::size_t(255);
            }
            o.tab_off = tab->off;
            ops.push_back(o);
            done.note_write(node);
            continue;
        }
        if (node->op == GGML_OP_ADD) {
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* b = node->src[1];
            GGML_ASSERT(b->buffer && b->buffer->buft == &kWeightsBuft);
            GGML_ASSERT(a->buffer && node->buffer && node->buffer->buft == &kHostBuft);
            if (ggml_nelements(node) == 0)
                continue;
            if (a->buffer->buft == &kHostBuft) {
                ops.push_back({node, 0, 0, false});
            } else {
                // Another host buffer: stage a dense copy. Not produced by this
                // batch (its outputs are all ours), so it is already computed.
                GGML_ASSERT(ggml_backend_buffer_is_host(a->buffer));
                const std::size_t row = static_cast<std::size_t>(a->ne[0]) * sizeof(float);
                const std::size_t bytes = row * static_cast<std::size_t>(a->ne[1]);
                if (used + bytes > g.xq_bytes && !flush())
                    return GGML_STATUS_FAILED;
                if (!ensure_xq(g, used + bytes))
                    return GGML_STATUS_FAILED;
                for (std::int64_t c = 0; c < a->ne[1]; ++c)
                    std::memcpy(g.xq_ptr + used + c * row,
                                static_cast<const std::uint8_t*>(a->data) + c * a->nb[1], row);
                ops.push_back({node, used, 0, true});
                used += (bytes + 255) & ~std::size_t(255);
            }
            done.note_write(node);
            continue;
        }
        const ggml_tensor* w = node->src[0];
        const ggml_tensor* x = node->src[1];
        GGML_ASSERT(w->buffer && w->buffer->buft == &kWeightsBuft);
        GGML_ASSERT(x->buffer && ggml_backend_buffer_is_host(x->buffer));
        GGML_ASSERT(node->buffer && is_ours(node->buffer->buft));
        if (ggml_nelements(node) == 0)
            continue; // a ubatch without output rows: nothing to compute
        if (node->op == GGML_OP_GET_ROWS) {
            // Row ids are tiny: stage them next to the quantized activations.
            const std::size_t bytes = static_cast<std::size_t>(x->ne[0]) * sizeof(std::int32_t);
            if (used + bytes > g.xq_bytes && !flush())
                return GGML_STATUS_FAILED;
            if (!ensure_xq(g, used + bytes))
                return GGML_STATUS_FAILED;
            std::memcpy(g.xq_ptr + used, x->data, bytes);
            // The kernel does not bound-check rows; ggml-cpu asserts the same.
            const auto* ids = reinterpret_cast<const std::int32_t*>(g.xq_ptr + used);
            for (std::int64_t i = 0; i < x->ne[0]; ++i)
                GGML_ASSERT(ids[i] >= 0 && ids[i] < w->ne[1]);
            ops.push_back({node, used, 0, true});
            done.note_write(node);
            used += (bytes + 255) & ~std::size_t(255);
            continue;
        }
        // The CPU must see every earlier GPU write to the activation before it
        // can reuse or regenerate the q8 copy. flush waits and drops all staged copies.
        if (done.needs_flush(x) && !flush())
            return GGML_STATUS_FAILED;
        const ggml_type at = d3d12_activation_type(w->type);
        const int k = static_cast<int>(x->ne[0]);
        const int ncols = static_cast<int>(x->ne[1]);
        const std::uint32_t row = static_cast<std::uint32_t>(ggml_row_size(at, k));
        const D3d12QuantKey qk{d3d12_tensor_owner(x), x->data, x->nb[1], at, row};
        std::optional<D3d12QuantHit> q = done.find(qk, ncols);
        if (!q) {
            const std::size_t bytes = static_cast<std::size_t>(row) * ncols;
            if (used + bytes > g.xq_bytes && !flush())
                return GGML_STATUS_FAILED;
            if (!ensure_xq(g, used + bytes))
                return GGML_STATUS_FAILED;
            const auto tq = std::chrono::steady_clock::now();
            d3d12_quantize_activations(w->type, static_cast<const float*>(x->data),
                                       x->nb[1] / sizeof(float), k, ncols, g.xq_ptr + used);
            g.phase.quant_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq)
                    .count();
            q = done.insert(qk, used, ncols);
            used += (bytes + 255) & ~std::size_t(255); // root UAV addresses stay aligned
        }
        ops.push_back({node, q->off, q->row, true});
        done.note_write(node);
    }
    if (!flush())
        return GGML_STATUS_FAILED;
    const double call_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++g.n_calls;
    g.gpu_ms += g.last_gpu_ms;
    g.wall_ms += call_ms;
    ++g.phase.calls;
    g.phase.wall_ms += call_ms;
    return GGML_STATUS_SUCCESS;
}

} // namespace

bool ggml_d3d12_take_stats(D3d12PhaseStats* out) {
    return Transfer::take_phase_stats(out);
}

namespace {

ggml_guid_t backend_guid() {
    static ggml_guid guid = {0x78, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2d, 0x64,
                             0x33, 0x64, 0x31, 0x32, 0x2d, 0x76, 0x30, 0x31};
    return &guid;
}

const ggml_backend_i kBackendIface = {
    /* .get_name            = */ backend_name,
    /* .free                = */ backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr, // graph_compute completes before returning
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

// --- Device ---

const char* dev_name(ggml_backend_dev_t) {
    return "D3D12";
}
const char* dev_description(ggml_backend_dev_t) {
    return "xllama D3D12 compute (Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS matmul, Q6_K get_rows, F32 "
           "bias add and ROPE)";
}
void dev_memory(ggml_backend_dev_t, size_t* free, size_t* total) {
    *free = *total = 0;
    Gpu& g = gpu();
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter3> adapter;
    if (!g.ok || FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) ||
        FAILED(factory->EnumAdapterByLuid(g.luid, IID_PPV_ARGS(&adapter))))
        return;
    DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        *total = static_cast<size_t>(info.Budget);
        *free = info.Budget > info.CurrentUsage
                    ? static_cast<size_t>(info.Budget - info.CurrentUsage)
                    : 0;
    }
}
// An integrated GPU using host memory: init_gpu refuses an adapter that is not
// cache-coherent UMA, so every D3D12 buffer lives in the process's system
// memory and counts against the app's limit (the session admission relies on
// this, memory_admission.h). xllama always passes the device explicitly
// (apply_gguf_gpu_layers), so llama.cpp's GPU-before-iGPU device pick never runs.
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}
void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name = dev_name(dev);
    props->description = dev_description(dev);
    props->type = dev_type(dev);
    props->device_id = nullptr;
    dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {/* async */ false, /* host_buffer */ false, /* buffer_from_host_ptr */ false,
                   /* events */ false, /* mmap_support */ false};
}
ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char*) {
    Gpu& g = gpu();
    if (!g.ok || g.disabled)
        return nullptr;
    return new ggml_backend{backend_guid(), kBackendIface, dev, nullptr};
}
ggml_backend_buffer_type_t dev_buffer_type(ggml_backend_dev_t) {
    return &kHostBuft;
}

bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    switch (op->op) {
    case GGML_OP_NONE:
    case GGML_OP_RESHAPE:
    case GGML_OP_VIEW:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
        return true;
    case GGML_OP_MUL_MAT: {
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* x = op->src[1];
        D3d12MatmulDesc d;
        d.src0_type = w->type;
        d.ne00 = w->ne[0];
        d.ne01 = w->ne[1];
        d.ne02 = w->ne[2];
        d.ne03 = w->ne[3];
        d.ne10 = x->ne[0];
        d.ne11 = x->ne[1];
        d.ne12 = x->ne[2];
        d.ne13 = x->ne[3];
        d.src1_type = x->type;
        d.dst_type = op->type;
        d.src0_contiguous = ggml_is_contiguous(w);
        d.src1_contiguous = ggml_is_contiguous(x);
        d.src0_in_weight_buffer = w->buffer && w->buffer->buft == &kWeightsBuft;
        const bool ok = d3d12_mm_supported(d, gpu().optional_mmv);
        // A refused matmul whose weight already sits in D3D12_Weights means a
        // placement the backend then cannot run — log the first few (D2b #309).
        static int logged = 0;
        if (!ok && w->buffer && w->buffer->buft == &kWeightsBuft && logged < 8) {
            ++logged;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] d3d12: MUL_MAT refused: %s %lldx%lld x [%lld,%lld,%lld,%lld] "
                          "src1=%s dst=%s\n",
                          ggml_type_name(w->type), static_cast<long long>(w->ne[0]),
                          static_cast<long long>(w->ne[1]), static_cast<long long>(x->ne[0]),
                          static_cast<long long>(x->ne[1]), static_cast<long long>(x->ne[2]),
                          static_cast<long long>(x->ne[3]), ggml_type_name(x->type),
                          ggml_type_name(op->type));
            log_output(msg);
        }
        return ok;
    }
    case GGML_OP_GET_ROWS: {
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* ids = op->src[1];
        D3d12GetRowsDesc d;
        d.src0_type = w->type;
        d.ne00 = w->ne[0];
        d.ne01 = w->ne[1];
        d.ne02 = w->ne[2];
        d.ne03 = w->ne[3];
        d.src1_type = ids->type;
        d.ne10 = ids->ne[0];
        d.ne11 = ids->ne[1];
        d.ne12 = ids->ne[2];
        d.dst_type = op->type;
        d.src0_contiguous = ggml_is_contiguous(w);
        d.src1_contiguous = ggml_is_contiguous(ids);
        d.src0_in_weight_buffer = w->buffer && w->buffer->buft == &kWeightsBuft;
        return d3d12_get_rows_supported(d);
    }
    case GGML_OP_ROPE: {
        if (!gpu().rope)
            return false;
        const ggml_tensor* a = op->src[0];
        const ggml_tensor* pos = op->src[1];
        D3d12RopeDesc d;
        d.src0_type = a->type;
        d.ne0 = a->ne[0];
        d.ne1 = a->ne[1];
        d.ne2 = a->ne[2];
        d.ne3 = a->ne[3];
        d.dst_type = op->type;
        d.same_shape = ggml_are_same_shape(a, op);
        d.src0_contiguous = ggml_is_contiguous(a);
        d.dst_contiguous = ggml_is_contiguous(op);
        d.src0_in_weight_buffer = a->buffer && a->buffer->buft == &kWeightsBuft;
        d.src0_in_non_host_buffer = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
        d.pos_in_non_host_buffer = pos->buffer && !ggml_backend_buffer_is_host(pos->buffer);
        d.pos_type = pos->type;
        d.ne_pos = pos->ne[0] * pos->ne[1] * pos->ne[2] * pos->ne[3];
        d.has_freq_factors = op->src[2] != nullptr;
        d.n_dims = op->op_params[1];
        d.mode = op->op_params[2];
        d.n_offs = op->op_params[15];
        std::memcpy(&d.ext_factor, op->op_params + 7, sizeof(float));
        return d3d12_rope_supported(d);
    }
    case GGML_OP_ADD:
        return gpu().bias_add && d3d12_add_supported(op, &kWeightsBuft, &kHostBuft);
    default:
        return false;
    }
}
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return is_ours(buft);
}

const ggml_backend_device_i kDeviceIface = {
    /* .get_name             = */ dev_name,
    /* .get_description      = */ dev_description,
    /* .get_memory           = */ dev_memory,
    /* .get_type             = */ dev_type,
    /* .get_props            = */ dev_props,
    /* .init_backend         = */ dev_init_backend,
    /* .get_buffer_type      = */ dev_buffer_type,
    // The default buft doubles as the host buft: llama.cpp then allocates the
    // CPU backend's compute buffer in D3D12_Host, which supports_buft accepts,
    // so the scheduler stops copying every matmul input into a second buffer.
    /* .get_host_buffer_type = */ dev_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ dev_supports_op,
    /* .supports_buft        = */ dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// --- Registry ---

const char* reg_name(ggml_backend_reg_t) {
    return "D3D12";
}
size_t reg_device_count(ggml_backend_reg_t) {
    return 1;
}
ggml_backend_dev_t reg_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return device_ptr();
}

// Weights live in the extra buft; llama.cpp lists it after the default one.
ggml_backend_buffer_type_t* dev_extra_bufts(ggml_backend_dev_t) {
    static ggml_backend_buffer_type_t list[] = {&kWeightsBuft, nullptr};
    return list;
}

void* reg_proc_address(ggml_backend_reg_t, const char* name) {
    if (std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0)
        return reinterpret_cast<void*>(dev_extra_bufts);
    return nullptr;
}

const ggml_backend_reg_i kRegIface = {
    /* .get_name         = */ reg_name,
    /* .get_device_count = */ reg_device_count,
    /* .get_device       = */ reg_device,
    /* .get_proc_address = */ reg_proc_address,
};

ggml_backend_reg kReg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ kRegIface,
    /* .context     = */ nullptr,
};

ggml_backend_device kDevice = {
    /* .iface   = */ kDeviceIface,
    /* .reg     = */ &kReg,
    /* .context = */ nullptr,
};

ggml_backend_dev_t device_ptr() {
    return &kDevice;
}

} // namespace

bool ggml_d3d12_disabled() {
    const Gpu* g = ready_gpu.load(std::memory_order_acquire);
    return g && g->disabled;
}

bool ggml_d3d12_set_device(D3d12BackendDevice device) {
    std::lock_guard<std::mutex> lock(supplied_device_mu);
    if (ready_gpu.load(std::memory_order_acquire))
        return false;
    // A queue belongs to the device that created it: without that device the
    // backend would drop it and create its own, and the caller would believe
    // its queue is in use.
    if (device.queue && !device.device)
        return false;
    supplied_device = std::move(device);
    return true;
}

D3d12BackendSnapshot ggml_d3d12_snapshot() {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    D3d12BackendSnapshot s;
    s.disabled = g.disabled;
    s.pending = g.submission.pending();
    s.accepted = g.submission.accepted();
    s.unresolved = g.submission.unresolved();
    s.bias_add = g.bias_add;
    s.dispatch_timing = g.dispatch_timing;
    s.target = g.submission.target();
    s.completed = g.ok ? g.native().completed() : 0;
    s.submissions = g.phase.submissions;
    s.pinned = g.bound_resources.size();
    for (const auto& entry : g.bound_resources)
        s.pinned_bytes += entry.resource->GetDesc().Width;
    return s;
}

std::vector<ComPtr<ID3D12Resource>> ggml_d3d12_pinned() {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    std::vector<ComPtr<ID3D12Resource>> pinned;
    for (const auto& entry : g.bound_resources)
        pinned.push_back(entry.resource);
    return pinned;
}

ID3D12Resource* ggml_d3d12_buffer_resource(ggml_backend_buffer_t buffer) {
    return static_cast<BufCtx*>(buffer->context)->res.Get();
}

void poll_ggml_submission_retirement() {
    Transfer::poll_submission_retirement();
}

bool ggml_d3d12_register() {
    static std::once_flag once;
    static bool registered = false;
    std::call_once(once, [] {
        Gpu& g = gpu();
        if (!g.ok) {
            log_output(("[xllama] d3d12: backend unavailable: " + g.error + "\n").c_str());
            return;
        }
        kHostBuft.device = &kDevice;
        kWeightsBuft.device = &kDevice;
        ggml_backend_register(&kReg);
        registered = true;
    });
    if (registered && gpu().disabled) {
        poll_ggml_submission_retirement();
        return false;
    }
    return registered;
}

ggml_backend_buffer_type_t ggml_d3d12_weights_buft() {
    return ggml_d3d12_register() ? &kWeightsBuft : nullptr;
}

// --- Selftest ---

D3d12DeviceCapabilities ggml_d3d12_device_capabilities() {
    const Gpu& g = gpu();
    d3d12c::CapabilityBackendState state;
    state.ready = g.ok;
    state.architecture = g.architecture;
    if (g.device)
        state.shader_model = g.shader_model; // init_gpu ran the one query (#796)
    state.direct_queue = g.queue.Get();
    state.direct_queue_create_hr = g.direct_queue_create_hr;
    state.timestamp_resources_ready = g.ts && g.ts_rb && g.ts_freq > 0;
    const D3d12DeviceCapabilities caps = d3d12c::collect_device_capabilities(g.device.Get(), state);
    // The probe creates temporary COMPUTE/COPY queues on this device (after the
    // selftest cases, #841). Report a removal it left behind.
    Transfer::log_device_removed_once(gpu());
    return caps;
}

namespace {

constexpr int kSelftestTimedRuns = 5;

struct SelftestCase {
    ggml_type type;
    const char* name;
    int n, k, ncols;
};

// The selftest's matmul cases, in the order it runs them. Shapes of the D2 target
// models; q6_k 2048x11008 has 2-byte-aligned rows. The first is also the init
// queue probe's first_dispatch stage.
constexpr SelftestCase kSelftestCases[] = {
    {GGML_TYPE_Q4_0, "q4_0", 8192, 2048, 1},
    {GGML_TYPE_Q4_0, "q4_0", 2048, 8192, 1},
    {GGML_TYPE_Q4_K, "q4_k", 11008, 2048, 1},
    {GGML_TYPE_Q4_K, "q4_k", 2048, 11008, 1},
    {GGML_TYPE_Q6_K, "q6_k", 2048, 11008, 1},
    {GGML_TYPE_Q6_K, "q6_k", 65536, 1024, 1},
    {GGML_TYPE_Q4_0, "q4_0", 1024, 1024, 7},
    {GGML_TYPE_Q4_K, "q4_k", 1024, 1024, 7},
    {GGML_TYPE_Q6_K, "q6_k", 1024, 1024, 7},
    {GGML_TYPE_Q4_0, "q4_0", 1024, 1024, 512},
    {GGML_TYPE_Q4_K, "q4_k", 1024, 1024, 512},
    {GGML_TYPE_Q6_K, "q6_k", 1024, 1024, 512},
    {GGML_TYPE_Q5_K, "q5_k", 11008, 2048, 1},
    {GGML_TYPE_Q5_K, "q5_k", 2048, 11008, 1},
    {GGML_TYPE_Q5_K, "q5_k", 1024, 1024, 7},
    {GGML_TYPE_Q5_K, "q5_k", 1024, 1024, 512},
    {GGML_TYPE_IQ4_XS, "iq4_xs", 2048, 2048, 1},
    {GGML_TYPE_IQ4_XS, "iq4_xs", 1024, 1024, 7},
    {GGML_TYPE_IQ4_XS, "iq4_xs", 1024, 1024, 512},
    {GGML_TYPE_IQ3_XXS, "iq3_xxs", 2048, 2048, 1},
    {GGML_TYPE_IQ3_XXS, "iq3_xxs", 1024, 1024, 7},
    // 98-byte rows, 2-byte aligned. Correctness only: packed GB/s is not
    // a throughput signal (d3d12_selftest_speed_gated).
    {GGML_TYPE_IQ3_XXS, "iq3_xxs", 3, 256, 1},
};

} // namespace

// Random weights in [-1, 1) quantized into `q` (sized ggml_nbytes for n rows
// of k), generated a block of rows at a time. Materializing all n*k floats
// first costs 1187 MiB for the 151936x2048 get_rows case, more than an App
// designation's 1024 MB limit (uwp-constraints.md). The rng stream is consumed
// in the same order as one n*k fill and every ggml quantizer works row by row,
// so the bytes are those of the one-shot form.
void d3d12_fill_quantized_uniform(ggml_type type, int n, int k, std::mt19937& rng,
                                  std::vector<std::uint8_t>& q) {
    constexpr int kBlockRows = 4096;
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    const std::size_t row_bytes = ggml_row_size(type, k);
    std::vector<float> block(static_cast<std::size_t>(std::min(kBlockRows, n)) * k);
    for (int r0 = 0; r0 < n; r0 += kBlockRows) {
        const int rows = std::min(kBlockRows, n - r0);
        const std::size_t count = static_cast<std::size_t>(rows) * k;
        for (std::size_t i = 0; i < count; ++i)
            block[i] = uni(rng);
        ggml_quantize_chunk(type, block.data(), q.data() + static_cast<std::size_t>(r0) * row_bytes,
                            0, rows, k, nullptr);
    }
}

// Max |gpu - cpu| / max |cpu| against the CPU backend's own path: the
// vec_dot type's from_float, then ggml's vec_dot (#312, gate A).
double d3d12_reference_rel_err(ggml_type t, const std::vector<std::uint8_t>& q,
                               std::size_t row_bytes, const std::vector<float>& x,
                               const std::vector<float>& y, int n, int k, int ncols) {
    ggml_cpu_init();
    const auto* wt = ggml_get_type_traits_cpu(t);
    std::vector<std::uint8_t> xq(ggml_row_size(wt->vec_dot_type, k));
    double max_ref = 0.0, max_diff = 0.0;
    for (int c = 0; c < ncols; ++c) {
        ggml_get_type_traits_cpu(wt->vec_dot_type)
            ->from_float(x.data() + static_cast<std::size_t>(c) * k, xq.data(), k);
        for (int r = 0; r < n; ++r) {
            float ref = 0.f;
            wt->vec_dot(k, &ref, 0, q.data() + static_cast<std::size_t>(r) * row_bytes, 0,
                        xq.data(), 0, 1);
            const double got = y[static_cast<std::size_t>(c) * n + r];
            // std::max ignores a NaN operand, which would hide corrupt output.
            if (!std::isfinite(ref) || !std::isfinite(got))
                return std::numeric_limits<double>::infinity();
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref)));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref) - got));
        }
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

namespace {

D3d12SelftestRow run_case(ggml_backend_t backend, const SelftestCase& sc) {
    D3d12SelftestRow row;
    row.type = sc.name;
    row.n = sc.n;
    row.k = sc.k;
    row.ncols = sc.ncols;

    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx_w, sc.type, sc.k, sc.n);
    ggml_tensor* x = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, sc.k, sc.ncols);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_x, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;

    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_x);
        ggml_free(ctx_w);
    };
    if (!wbuf || !xbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }

    std::mt19937 rng(1234u + static_cast<unsigned>(sc.n + sc.k + sc.ncols));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<std::uint8_t> q(ggml_nbytes(w));
    d3d12_fill_quantized_uniform(sc.type, sc.n, sc.k, rng, q);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    std::vector<float> xf(static_cast<std::size_t>(sc.k) * sc.ncols);
    for (float& v : xf)
        v = uni(rng);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_tensor* y = ggml_mul_mat(ctx_g, w, x);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    // Warm-up, then the median of kSelftestTimedRuns: one sample of a ~9 MB
    // matmul swung from 78 to 109 GB/s across back-to-back selftests (CI
    // 1.6.0.1154, same blob).
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        st = ggml_backend_graph_compute(backend, gf);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    row.packed_gbs = row.gpu_ms > 0.0 ? static_cast<double>(q.size()) / 1e6 / row.gpu_ms : 0.0;
    std::vector<float> yf(static_cast<std::size_t>(sc.n) * sc.ncols);
    ggml_backend_tensor_get(y, yf.data(), 0, yf.size() * sizeof(float));
    row.rel_err = d3d12_reference_rel_err(sc.type, q, w->nb[1], xf, yf, sc.n, sc.k, sc.ncols);
    row.ok = row.rel_err <= kD3d12SelftestRelTol;
    if (!row.ok)
        row.error = "mismatch vs the CPU backend (q8 vec_dot)";
    cleanup();
    return row;
}

// GET_ROWS from a Q6_K weight (the tied token_embd path, #309): the GPU must
// equal ggml's dequantizer bit for bit, as the host emulation does.
D3d12SelftestRow run_get_rows_case(ggml_backend_t backend, int n, int k) {
    D3d12SelftestRow row;
    row.type = "get_rows_q6_k";
    row.n = n;
    row.k = k;
    const std::int32_t ids_v[] = {0, 1, n / 2 + 1, n - 1, 7, n / 3};
    const int n_ids = static_cast<int>(sizeof(ids_v) / sizeof(ids_v[0]));
    row.ncols = n_ids;

    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_i = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q6_K, k, n);
    ggml_tensor* ids = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, n_ids);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        if (ibuf)
            ggml_backend_buffer_free(ibuf);
        ggml_free(ctx_g);
        ggml_free(ctx_i);
        ggml_free(ctx_w);
    };
    if (!wbuf || !ibuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(99u);
    std::vector<std::uint8_t> q(ggml_nbytes(w));
    d3d12_fill_quantized_uniform(GGML_TYPE_Q6_K, n, k, rng, q);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    ggml_backend_tensor_set(ids, ids_v, 0, sizeof(ids_v));

    ggml_tensor* y = ggml_get_rows(ctx_g, w, ids);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> got(static_cast<std::size_t>(k) * n_ids), ref(static_cast<std::size_t>(k));
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
    double max_ref = 0.0, max_diff = 0.0;
    for (int i = 0; i < n_ids; ++i) {
        ggml_get_type_traits(GGML_TYPE_Q6_K)
            ->to_float(q.data() + static_cast<std::size_t>(ids_v[i]) * w->nb[1], ref.data(), k);
        for (int j = 0; j < k; ++j) {
            const double actual = got[static_cast<std::size_t>(i) * k + j];
            if (!std::isfinite(ref[j]) || !std::isfinite(actual)) {
                row.rel_err = std::numeric_limits<double>::infinity();
                row.error = "non-finite get_rows reference or output";
                cleanup();
                return row;
            }
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[j])));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref[j]) - actual));
        }
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = max_diff == 0.0; // bit-exact, like the host emulation
    if (!row.ok)
        row.error = "mismatch vs ggml dequantize_row_q6_K";
    cleanup();
    return row;
}

// "cold_scratch=1" means no op has allocated the staging buffer yet: the op
// about to run is the first one to reach it, and bench-d3d12-selftest.sh gates on it.
void log_cold_scratch(const char* what) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    log_output(std::string("[xllama] d3d12be: ") + what + " cold_scratch=" + (g.xq ? "0" : "1") +
               "\n");
}

// Run before the staged cases so a direct ADD cannot rely on an existing scratch buffer.
D3d12SelftestRow run_bias_add_case(ggml_backend_t backend) {
    constexpr int width = 129;
    constexpr int columns = 2;
    constexpr int stride = width + 4;
    constexpr int input_offset = 1, bias_offset = 2;
    D3d12SelftestRow row;
    row.type = "add_f32";
    row.n = width;
    row.ncols = columns;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init(params), ggml_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> activations(ggml_init(params),
                                                                          ggml_free);
    if (!weights || !activations) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* bias_storage =
        ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, bias_offset + width);
    ggml_tensor* bias =
        ggml_view_1d(weights.get(), bias_storage, width, bias_offset * sizeof(float));
    ggml_tensor* storage = ggml_new_tensor_1d(activations.get(), GGML_TYPE_F32, columns * stride);
    ggml_tensor* input = ggml_view_2d(activations.get(), storage, width, columns,
                                      stride * sizeof(float), input_offset * sizeof(float));
    ggml_tensor* output = ggml_add_inplace(activations.get(), input, bias);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> bias_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), &kWeightsBuft),
        ggml_backend_buffer_free);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(activations.get(), &kHostBuft),
        ggml_backend_buffer_free);
    if (!bias_buffer || !host_buffer) {
        row.error = "buffer allocation failed";
        return row;
    }

    // A raw SRV/UAV requires a 16-byte-aligned root address. Both sources
    // here start inside that boundary, and the output aliases the input.
    // The weight buffer can be read as an SRV, but never bound as an input UAV.
    ggml_tensor* invalid = ggml_add(activations.get(), bias, bias);
    if (!ggml_backend_supports_op(backend, output) || ggml_backend_supports_op(backend, invalid)) {
        row.error = "incorrect bias ADD buffer placement";
        return row;
    }

    const ggml_init_params ref_params = {ggml_graph_overhead() + (1u << 20), nullptr, false};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ref(ggml_init(ref_params), ggml_free);
    if (!ref) {
        row.error = "reference context allocation failed";
        return row;
    }
    ggml_tensor* ref_bias = ggml_new_tensor_1d(ref.get(), GGML_TYPE_F32, width);
    ggml_tensor* ref_input = ggml_new_tensor_2d(ref.get(), GGML_TYPE_F32, width, columns);
    auto* bias_values = static_cast<float*>(ref_bias->data);
    for (int i = 0; i < width; ++i)
        bias_values[i] = static_cast<float>(i - 64) * 0.25f;
    bias_values[0] = -0.0f;
    bias_values[1] = bias_values[2] = 0x1p-24f;
    bias_values[3] = std::numeric_limits<float>::denorm_min();
    float expected[stride * columns];
    std::fill_n(expected, stride * columns, -4095.0f);
    for (int c = 0; c < columns; ++c) {
        float* x = static_cast<float*>(ref_input->data) + c * width;
        for (int i = 0; i < width; ++i)
            x[i] = static_cast<float>((c - 1) * width + i) * 0.125f;
        x[0] = -0.0f;
        x[1] = 1.0f;
        x[2] = std::nextafter(1.0f, 2.0f); // these two rounding ties go in opposite directions
        x[3] = std::numeric_limits<float>::denorm_min();
        std::copy_n(x, width, expected + c * stride + input_offset);
    }
    ggml_backend_tensor_set(bias, bias_values, 0, width * sizeof(float));
    ggml_backend_tensor_set(storage, expected, 0, sizeof(expected));
    ggml_tensor* ref_output = ggml_add(ref.get(), ref_input, ref_bias);
    ggml_cgraph* ref_graph = ggml_new_graph(ref.get());
    ggml_build_forward_expand(ref_graph, ref_output);
    if (ggml_graph_compute_with_ctx(ref.get(), ref_graph, 1) != GGML_STATUS_SUCCESS) {
        row.error = "cpu reference failed";
        return row;
    }
    for (int c = 0; c < columns; ++c)
        std::copy_n(static_cast<const float*>(ref_output->data) + c * width, width,
                    expected + c * stride + input_offset);
    ggml_cgraph* graph = ggml_new_graph(activations.get());
    ggml_build_forward_expand(graph, output);
    log_cold_scratch("bias ADD");
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        return row;
    }

    row.gpu_ms = gpu().last_gpu_ms;
    float actual[stride * columns];
    ggml_backend_tensor_get(storage, actual, 0, sizeof(actual));
    // #757 contract: each float equals ggml-cpu, or the DAZ+FTZ reference
    // (the Series S GPU flushes subnormals despite fp32-denorm-mode=preserve).
    // The padding has to keep its exact fill. The note records which held.
    float ftz_expected[stride * columns];
    std::copy_n(expected, stride * columns, ftz_expected);
    for (int c = 0; c < columns; ++c) {
        const float* x = static_cast<const float*>(ref_input->data) + c * width;
        for (int i = 0; i < width; ++i)
            ftz_expected[c * stride + input_offset + i] =
                d3d12_add_f32_daz_ftz(x[i], bias_values[i]);
    }
    const D3d12F32Match match = d3d12_match_f32_exact_or_ftz(
        actual, expected, ftz_expected, stride * columns, stride, input_offset, width);
    row.ok = match.ok;
    if (row.ok) {
        row.error = match.ftz ? "match=ftz" : "match=exact";
    } else {
        double max_diff = 0.0;
        double max_ref = 0.0;
        for (int i = 0; i < stride * columns; ++i) {
            if (!std::isfinite(actual[i])) {
                max_diff = std::numeric_limits<double>::infinity();
                break;
            }
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
        row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
        row.error = "bias ADD differs from ggml-cpu and its DAZ+FTZ reference or overwrote view "
                    "padding: first " +
                    match.first_mismatch;
    }
    return row;
}

// ROPE on the GPU against ggml-cpu's ggml_rope_ext (G2: NMSE <= 1e-7, the
// test-backend-ops bound). `staged` puts the activations in a plain CPU buffer so
// the backend copies them into xq; otherwise it reads the D3D12_Host buffer in
// place. n = head_dim, k = heads, ncols = tokens. Max |diff| and bit identity go
// in the note (the error column) whatever the verdict.
D3d12SelftestRow run_rope_case(ggml_backend_t backend, int mode, bool staged, int head_dim,
                               int heads, int tokens, int n_dims) {
    D3d12SelftestRow row;
    row.type = std::string(mode == kD3d12RopeModeNeox ? "rope_neox" : "rope_norm") +
               (staged ? "_staged" : "");
    row.n = head_dim;
    row.k = heads;
    row.ncols = tokens;
    const float freq_base = 1000000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
    const std::size_t count = static_cast<std::size_t>(head_dim) * heads * tokens;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_p = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_x || !ctx_p || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
        return row;
    }
    ggml_tensor* x = ggml_new_tensor_3d(ctx_x, GGML_TYPE_F32, head_dim, heads, tokens);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx_p, GGML_TYPE_I32, tokens);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(
        ctx_x, staged ? ggml_backend_cpu_buffer_type() : &kHostBuft);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        if (pbuf)
            ggml_backend_buffer_free(pbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
    };
    if (!xbuf || !pbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(4242u + static_cast<unsigned>(mode * 17 + tokens));
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    std::vector<float> xf(count);
    for (float& v : xf)
        v = uni(rng);
    std::vector<std::int32_t> pv(static_cast<std::size_t>(tokens));
    for (int i = 0; i < tokens; ++i)
        pv[static_cast<std::size_t>(i)] = 311 + 5 * i; // decode-like positions
    ggml_backend_tensor_set(x, xf.data(), 0, count * sizeof(float));
    ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(std::int32_t));

    ggml_tensor* y = ggml_rope_ext(ctx_g, x, pos, nullptr, n_dims, mode, 0, freq_base, freq_scale,
                                   0.0f, attn_factor, 32.0f, 1.0f);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> got(count);
    ggml_backend_tensor_get(y, got.data(), 0, count * sizeof(float));

    // Reference: the same ROPE on ggml-cpu.
    ggml_init_params rp = {};
    rp.mem_size = count * sizeof(float) * 2 + (4u << 20);
    ggml_context* rc = ggml_init(rp);
    if (!rc) {
        row.error = "reference context allocation failed";
        cleanup();
        return row;
    }
    ggml_tensor* rx = ggml_new_tensor_3d(rc, GGML_TYPE_F32, head_dim, heads, tokens);
    ggml_tensor* rpos = ggml_new_tensor_1d(rc, GGML_TYPE_I32, tokens);
    std::memcpy(rx->data, xf.data(), count * sizeof(float));
    std::memcpy(rpos->data, pv.data(), pv.size() * sizeof(std::int32_t));
    ggml_tensor* ry = ggml_rope_ext(rc, rx, rpos, nullptr, n_dims, mode, 0, freq_base, freq_scale,
                                    0.0f, attn_factor, 32.0f, 1.0f);
    ggml_cgraph* rg = ggml_new_graph(rc);
    ggml_build_forward_expand(rg, ry);
    const bool ref_ok = ggml_graph_compute_with_ctx(rc, rg, 1) == GGML_STATUS_SUCCESS;
    double num = 0.0, den = 0.0, max_abs = 0.0;
    bool finite = ref_ok, identical = ref_ok;
    if (ref_ok) {
        const auto* ref = static_cast<const float*>(ry->data);
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i]))
                finite = false;
            const double e = static_cast<double>(got[i]) - ref[i];
            num += e * e;
            den += static_cast<double>(ref[i]) * ref[i];
            max_abs = std::max(max_abs, std::fabs(e));
            identical = identical && std::memcmp(&got[i], &ref[i], sizeof(float)) == 0;
        }
    }
    ggml_free(rc);
    const double nmse = den > 0.0 ? num / den : num;
    row.rel_err = nmse; // NMSE for the rope rows
    row.ok = ref_ok && finite && nmse <= 1e-7;
    char note[96];
    std::snprintf(note, sizeof(note), "nmse=%.3g max_abs=%.3g bit_identical=%d", nmse, max_abs,
                  identical ? 1 : 0);
    row.error = !ref_ok ? "cpu reference failed" : !finite ? "non-finite rope output" : note;
    cleanup();
    return row;
}

} // namespace

D3d12SelftestRow run_d3d12_cache_graphs(ggml_backend_t backend) {
    D3d12SelftestRow row;
    row.type = "cache_add_q4_0";
    row.n = row.ncols = 1;
    row.k = kD3d12CacheTestWidth;
    Gpu& g = gpu();
    const auto counts = [&]() {
        std::lock_guard<std::mutex> lock(g.mu);
        return std::make_pair(g.phase.submissions, g.phase.dispatches);
    };
    for (const auto& scenario : kD3d12CacheGraphs) {
        const auto start = counts();
        D3d12CacheReadback readback;
        row.error = d3d12_check_cache_graph(backend, &kWeightsBuft, &kHostBuft, scenario, readback);
        row.d3d12_ran = readback.dispatched;
        const auto finish = counts();
        const auto submissions = finish.first - start.first,
                   dispatches = finish.second - start.second;
        const std::string layout = "offset=" + std::to_string(scenario.offset) +
                                   " pitch=" + std::to_string(scenario.pitch) +
                                   " same_owner=" + std::to_string(scenario.same_owner);
        log_output("[xllama] d3d12be: activation cache " + layout +
                   " before=" + std::to_string(readback.before) +
                   " after=" + std::to_string(readback.after_write) +
                   " replay=" + std::to_string(readback.after_host_edit) +
                   " submissions=" + std::to_string(submissions) +
                   " dispatches=" + std::to_string(dispatches) + "\n");
        // One graph ends at each host read. The projection after an overlapping
        // producer also needs to wait before the CPU uses its activation.
        if (row.error.empty() &&
            (submissions != (d3d12_cache_case_flush_expected(scenario) ? 3u : 2u) ||
             dispatches != 4))
            row.error = "incorrect graph submission or dispatch count";
        if (!row.error.empty()) {
            row.error += " " + layout;
            return row;
        }
    }
    row.ok = true;
    return row;
}

void run_d3d12_selftest(std::vector<D3d12SelftestRow>* out) {
    if (!out)
        return;
    auto* backend = ggml_d3d12_register() ? dev_init_backend(&kDevice, nullptr) : nullptr;
    if (!backend) {
        D3d12SelftestRow r;
        r.type = "-";
        r.error = gpu().error.empty() ? "d3d12 backend unavailable" : gpu().error;
        out->push_back(std::move(r));
        return;
    }
    if (gpu().bias_add)
        out->push_back(run_bias_add_case(backend));
    // The first ROPE of the process, before any matmul has allocated the staging
    // buffer: its cos/sin table is the first thing staged there.
    if (gpu().rope) {
        log_cold_scratch("rope");
        out->push_back(run_rope_case(backend, kD3d12RopeModeNeox, false, 128, 16, 1, 128));
    }
    for (const auto& sc : kSelftestCases) {
        if (!d3d12_optional_mmv_ready(sc.type, gpu().optional_mmv))
            continue;
        out->push_back(run_case(backend, sc));
    }
    if (gpu().prefill_columns == 4) {
        // #778: row and column tails of the four-column kernels, each
        // quantizer, both thread widths (K 4096 and 4352 take 128 threads).
        // Same case names as the table above (lower-case "q4_k", not
        // ggml_type_name's "q4_K"): the verifier keys every row by that name.
        const std::pair<ggml_type, const char*> tail_types[] = {
            {GGML_TYPE_Q4_0, "q4_0"}, {GGML_TYPE_Q4_K, "q4_k"}, {GGML_TYPE_Q6_K, "q6_k"}};
        for (const auto& [type, name] : tail_types)
            for (const int k : {256, 4096, 4352})
                for (const int cols : {2, 3, 5, 9}) {
                    const SelftestCase tail{type, name, 5, k, cols};
                    out->push_back(run_case(backend, tail));
                }
    }
    out->push_back(run_get_rows_case(backend, 151936, 2048)); // Coder-3B tied token_embd
    out->push_back(run_get_rows_case(backend, 65536, 1024));  // LFM2.5-350M
    // ROPE (d3d12-rope.txt): head_dim 128, q (16 heads) and GQA k (2), decode and
    // a 512-token ubatch; NEOX (Qwen2.5) and NORMAL; in-place and staged input.
    for (const int mode : {kD3d12RopeModeNeox, kD3d12RopeModeNormal}) {
        if (!gpu().rope)
            break;
        if (mode != kD3d12RopeModeNeox) // the NEOX decode q row ran first, above
            out->push_back(run_rope_case(backend, mode, false, 128, 16, 1, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 2, 1, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 2, 512, 128));
        out->push_back(run_rope_case(backend, mode, true, 128, 16, 7, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 4, 3, 64)); // n_dims < head_dim
    }
    if (gpu().bias_add) {
        log_output("[xllama] d3d12be: activation cache graph cases\n");
        out->push_back(run_d3d12_cache_graphs(backend));
    }
    ggml_backend_free(backend);
}

D3d12InitThrough ggml_d3d12_init_through(D3d12InitStage last) {
    D3d12InitThrough r;
    const std::size_t want = static_cast<std::size_t>(last) + 1;
    const std::size_t init_want = std::min(want, kD3d12InitGpuStageCount);
    {
        std::lock_guard<std::mutex> lock(supplied_device_mu);
        if (ready_gpu.load(std::memory_order_acquire)) {
            r.error = "the backend was already initialised in this process";
            return r;
        }
        init_stage_limit = init_want;
    }
    Gpu& g = gpu();
    r.device = g.device;
    r.stages = g.init_stages;
    if (r.stages < init_want) {
        r.error = g.error.empty() ? "init_gpu stopped without an error" : g.error;
        return r;
    }
    if (want == init_want)
        return r;
    // After init_gpu, the selftest's calls in its order: a registered backend
    // handle, then its matmul cases. Each handle is freed as the selftest frees
    // its own; a handle holds no D3D12 object.
    ggml_backend_t backend = ggml_d3d12_register() ? dev_init_backend(&kDevice, nullptr) : nullptr;
    if (!backend) {
        r.error =
            "ggml_d3d12_register: " + (g.error.empty() ? std::string("backend disabled") : g.error);
        return r;
    }
    r.stages = static_cast<std::size_t>(D3d12InitStage::backend) + 1;
    std::vector<D3d12SelftestRow> rows;
    if (last == D3d12InitStage::first_dispatch)
        rows.push_back(run_case(backend, kSelftestCases[0]));
    ggml_backend_free(backend);
    if (last == D3d12InitStage::selftest)
        run_d3d12_selftest(&rows);
    if (last == D3d12InitStage::backend)
        return r;
    // The stage is the work done, not its numerical verdict: it is reached when
    // every case ran its kernels.
    if (rows.empty()) {
        r.error = "no selftest case ran";
        return r;
    }
    for (const auto& row : rows)
        if (!row.d3d12_ran) {
            r.error = row.type + ": " + (row.error.empty() ? "did not run" : row.error);
            return r;
        }
    r.stages = want;
    return r;
}

} // namespace xllama

    #endif // _WIN32

#endif // XLLAMA_USE_LLAMA
