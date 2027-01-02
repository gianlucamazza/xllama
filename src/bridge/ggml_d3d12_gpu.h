// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// What the d3d12 backend's Windows files share: the process-wide Gpu state,
// the D3d12Transfer instantiation, and the helpers and objects more than one of
// ggml_d3d12_{init,buffers,graph,device,selftest}.cpp uses. Internal to them.
#pragma once

#if defined(_WIN32) && defined(XLLAMA_USE_LLAMA)

    #include "d3d12_compute.h"
    #include "ggml-backend-impl.h"
    #include "ggml_d3d12_transfer.h"
    #include "xllama/d3d12_queue_probe.h"
    #include "xllama/ggml_d3d12.h"
    #include "xllama/platform.h"

    #include <atomic>
    #include <cstddef>
    #include <cstdint>
    #include <mutex>
    #include <optional>
    #include <string>
    #include <vector>

namespace xllama {

// A named namespace, so each object below has one definition in the program.
// The using-directive gives these names the lookup they had in the one file's
// anonymous namespace.
namespace d3d12_detail {}
using namespace d3d12_detail;

namespace d3d12_detail {

using d3d12c::ComPtr;

enum Pso {
    kPsoQ40 = 0,
    kPsoQ4K = 1,
    kPsoQ6K = 2,
    kPsoRequiredCount = 3, // Q4_0 / Q4_K / Q6_K: a failed PSO takes the backend down
    kPsoQ5K = 3,
    kPsoIq4Xs = 4,
    kPsoIq3Xxs = 5,
    kPsoQ80 = 6,
    kPsoCount = 7
};

inline int pso_for(ggml_type t) {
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
    case GGML_TYPE_Q8_0:
        return kPsoQ80;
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
// device, queue, allocator, list and fence are the CommandContext; the rest is
// grouped by what it is for, so a function's reach shows in what it names.
struct Gpu : d3d12c::CommandContext {
    // What init_gpu learned about the device, and how far it got.
    struct Init {
        std::optional<D3D12_FEATURE_DATA_ARCHITECTURE1> architecture;
        D3d12ShaderModelResult shader_model; // the one SHADER_MODEL query (#796)
        std::optional<HRESULT> direct_queue_create_hr;
        LUID luid = {};
        bool ok = false;
        std::string error;
        // init_gpu's stages completed, and how many it may run: all of them
        // unless the init queue probe asked for fewer (ggml_d3d12_init_through).
        std::size_t stages = 0;
        std::size_t stage_limit = kD3d12InitGpuStageCount;
    } init;

    // The opt-ins this process runs with (ggml_d3d12.h): the caller's, or the
    // knob files'. bias_add makes supports_op accept the bias ADD, so llama.cpp
    // places biases in D3D12_Weights and keeps them in the projection's split.
    D3d12BackendOptions options;

    // The root signature and one pipeline state per kernel.
    struct Pipelines {
        ComPtr<ID3D12RootSignature> root;
        ComPtr<ID3D12PipelineState> pso[kPsoCount][2]; // [type][0 = 64 threads, 1 = 128]
        unsigned optional_mmv = 0;                     // kD3d12OptionalMmv* bits that created
        // #778 opt-in four-column prefill: Q4_0 / Q4_K / Q6_K only, indexed
        // like pso. Not created unless options.prefill_columns is 4 or 8.
        ComPtr<ID3D12PipelineState> pso_c4[kPsoRequiredCount][2];
        // The eight-column Q4_0 kernel, only with options.prefill_columns 8.
        ComPtr<ID3D12PipelineState> pso_c8[2];
        ComPtr<ID3D12PipelineState> pso_get_rows; // Q6_K
        ComPtr<ID3D12PipelineState> pso_add_bias; // F32 bias ADD
        ComPtr<ID3D12PipelineState> pso_rms_norm;
        ComPtr<ID3D12PipelineState> pso_broadcast_mul;
        ComPtr<ID3D12PipelineState> pso_rms_norm_mul;
        ComPtr<ID3D12PipelineState> pso_swiglu;
        ComPtr<ID3D12PipelineState> pso_flash_decode;
        ComPtr<ID3D12PipelineState> pso_rope;     // F32 ROPE
        ComPtr<ID3D12PipelineState> pso_quant[2]; // [0] q8_0, [1] q8_K (ADR 0017)
    } pipelines;

    // GPU timestamps: one pair around each submission, and with
    // options.dispatch_timing (#421) one before the first dispatch and one
    // after each, grown on demand.
    struct Timing {
        ComPtr<ID3D12QueryHeap> ts;
        ComPtr<ID3D12Resource> ts_rb;
        UINT64 ts_freq = 0;
        ComPtr<ID3D12QueryHeap> dts;
        ComPtr<ID3D12Resource> dts_rb;
        UINT dts_cap = 0;
    } timing;

    // Buffers the backend owns and reuses across submissions.
    struct Scratch {
        ComPtr<ID3D12Resource> staging;  // weight upload ring (kStagingBytes)
        ComPtr<ID3D12Resource> readback; // get_tensor on weights (kStagingBytes)
        std::uint8_t* staging_ptr = nullptr;
        std::uint8_t* readback_ptr = nullptr;
        // q8 activations for the next submission (CPU-written, GPU-read; grows
        // on demand to the largest single input, ~6 MiB for a 512-token ubatch).
        ComPtr<ID3D12Resource> xq;
        std::uint8_t* xq_ptr = nullptr;
        std::size_t xq_bytes = 0;
    } scratch;

    // One list at a time. The singleton owns the command objects, pipelines,
    // scratch and timestamp buffers. Pin the additional tensor allocations
    // named by root GPU addresses and weight copies before executing the list.
    // `submission` says whether the last list is complete, removed or still
    // outstanding; bound_resources is released only when it is settled.
    struct Lifetime {
        d3d12c::Submission submission;
        std::vector<BoundResource> bound_resources;
        std::atomic<bool> disabled{false};
        std::atomic<bool> removed_reason_logged{false}; // see log_device_removed_once
    } lifetime;

    struct Stats {
        double last_gpu_ms = 0.0;
        // Per-backend-lifetime counters, logged when the backend is freed.
        std::uint64_t n_calls = 0;
        std::uint64_t n_dispatches = 0; // MUL_MAT + GET_ROWS + ADD
        std::uint64_t n_c4_dispatches = 0, n_c8_dispatches = 0;
        std::uint64_t n_quant_dispatches = 0; // GPU q8 activation quantize
        double wall_ms = 0.0;
        double gpu_ms = 0.0;
        // #421: activity since the last ggml_d3d12_take_stats(), guarded by mu.
        D3d12PhaseStats phase;
        std::mutex mu;
    } stats;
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
extern std::atomic<Gpu*> ready_gpu;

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

// ggml_d3d12_buffers.cpp
extern ggml_backend_buffer_type kHostBuft;
extern ggml_backend_buffer_type kWeightsBuft;

    #ifdef XLLAMA_READER_PROBE
bool resident_experts_supported(const ggml_tensor* y);
    #endif
bool is_ours(ggml_backend_buffer_type_t buft);

// ggml_d3d12_graph.cpp
ggml_guid_t backend_guid();
extern const ggml_backend_i kBackendIface;

// ggml_d3d12_device.cpp
ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char*);
extern ggml_backend_device kDevice;

// ggml_d3d12_selftest.cpp
struct SelftestCase {
    ggml_type type;
    const char* name;
    int n, k, ncols;
};

extern const SelftestCase kSelftestCases[];
struct SelftestGetRowsCase {
    int n, k;
};
// CSV row: type rope_neox / rope_norm (+ _staged), n = head_dim, k = heads,
// ncols = tokens.
struct SelftestRopeCase {
    int mode; // kD3d12RopeModeNeox or kD3d12RopeModeNormal
    bool staged;
    int head_dim, heads, tokens, n_dims;
};
// CSV row: type = name, n, k, ncols. `name` must be the activation type the
// weight quantizes against (run_quant_case checks it).
struct SelftestQuantCase {
    ggml_type weight;
    bool staged;
    const char* name;
    int n, k, ncols;
};
D3d12SelftestRow run_case(ggml_backend_t backend, const SelftestCase& sc);

} // namespace d3d12_detail

} // namespace xllama

#endif // _WIN32 && XLLAMA_USE_LLAMA
