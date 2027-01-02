// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The d3d12 ggml backend: init_gpu and its stages, the Gpu singleton, the supplied device.
// Built only with the llama.cpp backend (it links ggml) and only on Windows;
// elsewhere, and in the ORT-only UWP variant, this file compiles to nothing.
#ifdef XLLAMA_USE_LLAMA

    #if defined(_WIN32)

        #include "ggml_d3d12_add_bias_f32_dxil.h"
        #include "ggml_d3d12_broadcast_mul_f32_dxil.h"
        #include "ggml_d3d12_flash_decode_dxil.h"
        #include "ggml_d3d12_get_rows_q6_k_dxil.h"
        #include "ggml_d3d12_gpu.h"
        #include "ggml_d3d12_internal.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t64_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c8_t64_dxil.h"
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
        #include "ggml_d3d12_mmv_q8_0_t128_dxil.h"
        #include "ggml_d3d12_mmv_q8_0_t64_dxil.h"
        #include "ggml_d3d12_quantize_q8_0_dxil.h"
        #include "ggml_d3d12_quantize_q8_k_dxil.h"
        #include "ggml_d3d12_rms_norm_f32_dxil.h"
        #include "ggml_d3d12_rms_norm_mul_f32_dxil.h"
        #include "ggml_d3d12_rope_f32_dxil.h"
        #include "ggml_d3d12_swiglu_f32_dxil.h"

        #include <algorithm>
        #include <atomic>
        #include <mutex>
        #include <new>
        #include <optional>
        #include <string>
        #include <utility>
        #include <vector>

namespace xllama {

namespace d3d12_detail {

std::atomic<Gpu*> ready_gpu{nullptr};

} // namespace d3d12_detail

namespace {

// A device, and optionally a queue, supplied through ggml_d3d12_set_device
// before the first use. Read once, by init_gpu.
std::mutex supplied_device_mu;
D3d12BackendDevice supplied_device;
// How many of init_gpu's stages to run (kD3d12InitStages order): all of them
// unless ggml_d3d12_init_through asks for fewer. Guarded by
// supplied_device_mu and read once by init_gpu, like supplied_device.
std::size_t init_stage_limit = kD3d12InitGpuStageCount;
// Options supplied through ggml_d3d12_set_options before the first use. Without
// them init_gpu reads the knob files. Guarded and read like supplied_device.
std::optional<D3d12BackendOptions> supplied_options;

// Records that init_gpu completed `stage` and says whether it stops there:
// only when ggml_d3d12_init_through lowered the limit, never on the normal
// path, and never after the last stage, which completes the init.
bool stop_after(Gpu& g, D3d12InitStage stage) {
    g.init.stages = static_cast<std::size_t>(stage) + 1;
    if (g.init.stages < g.init.stage_limit || g.init.stages == kD3d12InitGpuStageCount)
        return false;
    g.init.error = std::string("init stopped after ") + kD3d12InitStages[g.init.stages - 1] +
                   " (init queue probe)";
    return true;
}

bool init_gpu(Gpu& g) {
    std::string& err = g.init.error;
    std::optional<D3d12BackendOptions> supplied;
    {
        std::lock_guard<std::mutex> lock(supplied_device_mu);
        g.device = supplied_device.device;
        g.queue = supplied_device.queue;
        supplied_device = {};
        g.init.stage_limit = init_stage_limit;
        supplied = supplied_options;
    }
    // The one place the backend learns its opt-ins: the caller's options, or
    // the knob files in LocalState. Each stage below uses the field it needs.
    const D3d12BackendOptions options = supplied ? *supplied : read_d3d12_backend_options();
    if (!g.device) {
        g.queue.Reset(); // a queue belongs to the device it came with
        g.device = d3d12c::create_device(&err);
    }
    if (!g.device)
        return false;
    g.init.luid = g.device->GetAdapterLuid();
    g.init.shader_model = d3d12c::query_shader_model(g.device.Get());
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch = {};
    const HRESULT arch_hr =
        g.device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch));
    if (FAILED(arch_hr)) {
        err = d3d12c::hr_message("CheckFeatureSupport(ARCHITECTURE1)", arch_hr);
        return false;
    }
    g.init.architecture = arch;
    if (!arch.CacheCoherentUMA) {
        // D3D12_Host relies on a CPU-cached GPU-visible heap (D1: cc_uma=1 on Series S).
        err = "adapter is not cache-coherent UMA";
        return false;
    }
    // Every kernel is cs_6_4 (dot4add_i8packed): decline before any PSO work.
    err = d3d12_shader_model_decline_reason(g.init.shader_model);
    if (!err.empty())
        return false;
    if (stop_after(g, D3d12InitStage::device))
        return false;
    const bool creates_queue = !g.queue;
    HRESULT queue_hr = S_OK;
    const bool queue_ready = g.init_queue(&err, &queue_hr);
    if (creates_queue)
        g.init.direct_queue_create_hr = queue_hr;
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
    g.options.rope = options.rope;
    bool swiglu = options.segment && options.gpu_quant && options.swiglu;
    bool flash_decode = options.flash_decode;
    const bool extended = g.options.rope || swiglu;
    g.pipelines.root =
        d3d12c::create_backend_root_sig(g.device.Get(), extended, &err, flash_decode);
    if (!g.pipelines.root && flash_decode) {
        log_output("[xllama] d3d12: Flash Attention root unavailable: " + err + "\n");
        flash_decode = false;
        err.clear();
        g.pipelines.root = d3d12c::create_backend_root_sig(g.device.Get(), extended, &err);
    }
    if (!g.pipelines.root && extended) {
        log_output("[xllama] d3d12: extended activation root unavailable: " + err + "\n");
        g.options.rope = false;
        swiglu = false;
        err.clear();
        g.pipelines.root = d3d12c::create_backend_root_sig(g.device.Get(), false, &err);
    }
    if (!g.pipelines.root)
        return false;
    if (stop_after(g, D3d12InitStage::root))
        return false;
    const void* blobs[kPsoCount][2] = {{kGgmlD3d12MmvQ40T64Dxil, kGgmlD3d12MmvQ40T128Dxil},
                                       {kGgmlD3d12MmvQ4KT64Dxil, kGgmlD3d12MmvQ4KT128Dxil},
                                       {kGgmlD3d12MmvQ6KT64Dxil, kGgmlD3d12MmvQ6KT128Dxil},
                                       {kGgmlD3d12MmvQ5KT64Dxil, kGgmlD3d12MmvQ5KT128Dxil},
                                       {kGgmlD3d12MmvIq4XsT64Dxil, kGgmlD3d12MmvIq4XsT128Dxil},
                                       {kGgmlD3d12MmvIq3XxsT64Dxil, kGgmlD3d12MmvIq3XxsT128Dxil},
                                       {kGgmlD3d12MmvQ80T64Dxil, kGgmlD3d12MmvQ80T128Dxil}};
    const size_t sizes[kPsoCount][2] = {
        {kGgmlD3d12MmvQ40T64DxilSize, kGgmlD3d12MmvQ40T128DxilSize},
        {kGgmlD3d12MmvQ4KT64DxilSize, kGgmlD3d12MmvQ4KT128DxilSize},
        {kGgmlD3d12MmvQ6KT64DxilSize, kGgmlD3d12MmvQ6KT128DxilSize},
        {kGgmlD3d12MmvQ5KT64DxilSize, kGgmlD3d12MmvQ5KT128DxilSize},
        {kGgmlD3d12MmvIq4XsT64DxilSize, kGgmlD3d12MmvIq4XsT128DxilSize},
        {kGgmlD3d12MmvIq3XxsT64DxilSize, kGgmlD3d12MmvIq3XxsT128DxilSize},
        {kGgmlD3d12MmvQ80T64DxilSize, kGgmlD3d12MmvQ80T128DxilSize}};
    const char* pso_names[kPsoCount] = {"q4_0",   "q4_k",    "q6_k", "q5_k",
                                        "iq4_xs", "iq3_xxs", "q8_0"};
    g.pipelines.optional_mmv = 0;
    for (int i = 0; i < kPsoCount; ++i) {
        bool both = true;
        for (int wd = 0; wd < 2; ++wd) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS.pShaderBytecode = blobs[i][wd];
            pd.CS.BytecodeLength = sizes[i][wd];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso[i][wd]));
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
                g.pipelines.optional_mmv |= 1u << (i - kPsoRequiredCount);
            } else {
                g.pipelines.pso[i][0].Reset();
                g.pipelines.pso[i][1].Reset();
            }
        }
    }
    if (stop_after(g, D3d12InitStage::pipelines_mmv))
        return false;
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12GetRowsQ6KDxil;
        pd.CS.BytecodeLength = kGgmlD3d12GetRowsQ6KDxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_get_rows));
        if (FAILED(hr)) {
            err = d3d12c::hr_message("CreateComputePipelineState", hr);
            return false;
        }
    }
    g.options.prefill_columns = options.prefill_columns;
    if (g.options.prefill_columns >= 4) {
        const void* c4_blobs[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40C4T64Dxil, kGgmlD3d12MmvQ40C4T128Dxil},
            {kGgmlD3d12MmvQ4KC4T64Dxil, kGgmlD3d12MmvQ4KC4T128Dxil},
            {kGgmlD3d12MmvQ6KC4T64Dxil, kGgmlD3d12MmvQ6KC4T128Dxil}};
        const size_t c4_sizes[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40C4T64DxilSize, kGgmlD3d12MmvQ40C4T128DxilSize},
            {kGgmlD3d12MmvQ4KC4T64DxilSize, kGgmlD3d12MmvQ4KC4T128DxilSize},
            {kGgmlD3d12MmvQ6KC4T64DxilSize, kGgmlD3d12MmvQ6KC4T128DxilSize}};
        for (int i = 0; i < kPsoRequiredCount && g.options.prefill_columns >= 4; ++i) {
            for (int wd = 0; wd < 2; ++wd) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
                pd.pRootSignature = g.pipelines.root.Get();
                pd.CS.pShaderBytecode = c4_blobs[i][wd];
                pd.CS.BytecodeLength = c4_sizes[i][wd];
                hr = g.device->CreateComputePipelineState(&pd,
                                                          IID_PPV_ARGS(&g.pipelines.pso_c4[i][wd]));
                if (FAILED(hr)) {
                    // The experiment must not take the backend down: keep the
                    // single-column kernels for every column count.
                    log_output("[xllama] d3d12: four-column prefill unavailable: " +
                               d3d12c::hr_message("CreateComputePipelineState(c4)", hr) + "\n");
                    g.options.prefill_columns = 1;
                    break;
                }
            }
        }
        if (g.options.prefill_columns < 4)
            for (auto& row : g.pipelines.pso_c4)
                for (auto& p : row)
                    p.Reset();
    }
    if (g.options.prefill_columns == 8) {
        const void* c8_blobs[2] = {kGgmlD3d12MmvQ40C8T64Dxil, kGgmlD3d12MmvQ40C8T128Dxil};
        const size_t c8_sizes[2] = {kGgmlD3d12MmvQ40C8T64DxilSize, kGgmlD3d12MmvQ40C8T128DxilSize};
        for (int wd = 0; wd < 2; ++wd) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS.pShaderBytecode = c8_blobs[wd];
            pd.CS.BytecodeLength = c8_sizes[wd];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_c8[wd]));
            if (FAILED(hr)) {
                // Keep the four-column kernels, which did create.
                log_output("[xllama] d3d12: eight-column prefill unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState(c8)", hr) + "\n");
                g.options.prefill_columns = 4;
                for (auto& p : g.pipelines.pso_c8)
                    p.Reset();
                break;
            }
        }
    }
    log_output("[xllama] d3d12: prefill_columns=" + std::to_string(g.options.prefill_columns) +
               "\n");
    g.options.bias_add = options.bias_add;
    if (g.options.bias_add) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12AddBiasF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12AddBiasF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_add_bias));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: bias ADD unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.options.bias_add = false;
        }
    }
    log_output(std::string("[xllama] d3d12: bias_add=") + (g.options.bias_add ? "1" : "0") + "\n");
    if (g.options.rope) { // knob read before the root signature, which it shapes
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12RopeF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12RopeF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_rope));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: ROPE unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.options.rope = false;
        }
    }
    log_output(std::string("[xllama] d3d12: rope=") + (g.options.rope ? "1" : "0") + "\n");
    // GPU q8 activation quantize (ADR 0017): both blobs or neither, so a
    // missing pipeline keeps every matmul on the CPU quantize.
    g.options.gpu_quant = options.gpu_quant;
    if (g.options.gpu_quant) {
        const D3D12_SHADER_BYTECODE blobs[2] = {
            {kGgmlD3d12QuantizeQ80Dxil, kGgmlD3d12QuantizeQ80DxilSize},
            {kGgmlD3d12QuantizeQ8KDxil, kGgmlD3d12QuantizeQ8KDxilSize}};
        for (int i = 0; i < 2 && g.options.gpu_quant; ++i) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS = blobs[i];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_quant[i]));
            if (FAILED(hr)) {
                log_output("[xllama] d3d12: GPU quantize unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
                g.options.gpu_quant = false;
            }
        }
        if (!g.options.gpu_quant)
            for (auto& p : g.pipelines.pso_quant)
                p.Reset();
    }
    log_output(std::string("[xllama] d3d12: gpu_quant=") + (g.options.gpu_quant ? "1" : "0") +
               "\n");
    g.options.segment = options.segment;
    if (g.options.segment && options.rms_norm) {
        const auto create = [&](D3D12_SHADER_BYTECODE code, ComPtr<ID3D12PipelineState>& pipeline) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.pipelines.root.Get();
            pd.CS = code;
            return SUCCEEDED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipeline)));
        };
        if (!create({kGgmlD3d12RmsNormF32Dxil, kGgmlD3d12RmsNormF32DxilSize},
                    g.pipelines.pso_rms_norm) ||
            !create({kGgmlD3d12BroadcastMulF32Dxil, kGgmlD3d12BroadcastMulF32DxilSize},
                    g.pipelines.pso_broadcast_mul) ||
            !create({kGgmlD3d12RmsNormMulF32Dxil, kGgmlD3d12RmsNormMulF32DxilSize},
                    g.pipelines.pso_rms_norm_mul)) {
            g.pipelines.pso_rms_norm.Reset();
            g.pipelines.pso_broadcast_mul.Reset();
            g.pipelines.pso_rms_norm_mul.Reset();
            log_output("[xllama] d3d12: RMS_NORM/MUL pipelines unavailable\n");
        }
    }
    if (flash_decode) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS = {kGgmlD3d12FlashDecodeDxil, kGgmlD3d12FlashDecodeDxilSize};
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_flash_decode));
        if (FAILED(hr))
            log_output("[xllama] d3d12: Flash Attention pipeline unavailable\n");
    }
    log_output(std::string("[xllama] d3d12: flash_decode=") +
               (g.pipelines.pso_flash_decode ? "1" : "0") + "\n");
    if (swiglu && g.options.gpu_quant) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.pipelines.root.Get();
        pd.CS = {kGgmlD3d12SwiGluF32Dxil, kGgmlD3d12SwiGluF32DxilSize};
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pipelines.pso_swiglu));
        if (FAILED(hr))
            log_output("[xllama] d3d12: SwiGLU pipeline unavailable\n");
    }
    log_output(std::string("[xllama] d3d12: swiglu=") + (g.pipelines.pso_swiglu ? "1" : "0") +
               "\n");
    log_output(std::string("[xllama] d3d12: segment=") + (g.options.segment ? "1" : "0") + "\n");
    if (stop_after(g, D3d12InitStage::pipelines_other))
        return false;
    if (SUCCEEDED(g.queue->GetTimestampFrequency(&g.timing.ts_freq)) && g.timing.ts_freq > 0) {
        g.timing.ts = d3d12c::create_timestamp_heap(g.device.Get(), 2);
        g.timing.ts_rb = d3d12c::create_timestamp_readback(g.device.Get(), 2, "ts_rb", &err);
        if (!g.timing.ts || !g.timing.ts_rb) {
            g.timing.ts.Reset();
            g.timing.ts_rb.Reset();
            err.clear();
        }
    }
    if (stop_after(g, D3d12InitStage::timestamps))
        return false;
    g.options.dispatch_timing = options.dispatch_timing;
    log_output(std::string("[xllama] d3d12: dispatch_timing=") +
               (g.options.dispatch_timing ? "1" : "0") + "\n");
    g.scratch.staging = d3d12c::create_buffer(g.device.Get(), kStagingBytes, D3D12_HEAP_TYPE_UPLOAD,
                                              D3D12_RESOURCE_FLAG_NONE,
                                              D3D12_RESOURCE_STATE_GENERIC_READ, "staging", &err);
    g.scratch.readback = d3d12c::create_buffer(g.device.Get(), kStagingBytes,
                                               D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                               D3D12_RESOURCE_STATE_COPY_DEST, "readback", &err);
    if (!g.scratch.staging || !g.scratch.readback) {
        Transfer::log_device_removed_once(g);
        return false;
    }
    void* p = nullptr;
    if (FAILED(g.scratch.staging->Map(0, nullptr, &p)))
        return false;
    g.scratch.staging_ptr = static_cast<std::uint8_t*>(p);
    if (FAILED(g.scratch.readback->Map(0, nullptr, &p)))
        return false;
    g.scratch.readback_ptr = static_cast<std::uint8_t*>(p);
    if (stop_after(g, D3d12InitStage::staging))
        return false;
    return true;
}

} // namespace

namespace d3d12_detail {

Gpu& gpu() {
    // Ordinary shutdown releases the backend. A process with an unresolved
    // transfer must leave the queue, command objects and buffers to OS teardown.
    struct Owner {
        alignas(Gpu) unsigned char storage[sizeof(Gpu)];
        Gpu* state = new (storage) Gpu;
        ~Owner() {
            if (!state->lifetime.submission.pending()) {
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
        g.init.ok = init_gpu(g);
        ready_gpu.store(&g, std::memory_order_release);
    });
    return g;
}

} // namespace d3d12_detail

bool ggml_d3d12_set_options(const D3d12BackendOptions& options) {
    std::lock_guard<std::mutex> lock(supplied_device_mu);
    if (ready_gpu.load(std::memory_order_acquire))
        return false;
    supplied_options = options;
    return true;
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
    r.stages = g.init.stages;
    if (r.stages < init_want) {
        r.error = g.init.error.empty() ? "init_gpu stopped without an error" : g.init.error;
        return r;
    }
    if (want == init_want)
        return r;
    // After init_gpu, the selftest's calls in its order: a registered backend
    // handle, then its matmul cases. Each handle is freed as the selftest frees
    // its own; a handle holds no D3D12 object.
    ggml_backend_t backend = ggml_d3d12_register() ? dev_init_backend(&kDevice, nullptr) : nullptr;
    if (!backend) {
        r.error = "ggml_d3d12_register: " +
                  (g.init.error.empty() ? std::string("backend disabled") : g.init.error);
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
