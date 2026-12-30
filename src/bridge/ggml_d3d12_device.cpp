// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The d3d12 ggml backend: the device, the registry and the public entry points.
// Built only with the llama.cpp backend (it links ggml) and only on Windows;
// elsewhere, and in the ORT-only UWP variant, this file compiles to nothing.
#ifdef XLLAMA_USE_LLAMA

    #if defined(_WIN32)

        #include "ggml_d3d12_gpu.h"
        #ifdef XLLAMA_READER_PROBE
            #include "xllama/d3d12_experts.h"
        #endif
        #include "ggml_d3d12_internal.h"

        #include <cstdio>
        #include <cstring>
        #include <mutex>
        #include <vector>

        #include <dxgi1_4.h>

namespace xllama {
        #ifdef XLLAMA_READER_PROBE
bool d3d12_detail::resident_experts_supported(const ggml_tensor* y) {
    if (!expert_layout(y, 1))
        return false;
    const auto* w = y->src[0];
    const auto* x = y->src[1];
    const auto* ids = y->src[2];
    return w->buffer && w->buffer->buft == &kWeightsBuft && w->view_offs % 4 == 0 &&
           (!x->buffer || ggml_backend_buffer_is_host(x->buffer)) &&
           x->view_offs % alignof(float) == 0 &&
           (!ids->buffer || ggml_backend_buffer_is_host(ids->buffer)) &&
           (!y->buffer || y->buffer->buft == &kHostBuft) && !y->view_src;
}
        #endif

namespace {

// --- Device ---

const char* dev_name(ggml_backend_dev_t) {
    return "D3D12";
}
const char* dev_description(ggml_backend_dev_t) {
    return "xllama D3D12 compute (Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS/Q8_0 matmul, Q6_K get_rows, "
           "F32 "
           "bias add and ROPE)";
}
void dev_memory(ggml_backend_dev_t, size_t* free, size_t* total) {
    *free = *total = 0;
    Gpu& g = gpu();
    std::uint64_t budget = 0, usage = 0;
    if (!g.init.ok || !d3d12c::query_local_video_memory(d3d12c::adapter_by_luid(g.init.luid).Get(),
                                                        &budget, &usage))
        return;
    *total = static_cast<size_t>(budget);
    *free = budget > usage ? static_cast<size_t>(budget - usage) : 0;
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

} // namespace

namespace d3d12_detail {

ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char*) {
    Gpu& g = gpu();
    if (!g.init.ok || g.lifetime.disabled)
        return nullptr;
    return new ggml_backend{backend_guid(), kBackendIface, dev, nullptr};
}

} // namespace d3d12_detail

namespace {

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
        #ifdef XLLAMA_READER_PROBE
    case GGML_OP_MUL_MAT_ID:
        return resident_experts_supported(op);
        #endif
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
        const bool ok = d3d12_mm_supported(d, gpu().pipelines.optional_mmv);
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
        if (!gpu().options.rope)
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
    case GGML_OP_RMS_NORM:
    case GGML_OP_MUL:
        return gpu().pipelines.pso_rms_norm &&
               d3d12_segment_elementwise_supported(op, &kWeightsBuft, &kHostBuft);
    case GGML_OP_FLASH_ATTN_EXT:
        return gpu().pipelines.pso_flash_decode && d3d12_flash_decode_supported(op, &kHostBuft);
    case GGML_OP_GLU:
        return gpu().pipelines.pso_swiglu && d3d12_swiglu_supported(op, &kHostBuft);
    case GGML_OP_ADD:
        return gpu().options.bias_add && d3d12_add_supported(op, &kWeightsBuft, &kHostBuft);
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

ggml_backend_dev_t device_ptr();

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

} // namespace

namespace d3d12_detail {

ggml_backend_device kDevice = {
    /* .iface   = */ kDeviceIface,
    /* .reg     = */ &kReg,
    /* .context = */ nullptr,
};

} // namespace d3d12_detail

namespace {

ggml_backend_dev_t device_ptr() {
    return &kDevice;
}

} // namespace

bool ggml_d3d12_disabled() {
    const Gpu* g = ready_gpu.load(std::memory_order_acquire);
    return g && g->lifetime.disabled;
}

bool ggml_d3d12_flash_decode_ready() {
    const Gpu* g = ready_gpu.load(std::memory_order_acquire);
    return g && !g->lifetime.disabled && g->pipelines.pso_flash_decode;
}

D3d12BackendSnapshot ggml_d3d12_snapshot() {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.stats.mu);
    D3d12BackendSnapshot s;
    s.disabled = g.lifetime.disabled;
    s.pending = g.lifetime.submission.pending();
    s.accepted = g.lifetime.submission.accepted();
    s.unresolved = g.lifetime.submission.unresolved();
    s.bias_add = g.options.bias_add;
    s.segment = g.options.segment;
    s.dispatch_timing = g.options.dispatch_timing;
    s.target = g.lifetime.submission.target();
    s.completed = g.init.ok ? g.native().completed() : 0;
    s.submissions = g.stats.phase.submissions;
    s.pinned = g.lifetime.bound_resources.size();
    for (const auto& entry : g.lifetime.bound_resources)
        s.pinned_bytes += entry.resource->GetDesc().Width;
    return s;
}

std::vector<ComPtr<ID3D12Resource>> ggml_d3d12_pinned() {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.stats.mu);
    std::vector<ComPtr<ID3D12Resource>> pinned;
    for (const auto& entry : g.lifetime.bound_resources)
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
        if (!g.init.ok) {
            log_output(("[xllama] d3d12: backend unavailable: " + g.init.error + "\n").c_str());
            return;
        }
        kHostBuft.device = &kDevice;
        kWeightsBuft.device = &kDevice;
        ggml_backend_register(&kReg);
        registered = true;
    });
    if (registered && gpu().lifetime.disabled) {
        poll_ggml_submission_retirement();
        return false;
    }
    return registered;
}

ggml_backend_buffer_type_t ggml_d3d12_weights_buft() {
    return ggml_d3d12_register() ? &kWeightsBuft : nullptr;
}

} // namespace xllama

    #endif // _WIN32

#endif // XLLAMA_USE_LLAMA
