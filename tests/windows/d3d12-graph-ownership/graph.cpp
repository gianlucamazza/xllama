// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The fixture owns the WARP device and the queue it hands to the backend, so it
// can block that queue ahead of a public GGML graph and read the debug layer.
#include "d3d12_compute.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "ggml_d3d12_internal.h"
#include "ggml_transfer.h"
#include "warp_device.h"
#include "xllama/ggml_d3d12.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <d3d12sdklayers.h>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <stdexcept>

namespace {

using Microsoft::WRL::ComPtr;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void check(HRESULT hr, const char* what) {
    if (FAILED(hr))
        throw std::runtime_error(xllama::d3d12c::hr_message(what, hr));
}

// A D3D12 resource owns this tag through SetPrivateDataInterface. Observing the
// tag after GGML teardown holds no COM reference to the resource being tested.
class LifetimeTag final : public IUnknown {
  public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** result) override {
        if (!result)
            return E_POINTER;
        *result = nullptr;
        if (iid != __uuidof(IUnknown))
            return E_NOINTERFACE;
        *result = static_cast<IUnknown*>(this);
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override {
        return ++refs_;
    }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --refs_;
        if (!left)
            delete this;
        return left;
    }
    std::shared_ptr<int> token = std::make_shared<int>(0);

  private:
    std::atomic<ULONG> refs_{1};
};

std::weak_ptr<int> observe(ID3D12Resource* resource) {
    constexpr GUID key{
        0xa6c25f42, 0x3180, 0x476d, {0x81, 0xee, 0x72, 0x51, 0x7c, 0x98, 0xef, 0x87}};
    ComPtr<LifetimeTag> tag;
    tag.Attach(new LifetimeTag);
    auto observer = std::weak_ptr<int>(tag->token);
    check(resource->SetPrivateDataInterface(key, tag.Get()), "SetPrivateDataInterface");
    return observer;
}

void check_debug(ID3D12InfoQueue* messages) {
    for (UINT64 i = 0; i < messages->GetNumStoredMessagesAllowedByRetrievalFilter(); ++i) {
        SIZE_T size = 0;
        check(messages->GetMessage(i, nullptr, &size), "GetMessage size");
        std::vector<std::uint8_t> storage(size);
        auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
        check(messages->GetMessage(i, message, &size), "GetMessage");
        if (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
            message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION)
            throw std::runtime_error(message->pDescription);
    }
}

struct Gate {
    ComPtr<ID3D12Fence> fence;
    ~Gate() {
        if (fence)
            fence->Signal(1); // also releases our private queue if an assertion fails
    }
};

// Force the normalization onto CPU after a GPU bias ADD.
void check_norm_after_add(ggml_backend_t gpu_backend, ggml_tensor* gpu_bias) {
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Scheduler = std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>;
    Backend cpu(ggml_backend_cpu_init(), ggml_backend_free);
    require(cpu != nullptr, "CPU fallback backend");
    const auto run = [&](bool gpu_add) {
        const ggml_init_params params{128 * 1024, nullptr, true};
        Context context(ggml_init(params), ggml_free);
        require(context != nullptr, "split graph context");
        const auto width = gpu_bias->ne[0];
        auto* x = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, width);
        auto* bias = gpu_add ? gpu_bias : ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, width);
        ggml_set_input(x);
        auto* sum = ggml_add(context.get(), x, bias);
        auto* norm = ggml_rms_norm(context.get(), sum, 1e-5f);
        ggml_set_output(norm);
        auto* graph = ggml_new_graph_custom(context.get(), 16, false);
        ggml_build_forward_expand(graph, norm);
        ggml_backend_t backends[] = {gpu_add ? gpu_backend : cpu.get(), cpu.get()};
        Scheduler sched(
            ggml_backend_sched_new(backends, nullptr, gpu_add ? 2 : 1, 16, false, false),
            ggml_backend_sched_free);
        require(sched != nullptr, "split graph scheduler");
        require(!gpu_add || ggml_backend_supports_op(gpu_backend, sum), "bias ADD unsupported");
        ggml_backend_sched_set_tensor_backend(sched.get(), sum, backends[0]);
        ggml_backend_sched_set_tensor_backend(sched.get(), norm, cpu.get());
        require(ggml_backend_sched_alloc_graph(sched.get(), graph), "split graph allocation");
        require(ggml_backend_sched_get_tensor_backend(sched.get(), sum) == backends[0] &&
                    ggml_backend_sched_get_tensor_backend(sched.get(), norm) == cpu.get(),
                "unexpected ADD/norm placement");
        std::vector<float> values(static_cast<std::size_t>(width));
        const auto bytes = values.size() * sizeof(float);
        if (!gpu_add) {
            values.assign(values.size(), 2.0f);
            ggml_backend_tensor_set(bias, values.data(), 0, bytes);
        }
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<float>(i % 7) - 3.0f;
        ggml_backend_tensor_set(x, values.data(), 0, bytes);
        xllama::ggml_d3d12_take_stats(nullptr);
        require(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS,
                "split graph execution");
        ggml_backend_tensor_get(norm, values.data(), 0, bytes);
        xllama::D3d12PhaseStats stats;
        xllama::ggml_d3d12_take_stats(&stats);
        require(stats.dispatches == (gpu_add ? 1u : 0u), "unexpected split graph dispatch count");
        return values;
    };
    require(run(true) == run(false), "CPU norm of GPU bias ADD differs from the CPU graph");
}

void check_norm_mul_splits(ggml_backend_t gpu_backend, ggml_tensor* gpu_weight) {
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Scheduler = std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>;
    Backend cpu(ggml_backend_cpu_init(), ggml_backend_free);
    require(cpu != nullptr, "CPU fallback backend");
    enum class Intermediate { Hidden, Output, CpuConsumer };
    const auto run = [&](bool gpu_norm, bool gpu_mul, Intermediate intermediate,
                         std::uint64_t dispatches, bool cpu_add = false) {
        const ggml_init_params params{128 * 1024, nullptr, true};
        Context context(ggml_init(params), ggml_free);
        require(context != nullptr, "norm graph context");
        const auto width = gpu_weight->ne[0];
        auto* x = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, width);
        auto* weight =
            gpu_mul ? gpu_weight : ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, width);
        ggml_set_input(x);
        auto* bias = cpu_add ? ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, width) : nullptr;
        auto* add = cpu_add ? ggml_add(context.get(), x, bias) : nullptr;
        auto* norm = ggml_rms_norm(context.get(), add ? add : x, 1e-5f);
        auto* scaled = ggml_mul(context.get(), norm, weight);
        ggml_set_output(scaled);
        if (intermediate == Intermediate::Output)
            ggml_set_output(norm);
        auto* graph = ggml_new_graph_custom(context.get(), 16, false);
        ggml_build_forward_expand(graph, scaled);
        ggml_tensor* observer = nullptr;
        if (intermediate == Intermediate::CpuConsumer) {
            observer = ggml_sqr(context.get(), norm);
            ggml_set_output(observer);
            ggml_build_forward_expand(graph, observer);
        }
        ggml_backend_t backends[] = {gpu_backend, cpu.get()};
        Scheduler sched(ggml_backend_sched_new(backends, nullptr, 2, 16, false, false),
                        ggml_backend_sched_free);
        require(sched != nullptr, "norm graph scheduler");
        auto* norm_backend = gpu_norm ? gpu_backend : cpu.get();
        auto* mul_backend = gpu_mul ? gpu_backend : cpu.get();
        require(ggml_backend_supports_op(norm_backend, norm), "RMS_NORM unsupported");
        require(ggml_backend_supports_op(mul_backend, scaled), "broadcast MUL unsupported");
        ggml_backend_sched_set_tensor_backend(sched.get(), norm, norm_backend);
        ggml_backend_sched_set_tensor_backend(sched.get(), scaled, mul_backend);
        if (add)
            ggml_backend_sched_set_tensor_backend(sched.get(), add, cpu.get());
        if (observer)
            ggml_backend_sched_set_tensor_backend(sched.get(), observer, cpu.get());
        require(ggml_backend_sched_alloc_graph(sched.get(), graph), "norm graph allocation");
        require(ggml_backend_sched_get_tensor_backend(sched.get(), norm) == norm_backend &&
                    ggml_backend_sched_get_tensor_backend(sched.get(), scaled) == mul_backend,
                "unexpected RMS_NORM/MUL placement");
        require(!add || ggml_backend_sched_get_tensor_backend(sched.get(), add) == cpu.get(),
                "ADD escaped the forced CPU split");
        std::vector<float> values(static_cast<std::size_t>(width), 2.0f);
        const auto bytes = values.size() * sizeof(float);
        if (!gpu_mul)
            ggml_backend_tensor_set(weight, values.data(), 0, bytes);
        if (bias)
            ggml_backend_tensor_set(bias, values.data(), 0, bytes);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<float>(i % 7) - 3.0f;
        ggml_backend_tensor_set(x, values.data(), 0, bytes);
        xllama::ggml_d3d12_take_stats(nullptr);
        require(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS,
                "norm graph execution");
        ggml_backend_tensor_get(scaled, values.data(), 0, bytes);
        xllama::D3d12PhaseStats stats;
        xllama::ggml_d3d12_take_stats(&stats);
        require(stats.dispatches == dispatches, "unexpected norm graph dispatch count");
        const bool fused = gpu_norm && gpu_mul && intermediate == Intermediate::Hidden;
        require(stats.rms_norm_mul_dispatches == (fused ? 1u : 0u),
                "unexpected fused RMS_NORM/MUL count");
        if (intermediate == Intermediate::Output) {
            std::vector<float> saved(values.size());
            ggml_backend_tensor_get(norm, saved.data(), 0, bytes);
            for (std::size_t i = 0; i < values.size(); ++i)
                require(saved[i] * 2.0f == values[i], "observable RMS_NORM output lost");
        }
        if (observer) {
            std::vector<float> observed(values.size());
            ggml_backend_tensor_get(observer, observed.data(), 0, bytes);
            for (std::size_t i = 0; i < values.size(); ++i) {
                const float normalized = values[i] * 0.5f;
                require(observed[i] == normalized * normalized, "CPU consumer lost norm input");
            }
        }
        return values;
    };
    const auto reference = run(false, false, Intermediate::Hidden, 0);
    const auto compare = [](const std::vector<float>& reference, const std::vector<float>& actual) {
        double error = 0.0, energy = 0.0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const double delta = static_cast<double>(actual[i]) - reference[i];
            error += delta * delta;
            energy += static_cast<double>(reference[i]) * reference[i];
        }
        require(error / energy <= 1e-7, "RMS_NORM/MUL differs from CPU reference");
    };
    compare(reference, run(true, true, Intermediate::Hidden, 1)); // fused pair
    compare(reference,
            run(true, true, Intermediate::Output, 2)); // visible intermediate stays materialized
    compare(reference, run(true, true, Intermediate::CpuConsumer, 2));
    compare(reference, run(false, true, Intermediate::Hidden, 1)); // CPU norm, GPU MUL
    compare(reference, run(true, false, Intermediate::Hidden, 1)); // GPU norm, CPU MUL
    compare(run(false, false, Intermediate::Hidden, 0, true),
            run(true, false, Intermediate::Hidden, 1, true)); // CPU ADD, GPU norm
}

void check_pointwise_quant_submission(ggml_backend_t backend, int columns, ggml_type weight_type,
                                      bool gpu_quant, bool swiglu = false) {
    constexpr int width = 256;
    constexpr int rows = 2;
    const ggml_init_params params{128 * 1024, nullptr, true};
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    Context weights(ggml_init(params), ggml_free), ctx(ggml_init(params), ggml_free);
    require(weights && ctx, "pointwise to quant contexts");
    auto* scale = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    auto* matrix = ggml_new_tensor_2d(weights.get(), weight_type, width, rows);
    auto* input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, columns);
    auto* gate_weights =
        swiglu ? ggml_new_tensor_2d(weights.get(), weight_type, width, width) : nullptr;
    auto* gate = swiglu ? ggml_mul_mat(ctx.get(), gate_weights, input) : nullptr;
    auto* up = swiglu ? ggml_mul_mat(ctx.get(), gate_weights, input) : nullptr;
    auto* norm = swiglu ? nullptr : ggml_rms_norm(ctx.get(), input, 1e-5f);
    auto* scaled =
        swiglu ? ggml_swiglu_split(ctx.get(), gate, up) : ggml_mul(ctx.get(), norm, scale);
    auto* result = ggml_mul_mat(ctx.get(), matrix, scaled);
    auto* second = ggml_mul_mat(ctx.get(), matrix, scaled);
    ggml_set_output(result);
    ggml_set_output(second);
    auto* graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, result);
    ggml_build_forward_expand(graph, second);
    Buffer weights_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), xllama::ggml_d3d12_weights_buft()),
        ggml_backend_buffer_free);
    Buffer graph_buffer(ggml_backend_alloc_ctx_tensors_from_buft(
                            ctx.get(), ggml_backend_get_default_buffer_type(backend)),
                        ggml_backend_buffer_free);
    require(weights_buffer && graph_buffer, "pointwise to quant buffers");
    const std::vector<float> scales(width, 2.0f);
    const std::vector<float> source(width * columns, swiglu ? 1.0f / width : 1.0f);
    const std::vector<float> unpacked(width * rows, 1.0f);
    std::vector<std::uint8_t> packed(ggml_nbytes(matrix));
    require(ggml_quantize_chunk(weight_type, unpacked.data(), packed.data(), 0, rows, width,
                                nullptr) == packed.size(),
            "pack reference projection");
    ggml_backend_tensor_set(scale, scales.data(), 0, scales.size() * sizeof(float));
    if (gate_weights) {
        const std::vector<float> gate_values(width * width, 1.0f);
        std::vector<std::uint8_t> gate_packed(ggml_nbytes(gate_weights));
        require(ggml_quantize_chunk(weight_type, gate_values.data(), gate_packed.data(), 0, width,
                                    width, nullptr) == gate_packed.size(),
                "pack reference gate and up projection");
        ggml_backend_tensor_set(gate_weights, gate_packed.data(), 0, gate_packed.size());
    }
    ggml_backend_tensor_set(input, source.data(), 0, source.size() * sizeof(float));
    ggml_backend_tensor_set(matrix, packed.data(), 0, packed.size());
    require((!norm || ggml_backend_supports_op(backend, norm)) &&
                ggml_backend_supports_op(backend, scaled) &&
                ggml_backend_supports_op(backend, result),
            "pointwise to quant graph unsupported");
    xllama::ggml_d3d12_take_stats(nullptr);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "pointwise to quant graph execution");
    const float expected = swiglu ? width / (1.0f + std::exp(-1.0f)) : 2.0f * width;
    std::vector<float> actual(rows * columns);
    for (auto* output : {result, second}) {
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
        for (float v : actual)
            require(std::abs(v - expected) < 2.0f, "pointwise to quant projection differs");
    }
    xllama::D3d12PhaseStats stats;
    xllama::ggml_d3d12_take_stats(&stats);
    const unsigned upstream = swiglu ? (columns > 1 ? 3u : 2u) : 0u;
    require(stats.rms_norm_mul_dispatches == (swiglu ? 0u : 1u) &&
                stats.swiglu_dispatches == (swiglu ? 1u : 0u) &&
                stats.dispatches == upstream + (gpu_quant ? 4u : 3u),
            "pointwise to quant graph did not share its activation across projections");
    require(stats.submissions == (gpu_quant ? 1u : 2u) &&
                stats.flush_input == (gpu_quant ? 0u : 1u),
            "wrong submission boundary at the pointwise to quant transition");
}

void check_split_swiglu(ggml_backend_t gpu_backend) {
    constexpr int width = 8960, columns = 2;
    const ggml_init_params params{128 * 1024, nullptr, true};
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    Backend cpu(ggml_backend_cpu_init(), ggml_backend_free);
    require(cpu != nullptr, "SwiGLU CPU reference backend");

    std::vector<float> gate(width * columns), up(width * columns);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = static_cast<float>(static_cast<int>(i % 173) - 86) * 0.125f;
        up[i] = static_cast<float>(static_cast<int>(i % 37) - 18) * 0.25f;
    }
    const auto run = [&](ggml_backend_t backend) {
        Context ctx(ggml_init(params), ggml_free);
        require(ctx != nullptr, "SwiGLU context");
        auto* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, columns);
        auto* g = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, columns);
        auto* result = ggml_swiglu_split(ctx.get(), x, g);
        ggml_set_output(result);
        auto* graph = ggml_new_graph_custom(ctx.get(), 16, false);
        ggml_build_forward_expand(graph, result);
        Buffer alloc(ggml_backend_alloc_ctx_tensors_from_buft(
                         ctx.get(), ggml_backend_get_default_buffer_type(backend)),
                     ggml_backend_buffer_free);
        require(alloc != nullptr, "SwiGLU graph buffers");
        require(ggml_backend_supports_op(backend, result), "split SwiGLU placement unavailable");
        ggml_backend_tensor_set(x, gate.data(), 0, gate.size() * sizeof(float));
        ggml_backend_tensor_set(g, up.data(), 0, up.size() * sizeof(float));
        xllama::ggml_d3d12_take_stats(nullptr);
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
                "SwiGLU graph execution");
        std::vector<float> values(gate.size());
        ggml_backend_tensor_get(result, values.data(), 0, values.size() * sizeof(float));
        xllama::D3d12PhaseStats stats;
        xllama::ggml_d3d12_take_stats(&stats);
        require(stats.dispatches == (backend == gpu_backend ? 1u : 0u), "SwiGLU dispatch count");
        return values;
    };
    const auto ref = run(cpu.get());
    const auto actual = run(gpu_backend);
    double error = 0.0, energy = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double delta = static_cast<double>(actual[i]) - ref[i];
        require(std::isfinite(actual[i]) && std::abs(delta) <= 1e-6 + std::abs(ref[i]) * 5e-6,
                "SwiGLU differs from pinned GGML CPU");
        error += delta * delta;
        energy += static_cast<double>(ref[i]) * ref[i];
    }
    require(error / energy <= 1e-7, "SwiGLU NMSE exceeded the reference tolerance");
}

void run_graph(bool dispatch_timing) {
    using clock = std::chrono::steady_clock;
    ComPtr<ID3D12Debug> debug;
    check(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)), "D3D12 debug layer");
    debug->EnableDebugLayer();
    std::string device_error;
    const ComPtr<ID3D12Device> device = xllama_test::create_warp_device(&device_error);
    require(device != nullptr, device_error.c_str());
    D3D12_COMMAND_QUEUE_DESC queue_desc = {};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    // The harness owns the run: it names the opt-ins it tests instead of
    // leaving knob files in the working directory for init to find.
    xllama::D3d12BackendOptions options;
    options.bias_add = true;
    options.segment = true;
    options.rms_norm = true;
    options.gpu_quant = true;
    options.swiglu = true;
    options.dispatch_timing = dispatch_timing;
    require(xllama::ggml_d3d12_set_options(options), "backend already initialised");
    require(!xllama::ggml_d3d12_set_device({nullptr, queue}),
            "a queue without a device was accepted");
    require(xllama::ggml_d3d12_set_device({device, queue}), "backend already initialised");
    require(!xllama::ggml_d3d12_disabled(), "backend reported disabled before any device");
    require(xllama::ggml_d3d12_register(), "WARP backend unavailable");
    require(!xllama::ggml_d3d12_disabled(), "healthy backend reported disabled");
    ComPtr<ID3D12InfoQueue> messages;
    check(device.As(&messages), "ID3D12InfoQueue");
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    Backend backend(ggml_backend_init_by_name("D3D12", nullptr), ggml_backend_free);
    {
        const auto knobs = xllama::ggml_d3d12_snapshot();
        require(backend && knobs.bias_add && knobs.dispatch_timing == dispatch_timing,
                "D3D12 graph knobs unavailable");
        // Once the backend state exists the options are fixed.
        require(!xllama::ggml_d3d12_set_options({}), "options accepted after init");
    }
    check_pointwise_quant_submission(backend.get(), 2, GGML_TYPE_Q4_K, true);
    check_pointwise_quant_submission(backend.get(), 1, GGML_TYPE_Q4_K, true);
    check_pointwise_quant_submission(backend.get(), 1, GGML_TYPE_Q4_0, false);
    check_split_swiglu(backend.get());
    check_pointwise_quant_submission(backend.get(), 2, GGML_TYPE_Q4_K, true, true);
    check_pointwise_quant_submission(backend.get(), 1, GGML_TYPE_Q4_K, true, true);
    const ggml_init_params params{128 * 1024, nullptr, true};
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    Context weights(ggml_init(params), ggml_free), host(ggml_init(params), ggml_free),
        graph(ggml_init(params), ggml_free);
    require(weights && host && graph, "GGML contexts");

    constexpr int width = 128;
    constexpr size_t bytes = width * sizeof(float);
    auto* bias = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    auto* backing = ggml_new_tensor_1d(host.get(), GGML_TYPE_F32, width * 2);
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    Buffer wb(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), xllama::ggml_d3d12_weights_buft()),
        ggml_backend_buffer_free);
    Buffer hb(ggml_backend_alloc_ctx_tensors_from_buft(
                  host.get(), ggml_backend_get_default_buffer_type(backend.get())),
              ggml_backend_buffer_free);
    require(wb && hb, "GGML buffers");
    auto* x = ggml_view_1d(graph.get(), backing, width, bytes);
    require(ggml_backend_view_init(x) == GGML_STATUS_SUCCESS, "GGML input view");
    auto* y = ggml_add_inplace(graph.get(), x, bias);
    require(ggml_backend_view_init(y) == GGML_STATUS_SUCCESS, "GGML output view");
    require(ggml_backend_supports_op(backend.get(), y), "ADD unsupported on WARP");
    auto* gf = ggml_new_graph_custom(graph.get(), 16, false);
    ggml_build_forward_expand(gf, y);
    std::vector<float> values(width, 2.0f);
    ggml_backend_tensor_set(bias, values.data(), 0, bytes);
    check_norm_after_add(backend.get(), bias);
    check_norm_mul_splits(backend.get(), bias);
    values.assign(width, 3.0f);
    ggml_backend_tensor_set(x, values.data(), 0, bytes);

    // In place, 3 + 2 gives 5 after one execution and 7 after two.
    require(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS, "healthy ADD");
    ggml_backend_tensor_get(y, values.data(), 0, bytes);
    require(std::all_of(values.begin(), values.end(), [](float v) { return v == 5.0f; }),
            "healthy output");
    values.assign(width, 3.0f);
    ggml_backend_tensor_set(x, values.data(), 0, bytes);
    auto* weight_resource = xllama::ggml_d3d12_buffer_resource(wb.get());
    auto* host_resource = xllama::ggml_d3d12_buffer_resource(hb.get());
    const auto weight_tag = observe(weight_resource), host_tag = observe(host_resource);
    const size_t output_offset = static_cast<size_t>(
        static_cast<const std::uint8_t*>(y->data) -
        static_cast<const std::uint8_t*>(ggml_backend_buffer_get_base(hb.get())));
    const auto before = xllama::ggml_d3d12_snapshot();
    const UINT64 target = before.target + 1;
    const auto submits = before.submissions;
    Gate gate;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate.fence)), "gate fence");
    check(queue->Wait(gate.fence.Get(), 1), "gate queue");
    const auto started = clock::now();
    require(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_FAILED,
            "stalled ADD status");
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - started);
    require(elapsed >= std::chrono::seconds(5) && elapsed < std::chrono::seconds(20),
            "timeout bound");
    require(xllama::ggml_d3d12_disabled(), "stalled backend not reported disabled");
    const auto stalled = xllama::ggml_d3d12_snapshot();
    require(stalled.disabled && stalled.pending && stalled.accepted && stalled.unresolved &&
                stalled.target == target && stalled.completed < target,
            "original marker not pending");
    require(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_FAILED,
            "disabled backend ran a graph");
    const auto replayed = xllama::ggml_d3d12_snapshot();
    require(replayed.submissions == submits + 1 && replayed.target == target, "replayed graph");
    values.assign(width, 55.0f);
    xllama::GgmlTransferCheck read;
    ggml_backend_tensor_get(y, values.data(), 0, bytes);
    require(read.failed() &&
                std::all_of(values.begin(), values.end(), [](float v) { return v == 55.0f; }),
            "pending readback escaped");

    graph.reset();
    hb.reset();
    wb.reset();
    host.reset();
    weights.reset();
    backend.reset();
    require(!host_tag.expired() && !weight_tag.expired() &&
                xllama::ggml_d3d12_snapshot().pinned == 2,
            "lost graph allocations after GGML teardown");
    // Take a readback reference only after proving both owners survived teardown.
    ComPtr<ID3D12Resource> final_output;
    bool saw_weight = false;
    for (const auto& resource : xllama::ggml_d3d12_pinned()) {
        if (resource.Get() == host_resource)
            final_output = resource;
        if (resource.Get() == weight_resource)
            saw_weight = true;
    }
    require(final_output && saw_weight, "wrong retained resources");

    check(gate.fence->Signal(1), "release private queue");
    const auto deadline = clock::now() + std::chrono::seconds(10);
    while (xllama::ggml_d3d12_snapshot().pending && clock::now() < deadline) {
        require(!xllama::ggml_d3d12_register(), "faulted backend reopened");
        if (xllama::ggml_d3d12_snapshot().pending)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto retired = xllama::ggml_d3d12_snapshot();
    require(!retired.pending && !retired.unresolved && retired.pinned == 0 &&
                retired.target == target && retired.completed == target && retired.disabled,
            "original marker failed to retire owners");
    check(device->GetDeviceRemovedReason(), "device removed");
    const D3D12_RANGE range{output_offset, output_offset + bytes}, none{0, 0};
    void* data = nullptr;
    check(final_output->Map(0, &range, &data), "Map retired output");
    std::memcpy(values.data(), static_cast<const std::uint8_t*>(data) + output_offset, bytes);
    final_output->Unmap(0, &none);
    require(std::all_of(values.begin(), values.end(), [](float v) { return v == 5.0f; }),
            "late ADD output");
    final_output.Reset();
    check_debug(messages.Get());
    std::printf("warp graph control=5 timeout_ms=%lld accepted_pending=1 submitted_graphs=1 "
                "owners_after_ggml_teardown=2 owners_after_retirement=0 late_output=5 "
                "words=%d gpu_disabled=1 debug_errors=0\n",
                static_cast<long long>(elapsed.count()), width);
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 1 || (argc == 2 && std::strcmp(argv[1], "--no-dispatch-timing") == 0),
                "unknown graph ownership test option");
        run_graph(argc == 1);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "WARP graph ownership: %s\n", e.what());
        return 1;
    }
}
