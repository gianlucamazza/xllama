// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The fixture supplies only the device factory. Including the backend lets the
// test put a real queue wait ahead of a public GGML graph without a shipping hook.
#include "ggml_d3d12.cpp"
#include <d3d12sdklayers.h>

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

void run_graph() {
    using clock = std::chrono::steady_clock;
    ComPtr<ID3D12Debug> debug;
    check(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)), "D3D12 debug layer");
    debug->EnableDebugLayer();
    require(xllama::ggml_d3d12_register(), "WARP backend unavailable");
    auto& gpu = xllama::gpu();
    ComPtr<ID3D12InfoQueue> messages;
    check(gpu.device.As(&messages), "ID3D12InfoQueue");
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    Backend backend(ggml_backend_init_by_name("D3D12", nullptr), ggml_backend_free);
    require(backend && gpu.bias_add && gpu.dispatch_timing, "D3D12 graph knobs unavailable");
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
    values.assign(width, 3.0f);
    ggml_backend_tensor_set(x, values.data(), 0, bytes);

    // In place, 3 + 2 gives 5 after one execution and 7 after two.
    require(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS, "healthy ADD");
    ggml_backend_tensor_get(y, values.data(), 0, bytes);
    require(std::all_of(values.begin(), values.end(), [](float v) { return v == 5.0f; }),
            "healthy output");
    values.assign(width, 3.0f);
    ggml_backend_tensor_set(x, values.data(), 0, bytes);
    auto* weight_resource = static_cast<xllama::BufCtx*>(wb->context)->res.Get();
    auto* host_resource = static_cast<xllama::BufCtx*>(hb->context)->res.Get();
    const auto weight_tag = observe(weight_resource), host_tag = observe(host_resource);
    const size_t output_offset = xllama::Transfer::tensor_offset(y);
    const UINT64 target = gpu.submission.target() + 1;
    const auto submits = gpu.phase.submissions;
    Gate gate;
    check(gpu.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate.fence)),
          "gate fence");
    check(gpu.queue->Wait(gate.fence.Get(), 1), "gate queue");
    const auto started = clock::now();
    require(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_FAILED,
            "stalled ADD status");
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - started);
    require(elapsed >= std::chrono::seconds(5) && elapsed < std::chrono::seconds(20),
            "timeout bound");
    require(gpu.disabled && gpu.submission.pending() && gpu.submission.accepted() &&
                gpu.submission.unresolved() && gpu.submission.target() == target &&
                gpu.native().completed() < target,
            "original marker not pending");
    require(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_FAILED &&
                gpu.phase.submissions == submits + 1 && gpu.submission.target() == target,
            "replayed graph");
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
    require(!host_tag.expired() && !weight_tag.expired() && gpu.bound_resources.size() == 2,
            "lost graph allocations after GGML teardown");
    // Take a readback reference only after proving both owners survived teardown.
    ComPtr<ID3D12Resource> final_output;
    bool saw_weight = false;
    for (const auto& entry : gpu.bound_resources) {
        if (entry.resource.Get() == host_resource)
            final_output = entry.resource;
        if (entry.resource.Get() == weight_resource)
            saw_weight = true;
    }
    require(final_output && saw_weight, "wrong retained resources");

    check(gate.fence->Signal(1), "release private queue");
    const auto deadline = clock::now() + std::chrono::seconds(10);
    while (gpu.submission.pending() && clock::now() < deadline) {
        require(!xllama::ggml_d3d12_register(), "faulted backend reopened");
        if (gpu.submission.pending())
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(!gpu.submission.pending() && !gpu.submission.unresolved() &&
                gpu.bound_resources.empty() && gpu.submission.target() == target &&
                gpu.native().completed() == target && gpu.disabled,
            "original marker failed to retire owners");
    check(gpu.device->GetDeviceRemovedReason(), "device removed");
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

namespace xllama::d3d12c {

ComPtr<ID3D12Device> create_graph_test_warp_device(std::string* err) {
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter1> warp;
    ComPtr<ID3D12Device> device;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (SUCCEEDED(hr))
        hr = factory->EnumWarpAdapter(IID_PPV_ARGS(&warp));
    if (SUCCEEDED(hr))
        hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
    if (FAILED(hr))
        *err = hr_message("create graph test WARP device", hr);
    return device;
}

} // namespace xllama::d3d12c

int main() {
    try {
        run_graph();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "WARP graph ownership: %s\n", e.what());
        return 1;
    }
}
