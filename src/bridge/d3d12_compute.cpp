// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_compute.h"

#if defined(_WIN32)

    #include <cstdio>

    #include "xllama/d3d12_dyn.h"

namespace xllama {
namespace d3d12c {

std::string hr_message(const char* what, HRESULT hr) {
    char b[160];
    std::snprintf(b, sizeof(b), "%s hr=0x%08lx", what, static_cast<unsigned long>(hr));
    return b;
}

ComPtr<ID3D12Device> create_device(std::string* err) {
    ComPtr<IDXGIFactory4> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) {
        if (err)
            *err = hr_message("CreateDXGIFactory1", hr);
        return {};
    }
    auto create = d3d12_dyn::CreateDevice();
    if (!create) {
        if (err)
            *err = "D3D12CreateDevice not available";
        return {};
    }
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12Device> device;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, &adapter)); ++i) {
        DXGI_ADAPTER_DESC1 ad = {};
        if (FAILED(adapter->GetDesc1(&ad)) || (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
            continue;
        hr = create(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
        if (SUCCEEDED(hr))
            return device;
        device.Reset();
        adapter.Reset();
    }
    hr = create(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
    if (FAILED(hr)) {
        if (err)
            *err = hr_message("D3D12CreateDevice", hr);
        return {};
    }
    return device;
}

ComPtr<ID3D12QueryHeap> create_timestamp_heap(ID3D12Device* device, UINT count, HRESULT* hr) {
    D3D12_QUERY_HEAP_DESC desc = {};
    desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    desc.Count = count;
    ComPtr<ID3D12QueryHeap> heap;
    const HRESULT result = device->CreateQueryHeap(&desc, IID_PPV_ARGS(&heap));
    if (hr)
        *hr = result;
    if (FAILED(result))
        return {};
    return heap;
}

ComPtr<ID3D12Resource> create_timestamp_readback(ID3D12Device* device, UINT count, const char* name,
                                                 std::string* err) {
    return create_buffer(device, timestamp_readback_bytes(count), D3D12_HEAP_TYPE_READBACK,
                         D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, name, err);
}

ComPtr<ID3D12DescriptorHeap> create_shader_visible_heap(ID3D12Device* device, UINT count,
                                                        HRESULT* hr) {
    D3D12_DESCRIPTOR_HEAP_DESC desc = {};
    desc.NumDescriptors = count;
    desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    const HRESULT result = device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap));
    if (hr)
        *hr = result;
    if (FAILED(result))
        return {};
    return heap;
}

ComPtr<ID3D12Resource> create_buffer_props(ID3D12Device* device, UINT64 bytes,
                                           const D3D12_HEAP_PROPERTIES& props,
                                           D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                                           const char* name, std::string* err) {
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    HRESULT hr = device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr,
                                                 IID_PPV_ARGS(&res));
    if (FAILED(hr)) {
        if (err) {
            char b[128];
            std::snprintf(b, sizeof(b), "CreateCommittedResource %s", name ? name : "?");
            *err = hr_message(b, hr);
        }
        return {};
    }
    return res;
}

D3d12ShaderModelResult query_shader_model(ID3D12Device* device) {
    return d3d12_query_shader_model([device](unsigned requested, unsigned* highest) {
        D3D12_FEATURE_DATA_SHADER_MODEL sm = {static_cast<D3D_SHADER_MODEL>(requested)};
        const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
        *highest = static_cast<unsigned>(sm.HighestShaderModel);
        return static_cast<std::int32_t>(hr);
    });
}

ComPtr<ID3D12Resource> create_buffer(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap,
                                     D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                                     const char* name, std::string* err) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heap;
    return create_buffer_props(device, bytes, hp, flags, state, name, err);
}

ComPtr<ID3D12RootSignature> create_table_root_sig(ID3D12Device* device, UINT srv_count,
                                                  std::string* err) {
    // b0 CBV, t0..t(srv_count-1) SRVs, u0 UAV, in table order.
    D3D12_DESCRIPTOR_RANGE ranges[kMaxTableSrvs + 2] = {};
    if (srv_count < 1 || srv_count > kMaxTableSrvs) {
        if (err)
            *err = "create_table_root_sig: unsupported SRV count";
        return {};
    }
    const UINT n_ranges = srv_count + 2;
    for (UINT i = 0; i < n_ranges; ++i) {
        ranges[i].RangeType = i == 0              ? D3D12_DESCRIPTOR_RANGE_TYPE_CBV
                              : i == n_ranges - 1 ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                                  : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        ranges[i].NumDescriptors = 1;
        ranges[i].BaseShaderRegister = (i == 0 || i == n_ranges - 1) ? 0 : i - 1;
        ranges[i].OffsetInDescriptorsFromTableStart = i;
    }

    D3D12_ROOT_PARAMETER param = {};
    param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    param.DescriptorTable.NumDescriptorRanges = n_ranges;
    param.DescriptorTable.pDescriptorRanges = ranges;
    param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC desc = {};
    desc.NumParameters = 1;
    desc.pParameters = &param;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    auto serialize = d3d12_dyn::SerializeRootSignature();
    if (!serialize) {
        if (err)
            *err = "D3D12SerializeRootSignature not available";
        return {};
    }
    ComPtr<ID3DBlob> sig;
    ComPtr<ID3DBlob> blob_err;
    HRESULT hr = serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &blob_err);
    if (FAILED(hr)) {
        if (err) {
            *err = "D3D12SerializeRootSignature failed";
            if (blob_err)
                *err += std::string(": ") + static_cast<const char*>(blob_err->GetBufferPointer());
        }
        return {};
    }
    ComPtr<ID3D12RootSignature> root;
    hr = device->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(),
                                     IID_PPV_ARGS(&root));
    if (FAILED(hr)) {
        if (err)
            *err = hr_message("CreateRootSignature", hr);
        return {};
    }
    return root;
}

// `with_aux_uav` adds u2 (the ROPE cos/sin table). Without the knob the signature
// is the four-parameter one every other kernel was built against.
ComPtr<ID3D12RootSignature> create_backend_root_sig(ID3D12Device* device, bool with_aux_uav,
                                                    std::string* err, bool with_flash_uavs) {
    D3D12_ROOT_PARAMETER p[7] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[0].Constants.ShaderRegister = 0;
    p[0].Constants.Num32BitValues = 8;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; // t0 weights
    p[1].Descriptor.ShaderRegister = 0;
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u0 output
    p[2].Descriptor.ShaderRegister = 0;
    p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u1 activations
    p[3].Descriptor.ShaderRegister = 1;
    p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u2 auxiliary activation input
    p[4].Descriptor.ShaderRegister = 2;
    for (UINT i = 5; i < 7; ++i) {
        p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        p[i].Descriptor.ShaderRegister = i - 2;
    }
    for (auto& q : p)
        q.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC desc = {};
    desc.NumParameters = with_flash_uavs ? 7 : with_aux_uav ? 5 : 4;
    desc.pParameters = p;
    auto serialize = d3d12_dyn::SerializeRootSignature();
    if (!serialize) {
        *err = "D3D12SerializeRootSignature not available";
        return {};
    }
    ComPtr<ID3DBlob> sig, blob_err;
    HRESULT hr = serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &blob_err);
    if (FAILED(hr)) {
        *err = hr_message("D3D12SerializeRootSignature", hr);
        return {};
    }
    ComPtr<ID3D12RootSignature> root;
    hr = device->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(),
                                     IID_PPV_ARGS(&root));
    if (FAILED(hr)) {
        *err = hr_message("CreateRootSignature", hr);
        return {};
    }
    return root;
}

bool QueueFence::init(ID3D12Device* device, std::string* err) {
    HRESULT hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_));
    if (FAILED(hr)) {
        if (err)
            *err = hr_message("CreateFence", hr);
        return false;
    }
    device_ = device;
    event_.h = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event_.h) {
        if (err)
            *err = "CreateEventW failed";
        return false;
    }
    return true;
}

bool CommandContext::init_queue(std::string* err, HRESULT* queue_hr) {
    if (!queue) {
        D3D12_COMMAND_QUEUE_DESC desc = {};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        const HRESULT hr = device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue));
        if (queue_hr)
            *queue_hr = hr;
        if (FAILED(hr)) {
            if (err)
                *err = hr_message("CreateCommandQueue", hr);
            return false;
        }
    }
    return fence.init(device.Get(), err);
}

bool CommandContext::init_list(std::string* err) {
    HRESULT hr =
        device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    if (FAILED(hr)) {
        if (err)
            *err = hr_message("CreateCommandAllocator", hr);
        return false;
    }
    hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr,
                                   IID_PPV_ARGS(&cl));
    if (FAILED(hr) && err)
        *err = hr_message("CreateCommandList", hr);
    return SUCCEEDED(hr);
}

bool ProbeCommands::reset_list(ID3D12PipelineState* pipeline, std::string& error) {
    if (pending()) {
        error = "probe allocator is still in use";
        return false;
    }
    HRESULT hr = alloc->Reset();
    if (FAILED(hr)) {
        error = hr_message("Reset allocator", hr);
        return false;
    }
    hr = cl->Reset(alloc.Get(), pipeline);
    if (FAILED(hr))
        error = hr_message("Reset command list", hr);
    return SUCCEEDED(hr);
}

bool ProbeCommands::close_list(std::string& error) {
    const HRESULT hr = cl->Close();
    if (FAILED(hr))
        error = hr_message("Close command list", hr);
    return SUCCEEDED(hr);
}

bool ProbeCommands::execute(std::string& error) {
    ID3D12CommandList* lists[] = {cl.Get()};
    return execute_lists(1, lists, false, error);
}

bool ProbeCommands::execute_lists(UINT count, ID3D12CommandList* const* lists, bool spin,
                                  std::string& error) {
    if (submission_.submit([&] { queue->ExecuteCommandLists(count, lists); })) {
        auto fence_native = native();
        switch (submission_.wait(fence_native, spin ? WaitPolicy::spin : WaitPolicy::event)) {
        case FenceResult::complete:
            return true;
        case FenceResult::removed:
            error = "D3D12 device removed";
            return false;
        case FenceResult::signal_rejected:
            error = "queue rejected probe fence signal";
            return false;
        case FenceResult::pending:
            break;
        }
    }
    error = "probe fence completion pending";
    return false;
}

bool ProbeCommands::try_retire() {
    if (pending()) {
        auto fence_native = native();
        submission_.poll(fence_native);
    }
    return !pending();
}

ProbeRecording::ProbeRecording(ProbeCommands& owner, ID3D12CommandAllocator* allocator,
                               std::initializer_list<ID3D12DeviceChild*> dependencies)
    : owner_(owner) {
    keep(allocator);
    for (auto* object : dependencies)
        keep(object);
}

void ProbeRecording::keep(ID3D12DeviceChild* object) {
    if (object)
        objects_.emplace_back(object);
}

bool ProbeRecording::close_and_add(ID3D12GraphicsCommandList* list, std::string& error) {
    const HRESULT hr = list->Close();
    if (FAILED(hr)) {
        error = hr_message("Close probe command list", hr);
        return false;
    }
    keep(list);
    lists_.push_back(list);
    return true;
}

bool ProbeRecording::run_one(std::size_t index, bool spin, std::string& error) {
    if (index >= lists_.size()) {
        error = "invalid probe command list";
        return false;
    }
    return run(1, &lists_[index], spin, error);
}

bool ProbeRecording::run_all(bool spin, std::string& error) {
    return run(static_cast<UINT>(lists_.size()), lists_.data(), spin, error);
}

bool ProbeRecording::run(UINT count, ID3D12CommandList* const* lists, bool spin,
                         std::string& error) {
    if (!count || objects_.empty() || owner_.pending()) {
        error = "probe recording unavailable";
        return false;
    }
    // Establish ownership before ExecuteCommandLists. Repeated runs swap two
    // vectors without allocating or touching the COM reference counts.
    objects_.swap(owner_.retained_);
    const bool ok = owner_.execute_lists(count, lists, spin, error);
    if (!owner_.pending())
        objects_.swap(owner_.retained_);
    return ok;
}

ProbeSlot<ProbeCommands>& probe_slot() {
    // Static destruction is not a GPU completion boundary. A live queue
    // whose marker still cannot be established stays owned until process exit.
    static auto* const slot = new ProbeSlot<ProbeCommands>;
    return *slot;
}

} // namespace d3d12c
} // namespace xllama

#endif // _WIN32
