// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The one DXGI adapter lookup and local video-memory query for the bridge.
// gpu_mem_info() (platform.cpp), the d3d12 backend's device memory
// (ggml_d3d12_device.cpp), the capability receipt and the probes all read the
// budget through query_local_video_memory, on an adapter found by one of the
// two lookups below. Windows/UWP only; DXGI and WRL, no D3D12, so platform.cpp
// and the ORT-only package can include it.
#pragma once

#if defined(_WIN32)

    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <Windows.h>
    #include <dxgi1_4.h>
    #include <wrl/client.h>

    #include <cstdint>

namespace xllama {
namespace d3d12c {

using Microsoft::WRL::ComPtr;

// The adapter with this LUID: the one a device was created on
// (ID3D12Device::GetAdapterLuid). Null when the factory or the lookup fails.
inline ComPtr<IDXGIAdapter1> adapter_by_luid(const LUID& luid) {
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) ||
        FAILED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))))
        return {};
    return adapter;
}

// The first adapter that is not a software rasteriser, in enumeration order:
// the adapter create_device (d3d12_compute.h) tries first, and the one a
// caller with no device asks about. With hardware adapters absent it is
// adapter 0, which is what D3D12CreateDevice(nullptr) uses. Null when the
// factory fails or the machine has no adapter.
inline ComPtr<IDXGIAdapter1> first_hardware_adapter() {
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
        return {};
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, &adapter)); ++i) {
        DXGI_ADAPTER_DESC1 desc = {};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
            return adapter;
        adapter.Reset();
    }
    if (FAILED(factory->EnumAdapters1(0, &adapter)))
        return {};
    return adapter;
}

// Budget and current usage of the adapter's local memory segment
// (QueryVideoMemoryInfo, node 0). False, with the outputs untouched, when
// `adapter` is null or the query fails.
inline bool query_local_video_memory(IDXGIAdapter1* adapter, std::uint64_t* budget_bytes,
                                     std::uint64_t* usage_bytes) {
    ComPtr<IDXGIAdapter3> memory_adapter;
    DXGI_QUERY_VIDEO_MEMORY_INFO mem = {};
    if (!adapter || FAILED(adapter->QueryInterface(IID_PPV_ARGS(&memory_adapter))) ||
        FAILED(memory_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mem)))
        return false;
    *budget_bytes = mem.Budget;
    *usage_bytes = mem.CurrentUsage;
    return true;
}

} // namespace d3d12c
} // namespace xllama

#endif // _WIN32
