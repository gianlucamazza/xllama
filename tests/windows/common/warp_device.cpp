// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "warp_device.h"

#include <cstdio>
#include <dxgi1_4.h>

namespace xllama_test {

Microsoft::WRL::ComPtr<ID3D12Device> create_warp_device(std::string* err) {
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> warp;
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    const char* call = "CreateDXGIFactory1";
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (SUCCEEDED(hr)) {
        call = "EnumWarpAdapter";
        hr = factory->EnumWarpAdapter(IID_PPV_ARGS(&warp));
    }
    if (SUCCEEDED(hr)) {
        call = "D3D12CreateDevice(WARP)";
        hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
    }
    if (FAILED(hr)) {
        char message[96];
        std::snprintf(message, sizeof(message), "%s hr=0x%08lx", call,
                      static_cast<unsigned long>(hr));
        if (err)
            *err = message;
        return nullptr;
    }
    return device;
}

} // namespace xllama_test
