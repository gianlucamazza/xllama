// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_cache_selftest.h"
#include "d3d12_compute.h"
#include "xllama/ggml_d3d12.h"

#include <cstdio>
#include <memory>

namespace xllama::d3d12c {

ComPtr<ID3D12Device> create_cache_test_warp_device(std::string* err) {
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter1> warp;
    ComPtr<ID3D12Device> device;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (SUCCEEDED(hr))
        hr = factory->EnumWarpAdapter(IID_PPV_ARGS(&warp));
    if (SUCCEEDED(hr))
        hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
    if (FAILED(hr))
        *err = hr_message("create WARP device", hr);
    return device;
}

} // namespace xllama::d3d12c

int main() {
    if (!xllama::ggml_d3d12_register())
        return 1;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_init_by_name("D3D12", nullptr), ggml_backend_free);
    if (!backend)
        return 1;
    const auto row = xllama::run_d3d12_cache_graphs(backend.get());
    std::printf("%s%s", xllama::d3d12_selftest_csv_header(),
                xllama::format_d3d12_selftest_row(row, "windows-warp").c_str());
    return row.ok && row.d3d12_ran ? 0 : 1;
}
