// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// D3D12 shader-model query and the SM 6.4 device requirement (#796).
//
// The GGML d3d12 kernels and the gpugemv dot4 probe are cs_6_4 and use
// dot4add_i8packed, which needs shader model 6.4. A device is accepted only
// when CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL) reports >= 6.4, so a
// lower device is declined before any pipeline state is created.
//
// The query follows D3D12_FEATURE_DATA_SHADER_MODEL: the caller requests the
// highest model it knows, a runtime that does not know that value returns
// E_INVALIDARG, and the caller steps down until the query succeeds. Any other
// failure gives no shader-model evidence and stops the walk.
//
// WinRT-free and Windows-free: shader models are the D3D_SHADER_MODEL values
// (0xMm) and HRESULTs are int32, so the walk is host-testable on Linux.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace xllama {

constexpr unsigned kD3d12ShaderModel5_1 = 0x51;
constexpr unsigned kD3d12ShaderModel6_4 = 0x64;
constexpr std::int32_t kD3d12HresultInvalidArg = static_cast<std::int32_t>(0x80070057u);

struct D3d12ShaderModelResult {
    bool known = false;       // a query succeeded and `highest` holds its output
    unsigned highest = 0;     // HighestShaderModel the runtime returned
    std::int32_t hresult = 0; // last query result
};

// `query(requested, &highest)` runs CheckFeatureSupport with HighestShaderModel
// set to `requested` and returns its HRESULT. Requests 6.9 down to 6.0, then 5.1.
template <class Query> D3d12ShaderModelResult d3d12_query_shader_model(Query&& query) {
    static constexpr unsigned kModels[] = {
        0x69, 0x68, 0x67, 0x66, 0x65, 0x64, 0x63, 0x62, 0x61, 0x60, kD3d12ShaderModel5_1};
    D3d12ShaderModelResult r;
    for (unsigned model : kModels) {
        unsigned highest = model;
        r.hresult = query(model, &highest);
        if (r.hresult == kD3d12HresultInvalidArg)
            continue;
        if (r.hresult >= 0) {
            r.known = true;
            r.highest = highest;
        }
        break;
    }
    return r;
}

inline bool d3d12_shader_model_meets_6_4(const D3d12ShaderModelResult& r) {
    return r.known && r.highest >= kD3d12ShaderModel6_4;
}

// "6.4" for 0x64.
inline std::string d3d12_shader_model_text(unsigned model) {
    return std::to_string(model >> 4) + "." + std::to_string(model & 15);
}

// Log reason for a declined device; empty when the device meets 6.4.
inline std::string d3d12_shader_model_decline_reason(const D3d12ShaderModelResult& r) {
    if (d3d12_shader_model_meets_6_4(r))
        return {};
    if (!r.known) {
        char hr[16];
        std::snprintf(hr, sizeof(hr), "0x%08x", static_cast<unsigned>(r.hresult));
        return std::string("shader model query failed (hr=") + hr + "); kernels need 6.4";
    }
    return "adapter shader model " + d3d12_shader_model_text(r.highest) +
           " is below 6.4 (dot4add_i8packed)";
}

} // namespace xllama
