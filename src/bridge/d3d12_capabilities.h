// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "xllama/d3d12_capabilities.h"

#if defined(_WIN32)
    #include "d3d12_compute.h"

namespace xllama::d3d12c {

// The backend owns the DIRECT queue. Capture its actual creation result and
// the architecture reply from initialization, even if a later step failed.
struct CapabilityBackendState {
    bool ready = false;
    std::optional<D3D12_FEATURE_DATA_ARCHITECTURE1> architecture;
    // The SHADER_MODEL result init_gpu used to accept or decline the device.
    std::optional<D3d12ShaderModelResult> shader_model;
    ID3D12CommandQueue* direct_queue = nullptr;
    std::optional<HRESULT> direct_queue_create_hr;
    bool timestamp_resources_ready = false;
};

D3d12DeviceCapabilities collect_device_capabilities(ID3D12Device* device,
                                                    const CapabilityBackendState& backend);

} // namespace xllama::d3d12c
#endif
