// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace xllama {

// Read on demand from the device used by this backend. An empty field means
// the query was unavailable, including when this platform cannot run D3D12.
struct D3d12QueueCapabilities {
    std::optional<bool> created; // false: creation failed; empty: not attempted
    std::optional<std::uint32_t> create_hresult, timestamp_frequency_hresult;
    std::optional<std::uint64_t> timestamp_frequency_hz;
    // GetDeviceRemovedReason right after this queue was inspected: 0 while the
    // device is intact.
    std::optional<std::uint32_t> device_removed_reason_hresult;
};

struct D3d12DeviceCapabilities {
    std::optional<bool> device_created;
    bool backend_ready = false;
    std::optional<std::string> adapter_luid; // boot-local identifier, high and low words in hex
    std::optional<bool> software_adapter;
    std::optional<std::string> feature_level_through_12_1;
    // The shader model clamped to 6.4, the highest packaged compute target, and
    // the HighestShaderModel the runtime returned, not clamped (schema 4, E9).
    std::optional<std::string> shader_model_through_6_4, shader_model_highest;
    std::optional<unsigned> resource_binding_tier, resource_heap_tier;
    std::optional<std::uint32_t> root_signature_query_hresult;
    std::optional<std::string> root_signature_through_1_1;
    std::optional<bool> uma, cache_coherent_uma;
    std::optional<bool> wave_ops;
    std::optional<unsigned> wave_lane_count_min, wave_lane_count_max;
    std::optional<bool> native_16bit_shader_ops;
    std::optional<std::uint64_t> local_budget_bytes, local_usage_bytes;
    std::optional<bool> copy_queue_timestamp_queries_supported, backend_timestamp_resources_ready;
    // The backend's own execution queue. The capture creates no other queue.
    D3d12QueueCapabilities direct_queue;
};

std::string format_d3d12_capabilities_json(const D3d12DeviceCapabilities& caps);

} // namespace xllama
