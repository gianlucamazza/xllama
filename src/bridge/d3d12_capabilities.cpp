// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#ifdef XLLAMA_USE_LLAMA

    #include "d3d12_capabilities.h"

    #include <cstdio>
    #include <nlohmann/json.hpp>

namespace xllama {

std::string format_d3d12_capabilities_json(const D3d12DeviceCapabilities& caps) {
    const auto queue = [](const D3d12QueueCapabilities& q) {
        return nlohmann::json{{"created", q.created},
                              {"create_hresult", q.create_hresult},
                              {"timestamp_frequency_hresult", q.timestamp_frequency_hresult},
                              {"timestamp_frequency_hz", q.timestamp_frequency_hz},
                              {"device_removed_reason_hresult", q.device_removed_reason_hresult}};
    };
    return nlohmann::json{
        {"schema_version", 2},
        {"device_created", caps.device_created},
        {"backend_ready", caps.backend_ready},
        {"adapter_luid", caps.adapter_luid},
        {"software_adapter", caps.software_adapter},
        {"feature_level_through_12_1", caps.feature_level_through_12_1},
        {"shader_model_through_6_4", caps.shader_model_through_6_4},
        {"resource_binding_tier", caps.resource_binding_tier},
        {"resource_heap_tier", caps.resource_heap_tier},
        {"root_signature_query_hresult", caps.root_signature_query_hresult},
        {"root_signature_through_1_1", caps.root_signature_through_1_1},
        {"uma", caps.uma},
        {"cache_coherent_uma", caps.cache_coherent_uma},
        {"wave_ops", caps.wave_ops},
        {"wave_lane_count_min", caps.wave_lane_count_min},
        {"wave_lane_count_max", caps.wave_lane_count_max},
        {"native_16bit_shader_ops", caps.native_16bit_shader_ops},
        {"local_budget_bytes", caps.local_budget_bytes},
        {"local_usage_bytes", caps.local_usage_bytes},
        {"copy_queue_timestamp_queries_supported", caps.copy_queue_timestamp_queries_supported},
        {"backend_timestamp_resources_ready", caps.backend_timestamp_resources_ready},
        {"direct_queue", queue(caps.direct_queue)},
        {"compute_queue", queue(caps.compute_queue)},
        {"copy_queue", queue(caps.copy_queue)}}
        .dump();
}

} // namespace xllama

    #if defined(_WIN32)
namespace xllama::d3d12c {

D3d12DeviceCapabilities collect_device_capabilities(ID3D12Device* device,
                                                    const CapabilityBackendState& backend) {
    D3d12DeviceCapabilities caps;
    caps.device_created = device != nullptr;
    if (!device)
        return caps;
    caps.backend_ready = backend.ready;

    const LUID adapter_luid = device->GetAdapterLuid();
    char luid[18];
    std::snprintf(luid, sizeof(luid), "%08x:%08x", static_cast<unsigned>(adapter_luid.HighPart),
                  static_cast<unsigned>(adapter_luid.LowPart));
    caps.adapter_luid = luid;
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) &&
        SUCCEEDED(factory->EnumAdapterByLuid(adapter_luid, IID_PPV_ARGS(&adapter)))) {
        DXGI_ADAPTER_DESC1 desc = {};
        if (SUCCEEDED(adapter->GetDesc1(&desc)))
            caps.software_adapter = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        ComPtr<IDXGIAdapter3> memory_adapter;
        DXGI_QUERY_VIDEO_MEMORY_INFO mem = {};
        if (SUCCEEDED(adapter.As(&memory_adapter)) &&
            SUCCEEDED(
                memory_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mem))) {
            caps.local_budget_bytes = mem.Budget;
            caps.local_usage_bytes = mem.CurrentUsage;
        }
    }
    if (backend.architecture) {
        caps.uma = backend.architecture->UMA != FALSE;
        caps.cache_coherent_uma = backend.architecture->CacheCoherentUMA != FALSE;
    }

    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0,
                                        D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    D3D12_FEATURE_DATA_FEATURE_LEVELS fl = {};
    fl.NumFeatureLevels = ARRAYSIZE(levels);
    fl.pFeatureLevelsRequested = levels;
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &fl, sizeof(fl)))) {
        const unsigned level = static_cast<unsigned>(fl.MaxSupportedFeatureLevel);
        caps.feature_level_through_12_1 =
            std::to_string(level >> 12) + "." + std::to_string((level >> 8) & 15);
    }
    // An older system runtime rejects an unknown input shader model with E_INVALIDARG.
    // Only retry that error. A different failure provides no shader-model evidence.
    const D3D_SHADER_MODEL models[] = {D3D_SHADER_MODEL_6_4, D3D_SHADER_MODEL_6_3,
                                       D3D_SHADER_MODEL_6_2, D3D_SHADER_MODEL_6_1,
                                       D3D_SHADER_MODEL_6_0, D3D_SHADER_MODEL_5_1};
    for (D3D_SHADER_MODEL model : models) {
        D3D12_FEATURE_DATA_SHADER_MODEL sm = {model};
        const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
        if (hr == E_INVALIDARG)
            continue;
        if (SUCCEEDED(hr)) {
            const unsigned level = static_cast<unsigned>(sm.HighestShaderModel);
            caps.shader_model_through_6_4 =
                std::to_string(level >> 4) + "." + std::to_string(level & 15);
        }
        break;
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS options = {};
    if (SUCCEEDED(
            device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options)))) {
        caps.resource_binding_tier = static_cast<unsigned>(options.ResourceBindingTier);
        caps.resource_heap_tier = static_cast<unsigned>(options.ResourceHeapTier);
    }
    D3D12_FEATURE_DATA_ROOT_SIGNATURE root = {D3D_ROOT_SIGNATURE_VERSION_1_1};
    const HRESULT root_hr =
        device->CheckFeatureSupport(D3D12_FEATURE_ROOT_SIGNATURE, &root, sizeof(root));
    caps.root_signature_query_hresult = static_cast<std::uint32_t>(root_hr);
    if (SUCCEEDED(root_hr)) {
        if (root.HighestVersion == D3D_ROOT_SIGNATURE_VERSION_1_1)
            caps.root_signature_through_1_1 = "1.1";
        else if (root.HighestVersion == D3D_ROOT_SIGNATURE_VERSION_1_0)
            caps.root_signature_through_1_1 = "1.0";
    } else if (root_hr == E_INVALIDARG) {
        // The D3D12 resource-binding spec defines 1.0 for runtimes predating
        // this query. Keep the HRESULT so this fallback is visible in the receipt.
        caps.root_signature_through_1_1 = "1.0";
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1 = {};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1)))) {
        caps.wave_ops = opt1.WaveOps != FALSE;
        caps.wave_lane_count_min = opt1.WaveLaneCountMin;
        caps.wave_lane_count_max = opt1.WaveLaneCountMax;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 opt4 = {};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &opt4, sizeof(opt4))))
        caps.native_16bit_shader_ops = opt4.Native16BitShaderOpsSupported != FALSE;

    D3D12_FEATURE_DATA_D3D12_OPTIONS3 opt3 = {};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &opt3, sizeof(opt3))))
        caps.copy_queue_timestamp_queries_supported =
            opt3.CopyQueueTimestampQueriesSupported != FALSE;
    const auto inspect_queue = [device](HRESULT create_hr, ID3D12CommandQueue* q,
                                        bool query_frequency) {
        D3d12QueueCapabilities report;
        report.create_hresult = static_cast<std::uint32_t>(create_hr);
        report.created = SUCCEEDED(create_hr) && q != nullptr;
        if (*report.created && query_frequency) {
            UINT64 hz = 0;
            const HRESULT hr = q->GetTimestampFrequency(&hz);
            report.timestamp_frequency_hresult = static_cast<std::uint32_t>(hr);
            if (SUCCEEDED(hr))
                report.timestamp_frequency_hz = hz;
        }
        report.device_removed_reason_hresult =
            static_cast<std::uint32_t>(device->GetDeviceRemovedReason());
        return report;
    };
    if (backend.direct_queue_create_hr)
        caps.direct_queue =
            inspect_queue(*backend.direct_queue_create_hr, backend.direct_queue, true);
    if (backend.ready)
        caps.backend_timestamp_resources_ready = backend.timestamp_resources_ready;
    // These temporary queues receive no commands; only DIRECT is the backend's
    // execution queue. They are created on the backend's own device, so the
    // selftest captures them after its numerical cases: on the Series S a
    // failed COPY creation (E_OUTOFMEMORY) was followed by a removed device.
    const auto probe_queue = [&](D3D12_COMMAND_LIST_TYPE type, bool query_frequency) {
        D3D12_COMMAND_QUEUE_DESC desc = {};
        desc.Type = type;
        ComPtr<ID3D12CommandQueue> queue;
        const HRESULT hr = device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue));
        return inspect_queue(hr, queue.Get(), query_frequency);
    };
    caps.compute_queue = probe_queue(D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    caps.copy_queue = probe_queue(D3D12_COMMAND_LIST_TYPE_COPY,
                                  caps.copy_queue_timestamp_queries_supported.value_or(false));
    return caps;
}

} // namespace xllama::d3d12c
    #endif
#endif
