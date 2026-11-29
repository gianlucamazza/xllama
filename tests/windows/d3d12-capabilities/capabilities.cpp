// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_capabilities.h"
#include "xllama/d3d12_dyn.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

using nlohmann::json;
using xllama::d3d12c::CapabilityBackendState;
using xllama::d3d12c::ComPtr;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr)) {
        char message[120];
        std::snprintf(message, sizeof(message), "%s failed (0x%08x)", operation,
                      static_cast<unsigned>(hr));
        throw std::runtime_error(message);
    }
}

json capture(ID3D12Device* device, const CapabilityBackendState& state) {
    return json::parse(xllama::format_d3d12_capabilities_json(
        xllama::d3d12c::collect_device_capabilities(device, state)));
}

void check_probe_queue(const json& queue, bool query_frequency) {
    const auto create_hr = queue.at("create_hresult").get<std::uint32_t>();
    const bool created = create_hr < 0x80000000u;
    require(queue.at("created") == created, "queue disagrees with its creation HRESULT");
    // WARP is never removed by a queue probe (#841 schema 2).
    require(queue.at("device_removed_reason_hresult") == 0,
            "WARP device reported a removal after a queue probe");
    const auto& hr = queue.at("timestamp_frequency_hresult");
    const auto& hz = queue.at("timestamp_frequency_hz");
    if (!created || !query_frequency) {
        require(hr.is_null() && hz.is_null(), "skipped timestamp query reported a value");
        return;
    }
    require(hr.is_number_unsigned(), "missing timestamp frequency HRESULT");
    require(hz.is_number_unsigned() == (hr.get<std::uint32_t>() < 0x80000000u),
            "timestamp frequency availability disagrees with its HRESULT");
    require(hz.is_number_unsigned() || hz.is_null(), "invalid timestamp frequency");
}

void run() {
    ComPtr<IDXGIFactory4> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    ComPtr<IDXGIAdapter1> adapter;
    check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "EnumWarpAdapter");
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc), "WARP GetDesc1");
    require((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0,
            "reference requires a software adapter");

    const auto create_device = xllama::d3d12_dyn::CreateDevice();
    require(create_device != nullptr, "system D3D12CreateDevice unavailable");
    ComPtr<ID3D12Device> device;
    check(create_device(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)),
          "WARP D3D12CreateDevice");

    CapabilityBackendState state;
    const auto absent = capture(nullptr, state);
    require(absent.at("device_created") == false && absent.at("software_adapter").is_null() &&
                absent.at("direct_queue").at("create_hresult").is_null(),
            "missing device promoted to a measured adapter or queue");

    D3D12_FEATURE_DATA_ARCHITECTURE1 architecture{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &architecture,
                                              sizeof(architecture))))
        state.architecture = architecture;
    // The backend passes the query init_gpu used to accept the device (#796).
    const auto shader_model =
        xllama::d3d12_query_shader_model([&](unsigned requested, unsigned* highest) {
            D3D12_FEATURE_DATA_SHADER_MODEL sm = {static_cast<D3D_SHADER_MODEL>(requested)};
            const HRESULT hr =
                device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
            *highest = static_cast<unsigned>(sm.HighestShaderModel);
            return static_cast<std::int32_t>(hr);
        });
    require(capture(device.Get(), state).at("shader_model_through_6_4").is_null(),
            "shader model reported without the backend's query");
    state.shader_model = shader_model;
    const auto before_queue = capture(device.Get(), state);
    require(before_queue.at("direct_queue").at("created").is_null() &&
                before_queue.at("direct_queue").at("create_hresult").is_null(),
            "unattempted direct queue reported a creation result");

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> direct;
    const HRESULT create_hr = device->CreateCommandQueue(&qd, IID_PPV_ARGS(&direct));
    check(create_hr, "WARP CreateCommandQueue(DIRECT)");
    state.direct_queue = direct.Get();
    state.direct_queue_create_hr = create_hr;
    const auto report = capture(device.Get(), state);
    std::cout << report.dump() << '\n';
    char luid[18];
    std::snprintf(luid, sizeof(luid), "%08x:%08x", static_cast<unsigned>(desc.AdapterLuid.HighPart),
                  static_cast<unsigned>(desc.AdapterLuid.LowPart));
    require(report.at("schema_version") == 2 && report.at("device_created") == true &&
                report.at("software_adapter") == true && report.at("adapter_luid") == luid,
            "receipt does not identify the selected WARP device");
    require(report.at("backend_ready") == false &&
                report.at("backend_timestamp_resources_ready").is_null(),
            "device-only test unexpectedly reported an initialized GGML backend");

    D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
    const HRESULT opt_hr =
        device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options));
    const json binding = SUCCEEDED(opt_hr)
                             ? json(static_cast<unsigned>(options.ResourceBindingTier))
                             : json(nullptr);
    const json heap =
        SUCCEEDED(opt_hr) ? json(static_cast<unsigned>(options.ResourceHeapTier)) : json(nullptr);
    require(report.at("resource_binding_tier") == binding &&
                report.at("resource_heap_tier") == heap,
            "resource tiers differ from CheckFeatureSupport on WARP");

    const auto& measured = report.at("direct_queue");
    require(measured.at("created") == true &&
                measured.at("create_hresult") == static_cast<std::uint32_t>(create_hr),
            "direct queue receipt lost its successful creation HRESULT");
    require(measured.at("device_removed_reason_hresult") == 0,
            "WARP device reported a removal after the direct queue inspection");
    UINT64 frequency = 0;
    const HRESULT clock_hr = direct->GetTimestampFrequency(&frequency);
    const json hz = SUCCEEDED(clock_hr) ? json(frequency) : json(nullptr);
    require(measured.at("timestamp_frequency_hresult") == static_cast<std::uint32_t>(clock_hr) &&
                measured.at("timestamp_frequency_hz") == hz,
            "reported ticks per second differ from the same direct queue");
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 options3{};
    const HRESULT copy_hr =
        device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &options3, sizeof(options3));
    const json copy_ts = SUCCEEDED(copy_hr)
                             ? json(options3.CopyQueueTimestampQueriesSupported != FALSE)
                             : json(nullptr);
    require(report.at("copy_queue_timestamp_queries_supported") == copy_ts,
            "copy timestamp capability differs from the device query");
    const json model = shader_model.known
                           ? json(xllama::d3d12_shader_model_text(
                                 std::min(shader_model.highest, xllama::kD3d12ShaderModel6_4)))
                           : json(nullptr);
    require(report.at("shader_model_through_6_4") == model,
            "shader model differs from the backend's SHADER_MODEL query");
    check_probe_queue(report.at("compute_queue"), true);
    check_probe_queue(report.at("copy_queue"), copy_ts == true);
}

} // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
