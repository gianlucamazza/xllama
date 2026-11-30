// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Shared D3D12 compute plumbing for the GPU probes (gpubw, gpugemv, gpustep)
// and the GGUF GPU backend (docs/gguf-gpu-decode.md). Windows/UWP only; the
// system D3D12 runtime via d3d12_dyn, never the Agility device factory
// (docs/uwp-constraints.md §7). The portable fence rules are in
// xllama/d3d12_submission.h.
#pragma once

#include "xllama/d3d12_submission.h"

#if defined(_WIN32)

    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <Windows.h>
    #include <d3d12.h>
    #include <dxgi1_4.h>
    #include <wrl/client.h>

    #include "xllama/d3d12_shader_model.h"

    #include <initializer_list>
    #include <string>
    #include <vector>

namespace xllama {
namespace d3d12c {

using Microsoft::WRL::ComPtr;

// "<what> hr=0x%08lx" — the format the probe CSVs already record.
std::string hr_message(const char* what, HRESULT hr);

// First hardware adapter that creates an FL 11_0 device, else the default
// adapter. On failure returns null and sets *err.
ComPtr<ID3D12Device> create_device(std::string* err);

// D3D12_FEATURE_SHADER_MODEL through d3d12_query_shader_model (6.9 down on
// E_INVALIDARG). Callers decide with d3d12_shader_model_meets_6_4.
D3d12ShaderModelResult query_shader_model(ID3D12Device* device);

// Committed buffer on a standard heap type. On failure returns null and sets
// *err to "CreateCommittedResource <name> hr=…".
ComPtr<ID3D12Resource> create_buffer(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap,
                                     D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                                     const char* name, std::string* err);

// Same, on caller-provided heap properties (CUSTOM heaps on UMA adapters).
ComPtr<ID3D12Resource> create_buffer_props(ID3D12Device* device, UINT64 bytes,
                                           const D3D12_HEAP_PROPERTIES& props,
                                           D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                                           const char* name, std::string* err);

// Root signature of the GEMV shaders: one table with b0 CBV, t0 + t1 SRV, u0 UAV.
ComPtr<ID3D12RootSignature> create_gemv_root_sig(ID3D12Device* device, std::string* err);

struct FenceEvent {
    HANDLE h = nullptr;
    FenceEvent() = default;
    FenceEvent(const FenceEvent&) = delete;
    FenceEvent& operator=(const FenceEvent&) = delete;
    ~FenceEvent() {
        if (h)
            CloseHandle(h);
    }
};

// Signal + wait on a queue. spin=true polls GetCompletedValue instead of
// sleeping on the event (lower wake-up latency, burns one core).
class QueueFence {
  public:
    bool init(ID3D12Device* device, std::string* err);
    bool signal_and_wait(ID3D12CommandQueue* queue, bool spin);

  private:
    friend struct ProbeCommands;
    FenceResult retire_probe(ID3D12CommandQueue* queue, SubmissionMarker& marker, bool wait,
                             bool spin);
    ComPtr<ID3D12Fence> fence_;
    FenceEvent event_;
    UINT64 value_ = 0;
};

// Probe-specific buffers and query heaps live on the derived campaign owner.
// Keep CPU reference arrays local to the measurement: the GPU never sees them.
struct ProbeCommands {
    virtual ~ProbeCommands() = default;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cl;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso;
    ComPtr<ID3D12DescriptorHeap> heap;
    bool init_fence(std::string& error) {
        return fence_.init(device.Get(), &error);
    }
    bool reset_list(ID3D12PipelineState* pipeline, std::string& error);
    bool close_list(std::string& error);
    bool execute(std::string& error);
    bool pending() const {
        return marker_.pending();
    }
    bool try_retire();

  private:
    friend class ProbeRecording;
    bool execute_lists(UINT count, ID3D12CommandList* const* lists, bool spin, std::string& error);
    SubmissionMarker marker_;
    QueueFence fence_;
    std::vector<ComPtr<ID3D12DeviceChild>> retained_;
};

// One allocator and its pre-recorded lists, plus everything referenced by
// the lists or their descriptors. Repeated dispatches take no new references.
class ProbeRecording {
  public:
    ProbeRecording(ProbeCommands& owner, ID3D12CommandAllocator* allocator,
                   std::initializer_list<ID3D12DeviceChild*> dependencies);
    ProbeRecording(const ProbeRecording&) = delete;
    ProbeRecording& operator=(const ProbeRecording&) = delete;
    void keep(ID3D12DeviceChild* object);
    bool close_and_add(ID3D12GraphicsCommandList* list, std::string& error);
    bool run_one(std::size_t index, bool spin, std::string& error);
    bool run_all(bool spin, std::string& error);

  private:
    bool run(UINT count, ID3D12CommandList* const* lists, bool spin, std::string& error);
    ProbeCommands& owner_;
    std::vector<ComPtr<ID3D12DeviceChild>> objects_;
    std::vector<ID3D12CommandList*> lists_;
};

ProbeSlot<ProbeCommands>& probe_slot();

} // namespace d3d12c
} // namespace xllama

#endif // _WIN32
