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

    #include "dxgi_video_memory.h"
    #include "xllama/d3d12_shader_model.h"

    #include <chrono>
    #include <cstdint>
    #include <initializer_list>
    #include <string>
    #include <thread>
    #include <vector>

namespace xllama {
namespace d3d12c {

// "<what> hr=0x%08lx" — the format the probe CSVs already record.
std::string hr_message(const char* what, HRESULT hr);

// First hardware adapter that creates an FL 11_0 device, else the default
// adapter. On failure returns null and sets *err.
ComPtr<ID3D12Device> create_device(std::string* err);

// The DXGI adapter `device` was created on. Null when the factory or the
// lookup by LUID fails. Defined here: the capability receipt's WARP harness
// links d3d12_capabilities.cpp without d3d12_compute.cpp. The lookup and the
// local video-memory query are in dxgi_video_memory.h.
inline ComPtr<IDXGIAdapter1> device_adapter(ID3D12Device* device) {
    if (!device)
        return {};
    return adapter_by_luid(device->GetAdapterLuid());
}

// A TIMESTAMP query heap of `count` queries. Null on failure, with the HRESULT
// in *hr when given.
ComPtr<ID3D12QueryHeap> create_timestamp_heap(ID3D12Device* device, UINT count,
                                              HRESULT* hr = nullptr);

// The readback buffer ResolveQueryData fills for `count` timestamps
// (timestamp_readback_bytes). On failure returns null and sets *err.
ComPtr<ID3D12Resource> create_timestamp_readback(ID3D12Device* device, UINT count, const char* name,
                                                 std::string* err);

// A shader-visible CBV/SRV/UAV descriptor heap of `count` descriptors. Null on
// failure, with the HRESULT in *hr when given.
ComPtr<ID3D12DescriptorHeap> create_shader_visible_heap(ID3D12Device* device, UINT count,
                                                        HRESULT* hr = nullptr);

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

// Root signature of the probe shaders: one table with b0 CBV, t0..t(srv_count-1)
// SRVs and u0 UAV, at table offsets 0..srv_count+1. gpubw takes one SRV, the
// GEMV shaders (gpugemv, gpustep) two. srv_count is 1..kMaxTableSrvs.
constexpr UINT kMaxTableSrvs = 2;
ComPtr<ID3D12RootSignature> create_table_root_sig(ID3D12Device* device, UINT srv_count,
                                                  std::string* err);

// Root signature of the d3d12 backend's kernels (ggml_d3d12_init.cpp), root
// descriptors only: b0 eight 32-bit constants, t0 weights SRV, u0 output and
// u1 activations UAVs. The optional u2 holds the RoPE table or SwiGLU up
// operand. Flash decode adds u3 and u4 for V and mask. The queue probe builds
// this signature without the backend.
ComPtr<ID3D12RootSignature> create_backend_root_sig(ID3D12Device* device, bool with_aux_uav,
                                                    std::string* err, bool with_flash_uavs = false);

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

// A private fence, its event and the device that owns them. native(queue) is
// the Native a Submission needs to signal and observe work on that queue.
class QueueFence {
  public:
    struct Native {
        ID3D12CommandQueue* queue;
        ID3D12Fence* fence;
        ID3D12Device* device;
        HANDLE event;

        bool signal(UINT64 target) {
            return SUCCEEDED(queue->Signal(fence, target));
        }
        UINT64 completed() {
            return fence->GetCompletedValue();
        }
        bool device_removed() {
            return FAILED(device->GetDeviceRemovedReason());
        }
        bool arm(UINT64 target) {
            return SUCCEEDED(fence->SetEventOnCompletion(target, event));
        }
        // A timeout is a wakeup like any other: the counter decides.
        bool wait_event(std::chrono::milliseconds slice) {
            const DWORD status = WaitForSingleObject(event, static_cast<DWORD>(slice.count()));
            return status == WAIT_OBJECT_0 || status == WAIT_TIMEOUT;
        }
        void yield() {
            YieldProcessor();
        }
        void sleep() {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::chrono::steady_clock::time_point now() {
            return std::chrono::steady_clock::now();
        }
    };

    bool init(ID3D12Device* device, std::string* err);
    Native native(ID3D12CommandQueue* queue) {
        return {queue, fence_.Get(), device_.Get(), event_.h};
    }

  private:
    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12Fence> fence_;
    FenceEvent event_;
};

// A device, one DIRECT queue with its fence, and optionally one allocator and
// list. Set `device` first.
struct CommandContext {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cl;
    QueueFence fence;

    // Creates the queue unless the caller already set one, then the fence.
    // *queue_hr receives the CreateCommandQueue result when it is called.
    bool init_queue(std::string* err, HRESULT* queue_hr = nullptr);
    // One allocator and one list on it, open as CreateCommandList returns it.
    bool init_list(std::string* err);
    QueueFence::Native native() {
        return fence.native(queue.Get());
    }
};

// Probe-specific buffers and query heaps live on the derived campaign owner.
// Keep CPU reference arrays local to the measurement: the GPU never sees them.
struct ProbeCommands : CommandContext {
    virtual ~ProbeCommands() = default;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso;
    ComPtr<ID3D12DescriptorHeap> heap;
    bool reset_list(ID3D12PipelineState* pipeline, std::string& error);
    bool close_list(std::string& error);
    bool execute(std::string& error);
    bool pending() const {
        return submission_.pending();
    }
    bool try_retire();

  private:
    friend class ProbeRecording;
    bool execute_lists(UINT count, ID3D12CommandList* const* lists, bool spin, std::string& error);
    Submission submission_;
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
