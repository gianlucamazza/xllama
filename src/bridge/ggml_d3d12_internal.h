// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The d3d12 backend's seam for a caller that owns the device: the Windows test
// harnesses (a WARP device, a queue they can block) and the headless fault
// probe. Not part of the SDK surface in include/xllama/.
#pragma once

#if defined(_WIN32) && defined(XLLAMA_USE_LLAMA)

    #include "ggml-backend.h"

    #include <cstddef>
    #include <cstdint>
    #include <d3d12.h>
    #include <vector>
    #include <wrl/client.h>

namespace xllama {

struct D3d12BackendDevice {
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue; // null: the backend creates a DIRECT queue
};

// The backend uses this device, and this queue if given, instead of creating
// its own. Call it before anything touches the backend; false once the backend
// state exists, and the argument is then ignored. A queue without its device
// is refused and leaves an earlier call's device in place.
bool ggml_d3d12_set_device(D3d12BackendDevice device);

// What the last submission is doing and what it still holds.
struct D3d12BackendSnapshot {
    bool disabled = false;         // a submission failed: the backend is off for the process
    bool pending = false;          // executed, not yet known complete or removed
    bool accepted = false;         // the queue took the fence signal for it
    bool unresolved = false;       // a wait gave up on it
    bool bias_add = false;         // d3d12-bias-add.txt
    bool dispatch_timing = false;  // d3d12-dispatch-timing.txt
    std::uint64_t target = 0;      // fence value of the last submission
    std::uint64_t completed = 0;   // fence value the device has reached
    std::uint64_t submissions = 0; // since the last ggml_d3d12_take_stats
    std::size_t pinned = 0;        // buffers the submission still holds
    std::uint64_t pinned_bytes = 0;
};
D3d12BackendSnapshot ggml_d3d12_snapshot();

// A reference to every buffer the outstanding submission holds.
std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> ggml_d3d12_pinned();

// The committed resource behind a D3D12_Host or D3D12_Weights buffer.
ID3D12Resource* ggml_d3d12_buffer_resource(ggml_backend_buffer_t buffer);

} // namespace xllama

#endif // _WIN32 && XLLAMA_USE_LLAMA
