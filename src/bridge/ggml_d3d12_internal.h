// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The d3d12 backend's seam for a caller that owns the device: the Windows test
// harnesses (a WARP device, a queue they can block), the headless fault probe
// and the queue probe's init campaign. Not part of the SDK surface in
// include/xllama/.
#pragma once

#if defined(_WIN32) && defined(XLLAMA_USE_LLAMA)

    #include "ggml-backend.h"
    #include "xllama/d3d12_queue_probe.h"
    #include "xllama/ggml_d3d12.h"

    #include <cstddef>
    #include <cstdint>
    #include <d3d12.h>
    #include <random>
    #include <string>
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

// The backend starts with these options instead of reading its knob files from
// LocalState (read_d3d12_backend_options). For a caller that owns the run and
// must not depend on, or write, files in the working directory: the Windows
// test harnesses. Call it before anything touches the backend; false once the
// backend state exists, and the argument is then ignored.
bool ggml_d3d12_set_options(const D3d12BackendOptions& options);

// What the last submission is doing and what it still holds.
struct D3d12BackendSnapshot {
    bool disabled = false;         // a submission failed: the backend is off for the process
    bool pending = false;          // executed, not yet known complete or removed
    bool accepted = false;         // the queue took the fence signal for it
    bool unresolved = false;       // a wait gave up on it
    bool bias_add = false;         // d3d12-bias-add.txt
    bool segment = false;          // d3d12-segment.txt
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

// The init queue probe's one way into the backend (#941, the init campaign of
// d3d12_queue_probe.h): run the backend's own init through `last` and hand back
// the backend's device. Stages up to D3d12InitStage::staging stop init_gpu
// after that stage; the backend then stays unavailable for the process
// (ggml_d3d12_register is false). Later stages run the whole init and then the
// selftest's calls: a registered backend handle (backend), the selftest's
// first matmul case (first_dispatch), or run_d3d12_selftest (selftest). One
// call per process, before anything else touches the backend.
struct D3d12InitThrough {
    Microsoft::WRL::ComPtr<ID3D12Device> device; // the backend's; null when none was acquired
    std::size_t stages = 0;                      // stages completed, in kD3d12InitStages order
    std::string error; // why stage `stages` did not complete; empty once `last` did
};
D3d12InitThrough ggml_d3d12_init_through(D3d12InitStage last);

// The selftest's MUL_MAT inputs and reference, which the fault probe's control
// graph uses too. Random weights in [-1, 1) quantized into `q`, sized
// ggml_nbytes for n rows of k.
void d3d12_fill_quantized_uniform(ggml_type type, int n, int k, std::mt19937& rng,
                                  std::vector<std::uint8_t>& q);
// Max |y - ref| / max |ref| against the CPU backend's own path (the vec_dot
// type's from_float, then vec_dot); infinity when a value is not finite.
// Compare with kD3d12SelftestRelTol.
double d3d12_reference_rel_err(ggml_type t, const std::vector<std::uint8_t>& q,
                               std::size_t row_bytes, const std::vector<float>& x,
                               const std::vector<float>& y, int n, int k, int ncols);

} // namespace xllama

#endif // _WIN32 && XLLAMA_USE_LLAMA
