// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// D3D12 fault probe (d3d12fault.flag, docs/gguf-gpu-decode.md): the receipt of
// one stalled GGML d3d12 submission on real hardware, and the rule that
// accepts it. The probe owns the queue it hands to the backend, blocks it
// ahead of one small Q4_0 MUL_MAT, and records what the backend still holds after the
// failure, after every GGML object is freed and after the queue is released,
// then makes one CPU request in the same process (#714).
//
// This header is D3D12-free: the receipt and its verdict are host-tested.
#pragma once

#include "xllama/d3d12_submission.h"
#include "xllama/ggml_d3d12.h"

#include <chrono>
#include <cstdint>
#include <string>

namespace xllama {

inline constexpr int kD3d12FaultProbeSchema = 1;

// The blocked call returns once the backend's own wait gives up, so it cannot
// take less than that limit.
inline constexpr std::int64_t kD3d12FaultStallMinMs =
    std::chrono::milliseconds(d3d12c::kSubmissionWaitLimit).count();
// It must still return: a wait that never gave up is a hang, not a failure.
inline constexpr std::int64_t kD3d12FaultStallMaxMs = 20000;
// How long the probe polls for the released submission to give its buffers back.
inline constexpr std::int64_t kD3d12FaultRetireLimitMs = 10000;
// What the stalled dispatch binds: the D3D12_Weights buffer of the weight and
// the D3D12_Host buffer of the output. The activation is quantized on the CPU
// into the backend's own scratch buffer, which no submission pins, and the
// backend records each resource once.
inline constexpr std::uint64_t kD3d12FaultPinnedBuffers = 2;
// Layers the CPU request asks the disabled backend for; it must be given none.
inline constexpr int kD3d12FaultGpuLayersRequested = 99;

// D3d12BackendSnapshot (src/bridge/ggml_d3d12_internal.h) without its knobs.
struct D3d12FaultSnapshot {
    bool disabled = false;
    bool pending = false;
    bool accepted = false;
    bool unresolved = false;
    std::uint64_t target = 0;
    std::uint64_t completed = 0;
    std::uint64_t pinned = 0;
    std::uint64_t pinned_bytes = 0;
};

struct D3d12FaultProbeResult {
    std::string host; // declared_benchmark_host(): an operator statement, not detection
    std::uint64_t app_memory_limit_mb = 0;

    // The same graph on the free queue. `control_ok`: it ran and its output
    // was read. `control_rel_err`: max |gpu - cpu| / max |cpu| against the CPU
    // backend's q8 vec_dot, the selftest's reference (kD3d12SelftestRelTol);
    // written as null when it is not finite.
    bool control_ok = false;
    double control_rel_err = 0.0;

    // The blocked call's ggml_status: failed | success | alloc_failed | aborted.
    std::string blocked_status;
    std::int64_t blocked_elapsed_ms = 0;

    D3d12FaultSnapshot after_fault;    // right after the blocked call returned
    D3d12FaultSnapshot after_teardown; // graph, buffers, contexts and backend handle freed
    D3d12FaultSnapshot final_state;    // when the poll after the release ended
    // From releasing the queue until nothing was pinned, or until the poll gave up.
    std::int64_t retire_ms = 0;
    // GetDeviceRemovedReason when the poll ended: a removed device also
    // releases the buffers, and that is not the late completion being shown.
    std::uint32_t device_removed_reason_hresult = 0;

    std::uint64_t ws_before_fault_mb = 0;
    std::uint64_t ws_after_fault_mb = 0;
    std::uint64_t ws_after_teardown_mb = 0;
    std::uint64_t ws_after_retirement_mb = 0;

    // One short generation in the same process, GPU layers requested.
    std::string cpu_model;
    bool cpu_success = false;
    int cpu_tokens = 0;
    int cpu_gpu_layers_requested = 0;
    int cpu_gpu_layers = 0; // layers actually placed on the backend
    std::string cpu_error;

    std::string error; // the step that ended the probe early; empty when it ran through
};

// The pass rule. On false, *why names the first condition that failed.
bool d3d12_fault_probe_passes(const D3d12FaultProbeResult& result, std::string* why = nullptr);

// d3d12fault-result.json: the fields above plus "pass" and "why" from the rule.
std::string format_d3d12_fault_probe_json(const D3d12FaultProbeResult& result);

// Windows: run the probe. `host` goes into the receipt unchanged; `model` is
// what run_inference loads for the CPU request. Call it before anything else
// touches the d3d12 backend. Non-Windows: error "d3d12 unavailable on this platform".
D3d12FaultProbeResult run_d3d12_fault_probe(const std::string& host, const std::string& model);

} // namespace xllama
