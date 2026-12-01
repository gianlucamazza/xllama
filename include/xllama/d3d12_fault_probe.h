// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// D3D12 fault probe (d3d12fault.flag, docs/gguf-gpu-decode.md): the receipt of
// one stalled GGML d3d12 submission on real hardware, and the rule that
// accepts it. The probe owns the queue it hands to the backend, blocks it
// ahead of one small Q4_0 MUL_MAT, and records what the backend still holds after the
// failure, after every GGML object is freed and after the queue is released,
// then makes one CPU request in the same process (#714). With a weight size on
// the flag's second line the weight is model-sized, and every stage also
// records the working set and DXGI local memory, from before the backend
// exists, to measure what a stalled submission and the backend itself keep
// resident (#882).
//
// This header is D3D12-free: the receipt and its verdict are host-tested.
#pragma once

#include "xllama/d3d12_submission.h"
#include "xllama/ggml_d3d12.h"
#include "xllama/local_knob.h"

#include <chrono>
#include <cstdint>
#include <istream>
#include <optional>
#include <string>
#include <string_view>

namespace xllama {

inline constexpr int kD3d12FaultProbeSchema = 2;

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

// The weight. Without a size it is the 256x256 Q4_0 matrix of the first run
// (36 KiB). With a size of N MiB (#882) it is kD3d12FaultLargeK columns and as
// many rows as reach N MiB, the smallest Q4_0 matrix of that width not below
// the size. Rows stay far below the dispatch limit (kD3d12MaxGroups groups of
// kD3d12MmvRows) up to the maximum size.
inline constexpr int kD3d12FaultSmallRows = 256;
inline constexpr int kD3d12FaultSmallK = 256;
inline constexpr int kD3d12FaultLargeK = 16384;
inline constexpr std::uint64_t kD3d12FaultQ4_0BlockBytes = 18; // 32 weights
inline constexpr std::uint64_t kD3d12FaultLargeRowBytes =
    kD3d12FaultLargeK / 32 * kD3d12FaultQ4_0BlockBytes;
inline constexpr int kD3d12FaultWeightMibMax = 1024;
// Rows of the control output compared with the CPU reference: all of them in
// the small weight, the first ones of a large weight. Only those rows keep a
// host copy, so the probe holds no second copy of a large weight in its working
// set, and the reference costs one small matrix on the console's CPU.
inline constexpr int kD3d12FaultCheckedRows = 256;

struct D3d12FaultWeightShape {
    int rows = 0; // 0: not a size the probe accepts
    int k = 0;
};

// 0 is the small weight; 1..kD3d12FaultWeightMibMax a large one; anything else {0, 0}.
inline D3d12FaultWeightShape d3d12_fault_weight_shape(int weight_mib) {
    if (weight_mib == 0)
        return {kD3d12FaultSmallRows, kD3d12FaultSmallK};
    if (weight_mib < 0 || weight_mib > kD3d12FaultWeightMibMax)
        return {};
    const std::uint64_t bytes = static_cast<std::uint64_t>(weight_mib) << 20;
    const std::uint64_t rows = (bytes + kD3d12FaultLargeRowBytes - 1) / kD3d12FaultLargeRowBytes;
    return {static_cast<int>(rows), kD3d12FaultLargeK};
}

// d3d12fault.flag, at most 64 bytes:
//   line 1  the hardware declaration: xbox-series-s, xbox-series-x, or empty
//   line 2  optional: the weight size in MiB, 1..kD3d12FaultWeightMibMax
// Line endings may be LF or CRLF and the last one is optional. Without a second
// line the probe runs the small weight, as before #882. A second line that is
// not such a size, a third line or an oversized flag gives weight_mib -1, which
// the probe records as its error instead of running a default.
struct D3d12FaultFlag {
    std::string hardware;
    int weight_mib = 0;
};
inline D3d12FaultFlag read_d3d12_fault_flag(std::istream& flag) {
    char bytes[64];
    flag.read(bytes, sizeof(bytes));
    if (!flag.eof() || flag.bad())
        return {{}, -1};
    const std::string text = normalize_knob_text({bytes, static_cast<std::size_t>(flag.gcount())});
    const std::size_t split = text.find('\n');
    if (split == std::string::npos)
        return {text, 0};
    if (text.find('\n', split + 1) != std::string::npos)
        return {{}, -1};
    const std::optional<int> mib = parse_knob_int(std::string_view(text).substr(split + 1));
    if (!mib || *mib == 0 || d3d12_fault_weight_shape(*mib).rows == 0)
        return {text.substr(0, split), -1};
    return {text.substr(0, split), *mib};
}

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

// Memory at one stage. working_set_mb() is what admit_memory charges a load
// against; DXGI local is IDXGIAdapter3::QueryVideoMemoryInfo (gpu_mem_info()).
struct D3d12FaultMemory {
    std::uint64_t working_set_mb = 0;
    bool gpu_local_available = false;
    std::uint64_t gpu_local_usage_mb = 0;
    std::uint64_t gpu_local_budget_mb = 0;
};

// The stages, in order. before_init precedes the probe's device and the
// backend's state, after_init follows the backend's registration and precedes
// the weight, so after_init - before_init is what the backend state (device,
// queue, pipelines, the mapped upload and readback rings) keeps resident; the
// activation scratch first appears with the control. before_fault follows the
// control.
struct D3d12FaultMemoryTrace {
    D3d12FaultMemory before_init;
    D3d12FaultMemory after_init;
    D3d12FaultMemory after_weights;
    D3d12FaultMemory before_fault;
    D3d12FaultMemory after_fault;
    D3d12FaultMemory after_teardown;
    D3d12FaultMemory after_retirement;
    D3d12FaultMemory after_cpu_request;
};

struct D3d12FaultProbeResult {
    std::string host; // declared_benchmark_host(): an operator statement, not detection
    std::uint64_t app_memory_limit_mb = 0;

    // The flag's size (0: the small weight) and the weight that was built.
    int weight_mib = 0;
    std::uint64_t weight_rows = 0;
    std::uint64_t weight_k = 0;
    std::uint64_t weight_bytes = 0; // ggml_nbytes of the weight tensor

    // The same graph on the free queue. `control_ok`: it ran and its output
    // was read. `control_rel_err`: max |gpu - cpu| / max |cpu| against the CPU
    // backend's q8 vec_dot, the selftest's reference (kD3d12SelftestRelTol);
    // written as null when it is not finite.
    bool control_ok = false;
    double control_rel_err = 0.0;
    int control_rows_checked = 0; // output rows compared with the reference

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

    // Recordings. The rule requires DXGI local readings in the large mode, and
    // sets no bound on any value: whether the pinned weight counts in the
    // working set is what a run measures (#882), not a condition of it.
    D3d12FaultMemoryTrace memory;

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
// what run_inference loads for the CPU request; `weight_mib` is the flag's
// size, 0 for the small weight. Call it before anything else touches the d3d12
// backend. A size d3d12_fault_weight_shape refuses is the error
// "d3d12fault.flag: weight size is not 1..1024 MiB" on every platform.
// Non-Windows: otherwise error "d3d12 unavailable on this platform".
D3d12FaultProbeResult run_d3d12_fault_probe(const std::string& host, const std::string& model,
                                            int weight_mib);

} // namespace xllama
