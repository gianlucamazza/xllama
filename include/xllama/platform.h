// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace xllama {

// ---------------------------------------------------------------------------
// Platform helpers
// ---------------------------------------------------------------------------

// Number of hardware threads; falls back to 4 if detection fails.
int detect_threads() noexcept;

// Default thread count for the llama.cpp backend. On UWP this is capped at 6:
// ggml's spin-wait threadpool livelocks at t7/t8 on the console (~6 cores left
// to the app in Dev Mode, no thread affinity in AppContainer) — measured
// 2026-07-08 (phase35-llamacpp-scaling, t6 optimal) and re-hit 2026-07-10 on
// the first unified bench. An explicit n_threads always wins over this.
int detect_threads_llama() noexcept;

// Emit a log line. On UWP: OutputDebugStringA; otherwise: stderr.
void log_output(const char* msg) noexcept;
void log_output(const std::string& msg) noexcept;

// Peak working-set size in MB. Returns 0 on platforms where it is unavailable.
std::size_t peak_working_set_mb() noexcept;

// Current working-set size in MB (Linux: VmRSS). 0 where unavailable.
std::size_t working_set_mb() noexcept;

// The app's memory ceiling in MB: MemoryManager.AppMemoryUsageLimit on UWP
// (5120 for the Game designation on Series S, 1024 for App;
// docs/uwp-constraints.md). 0 when the platform sets none (Linux).
std::size_t app_memory_limit_mb() noexcept;

// Physical memory still available to the process, in MB (0 if unavailable).
// UWP: GlobalMemoryStatusEx (available in PARTITION_APP). Linux: MemAvailable.
// This is the denominator the GGUF path spends against — weights are read into
// the heap, not mapped (mmap is unavailable in the sandbox, and enabling it via
// CreateFileMappingFromApp measured zero benefit; uwp-constraints.md §1).
std::size_t avail_phys_mb() noexcept;

// Per-process video memory (DXGI LOCAL segment). Measured Budget on Series S
// with the package designated Game is 3801 MB (in-app QueryVideoMemoryInfo,
// 2026-07-07 — uwp-constraints.md §7; the older "~768 MB" figure was inferred
// from OOM bracketing and is superseded). CurrentUsage climbing toward the
// model size is direct evidence the DML EP resides on the GPU.
struct GpuMemInfo {
    std::size_t current_mb = 0; // IDXGIAdapter3::QueryVideoMemoryInfo CurrentUsage
    std::size_t budget_mb = 0;  // OS-granted budget for this process
    bool available = false;     // false on non-UWP builds or DXGI failure
};
// The reading gpu_mem_info reports for a query that answered: whole MiB,
// rounded down.
inline GpuMemInfo gpu_mem_info_from_bytes(std::uint64_t budget_bytes,
                                          std::uint64_t usage_bytes) noexcept {
    GpuMemInfo info;
    info.current_mb = static_cast<std::size_t>(usage_bytes / (1024ull * 1024ull));
    info.budget_mb = static_cast<std::size_t>(budget_bytes / (1024ull * 1024ull));
    info.available = true;
    return info;
}
// The local video memory of the first hardware adapter (dxgi_video_memory.h):
// the adapter the d3d12 backend and the probes create their device on, and the
// only adapter on the console.
GpuMemInfo gpu_mem_info() noexcept;

// Pin the process CWD to ApplicationData LocalFolder (UWP only, no-op elsewhere).
// Relative paths — e.g. the ORT enable_profiling prefix — then land in LocalState
// instead of the read-only install root.
void set_cwd_to_local_folder() noexcept;

} // namespace xllama
