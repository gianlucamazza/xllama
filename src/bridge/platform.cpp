// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/platform.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
// clang-format off
    #include <windows.h>
    #define PSAPI_VERSION 2
    #include <psapi.h>
#endif
#ifdef XLLAMA_UWP
    #include <unknwn.h>
    #include <winrt/Windows.Storage.h>
    #include <winrt/Windows.System.h>
// clang-format on
    #include "dxgi_video_memory.h"
#endif

namespace xllama {

int detect_threads() noexcept {
    int n = static_cast<int>(std::thread::hardware_concurrency());
    return n > 0 ? n : 4;
}

int detect_threads_llama() noexcept {
#ifdef XLLAMA_UWP
    return std::min(detect_threads(), 6); // ggml livelock at t7/t8 (see platform.h)
#else
    return detect_threads();
#endif
}

void log_output(const char* msg) noexcept {
#ifdef XLLAMA_UWP
    OutputDebugStringA(msg);
    // Also mirror to LocalFolder/xllama.log for post-mortem (bridge errors invisible otherwise).
    static std::mutex s_mtx;
    static FILE* s_fp = []() -> FILE* {
        try {
            auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder();
            std::wstring path = std::wstring(folder.Path().c_str()) + L"\\xllama.log";
            FILE* fp = _wfopen(path.c_str(), L"a");
            if (fp)
                setvbuf(fp, nullptr, _IONBF, 0); // unbuffered: writes survive hard kill
            return fp;
        } catch (...) {
            return nullptr;
        }
    }();
    if (s_fp) {
        std::lock_guard<std::mutex> g(s_mtx);
        std::fputs(msg, s_fp); // _IONBF: no CRT buffer, write reaches kernel directly
    }
#else
    std::fputs(msg, stderr);
#endif
}

void log_output(const std::string& msg) noexcept {
    log_output(msg.c_str());
}

std::size_t peak_working_set_mb() noexcept {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return pmc.PeakWorkingSetSize / (1024 * 1024);
    return 0;
#else
    // Linux host: peak RSS from /proc (VmHWM is in kB). Was a hard 0 before —
    // host coding/campaign benches then reported peak=0MB and looked broken.
    FILE* fp = std::fopen("/proc/self/status", "r");
    if (!fp)
        return 0;
    char line[256];
    std::size_t kb = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "VmHWM:", 6) == 0) {
            kb = static_cast<std::size_t>(std::strtoul(line + 6, nullptr, 10));
            break;
        }
    }
    std::fclose(fp);
    return kb / 1024;
#endif
}

std::size_t working_set_mb() noexcept {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return pmc.WorkingSetSize / (1024 * 1024);
    return 0;
#else
    FILE* fp = std::fopen("/proc/self/status", "r");
    if (!fp)
        return 0;
    char line[256];
    std::size_t kb = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            kb = static_cast<std::size_t>(std::strtoul(line + 6, nullptr, 10));
            break;
        }
    }
    std::fclose(fp);
    return kb / 1024;
#endif
}

std::size_t app_memory_limit_mb() noexcept {
#ifdef XLLAMA_UWP
    try {
        return static_cast<std::size_t>(
            winrt::Windows::System::MemoryManager::AppMemoryUsageLimit() / (1024ull * 1024ull));
    } catch (...) {
        return 0;
    }
#else
    return 0;
#endif
}

std::size_t avail_phys_mb() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms))
        return static_cast<std::size_t>(ms.ullAvailPhys / (1024 * 1024));
    return 0;
#else
    // MemAvailable, not MemFree: the kernel's own estimate of what a new
    // allocation can claim without swapping (includes reclaimable page cache).
    FILE* fp = std::fopen("/proc/meminfo", "r");
    if (!fp)
        return 0;
    char line[256];
    std::size_t kb = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            kb = static_cast<std::size_t>(std::strtoul(line + 13, nullptr, 10));
            break;
        }
    }
    std::fclose(fp);
    return kb / 1024;
#endif
}

GpuMemInfo gpu_mem_info() noexcept {
#ifdef XLLAMA_UWP
    // Adapter cached for process lifetime: gpu_mem_info() is called per phase
    // (pre-load / post-load / post-decode) and must stay cheap. The first call
    // opens it, so callers that must not hold an adapter before DirectML
    // creates its device (run_inference_ort) do not call this earlier.
    static const d3d12c::ComPtr<IDXGIAdapter1> s_adapter = d3d12c::first_hardware_adapter();
    std::uint64_t budget = 0, usage = 0;
    if (!d3d12c::query_local_video_memory(s_adapter.Get(), &budget, &usage))
        return {};
    return gpu_mem_info_from_bytes(budget, usage);
#else
    return {};
#endif
}

void set_cwd_to_local_folder() noexcept {
#ifdef XLLAMA_UWP
    try {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder();
        SetCurrentDirectoryW(folder.Path().c_str());
    } catch (...) {
    }
#endif
}

} // namespace xllama
