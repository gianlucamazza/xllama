// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The d3d12 backend's entry points where there is no D3D12 (not _WIN32).

// Built only with the llama.cpp backend (it links ggml); the ORT-only UWP
// variant compiles this file to nothing.
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/ggml_d3d12.h"

    #include <utility>
    #include <vector>

    #if !defined(_WIN32)

namespace xllama {

bool ggml_d3d12_register() {
    return false;
}

bool ggml_d3d12_flash_decode_ready() {
    return false;
}

bool ggml_d3d12_disabled() {
    return false;
}

ggml_backend_buffer_type_t ggml_d3d12_weights_buft() {
    return nullptr;
}

bool ggml_d3d12_take_stats(D3d12PhaseStats* out) {
    if (out)
        *out = D3d12PhaseStats{};
    return false;
}

D3d12DeviceCapabilities ggml_d3d12_device_capabilities() {
    return {};
}

void run_d3d12_selftest(std::vector<D3d12SelftestRow>* out) {
    if (!out)
        return;
    D3d12SelftestRow r;
    r.type = "-";
    r.error = "d3d12 unavailable on this platform";
    out->push_back(std::move(r));
}

} // namespace xllama

    #endif // !_WIN32

#endif // XLLAMA_USE_LLAMA
