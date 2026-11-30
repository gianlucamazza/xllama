// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_cache_selftest.h"
#include "ggml_d3d12_internal.h"
#include "warp_device.h"
#include "xllama/ggml_d3d12.h"

#include <cstdio>
#include <memory>
#include <string>

int main() {
    std::string error;
    const auto device = xllama_test::create_warp_device(&error);
    if (!device || !xllama::ggml_d3d12_set_device({device, nullptr})) {
        std::fprintf(stderr, "WARP device: %s\n", error.c_str());
        return 1;
    }
    if (!xllama::ggml_d3d12_register())
        return 1;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_init_by_name("D3D12", nullptr), ggml_backend_free);
    if (!backend)
        return 1;
    const auto row = xllama::run_d3d12_cache_graphs(backend.get());
    std::printf("%s%s", xllama::d3d12_selftest_csv_header(),
                xllama::format_d3d12_selftest_row(row, "windows-warp").c_str());
    return row.ok && row.d3d12_ran ? 0 : 1;
}
