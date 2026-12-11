// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_cache_selftest.h"
#include "ggml_d3d12_gpu.h"
#include "ggml_d3d12_internal.h"
#include "warp_device.h"
#include "xllama/ggml_d3d12.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

// On WARP every embedded DXIL blob must create its PSO: a signing or
// compile defect in an optional MMV kernel otherwise degrades silently to
// the CPU ("optional q8_0 pipeline unavailable") and no job fails, so a
// green run would not prove the blobs loaded. Require the full optional
// mask, then dispatch the Q8_0 selftest cases through the backend.
bool require_optional_pipelines() {
    const unsigned ready = xllama::gpu().pipelines.optional_mmv;
    std::printf("optional MMV pipelines ready: 0x%x (all: 0x%x)\n", ready,
                xllama::kD3d12OptionalMmvAll);
    if (ready != xllama::kD3d12OptionalMmvAll) {
        std::fprintf(stderr, "an optional MMV pipeline did not create on WARP\n");
        return false;
    }
    std::vector<xllama::D3d12SelftestRow> rows;
    xllama::run_d3d12_selftest(&rows);
    int q8_0_rows = 0;
    for (const auto& row : rows) {
        if (row.type != "q8_0")
            continue;
        ++q8_0_rows;
        if (!row.ok || !row.d3d12_ran) {
            std::fprintf(stderr, "q8_0 selftest case n=%d k=%d ncols=%d failed: %s\n", row.n, row.k,
                         row.ncols, row.error.c_str());
            return false;
        }
    }
    // The five Q8_0 cases of kSelftestCases (ggml_d3d12_selftest.cpp).
    std::printf("q8_0 selftest rows executed: %d/5\n", q8_0_rows);
    if (q8_0_rows != 5) {
        std::fprintf(stderr, "q8_0 selftest cases were skipped, not executed\n");
        return false;
    }
    return true;
}

} // namespace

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
    if (!require_optional_pipelines())
        return 1;
    const auto row = xllama::run_d3d12_cache_graphs(backend.get());
    std::printf("%s%s", xllama::d3d12_selftest_csv_header(),
                xllama::format_d3d12_selftest_row(row, "windows-warp").c_str());
    return row.ok && row.d3d12_ran ? 0 : 1;
}
