// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/d3d12_rms_norm_reference.h"

#include "ggml-cpu.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <doctest/doctest.h>
#include <limits>
#include <memory>
#include <vector>

TEST_CASE("d3d12 RMS norm reference follows pinned ggml CPU arithmetic") {
    constexpr int width = 1536;
    constexpr int rows = 2;
    constexpr float epsilon = 1e-5f;
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({256 * 1024, nullptr, false}), ggml_free);
    REQUIRE(ctx);
    auto* input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
    auto* weight = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    auto* norm = ggml_rms_norm(ctx.get(), input, epsilon);
    auto* result = ggml_mul(ctx.get(), norm, weight);
    auto* graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, result);
    auto* x = ggml_get_data_f32(input);
    auto* w = ggml_get_data_f32(weight);
    for (int i = 0; i < width * rows; ++i)
        x[i] = static_cast<float>(i % 31 - 15) / (i < width ? 8.0f : 8192.0f);
    for (int i = 0; i < width; ++i)
        w[i] = static_cast<float>(i % 17 - 8) / 4.0f;
    constexpr float sentinel = 12345.0f;
    const auto intermediate = ggml_get_data_f32(norm);
    std::fill_n(intermediate, width * rows, sentinel);
    REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS);
    REQUIRE(std::all_of(intermediate, intermediate + width * rows,
                        [](float value) { return value == sentinel; }));
    const auto* expected = ggml_get_data_f32(result);
    std::vector<float> actual(width);
    for (int row = 0; row < rows; ++row) {
        xllama::d3d12_rms_norm_mul_reference(x + row * width, w, actual.data(), width, epsilon,
                                             false);
        CHECK(std::memcmp(actual.data(), expected + row * width, width * sizeof(float)) == 0);
    }
}

TEST_CASE("d3d12 RMS norm reference can apply signed DAZ and FTZ") {
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const float x[] = {1.0f, -tiny};
    const float w[] = {-tiny, 1.0f};
    float out[2]{};
    xllama::d3d12_rms_norm_mul_reference(x, w, out, 2, 1e-5f, false);
    CHECK(out[0] != 0.0f);
    CHECK(out[1] != 0.0f);

    xllama::d3d12_rms_norm_mul_reference(x, w, out, 2, 1e-5f, true);
    for (float value : out) {
        CHECK(value == 0.0f);
        CHECK(std::signbit(value));
    }
}
