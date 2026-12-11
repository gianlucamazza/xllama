// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "ggml-cpu.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <doctest/doctest.h>
#include <limits>
#include <memory>

TEST_CASE("d3d12 flash reference separates F16 decode and tiled prefill accumulation") {
    constexpr int width = 64;
    constexpr int heads = 2;
    constexpr int keys = 79;

    // Equal scores isolate accumulation and masking from exp and dot-product
    // rounding. At the pinned CPU implementation, one query uses the FP16
    // V accumulator and a tile of 64 queries uses its FP32 accumulator.
    for (const int queries : {1, 64}) {
        CAPTURE(queries);
        const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({1024 * 1024, nullptr, false}), ggml_free);
        REQUIRE(ctx);
        auto* q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, queries, heads);
        auto* k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, width, keys, heads);
        auto* v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, width, keys, heads);
        auto* mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, keys, queries);
        auto* result = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, 0.125f, 0.0f, 0.0f);
        REQUIRE(ggml_prec_set_acc(result, GGML_PREC_F32));
        REQUIRE(result->ne[0] == width);
        REQUIRE(result->ne[1] == heads);
        REQUIRE(result->ne[2] == queries);

        std::fill_n(ggml_get_data_f32(q), width * queries * heads, 0.0f);
        auto* k16 = static_cast<ggml_fp16_t*>(ggml_get_data(k));
        auto* v16 = static_cast<ggml_fp16_t*>(ggml_get_data(v));
        auto* mask16 = static_cast<ggml_fp16_t*>(ggml_get_data(mask));
        std::fill_n(k16, width * keys * heads, ggml_fp32_to_fp16(0.0f));
        for (int h = 0; h < heads; ++h) {
            for (int row = 0; row < keys; ++row) {
                for (int lane = 0; lane < width; ++lane) {
                    const float value =
                        0.3f + h * 0.25f + (lane % 13) * 0.01f + (row % 7) * 0.0007f;
                    v16[(h * keys + row) * width + lane] = ggml_fp32_to_fp16(value);
                }
            }
        }
        const auto visible = [queries](int query) { return queries == 1 ? keys - 1 : query + 8; };
        for (int query = 0; query < queries; ++query) {
            for (int row = 0; row < keys; ++row) {
                const float weight =
                    row < visible(query) ? 0.0f : -std::numeric_limits<float>::infinity();
                mask16[query * keys + row] = ggml_fp32_to_fp16(weight);
            }
        }
        auto* graph = ggml_new_graph_custom(ctx.get(), 16, false);
        ggml_build_forward_expand(graph, result);
        REQUIRE(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS);
        const float* actual = ggml_get_data_f32(result);

        double max_reference_error = 0.0;
        double max_fp32_difference = 0.0;
        for (int query = 0; query < queries; ++query) {
            const int count = visible(query);
            for (int h = 0; h < heads; ++h) {
                for (int lane = 0; lane < width; ++lane) {
                    float sum32 = 0.0f, sum16 = 0.0f;
                    for (int row = 0; row < count; ++row) {
                        const float value = ggml_fp16_to_fp32(v16[(h * keys + row) * width + lane]);
                        sum32 += value;
                        sum16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(sum16 + value));
                    }
                    const float ref32 = sum32 * (1.0f / count);
                    const float reference = queries == 1 ? sum16 * (1.0f / count) : ref32;
                    const float got = actual[(query * heads + h) * width + lane];
                    REQUIRE(std::isfinite(got));
                    max_reference_error = std::max(max_reference_error,
                                                   std::abs(static_cast<double>(got) - reference));
                    max_fp32_difference =
                        std::max(max_fp32_difference, std::abs(static_cast<double>(got) - ref32));
                }
            }
        }
        CHECK(max_reference_error <= 1e-6);
        if (queries == 1)
            CHECK(max_fp32_difference > 1e-4);
    }
}
