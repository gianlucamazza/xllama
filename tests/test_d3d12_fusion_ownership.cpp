// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/d3d12_fusion_ownership.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <doctest/doctest.h>
#include <memory>

TEST_CASE("d3d12 fusion ownership uses graph nodes despite allocation reuse") {
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free);
    REQUIRE(ctx);
    auto* x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto* bias = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    ggml_set_input(x);
    ggml_set_input(bias);
    auto* activation = ggml_sqr(ctx.get(), x);
    auto* sum = ggml_add(ctx.get(), activation, bias);
    auto* norm = ggml_rms_norm(ctx.get(), sum, 1e-5f);
    auto* scaled = ggml_mul(ctx.get(), norm, bias);
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, scaled);

    SUBCASE("all nodes and consumers belong to the same split") {
        const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(
            ggml_gallocr_new(ggml_backend_cpu_buffer_type()), ggml_gallocr_free);
        REQUIRE(alloc);
        REQUIRE(ggml_gallocr_alloc_graph(alloc.get(), graph));
        REQUIRE(sum->data == activation->data);

        CHECK(xllama::d3d12_can_pair(*graph, {sum, norm, scaled}, sum, norm));
        CHECK(xllama::d3d12_can_pair(*graph, {sum, norm, scaled}, norm, scaled));
        CHECK_FALSE(xllama::d3d12_can_pair(*graph, {sum, scaled}, sum, norm));
        CHECK_FALSE(xllama::d3d12_can_pair(*graph, {sum, norm}, sum, norm));
        CHECK_FALSE(xllama::d3d12_can_pair(*graph, {sum, norm, scaled}, activation, norm));
    }
    SUBCASE("another consumer needs the intermediate norm") {
        auto* consumer = ggml_sqr(ctx.get(), norm);
        ggml_build_forward_expand(graph, consumer);
        CHECK_FALSE(xllama::d3d12_can_pair(*graph, {norm, scaled}, norm, scaled));
        CHECK_FALSE(xllama::d3d12_can_pair(*graph, {norm, scaled, consumer}, norm, scaled));
    }
    SUBCASE("an intermediate graph output must survive") {
        ggml_set_output(norm);
        CHECK_FALSE(xllama::d3d12_can_pair(*graph, {norm, scaled}, norm, scaled));
    }
}
