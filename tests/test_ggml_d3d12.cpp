// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "test_tmpdir.h"
#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include "../src/bridge/d3d12_cache_selftest.h"
#include "xllama/d3d12_quant_cache.h"
#include "xllama/ggml_d3d12.h"
#include "xllama/llama_batch.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "xllama/d3d12_experts.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace xllama;

namespace {

D3d12MatmulDesc decode_desc(ggml_type t, std::int64_t n, std::int64_t k) {
    D3d12MatmulDesc d;
    d.src0_type = t;
    d.ne00 = k;
    d.ne01 = n;
    d.ne10 = k;
    d.ne11 = 1;
    d.src0_in_weight_buffer = true;
    return d;
}

// Max |emulated - reference| / max |reference| for one type and shape, with
// padded activation/output strides. Reference: the CPU backend's own path —
// activations quantized by the vec_dot type's from_float (q8_0 / q8_K), then
// ggml's vec_dot. The kernels must match it, not exact f32 (#312).
double emulate_rel_err(ggml_type t, int n, int k, int ncols, std::size_t x_pad, std::size_t y_pad) {
    std::mt19937 rng(42u + static_cast<unsigned>(n * 7 + k + ncols));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(n) * k);
    for (float& v : wf)
        v = uni(rng);
    const std::size_t row_bytes = ggml_row_size(t, k);
    std::vector<std::uint8_t> q(row_bytes * n + 8); // slack: 2-byte-aligned dword reads
    ggml_quantize_chunk(t, wf.data(), q.data(), 0, n, k, nullptr);

    const std::size_t x_stride = static_cast<std::size_t>(k) + x_pad;
    const std::size_t y_stride = static_cast<std::size_t>(n) + y_pad;
    std::vector<float> x(x_stride * ncols, 1e30f); // padding must never be read
    for (int c = 0; c < ncols; ++c)
        for (int i = 0; i < k; ++i)
            x[c * x_stride + i] = uni(rng);
    std::vector<float> y(y_stride * ncols, -7.f);
    d3d12_mmv_emulate(t, q.data(), row_bytes, x.data(), x_stride, y.data(), y_stride, n, k, ncols);

    ggml_cpu_init(); // fp16 tables used by the CPU vec_dot kernels
    const auto* wt = ggml_get_type_traits_cpu(t);
    const auto* xt = ggml_get_type_traits_cpu(wt->vec_dot_type);
    std::vector<std::uint8_t> xq(ggml_row_size(wt->vec_dot_type, k));
    double max_ref = 0.0, max_diff = 0.0;
    for (int c = 0; c < ncols; ++c) {
        xt->from_float(x.data() + c * x_stride, xq.data(), k);
        for (int r = 0; r < n; ++r) {
            float ref = 0.f;
            wt->vec_dot(k, &ref, 0, q.data() + r * row_bytes, 0, xq.data(), 0, 1);
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref)));
            max_diff =
                std::max(max_diff, std::fabs(static_cast<double>(ref) - y[c * y_stride + r]));
        }
    }
    // Output padding untouched.
    for (int c = 0; c < ncols; ++c)
        for (std::size_t p = n; p < y_stride; ++p)
            if (y[c * y_stride + p] != -7.f)
                return 1e9;
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

} // namespace

TEST_CASE("ggml_d3d12: weight types") {
    CHECK(d3d12_weight_type_supported(GGML_TYPE_Q4_0));
    CHECK(d3d12_weight_type_supported(GGML_TYPE_Q4_K));
    CHECK(d3d12_weight_type_supported(GGML_TYPE_Q6_K));
    CHECK(d3d12_weight_type_supported(GGML_TYPE_Q5_K));
    CHECK(d3d12_weight_type_supported(GGML_TYPE_IQ4_XS));
    CHECK(d3d12_weight_type_supported(GGML_TYPE_IQ3_XXS));
    CHECK(d3d12_weight_type_supported(GGML_TYPE_Q8_0));
    CHECK_FALSE(d3d12_weight_type_supported(GGML_TYPE_IQ2_XXS));
    CHECK_FALSE(d3d12_weight_type_supported(GGML_TYPE_F16));
    CHECK_FALSE(d3d12_weight_type_supported(GGML_TYPE_F32));
}

TEST_CASE("ggml_d3d12: supports_op rules for MUL_MAT") {
    D3d12MatmulDesc d = decode_desc(GGML_TYPE_Q4_K, 2048, 2048);
    CHECK(d3d12_mm_supported(d));
    CHECK(d3d12_mm_supported(decode_desc(GGML_TYPE_Q5_K, 2048, 2048)));
    CHECK(d3d12_mm_supported(decode_desc(GGML_TYPE_IQ4_XS, 2048, 2048)));
    CHECK(d3d12_mm_supported(decode_desc(GGML_TYPE_IQ3_XXS, 2048, 2048)));
    CHECK(d3d12_mm_supported(decode_desc(GGML_TYPE_Q8_0, 2048, 2048)));

    // The buft probe: a weight still in D3D12_Host is refused, so llama.cpp
    // moves on to D3D12_Weights.
    D3d12MatmulDesc host = d;
    host.src0_in_weight_buffer = false;
    CHECK_FALSE(d3d12_mm_supported(host));

    D3d12MatmulDesc prefill = d; // the loader probes with 512 columns
    prefill.ne11 = 512;
    CHECK(d3d12_mm_supported(prefill));
    D3d12MatmulDesc empty = d; // zero output rows in this ubatch
    empty.ne11 = 0;
    CHECK(d3d12_mm_supported(empty));

    D3d12MatmulDesc t = d;
    t.src0_type = GGML_TYPE_Q5_0; // a weight type the backend does not run
    CHECK_FALSE(d3d12_mm_supported(t));
    t = d;
    t.src1_type = GGML_TYPE_F16;
    CHECK_FALSE(d3d12_mm_supported(t));
    t = d;
    t.dst_type = GGML_TYPE_F16;
    CHECK_FALSE(d3d12_mm_supported(t));
    t = d;
    t.ne00 = t.ne10 = 2080; // not a multiple of 256
    CHECK_FALSE(d3d12_mm_supported(t));
    t = d;
    t.ne10 = 1024; // K mismatch
    CHECK_FALSE(d3d12_mm_supported(t));
    t = d;
    t.ne12 = 4; // batched attention-style matmul
    CHECK_FALSE(d3d12_mm_supported(t));
    t = d;
    t.ne02 = 2; // 3-D weight
    CHECK_FALSE(d3d12_mm_supported(t));
    t = d;
    t.src1_contiguous = false;
    CHECK_FALSE(d3d12_mm_supported(t));
    t = d;
    t.src0_contiguous = false;
    CHECK_FALSE(d3d12_mm_supported(t));

    // Coder-3B tied lm_head: 151936 rows → 37984 groups, inside the limit.
    CHECK(d3d12_mm_supported(decode_desc(GGML_TYPE_Q6_K, 151936, 2048)));
    CHECK_FALSE(d3d12_mm_supported(decode_desc(GGML_TYPE_Q6_K, 4 * 65536, 2048)));
}

TEST_CASE("ggml_d3d12: optional MMV pipelines fall back per type") {
    D3d12MatmulDesc q40 = decode_desc(GGML_TYPE_Q4_0, 2048, 2048);
    D3d12MatmulDesc q5 = decode_desc(GGML_TYPE_Q5_K, 2048, 2048);
    D3d12MatmulDesc iq4 = decode_desc(GGML_TYPE_IQ4_XS, 2048, 2048);
    D3d12MatmulDesc iq3 = decode_desc(GGML_TYPE_IQ3_XXS, 2048, 2048);
    D3d12MatmulDesc q8 = decode_desc(GGML_TYPE_Q8_0, 2048, 2048);
    CHECK(d3d12_optional_mmv_bit(GGML_TYPE_Q4_0) == 0);
    CHECK(d3d12_optional_mmv_bit(GGML_TYPE_Q4_K) == 0);
    CHECK(d3d12_optional_mmv_bit(GGML_TYPE_Q6_K) == 0);
    // A failed Q5_K PSO must not refuse Q4_0 / Q4_K / Q6_K.
    CHECK(d3d12_mm_supported(q40, 0));
    CHECK(d3d12_mm_supported(decode_desc(GGML_TYPE_Q4_K, 2048, 2048), 0));
    CHECK(d3d12_mm_supported(decode_desc(GGML_TYPE_Q6_K, 2048, 2048), 0));
    CHECK_FALSE(d3d12_mm_supported(q5, 0));
    CHECK_FALSE(d3d12_mm_supported(iq4, 0));
    CHECK_FALSE(d3d12_mm_supported(iq3, 0));
    CHECK(d3d12_mm_supported(q5, kD3d12OptionalMmvQ5K));
    CHECK_FALSE(d3d12_mm_supported(iq3, kD3d12OptionalMmvQ5K));
    CHECK(d3d12_mm_supported(iq4, kD3d12OptionalMmvIq4Xs));
    CHECK(d3d12_mm_supported(iq3, kD3d12OptionalMmvIq3Xxs));
    CHECK(d3d12_mm_supported(q5, kD3d12OptionalMmvAll));
    CHECK(d3d12_mm_supported(iq3)); // default: every optional pipeline present
    // Q8_0's control (PR A0): its own optional bit gates it. Without the bit
    // Q8_0 stays on the CPU and no other type's placement moves; with it, only
    // Q8_0 joins. This is what keeps #753 C0's knob-off identity intact for
    // non-Q8_0 models.
    CHECK(d3d12_optional_mmv_bit(GGML_TYPE_Q8_0) == kD3d12OptionalMmvQ80);
    CHECK_FALSE(d3d12_mm_supported(q8, 0));
    CHECK_FALSE(d3d12_mm_supported(q8, kD3d12OptionalMmvQ5K));
    CHECK(d3d12_mm_supported(q8, kD3d12OptionalMmvQ80));
    CHECK(d3d12_mm_supported(q8, kD3d12OptionalMmvAll));
    CHECK(d3d12_mm_supported(q8));
    CHECK_FALSE(d3d12_optional_mmv_ready(GGML_TYPE_Q8_0, 0));
    CHECK(d3d12_optional_mmv_ready(GGML_TYPE_Q8_0, kD3d12OptionalMmvQ80));
}

TEST_CASE("ggml_d3d12: 3x256 IQ3_XXS is correctness-only for the speed gate") {
    CHECK_FALSE(d3d12_selftest_speed_gated("iq3_xxs", 3, 256, 1));
    CHECK(d3d12_selftest_speed_gated("iq3_xxs", 2048, 2048, 1));
    CHECK_FALSE(d3d12_selftest_speed_gated("q4_0", 2048, 2048, 512)); // prefill
    CHECK(d3d12_selftest_speed_gated("q4_0", 2048, 2048, 1));
}

TEST_CASE("ggml_d3d12: IQ3_XXS uses a measured 55 GB/s floor; other types stay at 100") {
    CHECK(d3d12_selftest_decode_min_gbs("q4_0") == kD3d12SelftestDecodeMinGbs);
    CHECK(d3d12_selftest_decode_min_gbs("q4_k") == 100.0);
    CHECK(d3d12_selftest_decode_min_gbs("q6_k") == 100.0);
    CHECK(d3d12_selftest_decode_min_gbs("q5_k") == 100.0);
    CHECK(d3d12_selftest_decode_min_gbs("iq4_xs") == kD3d12SelftestDecodeMinGbs);
    CHECK(d3d12_selftest_decode_min_gbs("iq3_xxs") == kD3d12SelftestIq3XxsDecodeMinGbs);
    CHECK(kD3d12SelftestIq3XxsDecodeMinGbs == 55.0);
}

TEST_CASE("ggml_d3d12: GPU activation quantize dispatch (ADR 0017)") {
    // q8_0: one thread per pair of 32-blocks, 64 threads per group.
    auto d = d3d12_quant_dispatch(GGML_TYPE_Q8_0, 2048, 3);
    CHECK(d.ok);
    CHECK(d.nblocks == 64);
    CHECK(d.units == 32);
    CHECK(d.groups_x == 1);
    CHECK(d.groups_y == 3);
    d = d3d12_quant_dispatch(GGML_TYPE_Q8_0, 11008, 1); // 344 blocks, 172 pairs
    CHECK(d.ok);
    CHECK(d.units == 172);
    CHECK(d.groups_x == 3);
    // q8_K: one 32-thread group per 256-block.
    d = d3d12_quant_dispatch(GGML_TYPE_Q8_K, 11008, 512);
    CHECK(d.ok);
    CHECK(d.nblocks == 43);
    CHECK(d.units == 43);
    CHECK(d.groups_x == 43);
    CHECK(d.groups_y == 512);
    // No columns: nothing to run, still a valid shape.
    d = d3d12_quant_dispatch(GGML_TYPE_Q8_K, 256, 0);
    CHECK(d.ok);
    CHECK(d.groups_y == 0);
    // Shapes and types the kernel does not take.
    CHECK_FALSE(d3d12_quant_dispatch(GGML_TYPE_Q8_0, 32, 1).ok); // a single block has no pair
    CHECK_FALSE(d3d12_quant_dispatch(GGML_TYPE_Q8_0, 96, 1).ok);
    CHECK_FALSE(d3d12_quant_dispatch(GGML_TYPE_Q8_K, 128, 1).ok);
    CHECK_FALSE(d3d12_quant_dispatch(GGML_TYPE_Q8_K, 0, 1).ok);
    CHECK_FALSE(d3d12_quant_dispatch(GGML_TYPE_Q8_K, 256, -1).ok);
    CHECK_FALSE(d3d12_quant_dispatch(GGML_TYPE_F32, 256, 1).ok);
    CHECK_FALSE(d3d12_quant_dispatch(GGML_TYPE_Q8_K, 256, 65536).ok); // group limit
    CHECK_FALSE(d3d12_quant_dispatch(GGML_TYPE_Q8_K, 256LL * 65536, 1).ok);
    // Prefill only: a decode column keeps the CPU quantize.
    CHECK_FALSE(d3d12_gpu_quant_applies(1));
    CHECK(d3d12_gpu_quant_applies(2));
    CHECK(d3d12_gpu_quant_applies(512));
    // Every K a d3d12 MUL_MAT accepts (K % 256 == 0) is a valid q8_0 and q8_K shape.
    for (const std::int64_t k : {256, 512, 1536, 2048, 4096, 8960, 11008})
        CHECK((d3d12_quant_dispatch(GGML_TYPE_Q8_0, k, 1).ok &&
               d3d12_quant_dispatch(GGML_TYPE_Q8_K, k, 1).ok) == (k % 256 == 0));
}

TEST_CASE("ggml_d3d12: dispatch planner") {
    D3d12Dispatch d = d3d12_mm_dispatch(2048, 1);
    CHECK(d.ok);
    CHECK(d.groups_x == 512);
    CHECK(d.groups_y == 1);
    d = d3d12_mm_dispatch(6, 512);
    CHECK(d.groups_x == 2);
    CHECK(d.groups_y == 512);
    CHECK(d3d12_mm_dispatch(4 * 65535, 1).ok);
    CHECK_FALSE(d3d12_mm_dispatch(4 * 65535 + 1, 1).ok);
    CHECK_FALSE(d3d12_mm_dispatch(256, 65536).ok);
    CHECK_FALSE(d3d12_mm_dispatch(0, 1).ok);
    // A ubatch with no output rows leaves the last layer's FFN with zero
    // columns (llama.cpp gathers the output rows first). Refusing it sent the
    // matmul to the CPU, which cannot read D3D12_Weights: the scheduler copied
    // the weights instead (validate genroom timed out, CI 1.6.0.1155).
    d = d3d12_mm_dispatch(2048, 0);
    CHECK(d.ok);
    CHECK(d.groups_y == 0); // nothing to dispatch
    // #778 four-column tiles, partial final tile included.
    for (const auto cols : {2, 3, 4, 5, 9}) {
        d = d3d12_mm_dispatch(5, cols, 4);
        REQUIRE(d.ok);
        CHECK(d.groups_x == 2);
        CHECK(d.groups_y == static_cast<unsigned>((cols + 3) / 4));
    }
    CHECK(d3d12_mm_dispatch(5, 4 * 65535, 4).ok);
    CHECK_FALSE(d3d12_mm_dispatch(5, 4 * 65535 + 1, 4).ok);
    CHECK_FALSE(d3d12_mm_dispatch(5, 3, 2).ok); // only 1, 4 and 8 have kernels
    CHECK_FALSE(d3d12_mm_dispatch(5, 3, 16).ok);
    for (int cols = 0; cols <= 513; ++cols) {
        const auto d8 = d3d12_mm_dispatch(5, cols, 8);
        REQUIRE(d8.ok);
        CHECK(d8.groups_x == (cols == 0 ? 0u : 2u));
        CHECK(d8.groups_y == static_cast<unsigned>((cols + 7) / 8));
    }
    CHECK(d3d12_mm_dispatch(5, 8 * 65535, 8).ok);
    CHECK_FALSE(d3d12_mm_dispatch(5, 8 * 65535 + 1, 8).ok);
    CHECK_FALSE(d3d12_mm_dispatch(std::numeric_limits<std::int64_t>::max(), 1, 4).ok);
    CHECK_FALSE(d3d12_mm_dispatch(5, std::numeric_limits<std::int64_t>::max(), 4).ok);
}

TEST_CASE("ggml_d3d12: four-column prefill needs an explicit knob, a batch and a c4 kernel") {
    CHECK(d3d12_prefill_columns("4") == 4);
    CHECK(d3d12_prefill_columns(" \t4\r\n") == 4);
    for (const auto* config : {"", "1", "0", "2", "-4", "44", "4garbage", "4\n1",
                               "99999999999999999999999999", "88", "8x", "48", "16", "-8", "8 4"})
        CHECK(d3d12_prefill_columns(config) == 1);
    CHECK(d3d12_prefill_columns(std::string_view("4\0", 2)) == 1);
    CHECK(d3d12_prefill_columns("8") == 8);
    CHECK(d3d12_prefill_columns(" \t8\r\n") == 8);

    for (const auto t : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        CHECK(d3d12_mm_columns_per_group(t, 2, 4) == 4);
        CHECK(d3d12_mm_columns_per_group(t, 512, 4) == 4);
        CHECK(d3d12_mm_columns_per_group(t, 1, 4) == 1);   // decode keeps its kernel
        CHECK(d3d12_mm_columns_per_group(t, 0, 4) == 1);   // empty ubatch
        CHECK(d3d12_mm_columns_per_group(t, 512, 1) == 1); // knob off
    }
    for (const auto t : {GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS})
        CHECK(d3d12_mm_columns_per_group(t, 512, 4) == 1); // no four-column kernel
}

TEST_CASE("ggml_d3d12: the knob at 8 adds an eight-column tile for Q4_0 batches of 8 or more") {
    for (int cols = 0; cols <= 513; ++cols) {
        const int small = cols > 1 ? 4 : 1;
        CHECK(d3d12_mm_columns_per_group(GGML_TYPE_Q4_0, cols, 8) == (cols >= 8 ? 8 : small));
        // The K quants have no eight-column kernel: 8 means 4 for them.
        CHECK(d3d12_mm_columns_per_group(GGML_TYPE_Q4_K, cols, 8) == small);
        CHECK(d3d12_mm_columns_per_group(GGML_TYPE_Q6_K, cols, 8) == small);
        for (const auto t : {GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q8_0})
            CHECK(d3d12_mm_columns_per_group(t, cols, 8) == 1);
        // The knob at 4 never selects it, and off is off.
        CHECK(d3d12_mm_columns_per_group(GGML_TYPE_Q4_0, cols, 4) == small);
        CHECK(d3d12_mm_columns_per_group(GGML_TYPE_Q4_0, cols, 1) == 1);
    }
}

// The claim the console identity control of the eight-column kernel rests on:
// its loads, its biased-nibble dot and its shared reduction give the bits of
// the single-column kernel, on full tiles and on row and column tails.
TEST_CASE("ggml_d3d12: eight-column Q4_0 twin equals the single-column emulation bit for bit") {
    struct Shape {
        int n, k, ncols;
    };
    for (const Shape c : {Shape{5, 256, 8}, Shape{5, 256, 9}, Shape{5, 256, 15}, Shape{5, 256, 17},
                          Shape{4, 512, 16}, Shape{1, 256, 8}, Shape{7, 2048, 11},
                          Shape{5, 4096, 8}, Shape{5, 4096, 15}, Shape{5, 4352, 17}}) {
        CAPTURE(c.n);
        CAPTURE(c.k);
        CAPTURE(c.ncols);
        std::mt19937 rng(778u + static_cast<unsigned>(c.n * 13 + c.k + c.ncols));
        std::uniform_real_distribution<float> uni(-1.f, 1.f);
        std::vector<float> wf(static_cast<std::size_t>(c.n) * c.k);
        for (float& v : wf)
            v = uni(rng);
        const std::size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_0, c.k);
        const std::size_t w_bytes = row_bytes * c.n;
        std::vector<std::uint8_t> q(w_bytes + 8); // slack for the single-column twin's loads
        ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), q.data(), 0, c.n, c.k, nullptr);
        const std::size_t x_stride = static_cast<std::size_t>(c.k) + 3;
        const std::size_t y_stride = static_cast<std::size_t>(c.n) + 2;
        std::vector<float> x(x_stride * c.ncols, 1e30f); // padding must never be read
        for (int col = 0; col < c.ncols; ++col)
            for (int i = 0; i < c.k; ++i)
                x[col * x_stride + i] = uni(rng);

        std::vector<float> one(y_stride * c.ncols, -7.f), eight(y_stride * c.ncols, -7.f);
        d3d12_mmv_emulate(GGML_TYPE_Q4_0, q.data(), row_bytes, x.data(), x_stride, one.data(),
                          y_stride, c.n, c.k, c.ncols);
        std::size_t w_end = 0, xq_end = 0;
        xllama::d3d12_mmv_q4_0_c8_emulate(q.data(), w_bytes, row_bytes, x.data(), x_stride,
                                          eight.data(), y_stride, c.n, c.k, c.ncols, &w_end,
                                          &xq_end);
        // Every output, and the padding between output columns, bit for bit.
        CHECK(std::memcmp(one.data(), eight.data(), one.size() * sizeof(float)) == 0);
        // Reads end at most 2 bytes past each buffer, as the existing kernels'
        // unaligned loads do; the weight buffer is padded for it
        // (weights_alloc_size), and the tail must not grow with this kernel.
        CHECK(w_end >= w_bytes);
        CHECK(w_end <= w_bytes + 2);
        const std::size_t xq_bytes = ggml_row_size(GGML_TYPE_Q8_0, c.k) * c.ncols;
        CHECK(xq_end >= xq_bytes);
        CHECK(xq_end <= xq_bytes + 2);
    }
}

TEST_CASE("ggml_d3d12: kernel width follows K (D2a runs 1 and 2)") {
    CHECK(d3d12_mm_threads(1024) == 64); // lm_head of LFM2.5-350M
    CHECK(d3d12_mm_threads(2048) == 64); // most projections
    CHECK(d3d12_mm_threads(3840) == 64);
    CHECK(d3d12_mm_threads(4096) == 128);  // first width with 16 chunks
    CHECK(d3d12_mm_threads(8192) == 128);  // LFM2.5-1.2B ffn_down
    CHECK(d3d12_mm_threads(11008) == 128); // Coder-3B ffn_down
}

TEST_CASE("ggml_d3d12: kernel emulation matches the CPU backend (q8 activations)") {
    struct Case {
        ggml_type t;
        int n, k;
    };
    const Case cases[] = {
        {GGML_TYPE_Q4_0, 13, 1024},
        {GGML_TYPE_Q4_K, 13, 1024},
        {GGML_TYPE_Q6_K, 13, 1024},
        {GGML_TYPE_Q5_K, 13, 1024},
        {GGML_TYPE_IQ4_XS, 13, 1024},
        {GGML_TYPE_IQ3_XXS, 13, 1024},
        {GGML_TYPE_Q8_0, 13, 1024},
        // 9 super-blocks: 1890-byte rows, odd rows start 2-byte aligned.
        {GGML_TYPE_Q6_K, 6, 2304},
        // Coder-3B ffn_down width: 43 super-blocks, 9030-byte rows.
        {GGML_TYPE_Q6_K, 3, 11008},
        {GGML_TYPE_Q4_0, 5, 2304},
        {GGML_TYPE_Q5_K, 5, 2304},
        // One IQ3_XXS super-block: 98-byte rows, 2-byte aligned.
        {GGML_TYPE_IQ3_XXS, 6, 256},
        // Q8_0: 34-byte blocks put odd blocks on 2-byte boundaries inside every
        // row (the ld128 funnel path); 2304 = 9 chunks, 256 = one chunk.
        {GGML_TYPE_Q8_0, 5, 2304},
        {GGML_TYPE_Q8_0, 6, 256},
    };
    for (const auto& c : cases) {
        CAPTURE(ggml_type_name(c.t));
        CAPTURE(c.k);
        CHECK(emulate_rel_err(c.t, c.n, c.k, 1, 0, 0) <= kD3d12SelftestRelTol);
        CHECK(emulate_rel_err(c.t, c.n, c.k, 7, 12, 3) <= kD3d12SelftestRelTol);
    }
    CHECK(ggml_row_size(GGML_TYPE_Q6_K, 11008) % 4 == 2); // the case the ld32 trick covers
    CHECK(ggml_row_size(GGML_TYPE_IQ3_XXS, 256) % 4 == 2);
}

TEST_CASE("ggml_d3d12: Q8_0 emulation matches the float64 dequantized product") {
    // The check-matmul-reference.py pattern on the host: the reference is
    // dequantize(W) @ dequantize(q8_0(x)) accumulated in float64 from the very
    // blocks the emulation consumes, so only float summation order separates
    // them. ADR 0010's declared kernel limit (NMSE 1e-7) is the gate; the
    // integer dot itself is exact and is also checked block by block below.
    CHECK(d3d12_activation_type(GGML_TYPE_Q8_0) == GGML_TYPE_Q8_0);
    struct Case {
        int n, k, ncols;
    };
    const Case cases[] = {{13, 1024, 1}, {5, 2304, 7}, {6, 256, 3}};
    for (const auto& c : cases) {
        CAPTURE(c.k);
        std::mt19937 rng(7u + static_cast<unsigned>(c.n * 13 + c.k + c.ncols));
        std::uniform_real_distribution<float> uni(-1.f, 1.f);
        std::vector<float> wf(static_cast<std::size_t>(c.n) * c.k);
        for (float& v : wf)
            v = uni(rng);
        const std::size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, c.k);
        std::vector<std::uint8_t> q(row_bytes * c.n + 8); // slack: 2-byte-aligned dword reads
        ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), q.data(), 0, c.n, c.k, nullptr);
        std::vector<float> x(static_cast<std::size_t>(c.k) * c.ncols);
        for (float& v : x)
            v = uni(rng);
        std::vector<float> y(static_cast<std::size_t>(c.n) * c.ncols, -7.f);
        d3d12_mmv_emulate(GGML_TYPE_Q8_0, q.data(), row_bytes, x.data(), c.k, y.data(), c.n, c.n,
                          c.k, c.ncols);

        ggml_cpu_init(); // fp16 tables
        const auto* xt = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        std::vector<std::uint8_t> xq(ggml_row_size(GGML_TYPE_Q8_0, c.k));
        const int nblocks = c.k / 32;
        double num = 0.0, den = 0.0;
        for (int col = 0; col < c.ncols; ++col) {
            xt->from_float(x.data() + static_cast<std::size_t>(col) * c.k, xq.data(), c.k);
            for (int r = 0; r < c.n; ++r) {
                const std::uint8_t* wrow = q.data() + static_cast<std::size_t>(r) * row_bytes;
                double ref = 0.0;
                for (int b = 0; b < nblocks; ++b) {
                    const std::uint8_t* wb = wrow + b * 34;
                    const std::uint8_t* xb = xq.data() + b * 34;
                    ggml_fp16_t dw, dx;
                    std::memcpy(&dw, wb, 2);
                    std::memcpy(&dx, xb, 2);
                    std::int32_t s = 0;
                    for (int i = 0; i < 32; ++i)
                        s += static_cast<std::int32_t>(static_cast<std::int8_t>(wb[2 + i])) *
                             static_cast<std::int32_t>(static_cast<std::int8_t>(xb[2 + i]));
                    ref += static_cast<double>(ggml_fp16_to_fp32(dw)) *
                           static_cast<double>(ggml_fp16_to_fp32(dx)) * static_cast<double>(s);
                }
                const double diff =
                    static_cast<double>(y[static_cast<std::size_t>(col) * c.n + r]) - ref;
                num += diff * diff;
                den += ref * ref;
            }
        }
        const double nmse = den > 0.0 ? num / den : num;
        CAPTURE(nmse);
        CHECK(nmse <= 1e-7);
    }
}

TEST_CASE("ggml_d3d12: selftest CSV and non-Windows behaviour") {
    D3d12SelftestRow r;
    r.type = "q6_k";
    r.n = 2048;
    r.k = 11008;
    r.ncols = 1;
    r.error = "a,b";
    const std::string line = format_d3d12_selftest_row(r, "host");
    int commas = 0, hcommas = 0;
    for (char ch : line)
        commas += ch == ',' ? 1 : 0;
    for (const char* p = d3d12_selftest_csv_header(); *p; ++p)
        hcommas += *p == ',' ? 1 : 0;
    CHECK(commas == hcommas);
#if !defined(_WIN32)
    CHECK_FALSE(ggml_d3d12_register());
    std::vector<D3d12SelftestRow> rows;
    run_d3d12_selftest(&rows);
    REQUIRE(rows.size() == 1);
    CHECK_FALSE(rows[0].d3d12_ran);
    CHECK_FALSE(rows[0].error.empty());
#endif
}

namespace {
std::uint32_t f32_bits(float v) {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}
} // namespace

TEST_CASE("ggml_d3d12: DAZ+FTZ F32 add reference") {
    const float dm = std::numeric_limits<float>::denorm_min();
    const float fmin = std::numeric_limits<float>::min(); // smallest normal, 0x00800000
    // Both inputs subnormal: zeros of the same sign.
    CHECK(f32_bits(d3d12_add_f32_daz_ftz(dm, dm)) == 0x00000000u);
    CHECK(f32_bits(d3d12_add_f32_daz_ftz(-dm, -dm)) == 0x80000000u);
    CHECK(f32_bits(dm + dm) == 0x00000002u); // the exact sum it replaces
    // Normal near FLT_MIN plus a subnormal: DAZ drops the subnormal.
    CHECK(f32_bits(fmin + dm) == 0x00800001u);
    CHECK(f32_bits(d3d12_add_f32_daz_ftz(fmin, dm)) == 0x00800000u);
    CHECK(f32_bits(d3d12_add_f32_daz_ftz(-fmin, -dm)) == 0x80800000u);
    // Two normals with a subnormal sum: FTZ keeps the sign.
    CHECK(std::fpclassify(1.5f * fmin - fmin) == FP_SUBNORMAL);
    CHECK(f32_bits(d3d12_add_f32_daz_ftz(1.5f * fmin, -fmin)) == 0x00000000u);
    CHECK(f32_bits(d3d12_add_f32_daz_ftz(-1.5f * fmin, fmin)) == 0x80000000u);
    // No subnormal anywhere: the exact IEEE sum, signed zeros and ties included.
    for (const auto [x, y] : {std::pair<float, float>{1.0f, 0x1p-24f},
                              {std::nextafter(1.0f, 2.0f), 0x1p-24f},
                              {-0.0f, -0.0f},
                              {-0.0f, 0.0f},
                              {fmin, fmin},
                              {-4.5f, 1.25f}})
        CHECK(f32_bits(d3d12_add_f32_daz_ftz(x, y)) == f32_bits(x + y));
}

TEST_CASE("ggml_d3d12: F32 view matches ggml-cpu or DAZ+FTZ per element, padding exact") {
    // The bias ADD case layout: two columns, stride 133, view offset 1, width 129.
    constexpr std::size_t stride = 133, offset = 1, width = 129, count = 2 * stride;
    const float dm = std::numeric_limits<float>::denorm_min();
    std::vector<float> exact(count, -4095.0f), ftz, actual;
    exact[4] = dm + dm; // column 0, x[3] + bias[3]
    exact[5] = 2.5f;
    ftz = exact;
    ftz[4] = 0.0f;
    const auto match = [&] {
        return d3d12_match_f32_exact_or_ftz(actual.data(), exact.data(), ftz.data(), count, stride,
                                            offset, width);
    };
    actual = exact; // WARP: exact everywhere
    auto m = match();
    CHECK(m.ok);
    CHECK_FALSE(m.ftz);
    CHECK(m.first_mismatch.empty());
    actual[4] = 0.0f; // the Series S flush
    m = match();
    CHECK(m.ok);
    CHECK(m.ftz);
    // A value equal to neither reference fails, inside the view.
    actual[5] = 2.75f;
    m = match();
    CHECK_FALSE(m.ok);
    CHECK_FALSE(m.ftz);
    CHECK(m.first_mismatch == "i=5 col=0 elem=4 expected=0x40200000 ftz=0x40200000 got=0x40300000");
    // -0.0 against +0.0 is a difference.
    actual = exact;
    actual[stride + offset] = -0.0f;
    exact[stride + offset] = ftz[stride + offset] = 0.0f;
    CHECK(match().first_mismatch == "i=134 col=1 elem=0 expected=0x00000000 ftz=0x00000000 "
                                    "got=0x80000000");
    // A write into the padding fails, after the view and before it.
    actual = exact;
    actual[offset + width] = 1.0f;
    m = match();
    CHECK_FALSE(m.ok);
    CHECK(m.first_mismatch == "i=130 col=0 pad=130 expected=0xc57ff000 ftz=0xc57ff000 "
                              "got=0x3f800000");
    actual = exact;
    actual[stride] = 0.0f;
    m = match();
    CHECK_FALSE(m.ok);
    CHECK(m.first_mismatch.rfind("i=133 col=1 pad=0 ", 0) == 0);
    CHECK(m.first_mismatch.find(',') == std::string::npos);
}

TEST_CASE("ggml_d3d12: capability JSON preserves absent queries, false and zero") {
    using nlohmann::json;
    D3d12DeviceCapabilities caps;
    const auto empty = json::parse(format_d3d12_capabilities_json(caps));
    CHECK(empty.at("schema_version") == 4);
    CHECK(empty.at("backend_ready") == false);
    for (const char* field : {"device_created",
                              "adapter_luid",
                              "software_adapter",
                              "feature_level_through_12_1",
                              "shader_model_through_6_4",
                              "shader_model_highest",
                              "uma",
                              "cache_coherent_uma",
                              "wave_ops",
                              "wave_lane_count_min",
                              "wave_lane_count_max",
                              "native_16bit_shader_ops",
                              "local_budget_bytes",
                              "local_usage_bytes",
                              "resource_binding_tier",
                              "resource_heap_tier",
                              "root_signature_query_hresult",
                              "root_signature_through_1_1",
                              "copy_queue_timestamp_queries_supported",
                              "backend_timestamp_resources_ready"})
        CHECK(empty.at(field).is_null());
    for (const char* queue : {"direct_queue"})
        for (const char* field : {"created", "create_hresult", "timestamp_frequency_hresult",
                                  "timestamp_frequency_hz", "device_removed_reason_hresult"})
            CHECK(empty.at(queue).at(field).is_null());
#if !defined(_WIN32)
    CHECK(json::parse(format_d3d12_capabilities_json(ggml_d3d12_device_capabilities())) == empty);
#endif
    caps.device_created = true;
    caps.adapter_luid = "00000001:00000002";
    caps.software_adapter = false;
    caps.feature_level_through_12_1 = "11.0";
    caps.shader_model_through_6_4 = "6.4";
    caps.shader_model_highest = "6.7"; // what the runtime returned, not clamped (E9)
    caps.uma = true;
    caps.cache_coherent_uma = false;
    caps.wave_ops = false;
    caps.wave_lane_count_min = caps.wave_lane_count_max = 0;
    caps.local_budget_bytes = 8ULL << 30;
    caps.local_usage_bytes = 0;
    const auto report = json::parse(format_d3d12_capabilities_json(caps));
    CHECK(report.at("device_created") == true);
    CHECK(report.at("backend_ready") == false);
    CHECK(report.at("adapter_luid") == "00000001:00000002");
    CHECK(report.at("software_adapter") == false);
    CHECK(report.at("feature_level_through_12_1") == "11.0");
    CHECK(report.at("shader_model_through_6_4") == "6.4");
    CHECK(report.at("shader_model_highest") == "6.7");
    CHECK(report.at("uma") == true);
    CHECK(report.at("cache_coherent_uma") == false);
    CHECK(report.at("wave_ops") == false);
    CHECK(report.at("wave_lane_count_min") == 0);
    CHECK(report.at("wave_lane_count_max") == 0);
    CHECK(report.at("native_16bit_shader_ops").is_null());
    CHECK(report.at("local_budget_bytes") == (8ULL << 30));
    CHECK(report.at("local_usage_bytes") == 0);
}

TEST_CASE("ggml_d3d12: capability JSON reports the backend queue only and the root signature "
          "fallback") {
    D3d12DeviceCapabilities caps;
    caps.resource_binding_tier = 2;
    caps.resource_heap_tier = 1;
    caps.root_signature_query_hresult = 0x80070057u;
    caps.root_signature_through_1_1 = "1.0";
    caps.copy_queue_timestamp_queries_supported = false;
    caps.backend_timestamp_resources_ready = true;
    caps.direct_queue = {true, 0, 0, 10000000, 0};
    const auto report = nlohmann::json::parse(format_d3d12_capabilities_json(caps));
    CHECK(report.at("resource_binding_tier") == 2);
    CHECK(report.at("resource_heap_tier") == 1);
    CHECK(report.at("root_signature_query_hresult") == 0x80070057u);
    CHECK(report.at("root_signature_through_1_1") == "1.0");
    CHECK(report.at("copy_queue_timestamp_queries_supported") == false);
    CHECK(report.at("backend_timestamp_resources_ready") == true);
    CHECK(report.at("direct_queue").at("timestamp_frequency_hz") == 10000000);
    CHECK(report.at("direct_queue").at("device_removed_reason_hresult") == 0);
    // Schema 3 (#933): the capture creates no queue, so it has none to report.
    CHECK(report.at("schema_version") == 4);
    CHECK_FALSE(report.contains("compute_queue"));
    CHECK_FALSE(report.contains("copy_queue"));
}

// The one place llama params get the GPU-layer request (src/bridge/llama_gpu.h).
#include "../src/bridge/llama_gpu.h"

TEST_CASE("ggml_d3d12: GPU-layer request maps to llama params") {
    llama_model_params mp = llama_model_default_params();
    CHECK(apply_gguf_gpu_layers(0, mp, "") == 0);
    CHECK(mp.n_gpu_layers == 0);
    CHECK_FALSE(mp.no_host); // a CPU load keeps llama's default weight bufts
    REQUIRE(mp.devices != nullptr);
    CHECK(mp.devices[0] == nullptr); // explicit empty device list: CPU only

    llama_context_params cp = llama_context_default_params();
    const bool kqv_default = cp.offload_kqv;
    REQUIRE(cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO);
    CHECK_FALSE(cp.xllama_lfm2_attn_projection_first);
    apply_gguf_gpu_context(0, cp, gguf_gpu_outputs_max(false, false));
    CHECK(cp.offload_kqv == kqv_default);
    CHECK(cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO);
    const uint32_t outputs_default = cp.n_outputs_max;
    apply_gguf_gpu_context(0, cp, gguf_gpu_outputs_max(false, false));
    CHECK(cp.n_outputs_max == outputs_default);
    apply_gguf_gpu_context(28, cp, gguf_gpu_outputs_max(false, false));
    CHECK_FALSE(cp.offload_kqv);   // KV and attention stay on the CPU
    CHECK(cp.n_outputs_max == 1u); // compute reserve sized for one logits row (#309)
    // Same attention as the CPU-only path, where AUTO resolves to enabled.
    CHECK(cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED);
    llama_context_params no_fa = llama_context_default_params();
    no_fa.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    apply_gguf_gpu_context(28, no_fa, gguf_gpu_outputs_max(false, false));
    CHECK(no_fa.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED); // a caller's choice stands

    // llama.cpp asserts when a batch asks for more outputs than n_outputs_max,
    // so the cap follows what the context will request: a prompt-lookup verify
    // batch reads 1 + draft rows, an embedding context every token.
    CHECK(gguf_gpu_outputs_max(false, true) == 1u + kSpecDraftKDefault);
    CHECK(gguf_gpu_outputs_max(true, false) == 0u);
    llama_context_params emb = llama_context_default_params();
    apply_gguf_gpu_context(28, emb, gguf_gpu_outputs_max(true, true));
    CHECK(emb.n_outputs_max == outputs_default); // left to llama.cpp

#if !defined(_WIN32)
    // No D3D12 on Linux: a request falls back to the CPU load unchanged.
    mp = llama_model_default_params();
    CHECK(apply_gguf_gpu_layers(99, mp, "") == 0);
    CHECK(mp.n_gpu_layers == 0);
    CHECK(mp.devices[0] == nullptr);
#endif
}

TEST_CASE("llama_gpu: layers placed are the request capped at the model's layers + 1 (#1032)") {
    using xllama::gguf_placed_gpu_layers;
    // LFM2.5-1.2B: 16 blocks + the output layer.
    CHECK(gguf_placed_gpu_layers(99, 16, 0) == 17);
    CHECK(gguf_placed_gpu_layers(17, 16, 0) == 17);
    CHECK(gguf_placed_gpu_layers(5, 16, 0) == 5);
    // NextN (MTP) layers count toward the cap, as in llama.cpp's n_layer_all.
    CHECK(gguf_placed_gpu_layers(99, 24, 1) == 26);
    // No request, or nothing to read: nothing placed.
    CHECK(gguf_placed_gpu_layers(0, 16, 0) == 0);
    CHECK(gguf_placed_gpu_layers(-1, 16, 0) == 0);
    CHECK(gguf_placed_gpu_layers(99, -1, 0) == 0);
    CHECK(gguf_placed_gpu_layers(99, static_cast<const llama_model*>(nullptr)) == 0);
    // Without a context or a d3d12 backend there are no weight bytes to report.
    CHECK(xllama::gguf_d3d12_weight_bytes(nullptr) == 0);
}

TEST_CASE("ggml_d3d12: GET_ROWS emulation equals ggml's Q6_K dequantizer bit for bit (#309)") {
    const int k = 2304, rows = 9; // 1890-byte rows: odd rows start 2-byte aligned
    std::mt19937 rng(7u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(rows) * k);
    for (float& v : wf)
        v = uni(rng);
    const std::size_t row_bytes = ggml_row_size(GGML_TYPE_Q6_K, k);
    std::vector<std::uint8_t> q(row_bytes * rows + 8);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, wf.data(), q.data(), 0, rows, k, nullptr);
    const std::int32_t ids[] = {3, 0, 8, 3, 5};
    const std::size_t y_stride = static_cast<std::size_t>(k) + 5;
    std::vector<float> y(y_stride * 5, -7.f);
    d3d12_get_rows_emulate(GGML_TYPE_Q6_K, q.data(), row_bytes, ids, 5, k, y.data(), y_stride);
    std::vector<float> ref(static_cast<std::size_t>(k));
    for (int i = 0; i < 5; ++i) {
        ggml_get_type_traits(GGML_TYPE_Q6_K)
            ->to_float(q.data() + ids[i] * row_bytes, ref.data(), k);
        int mismatches = 0;
        for (int j = 0; j < k; ++j)
            mismatches += y[i * y_stride + j] != ref[j] ? 1 : 0;
        CAPTURE(i);
        CHECK(mismatches == 0);
        for (std::size_t p = k; p < y_stride; ++p)
            CHECK(y[i * y_stride + p] == -7.f);
    }
}

TEST_CASE("ggml_d3d12: GET_ROWS rules and tied-embedding placement") {
    D3d12GetRowsDesc d;
    d.src0_type = GGML_TYPE_Q6_K;
    d.ne00 = 2048;
    d.ne01 = 151936;
    d.ne10 = 512;
    d.src0_in_weight_buffer = true;
    CHECK(d3d12_get_rows_supported(d));
    D3d12GetRowsDesc t = d;
    t.src0_in_weight_buffer = false;
    CHECK_FALSE(d3d12_get_rows_supported(t));
    t = d;
    t.src0_type = GGML_TYPE_Q8_0;
    CHECK_FALSE(d3d12_get_rows_supported(t));
    t = d;
    t.src1_type = GGML_TYPE_I64;
    CHECK_FALSE(d3d12_get_rows_supported(t));
    t = d;
    t.src1_contiguous = false; // ids are staged with one memcpy
    CHECK_FALSE(d3d12_get_rows_supported(t));
    t = d;
    t.ne11 = 2; // batched ids
    CHECK_FALSE(d3d12_get_rows_supported(t));
    t = d;
    t.ne00 = 2080;
    CHECK_FALSE(d3d12_get_rows_supported(t));
    t = d;
    t.ne10 = 0; // no rows to gather: a no-op the backend still owns
    CHECK(d3d12_get_rows_supported(t));

    CHECK(d3d12_place_tied_embedding(GGML_TYPE_Q6_K, /*has_output_weight=*/false));
    CHECK_FALSE(d3d12_place_tied_embedding(GGML_TYPE_Q6_K, /*has_output_weight=*/true));
    CHECK_FALSE(d3d12_place_tied_embedding(GGML_TYPE_Q8_0, false));
#if !defined(_WIN32)
    CHECK(ggml_d3d12_weights_buft() == nullptr);
#endif
}

TEST_CASE("ggml_d3d12: SwiGLU placement accepts only contiguous split F32 operands") {
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({128 * 1024, nullptr, true}), ggml_free);
    REQUIRE(ctx);
    auto* gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 129, 2);
    auto* up = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 129, 2);
    auto* packed = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 258, 2);
    auto* padded = ggml_view_2d(ctx.get(), packed, 129, 2, 258 * sizeof(float), 0);
    CHECK(d3d12_swiglu_supported(ggml_swiglu_split(ctx.get(), gate, up), nullptr));
    CHECK_FALSE(d3d12_swiglu_supported(ggml_swiglu(ctx.get(), packed), nullptr));
    CHECK_FALSE(d3d12_swiglu_supported(ggml_swiglu_split(ctx.get(), padded, up), nullptr));
    auto* half = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 129, 2);
    CHECK_FALSE(d3d12_swiglu_supported(ggml_swiglu_split(ctx.get(), half, half), nullptr));
}

TEST_CASE("ggml_d3d12: decode Flash Attention placement follows interleaved F16 KV") {
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({128 * 1024, nullptr, true}), ggml_free);
    REQUIRE(ctx);
    constexpr int width = 64;
    constexpr int keys = 1280;
    constexpr int kv_heads = 8;
    auto* query = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, 32);
    auto* prefill = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 2, 32);
    auto* key_storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width * kv_heads, keys);
    auto* value_storage = ggml_dup_tensor(ctx.get(), key_storage);
    const auto cache = [&](ggml_tensor* storage) {
        return ggml_view_3d(ctx.get(), storage, width, keys, kv_heads, storage->nb[1],
                            width * sizeof(ggml_fp16_t), 0);
    };
    auto* key = cache(key_storage);
    auto* value = cache(value_storage);
    auto* head_major = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, width, keys, kv_heads);
    auto* mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, keys, 1);
    auto* two_masks = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, keys, 2);
    const auto flash = [&](ggml_tensor* q, ggml_tensor* k, ggml_tensor* m, float scale) {
        return ggml_flash_attn_ext(ctx.get(), q, k, value, m, scale, 0.0f, 0.0f);
    };
    auto* valid = flash(query, key, mask, 0.125f);
    CHECK(d3d12_flash_decode_supported(valid, nullptr));
    CHECK_FALSE(d3d12_flash_decode_supported(flash(prefill, key, two_masks, 0.125f), nullptr));
    CHECK_FALSE(d3d12_flash_decode_supported(flash(query, head_major, mask, 0.125f), nullptr));
    CHECK_FALSE(d3d12_flash_decode_supported(flash(query, key, nullptr, 0.125f), nullptr));
    CHECK_FALSE(d3d12_flash_decode_supported(flash(query, key, two_masks, 0.125f), nullptr));
    auto* mask_backing = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, keys + 8);
    auto* unaligned_mask = ggml_view_1d(ctx.get(), mask_backing, keys, 4);
    CHECK_FALSE(d3d12_flash_decode_supported(flash(query, key, unaligned_mask, 0.125f), nullptr));
    auto* key_backing = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width * kv_heads, keys + 1);
    auto* unaligned_key = ggml_view_3d(ctx.get(), key_backing, width, keys, kv_heads,
                                       key_backing->nb[1], width * sizeof(ggml_fp16_t), 4);
    CHECK_FALSE(d3d12_flash_decode_supported(flash(query, unaligned_key, mask, 0.125f), nullptr));
    CHECK_FALSE(d3d12_flash_decode_supported(flash(query, key, mask, 0.25f), nullptr));
    ggml_flash_attn_ext_set_n_kv_max(valid, keys - 1);
    CHECK_FALSE(d3d12_flash_decode_supported(valid, nullptr));
}

TEST_CASE("ggml_d3d12: bias ADD rules") {
    // Qcur = ggml_add(Qcur, wq_b) in build_qkv: Qwen2.5-Coder-3B q_proj, decode.
    D3d12AddDesc d;
    d.ne00 = 2048;
    d.ne01 = 1;
    d.ne10 = 2048;
    d.src1_in_weight_buffer = true;
    CHECK(d3d12_add_supported(d));

    // llama.cpp's per-weight buft probe builds ggml_add(a, w) with `a` shaped
    // like the 1-D bias (llama-model-loader.cpp weight_buft_supported).
    D3d12AddDesc t = d;
    t.ne01 = 1;
    CHECK(d3d12_add_supported(t));
    t = d;
    t.ne01 = 512; // prefill ubatch
    CHECK(d3d12_add_supported(t));
    t = d;
    t.ne01 = 0; // a ubatch without output rows: still ours, a no-op
    CHECK(d3d12_add_supported(t));
    t = d;
    t.ne00 = t.ne10 = 18944; // Qwen2.5 ffn width, not a multiple of 256 groups
    CHECK(d3d12_add_supported(t));
    t.ne00 = t.ne10 = 129; // a partial last group
    CHECK(d3d12_add_supported(t));

    // A residual add has no weight in D3D12_Weights: stays on the CPU.
    t = d;
    t.src1_in_weight_buffer = false;
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.ne11 = 4; // src1 a 2-D tensor, not a bias vector
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.ne10 = 1; // broadcast scalar
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.ne02 = 2; // 3-D activations
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.src1_type = GGML_TYPE_F16;
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.src0_type = GGML_TYPE_F16;
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.dst_type = GGML_TYPE_F16;
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.src0_rows_contiguous = false;
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.src1_contiguous = false;
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.ne01 = std::int64_t(kD3d12MaxGroups) + 1; // one group row per column
    CHECK_FALSE(d3d12_add_supported(t));
    t = d;
    t.ne00 = t.ne10 = std::int64_t(kD3d12MaxGroups) * kD3d12AddThreads + 1;
    CHECK_FALSE(d3d12_add_supported(t));
    t.ne00 = t.ne10 = std::numeric_limits<std::int64_t>::max();
    CHECK_FALSE(d3d12_add_supported(t));
}

TEST_CASE("ggml_d3d12: bias ADD checks view owners, F32 alignment and the last shader index") {
    constexpr int width = 129, stride = width + 4, columns = 2;
    const ggml_init_params params = {24 * ggml_tensor_overhead(), nullptr, true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    REQUIRE(ctx);
    auto* bias_storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width + 2);
    auto* storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, stride * columns);
    const auto cpu = ggml_backend_cpu_buffer_type();
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> backing(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), cpu), ggml_backend_buffer_free);
    REQUIRE(backing);
    // Only the owners have buffers during this scheduler probe. Use the CPU
    // buffer type for both bound roles on the host, then refuse each role in turn.
    auto* bias = ggml_view_1d(ctx.get(), bias_storage, width, 2 * sizeof(float));
    auto* input =
        ggml_view_2d(ctx.get(), storage, width, columns, stride * sizeof(float), sizeof(float));
    auto* output = ggml_add_inplace(ctx.get(), input, bias);
    REQUIRE(bias->buffer == nullptr);
    REQUIRE(output->buffer == nullptr);
    CHECK_FALSE(d3d12_add_supported(input, cpu, cpu));
    CHECK(d3d12_add_supported(output, cpu, cpu));
    CHECK_FALSE(d3d12_add_supported(output, nullptr, cpu));
    CHECK_FALSE(d3d12_add_supported(output, cpu, nullptr));

    auto* odd_bias = ggml_view_1d(ctx.get(), bias_storage, width, 2);
    CHECK_FALSE(d3d12_add_supported(ggml_add(ctx.get(), input, odd_bias), cpu, cpu));
    auto* odd_stride =
        ggml_view_2d(ctx.get(), storage, width, columns, stride * sizeof(float) + 2, sizeof(float));
    CHECK_FALSE(d3d12_add_supported(ggml_add_inplace(ctx.get(), odd_stride, bias), cpu, cpu));
    auto* overlapping = ggml_view_2d(ctx.get(), storage, width, columns,
                                     (width - 1) * sizeof(float), sizeof(float));
    CHECK_FALSE(d3d12_add_supported(ggml_add_inplace(ctx.get(), overlapping, bias), cpu, cpu));
    CHECK(d3d12_add_supported(ggml_add(ctx.get(), overlapping, bias), cpu, cpu));

    // ggml_view_2d admits both dense shapes; stride 136 ends at the owner's
    // last float, stride 140 extends the second column past it.
    auto* last_row =
        ggml_view_2d(ctx.get(), storage, width, columns, 136 * sizeof(float), sizeof(float));
    auto* beyond =
        ggml_view_2d(ctx.get(), storage, width, columns, 140 * sizeof(float), sizeof(float));
    CHECK(d3d12_add_supported(ggml_add_inplace(ctx.get(), last_row, bias), cpu, cpu));
    CHECK_FALSE(d3d12_add_supported(ggml_add(ctx.get(), beyond, bias), cpu, cpu));

    // Use an unallocated logical owner large enough for both views. The last
    // structured index is stride_in_floats + width - 1 relative to the view.
    const auto max_index = std::numeric_limits<std::uint32_t>::max();
    auto* large = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, std::int64_t(max_index) + 3);
    const std::size_t last_stride = (std::size_t(max_index) - width + 1) * sizeof(float);
    auto* exact = ggml_view_2d(ctx.get(), large, width, columns, last_stride, sizeof(float));
    auto* wrap =
        ggml_view_2d(ctx.get(), large, width, columns, last_stride + sizeof(float), sizeof(float));
    CHECK(d3d12_add_supported(ggml_add_inplace(ctx.get(), exact, bias), cpu, cpu));
    CHECK_FALSE(d3d12_add_supported(ggml_add_inplace(ctx.get(), wrap, bias), cpu, cpu));
}

TEST_CASE("llama_gpu: token_embd type and tie read from the GGUF header") {
    auto write = [](const char* path, bool tied) {
        ggml_init_params ip = {};
        ip.mem_size = 4 * ggml_tensor_overhead();
        ip.no_alloc = true;
        ggml_context* ctx = ggml_init(ip);
        gguf_context* g = gguf_init_empty();
        ggml_tensor* e = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 256, 4);
        ggml_set_name(e, "token_embd.weight");
        gguf_add_tensor(g, e);
        if (!tied) {
            ggml_tensor* o = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 256, 4);
            ggml_set_name(o, "output.weight");
            gguf_add_tensor(g, o);
        }
        const bool ok = gguf_write_to_file(g, path, /*only_meta=*/true);
        gguf_free(g);
        ggml_free(ctx);
        return ok;
    };
    const TestTmpDir tmp;
    const std::string tied = (tmp.path / "tied.gguf").string(),
                      untied = (tmp.path / "untied.gguf").string();
    REQUIRE(write(tied.c_str(), true));
    REQUIRE(write(untied.c_str(), false));
    ggml_type t = GGML_TYPE_COUNT;
    bool has_output = true;
    REQUIRE(gguf_embedding_info(tied, &t, &has_output));
    CHECK(t == GGML_TYPE_Q6_K);
    CHECK_FALSE(has_output);
    REQUIRE(gguf_embedding_info(untied, &t, &has_output));
    CHECK(has_output);
    CHECK_FALSE(gguf_embedding_info("no-such-file.gguf", &t, &has_output));
}

// Opt-in: XLLAMA_TEST_MODEL=/path/to/model.gguf. The GPU-path context params
// must accept a prompt-lookup verify batch (1 + draft logits): with
// n_outputs_max = 1 llama.cpp aborts in output_reserve. Runs on the CPU — the
// cap is a llama.cpp context rule, not a d3d12 one.
TEST_CASE("llama_gpu: GPU-path context accepts a prompt-lookup verify batch (opt-in)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env) {
        MESSAGE("XLLAMA_TEST_MODEL not set — skipping");
        return;
    }
    llama_model* model = llama_model_load_from_file(model_env, llama_model_default_params());
    REQUIRE(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    apply_gguf_gpu_context(1, cp, gguf_gpu_outputs_max(false, true));
    llama_context* ctx = llama_init_from_model(model, cp);
    REQUIRE(ctx);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(16);
    const int n = llama_tokenize(vocab, "The quick brown fox", 19, toks.data(), 16, true, false);
    REQUIRE(n > 0);
    xllama::LlamaBatchExtPtr b(llama_batch_ext_init(ctx));
    REQUIRE(b);
    REQUIRE(xllama::batch_add_tokens(b.get(), toks.data(), n, 0));
    CHECK(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
    const int n_verify = 1 + kSpecDraftKDefault;
    std::vector<llama_token> verify;
    for (int i = 0; i < n_verify; ++i)
        verify.push_back(toks[static_cast<std::size_t>(i % n)]);
    llama_batch_ext_clear(b.get());
    REQUIRE(
        xllama::batch_add_tokens(b.get(), verify.data(), n_verify, n, [](int) { return true; }));
    CHECK(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
    b.reset();
    llama_free(ctx);
    llama_model_free(model);
}

TEST_CASE("d3d12: phase counters never report missing GPU time as zero") {
    D3d12PhaseStats s;
    CHECK_FALSE(s.gpu_time_valid());
    CHECK(format_d3d12_phase("prefill", s).find("gpu_ms=unavailable") != std::string::npos);
    s.calls = 2;
    s.submissions = 3;
    s.dispatches = 252;
    s.ts_valid = 3;
    s.gpu_ms = 12.3456;
    s.wall_ms = 20.0;
    CHECK(s.gpu_time_valid());
    const std::string line = format_d3d12_phase("decode", s);
    CHECK(line.rfind("[xllama] d3d12-phase phase=decode calls=2 submissions=3 dispatches=252 ",
                     0) == 0);
    CHECK(line.find("gpu_ms=12.346 ts_valid=3 ts_missing=0 ") != std::string::npos);
    s.flush_end = 2; // two calls, one of them split once by an input written in its batch
    s.flush_input = 1;
    CHECK(format_d3d12_phase("decode", s).find(" flush_end=2 flush_input=1 flush_scratch=0\n") !=
          std::string::npos);
    s.ts_missing = 1; // one submission without a valid pair invalidates the sum
    CHECK_FALSE(s.gpu_time_valid());
    s.tracked_bias_submissions = 2;
    CHECK(format_d3d12_phase("decode", s).find(" tracked_bias_submissions=2\n") !=
          std::string::npos);
    CHECK(format_d3d12_phase("decode", s).find("gpu_ms=unavailable") != std::string::npos);
    s.rms_norm_mul_dispatches = 3;
    CHECK(format_d3d12_phase("decode", s).find(" rms_norm_mul_dispatches=3\n") !=
          std::string::npos);
}

TEST_CASE("d3d12: counters are unavailable off Windows") {
    D3d12PhaseStats s;
    s.calls = 7;
    CHECK_FALSE(ggml_d3d12_take_stats(&s));
    CHECK(s.calls == 0);
    CHECK_FALSE(ggml_d3d12_take_stats(nullptr));
}

TEST_CASE("d3d12: dispatch timing flag and column classes") {
    CHECK(d3d12_flag_enabled("1"));
    CHECK(d3d12_flag_enabled(" 1\r\n"));
    CHECK_FALSE(d3d12_flag_enabled(""));
    CHECK_FALSE(d3d12_flag_enabled("0"));
    CHECK_FALSE(d3d12_flag_enabled("11"));
    CHECK_FALSE(d3d12_flag_enabled("1 x"));
    CHECK(std::string(d3d12_cols_class(0)) == "1");
    CHECK(std::string(d3d12_cols_class(1)) == "1");
    CHECK(std::string(d3d12_cols_class(2)) == "2-63");
    CHECK(std::string(d3d12_cols_class(63)) == "2-63");
    CHECK(std::string(d3d12_cols_class(64)) == "64-511");
    CHECK(std::string(d3d12_cols_class(511)) == "64-511");
    CHECK(std::string(d3d12_cols_class(512)) == "512+");
}

TEST_CASE("d3d12: layer index from tensor name or graph node") {
    CHECK(d3d12_layer_from_name("blk.0.attn_q.weight") == 0);
    CHECK(d3d12_layer_from_name("blk.3.ffn_up.weight") == 3);
    CHECK(d3d12_layer_from_name("blk.12.ffn_down_exps.weight") == 12);
    CHECK(d3d12_layer_from_name("D3D12#blk.7.attn_output.weight#0") == 7);
    CHECK(d3d12_layer_from_name("CPU#blk.1.ffn_gate.weight#3") == 1);
    CHECK(d3d12_layer_from_name("Qcur-0") == 0);
    CHECK(d3d12_layer_from_name("l_out-15") == 15);
    CHECK(d3d12_layer_from_name("ffn_out-3") == 3);
    CHECK(d3d12_layer_from_name("CPU#Qcur-9#0") == 9);
    CHECK_FALSE(d3d12_layer_from_name("token_embd.weight").has_value());
    CHECK_FALSE(d3d12_layer_from_name("output.weight").has_value());
    CHECK_FALSE(d3d12_layer_from_name("output_norm.weight").has_value());
    CHECK_FALSE(d3d12_layer_from_name("result_output").has_value());
    CHECK_FALSE(d3d12_layer_from_name("").has_value());
    CHECK_FALSE(d3d12_layer_from_name("blk.x.ffn_up.weight").has_value());
    CHECK_FALSE(d3d12_layer_from_name("notblk.2.weight").has_value());
    CHECK_FALSE(d3d12_layer_from_name("blk.2a.weight").has_value());
    // Weight name wins over a graph node that names a different layer.
    CHECK(d3d12_layer_from_names("blk.5.attn_q.weight", "Qcur-0") == 5);
    CHECK(d3d12_layer_from_names("token_embd.weight", "GET_ROWS") == std::nullopt);
    CHECK(d3d12_layer_from_names("", "l_out-4") == 4);
    CHECK(d3d12_layer_from_names("D3D12#blk.0.attn_k.weight#0", "Kcur-0") == 0);
    CHECK(std::string(kD3d12UnattributedLayer) == "unattributed");
    CHECK(d3d12_layer_label(3) == "3");
    CHECK(d3d12_layer_label(0) == "0");
    CHECK(d3d12_layer_label(std::nullopt) == "unattributed");
}

TEST_CASE("d3d12: layer profile aggregates by phase × layer × op") {
    D3d12LayerProfile p;
    CHECK(p.empty());
    CHECK(format_d3d12_layer_profile("prefill", p).empty());
    D3d12LayerKey mat_l3;
    mat_l3.layer = 3;
    mat_l3.op = "mul_mat";
    D3d12LayerKey mat_l0;
    mat_l0.layer = 0;
    mat_l0.op = "mul_mat";
    D3d12LayerKey rows;
    rows.op = "get_rows";
    p.add(mat_l3, 1.0, 0.04);
    p.add(mat_l0, 2.5, 0.01);
    p.add(mat_l3, 2.0, 0.06);
    p.add(rows, 0.5, 0.02);
    REQUIRE(p.rows().size() == 3);
    const auto s = p.sorted();
    REQUIRE(s.size() == 3);
    CHECK(s[0].key.layer == 0); // layer index ascending
    CHECK(s[1].key.layer == 3);
    CHECK(s[1].count == 2);
    CHECK(s[1].gpu_ms == doctest::Approx(3.0));
    CHECK(s[1].wait_ms == doctest::Approx(0.10));
    CHECK_FALSE(s[2].key.layer.has_value()); // unattributed last
    CHECK(s[2].key.op == "get_rows");
    CHECK(d3d12_layer_label(s[2].key.layer) == kD3d12UnattributedLayer);
    CHECK(format_d3d12_layer_profile("prefill", p).find("layer=unattributed op=get_rows") !=
          std::string::npos);
}

TEST_CASE("d3d12: unattributed bucket for names with no layer") {
    CHECK_FALSE(d3d12_layer_from_name("token_embd.weight").has_value());
    CHECK_FALSE(d3d12_layer_from_name("output.weight").has_value());
    CHECK(d3d12_layer_from_names("token_embd.weight", "") == std::nullopt);
    D3d12LayerProfile p;
    D3d12LayerKey embd;
    embd.op = "get_rows";
    embd.layer = d3d12_layer_from_name("token_embd.weight");
    p.add(embd, 0.25, 0.01);
    D3d12LayerKey head;
    head.op = "mul_mat";
    head.layer = d3d12_layer_from_name("output.weight");
    p.add(head, 0.75, 0.02);
    REQUIRE(p.rows().size() == 2); // two ops, one unattributed bucket each
    CHECK(d3d12_layer_label(p.rows()[0].key.layer) == "unattributed");
    CHECK(d3d12_layer_label(p.rows()[1].key.layer) == "unattributed");
    const std::string out = format_d3d12_layer_profile("decode", p);
    CHECK(out.find("layer=unattributed op=get_rows count=1 gpu_ms=0.250") != std::string::npos);
    CHECK(out.find("layer=unattributed op=mul_mat count=1 gpu_ms=0.750") != std::string::npos);
    CHECK(out.find("layer=0") == std::string::npos);
}

TEST_CASE("d3d12: layer profile keeps missing timestamps as missing") {
    D3d12LayerProfile p;
    D3d12LayerKey k;
    k.layer = 1;
    k.op = "mul_mat";
    p.add(k, std::nullopt, std::nullopt);
    REQUIRE(p.rows().size() == 1);
    CHECK(p.rows()[0].count == 1);
    CHECK(p.rows()[0].gpu_timed == 0);
    CHECK(p.rows()[0].gpu_missing == 1);
    CHECK(p.rows()[0].wait_timed == 0);
    CHECK(p.rows()[0].wait_missing == 1);
    CHECK(p.rows()[0].gpu_ms == 0.0); // unused when gpu_timed==0; the line prints missing
    const std::string out = format_d3d12_layer_profile("decode", p);
    CHECK(out.find("gpu_ms=missing") != std::string::npos);
    CHECK(out.find("wait_ms=missing") != std::string::npos);
    CHECK(out.find("gpu_ms=0.000") == std::string::npos);
    CHECK(out.find("wait_ms=0.000") == std::string::npos);
    // A later valid sample does not invent times for the missing one.
    p.add(k, 1.5, 0.05);
    CHECK(p.rows()[0].gpu_timed == 1);
    CHECK(p.rows()[0].gpu_missing == 1);
    CHECK(p.rows()[0].gpu_ms == doctest::Approx(1.5));
    const std::string mixed = format_d3d12_layer_profile("decode", p);
    CHECK(mixed.find("gpu_ms=1.500") != std::string::npos);
    CHECK(mixed.find("gpu_missing=1") != std::string::npos);
    CHECK(mixed.find("wait_ms=0.050") != std::string::npos);
    CHECK(mixed.find("wait_missing=1") != std::string::npos);
    // Valid zero wait is reported as 0.000, not missing.
    D3d12LayerProfile zero;
    D3d12LayerKey z;
    z.layer = 2;
    z.op = "mul_mat";
    zero.add(z, 0.001, 0.0);
    const std::string zline = format_d3d12_layer_profile("prefill", zero);
    CHECK(zline.find("wait_ms=0.000") != std::string::npos);
    CHECK(zline.find("wait_ms=missing") == std::string::npos);
}

TEST_CASE("d3d12: layer profile line format") {
    D3d12LayerProfile p;
    D3d12LayerKey k;
    k.layer = 3;
    k.op = "mul_mat";
    p.add(k, 1.0, 0.04);
    p.add(k, 2.0, 0.06);
    D3d12LayerKey u;
    u.op = "get_rows";
    p.add(u, 0.5, std::nullopt);
    const std::string out = format_d3d12_layer_profile("prefill", p);
    CHECK(out.rfind("[xllama] d3d12-layer phase=prefill layer=3 op=mul_mat count=2 gpu_ms=3.000 "
                    "wait_ms=0.100 gpu_missing=0 wait_missing=0\n",
                    0) == 0);
    CHECK(out.find("[xllama] d3d12-layer phase=prefill layer=unattributed op=get_rows count=1 "
                   "gpu_ms=0.500 wait_ms=missing gpu_missing=0 wait_missing=1\n") !=
          std::string::npos);
    CHECK(out.find("[xllama] d3d12-layer phase=prefill summary rows=2 timed=3 missing=0 "
                   "gpu_ms=3.500 wait_ms=0.100 wait_missing=1\n") != std::string::npos);
}

TEST_CASE("d3d12: dispatch profile groups by kind and reports untimed dispatches") {
    D3d12DispatchProfile p;
    CHECK(p.empty());
    CHECK(format_d3d12_dispatch_profile("prefill", p).empty());
    D3d12DispatchKind q4{"mul_mat", "q4_0", 128, 1, "512+"};
    D3d12DispatchKind q6{"mul_mat", "q6_K", 64, 1, "512+"};
    p.add(q4, 1.0, 1048576.0, 512);
    p.add(q6, 5.0, 2097152.0, 512);
    p.add(q4, 2.0, 1048576.0, 512);
    p.note_missing();
    REQUIRE(p.rows().size() == 2);
    CHECK(p.rows()[0].count == 2);
    CHECK(p.rows()[0].gpu_ms == doctest::Approx(3.0));
    CHECK(p.rows()[0].columns == 1024);
    const auto s = p.sorted();
    CHECK(s[0].kind == q6); // 5 ms before 3 ms
    const std::string out = format_d3d12_dispatch_profile("prefill", p);
    CHECK(out.rfind("[xllama] d3d12-dispatch phase=prefill op=mul_mat type=q6_K cpg=1 "
                    "threads=64 cols=512+ count=1 gpu_ms=5.000",
                    0) == 0);
    CHECK(out.find("type=q4_0 cpg=1 threads=128 cols=512+ count=2 gpu_ms=3.000 ms_per=1.5000 "
                   "weight_mib=2.0 columns=1024\n") != std::string::npos);
    CHECK(out.find("summary kinds=2 timed=3 missing=1 gpu_ms=8.000\n") != std::string::npos);
    D3d12DispatchProfile only_missing;
    only_missing.note_missing();
    CHECK_FALSE(only_missing.empty());
    CHECK(format_d3d12_dispatch_profile("decode", only_missing)
              .find("timed=0 missing=1 gpu_ms=missing") != std::string::npos);
}

TEST_CASE("d3d12: a requested dispatch profile accounts for unavailable query resources") {
    const std::uint64_t ticks[]{10, 14, 14};
    auto collect = [&](bool requested, bool recorded, bool mapped, std::uint64_t frequency,
                       int expected_maps) {
        int maps = 0;
        std::vector<std::optional<double>> times;
        const bool unmap = d3d12_read_dispatch_times(
            requested, recorded, 2, frequency,
            [&]() -> const std::uint64_t* {
                ++maps;
                return mapped ? ticks : nullptr;
            },
            [&](std::size_t i, const std::optional<double>& ms) {
                CHECK(i == times.size());
                times.push_back(ms);
            });
        CHECK(maps == expected_maps);
        CHECK(unmap == (requested && recorded && mapped));
        return times;
    };
    CHECK(collect(false, false, false, 1000, 0).empty()); // profiling off
    const std::vector<std::optional<double>> missing(2);
    CHECK(collect(true, false, false, 1000, 0) == missing); // query allocation failure
    CHECK(collect(true, true, false, 1000, 1) == missing);  // readback Map failure
    CHECK(collect(true, false, false, 0, 0) == missing);    // no timestamp support
    const auto times = collect(true, true, true, 1000, 1);
    REQUIRE(times.size() == 2);
    CHECK(times[0] == std::optional<double>(4.0));
    CHECK_FALSE(times[1].has_value()); // non-increasing GPU clock
}

TEST_CASE("ggml_d3d12: ROPE rules") {
    // Qwen2.5-Coder-3B q after the bias ADD, decode: [128, 16, 1].
    D3d12RopeDesc d;
    d.ne0 = 128;
    d.ne1 = 16;
    d.ne2 = 1;
    d.ne_pos = 1;
    d.n_dims = 128;
    CHECK(d3d12_rope_supported(d));

    D3d12RopeDesc t = d;
    t.mode = kD3d12RopeModeNormal;
    CHECK(d3d12_rope_supported(t));
    t = d;
    t.n_dims = 64; // partial rotation, the tail is copied
    CHECK(d3d12_rope_supported(t));
    t = d;
    t.ne1 = 2;
    t.ne2 = 512; // prefill, GQA k with 2 heads
    t.ne_pos = 512;
    CHECK(d3d12_rope_supported(t));

    t = d;
    t.src0_type = GGML_TYPE_F16;
    CHECK_FALSE(d3d12_rope_supported(t));
    // A short rotated part with a long copied tail: the x-dimension is the tail
    // (ne0 - n_dims), not ne0 / 2.
    CHECK(d3d12_rope_span(2, 8388610) == 8388608);
    CHECK(d3d12_rope_span(128, 128) == 64);
    t = d;
    t.ne0 = 8388610;
    t.n_dims = 2;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.src0_in_weight_buffer = true; // D3D12_Weights has no UAV flag
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.src0_in_non_host_buffer = true; // compute path reads it through the CPU
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.pos_in_non_host_buffer = true; // positions are read on the CPU for the table
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.dst_type = GGML_TYPE_F16;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.same_shape = false;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.src0_contiguous = false;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.dst_contiguous = false;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.pos_type = GGML_TYPE_F32;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.has_freq_factors = true;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.mode = 8; // MROPE
    CHECK_FALSE(d3d12_rope_supported(t));
    t.mode = 24; // vision
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.ext_factor = 1.0f; // YaRN
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.n_offs = 2;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.n_dims = 0;
    CHECK_FALSE(d3d12_rope_supported(t));
    t.n_dims = 129; // odd
    CHECK_FALSE(d3d12_rope_supported(t));
    t.n_dims = 130; // beyond the row
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.ne3 = 2;
    CHECK_FALSE(d3d12_rope_supported(t));
    t = d;
    t.ne_pos = 2; // one position per token
    CHECK_FALSE(d3d12_rope_supported(t));
}

namespace {

// ggml_rope_ext on ggml-cpu as the reference for the cache + mul/sub emulation.
void rope_parity(int mode, int ne0, int heads, int tokens, int n_dims, float freq_base,
                 float freq_scale, float attn_factor) {
    ggml_init_params ip = {};
    ip.mem_size = 8u << 20;
    ggml_context* ctx = ggml_init(ip);
    REQUIRE(ctx != nullptr);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, heads, tokens);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens);
    std::mt19937 rng(7u + static_cast<unsigned>(mode * 131 + ne0 + tokens));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    auto* xd = static_cast<float*>(x->data);
    for (std::int64_t i = 0; i < ggml_nelements(x); ++i)
        xd[i] = u(rng);
    auto* pd = static_cast<std::int32_t*>(pos->data);
    for (int i = 0; i < tokens; ++i)
        pd[i] = 1000 * (i % 3) + i * 37; // not a plain 0..n ramp
    ggml_tensor* y = ggml_rope_ext(ctx, x, pos, nullptr, n_dims, mode, 0, freq_base, freq_scale,
                                   0.0f, attn_factor, 32.0f, 1.0f);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    REQUIRE(ggml_graph_compute_with_ctx(ctx, gf, 2) == GGML_STATUS_SUCCESS);

    std::vector<float> mine(static_cast<std::size_t>(ggml_nelements(x)));
    D3d12RopeParams p;
    p.n_dims = n_dims;
    p.freq_base = freq_base;
    p.freq_scale = freq_scale;
    p.attn_factor = attn_factor;
    d3d12_rope_emulate(p, mode, ne0, heads, tokens, pd, xd, mine.data());

    const auto* ref = static_cast<const float*>(y->data);
    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < mine.size(); ++i) {
        const double e = static_cast<double>(mine[i]) - ref[i];
        num += e * e;
        den += static_cast<double>(ref[i]) * ref[i];
        max_abs = std::max(max_abs, std::fabs(e));
    }
    CAPTURE(mode);
    CAPTURE(ne0);
    CAPTURE(tokens);
    CAPTURE(max_abs);
    CHECK(den > 0.0);
    // test-backend-ops' default per-op bound (llama.cpp/tests/test-backend-ops.cpp).
    CHECK(num / den <= 1e-7);
    ggml_free(ctx);
}

} // namespace

TEST_CASE("ggml_d3d12: ROPE cache + mul/sub matches ggml-cpu rope") {
    const float kBase = 1000000.0f; // Qwen2.5-Coder
    for (int mode : {kD3d12RopeModeNormal, kD3d12RopeModeNeox}) {
        rope_parity(mode, 128, 16, 1, 128, kBase, 1.0f, 1.0f);    // decode, q
        rope_parity(mode, 128, 2, 1, 128, kBase, 1.0f, 1.0f);     // decode, GQA k
        rope_parity(mode, 128, 16, 4, 128, 10000.0f, 1.0f, 1.0f); // small batch
        rope_parity(mode, 128, 2, 512, 128, kBase, 1.0f, 1.0f);   // ubatch 512
        rope_parity(mode, 64, 4, 8, 32, 10000.0f, 1.0f, 1.0f);    // n_dims < ne0
        rope_parity(mode, 8, 3, 5, 8, 10000.0f, 0.25f, 1.0f);     // freq_scale
        rope_parity(mode, 8, 3, 5, 8, 10000.0f, 1.0f, 1.3f);      // attn_factor
        rope_parity(mode, 2, 1, 3, 2, 10000.0f, 0.5f, 0.9f);      // one pair
    }
}

namespace {

D3d12QuantKey dummy_key(const void* owner, const void* data, std::size_t stride, ggml_type type,
                        std::uint32_t row) {
    return {owner, data, stride, type, row};
}

} // namespace

TEST_CASE("d3d12 quant cache: allocator reuse at the same address misses") {
    char storage = 0, owner_a = 0, owner_b = 0;
    const void* P = &storage;
    const void* base_a = &owner_a;
    const void* base_b = &owner_b;
    const std::size_t stride = 64;
    const ggml_type type = GGML_TYPE_Q8_0;
    const std::uint32_t row = 32;
    const int ncols = 4;

    // Legacy lookup used by backend_graph_compute: address, type, row, ncols.
    // Owner and stride were ignored, so allocator reuse at P would hit.
    auto legacy_hit = [](const D3d12QuantKey& cached, int cached_ncols, const D3d12QuantKey& query,
                         int query_ncols) {
        return cached.data == query.data && cached.type == query.type && cached.row == query.row &&
               cached_ncols >= query_ncols;
    };

    D3d12QuantCache cache;
    const D3d12QuantKey a = dummy_key(base_a, P, stride, type, row);
    const D3d12QuantKey b = dummy_key(base_b, P, stride, type, row);
    cache.insert(a, 128, ncols);
    CHECK(legacy_hit(a, ncols, b, ncols));
    CHECK_FALSE(cache.find(b, ncols).has_value());
}

TEST_CASE("d3d12 quant cache: same tensor still hits, including fewer columns") {
    char storage = 0, owner = 0;
    const D3d12QuantKey k = dummy_key(&owner, &storage, 64, GGML_TYPE_Q8_0, 32);
    D3d12QuantCache cache;
    const D3d12QuantHit inserted = cache.insert(k, 200, 8);
    const auto hit = cache.find(k, 8);
    REQUIRE(hit.has_value());
    CHECK(hit->off == inserted.off);
    CHECK(hit->row == 32);
    CHECK(hit->ncols == 8);
    const auto fewer = cache.find(k, 3);
    REQUIRE(fewer.has_value());
    CHECK(fewer->off == 200);
    CHECK(fewer->row == 32);
    CHECK(fewer->ncols == 8);
}

TEST_CASE("d3d12 quant cache: different stride, type or row misses") {
    char storage = 0, owner = 0;
    const D3d12QuantKey k = dummy_key(&owner, &storage, 64, GGML_TYPE_Q8_0, 32);
    D3d12QuantCache cache;
    cache.insert(k, 0, 4);
    D3d12QuantKey stride_diff = k;
    stride_diff.stride = k.stride + 8;
    CHECK_FALSE(cache.find(stride_diff, 4).has_value());
    D3d12QuantKey type_diff = k;
    type_diff.type = GGML_TYPE_Q8_K;
    CHECK_FALSE(cache.find(type_diff, 4).has_value());
    D3d12QuantKey row_diff = k;
    row_diff.row = k.row + 1;
    CHECK_FALSE(cache.find(row_diff, 4).has_value());
    CHECK(cache.find(k, 4).has_value());
}

TEST_CASE("d3d12 quant cache: more columns than cached misses") {
    char storage = 0, owner = 0;
    const D3d12QuantKey k = dummy_key(&owner, &storage, 64, GGML_TYPE_Q8_0, 32);
    D3d12QuantCache cache;
    cache.insert(k, 16, 4);
    CHECK_FALSE(cache.find(k, 5).has_value());
    const auto hit = cache.find(k, 4);
    REQUIRE(hit.has_value());
    CHECK(hit->off == 16);
    CHECK(hit->ncols == 4);
}

TEST_CASE("d3d12 quant cache: clear empties; later inserts survive") {
    char storage_a = 0, storage_b = 0, owner_a = 0, owner_b = 0;
    const D3d12QuantKey k1 = dummy_key(&owner_a, &storage_a, 64, GGML_TYPE_Q8_0, 32);
    const D3d12QuantKey k2 = dummy_key(&owner_b, &storage_b, 80, GGML_TYPE_Q8_K, 48);
    D3d12QuantCache cache;
    const D3d12QuantHit first = cache.insert(k1, 10, 2);
    auto found = cache.find(k1, 2);
    REQUIRE(found.has_value());
    CHECK(found->off == first.off);
    cache.clear();
    CHECK_FALSE(cache.find(k1, 2).has_value());
    CHECK(found->off == 10); // returned by value: not a pointer into the vector
    cache.insert(k2, 20, 3);
    cache.insert(k1, 30, 2);
    const auto still_k2 = cache.find(k2, 3);
    REQUIRE(still_k2.has_value());
    CHECK(still_k2->off == 20);
    const auto still_k1 = cache.find(k1, 2);
    REQUIRE(still_k1.has_value());
    CHECK(still_k1->off == 30);
}

TEST_CASE("d3d12 quant cache: projection/add/projection graph readbacks and host mutation") {
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(),
                                                                          ggml_backend_free);
    REQUIRE(cpu);
    for (const auto& scenario : kD3d12CacheGraphs) {
        CAPTURE(scenario.offset);
        CAPTURE(scenario.pitch);
        CAPTURE(scenario.same_owner);
        D3d12CacheReadback readback;
        const auto error =
            d3d12_check_cache_graph(cpu.get(), ggml_backend_cpu_buffer_type(),
                                    ggml_backend_cpu_buffer_type(), scenario, readback);
        CHECK_MESSAGE(error.empty(), error);
        CHECK(readback.dispatched);
    }
}

TEST_CASE("d3d12 quant cache: ggml allocator reuses a projected tensor for another owner") {
    constexpr int k = kD3d12CacheTestWidth;
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free);
    REQUIRE(ctx);
    auto* w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, k, k);
    auto* x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, k);
    auto* bias = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, k);
    ggml_set_input(w);
    ggml_set_input(x);
    ggml_set_input(bias);
    auto* activation = ggml_mul_mat(ctx.get(), w, x);
    auto* projection = ggml_mul_mat(ctx.get(), w, activation);
    auto* updated = ggml_add(ctx.get(), activation, bias);
    auto* after = ggml_mul_mat(ctx.get(), w, updated);
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, projection);
    ggml_build_forward_expand(graph, after);
    const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(
        ggml_gallocr_new(ggml_backend_cpu_buffer_type()), ggml_gallocr_free);
    REQUIRE(alloc);
    REQUIRE(ggml_gallocr_alloc_graph(alloc.get(), graph));
    REQUIRE(activation->data == updated->data);
    REQUIRE(d3d12_tensor_owner(activation) != d3d12_tensor_owner(updated));
    auto key = [](const ggml_tensor* t) {
        return D3d12QuantKey{d3d12_tensor_owner(t), t->data, t->nb[1], GGML_TYPE_Q8_0,
                             static_cast<std::uint32_t>(ggml_row_size(GGML_TYPE_Q8_0, t->ne[0]))};
    };
    D3d12QuantCache cache;
    cache.insert(key(activation), 0, 1);
    CHECK_FALSE(cache.find(key(updated), 1));
    cache.note_write(updated);
    CHECK(cache.needs_flush(activation));
    cache.clear();
    CHECK_FALSE(cache.find(key(activation), 1));
    CHECK_FALSE(cache.needs_flush(activation));
}

namespace {

// One arena of F32 storage with tensors bound at chosen float offsets, so a
// cached q8 copy's source range and a later write's range can be placed
// exactly. The cached entry covers 256 floats at offset 256 (1024 bytes).
struct InvalidateFixture {
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

    static constexpr int kCount = 1024; // floats in the arena
    static constexpr int kRow = 256;    // floats per cached source

    Context ctx{ggml_init({16 * ggml_tensor_overhead(), nullptr, true}), ggml_free};
    Buffer arena{
        ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), kCount * sizeof(float)),
        ggml_backend_buffer_free};
    ggml_tensor* storage = nullptr;
    ggml_tensor* x = nullptr; // the cached copy's source: floats [256, 512)

    InvalidateFixture() {
        REQUIRE(ctx);
        REQUIRE(arena);
        storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, kCount);
        REQUIRE(ggml_backend_tensor_alloc(arena.get(), storage,
                                          ggml_backend_buffer_get_base(arena.get())) ==
                GGML_STATUS_SUCCESS);
        x = ggml_view_1d(ctx.get(), storage, kRow, kRow * sizeof(float));
    }

    // A distinct owner bound at a float offset in the same arena.
    ggml_tensor* bound_owner(int offset) {
        auto* t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, kRow);
        auto* base = static_cast<float*>(ggml_backend_buffer_get_base(arena.get()));
        REQUIRE(ggml_backend_tensor_alloc(arena.get(), t, base + offset) == GGML_STATUS_SUCCESS);
        return t;
    }

    // A view of the fixture storage (same owner as x) at a float offset.
    ggml_tensor* view(int offset) {
        return ggml_view_1d(ctx.get(), storage, kRow, offset * sizeof(float));
    }

    static D3d12QuantKey key(const ggml_tensor* t) {
        return {d3d12_tensor_owner(t), t->data, t->nb[1], GGML_TYPE_Q8_0,
                static_cast<std::uint32_t>(ggml_row_size(GGML_TYPE_Q8_0, t->ne[0]))};
    }

    D3d12QuantCache cache_with_x() {
        D3d12QuantCache cache;
        cache.insert(key(x), 0, 1);
        REQUIRE(cache.find(key(x), 1).has_value());
        return cache;
    }
};

} // namespace

TEST_CASE("d3d12 quant cache: invalidate drops a copy whose source is rewritten") {
    InvalidateFixture f;

    SUBCASE("exact overlap: the same source written again") {
        D3d12QuantCache cache = f.cache_with_x();
        cache.note_write(f.view(InvalidateFixture::kRow));
        CHECK_FALSE(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    }
    SUBCASE("partial overlap: a distinct owner covering the second half") {
        D3d12QuantCache cache = f.cache_with_x();
        cache.note_write(f.bound_owner(InvalidateFixture::kRow + InvalidateFixture::kRow / 2));
        CHECK_FALSE(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    }
    SUBCASE("disjoint: a distinct owner elsewhere in the arena keeps the copy") {
        D3d12QuantCache cache = f.cache_with_x();
        cache.note_write(f.bound_owner(3 * InvalidateFixture::kRow));
        CHECK(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    }
    SUBCASE("distinct-owner address reuse: same address, new owner") {
        D3d12QuantCache cache = f.cache_with_x();
        cache.note_write(f.bound_owner(InvalidateFixture::kRow));
        CHECK_FALSE(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    }
    SUBCASE("in-place mutation through a view of the same owner") {
        D3d12QuantCache cache = f.cache_with_x();
        cache.note_write(f.view(InvalidateFixture::kRow));
        CHECK_FALSE(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    }
    SUBCASE("same owner, disjoint view: the owner rule drops conservatively") {
        // Mirrors needs_flush: views of one owner share a producer boundary,
        // so any same-owner write invalidates, overlap or not.
        D3d12QuantCache cache = f.cache_with_x();
        cache.note_write(f.view(3 * InvalidateFixture::kRow));
        CHECK_FALSE(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    }
    SUBCASE("invalidate() called directly, without note_write") {
        D3d12QuantCache cache = f.cache_with_x();
        cache.invalidate(f.bound_owner(InvalidateFixture::kRow));
        CHECK_FALSE(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    }
}

TEST_CASE("d3d12 quant cache: invalidate drops only the entries a write touches") {
    InvalidateFixture f;
    auto* other = f.bound_owner(3 * InvalidateFixture::kRow);
    D3d12QuantCache cache;
    cache.insert(InvalidateFixture::key(f.x), 0, 1);
    cache.insert(InvalidateFixture::key(other), 512, 1);
    REQUIRE(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    REQUIRE(cache.find(InvalidateFixture::key(other), 1).has_value());

    cache.note_write(f.bound_owner(InvalidateFixture::kRow + InvalidateFixture::kRow / 2));
    CHECK_FALSE(cache.find(InvalidateFixture::key(f.x), 1).has_value());
    const auto kept = cache.find(InvalidateFixture::key(other), 1);
    REQUIRE(kept.has_value());
    CHECK(kept->off == 512);
}

namespace {
struct FakeD3d12Counters {
    static inline int resets = 0;
    static inline int takes = 0;
    static bool take(xllama::D3d12PhaseStats* out) {
        if (!out) {
            ++resets;
            return true;
        }
        ++takes;
        *out = {};
        out->dispatches = 100u * static_cast<unsigned>(takes);
        out->submissions = static_cast<unsigned>(takes);
        return true;
    }
    static bool unavailable(xllama::D3d12PhaseStats* out) {
        if (out)
            *out = {};
        return false;
    }
};
} // namespace

TEST_CASE("D3d12PhaseMeter: one phase bracket for run_inference and the session (#833)") {
    using xllama::D3d12PhaseMeter;
    FakeD3d12Counters::resets = FakeD3d12Counters::takes = 0;
    {
        // A CPU run never asks the backend and reports nothing, not zeros.
        D3d12PhaseMeter cpu(0, &FakeD3d12Counters::take);
        CHECK_FALSE(cpu.take("prefill").has_value());
        CHECK_FALSE(cpu.take("decode").has_value());
        CHECK(FakeD3d12Counters::resets == 0);
        CHECK(FakeD3d12Counters::takes == 0);
    }
    {
        // A GPU run drops what was counted before it, then reads each phase once.
        D3d12PhaseMeter gpu(4, &FakeD3d12Counters::take);
        CHECK(FakeD3d12Counters::resets == 1);
        CHECK(FakeD3d12Counters::takes == 0);
        const auto prefill = gpu.take("prefill");
        REQUIRE(prefill.has_value());
        CHECK(prefill->dispatches == 100);
        CHECK(prefill->submissions == 1);
        const auto decode = gpu.take("decode");
        REQUIRE(decode.has_value());
        CHECK(decode->dispatches == 200);
        CHECK(decode->submissions == 2);
        CHECK(FakeD3d12Counters::resets == 1);
    }
    {
        // A backend that cannot report leaves the phase unset.
        D3d12PhaseMeter lost(4, &FakeD3d12Counters::unavailable);
        CHECK_FALSE(lost.take("prefill").has_value());
    }
    // The real counters on this host: no D3D12 backend, so nothing is reported.
    D3d12PhaseMeter host(4);
    CHECK_FALSE(host.take("prefill").has_value());
}

TEST_CASE("d3d12 backend options: read from the eight knob files, off unless asked (#1024, #753)") {
    using xllama::D3d12BackendOptions;
    std::vector<std::string> asked;
    const auto none = xllama::d3d12_backend_options_from([&](const char* name) {
        asked.emplace_back(name);
        return std::string();
    });
    CHECK_FALSE(none.rope);
    CHECK_FALSE(none.bias_add);
    CHECK_FALSE(none.gpu_quant);
    CHECK_FALSE(none.dispatch_timing);
    CHECK(none.prefill_columns == 1);
    CHECK_FALSE(none.segment);
    CHECK_FALSE(none.rms_norm);
    CHECK_FALSE(none.swiglu);
    CHECK_FALSE(none.flash_decode);
    // The backend reads exactly these files, each once.
    std::sort(asked.begin(), asked.end());
    CHECK(asked == std::vector<std::string>{"d3d12-bias-add.txt", "d3d12-dispatch-timing.txt",
                                            "d3d12-flash-decode.txt", "d3d12-gpu-quant.txt",
                                            "d3d12-prefill-columns.txt", "d3d12-rope.txt",
                                            "d3d12-segment.txt", "d3d12-swiglu.txt"});

    const auto all = xllama::d3d12_backend_options_from([](const char* name) {
        return std::string(name) == "d3d12-prefill-columns.txt" ? std::string(" 4\n")
                                                                : std::string("1\r\n");
    });
    CHECK(all.rope);
    CHECK(all.bias_add);
    CHECK(all.gpu_quant);
    CHECK(all.dispatch_timing);
    CHECK(all.prefill_columns == 4);
    CHECK(all.segment);
    CHECK(all.rms_norm);
    CHECK(all.swiglu);
    CHECK(all.flash_decode);

    // One knob does not switch another on, and a value that is not the knob's
    // "on" stays off (the parsers of d3d12_flag_enabled / d3d12_prefill_columns).
    const auto one = xllama::d3d12_backend_options_from([](const char* name) {
        const std::string n(name);
        if (n == "d3d12-rope.txt")
            return std::string("1");
        if (n == "d3d12-bias-add.txt")
            return std::string("yes");
        if (n == "d3d12-prefill-columns.txt")
            return std::string("16");
        return std::string();
    });
    CHECK(one.rope);
    CHECK_FALSE(one.bias_add);
    CHECK_FALSE(one.gpu_quant);
    CHECK_FALSE(one.dispatch_timing);
    CHECK(one.prefill_columns == 1);
    CHECK_FALSE(one.segment);

    // "8" is the four-column profile plus the eight-column Q4_0 kernel (#778).
    const auto eight = xllama::d3d12_backend_options_from([](const char* name) {
        return std::string(name) == "d3d12-prefill-columns.txt" ? std::string("8\n")
                                                                : std::string();
    });
    CHECK(eight.prefill_columns == 8);
    CHECK_FALSE(eight.rope);
}

TEST_CASE("ggml_d3d12: resident KV context accepts the bounded catalogue configuration") {
    constexpr auto model = "models/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf";
    CHECK(d3d12_flash_context_supported(model, 2048, true, GGML_TYPE_F16, GGML_TYPE_F16));
    CHECK_FALSE(d3d12_flash_context_supported(model, 2049, true, GGML_TYPE_F16, GGML_TYPE_F16));
    CHECK_FALSE(d3d12_flash_context_supported(model, 2048, false, GGML_TYPE_F16, GGML_TYPE_F16));
    CHECK_FALSE(d3d12_flash_context_supported(model, 2048, true, GGML_TYPE_Q8_0, GGML_TYPE_F16));
    CHECK_FALSE(
        d3d12_flash_context_supported("other.gguf", 2048, true, GGML_TYPE_F16, GGML_TYPE_F16));
}

TEST_CASE("D3D12 expert slices match native MUL_MAT_ID across tokens and lanes") {
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int lanes : {1, 2, 4}) {
            ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, false}));
            REQUIRE(ctx);
            ggml_backend_ptr native(ggml_backend_cpu_init());
            REQUIRE(native);
            ggml_backend_cpu_set_n_threads(native.get(), 1);
            auto* w = ggml_new_tensor_3d(ctx.get(), type, 256, 16, 3);
            auto* x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 256, lanes, 2);
            auto* ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, 2);
            int32_t route[] = {2, 1, 2, -1, 0, 2, 1, 0};
            std::memcpy(ids->data, route, sizeof(route));
            std::vector<float> f(256 * 16 * 3);
            std::mt19937 rng(481);
            for (float& v : f)
                v = std::uniform_real_distribution<float>(-1, 1)(rng);
            ggml_quantize_chunk(type, f.data(), w->data, 0, 48, 256, nullptr);
            std::memcpy(x->data, f.data(), ggml_nbytes(x));
            auto* y = ggml_mul_mat_id(ctx.get(), w, x, ids);
            auto* graph = ggml_new_graph_custom(ctx.get(), 64, false);
            ggml_build_forward_expand(graph, y);
            REQUIRE(ggml_backend_graph_compute(native.get(), graph) == GGML_STATUS_SUCCESS);
            std::vector<ExpertSlice> plan;
            CHECK_FALSE(expert_slices(y, 1, plan));
            REQUIRE(expert_slices(y, 2, plan));
            REQUIRE(plan.size() == 8);
            for (size_t i = 0; i < plan.size(); ++i) {
                const auto& s = plan[i];
                CHECK(s.output == i * 16 * sizeof(float));
                auto* ref = static_cast<float*>(y->data) + 16 * i;
                if (s.skip) {
                    for (int j = 0; j < 16; ++j)
                        CHECK(ref[j] == 0);
                    continue;
                }
                auto* a = ggml_view_2d(ctx.get(), w, 256, 16, w->nb[1], s.weight);
                auto* b = ggml_view_1d(ctx.get(), x, 256, s.input);
                auto* dense = ggml_mul_mat(ctx.get(), a, b);
                ggml_graph_clear(graph);
                ggml_build_forward_expand(graph, dense);
                REQUIRE(ggml_backend_graph_compute(native.get(), graph) == GGML_STATUS_SUCCESS);
                for (int j = 0; j < 16; ++j)
                    CHECK(static_cast<float*>(dense->data)[j] == doctest::Approx(ref[j]));
            }
            for (int bad : {-2, 3}) {
                static_cast<int32_t*>(ids->data)[7] = bad;
                CHECK_FALSE(expert_slices(y, 2, plan));
                CHECK(plan.empty());
            }
            for (auto* tensor : {w, x, ids, y}) {
                ++tensor->nb[1];
                CHECK_FALSE(expert_layout(y, 2));
                --tensor->nb[1];
            }
            ids->type = GGML_TYPE_F32;
            CHECK_FALSE(expert_layout(y, 2));
            ids->type = GGML_TYPE_I32;
            w->type = GGML_TYPE_Q3_K;
            CHECK_FALSE(expert_layout(y, 2));
        }
    }
}
