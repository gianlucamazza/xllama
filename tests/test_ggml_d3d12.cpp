// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "test_tmpdir.h"
#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include "../src/bridge/d3d12_cache_selftest.h"
#include "xllama/d3d12_quant_cache.h"
#include "xllama/ggml_d3d12.h"

#include "ggml-cpu.h"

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
    CHECK_FALSE(d3d12_weight_type_supported(GGML_TYPE_Q8_0));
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
    t.src0_type = GGML_TYPE_Q8_0;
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
    CHECK_FALSE(d3d12_mm_dispatch(5, 3, 2).ok); // only 1 and 4 have kernels
    CHECK_FALSE(d3d12_mm_dispatch(std::numeric_limits<std::int64_t>::max(), 1, 4).ok);
    CHECK_FALSE(d3d12_mm_dispatch(5, std::numeric_limits<std::int64_t>::max(), 4).ok);
}

TEST_CASE("ggml_d3d12: four-column prefill needs an explicit knob, a batch and a c4 kernel") {
    CHECK(d3d12_prefill_columns("4") == 4);
    CHECK(d3d12_prefill_columns(" \t4\r\n") == 4);
    for (const auto* config :
         {"", "1", "0", "2", "-4", "44", "4garbage", "4\n1", "99999999999999999999999999"})
        CHECK(d3d12_prefill_columns(config) == 1);
    CHECK(d3d12_prefill_columns(std::string_view("4\0", 2)) == 1);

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
        // 9 super-blocks: 1890-byte rows, odd rows start 2-byte aligned.
        {GGML_TYPE_Q6_K, 6, 2304},
        // Coder-3B ffn_down width: 43 super-blocks, 9030-byte rows.
        {GGML_TYPE_Q6_K, 3, 11008},
        {GGML_TYPE_Q4_0, 5, 2304},
        {GGML_TYPE_Q5_K, 5, 2304},
        // One IQ3_XXS super-block: 98-byte rows, 2-byte aligned.
        {GGML_TYPE_IQ3_XXS, 6, 256},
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

TEST_CASE("ggml_d3d12: segment rules (#753)") {
    const ggml_init_params params = {64 * ggml_tensor_overhead(), nullptr, true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    REQUIRE(ctx);
    const auto cpu = ggml_backend_cpu_buffer_type();
    // The CPU buft plays both bound roles on the host, as in the bias ADD
    // view test; owners are unallocated (no_alloc), which the rules accept.
    auto* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2048, 3);
    CHECK(d3d12_segment_supported(ggml_rms_norm(ctx.get(), x, 1e-6f), cpu, cpu));
    CHECK(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), x, 1e-6f), cpu, cpu));

    auto* a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 128, 4);
    auto* b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 128, 4);
    CHECK(d3d12_segment_supported(ggml_add(ctx.get(), a, b), cpu, cpu));
    CHECK(d3d12_segment_supported(ggml_mul(ctx.get(), a, b), cpu, cpu));
    auto* gamma = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 128);
    CHECK(d3d12_segment_supported(ggml_mul(ctx.get(), a, gamma), cpu, cpu));
    // A partial broadcast (2 rows over 4) is ggml-legal but not a segment
    // shape: it falls back to the CPU.
    auto* b2 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 128, 2);
    CHECK_FALSE(d3d12_segment_supported(ggml_add(ctx.get(), a, b2), cpu, cpu));
    // A scalar broadcast has b->ne[0] != a->ne[0].
    auto* scalar = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    CHECK_FALSE(d3d12_segment_supported(ggml_mul(ctx.get(), a, scalar), cpu, cpu));

    auto* gate_up = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 2);
    CHECK(d3d12_segment_supported(ggml_swiglu(ctx.get(), gate_up), cpu, cpu));
    CHECK(d3d12_segment_supported(ggml_geglu(ctx.get(), gate_up), cpu, cpu));
    CHECK_FALSE(d3d12_segment_supported(ggml_reglu(ctx.get(), gate_up), cpu, cpu));
    auto* gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 128, 2);
    auto* up = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 128, 2);
    CHECK(d3d12_segment_supported(ggml_swiglu_split(ctx.get(), gate, up), cpu, cpu));

    // Non-F32 tensors stay on the CPU.
    auto* x16 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 128, 4);
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm(ctx.get(), x16, 1e-6f), cpu, cpu));

    // Dispatch limits: rows are Dispatch y, elements per row span Dispatch x.
    auto* tall = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, std::int64_t(kD3d12MaxGroups) + 1);
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm(ctx.get(), tall, 1e-6f), cpu, cpu));
    auto* wide = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32,
                                    std::int64_t(kD3d12MaxGroups) * kD3d12AddThreads + 1);
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm(ctx.get(), wide, 1e-6f), cpu, cpu));

    // Views: an odd byte offset and a stride past the owner are refused; a
    // padded view inside the owner is fine.
    auto* storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1024);
    auto* padded = ggml_view_2d(ctx.get(), storage, 129, 2, 136 * sizeof(float), sizeof(float));
    CHECK(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), padded, 1e-6f), cpu, cpu));
    auto* odd = ggml_view_2d(ctx.get(), storage, 129, 2, 136 * sizeof(float), 2);
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), odd, 1e-6f), cpu, cpu));
    auto* beyond = ggml_view_2d(ctx.get(), storage, 129, 2, 1000 * sizeof(float), sizeof(float));
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), beyond, 1e-6f), cpu, cpu));
    // Overlapping rows (stride below the row width) are not uniform rows.
    auto* overlap = ggml_view_2d(ctx.get(), storage, 129, 2, 128 * sizeof(float), sizeof(float));
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), overlap, 1e-6f), cpu, cpu));
    // A 3-D view whose nb[2] breaks the flattened row stride is refused.
    auto* broken3d = ggml_view_3d(ctx.get(), storage, 32, 2, 2, 64 * sizeof(float),
                                  100 * sizeof(float), 0);
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), broken3d, 1e-6f), cpu, cpu));
    auto* flat3d = ggml_view_3d(ctx.get(), storage, 32, 2, 2, 64 * sizeof(float),
                                128 * sizeof(float), 0);
    CHECK(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), flat3d, 1e-6f), cpu, cpu));

    // The last structured index must fit uint32 (the bias ADD discipline).
    const auto max_index = std::numeric_limits<std::uint32_t>::max();
    auto* large = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, std::int64_t(max_index) + 3);
    const std::size_t last_stride = (std::size_t(max_index) - 129 + 1) * sizeof(float);
    auto* exact = ggml_view_2d(ctx.get(), large, 129, 2, last_stride, sizeof(float));
    auto* wrap = ggml_view_2d(ctx.get(), large, 129, 2, last_stride + sizeof(float), sizeof(float));
    CHECK(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), exact, 1e-6f), cpu, cpu));
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm_inplace(ctx.get(), wrap, 1e-6f), cpu, cpu));

    CHECK_FALSE(d3d12_segment_supported(nullptr, cpu, cpu));
    CHECK_FALSE(d3d12_segment_supported(ggml_rms_norm(ctx.get(), x, 1e-6f), cpu, nullptr));
}

namespace {

// NMSE of an emulation output against a float64 reference computed by `ref`.
template <class Ref>
double segment_nmse(const std::vector<float>& y, std::size_t y_stride, int n, int rows, Ref ref) {
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < n; ++i) {
            const double want = ref(r, i);
            const double got = y[static_cast<std::size_t>(r) * y_stride + i];
            num += (got - want) * (got - want);
            den += want * want;
        }
    return den > 0.0 ? num / den : num;
}

std::vector<float> segment_input(std::mt19937& rng, std::size_t count, float scale = 1.0f) {
    std::uniform_real_distribution<float> uni(-scale, scale);
    std::vector<float> v(count);
    for (float& e : v)
        e = uni(rng);
    return v;
}

} // namespace

TEST_CASE("ggml_d3d12: segment binary emulation is bit-exact (#753)") {
    std::mt19937 rng(753u);
    const int n = 129, rows = 3;
    const std::size_t a_stride = n + 3, b_stride = n + 1, y_stride = n + 5;
    std::vector<float> a = segment_input(rng, a_stride * rows);
    std::vector<float> b = segment_input(rng, b_stride * rows);
    // Edge values: signed zeros, denormals, infinities, rounding ties.
    a[0] = -0.0f;
    b[0] = -0.0f;
    a[1] = 1.0f;
    b[1] = std::nextafter(1.0f, 2.0f);
    a[2] = std::numeric_limits<float>::denorm_min();
    b[2] = 0x1p-24f;
    a[3] = std::numeric_limits<float>::infinity();
    b[3] = 2.0f;
    a[4] = -std::numeric_limits<float>::infinity();
    b[4] = -1.0f;
    for (const bool is_mul : {false, true}) {
        for (const int b_rows : {1, rows}) {
            std::vector<float> y(y_stride * rows, -7.0f);
            d3d12_binary_emulate(is_mul, a.data(), a_stride, b.data(), b_stride, b_rows, y.data(),
                                 y_stride, n, rows);
            for (int r = 0; r < rows; ++r) {
                for (int i = 0; i < n; ++i) {
                    const double av = a[static_cast<std::size_t>(r) * a_stride + i];
                    const double bv = b[static_cast<std::size_t>(r % b_rows) * b_stride + i];
                    const float want = static_cast<float>(is_mul ? av * bv : av + bv);
                    const float got = y[static_cast<std::size_t>(r) * y_stride + i];
                    std::uint32_t gw, ww;
                    std::memcpy(&gw, &got, 4);
                    std::memcpy(&ww, &want, 4);
                    CHECK(gw == ww);
                }
                for (std::size_t p = n; p < y_stride; ++p)
                    CHECK(y[static_cast<std::size_t>(r) * y_stride + p] == -7.0f);
            }
        }
    }
}

TEST_CASE("ggml_d3d12: segment RMSNorm and GLU emulation meet the float64 NMSE gate (#753)") {
    // Declared before measurement (ADR-0010 part 1 style): NMSE <= 1e-7
    // against the float64 reference, the v5 exact-reference class.
    constexpr double kNmseLimit = 1e-7;
    std::mt19937 rng(1753u);
    for (const int n : {1, 32, 129, 2048, 8192}) {
        const int rows = 3;
        const std::size_t x_stride = static_cast<std::size_t>(n) + 3, y_stride = x_stride + 2;
        std::vector<float> x = segment_input(rng, x_stride * rows, 4.0f);
        std::vector<float> y(y_stride * rows, -7.0f);
        d3d12_rms_norm_emulate(x.data(), x_stride, y.data(), y_stride, n, rows, 1e-6f);
        const double nmse = segment_nmse(y, y_stride, n, rows, [&](int r, int i) {
            double s = 0.0;
            for (int j = 0; j < n; ++j) {
                const double v = x[static_cast<std::size_t>(r) * x_stride + j];
                s += v * v;
            }
            return x[static_cast<std::size_t>(r) * x_stride + i] /
                   std::sqrt(s / n + 1e-6);
        });
        MESSAGE("rms_norm n=" << n << " nmse=" << nmse);
        CHECK(nmse <= kNmseLimit);
    }
    // A zero row normalizes to zeros, as on the CPU.
    {
        std::vector<float> x(64, 0.0f), y(64, -7.0f);
        d3d12_rms_norm_emulate(x.data(), 64, y.data(), 64, 64, 1, 1e-6f);
        for (float v : y)
            CHECK(v == 0.0f);
    }
    for (const bool geglu : {false, true}) {
        const int n = 1024, rows = 2;
        const std::size_t a_stride = n + 1, b_stride = n + 4, y_stride = n + 2;
        std::vector<float> a = segment_input(rng, a_stride * rows, 8.0f);
        std::vector<float> b = segment_input(rng, b_stride * rows, 2.0f);
        a[0] = -100.0f;
        a[1] = 100.0f;
        a[2] = 0.0f;
        std::vector<float> y(y_stride * rows, -7.0f);
        d3d12_glu_emulate(geglu, a.data(), a_stride, b.data(), b_stride, y.data(), y_stride, n,
                          rows);
        const double nmse = segment_nmse(y, y_stride, n, rows, [&](int r, int i) {
            const double v = a[static_cast<std::size_t>(r) * a_stride + i];
            const double act = geglu ? 0.5 * v * (1.0 + std::tanh(0.79788456080286535587989211986876 *
                                                                  v * (1.0 + 0.044715 * v * v)))
                                     : v / (1.0 + std::exp(-v));
            return act * b[static_cast<std::size_t>(r) * b_stride + i];
        });
        MESSAGE("glu geglu=" << geglu << " nmse=" << nmse);
        CHECK(nmse <= kNmseLimit);
    }
}

TEST_CASE("ggml_d3d12: segment emulation is deterministic and drift stays bounded (#753)") {
    // Token-50 host evidence (findings section 3, steps 1 and 5 in host
    // form): the emulation is bit-identical run to run, and a 60-deep chain
    // of segment ops accumulates only drift-class error against the float64
    // chain — no abrupt, layer-localised jump of the kind a stale buffer or
    // a missing barrier would produce.
    std::mt19937 rng(5053u);
    const int n = 512, rows = 2;
    std::vector<float> x = segment_input(rng, n * rows, 2.0f);
    std::vector<double> ref(x.begin(), x.end());
    std::vector<float> cur = x, again = x;
    const std::vector<float> small(n * rows, 0.05f);
    auto chain = [&](std::vector<float>& v) {
        std::vector<float> t(n * rows), g(n * rows);
        d3d12_rms_norm_emulate(v.data(), n, t.data(), n, n, rows, 1e-6f);
        d3d12_glu_emulate(false, t.data(), n, small.data(), n, g.data(), n, n, rows);
        d3d12_binary_emulate(false, v.data(), n, g.data(), n, rows, v.data(), n, n, rows);
    };
    chain(again);
    std::vector<float> once = x;
    chain(once);
    CHECK(again == once);
    double prev_nmse = 0.0;
    for (int layer = 0; layer < 60; ++layer) {
        chain(cur);
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) {
                const double v = ref[static_cast<std::size_t>(r) * n + i];
                s += v * v;
            }
            const double scale = 1.0 / std::sqrt(s / n + 1e-6);
            for (int i = 0; i < n; ++i) {
                double& v = ref[static_cast<std::size_t>(r) * n + i];
                const double t = v * scale;
                v += t / (1.0 + std::exp(-t)) * 0.05;
            }
        }
        const double nmse = segment_nmse(cur, n, n, rows, [&](int r, int i) {
            return ref[static_cast<std::size_t>(r) * n + i];
        });
        CHECK(nmse <= 1e-6);
        CHECK(nmse <= prev_nmse + 1e-7); // gradual growth, no abrupt spike
        prev_nmse = nmse;
    }
    MESSAGE("60-layer chain final nmse=" << prev_nmse);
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
    CHECK(llama_decode(ctx, llama_batch_get_one(toks.data(), n)) == 0);
    const int n_verify = 1 + kSpecDraftKDefault;
    llama_batch b = llama_batch_init(n_verify, 0, 1);
    for (int i = 0; i < n_verify; ++i) {
        b.token[i] = toks[static_cast<std::size_t>(i % n)];
        b.pos[i] = n + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = n_verify;
    CHECK(llama_decode(ctx, b) == 0);
    llama_batch_free(b);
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
    CHECK(format_d3d12_phase("decode", s).find("gpu_ms=unavailable") != std::string::npos);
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

TEST_CASE("d3d12 backend options: read from the six knob files, off unless asked (#1024, #753)") {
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
    // The backend reads exactly these files, each once.
    std::sort(asked.begin(), asked.end());
    CHECK(asked == std::vector<std::string>{"d3d12-bias-add.txt", "d3d12-dispatch-timing.txt",
                                            "d3d12-gpu-quant.txt", "d3d12-prefill-columns.txt",
                                            "d3d12-rope.txt", "d3d12-segment.txt"});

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

    // One knob does not switch another on, and a value that is not the knob's
    // "on" stays off (the parsers of d3d12_flag_enabled / d3d12_prefill_columns).
    const auto one = xllama::d3d12_backend_options_from([](const char* name) {
        const std::string n(name);
        if (n == "d3d12-rope.txt")
            return std::string("1");
        if (n == "d3d12-bias-add.txt")
            return std::string("yes");
        if (n == "d3d12-prefill-columns.txt")
            return std::string("8");
        return std::string();
    });
    CHECK(one.rope);
    CHECK_FALSE(one.bias_add);
    CHECK_FALSE(one.gpu_quant);
    CHECK_FALSE(one.dispatch_timing);
    CHECK(one.prefill_columns == 1);
    CHECK_FALSE(one.segment);
}
