// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// ADR 0017, experiment E1 on the host: the GPU quantizer's host twin equals
// ggml-cpu's quantize_row_q8_0 (x86 AVX2 path) and quantize_row_q8_K_ref byte
// for byte. Cases after Chorss/xllama 6d8ad64 and 621985e (MIT).

#include <doctest/doctest.h>

#include "xllama/d3d12_q8_quant.h"

#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace xllama;

namespace {

std::uint32_t as_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float from_bits(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// The divisions below compare with this CPU's divss, so the NaN rules hold on
// x86 only.
constexpr bool kX86 =
#if defined(__x86_64__) || defined(_M_X64)
    true;
#else
    false;
#endif

// The CPU reference the console runs is ggml-cpu's x86 AVX2 + F16C build; with
// other ggml-cpu builds quantize_row_q8_0 takes another path and the contract
// does not apply. What matters is how ggml-cpu was compiled, not this file.
bool ggml_is_console_reference() {
    return kX86 && ggml_cpu_has_avx2() != 0 && ggml_cpu_has_f16c() != 0;
}

void check_quant_equal(ggml_type at, const std::vector<float>& x) {
    const int k = static_cast<int>(x.size());
    const std::size_t row = ggml_row_size(at, k);
    std::vector<std::uint8_t> want(row), got(row, 0xcd);
    ggml_get_type_traits_cpu(at)->from_float(x.data(), want.data(), k);
    if (at == GGML_TYPE_Q8_0)
        d3d12_quantize_q8_0_emulate(x.data(), k, got.data());
    else
        d3d12_quantize_q8_K_emulate(x.data(), k, got.data());
    std::size_t first = row;
    for (std::size_t i = 0; i < row; ++i)
        if (want[i] != got[i]) {
            first = i;
            break;
        }
    CAPTURE(first);
    CHECK(first == row);
}

// The reference's serial first-index maximum, against the twin's parallel tree.
std::vector<std::uint8_t> serial_q8_K(const std::vector<float>& x) {
    const int k = static_cast<int>(x.size());
    std::vector<std::uint8_t> out(static_cast<std::size_t>(k / 256) * kD3d12Q8_KBlockBytes, 0);
    for (int b = 0; b < k / 256; ++b) {
        const float* xb = x.data() + b * 256;
        std::uint8_t* o = out.data() + static_cast<std::size_t>(b) * kD3d12Q8_KBlockBytes;
        float amax = 0.0f, mx = 0.0f;
        for (int j = 0; j < 256; ++j)
            if (std::fabs(xb[j]) > amax) {
                amax = std::fabs(xb[j]);
                mx = xb[j];
            }
        if (amax == 0.0f)
            continue;
        const std::uint32_t is = d3d12_f32_div_rn(as_bits(-127.0f), as_bits(mx));
        std::int32_t sums[16] = {};
        for (int j = 0; j < 256; ++j) {
            volatile float fv = from_bits(is) * xb[j];
            const float p = fv;
            std::int32_t v = 0;
            if (std::isfinite(p))
                v = static_cast<std::int32_t>(as_bits(p + 12582912.0f) & 0x007fffffu) - 0x00400000;
            v = std::min(127, v);
            const auto q = static_cast<std::int8_t>(static_cast<std::uint8_t>(v & 0xff));
            o[4 + j] = static_cast<std::uint8_t>(q);
            sums[j / 16] += q;
        }
        for (int g = 0; g < 16; ++g) {
            const auto s16 = static_cast<std::int16_t>(sums[g]);
            std::memcpy(o + 260 + g * 2, &s16, 2);
        }
        const std::uint32_t d = d3d12_f32_div_rn(as_bits(1.0f), is);
        std::memcpy(o, &d, 4);
    }
    return out;
}

} // namespace

TEST_CASE("d3d12_q8_quant: integer division equals correctly rounded fp32 division") {
    std::mt19937 rng(11);
    std::uniform_int_distribution<std::uint32_t> any;
    const std::uint32_t special[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x007fffffu,
                                     0x00800000u, 0x3f800000u, 0x42fe0000u, 0x7f7fffffu,
                                     0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u};
    auto check = [](std::uint32_t a, std::uint32_t b) {
        const std::uint32_t got = d3d12_f32_div_rn(a, b);
        volatile float fa = from_bits(a), fb = from_bits(b);
        const std::uint32_t want = as_bits(fa / fb);
        CAPTURE(a);
        CAPTURE(b);
        if (std::isnan(from_bits(want)))
            CHECK(std::isnan(from_bits(got)));
        else
            CHECK(got == want);
    };
    for (std::uint32_t a : special)
        for (std::uint32_t b : special)
            check(a, b);
    for (int i = 0; i < 200000; ++i)
        check(any(rng), any(rng));
    // The two divisions the quantizers make, over every activation scale.
    for (int i = 0; i < 200000; ++i) {
        const std::uint32_t m = any(rng) & 0x7fffffffu;
        check(m, as_bits(127.0f));
        check(as_bits(127.0f), m);
        check(as_bits(-127.0f), m | (any(rng) & 0x80000000u));
    }
}

TEST_CASE("d3d12_q8_quant: x86 NaN rules of the integer division") {
    if (!kX86)
        return;
    // divss returns the first NaN operand quieted, or the default NaN.
    for (const std::uint32_t a : {0x7fc12345u, 0xff800001u, 0x3f800000u})
        for (const std::uint32_t b : {0x7f812345u, 0x3f800000u, 0x00000000u}) {
            volatile float fa = from_bits(a), fb = from_bits(b);
            CAPTURE(a);
            CAPTURE(b);
            CHECK(d3d12_f32_div_rn(a, b) == as_bits(fa / fb));
        }
}

TEST_CASE("d3d12_q8_quant: fp16 conversion equals ggml's") {
    std::mt19937 rng(5);
    std::uniform_int_distribution<std::uint32_t> any;
    auto check = [](std::uint32_t a) {
        if (std::isnan(from_bits(a)))
            return; // ggml's scalar fallback and F16C keep different payloads
        const std::uint16_t want = ggml_fp32_to_fp16(from_bits(a));
        CAPTURE(a);
        CHECK(d3d12_f32_to_f16_rn(a) == want);
    };
    for (std::uint32_t a = 0x33000000u; a < 0x33800000u; a += 0x1001u) // around fp16 denormals
        check(a);
    for (std::uint32_t a = 0x477fe000u; a < 0x47800000u; ++a) // around 65504 and overflow
        check(a);
    for (int i = 0; i < 300000; ++i)
        check(any(rng));
    check(0x7f800000u);
    check(0xff800000u);
}

TEST_CASE("d3d12_q8_quant: host twin equals ggml byte for byte") {
    if (!ggml_is_console_reference()) {
        MESSAGE("ggml-cpu is not an x86 AVX2 + F16C build: the console's q8_0 reference is not "
                "compiled here");
        return;
    }
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const ggml_type types[] = {GGML_TYPE_Q8_0, GGML_TYPE_Q8_K};
    for (ggml_type at : types) {
        CAPTURE(ggml_type_name(at));
        // Activation-like rows over many scales, including subnormal blocks.
        const float scales[] = {1.0f, 1e-3f, 37.5f, 1e-30f, 1e-38f, 1e-42f, 3e30f};
        for (float s : scales) {
            CAPTURE(s);
            // q8_K: below |max| ~ 127 / FLT_MAX iscale overflows and ggml's
            // nearest_int asserts (Debug); not an input the reference defines.
            if (at == GGML_TYPE_Q8_K && s < 1e-36f)
                continue;
            for (int rep = 0; rep < 20; ++rep) {
                std::vector<float> x(2048);
                for (float& v : x)
                    v = nd(rng) * s;
                check_quant_equal(at, x);
            }
        }
        // Rounding ties: max 127 makes the multiplier exactly 1 (q8_0) or -1
        // (q8_K), so k + 0.5 lands on a tie in both.
        std::vector<float> ties(512);
        for (std::size_t i = 0; i < ties.size(); ++i)
            ties[i] =
                (i % 32 == 0) ? 127.0f : static_cast<float>(static_cast<int>(i % 200) - 100) + 0.5f;
        check_quant_equal(at, ties);
        // Equal magnitudes of both signs: q8_K keeps the first one's sign.
        std::vector<float> pm(256, 0.25f);
        pm[3] = -5.0f;
        pm[9] = 5.0f;
        check_quant_equal(at, pm);
        pm[3] = 5.0f;
        pm[9] = -5.0f;
        check_quant_equal(at, pm);
        // Equal |x| of both signs in different lanes and at the block's ends.
        const int tie_pairs[][2] = {{7, 8},     {8, 7},   {0, 255},   {255, 0}, {15, 16},
                                    {127, 128}, {248, 7}, {100, 101}, {31, 224}};
        for (const auto& tp : tie_pairs) {
            CAPTURE(tp[0]);
            CAPTURE(tp[1]);
            std::vector<float> tie(256);
            for (float& v : tie)
                v = nd(rng);
            tie[tp[0]] = -9.75f;
            tie[tp[1]] = 9.75f;
            check_quant_equal(at, tie);
            tie[tp[0]] = 9.75f;
            tie[tp[1]] = -9.75f;
            check_quant_equal(at, tie);
        }
        // The same |max| in every lane, alternating signs.
        std::vector<float> every(256, 0.5f);
        for (int t = 0; t < 32; ++t)
            every[t * 8 + (t % 8)] = t % 2 ? 3.0f : -3.0f;
        check_quant_equal(at, every);
        // Subnormals next to a normal maximum.
        std::vector<float> sub(512);
        for (std::size_t i = 0; i < sub.size(); ++i)
            sub[i] = i % 3 ? from_bits(static_cast<std::uint32_t>(1u + i * 4099u) & 0x807fffffu)
                           : nd(rng);
        check_quant_equal(at, sub);
        // Decode widths of the catalogue models: LFM2.5-1.2B (2048, 8192),
        // Qwen2.5-Coder-1.5B (1536, 8960), Qwen2.5-Coder-3B (2048, 11008).
        for (const int wide : {1536, 2048, 8192, 8960, 11008}) {
            std::vector<float> xw(static_cast<std::size_t>(wide));
            for (float& v : xw)
                v = nd(rng) * 4.0f;
            check_quant_equal(at, xw);
        }
        // All-zero and (q8_0 only, see above) single-subnormal blocks.
        std::vector<float> z(256, 0.0f);
        check_quant_equal(at, z);
        if (at == GGML_TYPE_Q8_K)
            continue;
        z[17] = from_bits(1u);
        check_quant_equal(at, z);
        z[17] = -from_bits(0x00400000u);
        check_quant_equal(at, z);
        // NaNs (q8_0 only: q8_K's nearest_int asserts on NaN in Debug) at
        // every position of the AVX2 max tree, with payloads and both signs.
        for (int pos = 0; pos < 32; ++pos) {
            std::vector<float> nan_row(64);
            for (float& v : nan_row)
                v = nd(rng);
            nan_row[static_cast<std::size_t>(pos)] = from_bits(pos % 2 ? 0xffc00000u : 0x7fc12345u);
            nan_row[static_cast<std::size_t>(32 + (pos * 7) % 32)] = from_bits(0x7f800001u);
            check_quant_equal(at, nan_row);
        }
    }
}

TEST_CASE("d3d12_q8_quant: q8_K parallel maximum equals the serial one on NaN and inf") {
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float specials[] = {from_bits(0x7fc00000u), from_bits(0xffc12345u),
                              from_bits(0x7f800001u), std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()};
    for (const float sp : specials)
        for (const int pos : {0, 7, 8, 31, 128, 255}) {
            CAPTURE(as_bits(sp));
            CAPTURE(pos);
            std::vector<float> x(512);
            for (float& v : x)
                v = nd(rng);
            x[static_cast<std::size_t>(pos)] = sp;
            x[static_cast<std::size_t>(256 + (pos * 37) % 256)] = sp;
            if (pos % 2)
                x[static_cast<std::size_t>(pos ^ 8)] = -sp; // a second special, neighbouring lane
            std::vector<std::uint8_t> got(2 * kD3d12Q8_KBlockBytes, 0xcd);
            d3d12_quantize_q8_K_emulate(x.data(), 512, got.data());
            CHECK(got == serial_q8_K(x));
        }
    // A block of only NaN is a zero block, as in the reference.
    std::vector<float> nan_only(256, from_bits(0x7fc00000u));
    std::vector<std::uint8_t> got(kD3d12Q8_KBlockBytes, 0xcd);
    d3d12_quantize_q8_K_emulate(nan_only.data(), 256, got.data());
    CHECK(got == std::vector<std::uint8_t>(kD3d12Q8_KBlockBytes, 0));
    CHECK(serial_q8_K(nan_only) == got);
}
