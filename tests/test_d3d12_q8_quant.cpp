// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Independent implementation; prior art: Chorss's GPU quantizer
// (see docs/community-forks.md).

#include "xllama/d3d12_q8_quant.h"

#include <doctest/doctest.h>

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #define XLLAMA_Q8_TWIN_X86 1
#endif

#if defined(__GNUC__) && defined(__x86_64__)
    #include <immintrin.h>
#endif

using namespace xllama;

namespace {

std::uint32_t u32_from_f32(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float f32_from_u32(std::uint32_t u) {
    float x = 0;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

std::uint16_t u16_from_f16_bits(ggml_fp16_t h) {
    std::uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

bool console_reference_isa() {
    return ggml_cpu_has_avx2() != 0 && ggml_cpu_has_f16c() != 0;
}

bool require_console_reference() {
    return std::getenv("XLLAMA_REQUIRE_Q8_QUANT_TWIN") != nullptr;
}

bool skip_or_fail_without_reference() {
    if (console_reference_isa())
        return false;
    if (require_console_reference()) {
        FAIL("Q8 host-twin byte tests need AVX2+F16C ggml-cpu; "
             "XLLAMA_REQUIRE_Q8_QUANT_TWIN is set so a skip is a failure");
        return true;
    }
    MESSAGE("SKIP: needs AVX2+F16C ggml-cpu (the console Q8_0 reference)");
    return true;
}

std::uint32_t hw_div(std::uint32_t a, std::uint32_t b) {
    const float fa = f32_from_u32(a);
    const float fb = f32_from_u32(b);
    const float fc = fa / fb;
    return u32_from_f32(fc);
}

#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((target("f16c"))) std::uint16_t hw_f16c(float x) {
    return static_cast<std::uint16_t>(_cvtss_sh(x, 0));
}
#endif

const ggml_from_float_t q8_0_from_float() {
    ggml_cpu_init();
    const ggml_type_traits_cpu* t = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    REQUIRE(t != nullptr);
    REQUIRE(t->from_float != nullptr);
    return t->from_float;
}

const ggml_from_float_t q8_K_from_float() {
    ggml_cpu_init();
    const ggml_type_traits_cpu* t = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    REQUIRE(t != nullptr);
    REQUIRE(t->from_float != nullptr);
    return t->from_float;
}

int mismatch_count(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
    int bad = 0;
    for (std::size_t i = 0; i < n; ++i)
        if (a[i] != b[i])
            ++bad;
    return bad;
}

// Serial first-index |x| search, same rule as quantize_row_q8_K_ref.
float serial_q8_K_max(const float* x) {
    float amax = 0.f;
    float mx = 0.f;
    for (int j = 0; j < kD3d12Q8KBlockK; ++j) {
        const float ax = std::fabs(x[j]);
        if (ax > amax) {
            amax = ax;
            mx = x[j];
        }
    }
    return mx;
}

std::vector<float> load_f32_rows(const char* name, int row, int n_rows) {
    std::string path = std::string(XLLAMA_TEST_FIXTURE_DIR) + "/q8_quant_activations/" + name;
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), path);
    in.seekg(0, std::ios::end);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    in.seekg(0);
    REQUIRE(bytes % sizeof(float) == 0);
    const std::size_t n = bytes / sizeof(float);
    REQUIRE(n == static_cast<std::size_t>(row) * static_cast<std::size_t>(n_rows));
    std::vector<float> v(n);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    REQUIRE(in.good());
    return v;
}

void fill_scaled(std::vector<float>& v, unsigned seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    for (float& x : v)
        x = uni(rng) * scale;
}

} // namespace

TEST_CASE("q8 host twin: CI requires the AVX2+F16C byte path") {
    if (require_console_reference()) {
        CHECK(ggml_cpu_has_avx2() != 0);
        CHECK(ggml_cpu_has_f16c() != 0);
    }
}

TEST_CASE("d3d12_f32_div_rn: specials against hardware binary32 division") {
    const std::uint32_t snan = 0x7f800001u;
    const std::uint32_t qnan = 0x7fc00001u;
    const std::uint32_t pinf = 0x7f800000u;
    const std::uint32_t ninf = 0xff800000u;
    const std::uint32_t pz = 0x00000000u;
    const std::uint32_t nz = 0x80000000u;
    const std::uint32_t min_sub = 0x00000001u;
    const std::uint32_t max_sub = 0x007fffffu;
    const std::uint32_t min_norm = 0x00800000u;
    const std::uint32_t one = u32_from_f32(1.f);
    const std::uint32_t c127 = u32_from_f32(127.f);
    const std::uint32_t fmax = u32_from_f32(std::numeric_limits<float>::max());

    const std::uint32_t vals[] = {pz,          nz,          min_sub,     max_sub,    min_norm, one,
                                  c127,        fmax,        pinf,        ninf,       qnan,     snan,
                                  0x80000001u, 0xffc00001u, 0x3f800000u, 0xbf800000u};

    int finite_bad = 0;
    int special_bad = 0;
    for (std::uint32_t a : vals) {
        for (std::uint32_t b : vals) {
            const std::uint32_t got = d3d12_f32_div_rn(a, b);
            const bool a_nan = (a & 0x7fffffffu) > 0x7f800000u;
            const bool b_nan = (b & 0x7fffffffu) > 0x7f800000u;
            const bool a_inf = (a & 0x7fffffffu) == 0x7f800000u;
            const bool b_inf = (b & 0x7fffffffu) == 0x7f800000u;
            const bool a_z = (a & 0x7fffffffu) == 0u;
            const bool b_z = (b & 0x7fffffffu) == 0u;
            if (a_nan || b_nan || (a_inf && b_inf) || (a_z && b_z)) {
#if defined(XLLAMA_Q8_TWIN_X86)
                std::uint32_t want = 0;
                if (a_nan)
                    want = a | 0x00400000u;
                else if (b_nan)
                    want = b | 0x00400000u;
                else
                    want = 0xFFC00000u;
                if (got != want)
                    ++special_bad;
#endif
                continue;
            }
            const std::uint32_t hw = hw_div(a, b);
            if (got != hw)
                ++finite_bad;
        }
    }
    CHECK(finite_bad == 0);
#if defined(XLLAMA_Q8_TWIN_X86)
    CHECK(special_bad == 0);
#endif
}

TEST_CASE("d3d12_f32_div_rn: x86 DIVSS NaN operand order") {
#if defined(XLLAMA_Q8_TWIN_X86)
    const std::uint32_t a_snan = 0x7f800002u;
    const std::uint32_t b_qnan = 0xffc00003u;
    CHECK(d3d12_f32_div_rn(a_snan, b_qnan) == (a_snan | 0x00400000u));
    CHECK(d3d12_f32_div_rn(u32_from_f32(1.f), b_qnan) == b_qnan);
    CHECK(d3d12_f32_div_rn(0x7f800000u, 0xff800000u) == 0xFFC00000u);
    CHECK(d3d12_f32_div_rn(0x00000000u, 0x80000000u) == 0xFFC00000u);
#else
    MESSAGE("SKIP: DIVSS NaN rules are x86");
    return;
#endif
}

TEST_CASE("d3d12_f32_div_rn: 200k random bit pairs against hardware") {
    std::mt19937 rng(0xC0FFEEu);
    std::uniform_int_distribution<std::uint32_t> bits;
    int bad = 0;
    constexpr int n = 200000;
    for (int i = 0; i < n; ++i) {
        const std::uint32_t a = bits(rng);
        const std::uint32_t b = bits(rng);
        const std::uint32_t a_abs = a & 0x7fffffffu;
        const std::uint32_t b_abs = b & 0x7fffffffu;
        if (a_abs > 0x7f800000u || b_abs > 0x7f800000u)
            continue;
        if ((a_abs == 0x7f800000u && b_abs == 0x7f800000u) || (a_abs == 0u && b_abs == 0u))
            continue;
        if (d3d12_f32_div_rn(a, b) != hw_div(a, b))
            ++bad;
    }
    CHECK(bad == 0);
}

TEST_CASE("d3d12_f32_div_rn: the four quantizer ratios across every exponent") {
    const std::uint32_t c127 = u32_from_f32(127.f);
    const std::uint32_t cm127 = u32_from_f32(-127.f);
    const std::uint32_t one = u32_from_f32(1.f);
    const std::uint32_t fracs[] = {0u, 1u, 0x1u << 10, 0x3fffffu, 0x7fffffu};
    int bad = 0;
    for (std::uint32_t e = 0; e < 255; ++e) {
        for (std::uint32_t f : fracs) {
            const std::uint32_t amax = (e << 23) | f;
            if ((amax & 0x7fffffffu) > 0x7f800000u)
                continue;
            const std::uint32_t r0 = d3d12_f32_div_rn(amax, c127);
            const std::uint32_t r1 = d3d12_f32_div_rn(c127, amax);
            if (r0 != hw_div(amax, c127) || r1 != hw_div(c127, amax))
                ++bad;
            if (amax == 0u)
                continue;
            const std::uint32_t isc = d3d12_f32_div_rn(cm127, amax);
            const std::uint32_t d = d3d12_f32_div_rn(one, isc);
            if (isc != hw_div(cm127, amax) || d != hw_div(one, isc))
                ++bad;
            const std::uint32_t neg = amax | 0x80000000u;
            const std::uint32_t isc_n = d3d12_f32_div_rn(cm127, neg);
            const std::uint32_t d_n = d3d12_f32_div_rn(one, isc_n);
            if (isc_n != hw_div(cm127, neg) || d_n != hw_div(one, isc_n))
                ++bad;
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("d3d12_f32_to_f16_rn: zeros, inf, subnormal sweep, 65504/65520, random") {
    CHECK(d3d12_f32_to_f16_rn(0x00000000u) == 0x0000u);
    CHECK(d3d12_f32_to_f16_rn(0x80000000u) == 0x8000u);
    CHECK(d3d12_f32_to_f16_rn(0x7f800000u) == 0x7c00u);
    CHECK(d3d12_f32_to_f16_rn(0xff800000u) == 0xfc00u);

    auto ref16 = [](float x) { return u16_from_f16_bits(ggml_fp32_to_fp16(x)); };

    int sub_bad = 0;
    // Dense sweep around the fp16 subnormal range: 2^-24 .. 2^-14.
    for (int e = -30; e <= -10; ++e) {
        for (int k = 0; k < 64; ++k) {
            const float x = std::ldexp(1.f + static_cast<float>(k) / 64.f, e);
            const std::uint16_t got = d3d12_f32_to_f16_rn(u32_from_f32(x));
            if (got != ref16(x))
                ++sub_bad;
            const std::uint16_t ngot = d3d12_f32_to_f16_rn(u32_from_f32(-x));
            if (ngot != ref16(-x))
                ++sub_bad;
        }
    }
    CHECK(sub_bad == 0);

    int ov_bad = 0;
    for (int i = 0; i < 4096; ++i) {
        const float x = 65400.f + static_cast<float>(i) * 0.25f;
        if (d3d12_f32_to_f16_rn(u32_from_f32(x)) != ref16(x))
            ++ov_bad;
        if (d3d12_f32_to_f16_rn(u32_from_f32(-x)) != ref16(-x))
            ++ov_bad;
    }
    CHECK(d3d12_f32_to_f16_rn(u32_from_f32(65504.f)) == ref16(65504.f));
    CHECK(d3d12_f32_to_f16_rn(u32_from_f32(65520.f)) == 0x7c00u);
    CHECK(d3d12_f32_to_f16_rn(u32_from_f32(-65520.f)) == 0xfc00u);
    CHECK(ov_bad == 0);

    std::mt19937 rng(7u);
    std::uniform_int_distribution<std::uint32_t> bits;
    int rnd_bad = 0;
    int f16c_bad = 0;
    constexpr int n = 300000;
    for (int i = 0; i < n; ++i) {
        const std::uint32_t a = bits(rng);
        const float x = f32_from_u32(a);
        const std::uint16_t got = d3d12_f32_to_f16_rn(a);
        const bool is_nan = (a & 0x7fffffffu) > 0x7f800000u;
        // ggml_compute_fp32_to_fp16 canonicalises every NaN to 0x7E00; F16C
        // keeps the top payload bits. Finite values must match both.
        if (!is_nan && got != ref16(x))
            ++rnd_bad;
#if defined(__GNUC__) && defined(__x86_64__)
        if (got != hw_f16c(x))
            ++f16c_bad;
#endif
    }
    CHECK(rnd_bad == 0);
#if defined(__GNUC__) && defined(__x86_64__)
    CHECK(f16c_bad == 0);
#endif

    // NaN: sign kept, quiet bit set, top payload bits kept.
    const std::uint16_t n1 = d3d12_f32_to_f16_rn(0x7fc12300u);
    CHECK((n1 & 0x7c00u) == 0x7c00u);
    CHECK((n1 & 0x0200u) != 0u);
    const std::uint16_t n2 = d3d12_f32_to_f16_rn(0xffc12300u);
    CHECK((n2 & 0x8000u) != 0u);
    CHECK((n2 & 0x0200u) != 0u);
#if defined(__GNUC__) && defined(__x86_64__)
    CHECK(d3d12_f32_to_f16_rn(0x7fc12300u) == hw_f16c(f32_from_u32(0x7fc12300u)));
    CHECK(d3d12_f32_to_f16_rn(0x7f800001u) == hw_f16c(f32_from_u32(0x7f800001u)));
#endif
}

TEST_CASE("d3d12_quantize_q8_0_emulate: preconditions") {
    float x[32] = {};
    std::vector<std::uint8_t> out(kD3d12Q80BlockBytes, 0xA5);
    CHECK_FALSE(d3d12_quantize_q8_0_emulate(x, 31, out.data()));
    CHECK(out[0] == 0xA5);
    CHECK_FALSE(d3d12_quantize_q8_0_emulate(x, -32, out.data()));
    CHECK(out[0] == 0xA5);
    CHECK_FALSE(d3d12_quantize_q8_0_emulate(x, 33, out.data()));
    CHECK(d3d12_quantize_q8_0_emulate(x, 0, out.data()));
    CHECK(out[0] == 0xA5);
    CHECK(d3d12_quantize_q8_0_emulate(x, 32, out.data()));
}

TEST_CASE("d3d12_quantize_q8_K_emulate: preconditions") {
    float x[256] = {};
    std::vector<std::uint8_t> out(kD3d12Q8KBlockBytes, 0xA5);
    CHECK_FALSE(d3d12_quantize_q8_K_emulate(x, 255, out.data()));
    CHECK(out[0] == 0xA5);
    CHECK_FALSE(d3d12_quantize_q8_K_emulate(x, -256, out.data()));
    CHECK(out[0] == 0xA5);
    CHECK(d3d12_quantize_q8_K_emulate(x, 0, out.data()));
    CHECK(d3d12_quantize_q8_K_emulate(x, 256, out.data()));
}

TEST_CASE("d3d12_quantize_q8_0_emulate: byte identity with ggml AVX2") {
    if (skip_or_fail_without_reference())
        return;
    const auto from_float = q8_0_from_float();

    auto check_row = [&](const float* x, std::int64_t k) {
        const std::size_t bytes = ggml_row_size(GGML_TYPE_Q8_0, k);
        std::vector<std::uint8_t> ref(bytes, 0);
        std::vector<std::uint8_t> got(bytes, 0);
        from_float(x, ref.data(), k);
        REQUIRE(d3d12_quantize_q8_0_emulate(x, k, got.data()));
        CHECK(mismatch_count(ref.data(), got.data(), bytes) == 0);
    };

    const float scales[] = {1.f, 1e-3f, 37.5f, 1e-30f, 1e-38f, 1e-42f, 3e30f};
    const int widths[] = {32, 256, 1536, 2048, 8192, 8960, 11008};
    int seed = 1;
    for (float s : scales) {
        for (int w : widths) {
            std::vector<float> x(static_cast<std::size_t>(w));
            fill_scaled(x, static_cast<unsigned>(seed++), s);
            check_row(x.data(), w);
        }
    }

    // Exact half-to-even ties: id = 1 when amax = 127.
    {
        std::vector<float> x(32, 0.f);
        x[0] = 127.f;
        x[1] = 0.5f;
        x[2] = 1.5f;
        x[3] = 2.5f;
        x[4] = -0.5f;
        x[5] = -1.5f;
        x[6] = -2.5f;
        check_row(x.data(), 32);
    }

    {
        std::vector<float> z(32, 0.f);
        check_row(z.data(), 32);
    }
}

TEST_CASE("d3d12_quantize_q8_0_emulate: NaN and inf placements") {
    if (skip_or_fail_without_reference())
        return;
    const auto from_float = q8_0_from_float();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float snan = std::copysign(std::numeric_limits<float>::signaling_NaN(), 1.f);
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;

    auto check = [&](const std::vector<float>& x) {
        const std::size_t bytes = ggml_row_size(GGML_TYPE_Q8_0, 32);
        std::vector<std::uint8_t> ref(bytes, 0);
        std::vector<std::uint8_t> got(bytes, 0);
        from_float(x.data(), ref.data(), 32);
        REQUIRE(d3d12_quantize_q8_0_emulate(x.data(), 32, got.data()));
        CHECK(mismatch_count(ref.data(), got.data(), bytes) == 0);
    };

    const int spots[] = {0, 1, 7, 8, 15, 16, 24, 31};
    for (int p : spots) {
        std::vector<float> x(32, 0.25f);
        x[static_cast<std::size_t>(p)] = nan;
        check(x);
        x[static_cast<std::size_t>(p)] = snan;
        check(x);
        x[static_cast<std::size_t>(p)] = pinf;
        check(x);
        x[static_cast<std::size_t>(p)] = ninf;
        check(x);
    }
}

bool q8k_block_has_nonfinite(const float* x) {
    for (int j = 0; j < kD3d12Q8KBlockK; ++j) {
        const std::uint32_t mag = u32_from_f32(x[j]) & 0x7fffffffu;
        if (mag >= 0x7f800000u)
            return true;
    }
    return false;
}

// ggml nearest_int asserts |f| <= 4194303, so iscale overflow and a NaN/inf
// product are undefined in the reference. The twin documents those cases.
bool q8k_ggml_nearest_int_undefined(const float* x) {
    if (q8k_block_has_nonfinite(x))
        return true;
    const float mx = serial_q8_K_max(x);
    const std::uint32_t mag = u32_from_f32(mx) & 0x7fffffffu;
    if (mag == 0u)
        return false;
    const std::uint32_t isc = d3d12_f32_div_rn(u32_from_f32(-127.f), u32_from_f32(mx));
    return (isc & 0x7fffffffu) >= 0x7f800000u;
}

bool q8k_iscale_overflows(const float* x) {
    const float mx = serial_q8_K_max(x);
    const std::uint32_t mag = u32_from_f32(mx) & 0x7fffffffu;
    if (mag == 0u)
        return false;
    const std::uint32_t isc = d3d12_f32_div_rn(u32_from_f32(-127.f), u32_from_f32(mx));
    return (isc & 0x7fffffffu) == 0x7f800000u;
}

TEST_CASE("d3d12_quantize_q8_K_emulate: byte identity with ggml ref") {
    if (skip_or_fail_without_reference())
        return;
    const auto from_float = q8_K_from_float();

    auto check_row = [&](const float* x, std::int64_t k) {
        const std::size_t bytes = ggml_row_size(GGML_TYPE_Q8_K, k);
        std::vector<std::uint8_t> got(bytes, 0);
        REQUIRE(d3d12_quantize_q8_K_emulate(x, k, got.data()));
        const std::int64_t nb = k / kD3d12Q8KBlockK;
        for (std::int64_t b = 0; b < nb; ++b) {
            const float* row = x + b * kD3d12Q8KBlockK;
            std::uint8_t* gblk = got.data() + static_cast<std::size_t>(b) * kD3d12Q8KBlockBytes;
            if (q8k_iscale_overflows(row)) {
                // d = 1/iscale: +0 or -0. qs and bsums are 0.
                float d = 0.f;
                std::memcpy(&d, gblk, 4);
                CHECK(d == 0.f);
                CHECK(std::all_of(gblk + 4, gblk + kD3d12Q8KBlockBytes,
                                  [](std::uint8_t c) { return c == 0; }));
                continue;
            }
            if (q8k_ggml_nearest_int_undefined(row)) {
                // Documented twin output is checked in the NaN/inf case below.
                continue;
            }
            std::vector<std::uint8_t> ref(static_cast<std::size_t>(kD3d12Q8KBlockBytes), 0);
            from_float(row, ref.data(), kD3d12Q8KBlockK);
            CHECK(mismatch_count(ref.data(), gblk, static_cast<std::size_t>(kD3d12Q8KBlockBytes)) ==
                  0);
        }
    };

    const float scales[] = {1.f, 1e-3f, 37.5f, 1e-30f, 1e-38f, 1e-42f, 3e30f};
    const int widths[] = {256, 1536, 2048, 8192, 8960, 11008};
    int seed = 11;
    for (float s : scales) {
        for (int w : widths) {
            std::vector<float> x(static_cast<std::size_t>(w));
            fill_scaled(x, static_cast<unsigned>(seed++), s);
            check_row(x.data(), w);
        }
    }

    {
        std::vector<float> z(256, 0.f);
        check_row(z.data(), 256);
    }

    // Equal-|x| opposite-sign ties at lane and block edges: first index wins.
    const int ties[] = {0, 7, 8, 31, 128, 255};
    for (int p : ties) {
        std::vector<float> x(256, 0.f);
        x[0] = 1.f;
        x[static_cast<std::size_t>(p)] = -1.f;
        check_row(x.data(), 256);
        x.assign(256, 0.f);
        x[static_cast<std::size_t>(p)] = -2.f;
        x[(p + 32) % 256] = 2.f;
        check_row(x.data(), 256);
    }

    {
        std::vector<float> x(256, 0.f);
        x[3] = 4.f;
        x[3] = 4.5f; // 4.5 * iscale with max=4.5
        check_row(x.data(), 256);
        x.assign(256, 0.f);
        x[0] = 127.f;
        x[1] = 0.5f;
        x[2] = 1.5f;
        check_row(x.data(), 256);
    }

    // iscale*x is a halfway case whose extra product bits change nearest_int
    // under an FMA with the 12582912 magic add (sep=-104, fma=-105).
    {
        std::vector<float> x(256, 0.f);
        x[216] = f32_from_u32(0x3a82eeea);
        x[37] = f32_from_u32(0x3a57790d);
        check_row(x.data(), 256);
    }
}

TEST_CASE("d3d12_quantize_q8_K_emulate: NaN, inf, all-NaN, max=inf") {
    if (skip_or_fail_without_reference())
        return;
    const auto from_float = q8_K_from_float();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = std::copysign(std::numeric_limits<float>::signaling_NaN(), 1.f);
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;

    {
        std::vector<float> x(256, qnan);
        std::vector<std::uint8_t> got(kD3d12Q8KBlockBytes, 0x5A);
        REQUIRE(d3d12_quantize_q8_K_emulate(x.data(), 256, got.data()));
        CHECK(std::all_of(got.begin(), got.end(), [](std::uint8_t b) { return b == 0; }));
        // ggml's amax stays 0, so it never calls nearest_int.
        std::vector<std::uint8_t> ref(static_cast<std::size_t>(kD3d12Q8KBlockBytes), 0);
        from_float(x.data(), ref.data(), 256);
        CHECK(mismatch_count(ref.data(), got.data(),
                             static_cast<std::size_t>(kD3d12Q8KBlockBytes)) == 0);
    }

    // A NaN product trips ggml nearest_int. Replacing the NaN with 0 leaves
    // the same max and the same q at that index (non-finite product -> 0).
    auto check_nan_like_zero = [&](int p, float special) {
        std::vector<float> x(256, 0.1f);
        x[static_cast<std::size_t>(p)] = special;
        std::vector<float> clean = x;
        clean[static_cast<std::size_t>(p)] = 0.f;
        std::vector<std::uint8_t> ref(static_cast<std::size_t>(kD3d12Q8KBlockBytes), 0);
        std::vector<std::uint8_t> got(static_cast<std::size_t>(kD3d12Q8KBlockBytes), 0);
        from_float(clean.data(), ref.data(), 256);
        REQUIRE(d3d12_quantize_q8_K_emulate(x.data(), 256, got.data()));
        CHECK(got[4 + p] == 0);
        CHECK(mismatch_count(ref.data(), got.data(),
                             static_cast<std::size_t>(kD3d12Q8KBlockBytes)) == 0);
    };

    const int spots[] = {0, 7, 8, 31, 32, 128, 255};
    for (int p : spots) {
        check_nan_like_zero(p, qnan);
        check_nan_like_zero(p, snan);
    }

    auto check_max_inf = [&](float inf_v, std::uint32_t d_want) {
        std::vector<float> x(256, 0.1f);
        x[5] = inf_v;
        std::vector<std::uint8_t> got(static_cast<std::size_t>(kD3d12Q8KBlockBytes), 0x3C);
        REQUIRE(d3d12_quantize_q8_K_emulate(x.data(), 256, got.data()));
        std::uint32_t d_got = 0;
        std::memcpy(&d_got, got.data(), 4);
        CHECK(d_got == d_want);
        CHECK(std::all_of(got.begin() + 4, got.begin() + 4 + 256,
                          [](std::uint8_t b) { return b == 0; }));
    };
    // max = +inf => iscale = -0 => d = -inf. max = -inf => iscale = +0 => d = +inf.
    check_max_inf(pinf, 0xff800000u);
    check_max_inf(ninf, 0x7f800000u);

    for (int p : spots) {
        std::vector<float> x(256, 0.1f);
        x[static_cast<std::size_t>(p)] = pinf;
        std::vector<std::uint8_t> got(static_cast<std::size_t>(kD3d12Q8KBlockBytes), 0);
        REQUIRE(d3d12_quantize_q8_K_emulate(x.data(), 256, got.data()));
        std::uint32_t d_got = 0;
        std::memcpy(&d_got, got.data(), 4);
        CHECK(d_got == 0xff800000u);
        CHECK(got[4 + p] == 0);
        x[static_cast<std::size_t>(p)] = ninf;
        REQUIRE(d3d12_quantize_q8_K_emulate(x.data(), 256, got.data()));
        std::memcpy(&d_got, got.data(), 4);
        CHECK(d_got == 0x7f800000u);
        CHECK(got[4 + p] == 0);
    }
}

TEST_CASE("d3d12_quantize_q8_K_emulate: iscale overflow is documented, not skipped") {
    // |max| = min subnormal: -127/max overflows. ggml's nearest_int is undefined
    // (assert |f| <= 4194303). The twin stores q = 0 and d = 0.
    std::vector<float> x(256, 0.f);
    x[0] = std::numeric_limits<float>::denorm_min();
    std::vector<std::uint8_t> got(kD3d12Q8KBlockBytes, 0x11);
    REQUIRE(d3d12_quantize_q8_K_emulate(x.data(), 256, got.data()));
    float d = 0.f;
    std::memcpy(&d, got.data(), 4);
    CHECK(d == 0.f);
    CHECK(
        std::all_of(got.begin() + 4, got.begin() + 4 + 256, [](std::uint8_t b) { return b == 0; }));

    x[0] = -std::numeric_limits<float>::denorm_min();
    REQUIRE(d3d12_quantize_q8_K_emulate(x.data(), 256, got.data()));
    std::memcpy(&d, got.data(), 4);
    CHECK(d == 0.f);
}

TEST_CASE("d3d12_quantize_q8_K_emulate: parallel tree matches serial max") {
    std::mt19937 rng(99u);
    std::uniform_int_distribution<std::uint32_t> bits;
    std::uniform_int_distribution<int> pos(0, 255);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    int bad = 0;
    for (int n = 0; n < 400; ++n) {
        std::vector<float> x(256);
        for (float& v : x)
            v = f32_from_u32(bits(rng));
        const int n_nan = n % 8;
        for (int i = 0; i < n_nan; ++i)
            x[static_cast<std::size_t>(pos(rng))] = qnan;
        if (n % 5 == 0)
            x[static_cast<std::size_t>(pos(rng))] = pinf;
        if (n % 7 == 0)
            x[static_cast<std::size_t>(pos(rng))] = -pinf;

        const float serial = serial_q8_K_max(x.data());
        std::vector<std::uint8_t> got(kD3d12Q8KBlockBytes, 0);
        REQUIRE(d3d12_quantize_q8_K_emulate(x.data(), 256, got.data()));

        const std::uint32_t smag = u32_from_f32(serial) & 0x7fffffffu;
        if (smag == 0u) {
            if (!std::all_of(got.begin(), got.end(), [](std::uint8_t b) { return b == 0; }))
                ++bad;
            continue;
        }
        std::uint32_t d_got = 0;
        std::memcpy(&d_got, got.data(), 4);
        const std::uint32_t d_want = d3d12_f32_div_rn(
            u32_from_f32(1.f), d3d12_f32_div_rn(u32_from_f32(-127.f), u32_from_f32(serial)));
        if (d_got != d_want)
            ++bad;
    }
    CHECK(bad == 0);
}

TEST_CASE("q8 host twin: real RMSNorm embedding rows (Q4_0 and K-quant consumers)") {
    if (skip_or_fail_without_reference())
        return;
    const auto q80 = q8_0_from_float();
    const auto q8k = q8_K_from_float();

    {
        auto rows = load_f32_rows("q8_0_rmsnorm_embd.f32", 32, 19);
        const std::int64_t k = 32;
        const std::size_t bytes = ggml_row_size(GGML_TYPE_Q8_0, k);
        int bad = 0;
        for (int r = 0; r < 19; ++r) {
            std::vector<std::uint8_t> ref(bytes, 0);
            std::vector<std::uint8_t> got(bytes, 0);
            q80(rows.data() + r * 32, ref.data(), k);
            REQUIRE(d3d12_quantize_q8_0_emulate(rows.data() + r * 32, k, got.data()));
            bad += mismatch_count(ref.data(), got.data(), bytes);
        }
        CHECK(bad == 0);
    }
    {
        auto rows = load_f32_rows("q8_K_rmsnorm_embd.f32", 256, 19);
        const std::int64_t k = 256;
        const std::size_t bytes = ggml_row_size(GGML_TYPE_Q8_K, k);
        int bad = 0;
        for (int r = 0; r < 19; ++r) {
            std::vector<std::uint8_t> ref(bytes, 0);
            std::vector<std::uint8_t> got(bytes, 0);
            q8k(rows.data() + r * 256, ref.data(), k);
            REQUIRE(d3d12_quantize_q8_K_emulate(rows.data() + r * 256, k, got.data()));
            bad += mismatch_count(ref.data(), got.data(), bytes);
        }
        CHECK(bad == 0);
    }
}
