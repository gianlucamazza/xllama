// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Host twin of the GPU q8 activation quantizer (ADR 0017). Based on Chorss's
// d3d12_quantize_q8_*_emulate (Chorss/xllama 6d8ad64, 621985e, MIT).

#include "xllama/d3d12_q8_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace xllama {

namespace {

std::uint32_t f32_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float bits_f32(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// _mm256_cvtps_epi32 on an already rounded value: NaN and out of range give
// INT_MIN, which the saturating pack then clamps.
std::int32_t cvt_i32(float r) {
    return std::fabs(r) < 2147483648.0f ? static_cast<std::int32_t>(r)
                                        : std::numeric_limits<std::int32_t>::min();
}

// _mm256_max_ps / _mm_max_ps per lane: a > b ? a : b, so a NaN in either
// operand yields b. The q8_0 path reduces |x| in the same tree as ggml's AVX2
// quantize_row_q8_0, so NaN inputs land where they land on the CPU.
float max_ps(float a, float b) {
    return a > b ? a : b;
}

float abs_bits(float v) { // _mm256_andnot_ps(-0.f, v): a NaN stays a NaN
    return bits_f32(f32_bits(v) & 0x7fffffffu);
}

} // namespace

std::uint32_t d3d12_f32_div_rn(std::uint32_t a, std::uint32_t b) {
    const std::uint32_t sign = (a ^ b) & 0x80000000u;
    const std::uint32_t ea = (a >> 23) & 0xffu, eb = (b >> 23) & 0xffu;
    std::uint32_t ma = a & 0x7fffffu, mb = b & 0x7fffffu;
    const bool a_nan = ea == 0xffu && ma != 0, b_nan = eb == 0xffu && mb != 0;
    const bool a_inf = ea == 0xffu && ma == 0, b_inf = eb == 0xffu && mb == 0;
    const bool a_zero = ea == 0 && ma == 0, b_zero = eb == 0 && mb == 0;
    // x86 divss returns the first NaN operand, quieted, so the payload a q8_0
    // scale carries into its fp16 matches the CPU's.
    if (a_nan)
        return a | 0x400000u;
    if (b_nan)
        return b | 0x400000u;
    if ((a_inf && b_inf) || (a_zero && b_zero))
        return 0xffc00000u; // x86 default NaN
    if (a_inf || b_zero)
        return sign | 0x7f800000u;
    if (b_inf || a_zero)
        return sign;
    // Normalize both significands to [2^23, 2^24).
    int xa = static_cast<int>(ea), xb = static_cast<int>(eb);
    if (ea == 0) {
        xa = 1;
        while ((ma & 0x800000u) == 0) {
            ma <<= 1;
            --xa;
        }
    } else {
        ma |= 0x800000u;
    }
    if (eb == 0) {
        xb = 1;
        while ((mb & 0x800000u) == 0) {
            mb <<= 1;
            --xb;
        }
    } else {
        mb |= 0x800000u;
    }
    int e = xa - xb + 127;
    if (ma < mb) {
        ma <<= 1;
        --e;
    }
    // 26 quotient bits in [2^25, 2^26): 24 significand bits, a round bit and
    // one more; the remainder is the sticky bit.
    std::uint32_t q = 0, r = ma;
    for (int i = 0; i < 26; ++i) {
        q <<= 1;
        if (r >= mb) {
            r -= mb;
            q |= 1u;
        }
        r <<= 1;
    }
    std::uint32_t sticky = r != 0 ? 1u : 0u;
    if (e >= 255)
        return sign | 0x7f800000u;
    const bool subnormal = e <= 0;
    if (subnormal) {
        const std::uint32_t sh = static_cast<std::uint32_t>(1 - e);
        if (sh > 26) {
            sticky |= q != 0 ? 1u : 0u;
            q = 0;
        } else {
            sticky |= (q & ((1u << sh) - 1u)) != 0 ? 1u : 0u;
            q >>= sh;
        }
    }
    std::uint32_t mant = q >> 2;
    const std::uint32_t round = (q >> 1) & 1u;
    sticky |= q & 1u;
    if (round != 0 && (sticky != 0 || (mant & 1u) != 0))
        ++mant;
    // A normal significand carries its implicit bit, so (e - 1) << 23 adds the
    // exponent; a rounding carry or an overflow to 255 lands on the right bits.
    return sign | (subnormal ? mant : (static_cast<std::uint32_t>(e - 1) << 23) + mant);
}

std::uint16_t d3d12_f32_to_f16_rn(std::uint32_t a) {
    const std::uint32_t sign = (a >> 16) & 0x8000u;
    const std::uint32_t e = (a >> 23) & 0xffu;
    std::uint32_t m = a & 0x7fffffu;
    if (e == 0xffu) // F16C keeps a NaN's sign and top payload bits, quieted
        return static_cast<std::uint16_t>(sign | 0x7c00u | (m != 0 ? 0x200u | (m >> 13) : 0u));
    const int e16 = static_cast<int>(e) - 127 + 15;
    std::uint32_t mant, rem, half, bits;
    if (e16 >= 1) {
        mant = m >> 13;
        rem = m & 0x1fffu;
        half = 0x1000u;
        bits = (static_cast<std::uint32_t>(e16) << 10) + mant;
    } else {
        if (e == 0) // fp32 zero or subnormal: far below half the fp16 minimum
            return static_cast<std::uint16_t>(sign);
        m |= 0x800000u;
        const std::uint32_t s = static_cast<std::uint32_t>(14 - e16);
        if (s >= 32)
            return static_cast<std::uint16_t>(sign);
        mant = m >> s;
        rem = m & ((1u << s) - 1u);
        half = 1u << (s - 1);
        bits = mant;
    }
    if (rem > half || (rem == half && (mant & 1u) != 0))
        ++bits;
    if (bits >= 0x7c00u)
        bits = 0x7c00u;
    return static_cast<std::uint16_t>(sign | bits);
}

void d3d12_quantize_q8_0_emulate(const float* x, int k, std::uint8_t* out) {
    for (int b = 0; b < k / 32; ++b, x += 32, out += kD3d12Q8_0BlockBytes) {
        float m[8];
        for (int l = 0; l < 8; ++l)
            m[l] = max_ps(max_ps(max_ps(abs_bits(x[l]), abs_bits(x[8 + l])), abs_bits(x[16 + l])),
                          abs_bits(x[24 + l]));
        float m4[4];
        for (int i = 0; i < 4; ++i)
            m4[i] = max_ps(m[4 + i], m[i]); // _mm_max_ps(high 128, low 128)
        const float t0 = max_ps(m4[0], m4[2]), t1 = max_ps(m4[1], m4[3]); // movehl
        const std::uint32_t amax = f32_bits(max_ps(t0, t1));              // max_ss, movehdup
        const std::uint16_t dh = d3d12_f32_to_f16_rn(d3d12_f32_div_rn(amax, f32_bits(127.0f)));
        std::memcpy(out, &dh, 2);
        const float id = amax != 0 ? bits_f32(d3d12_f32_div_rn(f32_bits(127.0f), amax)) : 0.0f;
        for (int j = 0; j < 32; ++j) {
            // HLSL round() and _MM_ROUND_NEAREST both round half to even.
            const std::int32_t q = cvt_i32(std::nearbyint(x[j] * id));
            out[2 + j] = static_cast<std::uint8_t>(std::clamp(q, -128, 127)); // packs saturation
        }
    }
}

void d3d12_quantize_q8_K_emulate(const float* x, int k, std::uint8_t* out) {
    constexpr int kLanes = kD3d12QuantQ8KLanes;
    static_assert(kLanes * 8 == 256 && kLanes % 2 == 0, "8 values per lane, bsums from lane pairs");
    for (int b = 0; b < k / 256; ++b, x += 256, out += kD3d12Q8_KBlockBytes) {
        // Per lane: first index of its largest |x| (strict >, a NaN never wins).
        float mx[kLanes];
        unsigned idx[kLanes];
        for (int t = 0; t < kLanes; ++t) {
            mx[t] = 0.0f;
            idx[t] = 256;
            for (int j = 0; j < 8; ++j) {
                if (std::fabs(x[t * 8 + j]) > std::fabs(mx[t])) {
                    mx[t] = x[t * 8 + j];
                    idx[t] = static_cast<unsigned>(t * 8 + j);
                }
            }
        }
        // Tree: the larger |x| wins, a tie goes to the smaller index, which
        // reproduces the reference's serial first-index maximum.
        for (int step = kLanes / 2; step > 0; step /= 2)
            for (int t = 0; t < step; ++t) {
                const float ba = std::fabs(mx[t + step]), aa = std::fabs(mx[t]);
                if (ba > aa || (ba == aa && idx[t + step] < idx[t])) {
                    mx[t] = mx[t + step];
                    idx[t] = idx[t + step];
                }
            }
        std::memset(out, 0, kD3d12Q8_KBlockBytes);
        if (mx[0] == 0.0f) // no |x| above 0 (or only NaN)
            continue;
        // max is non-zero and not NaN here; it may be ±inf, which gives
        // iscale = -0 and stores 0 for every quant.
        const std::uint32_t iscale_bits = d3d12_f32_div_rn(f32_bits(-127.0f), f32_bits(mx[0]));
        const float iscale = bits_f32(iscale_bits);
        std::int32_t lane_sum[kLanes];
        for (int t = 0; t < kLanes; ++t) {
            lane_sum[t] = 0;
            for (int j = 0; j < 8; ++j) {
                // Stored before the add so a compiler cannot fuse it into an
                // FMA: the reference rounds the product first.
                volatile float fv = iscale * x[t * 8 + j];
                const float p = fv;
                // nearest_int: the low mantissa bits of p + 1.5 * 2^23. A
                // non-finite p (|max| tiny enough for iscale to overflow)
                // stores 0 on x86 for both inf and the default NaN.
                std::int32_t v = 0;
                if (std::isfinite(p))
                    v = static_cast<std::int32_t>(f32_bits(p + 12582912.0f) & 0x007fffffu) -
                        0x00400000;
                v = std::min(127, v);
                const auto q8 = static_cast<std::int8_t>(static_cast<std::uint8_t>(v & 0xff));
                out[4 + t * 8 + j] = static_cast<std::uint8_t>(q8);
                lane_sum[t] += q8;
            }
        }
        for (int g = 0; g < 16; ++g) {
            const auto s16 = static_cast<std::int16_t>(lane_sum[2 * g] + lane_sum[2 * g + 1]);
            std::memcpy(out + 260 + g * 2, &s16, 2);
        }
        const float d = bits_f32(d3d12_f32_div_rn(f32_bits(1.0f), iscale_bits));
        std::memcpy(out, &d, 4);
    }
}

} // namespace xllama
