// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Independent implementation; prior art: Chorss's GPU quantizer
// (see docs/community-forks.md).

#include "xllama/d3d12_q8_quant.h"

#include <cstdint>
#include <cstring>
#include <limits>

namespace xllama {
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

bool f32_is_nan(std::uint32_t bits) {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}

bool f32_is_inf(std::uint32_t bits) {
    return (bits & 0x7fffffffu) == 0x7f800000u;
}

bool f32_is_zero(std::uint32_t bits) {
    return (bits & 0x7fffffffu) == 0u;
}

std::uint32_t f32_quiet(std::uint32_t nan_bits) {
    return nan_bits | 0x00400000u;
}

// MAXPS / MAXSS: a > b ? a : b. An unordered compare yields b, so a NaN in b
// (or both) is forwarded, matching the Intel SDM.
std::uint32_t max_ps_u(std::uint32_t a, std::uint32_t b) {
    const float fa = f32_from_u32(a);
    const float fb = f32_from_u32(b);
    return fa > fb ? a : b;
}

std::uint32_t abs_u(std::uint32_t bits) {
    return bits & 0x7fffffffu;
}

// Hidden-1 24-bit significand and unbiased exponent. Subnormals take a fixed
// 23-iteration normalize so the trip count is the same as HLSL SM 6.4.
void unpack_f32(std::uint32_t bits, std::uint32_t* sig, std::int32_t* exp) {
    const std::uint32_t mag = bits & 0x7fffffffu;
    const std::uint32_t efield = mag >> 23;
    std::uint32_t frac = mag & 0x007fffffu;
    if (efield != 0u) {
        *sig = frac | 0x00800000u;
        *exp = static_cast<std::int32_t>(efield) - 127;
        return;
    }
    std::int32_t e = -126;
    for (int i = 0; i < 23; ++i) {
        const std::uint32_t need = ((frac >> 23) ^ 1u) & 1u;
        frac <<= need;
        e -= static_cast<std::int32_t>(need);
    }
    *sig = frac;
    *exp = e;
}

// Round a 24-bit hidden-1 significand at unbiased `exp` using guard/round/sticky.
std::uint32_t pack_f32_rne(std::uint32_t sign, std::int32_t exp, std::uint32_t sig, std::uint32_t g,
                           std::uint32_t r, std::uint32_t s) {
    if (exp >= -126) {
        if (g != 0u && (r != 0u || s != 0u || (sig & 1u) != 0u)) {
            ++sig;
            if (sig == 0x01000000u) {
                sig = 0x00800000u;
                ++exp;
            }
        }
        if (exp > 127)
            return sign | 0x7f800000u;
        const std::uint32_t bexp = static_cast<std::uint32_t>(exp + 127);
        return sign | (bexp << 23) | (sig & 0x007fffffu);
    }

    // Subnormal or underflow to zero: shift so the binary point sits at 2^-126.
    const std::int32_t sh = -126 - exp;
    if (sh >= 32)
        return sign;

    std::uint32_t wide = (sig << 8) | (g << 7) | (r << 6);
    if (s != 0u)
        wide |= 0x3fu;

    const std::int32_t tot = 8 + sh;
    std::uint32_t out = 0;
    std::uint32_t round_bits = 0;
    if (tot >= 32) {
        if (tot == 32) {
            const std::uint32_t half = 0x80000000u;
            const bool guard = (wide & half) != 0u;
            const bool sticky = (wide & (half - 1u)) != 0u;
            if (guard && sticky)
                out = 1u;
        }
        return sign | out;
    }
    out = wide >> tot;
    round_bits = wide & ((1u << tot) - 1u);
    const std::uint32_t half = 1u << (tot - 1);
    const bool guard = (round_bits & half) != 0u;
    const bool sticky = (round_bits & (half - 1u)) != 0u;
    if (guard && (sticky || (out & 1u) != 0u))
        ++out;
    if (out >= 0x00800000u)
        return sign | (1u << 23); // rounded up to the minimum normal
    return sign | out;
}

// Restoring 26-bit quotient (24-bit significand + guard + round). Remainder
// after the last bit is the sticky source.
void div_sig(std::uint32_t num, std::uint32_t den, std::uint32_t* quot, std::uint32_t* rem) {
    std::uint32_t q = 0;
    std::uint32_t r = num;
    for (int i = 0; i < 26; ++i) {
        q <<= 1;
        if (r >= den) {
            r -= den;
            q |= 1u;
        }
        if (i != 25)
            r <<= 1;
    }
    *quot = q;
    *rem = r;
}

// CVTPS2DQ: roundTiesToEven to int32; NaN, inf, or magnitude >= 2^31 -> INT_MIN.
std::int32_t cvt_ps_dq(float x) {
    const std::uint32_t bits = u32_from_f32(x);
    const std::uint32_t mag = bits & 0x7fffffffu;
    if (mag >= 0x7f800000u)
        return std::numeric_limits<std::int32_t>::min();
    if (mag == 0u)
        return 0;
    const std::uint32_t efield = mag >> 23;
    if (efield == 0u)
        return 0; // |x| < 2^-126, rounds to 0
    const std::int32_t e = static_cast<std::int32_t>(efield) - 127;
    if (e >= 31)
        return std::numeric_limits<std::int32_t>::min();
    if (e < -1)
        return 0; // |x| < 0.5
    const std::uint32_t sig = (mag & 0x007fffffu) | 0x00800000u;
    const std::int32_t shift = 23 - e;
    std::int32_t ival = 0;
    if (shift > 0) {
        const std::uint32_t half = 1u << (shift - 1);
        const std::uint32_t below = shift > 1 ? (sig & (half - 1u)) : 0u;
        ival = static_cast<std::int32_t>(sig >> shift);
        const bool guard = (sig & half) != 0u;
        const bool sticky = below != 0u;
        if (guard && (sticky || (ival & 1) != 0))
            ++ival;
    } else {
        ival = static_cast<std::int32_t>(sig << (-shift));
    }
    if ((bits >> 31) != 0u)
        ival = -ival;
    return ival;
}

std::int8_t sat_i8(std::int32_t v) {
    if (v > 127)
        return 127;
    if (v < -128)
        return static_cast<std::int8_t>(-128);
    return static_cast<std::int8_t>(v);
}

// ggml nearest_int: add 1.5 * 2^23 and peel the integer field. The product is
// a separate fp32 value so a fused multiply-add cannot form.
int magic_nearest_int(float x) {
    const std::uint32_t mag = u32_from_f32(x) & 0x7fffffffu;
    if (mag >= 0x7f800000u)
        return 0;
    volatile float prod = x;
    const float val = prod + 12582912.f;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    return static_cast<int>((bits & 0x007fffffu) - 0x00400000u);
}

std::uint32_t q8_0_amax(const float* x) {
    std::uint32_t v[32];
    for (int i = 0; i < 32; ++i)
        v[i] = abs_u(u32_from_f32(x[i]));

    std::uint32_t lane[8];
    for (int l = 0; l < 8; ++l) {
        std::uint32_t m = v[l];
        m = max_ps_u(m, v[8 + l]);
        m = max_ps_u(m, v[16 + l]);
        m = max_ps_u(m, v[24 + l]);
        lane[l] = m;
    }

    // _mm_max_ps(high128, low128), then 64-bit halves, then MAXSS of the two
    // scalars. Association matches the AVX2 tree, including NaN forwarding.
    const std::uint32_t t0 = max_ps_u(lane[4], lane[0]);
    const std::uint32_t t1 = max_ps_u(lane[5], lane[1]);
    const std::uint32_t t2 = max_ps_u(lane[6], lane[2]);
    const std::uint32_t t3 = max_ps_u(lane[7], lane[3]);
    const std::uint32_t u0 = max_ps_u(t0, t2);
    const std::uint32_t u1 = max_ps_u(t1, t3);
    return max_ps_u(u0, u1);
}

struct Q8KPick {
    float value;
    int index;
};

bool q8k_better(const Q8KPick& a, const Q8KPick& b) {
    const std::uint32_t aa = abs_u(u32_from_f32(a.value));
    const std::uint32_t ba = abs_u(u32_from_f32(b.value));
    const bool a_nan = aa > 0x7f800000u;
    const bool b_nan = ba > 0x7f800000u;
    if (a_nan)
        return false;
    if (b_nan)
        return true;
    if (aa != ba)
        return aa > ba;
    return a.index < b.index;
}

Q8KPick q8k_lane_max(const float* x, int lane) {
    Q8KPick best{0.f, lane};
    bool have = false;
    for (int s = 0; s < 8; ++s) {
        const int idx = lane + 32 * s;
        const float v = x[idx];
        const std::uint32_t mag = abs_u(u32_from_f32(v));
        if (mag == 0u || mag > 0x7f800000u)
            continue;
        const Q8KPick cand{v, idx};
        if (!have || q8k_better(cand, best)) {
            best = cand;
            have = true;
        }
    }
    if (!have)
        best.value = 0.f;
    return best;
}

Q8KPick q8k_tree_max(const float* x) {
    Q8KPick lane[32];
    for (int t = 0; t < 32; ++t)
        lane[t] = q8k_lane_max(x, t);
    int n = 32;
    while (n > 1) {
        const int half = n / 2;
        for (int i = 0; i < half; ++i)
            lane[i] = q8k_better(lane[i], lane[i + half]) ? lane[i] : lane[i + half];
        n = half;
    }
    return lane[0];
}

void store_u16_le(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

void store_u32_le(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v);
    p[1] = static_cast<std::uint8_t>(v >> 8);
    p[2] = static_cast<std::uint8_t>(v >> 16);
    p[3] = static_cast<std::uint8_t>(v >> 24);
}

void store_i16_le(std::uint8_t* p, std::int16_t v) {
    store_u16_le(p, static_cast<std::uint16_t>(v));
}

} // namespace

std::uint32_t d3d12_f32_div_rn(std::uint32_t a, std::uint32_t b) {
    const std::uint32_t sign = (a ^ b) & 0x80000000u;

    if (f32_is_nan(a))
        return f32_quiet(a);
    if (f32_is_nan(b))
        return f32_quiet(b);

    const bool a_inf = f32_is_inf(a);
    const bool b_inf = f32_is_inf(b);
    const bool a_zero = f32_is_zero(a);
    const bool b_zero = f32_is_zero(b);
    if ((a_inf && b_inf) || (a_zero && b_zero))
        return 0xFFC00000u;
    if (a_inf || b_zero)
        return sign | 0x7f800000u;
    if (b_inf || a_zero)
        return sign;

    std::uint32_t a_sig = 0, b_sig = 0;
    std::int32_t a_exp = 0, b_exp = 0;
    unpack_f32(a, &a_sig, &a_exp);
    unpack_f32(b, &b_sig, &b_exp);

    std::int32_t exp = a_exp - b_exp;
    if (a_sig < b_sig) {
        a_sig <<= 1;
        --exp;
    }

    std::uint32_t quot = 0, rem = 0;
    div_sig(a_sig, b_sig, &quot, &rem);
    const std::uint32_t sig = quot >> 2;
    const std::uint32_t g = (quot >> 1) & 1u;
    const std::uint32_t r = quot & 1u;
    const std::uint32_t s = rem != 0u ? 1u : 0u;
    return pack_f32_rne(sign, exp, sig, g, r, s);
}

std::uint16_t d3d12_f32_to_f16_rn(std::uint32_t a) {
    const std::uint32_t sign = (a >> 16) & 0x8000u;
    const std::uint32_t mag = a & 0x7fffffffu;
    const std::uint32_t efield = mag >> 23;
    const std::uint32_t frac = mag & 0x007fffffu;

    if (efield == 255u) {
        if (frac == 0u)
            return static_cast<std::uint16_t>(sign | 0x7c00u);
        std::uint32_t payload = (frac >> 13) | 0x0200u;
        if ((payload & 0x03ffu) == 0u)
            payload = 0x0200u;
        return static_cast<std::uint16_t>(sign | 0x7c00u | (payload & 0x03ffu));
    }
    if (efield == 0u)
        return static_cast<std::uint16_t>(sign);

    const std::int32_t e = static_cast<std::int32_t>(efield) - 127;
    std::int32_t e16 = e + 15;
    if (e16 >= 31)
        return static_cast<std::uint16_t>(sign | 0x7c00u);

    if (e16 <= 0) {
        // m * 2^-24 = (1.frac) * 2^e  =>  m = sig24 * 2^(e+1) = sig24 >> (14-e16).
        const std::uint32_t sig = frac | 0x00800000u;
        const std::int32_t sig_shift = 14 - e16;
        if (sig_shift >= 32)
            return static_cast<std::uint16_t>(sign);
        std::uint32_t out = 0;
        if (sig_shift >= 24) {
            if (sig_shift == 24) {
                const bool sticky = (sig & 0x007fffffu) != 0u;
                if (sticky)
                    out = 1u; // hidden 1 is the 0.5 bit; extra bits round up
            }
            return static_cast<std::uint16_t>(sign | out);
        }
        out = sig >> sig_shift;
        const std::uint32_t lost = sig & ((1u << sig_shift) - 1u);
        const std::uint32_t half = 1u << (sig_shift - 1);
        const bool guard = (lost & half) != 0u;
        const bool sticky = (lost & (half - 1u)) != 0u;
        if (guard && (sticky || (out & 1u) != 0u))
            ++out;
        if (out >= 0x0400u)
            return static_cast<std::uint16_t>(sign | (1u << 10)); // min normal
        return static_cast<std::uint16_t>(sign | (out & 0x03ffu));
    }

    std::uint32_t mant10 = frac >> 13;
    const std::uint32_t g = (frac >> 12) & 1u;
    const std::uint32_t r = (frac >> 11) & 1u;
    const std::uint32_t s = (frac & 0x07ffu) != 0u ? 1u : 0u;
    if (g != 0u && (r != 0u || s != 0u || (mant10 & 1u) != 0u)) {
        ++mant10;
        if (mant10 == 0x0400u) {
            mant10 = 0;
            ++e16;
            if (e16 >= 31)
                return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(e16) << 10) | mant10);
}

bool d3d12_quantize_q8_0_emulate(const float* x, std::int64_t k, void* out) {
    if (k < 0 || k % kD3d12Q80BlockK != 0)
        return false;
    if (k == 0)
        return true;
    if (x == nullptr || out == nullptr)
        return false;

    auto* dst = static_cast<std::uint8_t*>(out);
    const std::uint32_t one27 = u32_from_f32(127.f);
    const std::int64_t nb = k / kD3d12Q80BlockK;
    for (std::int64_t b = 0; b < nb; ++b) {
        const float* row = x + b * kD3d12Q80BlockK;
        const std::uint32_t amax = q8_0_amax(row);
        const std::uint32_t d_bits = d3d12_f32_div_rn(amax, one27);
        const std::uint16_t d16 = d3d12_f32_to_f16_rn(d_bits);
        store_u16_le(dst, d16);

        std::uint32_t id_bits = 0;
        if (amax != 0u)
            id_bits = d3d12_f32_div_rn(one27, amax);
        const float id = f32_from_u32(id_bits);
        for (int i = 0; i < kD3d12Q80BlockK; ++i) {
            const float prod = row[i] * id;
            dst[2 + i] = static_cast<std::uint8_t>(sat_i8(cvt_ps_dq(prod)));
        }
        dst += kD3d12Q80BlockBytes;
    }
    return true;
}

bool d3d12_quantize_q8_K_emulate(const float* x, std::int64_t k, void* out) {
    if (k < 0 || k % kD3d12Q8KBlockK != 0)
        return false;
    if (k == 0)
        return true;
    if (x == nullptr || out == nullptr)
        return false;

    auto* dst = static_cast<std::uint8_t*>(out);
    const std::uint32_t minus127 = u32_from_f32(-127.f);
    const std::uint32_t one = u32_from_f32(1.f);
    const std::int64_t nb = k / kD3d12Q8KBlockK;
    for (std::int64_t b = 0; b < nb; ++b) {
        const float* row = x + b * kD3d12Q8KBlockK;
        const Q8KPick pick = q8k_tree_max(row);
        const std::uint32_t mag = abs_u(u32_from_f32(pick.value));
        if (mag == 0u) {
            std::memset(dst, 0, static_cast<std::size_t>(kD3d12Q8KBlockBytes));
            dst += kD3d12Q8KBlockBytes;
            continue;
        }

        const std::uint32_t iscale_bits = d3d12_f32_div_rn(minus127, u32_from_f32(pick.value));
        const float iscale = f32_from_u32(iscale_bits);
        std::int8_t qs[kD3d12Q8KBlockK];
        for (int j = 0; j < kD3d12Q8KBlockK; ++j) {
            volatile float prod = iscale * row[j];
            int v = magic_nearest_int(prod);
            if (v > 127)
                v = 127;
            qs[j] = static_cast<std::int8_t>(v);
        }

        const std::uint32_t d_bits = d3d12_f32_div_rn(one, iscale_bits);
        store_u32_le(dst, d_bits);
        std::memcpy(dst + 4, qs, static_cast<std::size_t>(kD3d12Q8KBlockK));
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int i = 0; i < 16; ++i)
                sum += qs[16 * g + i];
            store_i16_le(dst + 4 + kD3d12Q8KBlockK + 2 * g, static_cast<std::int16_t>(sum));
        }
        dst += kD3d12Q8KBlockBytes;
    }
    return true;
}

} // namespace xllama
