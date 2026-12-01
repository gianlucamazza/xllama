// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// GPU q8 activation quantizer for the d3d12 GGML backend (ADR 0017, #753).
// The output must equal, byte for byte, the in-tree host twin
// (include/xllama/d3d12_q8_quant.h, src/bridge/d3d12_q8_quant.cpp): ggml-cpu's
// x86 AVX2 quantize_row_q8_0 and quantize_row_q8_K_ref. Every step below is
// the twin's step in HLSL: fp32 division and the fp16 conversion are integer
// bit operations with fixed-trip loops, because D3D12 does not round fp32
// division correctly; the only float operations are single products and one
// add, each `precise` so no multiply-add forms.
//
// Built twice (cs_6_4, -denorm preserve):
//   default      block_q8_0: one thread per pair of blocks (2 x 34 B = 17
//                dwords, so every store is a whole dword). 64 threads.
//   -D Q8_K=1    block_q8_K: one 32-thread group per block (292 B = 73 dwords).
// SV_GroupID.y is the activation column.
//
// Root signature (d3d12c::create_backend_root_sig): b0 constants, u0 the
// quantized output, u1 the F32 input. t0 is not read.
//   c0 blocks per column (q8_0: pairs of blocks), c1 input column stride in
//   floats, c2 output column stride in bytes, c3 blocks per column.

cbuffer Params : register(b0) {
    uint units;    // q8_0: pairs per column; q8_K: blocks per column
    uint x_stride; // floats between input columns
    uint q_stride; // bytes between output columns
    uint nblocks;  // blocks per column
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

RWByteAddressBuffer Q : register(u0);
RWByteAddressBuffer X : register(u1);

uint load_x(uint col, uint i) {
    return X.Load((col * x_stride + i) * 4u);
}

// ---------------------------------------------------------------------------
// Integer fp32 helpers (d3d12_f32_div_rn, d3d12_f32_to_f16_rn of the twin)

bool f32_is_nan(uint b) { return (b & 0x7fffffffu) > 0x7f800000u; }
bool f32_is_inf(uint b) { return (b & 0x7fffffffu) == 0x7f800000u; }
bool f32_is_zero(uint b) { return (b & 0x7fffffffu) == 0u; }

// Hidden-1 significand and unbiased exponent; subnormals normalize in a fixed
// 23-step loop.
void unpack_f32(uint bits, out uint sig, out int e) {
    const uint mag = bits & 0x7fffffffu;
    const uint efield = mag >> 23;
    uint frac = mag & 0x007fffffu;
    if (efield != 0u) {
        sig = frac | 0x00800000u;
        e = int(efield) - 127;
        return;
    }
    e = -126;
    [unroll] for (int i = 0; i < 23; ++i) {
        const uint need = ((frac >> 23) ^ 1u) & 1u;
        frac <<= need;
        e -= int(need);
    }
    sig = frac;
}

uint pack_f32_rne(uint sign, int e, uint sig, uint g, uint r, uint s) {
    if (e >= -126) {
        if (g != 0u && (r != 0u || s != 0u || (sig & 1u) != 0u)) {
            ++sig;
            if (sig == 0x01000000u) {
                sig = 0x00800000u;
                ++e;
            }
        }
        if (e > 127)
            return sign | 0x7f800000u;
        return sign | (uint(e + 127) << 23) | (sig & 0x007fffffu);
    }
    const int sh = -126 - e;
    if (sh >= 32)
        return sign;
    uint wide = (sig << 8) | (g << 7) | (r << 6);
    if (s != 0u)
        wide |= 0x3fu;
    const int tot = 8 + sh;
    if (tot >= 32) {
        uint out1 = 0u;
        if (tot == 32) {
            const bool guard = (wide & 0x80000000u) != 0u;
            const bool sticky = (wide & 0x7fffffffu) != 0u;
            if (guard && sticky)
                out1 = 1u;
        }
        return sign | out1;
    }
    uint o = wide >> uint(tot);
    const uint round_bits = wide & ((1u << uint(tot)) - 1u);
    const uint half = 1u << uint(tot - 1);
    const bool guard = (round_bits & half) != 0u;
    const bool sticky = (round_bits & (half - 1u)) != 0u;
    if (guard && (sticky || (o & 1u) != 0u))
        ++o;
    if (o >= 0x00800000u)
        return sign | (1u << 23);
    return sign | o;
}

// a / b on binary32 bit patterns, roundTiesToEven, x86 DIVSS specials.
uint f32_div_rn(uint a, uint b) {
    const uint sign = (a ^ b) & 0x80000000u;
    if (f32_is_nan(a))
        return a | 0x00400000u;
    if (f32_is_nan(b))
        return b | 0x00400000u;
    const bool a_inf = f32_is_inf(a), b_inf = f32_is_inf(b);
    const bool a_zero = f32_is_zero(a), b_zero = f32_is_zero(b);
    if ((a_inf && b_inf) || (a_zero && b_zero))
        return 0xffc00000u;
    if (a_inf || b_zero)
        return sign | 0x7f800000u;
    if (b_inf || a_zero)
        return sign;
    uint a_sig, b_sig;
    int a_exp, b_exp;
    unpack_f32(a, a_sig, a_exp);
    unpack_f32(b, b_sig, b_exp);
    int e = a_exp - b_exp;
    if (a_sig < b_sig) {
        a_sig <<= 1;
        --e;
    }
    // Restoring division: 26 quotient bits (24 + guard + round), remainder sticky.
    uint q = 0u, r = a_sig;
    [unroll] for (int i = 0; i < 26; ++i) {
        q <<= 1;
        if (r >= b_sig) {
            r -= b_sig;
            q |= 1u;
        }
        if (i != 25)
            r <<= 1;
    }
    return pack_f32_rne(sign, e, q >> 2, (q >> 1) & 1u, q & 1u, r != 0u ? 1u : 0u);
}

// F16C VCVTPS2PH with immediate 0 (round to nearest even).
uint f32_to_f16_rn(uint a) {
    const uint sign = (a >> 16) & 0x8000u;
    const uint mag = a & 0x7fffffffu;
    const uint efield = mag >> 23;
    const uint frac = mag & 0x007fffffu;
    if (efield == 255u) {
        if (frac == 0u)
            return sign | 0x7c00u;
        uint payload = (frac >> 13) | 0x0200u;
        if ((payload & 0x03ffu) == 0u)
            payload = 0x0200u;
        return sign | 0x7c00u | (payload & 0x03ffu);
    }
    if (efield == 0u)
        return sign;
    int e16 = int(efield) - 127 + 15;
    if (e16 >= 31)
        return sign | 0x7c00u;
    if (e16 <= 0) {
        const uint sig = frac | 0x00800000u;
        const int sh = 14 - e16;
        if (sh >= 32)
            return sign;
        if (sh >= 24) {
            uint o24 = 0u;
            if (sh == 24 && (sig & 0x007fffffu) != 0u)
                o24 = 1u;
            return sign | o24;
        }
        uint o = sig >> uint(sh);
        const uint lost = sig & ((1u << uint(sh)) - 1u);
        const uint half = 1u << uint(sh - 1);
        const bool guard = (lost & half) != 0u;
        const bool sticky = (lost & (half - 1u)) != 0u;
        if (guard && (sticky || (o & 1u) != 0u))
            ++o;
        if (o >= 0x0400u)
            return sign | (1u << 10);
        return sign | (o & 0x03ffu);
    }
    uint mant10 = frac >> 13;
    const uint g = (frac >> 12) & 1u;
    const uint r = (frac >> 11) & 1u;
    const uint s = (frac & 0x07ffu) != 0u ? 1u : 0u;
    if (g != 0u && (r != 0u || s != 0u || (mant10 & 1u) != 0u)) {
        ++mant10;
        if (mant10 == 0x0400u) {
            mant10 = 0u;
            ++e16;
            if (e16 >= 31)
                return sign | 0x7c00u;
        }
    }
    return sign | (uint(e16) << 10) | mant10;
}

#ifndef Q8_K

// ---------------------------------------------------------------------------
// block_q8_0, the AVX2 quantize_row_q8_0

// MAXPS: a > b ? a : b, so a NaN in b is forwarded.
uint max_ps_u(uint a, uint b) {
    return asfloat(a) > asfloat(b) ? a : b;
}

// CVTPS2DQ on bits: round half to even; NaN, inf or |x| >= 2^31 -> INT_MIN.
int cvt_ps_dq(uint bits) {
    const uint mag = bits & 0x7fffffffu;
    if (mag >= 0x7f800000u)
        return int(0x80000000u);
    if (mag == 0u)
        return 0;
    const uint efield = mag >> 23;
    if (efield == 0u)
        return 0;
    const int e = int(efield) - 127;
    if (e >= 31)
        return int(0x80000000u);
    if (e < -1)
        return 0;
    const uint sig = (mag & 0x007fffffu) | 0x00800000u;
    const int shift = 23 - e;
    int ival;
    if (shift > 0) {
        const uint half = 1u << uint(shift - 1);
        const uint below = shift > 1 ? (sig & (half - 1u)) : 0u;
        ival = int(sig >> uint(shift));
        const bool guard = (sig & half) != 0u;
        if (guard && (below != 0u || (ival & 1) != 0))
            ++ival;
    } else {
        ival = int(sig << uint(-shift));
    }
    return (bits >> 31) != 0u ? -ival : ival;
}

// One block of 32 at element i0 of column col: the fp16 scale and 32 int8s.
void quant_block_q8_0(uint col, uint i0, out uint d16, out uint qs[8]) {
    uint v[32];
    [unroll] for (uint i = 0u; i < 32u; ++i)
        v[i] = load_x(col, i0 + i) & 0x7fffffffu;
    uint lane[8];
    [unroll] for (uint l = 0u; l < 8u; ++l)
        lane[l] = max_ps_u(max_ps_u(max_ps_u(v[l], v[8u + l]), v[16u + l]), v[24u + l]);
    // High/low 128-bit halves, then 64-bit halves, then the two scalars.
    const uint t0 = max_ps_u(lane[4], lane[0]);
    const uint t1 = max_ps_u(lane[5], lane[1]);
    const uint t2 = max_ps_u(lane[6], lane[2]);
    const uint t3 = max_ps_u(lane[7], lane[3]);
    const uint amax = max_ps_u(max_ps_u(t0, t2), max_ps_u(t1, t3));
    d16 = f32_to_f16_rn(f32_div_rn(amax, 0x42fe0000u)); // 127.0f
    const float id = asfloat(amax != 0u ? f32_div_rn(0x42fe0000u, amax) : 0u);
    [unroll] for (uint w = 0u; w < 8u; ++w) {
        uint packed = 0u;
        [unroll] for (uint b = 0u; b < 4u; ++b) {
            precise const float prod = asfloat(load_x(col, i0 + w * 4u + b)) * id;
            const int q = clamp(cvt_ps_dq(asuint(prod)), -128, 127); // PACKSSDW/PACKSSWB
            packed |= (uint(q) & 0xffu) << (8u * b);
        }
        qs[w] = packed;
    }
}

[numthreads(64, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    const uint pair = gid.x * 64u + tid.x;
    if (pair >= units)
        return;
    const uint col = gid.y;
    uint d_a, d_b;
    uint qa[8], qb[8];
    quant_block_q8_0(col, pair * 64u, d_a, qa);
    quant_block_q8_0(col, pair * 64u + 32u, d_b, qb);
    // Bytes: [d_a lo, d_a hi, qa[0..31], d_b lo, d_b hi, qb[0..31]] = 68 B.
    // Block a's quants start at byte 2, so every word straddles two qa words.
    uint w[17];
    w[0] = d_a | (qa[0] << 16);
    [unroll] for (uint i = 1u; i < 8u; ++i)
        w[i] = (qa[i - 1u] >> 16) | (qa[i] << 16);
    w[8] = (qa[7] >> 16) | (d_b << 16);
    [unroll] for (uint j = 0u; j < 8u; ++j)
        w[9u + j] = qb[j];
    const uint base = col * q_stride + pair * 68u;
    [unroll] for (uint k = 0u; k < 17u; ++k)
        Q.Store(base + k * 4u, w[k]);
}

#else

// ---------------------------------------------------------------------------
// block_q8_K, quantize_row_q8_K_ref: max as 32 lanes of 8 (indices t, t+32, …)
// and a pairwise tree; a larger |x| wins, equal |x| keeps the smaller index,
// a NaN never wins.

groupshared uint s_val[32];
groupshared uint s_idx[32];
groupshared int s_q[256];

// a better than b
bool q8k_better(uint av, uint ai, uint bv, uint bi) {
    const uint aa = av & 0x7fffffffu, ba = bv & 0x7fffffffu;
    if (aa > 0x7f800000u)
        return false;
    if (ba > 0x7f800000u)
        return true;
    if (aa != ba)
        return aa > ba;
    return ai < bi;
}

// ggml nearest_int on an already rounded product: add 1.5 * 2^23 and take the
// integer field. A non-finite product gives 0.
int magic_nearest_int(uint prod_bits) {
    if ((prod_bits & 0x7fffffffu) >= 0x7f800000u)
        return 0;
    precise const float val = asfloat(prod_bits) + 12582912.0f;
    return int((asuint(val) & 0x007fffffu) - 0x00400000u);
}

[numthreads(32, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    const uint blk = gid.x;
    const uint col = gid.y;
    const uint t = tid.x;
    const uint i0 = blk * 256u;
    // Lane max: first strictly larger finite non-zero |x| over t, t+32, ...
    uint bv = 0u, bi = t;
    bool have = false;
    [unroll] for (uint s = 0u; s < 8u; ++s) {
        const uint idx = t + 32u * s;
        const uint v = load_x(col, i0 + idx);
        const uint mag = v & 0x7fffffffu;
        if (mag == 0u || mag > 0x7f800000u)
            continue;
        if (!have || q8k_better(v, idx, bv, bi)) {
            bv = v;
            bi = idx;
            have = true;
        }
    }
    s_val[t] = have ? bv : 0u;
    s_idx[t] = bi;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint half = 16u; half > 0u; half >>= 1) {
        if (t < half) {
            const uint av = s_val[t], ai = s_idx[t];
            const uint cv = s_val[t + half], ci = s_idx[t + half];
            if (!q8k_better(av, ai, cv, ci)) {
                s_val[t] = cv;
                s_idx[t] = ci;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const uint maxv = s_val[0];
    const uint base = col * q_stride + blk * 292u;
    if ((maxv & 0x7fffffffu) == 0u) {
        for (uint z = t; z < 73u; z += 32u)
            Q.Store(base + z * 4u, 0u);
        return;
    }
    const uint iscale_bits = f32_div_rn(0xc2fe0000u, maxv); // -127.0f / max
    const float iscale = asfloat(iscale_bits);
    [unroll] for (uint s2 = 0u; s2 < 8u; ++s2) {
        const uint idx = t + 32u * s2;
        precise const float prod = iscale * asfloat(load_x(col, i0 + idx));
        s_q[idx] = min(127, magic_nearest_int(asuint(prod)));
    }
    GroupMemoryBarrierWithGroupSync();
    // Dword 0: d = 1 / iscale; dwords 1..64: the quants; 65..72: int16 bsums.
    for (uint wi = t; wi < 73u; wi += 32u) {
        uint word;
        if (wi == 0u) {
            word = f32_div_rn(0x3f800000u, iscale_bits);
        } else if (wi <= 64u) {
            const uint q0 = (wi - 1u) * 4u;
            word = (uint(s_q[q0]) & 0xffu) | ((uint(s_q[q0 + 1u]) & 0xffu) << 8) |
                   ((uint(s_q[q0 + 2u]) & 0xffu) << 16) | ((uint(s_q[q0 + 3u]) & 0xffu) << 24);
        } else {
            const uint g = (wi - 65u) * 2u; // two bsums per dword
            int sum0 = 0, sum1 = 0;
            [unroll] for (uint m = 0u; m < 16u; ++m) {
                sum0 += s_q[16u * g + m];
                sum1 += s_q[16u * (g + 1u) + m];
            }
            word = (uint(sum0) & 0xffffu) | ((uint(sum1) & 0xffffu) << 16);
        }
        Q.Store(base + wi * 4u, word);
    }
}

#endif
