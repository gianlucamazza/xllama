// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// Host emulation of the d3d12 backend's MMV and GET_ROWS shaders, for the
// host tests and the selftest's reference.

// Built only with the llama.cpp backend (it links ggml); the ORT-only UWP
// variant compiles this file to nothing.
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/ggml_d3d12.h"

    #include "ggml-cpu.h"

    #include <algorithm>
    #include <cstdint>
    #include <cstring>
    #include <vector>

namespace xllama {

// --- Host emulation of shaders/ggml_d3d12_mmv_*.hlsl ---

namespace {

// Little-endian loads with the shaders' 2-byte-aligned dword trick.
std::uint32_t ld32(const std::uint8_t* w, std::uint32_t a) {
    auto dw = [&](std::uint32_t at) {
        std::uint32_t v;
        std::memcpy(&v, w + at, 4);
        return v;
    };
    const std::uint32_t b = a & ~3u;
    const std::uint32_t lo = dw(b);
    if ((a & 3u) == 0u)
        return lo;
    return (lo >> 16) | (dw(b + 4u) << 16);
}

std::uint32_t ld16(const std::uint8_t* w, std::uint32_t a) {
    std::uint32_t v;
    std::memcpy(&v, w + (a & ~3u), 4);
    return (a & 2u) != 0u ? (v >> 16) : (v & 0xffffu);
}

float h2f(std::uint32_t h) {
    return ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(h));
}

std::int32_t nib(std::uint32_t word, std::uint32_t i, std::uint32_t shift) {
    return static_cast<std::int32_t>((word >> (8u * i + shift)) & 0xFu);
}

std::int32_t sbyte(std::uint32_t word, std::uint32_t i) {
    return static_cast<std::int8_t>((word >> (8u * i)) & 0xffu);
}

void q4k_scale_min(std::uint32_t j, const std::uint8_t* sc, std::int32_t* d, std::int32_t* m) {
    std::uint32_t dd, mm;
    if (j < 4u) {
        dd = sc[j] & 63u;
        mm = sc[j + 4u] & 63u;
    } else {
        dd = (sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6) << 4);
        mm = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
    }
    *d = static_cast<std::int32_t>(dd);
    *m = static_cast<std::int32_t>(mm);
}

// kvalues_iq4nl (ggml-common.h): IQ4_XS nibble → signed reconstruction.
constexpr std::int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                    1,    13,   25,  38,  53,  69,  89,  113};

std::uint32_t ksigns_iq2xs(std::uint32_t idx) {
    idx &= 127u;
    std::uint32_t p = idx;
    p ^= p >> 4;
    p ^= p >> 2;
    p ^= p >> 1;
    return idx | ((p & 1u) << 7);
}

// iq3xxs_grid (ggml-common.h): 256 packed 4-byte grids for IQ3_XXS.
const std::uint32_t kIq3xxsGrid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

// One thread's contribution for one row and one 256-element chunk. `xq` is
// one activation column in the vec_dot type's ggml blocks (block_q8_0 for
// Q4_0 / Q8_0, block_q8_K for Q4_K / Q5_K / Q6_K / IQ4_XS / IQ3_XXS). Integer
// sums are exact; the float terms follow ggml's vec_dot (#312).
float thread_chunk(ggml_type t, const std::uint8_t* w, std::uint32_t row_off, std::uint32_t blk,
                   std::uint32_t itid, const std::uint8_t* xq) {
    if (t == GGML_TYPE_Q4_0) {
        const std::uint32_t b = itid >> 1, h = itid & 1u;
        const std::uint8_t* xb = xq + (blk * 8u + b) * 34u; // block_q8_0
        const float dx = h2f(ld16(xb, 0));
        const auto* qx = reinterpret_cast<const std::int8_t*>(xb + 2);
        const std::uint32_t bb = row_off + (blk * 8u + b) * 18u;
        const float d = h2f(ld16(w, bb));
        const std::uint32_t q0 = ld32(w, bb + 2u + 8u * h), q1 = ld32(w, bb + 6u + 8u * h);
        std::int32_t sumi = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
            const std::uint32_t lo = 8u * h + i, hi = 16u + 8u * h + i;
            sumi += (nib(q0, i, 0) - 8) * qx[lo] + (nib(q1, i, 0) - 8) * qx[lo + 4] +
                    (nib(q0, i, 4) - 8) * qx[hi] + (nib(q1, i, 4) - 8) * qx[hi + 4];
        }
        return (d * dx) * static_cast<float>(sumi);
    }
    if (t == GGML_TYPE_Q8_0) {
        // block_q8_0 on both sides: thread itid takes block b = itid/2, half
        // h = itid%2 (qs[16h..16h+15]), like ggml_d3d12_mmv_q8_0.hlsl. The
        // weight qs go through ld32 (34-byte blocks sit on 2-byte boundaries);
        // the activation qs are read directly, as in the Q4_0 branch.
        const std::uint32_t b = itid >> 1, h = itid & 1u;
        const std::uint8_t* xb = xq + (blk * 8u + b) * 34u; // block_q8_0
        const float dx = h2f(ld16(xb, 0));
        const auto* qx = reinterpret_cast<const std::int8_t*>(xb + 2 + 16u * h);
        const std::uint32_t bb = row_off + (blk * 8u + b) * 34u;
        const float d = h2f(ld16(w, bb));
        std::int32_t sumi = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
            const std::uint32_t wv = ld32(w, bb + 2u + 16u * h + 4u * i);
            sumi += sbyte(wv, 0) * qx[4 * i] + sbyte(wv, 1) * qx[4 * i + 1] +
                    sbyte(wv, 2) * qx[4 * i + 2] + sbyte(wv, 3) * qx[4 * i + 3];
        }
        return (d * dx) * static_cast<float>(sumi);
    }
    float dy;
    std::memcpy(&dy, xq + blk * 292u, 4); // block_q8_K: float d; int8 qs[256]; ...
    const auto* qx = reinterpret_cast<const std::int8_t*>(xq + blk * 292u + 4u);
    if (t == GGML_TYPE_Q4_K) {
        const std::uint32_t il = itid >> 2, ir = itid & 3u;
        const std::uint32_t e_lo = il * 64u + ir * 8u, e_hi = e_lo + 32u;
        const std::uint32_t bb = row_off + blk * 144u;
        const float d = h2f(ld16(w, bb)), dmin = h2f(ld16(w, bb + 2u));
        std::int32_t sc1, m1, sc2, m2;
        q4k_scale_min(2u * il, w + bb + 4u, &sc1, &m1);
        q4k_scale_min(2u * il + 1u, w + bb + 4u, &sc2, &m2);
        const std::uint32_t qa = ld32(w, bb + 16u + il * 32u + ir * 8u);
        const std::uint32_t qb = ld32(w, bb + 20u + il * 32u + ir * 8u);
        std::int32_t lo = 0, hi = 0, sl = 0, sh = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
            lo += nib(qa, i, 0) * qx[e_lo + i] + nib(qb, i, 0) * qx[e_lo + 4 + i];
            hi += nib(qa, i, 4) * qx[e_hi + i] + nib(qb, i, 4) * qx[e_hi + 4 + i];
            sl += qx[e_lo + i] + qx[e_lo + 4 + i];
            sh += qx[e_hi + i] + qx[e_hi + 4 + i];
        }
        return (d * dy) * static_cast<float>(sc1 * lo + sc2 * hi) -
               (dmin * dy) * static_cast<float>(m1 * sl + m2 * sh);
    }
    if (t == GGML_TYPE_Q5_K) {
        const std::uint32_t il = itid >> 2, ir = itid & 3u;
        const std::uint32_t e_lo = il * 64u + ir * 8u, e_hi = e_lo + 32u;
        const std::uint32_t bb = row_off + blk * 176u;
        const float d = h2f(ld16(w, bb)), dmin = h2f(ld16(w, bb + 2u));
        std::int32_t sc1, m1, sc2, m2;
        q4k_scale_min(2u * il, w + bb + 4u, &sc1, &m1);
        q4k_scale_min(2u * il + 1u, w + bb + 4u, &sc2, &m2);
        const std::uint32_t qa = ld32(w, bb + 48u + il * 32u + ir * 8u);
        const std::uint32_t qb = ld32(w, bb + 52u + il * 32u + ir * 8u);
        const std::uint32_t qha = ld32(w, bb + 16u + ir * 8u);
        const std::uint32_t qhb = ld32(w, bb + 20u + ir * 8u);
        const std::uint32_t bit_lo = 2u * il, bit_hi = bit_lo + 1u;
        auto q5 = [](std::uint32_t q, std::uint32_t hm, std::uint32_t i, std::uint32_t nshift,
                     std::uint32_t bit) {
            return static_cast<std::int32_t>(((q >> (8u * i + nshift)) & 0xFu) |
                                             (((hm >> (8u * i + bit)) & 1u) << 4));
        };
        std::int32_t lo = 0, hi = 0, sl = 0, sh = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
            lo += q5(qa, qha, i, 0, bit_lo) * qx[e_lo + i] +
                  q5(qb, qhb, i, 0, bit_lo) * qx[e_lo + 4 + i];
            hi += q5(qa, qha, i, 4, bit_hi) * qx[e_hi + i] +
                  q5(qb, qhb, i, 4, bit_hi) * qx[e_hi + 4 + i];
            sl += qx[e_lo + i] + qx[e_lo + 4 + i];
            sh += qx[e_hi + i] + qx[e_hi + 4 + i];
        }
        return (d * dy) * static_cast<float>(sc1 * lo + sc2 * hi) -
               (dmin * dy) * static_cast<float>(m1 * sl + m2 * sh);
    }
    if (t == GGML_TYPE_IQ4_XS) {
        const std::uint32_t g = itid >> 1, half = itid & 1u;
        const std::uint32_t bb = row_off + blk * 136u;
        const float d = h2f(ld16(w, bb));
        const std::uint32_t scales_h = ld16(w, bb + 2u);
        const std::uint32_t scales_l = ld32(w, bb + 4u);
        const std::uint32_t sl_byte = (scales_l >> (8u * (g >> 1))) & 0xffu;
        const std::int32_t ls = static_cast<std::int32_t>((sl_byte >> (4u * (g & 1u))) & 0xfu) |
                                static_cast<std::int32_t>(((scales_h >> (2u * g)) & 3u) << 4);
        const std::uint32_t e = g * 32u + half * 16u, shift = 4u * half;
        std::int32_t sumi = 0;
        for (std::uint32_t j = 0; j < 16; ++j) {
            const std::uint32_t qs = ld32(w, bb + 8u + g * 16u + (j & ~3u));
            const std::uint32_t nibv = (qs >> ((j & 3u) * 8u + shift)) & 0xfu;
            sumi += kIq4nl[nibv] * qx[e + j];
        }
        return (d * dy) * static_cast<float>((ls - 32) * sumi);
    }
    if (t == GGML_TYPE_IQ3_XXS) {
        const std::uint32_t ib32 = itid >> 1, half = itid & 1u, l0 = half * 2u;
        const std::uint32_t bb = row_off + blk * 98u;
        const float d = h2f(ld16(w, bb));
        const std::uint32_t gas = ld32(w, bb + 66u + ib32 * 4u);
        const std::uint32_t q3w = ld32(w, bb + 2u + ib32 * 8u + half * 4u);
        const std::int32_t ls = static_cast<std::int32_t>(2u * (gas >> 28) + 1u);
        std::int32_t sumi = 0;
        for (std::uint32_t l = 0; l < 2; ++l) {
            const std::uint32_t grid1 = kIq3xxsGrid[(q3w >> (16u * l)) & 0xffu];
            const std::uint32_t grid2 = kIq3xxsGrid[(q3w >> (16u * l + 8u)) & 0xffu];
            const std::uint32_t signs = ksigns_iq2xs((gas >> (7u * (l0 + l))) & 127u);
            const std::uint32_t e = ib32 * 32u + (l0 + l) * 8u;
            for (std::uint32_t j = 0; j < 4; ++j) {
                std::int32_t g1 = static_cast<std::int32_t>((grid1 >> (8u * j)) & 0xffu);
                std::int32_t g2 = static_cast<std::int32_t>((grid2 >> (8u * j)) & 0xffu);
                if (signs & (1u << j))
                    g1 = -g1;
                if (signs & (1u << (j + 4)))
                    g2 = -g2;
                sumi += g1 * qx[e + j] + g2 * qx[e + 4 + j];
            }
        }
        return (d * dy * 0.25f) * static_cast<float>(ls * sumi);
    }
    // Q6_K
    const std::uint32_t v = itid >> 3, l0 = 4u * (itid & 7u), is = l0 >> 4;
    const std::uint32_t e = 128u * v + l0;
    const std::uint32_t bb = row_off + blk * 210u;
    const std::uint32_t qla = ld32(w, bb + 64u * v + l0);
    const std::uint32_t qlb = ld32(w, bb + 64u * v + 32u + l0);
    const std::uint32_t qh = ld32(w, bb + 128u + 32u * v + l0);
    const std::uint32_t s0 = ld32(w, bb + 192u + 8u * v), s1 = ld32(w, bb + 196u + 8u * v);
    const float d = h2f(ld16(w, bb + 208u));
    auto q6 = [](std::uint32_t ql, std::uint32_t qhw, std::uint32_t i, std::uint32_t qs,
                 std::uint32_t hs) {
        const std::uint32_t lo4 = (ql >> (8u * i + qs)) & 0xFu;
        const std::uint32_t hi2 = (qhw >> (8u * i + hs)) & 3u;
        return static_cast<std::int32_t>(lo4 | (hi2 << 4)) - 32;
    };
    std::int32_t t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    for (std::uint32_t i = 0; i < 4; ++i) {
        t1 += q6(qla, qh, i, 0, 0) * qx[e + i];
        t2 += q6(qlb, qh, i, 0, 2) * qx[e + 32 + i];
        t3 += q6(qla, qh, i, 4, 4) * qx[e + 64 + i];
        t4 += q6(qlb, qh, i, 4, 6) * qx[e + 96 + i];
    }
    const std::int32_t tsum =
        sbyte(s0, is) * t1 + sbyte(s0, is + 2) * t2 + sbyte(s1, is) * t3 + sbyte(s1, is + 2) * t4;
    return (d * dy) * static_cast<float>(tsum);
}

} // namespace

ggml_type d3d12_activation_type(ggml_type weight) {
    return weight == GGML_TYPE_Q4_0 || weight == GGML_TYPE_Q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
}

void d3d12_quantize_activations(ggml_type weight, const float* x, std::size_t x_stride, int k,
                                int ncols, std::uint8_t* out) {
    const ggml_type at = d3d12_activation_type(weight);
    const auto from_float = ggml_get_type_traits_cpu(at)->from_float;
    const std::size_t row = ggml_row_size(at, k);
    for (int c = 0; c < ncols; ++c)
        from_float(x + static_cast<std::size_t>(c) * x_stride, out + c * row, k);
}

void d3d12_mmv_emulate(ggml_type t, const std::uint8_t* w, std::size_t w_row_bytes, const float* x,
                       std::size_t x_stride, float* y, std::size_t y_stride, int n, int k,
                       int ncols) {
    if (!w || !x || !y || n <= 0 || k <= 0 || k % kD3d12Chunk != 0 || ncols <= 0 ||
        !d3d12_weight_type_supported(t))
        return;
    const std::size_t xq_row = ggml_row_size(d3d12_activation_type(t), k);
    std::vector<std::uint8_t> xq(xq_row * static_cast<std::size_t>(ncols) + 4);
    d3d12_quantize_activations(t, x, x_stride, k, ncols, xq.data());
    const std::uint32_t nchunk = static_cast<std::uint32_t>(k / kD3d12Chunk);
    const std::uint32_t threads = static_cast<std::uint32_t>(d3d12_mm_threads(k));
    const std::uint32_t in_flight = threads / 16u;
    float acc[kD3d12MmvThreadsLong];
    for (int c = 0; c < ncols; ++c) {
        const std::uint8_t* xc = xq.data() + static_cast<std::size_t>(c) * xq_row;
        for (int row = 0; row < n; ++row) {
            const std::uint32_t row_off = static_cast<std::uint32_t>(row * w_row_bytes);
            for (std::uint32_t tid = 0; tid < threads; ++tid) {
                float a = 0.f;
                for (std::uint32_t blk = tid >> 4; blk < nchunk; blk += in_flight)
                    a += thread_chunk(t, w, row_off, blk, tid & 15u, xc);
                acc[tid] = a;
            }
            for (int stride = static_cast<int>(threads) / 2; stride > 0; stride >>= 1)
                for (int i = 0; i < stride; ++i)
                    acc[i] += acc[i + stride];
            y[static_cast<std::size_t>(c) * y_stride + row] = acc[0];
        }
    }
}

// The shader in C++, statement for statement where the arithmetic is concerned:
// one group is NUM_ROWS rows by eight columns, and every thread keeps a partial
// per (column, row).
void d3d12_mmv_q4_0_c8_emulate(const std::uint8_t* w, std::size_t w_bytes, std::size_t w_row_bytes,
                               const float* x, std::size_t x_stride, float* y, std::size_t y_stride,
                               int n, int k, int ncols, std::size_t* w_read_end,
                               std::size_t* xq_read_end) {
    if (w_read_end)
        *w_read_end = 0;
    if (xq_read_end)
        *xq_read_end = 0;
    if (!w || !x || !y || n <= 0 || k <= 0 || k % kD3d12Chunk != 0 || ncols <= 0)
        return;
    constexpr std::uint32_t kCols = 8, kRows = static_cast<std::uint32_t>(kD3d12MmvRows);
    const std::size_t xq_row = ggml_row_size(GGML_TYPE_Q8_0, k);
    const std::size_t xq_bytes = xq_row * static_cast<std::size_t>(ncols);
    // Zeroed slack after both buffers: a read past the end is counted below,
    // not undefined here.
    std::vector<std::uint8_t> xq(xq_bytes + 16), wp(w_bytes + 16);
    std::memcpy(wp.data(), w, w_bytes);
    d3d12_quantize_activations(GGML_TYPE_Q4_0, x, x_stride, k, ncols, xq.data());

    std::size_t w_end = 0, x_end = 0;
    auto word = [](const std::vector<std::uint8_t>& buf, std::size_t& end, std::uint32_t at) {
        std::uint32_t v;
        std::memcpy(&v, buf.data() + at, 4);
        end = std::max<std::size_t>(end, at + 4u);
        return v;
    };
    // Load3 at (a - 2) & ~3, then the shader's pair8.
    struct Pair {
        std::uint32_t x, y;
    };
    auto pair8 = [&](const std::vector<std::uint8_t>& buf, std::size_t& end, std::uint32_t a) {
        const std::uint32_t base = (a - 2u) & ~3u;
        const std::uint32_t w0 = word(buf, end, base), w1 = word(buf, end, base + 4u),
                            w2 = word(buf, end, base + 8u);
        return (a & 2u) != 0u ? Pair{(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16)}
                              : Pair{w1, w2};
    };
    auto half = [&](const std::vector<std::uint8_t>& buf, std::size_t& end, std::uint32_t a) {
        const std::uint32_t v = word(buf, end, a & ~3u);
        return h2f((a & 2u) != 0u ? (v >> 16) : (v & 0xffffu));
    };
    auto centered = [](std::uint32_t v) { return ((v & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u; };
    // dot4add_i8packed with a zero accumulator.
    auto dot4 = [](std::uint32_t a, std::uint32_t b) {
        std::int32_t s = 0;
        for (std::uint32_t i = 0; i < 4; ++i)
            s += sbyte(a, i) * sbyte(b, i);
        return s;
    };

    const std::uint32_t un = static_cast<std::uint32_t>(n), uc = static_cast<std::uint32_t>(ncols);
    const std::uint32_t nchunk = static_cast<std::uint32_t>(k / kD3d12Chunk);
    const std::uint32_t threads = static_cast<std::uint32_t>(d3d12_mm_threads(k));
    const std::uint32_t in_flight = threads / 16u;
    const std::uint32_t x_row = static_cast<std::uint32_t>(xq_row);
    const std::uint32_t w_row = static_cast<std::uint32_t>(w_row_bytes);
    std::vector<float> sum(static_cast<std::size_t>(kCols) * threads * kRows);
    auto tile = [&](std::uint32_t c, std::uint32_t tid, std::uint32_t r) -> float& {
        return sum[(static_cast<std::size_t>(c) * threads + tid) * kRows + r];
    };
    for (std::uint32_t row0 = 0; row0 < un; row0 += kRows) {
        for (std::uint32_t col0 = 0; col0 < uc; col0 += kCols) {
            for (std::uint32_t tid = 0; tid < threads; ++tid) {
                const std::uint32_t itid = tid & 15u, b = itid >> 1, h = itid & 1u;
                float acc[kCols][kRows] = {};
                for (std::uint32_t blk = tid >> 4; blk < nchunk; blk += in_flight) {
                    float dx[kCols];
                    Pair lo[kCols], hi[kCols];
                    for (std::uint32_t c = 0; c < kCols; ++c) {
                        const std::uint32_t col = std::min(col0 + c, uc - 1u);
                        const std::uint32_t xb = col * x_row + (blk * 8u + b) * 34u;
                        dx[c] = half(xq, x_end, xb);
                        lo[c] = pair8(xq, x_end, xb + 2u + 8u * h);
                        hi[c] = pair8(xq, x_end, xb + 18u + 8u * h);
                    }
                    for (std::uint32_t r = 0; r < kRows; ++r) {
                        const std::uint32_t row = std::min(row0 + r, un - 1u);
                        const std::uint32_t bb = row * w_row + (blk * 8u + b) * 18u;
                        const float d = half(wp, w_end, bb);
                        const Pair q = pair8(wp, w_end, bb + 2u + 8u * h);
                        const std::uint32_t lo0 = centered(q.x), lo1 = centered(q.y);
                        const std::uint32_t hi0 = centered(q.x >> 4), hi1 = centered(q.y >> 4);
                        for (std::uint32_t c = 0; c < kCols; ++c) {
                            const std::int32_t l = dot4(lo1, lo[c].y) + dot4(lo0, lo[c].x);
                            const std::int32_t u = dot4(hi1, hi[c].y) + dot4(hi0, hi[c].x);
                            acc[c][r] += (d * dx[c]) * static_cast<float>(l + u);
                        }
                    }
                }
                for (std::uint32_t c = 0; c < kCols; ++c)
                    for (std::uint32_t r = 0; r < kRows; ++r)
                        tile(c, tid, r) = acc[c][r];
            }
            for (std::uint32_t stride = threads / 2u; stride > 1u; stride >>= 1u)
                for (std::uint32_t tid = 0; tid < stride; ++tid)
                    for (std::uint32_t c = 0; c < kCols; ++c)
                        for (std::uint32_t r = 0; r < kRows; ++r)
                            tile(c, tid, r) += tile(c, tid + stride, r);
            for (std::uint32_t c = 0; c < kCols && col0 + c < uc; ++c)
                for (std::uint32_t r = 0; r < kRows && row0 + r < un; ++r)
                    y[static_cast<std::size_t>(col0 + c) * y_stride + row0 + r] =
                        tile(c, 0, r) + tile(c, 1, r);
        }
    }
    if (w_read_end)
        *w_read_end = w_end;
    if (xq_read_end)
        *xq_read_end = x_end;
}

void d3d12_get_rows_emulate(ggml_type t, const std::uint8_t* w, std::size_t w_row_bytes,
                            const std::int32_t* ids, int n_ids, int k, float* y,
                            std::size_t y_stride) {
    if (!w || !ids || !y || n_ids <= 0 || k <= 0 || k % kD3d12Chunk != 0 ||
        !d3d12_get_rows_type_supported(t))
        return;
    auto ld8 = [&](std::uint32_t a) { return (ld32(w, a & ~3u) >> ((a & 3u) * 8u)) & 0xffu; };
    // One thread group per (256-element chunk, id); thread tid = 32v + l writes
    // elements 128v + l + {0, 32, 64, 96}, as dequantize_row_q6_K's inner loop.
    for (int i = 0; i < n_ids; ++i) {
        for (std::uint32_t blk = 0; blk < static_cast<std::uint32_t>(k / kD3d12Chunk); ++blk) {
            const std::uint32_t bb = static_cast<std::uint32_t>(ids[i] * w_row_bytes) + blk * 210u;
            const float d = h2f(ld16(w, bb + 208u));
            for (std::uint32_t tid = 0; tid < 64u; ++tid) {
                const std::uint32_t v = tid >> 5, l = tid & 31u, is = l >> 4;
                const std::uint32_t qla = ld8(bb + 64u * v + l), qlb = ld8(bb + 64u * v + l + 32u);
                const std::uint32_t qh = ld8(bb + 128u + 32u * v + l);
                auto sc = [&](std::uint32_t j) {
                    return static_cast<float>(
                        static_cast<std::int8_t>(ld8(bb + 192u + 8u * v + is + j)));
                };
                const int q1 = static_cast<int>((qla & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((qlb & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((qla >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((qlb >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
                float* out = y + static_cast<std::size_t>(i) * y_stride + blk * 256u + 128u * v + l;
                out[0] = d * sc(0) * static_cast<float>(q1);
                out[32] = d * sc(2) * static_cast<float>(q2);
                out[64] = d * sc(4) * static_cast<float>(q3);
                out[96] = d * sc(6) * static_cast<float>(q4);
            }
        }
    }
}

} // namespace xllama

#endif // XLLAMA_USE_LLAMA
