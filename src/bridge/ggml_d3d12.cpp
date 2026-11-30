// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// Built only with the llama.cpp backend (it links ggml); the ORT-only UWP
// variant compiles this file to nothing.
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/ggml_d3d12.h"
    #include "ggml_transfer.h"
    #include "xllama/d3d12_quant_cache.h"

    #include "ggml-cpu.h"

    #include <algorithm>
    #include <atomic>
    #include <cmath>
    #include <cstdio>
    #include <cstring>
    #include <ctime>
    #include <limits>
    #include <optional>
    #include <string>
    #include <string_view>
    #include <vector>

namespace xllama {

// --- Pure rules (host-tested) ---

bool d3d12_weight_type_supported(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q5_K || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ3_XXS;
}

D3d12Dispatch d3d12_mm_dispatch(std::int64_t n, std::int64_t ncols, int columns_per_group) {
    D3d12Dispatch d;
    if (n <= 0 || ncols < 0 || (columns_per_group != 1 && columns_per_group != 4))
        return d;
    if (ncols == 0) { // no output rows in this ubatch: a no-op, still ours
        d.ok = true;
        return d;
    }
    // Division first: n + kD3d12MmvRows - 1 would overflow near INT64_MAX.
    const std::int64_t gx = n / kD3d12MmvRows + (n % kD3d12MmvRows != 0);
    const std::int64_t gy = ncols / columns_per_group + (ncols % columns_per_group != 0);
    d.ok = gx <= kD3d12MaxGroups && gy <= kD3d12MaxGroups;
    if (d.ok) {
        d.groups_x = static_cast<std::uint32_t>(gx);
        d.groups_y = static_cast<std::uint32_t>(gy);
    }
    return d;
}

int d3d12_prefill_columns(std::string_view config) {
    if (config.size() >= 16)
        return 1;
    const auto first = config.find_first_not_of(" \t\r\n");
    return first != std::string_view::npos && config[first] == '4' &&
                   config.find_first_not_of(" \t\r\n", first + 1) == std::string_view::npos
               ? 4
               : 1;
}

int d3d12_mm_columns_per_group(ggml_type weight, std::int64_t ncols, int prefill_columns) {
    const bool has_c4 =
        weight == GGML_TYPE_Q4_0 || weight == GGML_TYPE_Q4_K || weight == GGML_TYPE_Q6_K;
    return prefill_columns == 4 && ncols > 1 && has_c4 ? 4 : 1;
}

int d3d12_mm_threads(std::int64_t k) {
    return k / kD3d12Chunk >= kD3d12LongKChunks ? kD3d12MmvThreadsLong : kD3d12MmvThreadsShort;
}

bool d3d12_mm_supported(const D3d12MatmulDesc& d, unsigned optional_ready) {
    return d3d12_weight_type_supported(d.src0_type) &&
           d3d12_optional_mmv_ready(d.src0_type, optional_ready) && d.src0_in_weight_buffer &&
           d.src0_contiguous && d.src1_contiguous && d.src1_type == GGML_TYPE_F32 &&
           d.dst_type == GGML_TYPE_F32 && d.ne00 > 0 && d.ne00 % kD3d12Chunk == 0 &&
           d.ne00 == d.ne10 && d.ne02 == 1 && d.ne03 == 1 && d.ne12 == 1 && d.ne13 == 1 &&
           d3d12_mm_dispatch(d.ne01, d.ne11).ok;
}

bool d3d12_get_rows_type_supported(ggml_type t) {
    return t == GGML_TYPE_Q6_K;
}

bool d3d12_get_rows_supported(const D3d12GetRowsDesc& d) {
    return d3d12_get_rows_type_supported(d.src0_type) && d.src0_in_weight_buffer &&
           d.src0_contiguous && d.src1_contiguous && d.src1_type == GGML_TYPE_I32 &&
           d.dst_type == GGML_TYPE_F32 && d.ne00 > 0 && d.ne00 % kD3d12Chunk == 0 && d.ne02 == 1 &&
           d.ne03 == 1 && d.ne10 >= 0 && d.ne10 <= kD3d12MaxGroups && d.ne11 == 1 && d.ne12 == 1 &&
           d.ne00 / kD3d12Chunk <= kD3d12MaxGroups;
}

bool d3d12_add_supported(const D3d12AddDesc& d) {
    return d.src0_type == GGML_TYPE_F32 && d.src1_type == GGML_TYPE_F32 &&
           d.dst_type == GGML_TYPE_F32 && d.src1_in_weight_buffer && d.src0_rows_contiguous &&
           d.src1_contiguous && d.ne00 > 0 && d.ne10 == d.ne00 && d.ne11 == 1 && d.ne12 == 1 &&
           d.ne13 == 1 && d.ne01 >= 0 && d.ne02 == 1 && d.ne03 == 1 &&
           d.ne00 <= std::int64_t(kD3d12MaxGroups) * kD3d12AddThreads && d.ne01 <= kD3d12MaxGroups;
}

namespace {

// The shader indexes four-byte structured elements with uint32 column * stride + i.
bool add_view_addressable(const ggml_tensor* t) {
    if (t->view_offs % sizeof(float) != 0 || t->nb[0] != sizeof(float))
        return false;
    if (t->ne[1] == 0)
        return true;
    // ggml_view_2d sets nb[1] after checking the dense byte count. Validate
    // the strided extent against the owner before staging or binding the view.
    const std::size_t bytes = ggml_nbytes(d3d12_tensor_owner(t));
    const std::size_t row_bytes = std::size_t(t->ne[0]) * sizeof(float);
    if (t->view_offs > bytes || row_bytes > bytes - t->view_offs)
        return false;
    if (t->ne[1] == 1)
        return true;
    const auto last_col = std::uint64_t(t->ne[1] - 1);
    const auto max_index = std::numeric_limits<std::uint32_t>::max();
    return t->nb[1] % sizeof(float) == 0 &&
           t->nb[1] <= (bytes - t->view_offs - row_bytes) / last_col &&
           t->nb[1] / sizeof(float) <= (max_index - std::uint64_t(t->ne[0] - 1)) / last_col;
}

} // namespace

bool d3d12_add_supported(const ggml_tensor* op, ggml_backend_buffer_type_t weights_buft,
                         ggml_backend_buffer_type_t host_buft) {
    if (!op || op->op != GGML_OP_ADD || !op->src[0] || !op->src[1])
        return false;
    const ggml_tensor* a = op->src[0];
    const ggml_tensor* b = op->src[1];
    const auto bbuf = d3d12_tensor_owner(b)->buffer;
    D3d12AddDesc d;
    d.src0_type = a->type;
    d.ne00 = a->ne[0];
    d.ne01 = a->ne[1];
    d.ne02 = a->ne[2];
    d.ne03 = a->ne[3];
    d.src1_type = b->type;
    d.ne10 = b->ne[0];
    d.ne11 = b->ne[1];
    d.ne12 = b->ne[2];
    d.ne13 = b->ne[3];
    d.dst_type = op->type;
    d.src0_rows_contiguous = a->nb[0] == sizeof(float);
    d.src1_contiguous = ggml_is_contiguous(b);
    d.src1_in_weight_buffer = bbuf && ggml_backend_buffer_get_type(bbuf) == weights_buft;
    if (!d3d12_add_supported(d) || !ggml_are_same_shape(a, op))
        return false;
    const auto abuf = d3d12_tensor_owner(a)->buffer;
    const auto ybuf = d3d12_tensor_owner(op)->buffer;
    return (!abuf || ggml_backend_buffer_is_host(abuf)) &&
           (!ybuf || ggml_backend_buffer_get_type(ybuf) == host_buft) && add_view_addressable(a) &&
           add_view_addressable(b) && add_view_addressable(op) &&
           (op->ne[1] <= 1 || op->nb[1] >= std::size_t(op->ne[0]) * sizeof(float));
}

bool d3d12_rope_supported(const D3d12RopeDesc& d) {
    // Same span as the dispatch in submit_ops.
    const std::int64_t span = d3d12_rope_span(d.n_dims, d.ne0);
    const std::int64_t groups = (span + kD3d12RopeThreads - 1) / kD3d12RopeThreads;
    return d.src0_type == GGML_TYPE_F32 && d.dst_type == GGML_TYPE_F32 && d.same_shape &&
           d.src0_contiguous && d.dst_contiguous && !d.src0_in_weight_buffer &&
           !d.src0_in_non_host_buffer && !d.pos_in_non_host_buffer && d.pos_type == GGML_TYPE_I32 &&
           !d.has_freq_factors &&
           (d.mode == kD3d12RopeModeNormal || d.mode == kD3d12RopeModeNeox) &&
           d.ext_factor == 0.0f && d.n_offs == 0 && d.n_dims > 0 && d.n_dims % 2 == 0 &&
           d.n_dims <= d.ne0 && d.ne0 > 0 && d.ne1 > 0 && d.ne2 > 0 && d.ne3 == 1 &&
           d.ne_pos == d.ne2 && d.ne1 <= kD3d12MaxGroups && d.ne2 <= kD3d12MaxGroups &&
           groups <= kD3d12MaxGroups;
}

void d3d12_rope_cache(const D3d12RopeParams& p, std::int32_t pos, float* table) {
    // Same float operations, in the same order, as ggml-cpu ops.cpp
    // (ggml_rope_cache_init with freq_factors == null and ext_factor == 0).
    const float theta_scale = powf(p.freq_base, -2.0f / static_cast<float>(p.n_dims));
    float theta = static_cast<float>(static_cast<std::int64_t>(pos));
    for (int i0 = 0; i0 < p.n_dims; i0 += 2) {
        const float theta_interp = p.freq_scale * (theta / 1.0f);
        table[i0 + 0] = cosf(theta_interp) * p.attn_factor;
        table[i0 + 1] = sinf(theta_interp) * p.attn_factor;
        theta *= theta_scale;
    }
}

void d3d12_rope_emulate(const D3d12RopeParams& p, int mode, std::int64_t ne0, std::int64_t rows,
                        std::int64_t tokens, const std::int32_t* pos, const float* x, float* y) {
    std::vector<float> table(static_cast<std::size_t>(p.n_dims));
    const int half = p.n_dims / 2;
    for (std::int64_t t = 0; t < tokens; ++t) {
        d3d12_rope_cache(p, pos[t], table.data());
        for (std::int64_t r = 0; r < rows; ++r) {
            const float* xs = x + (t * rows + r) * ne0;
            float* ys = y + (t * rows + r) * ne0;
            for (int pr = 0; pr < half; ++pr) {
                const float c = table[2 * pr], s = table[2 * pr + 1];
                const int i0 = mode == kD3d12RopeModeNormal ? 2 * pr : pr;
                const int i1 = mode == kD3d12RopeModeNormal ? 2 * pr + 1 : pr + half;
                const float x0 = xs[i0], x1 = xs[i1];
                ys[i0] = x0 * c - x1 * s;
                ys[i1] = x0 * s + x1 * c;
            }
            for (std::int64_t i = p.n_dims; i < ne0; ++i)
                ys[i] = xs[i];
        }
    }
}

bool d3d12_place_tied_embedding(ggml_type embd_type, bool has_output_weight) {
    return !has_output_weight && d3d12_get_rows_type_supported(embd_type);
}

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
// Q4_0, block_q8_K for Q4_K / Q5_K / Q6_K / IQ4_XS / IQ3_XXS). Integer sums
// are exact; the float terms follow ggml's vec_dot (#312).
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
    return weight == GGML_TYPE_Q4_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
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

// --- Selftest reports ---

const char* d3d12_selftest_csv_header() {
    return "type,n,k,ncols,rel_err,gpu_ms,packed_gbs,ok,d3d12_ran,host,date,error\n";
}

bool d3d12_flag_enabled(std::string_view config) {
    const auto first = config.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos || config[first] != '1')
        return false;
    return config.find_first_not_of(" \t\r\n", first + 1) == std::string_view::npos;
}

const char* d3d12_cols_class(std::int64_t ncols) {
    if (ncols <= 1)
        return "1";
    if (ncols < 64)
        return "2-63";
    if (ncols < 512)
        return "64-511";
    return "512+";
}

void D3d12DispatchProfile::add(const D3d12DispatchKind& kind, double gpu_ms, double weight_bytes,
                               std::int64_t ncols) {
    auto it = std::find_if(rows_.begin(), rows_.end(),
                           [&](const D3d12DispatchRow& r) { return r.kind == kind; });
    if (it == rows_.end()) {
        rows_.push_back(D3d12DispatchRow{kind});
        it = rows_.end() - 1;
    }
    ++it->count;
    it->gpu_ms += gpu_ms;
    it->weight_bytes += weight_bytes;
    it->columns += static_cast<std::uint64_t>(ncols > 0 ? ncols : 0);
}

std::vector<D3d12DispatchRow> D3d12DispatchProfile::sorted() const {
    std::vector<D3d12DispatchRow> out = rows_;
    std::stable_sort(
        out.begin(), out.end(),
        [](const D3d12DispatchRow& a, const D3d12DispatchRow& b) { return a.gpu_ms > b.gpu_ms; });
    return out;
}

namespace {
void write_ms_or_missing(char* buf, std::size_t n, std::uint64_t timed, double ms) {
    if (timed == 0)
        std::snprintf(buf, n, "missing");
    else
        std::snprintf(buf, n, "%.3f", ms);
}
} // namespace

std::string format_d3d12_dispatch_profile(const char* phase, const D3d12DispatchProfile& p) {
    if (p.empty())
        return {};
    std::string out;
    double total = 0.0;
    std::uint64_t timed = 0;
    for (const D3d12DispatchRow& r : p.sorted()) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[xllama] d3d12-dispatch phase=%s op=%s type=%s cpg=%d threads=%d cols=%s "
                      "count=%llu gpu_ms=%.3f ms_per=%.4f weight_mib=%.1f columns=%llu\n",
                      phase ? phase : "-", r.kind.op.c_str(), r.kind.type.c_str(),
                      r.kind.columns_per_group, r.kind.threads, r.kind.cols.c_str(),
                      static_cast<unsigned long long>(r.count), r.gpu_ms,
                      r.count ? r.gpu_ms / static_cast<double>(r.count) : 0.0,
                      r.weight_bytes / 1048576.0, static_cast<unsigned long long>(r.columns));
        out += buf;
        total += r.gpu_ms;
        timed += r.count;
    }
    char gpu[32];
    write_ms_or_missing(gpu, sizeof(gpu), timed, total);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[xllama] d3d12-dispatch phase=%s summary kinds=%zu timed=%llu missing=%llu "
                  "gpu_ms=%s\n",
                  phase ? phase : "-", p.rows().size(), static_cast<unsigned long long>(timed),
                  static_cast<unsigned long long>(p.missing()), gpu);
    out += buf;
    return out;
}

namespace {

std::optional<int> parse_nonneg_int(std::string_view s, std::size_t i, std::size_t* end) {
    if (i >= s.size() || s[i] < '0' || s[i] > '9')
        return std::nullopt;
    int v = 0;
    std::size_t j = i;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9') {
        const int d = s[j] - '0';
        if (v > (std::numeric_limits<int>::max() - d) / 10)
            return std::nullopt;
        v = v * 10 + d;
        ++j;
    }
    if (end)
        *end = j;
    return v;
}

bool layer_component_end(std::string_view s, std::size_t j) {
    return j == s.size() || s[j] == '.' || s[j] == '#' || s[j] == '/';
}

} // namespace

std::optional<int> d3d12_layer_from_name(std::string_view name) {
    std::string_view inner = name;
    const auto hash1 = name.find('#');
    const auto hash2 = name.rfind('#');
    if (hash1 != std::string_view::npos && hash2 != hash1)
        inner = name.substr(hash1 + 1, hash2 - hash1 - 1);

    for (std::size_t i = 0; i + 4 <= inner.size(); ++i) {
        if ((i == 0 || inner[i - 1] == '.' || inner[i - 1] == '/' || inner[i - 1] == '#') &&
            inner.compare(i, 4, "blk.") == 0) {
            std::size_t end = 0;
            const auto v = parse_nonneg_int(inner, i + 4, &end);
            if (v && layer_component_end(inner, end))
                return v;
        }
    }

    const auto dash = inner.rfind('-');
    if (dash != std::string_view::npos && dash + 1 < inner.size()) {
        std::size_t end = 0;
        const auto v = parse_nonneg_int(inner, dash + 1, &end);
        if (v && end == inner.size())
            return v;
    }
    return std::nullopt;
}

std::optional<int> d3d12_layer_from_names(std::string_view tensor_name,
                                          std::string_view node_name) {
    if (const auto layer = d3d12_layer_from_name(tensor_name))
        return layer;
    return d3d12_layer_from_name(node_name);
}

std::string d3d12_layer_label(std::optional<int> layer) {
    if (!layer)
        return kD3d12UnattributedLayer;
    return std::to_string(*layer);
}

void D3d12LayerProfile::add(const D3d12LayerKey& key, const std::optional<double>& gpu_ms,
                            const std::optional<double>& wait_ms) {
    auto it = std::find_if(rows_.begin(), rows_.end(),
                           [&](const D3d12LayerRow& r) { return r.key == key; });
    if (it == rows_.end()) {
        rows_.push_back(D3d12LayerRow{key});
        it = rows_.end() - 1;
    }
    ++it->count;
    if (gpu_ms) {
        ++it->gpu_timed;
        it->gpu_ms += *gpu_ms;
    } else {
        ++it->gpu_missing;
    }
    if (wait_ms) {
        ++it->wait_timed;
        it->wait_ms += *wait_ms;
    } else {
        ++it->wait_missing;
    }
}

std::vector<D3d12LayerRow> D3d12LayerProfile::sorted() const {
    std::vector<D3d12LayerRow> out = rows_;
    std::stable_sort(out.begin(), out.end(), [](const D3d12LayerRow& a, const D3d12LayerRow& b) {
        const bool a_u = !a.key.layer.has_value();
        const bool b_u = !b.key.layer.has_value();
        if (a_u != b_u)
            return b_u; // unattributed last
        if (a.key.layer && b.key.layer && *a.key.layer != *b.key.layer)
            return *a.key.layer < *b.key.layer;
        return a.key.op < b.key.op;
    });
    return out;
}

std::string format_d3d12_layer_profile(const char* phase, const D3d12LayerProfile& p) {
    if (p.empty())
        return {};
    std::string out;
    std::uint64_t timed = 0, missing = 0, wait_timed = 0, wait_missing = 0;
    double gpu_total = 0.0, wait_total = 0.0;
    for (const D3d12LayerRow& r : p.sorted()) {
        char gpu[32], wait[32];
        write_ms_or_missing(gpu, sizeof(gpu), r.gpu_timed, r.gpu_ms);
        write_ms_or_missing(wait, sizeof(wait), r.wait_timed, r.wait_ms);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[xllama] d3d12-layer phase=%s layer=%s op=%s count=%llu gpu_ms=%s "
                      "wait_ms=%s gpu_missing=%llu wait_missing=%llu\n",
                      phase ? phase : "-", d3d12_layer_label(r.key.layer).c_str(), r.key.op.c_str(),
                      static_cast<unsigned long long>(r.count), gpu, wait,
                      static_cast<unsigned long long>(r.gpu_missing),
                      static_cast<unsigned long long>(r.wait_missing));
        out += buf;
        timed += r.gpu_timed;
        missing += r.gpu_missing;
        wait_timed += r.wait_timed;
        wait_missing += r.wait_missing;
        gpu_total += r.gpu_ms;
        wait_total += r.wait_ms;
    }
    char gpu[32], wait[32];
    write_ms_or_missing(gpu, sizeof(gpu), timed, gpu_total);
    write_ms_or_missing(wait, sizeof(wait), wait_timed, wait_total);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[xllama] d3d12-layer phase=%s summary rows=%zu timed=%llu missing=%llu "
                  "gpu_ms=%s wait_ms=%s wait_missing=%llu\n",
                  phase ? phase : "-", p.rows().size(), static_cast<unsigned long long>(timed),
                  static_cast<unsigned long long>(missing), gpu, wait,
                  static_cast<unsigned long long>(wait_missing));
    out += buf;
    return out;
}

std::string format_d3d12_phase(const char* phase, const D3d12PhaseStats& s) {
    char gpu[32];
    if (s.gpu_time_valid())
        std::snprintf(gpu, sizeof(gpu), "%.3f", s.gpu_ms);
    else
        std::snprintf(gpu, sizeof(gpu), "unavailable");
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "[xllama] d3d12-phase phase=%s calls=%llu submissions=%llu dispatches=%llu "
                  "wall_ms=%.3f quant_ms=%.3f record_ms=%.3f exec_wait_ms=%.3f gpu_ms=%s "
                  "ts_valid=%llu ts_missing=%llu\n",
                  phase ? phase : "-", static_cast<unsigned long long>(s.calls),
                  static_cast<unsigned long long>(s.submissions),
                  static_cast<unsigned long long>(s.dispatches), s.wall_ms, s.quant_ms, s.record_ms,
                  s.exec_wait_ms, gpu, static_cast<unsigned long long>(s.ts_valid),
                  static_cast<unsigned long long>(s.ts_missing));
    return buf;
}

float d3d12_add_f32_daz_ftz(float x, float y) {
    const auto flush = [](float v) {
        return std::fpclassify(v) == FP_SUBNORMAL ? std::copysign(0.0f, v) : v;
    };
    return flush(flush(x) + flush(y));
}

D3d12F32Match d3d12_match_f32_exact_or_ftz(const float* actual, const float* exact,
                                           const float* ftz, std::size_t count, std::size_t stride,
                                           std::size_t offset, std::size_t width) {
    const auto bits = [](const float* p, std::size_t i) {
        std::uint32_t b = 0;
        std::memcpy(&b, p + i, sizeof(b));
        return b;
    };
    D3d12F32Match m;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t a = bits(actual, i), e = bits(exact, i), f = bits(ftz, i);
        if (a == e)
            continue;
        if (a == f) {
            m.ftz = true;
            continue;
        }
        const std::size_t col = stride ? i / stride : 0;
        const std::size_t pos = stride ? i % stride : i;
        const bool in_view = pos >= offset && pos - offset < width;
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "i=%zu col=%zu %s=%zu expected=0x%08x ftz=0x%08x got=0x%08x", i, col,
                      in_view ? "elem" : "pad", in_view ? pos - offset : pos,
                      static_cast<unsigned>(e), static_cast<unsigned>(f), static_cast<unsigned>(a));
        m.first_mismatch = buf;
        m.ftz = false;
        return m;
    }
    m.ok = true;
    return m;
}

std::string format_d3d12_selftest_row(const D3d12SelftestRow& r, const char* host_label) {
    char date_buf[32];
    std::time_t now = std::time(nullptr);
    std::strftime(date_buf, sizeof(date_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::string err = r.error.empty() ? "-" : r.error;
    for (char& ch : err)
        if (ch == ',' || ch == '\n' || ch == '\r')
            ch = ' ';
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s,%d,%d,%d,%.3g,%.4f,%.2f,%d,%d,%s,%s,%s\n", r.type.c_str(),
                  r.n, r.k, r.ncols, r.rel_err, r.gpu_ms, r.packed_gbs, r.ok ? 1 : 0,
                  r.d3d12_ran ? 1 : 0, host_label ? host_label : "unknown", date_buf, err.c_str());
    return buf;
}

} // namespace xllama

    #if !defined(_WIN32)

namespace xllama {

bool ggml_d3d12_register() {
    return false;
}

ggml_backend_buffer_type_t ggml_d3d12_weights_buft() {
    return nullptr;
}

bool ggml_d3d12_take_stats(D3d12PhaseStats* out) {
    if (out)
        *out = D3d12PhaseStats{};
    return false;
}

D3d12DeviceCapabilities ggml_d3d12_device_capabilities() {
    return {};
}

void run_d3d12_selftest(std::vector<D3d12SelftestRow>* out) {
    if (!out)
        return;
    D3d12SelftestRow r;
    r.type = "-";
    r.error = "d3d12 unavailable on this platform";
    out->push_back(std::move(r));
}

} // namespace xllama

    #else // _WIN32 — the backend itself

        #include <atomic>
        #include <chrono>
        #include <cstdint>
        #include <memory>
        #include <mutex>
        #include <new>
        #include <random>
        #include <thread>
        #include <utility>

        #include <dxgi1_4.h>

        #include "d3d12_cache_selftest.h"
        #include "d3d12_capabilities.h"
        #include "d3d12_compute.h"
        #include "ggml-alloc.h"
        #include "ggml-backend-impl.h"
        #include "ggml-backend.h"
        #include "ggml_d3d12_add_bias_f32_dxil.h"
        #include "ggml_d3d12_get_rows_q6_k_dxil.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t64_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q5_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q5_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_c4_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_t64_dxil.h"
        #include "ggml_d3d12_rope_f32_dxil.h"
        #include "xllama/d3d12_dyn.h"
        #include "xllama/local_knob.h"
        #include "xllama/platform.h"

namespace xllama {
namespace {

using d3d12c::ComPtr;

enum Pso {
    kPsoQ40 = 0,
    kPsoQ4K = 1,
    kPsoQ6K = 2,
    kPsoRequiredCount = 3, // Q4_0 / Q4_K / Q6_K: a failed PSO takes the backend down
    kPsoQ5K = 3,
    kPsoIq4Xs = 4,
    kPsoIq3Xxs = 5,
    kPsoCount = 6
};

int pso_for(ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q4_0:
        return kPsoQ40;
    case GGML_TYPE_Q4_K:
        return kPsoQ4K;
    case GGML_TYPE_Q6_K:
        return kPsoQ6K;
    case GGML_TYPE_Q5_K:
        return kPsoQ5K;
    case GGML_TYPE_IQ4_XS:
        return kPsoIq4Xs;
    case GGML_TYPE_IQ3_XXS:
        return kPsoIq3Xxs;
    default:
        return -1;
    }
}

struct BoundResource {
    ComPtr<ID3D12Resource> resource;
    const std::uint8_t* host = nullptr;
    std::size_t bytes = 0;
};

// Process-wide D3D12 state behind the ggml device. One queue, serialised.
struct Gpu {
    ComPtr<ID3D12Device> device;
    std::optional<D3D12_FEATURE_DATA_ARCHITECTURE1> architecture;
    D3d12ShaderModelResult shader_model; // the one SHADER_MODEL query (#796)
    ComPtr<ID3D12CommandQueue> queue;
    std::optional<HRESULT> direct_queue_create_hr;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cl;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso[kPsoCount][2]; // [type][0 = 64 threads, 1 = 128]
    unsigned optional_mmv = 0;                     // kD3d12OptionalMmv* bits that created
    // #778 opt-in four-column prefill (d3d12-prefill-columns.txt = 4): Q4_0 /
    // Q4_K / Q6_K only, indexed like pso. Not created unless the knob is set.
    ComPtr<ID3D12PipelineState> pso_c4[kPsoRequiredCount][2];
    int prefill_columns = 1;
    ComPtr<ID3D12PipelineState> pso_get_rows; // Q6_K
    ComPtr<ID3D12PipelineState> pso_add_bias; // F32 bias ADD
    ComPtr<ID3D12PipelineState> pso_rope;     // F32 ROPE
    // d3d12-bias-add.txt = 1: supports_op accepts the bias ADD, so llama.cpp
    // places biases in D3D12_Weights and keeps them in the projection's split.
    bool bias_add = false;
    bool rope = false;
    ComPtr<ID3D12QueryHeap> ts;
    ComPtr<ID3D12Resource> ts_rb;
    // #421 per-dispatch timing (d3d12-dispatch-timing.txt): one timestamp
    // before the first dispatch and one after each, grown on demand.
    bool dispatch_timing = false;
    ComPtr<ID3D12QueryHeap> dts;
    ComPtr<ID3D12Resource> dts_rb;
    UINT dts_cap = 0;
    ComPtr<ID3D12Resource> staging;  // weight upload ring (kStagingBytes)
    ComPtr<ID3D12Resource> readback; // get_tensor on weights (kStagingBytes)
    std::uint8_t* staging_ptr = nullptr;
    std::uint8_t* readback_ptr = nullptr;
    // q8 activations for the next submission (CPU-written, GPU-read; grows on
    // demand to the largest single input, ~6 MiB for a 512-token ubatch).
    ComPtr<ID3D12Resource> xq;
    std::uint8_t* xq_ptr = nullptr;
    std::size_t xq_bytes = 0;
    // One list at a time. The singleton owns the command objects, pipelines,
    // scratch and timestamp buffers. Pin the additional tensor allocations
    // named by root GPU addresses and weight copies before executing the list.
    ComPtr<ID3D12Fence> submission_fence;
    std::vector<BoundResource> bound_resources;
    bool submitted = false;
    UINT64 submission_target = 0;
    bool marker_accepted = false;
    std::atomic<bool> disabled{false};
    UINT64 ts_freq = 0;
    LUID luid = {};
    double last_gpu_ms = 0.0;
    // Per-backend-lifetime counters, logged when the backend is freed.
    std::uint64_t n_calls = 0;
    std::uint64_t n_dispatches = 0; // MUL_MAT + GET_ROWS + ADD
    std::uint64_t n_c4_dispatches = 0;
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    // #421: activity since the last ggml_d3d12_take_stats(), guarded by mu.
    D3d12PhaseStats phase;
    std::mutex mu;
    bool ok = false;
    std::atomic<bool> removed_reason_logged{false}; // see log_device_removed_once
    std::string error;
};

// Weight upload / readback ring. Mapped for the process lifetime and counted in
// its working set, so it stays small: 64 MiB each put the first GPU-layer
// smoke at 640 MB peak vs 311 MB on the CPU (D2b); 8 MiB costs a few more
// round trips at load only.
constexpr UINT64 kStagingBytes = 8ull << 20;

// `with_rope` adds u2 (the ROPE cos/sin table). Without the knob the signature
// is the four-parameter one every other kernel was built against.
ComPtr<ID3D12RootSignature> make_root_sig(ID3D12Device* device, bool with_rope, std::string* err) {
    D3D12_ROOT_PARAMETER p[5] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[0].Constants.ShaderRegister = 0;
    p[0].Constants.Num32BitValues = 8;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; // t0 weights
    p[1].Descriptor.ShaderRegister = 0;
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u0 output
    p[2].Descriptor.ShaderRegister = 0;
    p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u1 activations
    p[3].Descriptor.ShaderRegister = 1;
    p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u2 ROPE cos/sin table
    p[4].Descriptor.ShaderRegister = 2;
    for (auto& q : p)
        q.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC desc = {};
    desc.NumParameters = with_rope ? 5 : 4;
    desc.pParameters = p;
    auto serialize = d3d12_dyn::SerializeRootSignature();
    if (!serialize) {
        *err = "D3D12SerializeRootSignature not available";
        return {};
    }
    ComPtr<ID3DBlob> sig, blob_err;
    HRESULT hr = serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &blob_err);
    if (FAILED(hr)) {
        *err = d3d12c::hr_message("D3D12SerializeRootSignature", hr);
        return {};
    }
    ComPtr<ID3D12RootSignature> root;
    hr = device->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(),
                                     IID_PPV_ARGS(&root));
    if (FAILED(hr)) {
        *err = d3d12c::hr_message("CreateRootSignature", hr);
        return {};
    }
    return root;
}

// DXGI_ERROR_DEVICE_REMOVED says the device is gone, not why, and every later
// call fails the same way. GetDeviceRemovedReason is what tells a GPU hang
// (DEVICE_HUNG, e.g. a dispatch past the timeout) from a driver reset or a
// system removal, so it is logged once, at the first failure that sees it.
void log_device_removed_once(Gpu& g) {
    if (!g.device)
        return;
    const HRESULT reason = g.device->GetDeviceRemovedReason();
    if (reason == S_OK || g.removed_reason_logged.exchange(true))
        return;
    char msg[128];
    std::snprintf(msg, sizeof(msg),
                  "[xllama] d3d12: device removed, GetDeviceRemovedReason hr=0x%08lx\n",
                  static_cast<unsigned long>(reason));
    log_output(msg);
}

bool init_gpu(Gpu& g) {
    std::string& err = g.error;
    g.device = d3d12c::create_device(&err);
    if (!g.device)
        return false;
    g.luid = g.device->GetAdapterLuid();
    g.shader_model = d3d12c::query_shader_model(g.device.Get());
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch = {};
    const HRESULT arch_hr =
        g.device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch));
    if (FAILED(arch_hr)) {
        err = d3d12c::hr_message("CheckFeatureSupport(ARCHITECTURE1)", arch_hr);
        return false;
    }
    g.architecture = arch;
    if (!arch.CacheCoherentUMA) {
        // D3D12_Host relies on a CPU-cached GPU-visible heap (D1: cc_uma=1 on Series S).
        err = "adapter is not cache-coherent UMA";
        return false;
    }
    // Every kernel is cs_6_4 (dot4add_i8packed): decline before any PSO work.
    err = d3d12_shader_model_decline_reason(g.shader_model);
    if (!err.empty())
        return false;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    HRESULT hr = g.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue));
    g.direct_queue_create_hr = hr;
    if (FAILED(hr)) {
        err = d3d12c::hr_message("CreateCommandQueue", hr);
        return false;
    }
    hr = g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.alloc));
    if (SUCCEEDED(hr))
        hr = g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.alloc.Get(), nullptr,
                                         IID_PPV_ARGS(&g.cl));
    if (FAILED(hr)) {
        err = d3d12c::hr_message("CreateCommandList", hr);
        return false;
    }
    hr = g.cl->Close();
    if (FAILED(hr)) {
        err = d3d12c::hr_message("Close(initial command list)", hr);
        return false;
    }
    hr = g.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.submission_fence));
    if (FAILED(hr)) {
        err = d3d12c::hr_message("CreateFence(submissions)", hr);
        return false;
    }
    g.rope = d3d12_flag_enabled(read_local_text("d3d12-rope.txt"));
    g.root = make_root_sig(g.device.Get(), g.rope, &err);
    if (!g.root && g.rope) {
        // The opt-in must not take the backend down: fall back to the
        // four-parameter signature every other kernel was built against.
        log_output("[xllama] d3d12: ROPE unavailable: " + err + "\n");
        g.rope = false;
        err.clear();
        g.root = make_root_sig(g.device.Get(), false, &err);
    }
    if (!g.root)
        return false;
    const void* blobs[kPsoCount][2] = {{kGgmlD3d12MmvQ40T64Dxil, kGgmlD3d12MmvQ40T128Dxil},
                                       {kGgmlD3d12MmvQ4KT64Dxil, kGgmlD3d12MmvQ4KT128Dxil},
                                       {kGgmlD3d12MmvQ6KT64Dxil, kGgmlD3d12MmvQ6KT128Dxil},
                                       {kGgmlD3d12MmvQ5KT64Dxil, kGgmlD3d12MmvQ5KT128Dxil},
                                       {kGgmlD3d12MmvIq4XsT64Dxil, kGgmlD3d12MmvIq4XsT128Dxil},
                                       {kGgmlD3d12MmvIq3XxsT64Dxil, kGgmlD3d12MmvIq3XxsT128Dxil}};
    const size_t sizes[kPsoCount][2] = {
        {kGgmlD3d12MmvQ40T64DxilSize, kGgmlD3d12MmvQ40T128DxilSize},
        {kGgmlD3d12MmvQ4KT64DxilSize, kGgmlD3d12MmvQ4KT128DxilSize},
        {kGgmlD3d12MmvQ6KT64DxilSize, kGgmlD3d12MmvQ6KT128DxilSize},
        {kGgmlD3d12MmvQ5KT64DxilSize, kGgmlD3d12MmvQ5KT128DxilSize},
        {kGgmlD3d12MmvIq4XsT64DxilSize, kGgmlD3d12MmvIq4XsT128DxilSize},
        {kGgmlD3d12MmvIq3XxsT64DxilSize, kGgmlD3d12MmvIq3XxsT128DxilSize}};
    const char* pso_names[kPsoCount] = {"q4_0", "q4_k", "q6_k", "q5_k", "iq4_xs", "iq3_xxs"};
    g.optional_mmv = 0;
    for (int i = 0; i < kPsoCount; ++i) {
        bool both = true;
        for (int wd = 0; wd < 2; ++wd) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = blobs[i][wd];
            pd.CS.BytecodeLength = sizes[i][wd];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso[i][wd]));
            if (FAILED(hr)) {
                if (i < kPsoRequiredCount) {
                    err = d3d12c::hr_message("CreateComputePipelineState", hr);
                    return false;
                }
                log_output("[xllama] d3d12: optional " + std::string(pso_names[i]) +
                           (wd ? " t128" : " t64") + " pipeline unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr) +
                           " — type stays on CPU\n");
                both = false;
                break;
            }
        }
        if (i >= kPsoRequiredCount) {
            if (both) {
                g.optional_mmv |= 1u << (i - kPsoRequiredCount);
            } else {
                g.pso[i][0].Reset();
                g.pso[i][1].Reset();
            }
        }
    }
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12GetRowsQ6KDxil;
        pd.CS.BytecodeLength = kGgmlD3d12GetRowsQ6KDxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_get_rows));
        if (FAILED(hr)) {
            err = d3d12c::hr_message("CreateComputePipelineState", hr);
            return false;
        }
    }
    g.prefill_columns = d3d12_prefill_columns(read_local_text("d3d12-prefill-columns.txt"));
    if (g.prefill_columns == 4) {
        const void* c4_blobs[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40C4T64Dxil, kGgmlD3d12MmvQ40C4T128Dxil},
            {kGgmlD3d12MmvQ4KC4T64Dxil, kGgmlD3d12MmvQ4KC4T128Dxil},
            {kGgmlD3d12MmvQ6KC4T64Dxil, kGgmlD3d12MmvQ6KC4T128Dxil}};
        const size_t c4_sizes[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40C4T64DxilSize, kGgmlD3d12MmvQ40C4T128DxilSize},
            {kGgmlD3d12MmvQ4KC4T64DxilSize, kGgmlD3d12MmvQ4KC4T128DxilSize},
            {kGgmlD3d12MmvQ6KC4T64DxilSize, kGgmlD3d12MmvQ6KC4T128DxilSize}};
        for (int i = 0; i < kPsoRequiredCount && g.prefill_columns == 4; ++i) {
            for (int wd = 0; wd < 2; ++wd) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
                pd.pRootSignature = g.root.Get();
                pd.CS.pShaderBytecode = c4_blobs[i][wd];
                pd.CS.BytecodeLength = c4_sizes[i][wd];
                hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_c4[i][wd]));
                if (FAILED(hr)) {
                    // The experiment must not take the backend down: keep the
                    // single-column kernels for every column count.
                    log_output("[xllama] d3d12: four-column prefill unavailable: " +
                               d3d12c::hr_message("CreateComputePipelineState(c4)", hr) + "\n");
                    g.prefill_columns = 1;
                    break;
                }
            }
        }
        if (g.prefill_columns != 4)
            for (auto& row : g.pso_c4)
                for (auto& p : row)
                    p.Reset();
    }
    log_output("[xllama] d3d12: prefill_columns=" + std::to_string(g.prefill_columns) + "\n");
    g.bias_add = d3d12_flag_enabled(read_local_text("d3d12-bias-add.txt"));
    if (g.bias_add) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12AddBiasF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12AddBiasF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_add_bias));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: bias ADD unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.bias_add = false;
        }
    }
    log_output(std::string("[xllama] d3d12: bias_add=") + (g.bias_add ? "1" : "0") + "\n");
    if (g.rope) { // knob read before the root signature, which it shapes
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12RopeF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12RopeF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_rope));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: ROPE unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.rope = false;
        }
    }
    log_output(std::string("[xllama] d3d12: rope=") + (g.rope ? "1" : "0") + "\n");
    if (SUCCEEDED(g.queue->GetTimestampFrequency(&g.ts_freq)) && g.ts_freq > 0) {
        D3D12_QUERY_HEAP_DESC qhd = {};
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhd.Count = 2;
        g.device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&g.ts));
        g.ts_rb = d3d12c::create_buffer(g.device.Get(), 256, D3D12_HEAP_TYPE_READBACK,
                                        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
                                        "ts_rb", &err);
        if (!g.ts || !g.ts_rb) {
            g.ts.Reset();
            g.ts_rb.Reset();
            err.clear();
        }
    }
    g.dispatch_timing = d3d12_flag_enabled(read_local_text("d3d12-dispatch-timing.txt"));
    log_output(std::string("[xllama] d3d12: dispatch_timing=") + (g.dispatch_timing ? "1" : "0") +
               "\n");
    g.staging = d3d12c::create_buffer(g.device.Get(), kStagingBytes, D3D12_HEAP_TYPE_UPLOAD,
                                      D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
                                      "staging", &err);
    g.readback = d3d12c::create_buffer(g.device.Get(), kStagingBytes, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
                                       "readback", &err);
    if (!g.staging || !g.readback) {
        log_device_removed_once(g);
        return false;
    }
    void* p = nullptr;
    if (FAILED(g.staging->Map(0, nullptr, &p)))
        return false;
    g.staging_ptr = static_cast<std::uint8_t*>(p);
    if (FAILED(g.readback->Map(0, nullptr, &p)))
        return false;
    g.readback_ptr = static_cast<std::uint8_t*>(p);
    return true;
}

Gpu& gpu() {
    // Ordinary shutdown releases the backend. A process with an unresolved
    // transfer must leave the queue, command objects and buffers to OS teardown.
    struct Owner {
        alignas(Gpu) unsigned char storage[sizeof(Gpu)];
        Gpu* state = new (storage) Gpu;
        ~Owner() {
            if (!state->submitted)
                state->~Gpu();
        }
    };
    static Owner owner;
    Gpu& g = *owner.state;
    static std::once_flag once;
    std::call_once(once, [&g] { g.ok = init_gpu(g); });
    return g;
}

std::atomic<bool> unresolved_submission{false};

// During recording an allocation can be bound by several tensors or views.
void retain_resource(Gpu& g, ID3D12Resource* resource, const std::uint8_t* host = nullptr,
                     std::size_t bytes = 0) {
    for (const auto& retained : g.bound_resources)
        if (retained.resource.Get() == resource)
            return;
    auto& entry = g.bound_resources.emplace_back();
    entry.resource = resource;
    entry.host = host;
    entry.bytes = bytes;
}

void retire_submission(Gpu& g) {
    g.bound_resources.clear();
    g.submitted = false;
}

// Called with g.mu held. An unaccepted marker never proves completion.
enum class SubmissionCompletion { complete, removed, pending, rejected };

SubmissionCompletion poll_submission(Gpu& g) {
    if (!g.marker_accepted) {
        if (FAILED(g.queue->Signal(g.submission_fence.Get(), g.submission_target))) {
            if (SUCCEEDED(g.device->GetDeviceRemovedReason()))
                return SubmissionCompletion::rejected;
            log_device_removed_once(g);
            retire_submission(g);
            return SubmissionCompletion::removed;
        }
        g.marker_accepted = true;
    }
    const auto done = g.submission_fence->GetCompletedValue();
    if (done < g.submission_target)
        return SubmissionCompletion::pending;
    if (done == UINT64_MAX)
        log_device_removed_once(g);
    retire_submission(g);
    return done == UINT64_MAX ? SubmissionCompletion::removed : SubmissionCompletion::complete;
}

constexpr auto kSubmissionWaitLimit = std::chrono::seconds(5);

SubmissionCompletion wait_submission(Gpu& g, bool spin) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    const auto deadline = start + kSubmissionWaitLimit;
    for (;;) {
        const auto result = poll_submission(g);
        if (result != SubmissionCompletion::pending)
            return result;
        const auto now = clock::now();
        if (now >= deadline)
            return SubmissionCompletion::pending;
        if (spin || now - start < std::chrono::microseconds(200))
            YieldProcessor();
        else
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// Record into the shared list and run it to completion. Caller holds g.mu.
// `stats` (graph submissions only) receives the record and execute+wait times.
template <typename F>
bool run_now(Gpu& g, F&& record, D3d12PhaseStats* stats = nullptr,
             ID3D12Resource* weight = nullptr) {
    using clock = std::chrono::steady_clock;
    if (g.disabled)
        return false;
    if (g.submission_target == UINT64_MAX - 1) {
        g.disabled = true;
        return false; // UINT64_MAX is the device-removal sentinel.
    }
    const auto t0 = clock::now();
    if (FAILED(g.alloc->Reset()) || FAILED(g.cl->Reset(g.alloc.Get(), nullptr))) {
        log_output("[xllama] d3d12: command reset failed before submission; backend disabled\n");
        g.disabled = true;
        return false;
    }
    bool recorded = false;
    try {
        if (weight)
            retain_resource(g, weight);
        recorded = record(g.cl.Get());
    } catch (const std::bad_alloc&) {
        log_output("[xllama] d3d12: insufficient memory to retain submission resources\n");
    }
    if (FAILED(g.cl->Close())) {
        log_output("[xllama] d3d12: command close failed before submission; backend disabled\n");
        g.disabled = true;
        recorded = false;
    }
    if (!recorded) {
        g.bound_resources.clear();
        return false;
    }
    ++g.submission_target;
    g.marker_accepted = false;
    g.submitted = true;
    const auto t1 = clock::now();
    ID3D12CommandList* lists[] = {g.cl.Get()};
    g.queue->ExecuteCommandLists(1, lists);
    // Graphs keep their low-latency spin policy, now subject to the same
    // deadline as weight copies. Completion retires all the recorded bindings.
    const auto result = wait_submission(g, /*spin=*/weight == nullptr);
    const bool ok = result == SubmissionCompletion::complete;
    if (!ok) {
        log_device_removed_once(g);
        g.disabled = true;
        unresolved_submission = g.submitted;
        if (g.submitted) {
            UINT64 bytes = 0;
            for (const auto& entry : g.bound_resources)
                bytes += entry.resource->GetDesc().Width;
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] d3d12: submission unresolved; retained tensor buffers=%zu "
                          "bytes=%llu plus queue, pipelines and scratch\n",
                          g.bound_resources.size(), static_cast<unsigned long long>(bytes));
            log_output(msg);
        } else {
            log_device_removed_once(g);
            log_output("[xllama] d3d12: device removed during submission\n");
        }
    }
    if (stats) {
        stats->record_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->exec_wait_ms += std::chrono::duration<double, std::milli>(clock::now() - t1).count();
        ++stats->submissions;
    }
    return ok;
}

// --- Buffers ---

struct BufCtx {
    ComPtr<ID3D12Resource> res;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    std::uint8_t* host = nullptr; // mapped pointer (D3D12_Host only)
    bool is_host = false;
};

void* buf_base(ggml_backend_buffer_t b) {
    auto* c = static_cast<BufCtx*>(b->context);
    return c->is_host ? static_cast<void*>(c->host)
                      : reinterpret_cast<void*>(static_cast<std::uintptr_t>(c->va));
}

void buf_free(ggml_backend_buffer_t b) {
    delete static_cast<BufCtx*>(b->context);
}

std::size_t tensor_offset(const ggml_tensor* t) {
    return static_cast<std::size_t>(static_cast<const std::uint8_t*>(t->data) -
                                    static_cast<const std::uint8_t*>(buf_base(t->buffer)));
}

D3D12_GPU_VIRTUAL_ADDRESS bind_tensor(Gpu& g, const ggml_tensor* t) {
    auto* buffer = static_cast<BufCtx*>(t->buffer->context);
    retain_resource(g, buffer->res.Get(), buffer->host, t->buffer->size);
    return buffer->va + tensor_offset(t);
}

// Only a reported, unresolved submission takes the slow path. An exposed CPU
// pointer can also reach these callbacks as an untyped source or destination.
bool pending_host_access(const void* first, std::size_t size, const void* second = nullptr) {
    if (!unresolved_submission || size == 0)
        return false;
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    for (const auto& retained : g.bound_resources) {
        if (!retained.host)
            continue;
        const auto base = reinterpret_cast<std::uintptr_t>(retained.host);
        const auto overlaps = [&](const void* data) {
            if (!data)
                return false;
            const auto ptr = reinterpret_cast<std::uintptr_t>(data);
            return ptr >= base ? ptr - base < retained.bytes : base - ptr < size;
        };
        if (overlaps(first) || overlaps(second)) {
            ++ggml_transfer_failures;
            return true;
        }
    }
    return false;
}

void host_memset(ggml_backend_buffer_t, ggml_tensor* t, uint8_t v, size_t off, size_t size) {
    auto* dst = static_cast<std::uint8_t*>(t->data) + off;
    if (!pending_host_access(dst, size))
        std::memset(dst, v, size);
}
void host_set(ggml_backend_buffer_t, ggml_tensor* t, const void* data, size_t off, size_t size) {
    auto* dst = static_cast<std::uint8_t*>(t->data) + off;
    if (!pending_host_access(dst, size, data))
        std::memcpy(dst, data, size);
}
void host_get(ggml_backend_buffer_t, const ggml_tensor* t, void* data, size_t off, size_t size) {
    const auto* src = static_cast<const std::uint8_t*>(t->data) + off;
    if (!pending_host_access(src, size, data))
        std::memcpy(data, src, size);
}
bool host_cpy(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {
    if (!ggml_backend_buffer_is_host(src->buffer))
        return false;
    const auto size = ggml_nbytes(src);
    if (pending_host_access(src->data, size, dst->data))
        return false;
    std::memcpy(dst->data, src->data, size);
    return true;
}
void host_clear(ggml_backend_buffer_t b, uint8_t v) {
    auto* dst = static_cast<BufCtx*>(b->context)->host;
    if (!pending_host_access(dst, b->size))
        std::memset(dst, v, b->size);
}

const ggml_backend_buffer_i kHostBufIface = {
    /* .free_buffer   = */ buf_free,
    /* .get_base      = */ buf_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ host_memset,
    /* .set_tensor    = */ host_set,
    /* .get_tensor    = */ host_get,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ host_cpy,
    /* .clear         = */ host_clear,
    /* .reset         = */ nullptr,
};

// D3D12_Weights: DEFAULT heap, filled through the staging ring. The buffer
// stays in COMMON; buffers promote implicitly to COPY_DEST / shader read and
// decay back at the end of each submission.
void weights_write(ggml_backend_buffer_t b, std::size_t dst_off, const void* data, std::size_t size,
                   int fill) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    if (g.disabled) {
        ++ggml_transfer_failures;
        return;
    }
    auto* c = static_cast<BufCtx*>(b->context);
    for (std::size_t done = 0; done < size;) {
        const std::size_t chunk = std::min<std::size_t>(size - done, kStagingBytes);
        if (data)
            std::memcpy(g.staging_ptr, static_cast<const std::uint8_t*>(data) + done, chunk);
        else
            std::memset(g.staging_ptr, fill, chunk);
        const bool copied = run_now(
            g,
            [&](ID3D12GraphicsCommandList* cl) {
                cl->CopyBufferRegion(c->res.Get(), dst_off + done, g.staging.Get(), 0, chunk);
                return true;
            },
            nullptr, c->res.Get());
        if (!copied) {
            ++ggml_transfer_failures;
            return;
        }
        done += chunk;
    }
}
void weights_memset(ggml_backend_buffer_t b, ggml_tensor* t, uint8_t v, size_t off, size_t size) {
    weights_write(b, tensor_offset(t) + off, nullptr, size, v);
}
void weights_set(ggml_backend_buffer_t b, ggml_tensor* t, const void* data, size_t off,
                 size_t size) {
    weights_write(b, tensor_offset(t) + off, data, size, 0);
}
void weights_get(ggml_backend_buffer_t b, const ggml_tensor* t, void* data, size_t off,
                 size_t size) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    auto* c = static_cast<BufCtx*>(b->context);
    const std::size_t src_off = tensor_offset(t) + off;
    for (std::size_t done = 0; done < size;) {
        const std::size_t chunk = std::min<std::size_t>(size - done, kStagingBytes);
        const bool copied = run_now(
            g,
            [&](ID3D12GraphicsCommandList* cl) {
                cl->CopyBufferRegion(g.readback.Get(), 0, c->res.Get(), src_off + done, chunk);
                return true;
            },
            nullptr, c->res.Get());
        if (!copied) {
            ++ggml_transfer_failures;
            return;
        }
        std::memcpy(static_cast<std::uint8_t*>(data) + done, g.readback_ptr, chunk);
        done += chunk;
    }
}
void weights_clear(ggml_backend_buffer_t b, uint8_t v) {
    weights_write(b, 0, nullptr, b->size, v);
}

const ggml_backend_buffer_i kWeightsBufIface = {
    /* .free_buffer   = */ buf_free,
    /* .get_base      = */ buf_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ weights_memset,
    /* .set_tensor    = */ weights_set,
    /* .get_tensor    = */ weights_get,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ weights_clear,
    /* .reset         = */ nullptr,
};

// --- Buffer types ---

ggml_backend_dev_t device_ptr();

const char* host_buft_name(ggml_backend_buffer_type_t) {
    return "D3D12_Host";
}
const char* weights_buft_name(ggml_backend_buffer_type_t) {
    return "D3D12_Weights";
}
size_t buft_alignment(ggml_backend_buffer_type_t) {
    return 256;
}
bool buft_is_host_true(ggml_backend_buffer_type_t) {
    return true;
}
// The Q4_0/Q6_K kernels read whole aligned dwords, up to 2 bytes past a
// tensor's last block; root descriptors have no bounds check, so pad.
size_t weights_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor* t) {
    return ggml_nbytes(t) + 16;
}

ggml_backend_buffer_t alloc_buf(ggml_backend_buffer_type_t buft, size_t size, bool host) {
    Gpu& g = gpu();
    if (!g.ok || g.disabled)
        return nullptr;
    size = std::max<size_t>(size, 256);
    auto* c = new BufCtx;
    c->is_host = host;
    std::string err;
    if (host) {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_CUSTOM;
        hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        c->res = d3d12c::create_buffer_props(
            g.device.Get(), size, hp, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "D3D12_Host", &err);
        void* p = nullptr;
        if (c->res && SUCCEEDED(c->res->Map(0, nullptr, &p)))
            c->host = static_cast<std::uint8_t*>(p);
    } else {
        c->res = d3d12c::create_buffer(g.device.Get(), size, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON,
                                       "D3D12_Weights", &err);
    }
    if (!c->res || (host && !c->host)) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "[xllama] d3d12: allocation of %zu bytes failed: %s\n",
                      size, err.c_str());
        log_output(msg);
        log_device_removed_once(g);
        delete c;
        return nullptr;
    }
    c->va = c->res->GetGPUVirtualAddress();
    if (size >= (1u << 20)) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "[xllama] d3d12: %s buffer %.1f MiB\n",
                      host ? "D3D12_Host" : "D3D12_Weights", static_cast<double>(size) / 1048576.0);
        log_output(msg);
    }
    return ggml_backend_buffer_init(buft, host ? kHostBufIface : kWeightsBufIface, c, size);
}

ggml_backend_buffer_t host_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return alloc_buf(buft, size, true);
}
ggml_backend_buffer_t weights_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return alloc_buf(buft, size, false);
}

ggml_backend_buffer_type kHostBuft = {
    /* .iface = */
    {
        /* .get_name         = */ host_buft_name,
        /* .alloc_buffer     = */ host_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ buft_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ nullptr,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ buft_is_host_true,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};
ggml_backend_buffer_type kWeightsBuft = {
    /* .iface = */
    {
        /* .get_name         = */ weights_buft_name,
        /* .alloc_buffer     = */ weights_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ buft_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ weights_alloc_size,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ nullptr,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

bool is_ours(ggml_backend_buffer_type_t buft) {
    return buft == &kHostBuft || buft == &kWeightsBuft;
}

// --- Backend ---

const char* backend_name(ggml_backend_t) {
    return "D3D12";
}
void backend_free(ggml_backend_t b) {
    Gpu& g = gpu();
    {
        std::lock_guard<std::mutex> lock(g.mu);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12: %llu graph_compute calls, %llu dispatches, %.1f ms wall "
                      "(%.1f ms GPU), %llu c4 dispatches\n",
                      static_cast<unsigned long long>(g.n_calls),
                      static_cast<unsigned long long>(g.n_dispatches), g.wall_ms, g.gpu_ms,
                      static_cast<unsigned long long>(g.n_c4_dispatches));
        log_output(msg);
        g.n_calls = g.n_dispatches = g.n_c4_dispatches = 0;
        g.wall_ms = g.gpu_ms = 0.0;
    }
    delete b;
}

// Grow the q8 activation scratch. Caller holds g.mu and has nothing in flight.
bool ensure_xq(Gpu& g, std::size_t bytes) {
    if (bytes <= g.xq_bytes)
        return true;
    const std::size_t want = std::max<std::size_t>(bytes, std::size_t(1) << 20);
    g.xq.Reset();
    g.xq_ptr = nullptr;
    g.xq_bytes = 0;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_CUSTOM;
    hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    std::string err;
    g.xq = d3d12c::create_buffer_props(g.device.Get(), want, hp,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "D3D12_Xq", &err);
    void* p = nullptr;
    if (!g.xq || FAILED(g.xq->Map(0, nullptr, &p))) {
        log_output("[xllama] d3d12: q8 activation scratch allocation failed: " + err + "\n");
        log_device_removed_once(g);
        g.xq.Reset();
        return false;
    }
    g.xq_ptr = static_cast<std::uint8_t*>(p);
    g.xq_bytes = want;
    return true;
}

// One dispatch: a MUL_MAT (u1 = its quantized input) or a GET_ROWS (u1 = its
// row ids), both staged in g.xq, or a bias ADD (u1 = its f32 input, read in
// place from D3D12_Host, or staged in g.xq when it lives elsewhere).
struct Op {
    const ggml_tensor* node;
    std::size_t xq_off;      // staged input in g.xq
    std::uint32_t xq_row;    // bytes per quantized column (MUL_MAT)
    bool staged = true;      // ADD/ROPE: false = u1 is src[0] itself
    std::size_t tab_off = 0; // ROPE: cos/sin table in g.xq
    int n_dims = 0;          // ROPE
    int mode = 0;            // ROPE
};

// Room for `count` per-dispatch timestamps. Caller holds g.mu, nothing in flight.
bool ensure_dts(Gpu& g, UINT count) {
    if (count <= g.dts_cap)
        return true;
    const UINT want = std::max<UINT>(count, 256);
    g.dts.Reset();
    g.dts_rb.Reset();
    g.dts_cap = 0;
    D3D12_QUERY_HEAP_DESC qhd = {};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = want;
    std::string err;
    if (FAILED(g.device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&g.dts))))
        return false;
    g.dts_rb =
        d3d12c::create_buffer(g.device.Get(), ((std::size_t(want) * 8) + 255) & ~std::size_t(255),
                              D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_COPY_DEST, "dts_rb", &err);
    if (!g.dts_rb) {
        g.dts.Reset();
        return false;
    }
    g.dts_cap = want;
    return true;
}

// The weight a dispatch reads: src[0] for MUL_MAT / GET_ROWS, the bias for ADD.
const ggml_tensor* dispatch_weight(const ggml_tensor* node) {
    return node->op == GGML_OP_ADD ? node->src[1] : node->src[0];
}

// Root descriptors hold GPU addresses. Retain each tensor's underlying COM
// allocation at the point it is bound, including direct mapped inputs and views.
// The singleton already owns the scratch used for staged inputs and ROPE tables.
void bind_dispatch(Gpu& g, ID3D12GraphicsCommandList* cl, const Op& op,
                   D3D12_GPU_VIRTUAL_ADDRESS xq) {
    const ggml_tensor* node = op.node;
    if (node->op != GGML_OP_ROPE)
        cl->SetComputeRootShaderResourceView(1, bind_tensor(g, dispatch_weight(node)));
    cl->SetComputeRootUnorderedAccessView(2, bind_tensor(g, node));
    cl->SetComputeRootUnorderedAccessView(3, op.staged ? xq + op.xq_off
                                                       : bind_tensor(g, node->src[0]));
    if (node->op == GGML_OP_ROPE)
        cl->SetComputeRootUnorderedAccessView(4, xq + op.tab_off);
}

const char* dispatch_op_name(const ggml_tensor* node) {
    switch (node->op) {
    case GGML_OP_GET_ROWS:
        return "get_rows";
    case GGML_OP_ADD:
        return "add";
    case GGML_OP_ROPE:
        return "rope";
    default:
        return "mul_mat";
    }
}

// Columns of a dispatch for the profile: tokens. A ROPE node is [head_dim,
// heads, tokens], so its ne[1] is the head count.
std::int64_t dispatch_columns(const ggml_tensor* node) {
    return node->op == GGML_OP_ROPE ? node->ne[2] : node->ne[1];
}

// What a dispatch is, for the per-dispatch profile.
D3d12DispatchKind dispatch_kind(const ggml_tensor* node) {
    const ggml_tensor* w = dispatch_weight(node);
    D3d12DispatchKind k;
    k.type = ggml_type_name(w->type);
    k.cols = d3d12_cols_class(dispatch_columns(node));
    if (node->op == GGML_OP_ADD) {
        k.op = "add";
        k.threads = kD3d12AddThreads;
    } else if (node->op == GGML_OP_ROPE) {
        k.op = "rope";
        k.threads = kD3d12RopeThreads;
    } else if (node->op == GGML_OP_GET_ROWS) {
        k.op = "get_rows";
    } else {
        k.op = "mul_mat";
        k.threads = d3d12_mm_threads(w->ne[0]);
        k.columns_per_group =
            d3d12_mm_columns_per_group(w->type, node->ne[1], gpu().prefill_columns);
    }
    return k;
}

D3d12LayerKey dispatch_layer_key(const ggml_tensor* node) {
    D3d12LayerKey k;
    k.op = dispatch_op_name(node);
    const ggml_tensor* w = dispatch_weight(node);
    const char* weight = w ? w->name : "";
    k.layer = d3d12_layer_from_names(weight, node->name);
    return k;
}

// Record and run one submission. Caller holds g.mu.
bool submit_ops(Gpu& g, const std::vector<Op>& ops) {
    const bool ts = g.ts && g.ts_rb;
    const bool dt = ts && g.dispatch_timing && ensure_dts(g, static_cast<UINT>(ops.size() + 1));
    // A UAV barrier before each timestamp waits for the dispatch to finish, so
    // the interval between two timestamps belongs to one dispatch.
    D3D12_RESOURCE_BARRIER uav = {};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = nullptr;
    const double exec_before = g.phase.exec_wait_ms;
    // Charged with n_dispatches, only once the list has run.
    std::uint64_t c4_dispatches = 0;
    const bool ran = run_now(
        g,
        [&](ID3D12GraphicsCommandList* cl) {
            cl->SetComputeRootSignature(g.root.Get());
            if (ts)
                cl->EndQuery(g.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            if (dt)
                cl->EndQuery(g.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            const D3D12_GPU_VIRTUAL_ADDRESS xq_va = g.xq ? g.xq->GetGPUVirtualAddress() : 0;
            UINT stamp = 0;
            const auto after_dispatch = [&]() {
                if (!dt)
                    return;
                cl->ResourceBarrier(1, &uav);
                cl->EndQuery(g.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ++stamp);
            };
            // Matmuls and GET_ROWS in one submission are independent. A bias
            // ADD reads its projection's output and may hand its input's memory
            // to a later dispatch (gallocr reuse), so it is fenced by a UAV
            // barrier on both sides (dt already puts one after each dispatch).
            bool prev = false, prev_add = false;
            for (const Op& op : ops) {
                const ggml_tensor* node = op.node;
                const ggml_tensor* w = node->src[0];
                const bool is_rope = node->op == GGML_OP_ROPE;
                const bool is_add = node->op == GGML_OP_ADD;
                const bool fenced = is_add || is_rope;
                if (prev && !dt && (fenced || prev_add))
                    cl->ResourceBarrier(1, &uav);
                prev = true;
                prev_add = fenced;
                bind_dispatch(g, cl, op, xq_va);
                if (is_rope) {
                    const ggml_tensor* x = node->src[0];
                    const std::uint32_t nd = static_cast<std::uint32_t>(op.n_dims);
                    const std::uint32_t xr = op.staged ? static_cast<std::uint32_t>(x->ne[0])
                                                       : static_cast<std::uint32_t>(x->nb[1] / 4);
                    const std::uint32_t xt = op.staged ? xr * static_cast<std::uint32_t>(x->ne[1])
                                                       : static_cast<std::uint32_t>(x->nb[2] / 4);
                    const std::uint32_t c[8] = {static_cast<std::uint32_t>(node->ne[0]),
                                                nd,
                                                static_cast<std::uint32_t>(op.mode),
                                                xr,
                                                xt,
                                                static_cast<std::uint32_t>(node->nb[1] / 4),
                                                static_cast<std::uint32_t>(node->nb[2] / 4),
                                                0};
                    cl->SetPipelineState(g.pso_rope.Get());
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                    const std::int64_t span = d3d12_rope_span(nd, node->ne[0]);
                    cl->Dispatch(
                        static_cast<UINT>((span + kD3d12RopeThreads - 1) / kD3d12RopeThreads),
                        static_cast<UINT>(node->ne[1]), static_cast<UINT>(node->ne[2]));
                    after_dispatch();
                    continue;
                }
                if (is_add) {
                    const std::uint32_t c[8] = {
                        static_cast<std::uint32_t>(node->ne[0]),
                        static_cast<std::uint32_t>(op.staged ? node->ne[0]
                                                             : w->nb[1] / sizeof(float)),
                        static_cast<std::uint32_t>(node->nb[1] / sizeof(float)),
                        0,
                        0,
                        0,
                        0,
                        0};
                    cl->SetPipelineState(g.pso_add_bias.Get());
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                    cl->Dispatch(
                        static_cast<UINT>((node->ne[0] + kD3d12AddThreads - 1) / kD3d12AddThreads),
                        static_cast<UINT>(node->ne[1]), 1);
                    after_dispatch();
                    continue;
                }
                if (node->op == GGML_OP_GET_ROWS) {
                    const std::uint32_t c[8] = {
                        static_cast<std::uint32_t>(node->ne[1]),
                        static_cast<std::uint32_t>(w->ne[0]),
                        static_cast<std::uint32_t>(w->ne[0] / kD3d12Chunk),
                        static_cast<std::uint32_t>(w->nb[1]),
                        0,
                        static_cast<std::uint32_t>(node->nb[1] / sizeof(float)),
                        0,
                        0};
                    cl->SetPipelineState(g.pso_get_rows.Get());
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                    cl->Dispatch(static_cast<UINT>(w->ne[0] / kD3d12Chunk),
                                 static_cast<UINT>(node->ne[1]), 1);
                    after_dispatch();
                    continue;
                }
                const int cpg = d3d12_mm_columns_per_group(w->type, node->ne[1], g.prefill_columns);
                const D3d12Dispatch d = d3d12_mm_dispatch(node->ne[0], node->ne[1], cpg);
                // Slot 6 bounds the four-column kernel's last tile; the
                // single-column kernels leave it as padding.
                const std::uint32_t c[8] = {static_cast<std::uint32_t>(w->ne[1]),
                                            static_cast<std::uint32_t>(w->ne[0]),
                                            static_cast<std::uint32_t>(w->ne[0] / kD3d12Chunk),
                                            static_cast<std::uint32_t>(w->nb[1]),
                                            op.xq_row,
                                            static_cast<std::uint32_t>(node->nb[1] / sizeof(float)),
                                            cpg == 4 ? static_cast<std::uint32_t>(node->ne[1]) : 0u,
                                            0};
                const int wide = d3d12_mm_threads(w->ne[0]) == kD3d12MmvThreadsLong ? 1 : 0;
                const int pi = pso_for(w->type);
                ID3D12PipelineState* pso = nullptr;
                if (pi >= 0)
                    pso = cpg == 4 ? g.pso_c4[pi][wide].Get() : g.pso[pi][wide].Get();
                if (!pso)
                    return false;
                if (cpg == 4)
                    ++c4_dispatches;
                cl->SetPipelineState(pso);
                cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                cl->Dispatch(d.groups_x, d.groups_y, 1);
                after_dispatch();
            }
            if (dt)
                cl->ResolveQueryData(g.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                                     static_cast<UINT>(ops.size() + 1), g.dts_rb.Get(), 0);
            if (ts) {
                cl->EndQuery(g.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
                cl->ResolveQueryData(g.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, g.ts_rb.Get(),
                                     0);
            }
            return true;
        },
        &g.phase);
    if (!ran)
        return false;
    bool ts_ok = false;
    double submission_gpu_ms = 0.0;
    if (ts && g.ts_freq > 0) {
        void* p = nullptr;
        if (SUCCEEDED(g.ts_rb->Map(0, nullptr, &p))) {
            const auto* t = static_cast<const std::uint64_t*>(p);
            const double ms = t[1] > t[0] ? 1000.0 * static_cast<double>(t[1] - t[0]) /
                                                static_cast<double>(g.ts_freq)
                                          : 0.0;
            g.last_gpu_ms += ms;
            ts_ok = t[1] > t[0];
            if (ts_ok) {
                g.phase.gpu_ms += ms;
                submission_gpu_ms = ms;
            }
            g.ts_rb->Unmap(0, nullptr);
        }
    }
    ++(ts_ok ? g.phase.ts_valid : g.phase.ts_missing);
    // A valid submission can still contribute its wait when the per-dispatch
    // query heap/readback is unavailable. Compute the equal split once.
    const std::optional<double> wait_share =
        g.dispatch_timing && ts_ok && !ops.empty()
            ? std::optional<double>((g.phase.exec_wait_ms - exec_before - submission_gpu_ms) /
                                    static_cast<double>(ops.size()))
            : std::nullopt;
    const bool mapped = d3d12_read_dispatch_times(
        g.dispatch_timing, dt, ops.size(), g.ts_freq,
        [&]() -> const std::uint64_t* {
            void* p = nullptr;
            const D3D12_RANGE range = {0, (ops.size() + 1) * sizeof(std::uint64_t)};
            return SUCCEEDED(g.dts_rb->Map(0, &range, &p)) ? static_cast<const std::uint64_t*>(p)
                                                           : nullptr;
        },
        [&](std::size_t i, const std::optional<double>& ms) {
            const ggml_tensor* node = ops[i].node;
            g.phase.layer.add(dispatch_layer_key(node), ms, wait_share);
            if (!ms) {
                g.phase.dispatch.note_missing();
                return;
            }
            const ggml_tensor* w = dispatch_weight(node);
            const double bytes = node->op == GGML_OP_ADD || node->op == GGML_OP_ROPE
                                     ? static_cast<double>(ggml_nbytes(w))
                                 : node->op == GGML_OP_GET_ROWS
                                     ? static_cast<double>(w->nb[1]) * node->ne[1]
                                     : static_cast<double>(w->nb[1]) * w->ne[1];
            g.phase.dispatch.add(dispatch_kind(node), *ms, bytes, dispatch_columns(node));
        });
    if (mapped) {
        const D3D12_RANGE none = {0, 0};
        g.dts_rb->Unmap(0, &none);
    }
    g.n_dispatches += ops.size();
    g.n_c4_dispatches += c4_dispatches;
    g.phase.dispatches += ops.size();
    return true;
}

ggml_status backend_graph_compute(ggml_backend_t, ggml_cgraph* cgraph) {
    Gpu& g = gpu();
    if (g.disabled)
        return GGML_STATUS_FAILED;
    std::vector<const ggml_tensor*> mm;
    for (int i = 0; i < ggml_graph_n_nodes(cgraph); ++i) {
        const ggml_tensor* node = ggml_graph_node(cgraph, i);
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)
            continue;
        switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_GET_ROWS:
        case GGML_OP_ADD:
        case GGML_OP_ROPE:
            mm.push_back(node);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            break;
        default:
            GGML_ABORT("d3d12: unsupported op %s", ggml_op_desc(node));
        }
    }
    if (mm.empty())
        return GGML_STATUS_SUCCESS;

    std::lock_guard<std::mutex> lock(g.mu);
    if (g.disabled)
        return GGML_STATUS_FAILED;
    const auto t0 = std::chrono::steady_clock::now();
    g.last_gpu_ms = 0.0;
    // Activations are quantized on the CPU before the GPU reads them, so a
    // matmul whose input another matmul of the same batch produces (a LoRA
    // chain) waits for that batch. Matmuls sharing an input (q/k/v, gate/up)
    // share one quantized copy.
    std::vector<Op> ops;
    D3d12QuantCache done;
    struct RopeTable { // a cos/sin table staged in this submission
        const void* pos;
        std::int64_t n;
        D3d12RopeParams p;
        std::size_t off;
    };
    std::vector<RopeTable> tables;
    std::size_t used = 0;
    auto flush = [&]() -> bool {
        if (ops.empty())
            return true;
        const bool ok = submit_ops(g, ops);
        ops.clear();
        done.clear();
        tables.clear();
        used = 0;
        return ok;
    };
    for (const ggml_tensor* node : mm) {
        if (node->op == GGML_OP_ROPE) {
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* pos = node->src[1];
            GGML_ASSERT(a->buffer && node->buffer && is_ours(node->buffer->buft));
            GGML_ASSERT(pos->buffer && ggml_backend_buffer_is_host(pos->buffer));
            if (ggml_nelements(node) == 0)
                continue;
            const std::int32_t* op_params = node->op_params;
            D3d12RopeParams rp;
            rp.n_dims = op_params[1];
            std::memcpy(&rp.freq_base, op_params + 5, sizeof(float));
            std::memcpy(&rp.freq_scale, op_params + 6, sizeof(float));
            std::memcpy(&rp.attn_factor, op_params + 8, sizeof(float));
            const std::int64_t nt = node->ne[2];
            const std::size_t tab_bytes = static_cast<std::size_t>(nt) * rp.n_dims * sizeof(float);
            const bool direct = a->buffer->buft == &kHostBuft;
            std::size_t xbytes = 0;
            if (!direct) {
                GGML_ASSERT(ggml_backend_buffer_is_host(a->buffer));
                xbytes = static_cast<std::size_t>(ggml_nbytes(a));
            }
            // Same positions and rope parameters share one table (q and k of a
            // layer) within this graph evaluation; the next layer's starts anew.
            const auto find_table = [&]() -> const RopeTable* {
                for (const RopeTable& t : tables)
                    if (t.pos == pos->data && t.n == nt && t.p.n_dims == rp.n_dims &&
                        t.p.freq_base == rp.freq_base && t.p.freq_scale == rp.freq_scale &&
                        t.p.attn_factor == rp.attn_factor)
                        return &t;
                return nullptr;
            };
            const auto need_bytes = [&](bool has_table) {
                return ((xbytes + 255) & ~std::size_t(255)) +
                       (has_table ? 0 : ((tab_bytes + 255) & ~std::size_t(255)));
            };
            const RopeTable* tab = find_table();
            if (used + need_bytes(tab != nullptr) > g.xq_bytes) {
                if (!flush())
                    return GGML_STATUS_FAILED;
                tab = nullptr; // flush() dropped the staged tables
            }
            Op o{node, 0, 0, true};
            o.n_dims = rp.n_dims;
            o.mode = op_params[2];
            if (!ensure_xq(g, used + need_bytes(tab != nullptr)))
                return GGML_STATUS_FAILED;
            if (!direct) {
                // Another host buffer: a dense copy (contiguous, so one memcpy).
                std::memcpy(g.xq_ptr + used, a->data, xbytes);
                o.xq_off = used;
                used += (xbytes + 255) & ~std::size_t(255);
            } else {
                o.staged = false;
            }
            if (!tab) {
                const auto* ids = static_cast<const std::int32_t*>(pos->data);
                auto* t = reinterpret_cast<float*>(g.xq_ptr + used);
                for (std::int64_t i = 0; i < nt; ++i)
                    d3d12_rope_cache(rp, ids[i], t + i * rp.n_dims);
                tables.push_back({pos->data, nt, rp, used});
                tab = &tables.back();
                used += (tab_bytes + 255) & ~std::size_t(255);
            }
            o.tab_off = tab->off;
            ops.push_back(o);
            done.note_write(node);
            continue;
        }
        if (node->op == GGML_OP_ADD) {
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* b = node->src[1];
            GGML_ASSERT(b->buffer && b->buffer->buft == &kWeightsBuft);
            GGML_ASSERT(a->buffer && node->buffer && node->buffer->buft == &kHostBuft);
            if (ggml_nelements(node) == 0)
                continue;
            if (a->buffer->buft == &kHostBuft) {
                ops.push_back({node, 0, 0, false});
            } else {
                // Another host buffer: stage a dense copy. Not produced by this
                // batch (its outputs are all ours), so it is already computed.
                GGML_ASSERT(ggml_backend_buffer_is_host(a->buffer));
                const std::size_t row = static_cast<std::size_t>(a->ne[0]) * sizeof(float);
                const std::size_t bytes = row * static_cast<std::size_t>(a->ne[1]);
                if (used + bytes > g.xq_bytes && !flush())
                    return GGML_STATUS_FAILED;
                if (!ensure_xq(g, used + bytes))
                    return GGML_STATUS_FAILED;
                for (std::int64_t c = 0; c < a->ne[1]; ++c)
                    std::memcpy(g.xq_ptr + used + c * row,
                                static_cast<const std::uint8_t*>(a->data) + c * a->nb[1], row);
                ops.push_back({node, used, 0, true});
                used += (bytes + 255) & ~std::size_t(255);
            }
            done.note_write(node);
            continue;
        }
        const ggml_tensor* w = node->src[0];
        const ggml_tensor* x = node->src[1];
        GGML_ASSERT(w->buffer && w->buffer->buft == &kWeightsBuft);
        GGML_ASSERT(x->buffer && ggml_backend_buffer_is_host(x->buffer));
        GGML_ASSERT(node->buffer && is_ours(node->buffer->buft));
        if (ggml_nelements(node) == 0)
            continue; // a ubatch without output rows: nothing to compute
        if (node->op == GGML_OP_GET_ROWS) {
            // Row ids are tiny: stage them next to the quantized activations.
            const std::size_t bytes = static_cast<std::size_t>(x->ne[0]) * sizeof(std::int32_t);
            if (used + bytes > g.xq_bytes && !flush())
                return GGML_STATUS_FAILED;
            if (!ensure_xq(g, used + bytes))
                return GGML_STATUS_FAILED;
            std::memcpy(g.xq_ptr + used, x->data, bytes);
            // The kernel does not bound-check rows; ggml-cpu asserts the same.
            const auto* ids = reinterpret_cast<const std::int32_t*>(g.xq_ptr + used);
            for (std::int64_t i = 0; i < x->ne[0]; ++i)
                GGML_ASSERT(ids[i] >= 0 && ids[i] < w->ne[1]);
            ops.push_back({node, used, 0, true});
            done.note_write(node);
            used += (bytes + 255) & ~std::size_t(255);
            continue;
        }
        // The CPU must see every earlier GPU write to the activation before it
        // can reuse or regenerate the q8 copy. flush waits and drops all staged copies.
        if (done.needs_flush(x) && !flush())
            return GGML_STATUS_FAILED;
        const ggml_type at = d3d12_activation_type(w->type);
        const int k = static_cast<int>(x->ne[0]);
        const int ncols = static_cast<int>(x->ne[1]);
        const std::uint32_t row = static_cast<std::uint32_t>(ggml_row_size(at, k));
        const D3d12QuantKey qk{d3d12_tensor_owner(x), x->data, x->nb[1], at, row};
        std::optional<D3d12QuantHit> q = done.find(qk, ncols);
        if (!q) {
            const std::size_t bytes = static_cast<std::size_t>(row) * ncols;
            if (used + bytes > g.xq_bytes && !flush())
                return GGML_STATUS_FAILED;
            if (!ensure_xq(g, used + bytes))
                return GGML_STATUS_FAILED;
            const auto tq = std::chrono::steady_clock::now();
            d3d12_quantize_activations(w->type, static_cast<const float*>(x->data),
                                       x->nb[1] / sizeof(float), k, ncols, g.xq_ptr + used);
            g.phase.quant_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq)
                    .count();
            q = done.insert(qk, used, ncols);
            used += (bytes + 255) & ~std::size_t(255); // root UAV addresses stay aligned
        }
        ops.push_back({node, q->off, q->row, true});
        done.note_write(node);
    }
    if (!flush())
        return GGML_STATUS_FAILED;
    const double call_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++g.n_calls;
    g.gpu_ms += g.last_gpu_ms;
    g.wall_ms += call_ms;
    ++g.phase.calls;
    g.phase.wall_ms += call_ms;
    return GGML_STATUS_SUCCESS;
}

} // namespace

bool ggml_d3d12_take_stats(D3d12PhaseStats* out) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    const bool available = g.ok && !g.disabled;
    if (out)
        *out = available ? g.phase : D3d12PhaseStats{};
    g.phase = D3d12PhaseStats{};
    return available;
}

namespace {

ggml_guid_t backend_guid() {
    static ggml_guid guid = {0x78, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2d, 0x64,
                             0x33, 0x64, 0x31, 0x32, 0x2d, 0x76, 0x30, 0x31};
    return &guid;
}

const ggml_backend_i kBackendIface = {
    /* .get_name            = */ backend_name,
    /* .free                = */ backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr, // graph_compute completes before returning
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

// --- Device ---

const char* dev_name(ggml_backend_dev_t) {
    return "D3D12";
}
const char* dev_description(ggml_backend_dev_t) {
    return "xllama D3D12 compute (Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS matmul, Q6_K get_rows, F32 "
           "bias add and ROPE)";
}
void dev_memory(ggml_backend_dev_t, size_t* free, size_t* total) {
    *free = *total = 0;
    Gpu& g = gpu();
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter3> adapter;
    if (!g.ok || FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) ||
        FAILED(factory->EnumAdapterByLuid(g.luid, IID_PPV_ARGS(&adapter))))
        return;
    DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        *total = static_cast<size_t>(info.Budget);
        *free = info.Budget > info.CurrentUsage
                    ? static_cast<size_t>(info.Budget - info.CurrentUsage)
                    : 0;
    }
}
// An integrated GPU using host memory: init_gpu refuses an adapter that is not
// cache-coherent UMA, so every D3D12 buffer lives in the process's system
// memory and counts against the app's limit (the session admission relies on
// this, memory_admission.h). xllama always passes the device explicitly
// (apply_gguf_gpu_layers), so llama.cpp's GPU-before-iGPU device pick never runs.
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}
void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name = dev_name(dev);
    props->description = dev_description(dev);
    props->type = dev_type(dev);
    props->device_id = nullptr;
    dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {/* async */ false, /* host_buffer */ false, /* buffer_from_host_ptr */ false,
                   /* events */ false, /* mmap_support */ false};
}
ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char*) {
    Gpu& g = gpu();
    if (!g.ok || g.disabled)
        return nullptr;
    return new ggml_backend{backend_guid(), kBackendIface, dev, nullptr};
}
ggml_backend_buffer_type_t dev_buffer_type(ggml_backend_dev_t) {
    return &kHostBuft;
}

bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    switch (op->op) {
    case GGML_OP_NONE:
    case GGML_OP_RESHAPE:
    case GGML_OP_VIEW:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
        return true;
    case GGML_OP_MUL_MAT: {
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* x = op->src[1];
        D3d12MatmulDesc d;
        d.src0_type = w->type;
        d.ne00 = w->ne[0];
        d.ne01 = w->ne[1];
        d.ne02 = w->ne[2];
        d.ne03 = w->ne[3];
        d.ne10 = x->ne[0];
        d.ne11 = x->ne[1];
        d.ne12 = x->ne[2];
        d.ne13 = x->ne[3];
        d.src1_type = x->type;
        d.dst_type = op->type;
        d.src0_contiguous = ggml_is_contiguous(w);
        d.src1_contiguous = ggml_is_contiguous(x);
        d.src0_in_weight_buffer = w->buffer && w->buffer->buft == &kWeightsBuft;
        const bool ok = d3d12_mm_supported(d, gpu().optional_mmv);
        // A refused matmul whose weight already sits in D3D12_Weights means a
        // placement the backend then cannot run — log the first few (D2b #309).
        static int logged = 0;
        if (!ok && w->buffer && w->buffer->buft == &kWeightsBuft && logged < 8) {
            ++logged;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] d3d12: MUL_MAT refused: %s %lldx%lld x [%lld,%lld,%lld,%lld] "
                          "src1=%s dst=%s\n",
                          ggml_type_name(w->type), static_cast<long long>(w->ne[0]),
                          static_cast<long long>(w->ne[1]), static_cast<long long>(x->ne[0]),
                          static_cast<long long>(x->ne[1]), static_cast<long long>(x->ne[2]),
                          static_cast<long long>(x->ne[3]), ggml_type_name(x->type),
                          ggml_type_name(op->type));
            log_output(msg);
        }
        return ok;
    }
    case GGML_OP_GET_ROWS: {
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* ids = op->src[1];
        D3d12GetRowsDesc d;
        d.src0_type = w->type;
        d.ne00 = w->ne[0];
        d.ne01 = w->ne[1];
        d.ne02 = w->ne[2];
        d.ne03 = w->ne[3];
        d.src1_type = ids->type;
        d.ne10 = ids->ne[0];
        d.ne11 = ids->ne[1];
        d.ne12 = ids->ne[2];
        d.dst_type = op->type;
        d.src0_contiguous = ggml_is_contiguous(w);
        d.src1_contiguous = ggml_is_contiguous(ids);
        d.src0_in_weight_buffer = w->buffer && w->buffer->buft == &kWeightsBuft;
        return d3d12_get_rows_supported(d);
    }
    case GGML_OP_ROPE: {
        if (!gpu().rope)
            return false;
        const ggml_tensor* a = op->src[0];
        const ggml_tensor* pos = op->src[1];
        D3d12RopeDesc d;
        d.src0_type = a->type;
        d.ne0 = a->ne[0];
        d.ne1 = a->ne[1];
        d.ne2 = a->ne[2];
        d.ne3 = a->ne[3];
        d.dst_type = op->type;
        d.same_shape = ggml_are_same_shape(a, op);
        d.src0_contiguous = ggml_is_contiguous(a);
        d.dst_contiguous = ggml_is_contiguous(op);
        d.src0_in_weight_buffer = a->buffer && a->buffer->buft == &kWeightsBuft;
        d.src0_in_non_host_buffer = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
        d.pos_in_non_host_buffer = pos->buffer && !ggml_backend_buffer_is_host(pos->buffer);
        d.pos_type = pos->type;
        d.ne_pos = pos->ne[0] * pos->ne[1] * pos->ne[2] * pos->ne[3];
        d.has_freq_factors = op->src[2] != nullptr;
        d.n_dims = op->op_params[1];
        d.mode = op->op_params[2];
        d.n_offs = op->op_params[15];
        std::memcpy(&d.ext_factor, op->op_params + 7, sizeof(float));
        return d3d12_rope_supported(d);
    }
    case GGML_OP_ADD:
        return gpu().bias_add && d3d12_add_supported(op, &kWeightsBuft, &kHostBuft);
    default:
        return false;
    }
}
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return is_ours(buft);
}

const ggml_backend_device_i kDeviceIface = {
    /* .get_name             = */ dev_name,
    /* .get_description      = */ dev_description,
    /* .get_memory           = */ dev_memory,
    /* .get_type             = */ dev_type,
    /* .get_props            = */ dev_props,
    /* .init_backend         = */ dev_init_backend,
    /* .get_buffer_type      = */ dev_buffer_type,
    // The default buft doubles as the host buft: llama.cpp then allocates the
    // CPU backend's compute buffer in D3D12_Host, which supports_buft accepts,
    // so the scheduler stops copying every matmul input into a second buffer.
    /* .get_host_buffer_type = */ dev_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ dev_supports_op,
    /* .supports_buft        = */ dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// --- Registry ---

const char* reg_name(ggml_backend_reg_t) {
    return "D3D12";
}
size_t reg_device_count(ggml_backend_reg_t) {
    return 1;
}
ggml_backend_dev_t reg_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return device_ptr();
}

// Weights live in the extra buft; llama.cpp lists it after the default one.
ggml_backend_buffer_type_t* dev_extra_bufts(ggml_backend_dev_t) {
    static ggml_backend_buffer_type_t list[] = {&kWeightsBuft, nullptr};
    return list;
}

void* reg_proc_address(ggml_backend_reg_t, const char* name) {
    if (std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0)
        return reinterpret_cast<void*>(dev_extra_bufts);
    return nullptr;
}

const ggml_backend_reg_i kRegIface = {
    /* .get_name         = */ reg_name,
    /* .get_device_count = */ reg_device_count,
    /* .get_device       = */ reg_device,
    /* .get_proc_address = */ reg_proc_address,
};

ggml_backend_reg kReg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ kRegIface,
    /* .context     = */ nullptr,
};

ggml_backend_device kDevice = {
    /* .iface   = */ kDeviceIface,
    /* .reg     = */ &kReg,
    /* .context = */ nullptr,
};

ggml_backend_dev_t device_ptr() {
    return &kDevice;
}

} // namespace

void poll_ggml_submission_retirement() {
    if (!unresolved_submission)
        return;
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    if (g.submitted)
        poll_submission(g);
    unresolved_submission = g.submitted;
}

bool ggml_d3d12_register() {
    static std::once_flag once;
    static bool registered = false;
    std::call_once(once, [] {
        Gpu& g = gpu();
        if (!g.ok) {
            log_output(("[xllama] d3d12: backend unavailable: " + g.error + "\n").c_str());
            return;
        }
        kHostBuft.device = &kDevice;
        kWeightsBuft.device = &kDevice;
        ggml_backend_register(&kReg);
        registered = true;
    });
    if (registered && gpu().disabled) {
        poll_ggml_submission_retirement();
        return false;
    }
    return registered;
}

ggml_backend_buffer_type_t ggml_d3d12_weights_buft() {
    return ggml_d3d12_register() ? &kWeightsBuft : nullptr;
}

// --- Selftest ---

D3d12DeviceCapabilities ggml_d3d12_device_capabilities() {
    const Gpu& g = gpu();
    d3d12c::CapabilityBackendState state;
    state.ready = g.ok;
    state.architecture = g.architecture;
    if (g.device)
        state.shader_model = g.shader_model; // init_gpu ran the one query (#796)
    state.direct_queue = g.queue.Get();
    state.direct_queue_create_hr = g.direct_queue_create_hr;
    state.timestamp_resources_ready = g.ts && g.ts_rb && g.ts_freq > 0;
    const D3d12DeviceCapabilities caps = d3d12c::collect_device_capabilities(g.device.Get(), state);
    // The probe creates temporary COMPUTE/COPY queues on this device (after the
    // selftest cases, #841). Report a removal it left behind.
    log_device_removed_once(gpu());
    return caps;
}

namespace {

constexpr int kSelftestTimedRuns = 5;

struct SelftestCase {
    ggml_type type;
    const char* name;
    int n, k, ncols;
};

// Random weights in [-1, 1) quantized into `q` (sized ggml_nbytes for n rows
// of k), generated a block of rows at a time. Materializing all n*k floats
// first costs 1187 MiB for the 151936x2048 get_rows case, more than an App
// designation's 1024 MB limit (uwp-constraints.md). The rng stream is consumed
// in the same order as one n*k fill and every ggml quantizer works row by row,
// so the bytes are those of the one-shot form.
void fill_quantized_uniform(ggml_type type, int n, int k, std::mt19937& rng,
                            std::vector<std::uint8_t>& q) {
    constexpr int kBlockRows = 4096;
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    const std::size_t row_bytes = ggml_row_size(type, k);
    std::vector<float> block(static_cast<std::size_t>(std::min(kBlockRows, n)) * k);
    for (int r0 = 0; r0 < n; r0 += kBlockRows) {
        const int rows = std::min(kBlockRows, n - r0);
        const std::size_t count = static_cast<std::size_t>(rows) * k;
        for (std::size_t i = 0; i < count; ++i)
            block[i] = uni(rng);
        ggml_quantize_chunk(type, block.data(), q.data() + static_cast<std::size_t>(r0) * row_bytes,
                            0, rows, k, nullptr);
    }
}

// Max |gpu - cpu| / max |cpu| against the CPU backend's own path: the
// vec_dot type's from_float, then ggml's vec_dot (#312, gate A).
double reference_rel_err(ggml_type t, const std::vector<std::uint8_t>& q, std::size_t row_bytes,
                         const std::vector<float>& x, const std::vector<float>& y, int n, int k,
                         int ncols) {
    ggml_cpu_init();
    const auto* wt = ggml_get_type_traits_cpu(t);
    std::vector<std::uint8_t> xq(ggml_row_size(wt->vec_dot_type, k));
    double max_ref = 0.0, max_diff = 0.0;
    for (int c = 0; c < ncols; ++c) {
        ggml_get_type_traits_cpu(wt->vec_dot_type)
            ->from_float(x.data() + static_cast<std::size_t>(c) * k, xq.data(), k);
        for (int r = 0; r < n; ++r) {
            float ref = 0.f;
            wt->vec_dot(k, &ref, 0, q.data() + static_cast<std::size_t>(r) * row_bytes, 0,
                        xq.data(), 0, 1);
            const double got = y[static_cast<std::size_t>(c) * n + r];
            // std::max ignores a NaN operand, which would hide corrupt output.
            if (!std::isfinite(ref) || !std::isfinite(got))
                return std::numeric_limits<double>::infinity();
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref)));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref) - got));
        }
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

D3d12SelftestRow run_case(ggml_backend_t backend, const SelftestCase& sc) {
    D3d12SelftestRow row;
    row.type = sc.name;
    row.n = sc.n;
    row.k = sc.k;
    row.ncols = sc.ncols;

    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx_w, sc.type, sc.k, sc.n);
    ggml_tensor* x = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, sc.k, sc.ncols);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_x, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;

    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_x);
        ggml_free(ctx_w);
    };
    if (!wbuf || !xbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }

    std::mt19937 rng(1234u + static_cast<unsigned>(sc.n + sc.k + sc.ncols));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<std::uint8_t> q(ggml_nbytes(w));
    fill_quantized_uniform(sc.type, sc.n, sc.k, rng, q);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    std::vector<float> xf(static_cast<std::size_t>(sc.k) * sc.ncols);
    for (float& v : xf)
        v = uni(rng);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_tensor* y = ggml_mul_mat(ctx_g, w, x);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    // Warm-up, then the median of kSelftestTimedRuns: one sample of a ~9 MB
    // matmul swung from 78 to 109 GB/s across back-to-back selftests (CI
    // 1.6.0.1154, same blob).
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        st = ggml_backend_graph_compute(backend, gf);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    row.packed_gbs = row.gpu_ms > 0.0 ? static_cast<double>(q.size()) / 1e6 / row.gpu_ms : 0.0;
    std::vector<float> yf(static_cast<std::size_t>(sc.n) * sc.ncols);
    ggml_backend_tensor_get(y, yf.data(), 0, yf.size() * sizeof(float));
    row.rel_err = reference_rel_err(sc.type, q, w->nb[1], xf, yf, sc.n, sc.k, sc.ncols);
    row.ok = row.rel_err <= kD3d12SelftestRelTol;
    if (!row.ok)
        row.error = "mismatch vs the CPU backend (q8 vec_dot)";
    cleanup();
    return row;
}

// GET_ROWS from a Q6_K weight (the tied token_embd path, #309): the GPU must
// equal ggml's dequantizer bit for bit, as the host emulation does.
D3d12SelftestRow run_get_rows_case(ggml_backend_t backend, int n, int k) {
    D3d12SelftestRow row;
    row.type = "get_rows_q6_k";
    row.n = n;
    row.k = k;
    const std::int32_t ids_v[] = {0, 1, n / 2 + 1, n - 1, 7, n / 3};
    const int n_ids = static_cast<int>(sizeof(ids_v) / sizeof(ids_v[0]));
    row.ncols = n_ids;

    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_i = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q6_K, k, n);
    ggml_tensor* ids = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, n_ids);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        if (ibuf)
            ggml_backend_buffer_free(ibuf);
        ggml_free(ctx_g);
        ggml_free(ctx_i);
        ggml_free(ctx_w);
    };
    if (!wbuf || !ibuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(99u);
    std::vector<std::uint8_t> q(ggml_nbytes(w));
    fill_quantized_uniform(GGML_TYPE_Q6_K, n, k, rng, q);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    ggml_backend_tensor_set(ids, ids_v, 0, sizeof(ids_v));

    ggml_tensor* y = ggml_get_rows(ctx_g, w, ids);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> got(static_cast<std::size_t>(k) * n_ids), ref(static_cast<std::size_t>(k));
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
    double max_ref = 0.0, max_diff = 0.0;
    for (int i = 0; i < n_ids; ++i) {
        ggml_get_type_traits(GGML_TYPE_Q6_K)
            ->to_float(q.data() + static_cast<std::size_t>(ids_v[i]) * w->nb[1], ref.data(), k);
        for (int j = 0; j < k; ++j) {
            const double actual = got[static_cast<std::size_t>(i) * k + j];
            if (!std::isfinite(ref[j]) || !std::isfinite(actual)) {
                row.rel_err = std::numeric_limits<double>::infinity();
                row.error = "non-finite get_rows reference or output";
                cleanup();
                return row;
            }
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[j])));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref[j]) - actual));
        }
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = max_diff == 0.0; // bit-exact, like the host emulation
    if (!row.ok)
        row.error = "mismatch vs ggml dequantize_row_q6_K";
    cleanup();
    return row;
}

// "cold_scratch=1" means no op has allocated the staging buffer yet: the op
// about to run is the first one to reach it, and bench-d3d12-selftest.sh gates on it.
void log_cold_scratch(const char* what) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    log_output(std::string("[xllama] d3d12be: ") + what + " cold_scratch=" + (g.xq ? "0" : "1") +
               "\n");
}

// Run before the staged cases so a direct ADD cannot rely on an existing scratch buffer.
D3d12SelftestRow run_bias_add_case(ggml_backend_t backend) {
    constexpr int width = 129;
    constexpr int columns = 2;
    constexpr int stride = width + 4;
    constexpr int input_offset = 1, bias_offset = 2;
    D3d12SelftestRow row;
    row.type = "add_f32";
    row.n = width;
    row.ncols = columns;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init(params), ggml_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> activations(ggml_init(params),
                                                                          ggml_free);
    if (!weights || !activations) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* bias_storage =
        ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, bias_offset + width);
    ggml_tensor* bias =
        ggml_view_1d(weights.get(), bias_storage, width, bias_offset * sizeof(float));
    ggml_tensor* storage = ggml_new_tensor_1d(activations.get(), GGML_TYPE_F32, columns * stride);
    ggml_tensor* input = ggml_view_2d(activations.get(), storage, width, columns,
                                      stride * sizeof(float), input_offset * sizeof(float));
    ggml_tensor* output = ggml_add_inplace(activations.get(), input, bias);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> bias_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), &kWeightsBuft),
        ggml_backend_buffer_free);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(activations.get(), &kHostBuft),
        ggml_backend_buffer_free);
    if (!bias_buffer || !host_buffer) {
        row.error = "buffer allocation failed";
        return row;
    }

    // A raw SRV/UAV requires a 16-byte-aligned root address. Both sources
    // here start inside that boundary, and the output aliases the input.
    // The weight buffer can be read as an SRV, but never bound as an input UAV.
    ggml_tensor* invalid = ggml_add(activations.get(), bias, bias);
    if (!ggml_backend_supports_op(backend, output) || ggml_backend_supports_op(backend, invalid)) {
        row.error = "incorrect bias ADD buffer placement";
        return row;
    }

    const ggml_init_params ref_params = {ggml_graph_overhead() + (1u << 20), nullptr, false};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ref(ggml_init(ref_params), ggml_free);
    if (!ref) {
        row.error = "reference context allocation failed";
        return row;
    }
    ggml_tensor* ref_bias = ggml_new_tensor_1d(ref.get(), GGML_TYPE_F32, width);
    ggml_tensor* ref_input = ggml_new_tensor_2d(ref.get(), GGML_TYPE_F32, width, columns);
    auto* bias_values = static_cast<float*>(ref_bias->data);
    for (int i = 0; i < width; ++i)
        bias_values[i] = static_cast<float>(i - 64) * 0.25f;
    bias_values[0] = -0.0f;
    bias_values[1] = bias_values[2] = 0x1p-24f;
    bias_values[3] = std::numeric_limits<float>::denorm_min();
    float expected[stride * columns];
    std::fill_n(expected, stride * columns, -4095.0f);
    for (int c = 0; c < columns; ++c) {
        float* x = static_cast<float*>(ref_input->data) + c * width;
        for (int i = 0; i < width; ++i)
            x[i] = static_cast<float>((c - 1) * width + i) * 0.125f;
        x[0] = -0.0f;
        x[1] = 1.0f;
        x[2] = std::nextafter(1.0f, 2.0f); // these two rounding ties go in opposite directions
        x[3] = std::numeric_limits<float>::denorm_min();
        std::copy_n(x, width, expected + c * stride + input_offset);
    }
    ggml_backend_tensor_set(bias, bias_values, 0, width * sizeof(float));
    ggml_backend_tensor_set(storage, expected, 0, sizeof(expected));
    ggml_tensor* ref_output = ggml_add(ref.get(), ref_input, ref_bias);
    ggml_cgraph* ref_graph = ggml_new_graph(ref.get());
    ggml_build_forward_expand(ref_graph, ref_output);
    if (ggml_graph_compute_with_ctx(ref.get(), ref_graph, 1) != GGML_STATUS_SUCCESS) {
        row.error = "cpu reference failed";
        return row;
    }
    for (int c = 0; c < columns; ++c)
        std::copy_n(static_cast<const float*>(ref_output->data) + c * width, width,
                    expected + c * stride + input_offset);
    ggml_cgraph* graph = ggml_new_graph(activations.get());
    ggml_build_forward_expand(graph, output);
    log_cold_scratch("bias ADD");
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        return row;
    }

    row.gpu_ms = gpu().last_gpu_ms;
    float actual[stride * columns];
    ggml_backend_tensor_get(storage, actual, 0, sizeof(actual));
    // #757 contract: each float equals ggml-cpu, or the DAZ+FTZ reference
    // (the Series S GPU flushes subnormals despite fp32-denorm-mode=preserve).
    // The padding has to keep its exact fill. The note records which held.
    float ftz_expected[stride * columns];
    std::copy_n(expected, stride * columns, ftz_expected);
    for (int c = 0; c < columns; ++c) {
        const float* x = static_cast<const float*>(ref_input->data) + c * width;
        for (int i = 0; i < width; ++i)
            ftz_expected[c * stride + input_offset + i] =
                d3d12_add_f32_daz_ftz(x[i], bias_values[i]);
    }
    const D3d12F32Match match = d3d12_match_f32_exact_or_ftz(
        actual, expected, ftz_expected, stride * columns, stride, input_offset, width);
    row.ok = match.ok;
    if (row.ok) {
        row.error = match.ftz ? "match=ftz" : "match=exact";
    } else {
        double max_diff = 0.0;
        double max_ref = 0.0;
        for (int i = 0; i < stride * columns; ++i) {
            if (!std::isfinite(actual[i])) {
                max_diff = std::numeric_limits<double>::infinity();
                break;
            }
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
        row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
        row.error = "bias ADD differs from ggml-cpu and its DAZ+FTZ reference or overwrote view "
                    "padding: first " +
                    match.first_mismatch;
    }
    return row;
}

// ROPE on the GPU against ggml-cpu's ggml_rope_ext (G2: NMSE <= 1e-7, the
// test-backend-ops bound). `staged` puts the activations in a plain CPU buffer so
// the backend copies them into xq; otherwise it reads the D3D12_Host buffer in
// place. n = head_dim, k = heads, ncols = tokens. Max |diff| and bit identity go
// in the note (the error column) whatever the verdict.
D3d12SelftestRow run_rope_case(ggml_backend_t backend, int mode, bool staged, int head_dim,
                               int heads, int tokens, int n_dims) {
    D3d12SelftestRow row;
    row.type = std::string(mode == kD3d12RopeModeNeox ? "rope_neox" : "rope_norm") +
               (staged ? "_staged" : "");
    row.n = head_dim;
    row.k = heads;
    row.ncols = tokens;
    const float freq_base = 1000000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
    const std::size_t count = static_cast<std::size_t>(head_dim) * heads * tokens;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_p = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_x || !ctx_p || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
        return row;
    }
    ggml_tensor* x = ggml_new_tensor_3d(ctx_x, GGML_TYPE_F32, head_dim, heads, tokens);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx_p, GGML_TYPE_I32, tokens);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(
        ctx_x, staged ? ggml_backend_cpu_buffer_type() : &kHostBuft);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        if (pbuf)
            ggml_backend_buffer_free(pbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
    };
    if (!xbuf || !pbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(4242u + static_cast<unsigned>(mode * 17 + tokens));
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    std::vector<float> xf(count);
    for (float& v : xf)
        v = uni(rng);
    std::vector<std::int32_t> pv(static_cast<std::size_t>(tokens));
    for (int i = 0; i < tokens; ++i)
        pv[static_cast<std::size_t>(i)] = 311 + 5 * i; // decode-like positions
    ggml_backend_tensor_set(x, xf.data(), 0, count * sizeof(float));
    ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(std::int32_t));

    ggml_tensor* y = ggml_rope_ext(ctx_g, x, pos, nullptr, n_dims, mode, 0, freq_base, freq_scale,
                                   0.0f, attn_factor, 32.0f, 1.0f);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> got(count);
    ggml_backend_tensor_get(y, got.data(), 0, count * sizeof(float));

    // Reference: the same ROPE on ggml-cpu.
    ggml_init_params rp = {};
    rp.mem_size = count * sizeof(float) * 2 + (4u << 20);
    ggml_context* rc = ggml_init(rp);
    if (!rc) {
        row.error = "reference context allocation failed";
        cleanup();
        return row;
    }
    ggml_tensor* rx = ggml_new_tensor_3d(rc, GGML_TYPE_F32, head_dim, heads, tokens);
    ggml_tensor* rpos = ggml_new_tensor_1d(rc, GGML_TYPE_I32, tokens);
    std::memcpy(rx->data, xf.data(), count * sizeof(float));
    std::memcpy(rpos->data, pv.data(), pv.size() * sizeof(std::int32_t));
    ggml_tensor* ry = ggml_rope_ext(rc, rx, rpos, nullptr, n_dims, mode, 0, freq_base, freq_scale,
                                    0.0f, attn_factor, 32.0f, 1.0f);
    ggml_cgraph* rg = ggml_new_graph(rc);
    ggml_build_forward_expand(rg, ry);
    const bool ref_ok = ggml_graph_compute_with_ctx(rc, rg, 1) == GGML_STATUS_SUCCESS;
    double num = 0.0, den = 0.0, max_abs = 0.0;
    bool finite = ref_ok, identical = ref_ok;
    if (ref_ok) {
        const auto* ref = static_cast<const float*>(ry->data);
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i]))
                finite = false;
            const double e = static_cast<double>(got[i]) - ref[i];
            num += e * e;
            den += static_cast<double>(ref[i]) * ref[i];
            max_abs = std::max(max_abs, std::fabs(e));
            identical = identical && std::memcmp(&got[i], &ref[i], sizeof(float)) == 0;
        }
    }
    ggml_free(rc);
    const double nmse = den > 0.0 ? num / den : num;
    row.rel_err = nmse; // NMSE for the rope rows
    row.ok = ref_ok && finite && nmse <= 1e-7;
    char note[96];
    std::snprintf(note, sizeof(note), "nmse=%.3g max_abs=%.3g bit_identical=%d", nmse, max_abs,
                  identical ? 1 : 0);
    row.error = !ref_ok ? "cpu reference failed" : !finite ? "non-finite rope output" : note;
    cleanup();
    return row;
}

} // namespace

D3d12SelftestRow run_d3d12_cache_graphs(ggml_backend_t backend) {
    D3d12SelftestRow row;
    row.type = "cache_add_q4_0";
    row.n = row.ncols = 1;
    row.k = kD3d12CacheTestWidth;
    Gpu& g = gpu();
    const auto counts = [&]() {
        std::lock_guard<std::mutex> lock(g.mu);
        return std::make_pair(g.phase.submissions, g.phase.dispatches);
    };
    for (const auto& scenario : kD3d12CacheGraphs) {
        const auto start = counts();
        D3d12CacheReadback readback;
        row.error = d3d12_check_cache_graph(backend, &kWeightsBuft, &kHostBuft, scenario, readback);
        row.d3d12_ran = readback.dispatched;
        const auto finish = counts();
        const auto submissions = finish.first - start.first,
                   dispatches = finish.second - start.second;
        const std::string layout = "offset=" + std::to_string(scenario.offset) +
                                   " pitch=" + std::to_string(scenario.pitch) +
                                   " same_owner=" + std::to_string(scenario.same_owner);
        log_output("[xllama] d3d12be: activation cache " + layout +
                   " before=" + std::to_string(readback.before) +
                   " after=" + std::to_string(readback.after_write) +
                   " replay=" + std::to_string(readback.after_host_edit) +
                   " submissions=" + std::to_string(submissions) +
                   " dispatches=" + std::to_string(dispatches) + "\n");
        // One graph ends at each host read. The projection after an overlapping
        // producer also needs to wait before the CPU uses its activation.
        if (row.error.empty() &&
            (submissions != (d3d12_cache_case_flush_expected(scenario) ? 3u : 2u) ||
             dispatches != 4))
            row.error = "incorrect graph submission or dispatch count";
        if (!row.error.empty()) {
            row.error += " " + layout;
            return row;
        }
    }
    row.ok = true;
    return row;
}

void run_d3d12_selftest(std::vector<D3d12SelftestRow>* out) {
    if (!out)
        return;
    auto* backend = ggml_d3d12_register() ? dev_init_backend(&kDevice, nullptr) : nullptr;
    if (!backend) {
        D3d12SelftestRow r;
        r.type = "-";
        r.error = gpu().error.empty() ? "d3d12 backend unavailable" : gpu().error;
        out->push_back(std::move(r));
        return;
    }
    if (gpu().bias_add)
        out->push_back(run_bias_add_case(backend));
    // The first ROPE of the process, before any matmul has allocated the staging
    // buffer: its cos/sin table is the first thing staged there.
    if (gpu().rope) {
        log_cold_scratch("rope");
        out->push_back(run_rope_case(backend, kD3d12RopeModeNeox, false, 128, 16, 1, 128));
    }
    // Shapes of the D2 target models; q6_k 2048x11008 has 2-byte-aligned rows.
    const SelftestCase cases[] = {
        {GGML_TYPE_Q4_0, "q4_0", 8192, 2048, 1},
        {GGML_TYPE_Q4_0, "q4_0", 2048, 8192, 1},
        {GGML_TYPE_Q4_K, "q4_k", 11008, 2048, 1},
        {GGML_TYPE_Q4_K, "q4_k", 2048, 11008, 1},
        {GGML_TYPE_Q6_K, "q6_k", 2048, 11008, 1},
        {GGML_TYPE_Q6_K, "q6_k", 65536, 1024, 1},
        {GGML_TYPE_Q4_0, "q4_0", 1024, 1024, 7},
        {GGML_TYPE_Q4_K, "q4_k", 1024, 1024, 7},
        {GGML_TYPE_Q6_K, "q6_k", 1024, 1024, 7},
        {GGML_TYPE_Q4_0, "q4_0", 1024, 1024, 512},
        {GGML_TYPE_Q4_K, "q4_k", 1024, 1024, 512},
        {GGML_TYPE_Q6_K, "q6_k", 1024, 1024, 512},
        {GGML_TYPE_Q5_K, "q5_k", 11008, 2048, 1},
        {GGML_TYPE_Q5_K, "q5_k", 2048, 11008, 1},
        {GGML_TYPE_Q5_K, "q5_k", 1024, 1024, 7},
        {GGML_TYPE_Q5_K, "q5_k", 1024, 1024, 512},
        {GGML_TYPE_IQ4_XS, "iq4_xs", 2048, 2048, 1},
        {GGML_TYPE_IQ4_XS, "iq4_xs", 1024, 1024, 7},
        {GGML_TYPE_IQ4_XS, "iq4_xs", 1024, 1024, 512},
        {GGML_TYPE_IQ3_XXS, "iq3_xxs", 2048, 2048, 1},
        {GGML_TYPE_IQ3_XXS, "iq3_xxs", 1024, 1024, 7},
        // 98-byte rows, 2-byte aligned. Correctness only: packed GB/s is not
        // a throughput signal (d3d12_selftest_speed_gated).
        {GGML_TYPE_IQ3_XXS, "iq3_xxs", 3, 256, 1},
    };
    for (const auto& sc : cases) {
        if (!d3d12_optional_mmv_ready(sc.type, gpu().optional_mmv))
            continue;
        out->push_back(run_case(backend, sc));
    }
    if (gpu().prefill_columns == 4) {
        // #778: row and column tails of the four-column kernels, each
        // quantizer, both thread widths (K 4096 and 4352 take 128 threads).
        // Same case names as the table above (lower-case "q4_k", not
        // ggml_type_name's "q4_K"): the verifier keys every row by that name.
        const std::pair<ggml_type, const char*> tail_types[] = {
            {GGML_TYPE_Q4_0, "q4_0"}, {GGML_TYPE_Q4_K, "q4_k"}, {GGML_TYPE_Q6_K, "q6_k"}};
        for (const auto& [type, name] : tail_types)
            for (const int k : {256, 4096, 4352})
                for (const int cols : {2, 3, 5, 9}) {
                    const SelftestCase tail{type, name, 5, k, cols};
                    out->push_back(run_case(backend, tail));
                }
    }
    out->push_back(run_get_rows_case(backend, 151936, 2048)); // Coder-3B tied token_embd
    out->push_back(run_get_rows_case(backend, 65536, 1024));  // LFM2.5-350M
    // ROPE (d3d12-rope.txt): head_dim 128, q (16 heads) and GQA k (2), decode and
    // a 512-token ubatch; NEOX (Qwen2.5) and NORMAL; in-place and staged input.
    for (const int mode : {kD3d12RopeModeNeox, kD3d12RopeModeNormal}) {
        if (!gpu().rope)
            break;
        if (mode != kD3d12RopeModeNeox) // the NEOX decode q row ran first, above
            out->push_back(run_rope_case(backend, mode, false, 128, 16, 1, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 2, 1, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 2, 512, 128));
        out->push_back(run_rope_case(backend, mode, true, 128, 16, 7, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 4, 3, 64)); // n_dims < head_dim
    }
    if (gpu().bias_add) {
        log_output("[xllama] d3d12be: activation cache graph cases\n");
        out->push_back(run_d3d12_cache_graphs(backend));
    }
    ggml_backend_free(backend);
}

} // namespace xllama

    #endif // _WIN32

#endif // XLLAMA_USE_LLAMA
