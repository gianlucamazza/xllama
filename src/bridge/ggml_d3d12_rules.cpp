// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The d3d12 backend's placement rules: which ops, types and shapes it takes.
// Pure and host-tested; the Windows backend is ggml_d3d12_{init,buffers,graph,device,selftest}.cpp.

// Built only with the llama.cpp backend (it links ggml); the ORT-only UWP
// variant compiles this file to nothing.
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/d3d12_quant_cache.h"
    #include "xllama/ggml_d3d12.h"

    #include <cmath>
    #include <cstdint>
    #include <limits>
    #include <string_view>
    #include <vector>

namespace xllama {

// --- Pure rules (host-tested) ---

bool d3d12_weight_type_supported(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q5_K || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ3_XXS;
}

D3d12QuantDispatch d3d12_quant_dispatch(ggml_type activation, std::int64_t k, std::int64_t ncols) {
    D3d12QuantDispatch d;
    const bool q8k = activation == GGML_TYPE_Q8_K;
    if ((activation != GGML_TYPE_Q8_0 && !q8k) || k <= 0 || ncols < 0 ||
        k % (q8k ? 256 : 2 * 32) != 0)
        return d;
    const std::int64_t nblocks = k / (q8k ? 256 : 32);
    const std::int64_t units = q8k ? nblocks : nblocks / 2;
    const std::int64_t gx =
        q8k ? units : units / kD3d12QuantQ80Threads + (units % kD3d12QuantQ80Threads != 0);
    if (gx > kD3d12MaxGroups || ncols > kD3d12MaxGroups || nblocks > 0xffffffffLL)
        return d;
    d.nblocks = static_cast<std::uint32_t>(nblocks);
    d.units = static_cast<std::uint32_t>(units);
    d.groups_x = static_cast<std::uint32_t>(gx);
    d.groups_y = static_cast<std::uint32_t>(ncols);
    d.ok = true;
    return d;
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

namespace {

// One row stride for every flattened row: dims 1..3 collapse into rows of
// ne0 floats, so nb[2] and nb[3] must continue nb[1] without a gap.
bool segment_uniform_rows(const ggml_tensor* t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0 &&
           (t->ne[2] == 1 || t->nb[2] == t->nb[1] * static_cast<std::size_t>(t->ne[1])) &&
           (t->ne[3] == 1 || t->nb[3] == t->nb[2] * static_cast<std::size_t>(t->ne[2])) &&
           (ggml_nrows(t) <= 1 || t->nb[1] >= static_cast<std::size_t>(t->ne[0]) * sizeof(float));
}

// The segment shaders index four-byte structured elements with uint32
// row * stride + i over the flattened rows. Validate the view offset, the
// strided extent against the owner and the last index, as
// add_view_addressable does for the bias ADD's two dims.
bool segment_view_addressable(const ggml_tensor* t) {
    if (t->view_offs % sizeof(float) != 0 || t->nb[0] != sizeof(float) || t->ne[0] <= 0)
        return false;
    const std::int64_t rows = ggml_nrows(t);
    if (rows == 0)
        return true;
    const std::size_t bytes = ggml_nbytes(d3d12_tensor_owner(t));
    const std::size_t row_bytes = std::size_t(t->ne[0]) * sizeof(float);
    if (t->view_offs > bytes || row_bytes > bytes - t->view_offs)
        return false;
    if (rows == 1)
        return true;
    const auto last_row = std::uint64_t(rows - 1);
    const auto max_index = std::numeric_limits<std::uint32_t>::max();
    return t->nb[1] % sizeof(float) == 0 &&
           t->nb[1] <= (bytes - t->view_offs - row_bytes) / last_row &&
           t->nb[1] / sizeof(float) <= (max_index - std::uint64_t(t->ne[0] - 1)) / last_row;
}

bool segment_tensor_ok(const ggml_tensor* t) {
    return segment_uniform_rows(t) && segment_view_addressable(t);
}

bool segment_host_or_none(const ggml_tensor* t, ggml_backend_buffer_type_t weights_buft,
                          bool weights_ok) {
    const auto buf = d3d12_tensor_owner(t)->buffer;
    if (!buf)
        return true;
    if (weights_ok && weights_buft && ggml_backend_buffer_get_type(buf) == weights_buft)
        return true;
    return ggml_backend_buffer_is_host(buf);
}

} // namespace

bool d3d12_segment_supported(const ggml_tensor* op, ggml_backend_buffer_type_t weights_buft,
                             ggml_backend_buffer_type_t host_buft) {
    if (!op || !op->src[0] || !host_buft)
        return false;
    const ggml_tensor* a = op->src[0];
    const ggml_tensor* b = op->src[1];
    const auto ybuf = d3d12_tensor_owner(op)->buffer;
    if ((ybuf && ggml_backend_buffer_get_type(ybuf) != host_buft) || !segment_tensor_ok(op) ||
        op->ne[0] <= 0 || ggml_nrows(op) > kD3d12MaxGroups ||
        op->ne[0] > std::int64_t(kD3d12MaxGroups) * kD3d12AddThreads)
        return false;
    switch (op->op) {
    case GGML_OP_RMS_NORM:
        return ggml_are_same_shape(a, op) && segment_tensor_ok(a) &&
               segment_host_or_none(a, weights_buft, false);
    case GGML_OP_ADD:
    case GGML_OP_MUL:
        return b && ggml_are_same_shape(a, op) && segment_tensor_ok(a) &&
               segment_host_or_none(a, weights_buft, false) && segment_tensor_ok(b) &&
               segment_host_or_none(b, weights_buft, true) && b->ne[0] == a->ne[0] &&
               (ggml_nrows(b) == 1 || ggml_are_same_shape(a, b));
    case GGML_OP_GLU: {
        if ((ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU &&
             ggml_get_glu_op(op) != GGML_GLU_OP_GEGLU) ||
            !segment_tensor_ok(a) || !segment_host_or_none(a, weights_buft, false))
            return false;
        if (b)
            return ggml_are_same_shape(a, op) && ggml_are_same_shape(b, op) &&
                   segment_tensor_ok(b) && segment_host_or_none(b, weights_buft, false);
        return a->ne[0] == 2 * op->ne[0] && ggml_nrows(a) == ggml_nrows(op);
    }
    default:
        return false;
    }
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

} // namespace xllama

#endif // XLLAMA_USE_LLAMA
