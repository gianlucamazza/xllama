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
    #include <cstring>
    #include <limits>
    #include <string_view>
    #include <vector>

namespace xllama {

// --- Pure rules (host-tested) ---

bool d3d12_weight_type_supported(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q5_K || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ3_XXS ||
           t == GGML_TYPE_Q8_0;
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
    if (n <= 0 || ncols < 0 ||
        (columns_per_group != 1 && columns_per_group != 4 && columns_per_group != 8))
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
    if (first == std::string_view::npos ||
        config.find_first_not_of(" \t\r\n", first + 1) != std::string_view::npos)
        return 1;
    return config[first] == '4' ? 4 : config[first] == '8' ? 8 : 1;
}

int d3d12_mm_columns_per_group(ggml_type weight, std::int64_t ncols, int prefill_columns) {
    const bool has_c4 =
        weight == GGML_TYPE_Q4_0 || weight == GGML_TYPE_Q4_K || weight == GGML_TYPE_Q6_K;
    if (prefill_columns == 8 && weight == GGML_TYPE_Q4_0 && ncols >= 8)
        return 8;
    return (prefill_columns == 4 || prefill_columns == 8) && ncols > 1 && has_c4 ? 4 : 1;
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

static bool d3d12_weighted_row_supported(const ggml_tensor* op,
                                         ggml_backend_buffer_type_t weights_buft,
                                         ggml_backend_buffer_type_t host_buft) {
    if (!op || !op->src[0] || !op->src[1])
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

bool d3d12_add_supported(const ggml_tensor* op, ggml_backend_buffer_type_t weights_buft,
                         ggml_backend_buffer_type_t host_buft) {
    return op && op->op == GGML_OP_ADD && d3d12_weighted_row_supported(op, weights_buft, host_buft);
}

bool d3d12_segment_elementwise_supported(const ggml_tensor* op,
                                         ggml_backend_buffer_type_t weights_buft,
                                         ggml_backend_buffer_type_t host_buft) {
    if (!op)
        return false;
    if (op->op == GGML_OP_MUL)
        return d3d12_weighted_row_supported(op, weights_buft, host_buft);
    if (op->op != GGML_OP_RMS_NORM || !op->src[0])
        return false;
    const auto* input = op->src[0];
    const auto src_buf = d3d12_tensor_owner(input)->buffer;
    const auto dst_buf = d3d12_tensor_owner(op)->buffer;
    float epsilon;
    std::memcpy(&epsilon, op->op_params, sizeof(epsilon));
    return std::isfinite(epsilon) && epsilon > 0.0f && input->type == GGML_TYPE_F32 &&
           op->type == GGML_TYPE_F32 && ggml_are_same_shape(input, op) &&
           ggml_is_contiguous(input) && ggml_is_contiguous(op) && op->ne[0] > 0 && op->ne[1] > 0 &&
           op->ne[1] <= kD3d12MaxGroups && op->ne[2] == 1 && op->ne[3] == 1 &&
           op->ne[0] <= std::numeric_limits<std::uint32_t>::max() / op->ne[1] &&
           (!src_buf || ggml_backend_buffer_is_host(src_buf)) &&
           (!dst_buf || ggml_backend_buffer_get_type(dst_buf) == host_buft) &&
           add_view_addressable(input) && add_view_addressable(op);
}

bool d3d12_swiglu_supported(const ggml_tensor* op, ggml_backend_buffer_type_t host_buft) {
    if (!op || op->op != GGML_OP_GLU || ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU ||
        op->op_params[1] != 0 || !op->src[0] || !op->src[1] || op->ne[0] <= 0 ||
        op->ne[0] > std::int64_t{kD3d12MaxGroups} * kD3d12SwiGluThreads || op->ne[1] <= 0 ||
        op->ne[1] > kD3d12MaxGroups || op->ne[2] != 1 || op->ne[3] != 1 ||
        op->ne[0] > std::numeric_limits<std::uint32_t>::max() / op->ne[1])
        return false;
    const ggml_tensor* tensors[]{op, op->src[0], op->src[1]};
    for (const auto* tensor : tensors) {
        const auto buffer = d3d12_tensor_owner(tensor)->buffer;
        if (tensor->type != GGML_TYPE_F32 || !ggml_are_same_shape(tensor, op) ||
            !ggml_is_contiguous(tensor) || !add_view_addressable(tensor) ||
            (buffer && ggml_backend_buffer_get_type(buffer) != host_buft))
            return false;
    }
    return true;
}

bool d3d12_flash_context_supported(std::string_view path, int n_ctx, bool flash, ggml_type key,
                                   ggml_type value) {
    const auto name = path.substr(path.find_last_of("/\\") + 1);
    return name == "LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf" && n_ctx > 0 && n_ctx <= 2048 && flash &&
           key == GGML_TYPE_F16 && value == GGML_TYPE_F16;
}

bool d3d12_flash_decode_supported(const ggml_tensor* op, ggml_backend_buffer_type_t host_buft) {
    if (!op || op->op != GGML_OP_FLASH_ATTN_EXT || op->src[4] || op->op_params[4] != 0)
        return false;
    const auto* q = op->src[0];
    const auto* k = op->src[1];
    const auto* v = op->src[2];
    const auto* mask = op->src[3];
    if (!q || !k || !v || !mask)
        return false;
    float params[3];
    std::memcpy(params, op->op_params, sizeof(params));
    if (params[0] != 0.125f || params[1] != 0.0f || params[2] != 0.0f)
        return false;
    constexpr int width = 64;
    constexpr int kv_heads = 8;
    const auto keys = k->ne[1];
    if (keys <= 0 || keys > 2048 || keys % 2 != 0)
        return false;
    const auto shape = [](const ggml_tensor* t, ggml_type type, int64_t x, int64_t y, int64_t z) {
        return t->type == type && t->ne[0] == x && t->ne[1] == y && t->ne[2] == z && t->ne[3] == 1;
    };
    if (!shape(q, GGML_TYPE_F32, width, 1, kD3d12FlashDecodeHeads) || q->nb[0] != sizeof(float) ||
        q->nb[2] != width * sizeof(float) || !shape(mask, GGML_TYPE_F16, keys, 1, 1) ||
        !ggml_is_contiguous(mask) || !shape(op, GGML_TYPE_F32, width, kD3d12FlashDecodeHeads, 1) ||
        !ggml_is_contiguous(op))
        return false;
    for (const auto* t : {k, v}) {
        if (!shape(t, GGML_TYPE_F16, width, keys, kv_heads) || t->nb[0] != sizeof(ggml_fp16_t) ||
            t->nb[1] != width * kv_heads * sizeof(ggml_fp16_t) ||
            t->nb[2] != width * sizeof(ggml_fp16_t))
            return false;
    }
    for (const auto* t : {op, q, k, v, mask}) {
        const auto* owner = d3d12_tensor_owner(t);
        const auto bytes = ggml_nbytes(owner);
        // The F16 resources bind as raw UAV root descriptors. The host
        // allocator provides an aligned base, but a view can move the address.
        const std::size_t alignment = (t == k || t == v || t == mask) ? 16 : sizeof(float);
        if (t->view_offs % alignment != 0 || t->view_offs > bytes ||
            ggml_nbytes(t) > bytes - t->view_offs)
            return false;
        const auto buffer = owner->buffer;
        // The small Q and mask inputs may be copied by the scheduler. K and V
        // must already have the GPU-visible cache allocation during placement.
        // A null buffer type selects shape-only validation on the host.
        if (host_buft && (t == k || t == v) && !buffer)
            return false;
        if (buffer && ggml_backend_buffer_get_type(buffer) != host_buft &&
            ((t != q && t != mask) || !ggml_backend_buffer_is_host(buffer)))
            return false;
    }
    return true;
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
