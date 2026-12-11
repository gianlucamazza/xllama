// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The d3d12 ggml backend: the selftest cases and runners, and the device capabilities report.
// Built only with the llama.cpp backend (it links ggml) and only on Windows;
// elsewhere, and in the ORT-only UWP variant, this file compiles to nothing.
#ifdef XLLAMA_USE_LLAMA

    #if defined(_WIN32)

        #include "d3d12_cache_selftest.h"
        #include "d3d12_capabilities.h"
        #include "ggml-alloc.h"
        #include "ggml-cpu.h"
        #include "ggml_d3d12_gpu.h"
        #include "ggml_d3d12_internal.h"
        #include "xllama/d3d12_q8_quant.h"

        #include <algorithm>
        #include <cmath>
        #include <cstdint>
        #include <cstdio>
        #include <cstring>
        #include <iterator>
        #include <limits>
        #include <memory>
        #include <mutex>
        #include <random>
        #include <string>
        #include <utility>
        #include <vector>

namespace xllama {

// --- Selftest ---

D3d12DeviceCapabilities ggml_d3d12_device_capabilities() {
    const Gpu& g = gpu();
    d3d12c::CapabilityBackendState state;
    state.ready = g.init.ok;
    state.architecture = g.init.architecture;
    if (g.device)
        state.shader_model = g.init.shader_model; // init_gpu ran the one query (#796)
    state.direct_queue = g.queue.Get();
    state.direct_queue_create_hr = g.init.direct_queue_create_hr;
    state.timestamp_resources_ready = g.timing.ts && g.timing.ts_rb && g.timing.ts_freq > 0;
    const D3d12DeviceCapabilities caps = d3d12c::collect_device_capabilities(g.device.Get(), state);
    // The probe creates temporary COMPUTE/COPY queues on this device (after the
    // selftest cases, #841). Report a removal it left behind.
    Transfer::log_device_removed_once(gpu());
    return caps;
}

namespace {

constexpr int kSelftestTimedRuns = 5;

} // namespace

namespace d3d12_detail {

// scripts/d3d12_selftest_contract.py reads this table and the next for the host
// verifier: keep one case per line, in this form.
// The selftest's matmul cases, in the order it runs them. Shapes of the D2 target
// models; q6_k 2048x11008 has 2-byte-aligned rows. The first is also the init
// queue probe's first_dispatch stage.
const SelftestCase kSelftestCases[] = {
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

// The selftest's GET_ROWS cases (Q6_K, six rows gathered): the tied token
// embeddings of the two models that have one.
const SelftestGetRowsCase kSelftestGetRowsCases[] = {
    {151936, 2048}, // Coder-3B tied token_embd
    {65536, 1024},  // LFM2.5-350M
};

// ROPE (d3d12-rope.txt): head_dim 128, q (16 heads) and GQA k (2), decode and a
// 512-token ubatch; NEOX (Qwen2.5) and NORMAL; in-place and staged input. The
// first row runs before the matmul cases, with a cold scratch buffer; the rest
// follow GET_ROWS, in this order.
const SelftestRopeCase kSelftestRopeCases[] = {
    {kD3d12RopeModeNeox, false, 128, 16, 1, 128},    {kD3d12RopeModeNeox, false, 128, 2, 1, 128},
    {kD3d12RopeModeNeox, false, 128, 2, 512, 128},   {kD3d12RopeModeNeox, true, 128, 16, 7, 128},
    {kD3d12RopeModeNeox, false, 128, 4, 3, 64}, // n_dims < head_dim
    {kD3d12RopeModeNormal, false, 128, 16, 1, 128},  {kD3d12RopeModeNormal, false, 128, 2, 1, 128},
    {kD3d12RopeModeNormal, false, 128, 2, 512, 128}, {kD3d12RopeModeNormal, true, 128, 16, 7, 128},
    {kD3d12RopeModeNormal, false, 128, 4, 3, 64}, // n_dims < head_dim
};

// #778 (d3d12-prefill-columns.txt = 4): row and column tails of the four-column
// kernels, each quantizer, both thread widths (K 4096 and 4352 take 128
// threads). Same case names as kSelftestCases (lower-case "q4_k", not
// ggml_type_name's "q4_K"): the verifier keys every row by that name.
const SelftestCase kSelftestPrefillTailCases[] = {
    {GGML_TYPE_Q4_0, "q4_0", 5, 256, 2},  {GGML_TYPE_Q4_0, "q4_0", 5, 256, 3},
    {GGML_TYPE_Q4_0, "q4_0", 5, 256, 5},  {GGML_TYPE_Q4_0, "q4_0", 5, 256, 9},
    {GGML_TYPE_Q4_0, "q4_0", 5, 4096, 2}, {GGML_TYPE_Q4_0, "q4_0", 5, 4096, 3},
    {GGML_TYPE_Q4_0, "q4_0", 5, 4096, 5}, {GGML_TYPE_Q4_0, "q4_0", 5, 4096, 9},
    {GGML_TYPE_Q4_0, "q4_0", 5, 4352, 2}, {GGML_TYPE_Q4_0, "q4_0", 5, 4352, 3},
    {GGML_TYPE_Q4_0, "q4_0", 5, 4352, 5}, {GGML_TYPE_Q4_0, "q4_0", 5, 4352, 9},
    {GGML_TYPE_Q4_K, "q4_k", 5, 256, 2},  {GGML_TYPE_Q4_K, "q4_k", 5, 256, 3},
    {GGML_TYPE_Q4_K, "q4_k", 5, 256, 5},  {GGML_TYPE_Q4_K, "q4_k", 5, 256, 9},
    {GGML_TYPE_Q4_K, "q4_k", 5, 4096, 2}, {GGML_TYPE_Q4_K, "q4_k", 5, 4096, 3},
    {GGML_TYPE_Q4_K, "q4_k", 5, 4096, 5}, {GGML_TYPE_Q4_K, "q4_k", 5, 4096, 9},
    {GGML_TYPE_Q4_K, "q4_k", 5, 4352, 2}, {GGML_TYPE_Q4_K, "q4_k", 5, 4352, 3},
    {GGML_TYPE_Q4_K, "q4_k", 5, 4352, 5}, {GGML_TYPE_Q4_K, "q4_k", 5, 4352, 9},
    {GGML_TYPE_Q6_K, "q6_k", 5, 256, 2},  {GGML_TYPE_Q6_K, "q6_k", 5, 256, 3},
    {GGML_TYPE_Q6_K, "q6_k", 5, 256, 5},  {GGML_TYPE_Q6_K, "q6_k", 5, 256, 9},
    {GGML_TYPE_Q6_K, "q6_k", 5, 4096, 2}, {GGML_TYPE_Q6_K, "q6_k", 5, 4096, 3},
    {GGML_TYPE_Q6_K, "q6_k", 5, 4096, 5}, {GGML_TYPE_Q6_K, "q6_k", 5, 4096, 9},
    {GGML_TYPE_Q6_K, "q6_k", 5, 4352, 2}, {GGML_TYPE_Q6_K, "q6_k", 5, 4352, 3},
    {GGML_TYPE_Q6_K, "q6_k", 5, 4352, 5}, {GGML_TYPE_Q6_K, "q6_k", 5, 4352, 9},
};

// GPU q8 activation quantize (d3d12-gpu-quant.txt, ADR 0017), in place and
// staged.
const SelftestQuantCase kSelftestGpuQuantCases[] = {
    {GGML_TYPE_Q4_0, false, "quant_q8_0", 256, 4096, 3},
    {GGML_TYPE_Q4_K, false, "quant_q8_K", 256, 4096, 3},
    {GGML_TYPE_Q4_K, true, "quant_q8_K_staged", 256, 4096, 3},
};

// #753 segment (d3d12-segment.txt): per-kernel rows plus one chained graph
// (RMS_NORM -> MUL -> MUL_MAT -> ADD) proving chain-quantize keeps the layer
// in a single submission. `n` is the row width, `rows` the flattened rows.
struct SelftestSegmentCase {
    const char* name;
    int n;
    int rows;
};
const SelftestSegmentCase kSelftestSegmentCases[] = {
    {"seg_rms_norm", 2048, 3}, {"seg_rms_norm", 129, 2}, {"seg_add", 2048, 3},
    {"seg_add_bcast", 129, 4}, {"seg_mul", 2048, 3},     {"seg_swiglu", 1024, 2},
    {"seg_geglu", 1024, 2},    {"seg_chain", 2048, 2},
};

} // namespace d3d12_detail

// Random weights in [-1, 1) quantized into `q` (sized ggml_nbytes for n rows
// of k), generated a block of rows at a time. Materializing all n*k floats
// first costs 1187 MiB for the 151936x2048 get_rows case, more than an App
// designation's 1024 MB limit (uwp-constraints.md). The rng stream is consumed
// in the same order as one n*k fill and every ggml quantizer works row by row,
// so the bytes are those of the one-shot form.
void d3d12_fill_quantized_uniform(ggml_type type, int n, int k, std::mt19937& rng,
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
double d3d12_reference_rel_err(ggml_type t, const std::vector<std::uint8_t>& q,
                               std::size_t row_bytes, const std::vector<float>& x,
                               const std::vector<float>& y, int n, int k, int ncols) {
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

namespace d3d12_detail {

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
    d3d12_fill_quantized_uniform(sc.type, sc.n, sc.k, rng, q);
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
        ms.push_back(gpu().stats.last_gpu_ms);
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
    row.rel_err = d3d12_reference_rel_err(sc.type, q, w->nb[1], xf, yf, sc.n, sc.k, sc.ncols);
    row.ok = row.rel_err <= kD3d12SelftestRelTol;
    if (!row.ok)
        row.error = "mismatch vs the CPU backend (q8 vec_dot)";
    cleanup();
    return row;
}

} // namespace d3d12_detail

namespace {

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
    d3d12_fill_quantized_uniform(GGML_TYPE_Q6_K, n, k, rng, q);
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
    row.gpu_ms = gpu().stats.last_gpu_ms;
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

// GPU q8 activation quantize (d3d12-gpu-quant.txt, ADR 0017): a real MUL_MAT
// through the production path, then the q8 copy the GPU wrote into the staging
// buffer against the host twin, byte for byte. The row only passes if a
// quantize dispatch ran: with the CPU quantize the copy would match trivially.
// `staged` puts the activation in a CPU buffer, so it is copied into xq first.
// Inputs have no subnormals, so the Series S flush cannot change a byte.
D3d12SelftestRow run_quant_case(ggml_backend_t backend, const SelftestQuantCase& qc) {
    const ggml_type weight = qc.weight;
    const bool staged = qc.staged;
    const int n = qc.n, k = qc.k, ncols = qc.ncols;
    const ggml_type at = d3d12_activation_type(weight);
    D3d12SelftestRow row;
    row.type = qc.name;
    row.n = n;
    row.k = k;
    row.ncols = ncols;
    // The table's name is the row's label; it must say what was quantized.
    if (row.type != std::string(at == GGML_TYPE_Q8_K ? "quant_q8_K" : "quant_q8_0") +
                        (staged ? "_staged" : "")) {
        row.error = "case name does not match the weight's activation type";
        return row;
    }
    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx_w, weight, k, n);
    ggml_tensor* x = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, k, ncols);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(
        ctx_x, staged ? ggml_backend_cpu_buffer_type() : &kHostBuft);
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
    std::mt19937 rng(4242u + static_cast<unsigned>(at));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<std::uint8_t> q(ggml_nbytes(w));
    d3d12_fill_quantized_uniform(weight, n, k, rng, q);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    std::vector<float> xf(static_cast<std::size_t>(k) * ncols);
    for (std::size_t i = 0; i < xf.size(); ++i)
        // Ties every 97th value: a block maximum of exactly 1 and halves.
        xf[i] = i % 97 == 0 ? (i % 2 ? 1.0f : -0.5f) : uni(rng);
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
    const std::uint64_t before = gpu().stats.n_quant_dispatches;
    const bool computed = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    const bool quantized = gpu().stats.n_quant_dispatches > before;
    row.d3d12_ran = computed && quantized;
    row.gpu_ms = gpu().stats.last_gpu_ms;
    if (!row.d3d12_ran) {
        row.error = !computed ? "graph_compute failed" : "no GPU quantize dispatch ran";
        cleanup();
        return row;
    }
    const std::size_t row_bytes = ggml_row_size(at, k);
    std::vector<std::uint8_t> want(row_bytes * ncols);
    for (int c = 0; c < ncols; ++c) {
        const float* xc = xf.data() + static_cast<std::size_t>(c) * k;
        if (at == GGML_TYPE_Q8_K)
            d3d12_quantize_q8_K_emulate(xc, k, want.data() + row_bytes * c);
        else
            d3d12_quantize_q8_0_emulate(xc, k, want.data() + row_bytes * c);
    }
    // The single matmul's q8 copy is the first thing staged: offset 0.
    std::size_t mismatches = 0, first = want.size();
    {
        Gpu& g = gpu();
        std::lock_guard<std::mutex> lock(g.stats.mu);
        for (std::size_t i = 0; i < want.size(); ++i)
            if (g.scratch.xq_ptr[i] != want[i]) {
                ++mismatches;
                first = std::min(first, i);
            }
    }
    row.rel_err = static_cast<double>(mismatches) / static_cast<double>(want.size());
    row.ok = mismatches == 0;
    if (!row.ok)
        row.error = "q8 byte " + std::to_string(first) + " differs from the host twin";
    cleanup();
    return row;
}

// "cold_scratch=1" means no op has allocated the staging buffer yet: the op
// about to run is the first one to reach it, and bench-d3d12-selftest.sh gates on it.
void log_cold_scratch(const char* what) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.stats.mu);
    log_output(std::string("[xllama] d3d12be: ") + what +
               " cold_scratch=" + (g.scratch.xq ? "0" : "1") + "\n");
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

    row.gpu_ms = gpu().stats.last_gpu_ms;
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
D3d12SelftestRow run_rope_case(ggml_backend_t backend, const SelftestRopeCase& rope_case) {
    const int mode = rope_case.mode, head_dim = rope_case.head_dim, heads = rope_case.heads,
              tokens = rope_case.tokens, n_dims = rope_case.n_dims;
    const bool staged = rope_case.staged;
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
    row.gpu_ms = gpu().stats.last_gpu_ms;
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
    row.ok = ref_ok && finite && nmse <= kD3d12SelftestRopeNmseTol;
    char note[96];
    std::snprintf(note, sizeof(note), "nmse=%.3g max_abs=%.3g bit_identical=%d", nmse, max_abs,
                  identical ? 1 : 0);
    row.error = !ref_ok ? "cpu reference failed" : !finite ? "non-finite rope output" : note;
    cleanup();
    return row;
}

// #753 segment kernels against ggml-cpu. Binary ADD/MUL rows are bit-exact:
// inputs keep every operand and result normal (|x| in [0.25, 2]), so the
// Series S subnormal flush (#757) cannot engage; denormal bit-exactness of
// the algebra is host-tested. RMS_NORM, GLU and the chained graph are
// NMSE-gated (kD3d12SelftestSegmentNmseTol). The chain row additionally
// requires exactly one submission, proving chain-quantize kept the layer in
// one batch.
D3d12SelftestRow run_segment_case(ggml_backend_t backend, const SelftestSegmentCase& seg_case) {
    const std::string name = seg_case.name;
    const int n = seg_case.n, rows = seg_case.rows;
    const bool binary = name == "seg_add" || name == "seg_add_bcast" || name == "seg_mul";
    const bool chain = name == "seg_chain";
    D3d12SelftestRow row;
    row.type = name;
    row.n = n;
    row.k = 0;
    row.ncols = rows;

    ggml_init_params ip = {};
    ip.mem_size = 24 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    ggml_gallocr_t galloc = nullptr;
    ggml_backend_buffer_t xbuf = nullptr, wbuf = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_free(ctx_x);
    };
    if (!ctx_x || !ctx_w || !ctx_g) {
        row.error = "context allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(7777u + static_cast<unsigned>(n * 131 + rows * 17 + name.size()));
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    std::uniform_real_distribution<float> mag(0.25f, 2.f);
    const auto fill = [&](std::vector<float>& v) {
        for (float& e : v)
            e = binary ? (uni(rng) < 0 ? -mag(rng) : mag(rng)) : uni(rng);
    };

    const int x_width = name == "seg_swiglu" ? 2 * n : n;
    ggml_tensor* x = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, x_width, rows);
    ggml_tensor* b = nullptr;
    ggml_tensor* gamma = nullptr;
    ggml_tensor* weight = nullptr;
    ggml_tensor* residual = nullptr;
    if (name == "seg_add")
        b = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, n, rows);
    else if (name == "seg_add_bcast")
        b = ggml_new_tensor_1d(ctx_x, GGML_TYPE_F32, n);
    else if (name == "seg_geglu")
        b = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, n, rows);
    else if (name == "seg_mul" || chain)
        gamma = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, n);
    if (chain) {
        weight = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_0, n, 256);
        residual = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, 256, rows);
    }
    xbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_x, &kHostBuft);
    if (gamma || weight)
        wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    if (!xbuf || ((gamma || weight) && !wbuf)) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::vector<float> xf(static_cast<std::size_t>(x_width) * rows), bf, gf, rf;
    fill(xf);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
    if (b) {
        bf.assign(static_cast<std::size_t>(ggml_nelements(b)), 0.f);
        fill(bf);
        ggml_backend_tensor_set(b, bf.data(), 0, bf.size() * sizeof(float));
    }
    if (gamma) {
        gf.assign(static_cast<std::size_t>(n), 0.f);
        fill(gf);
        ggml_backend_tensor_set(gamma, gf.data(), 0, gf.size() * sizeof(float));
    }
    std::vector<std::uint8_t> qbytes;
    if (chain) {
        d3d12_fill_quantized_uniform(GGML_TYPE_Q4_0, 256, n, rng, qbytes);
        ggml_backend_tensor_set(weight, qbytes.data(), 0, qbytes.size());
        rf.assign(static_cast<std::size_t>(256) * rows, 0.f);
        fill(rf);
        ggml_backend_tensor_set(residual, rf.data(), 0, rf.size() * sizeof(float));
    }

    const auto build = [&](ggml_context* c, ggml_tensor* cx, ggml_tensor* cb, ggml_tensor* cg,
                           ggml_tensor* cw, ggml_tensor* cr) {
        if (name == "seg_rms_norm")
            return n == 129 ? ggml_rms_norm_inplace(c, cx, 1e-6f) : ggml_rms_norm(c, cx, 1e-6f);
        if (name == "seg_add" || name == "seg_add_bcast")
            return ggml_add(c, cx, cb);
        if (name == "seg_mul")
            return ggml_mul(c, cx, cg);
        if (name == "seg_swiglu")
            return ggml_swiglu(c, cx);
        if (name == "seg_geglu")
            return ggml_geglu_split(c, cx, cb);
        ggml_tensor* m = ggml_mul(c, ggml_rms_norm(c, cx, 1e-6f), cg);
        return ggml_add(c, ggml_mul_mat(c, cw, m), cr);
    };
    ggml_tensor* y = build(ctx_g, x, b, gamma, weight, residual);
    ggml_cgraph* graph = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(graph, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    const auto counts = [&] {
        std::lock_guard<std::mutex> lock(gpu().stats.mu);
        return std::make_pair(gpu().stats.phase.submissions, gpu().stats.phase.dispatches);
    };
    const auto before = counts();
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    const auto after = counts();
    if (!row.d3d12_ran) {
        row.error = "graph_compute failed";
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().stats.last_gpu_ms;
    const std::size_t count = static_cast<std::size_t>(ggml_nelements(y));
    std::vector<float> got(count);
    ggml_backend_tensor_get(y, got.data(), 0, count * sizeof(float));
    const auto submissions = after.first - before.first, dispatches = after.second - before.second;
    if (chain)
        log_output("[xllama] d3d12be: segment chain submissions=" + std::to_string(submissions) +
                   " dispatches=" + std::to_string(dispatches) + "\n");

    ggml_init_params rp = {};
    rp.mem_size = (xf.size() + bf.size() + gf.size() + rf.size() + count) * sizeof(float) * 2 +
                  qbytes.size() + (4u << 20);
    ggml_context* rc = ggml_init(rp);
    if (!rc) {
        row.error = "reference context allocation failed";
        cleanup();
        return row;
    }
    ggml_tensor* rx = ggml_new_tensor_2d(rc, GGML_TYPE_F32, x_width, rows);
    std::memcpy(rx->data, xf.data(), xf.size() * sizeof(float));
    ggml_tensor* rb = nullptr;
    if (b) {
        rb = ggml_new_tensor_2d(rc, GGML_TYPE_F32, b->ne[0], b->ne[1]);
        std::memcpy(rb->data, bf.data(), bf.size() * sizeof(float));
    }
    ggml_tensor* rg = nullptr;
    if (gamma) {
        rg = ggml_new_tensor_1d(rc, GGML_TYPE_F32, n);
        std::memcpy(rg->data, gf.data(), gf.size() * sizeof(float));
    }
    ggml_tensor* rw = nullptr;
    ggml_tensor* rr = nullptr;
    if (chain) {
        rw = ggml_new_tensor_2d(rc, GGML_TYPE_Q4_0, n, 256);
        std::memcpy(rw->data, qbytes.data(), qbytes.size());
        rr = ggml_new_tensor_2d(rc, GGML_TYPE_F32, 256, rows);
        std::memcpy(rr->data, rf.data(), rf.size() * sizeof(float));
    }
    ggml_tensor* ry = build(rc, rx, rb, rg, rw, rr);
    ggml_cgraph* rgraph = ggml_new_graph(rc);
    ggml_build_forward_expand(rgraph, ry);
    const bool ref_ok = ggml_graph_compute_with_ctx(rc, rgraph, 1) == GGML_STATUS_SUCCESS;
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
    const bool chained = !chain || (submissions == 1 && dispatches >= 5);
    row.rel_err = binary && identical ? 0.0 : nmse;
    row.ok =
        ref_ok && finite && chained && (binary ? identical : nmse <= kD3d12SelftestSegmentNmseTol);
    char note[128];
    std::snprintf(note, sizeof(note), "nmse=%.3g max_abs=%.3g bit_identical=%d", nmse, max_abs,
                  identical ? 1 : 0);
    row.error = !ref_ok    ? "cpu reference failed"
                : !finite  ? "non-finite segment output"
                : !chained ? "segment chain left one submission"
                           : note;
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
        std::lock_guard<std::mutex> lock(g.stats.mu);
        return std::make_pair(g.stats.phase.submissions, g.stats.phase.dispatches);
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
        r.error = gpu().init.error.empty() ? "d3d12 backend unavailable" : gpu().init.error;
        out->push_back(std::move(r));
        return;
    }
    if (gpu().options.bias_add)
        out->push_back(run_bias_add_case(backend));
    // The first ROPE of the process, before any matmul has allocated the staging
    // buffer: its cos/sin table is the first thing staged there.
    if (gpu().options.rope) {
        log_cold_scratch("rope");
        out->push_back(run_rope_case(backend, kSelftestRopeCases[0]));
    }
    for (const auto& sc : kSelftestCases) {
        if (!d3d12_optional_mmv_ready(sc.type, gpu().pipelines.optional_mmv))
            continue;
        out->push_back(run_case(backend, sc));
    }
    if (gpu().options.prefill_columns == 4)
        for (const auto& tail : kSelftestPrefillTailCases)
            out->push_back(run_case(backend, tail));
    if (gpu().options.gpu_quant)
        for (const auto& qc : kSelftestGpuQuantCases)
            out->push_back(run_quant_case(backend, qc));
    if (gpu().options.segment)
        for (const auto& seg : kSelftestSegmentCases)
            out->push_back(run_segment_case(backend, seg));
    for (const auto& gr : kSelftestGetRowsCases)
        out->push_back(run_get_rows_case(backend, gr.n, gr.k));
    // The first ROPE row ran before the matmul cases, above.
    if (gpu().options.rope)
        for (std::size_t i = 1; i < std::size(kSelftestRopeCases); ++i)
            out->push_back(run_rope_case(backend, kSelftestRopeCases[i]));
    if (gpu().options.bias_add) {
        log_output("[xllama] d3d12be: activation cache graph cases\n");
        out->push_back(run_d3d12_cache_graphs(backend));
    }
    ggml_backend_free(backend);
}

} // namespace xllama

    #endif // _WIN32

#endif // XLLAMA_USE_LLAMA
