// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// ggml backend "d3d12" — GGUF GPU decode D2 (docs/gguf-gpu-decode.md).
//
// A GPU-type ggml device, registered at runtime, that runs MUL_MAT with
// Q4_0 / Q4_K / Q6_K / Q5_K / IQ4_XS / IQ3_XXS weights, GET_ROWS from a Q6_K
// weight, the F32 bias ADD after a projection and (opt-in) plain F32 ROPE on
// our D3D12 compute shaders; matmul inputs are quantized to q8 on the CPU
// first, exactly as the CPU backend does.
// Two buffer types:
//   D3D12_Weights  DEFAULT heap, holds matmul weights (exposed as an extra buft)
//   D3D12_Host     CUSTOM WRITE_BACK heap, is_host — the device default buft, so
//                  the scheduler's activations are CPU-visible: CPU<->GPU copies
//                  are memcpy and the CPU reads results in place.
// supports_op accepts an op only when its weight already lives in
// D3D12_Weights, which steers llama.cpp's per-weight buft probe past the host
// buft; every other op and weight falls back to the CPU.
//
// This header is WinRT- and D3D12-free: the pure rules below are host-tested on
// Linux, where ggml_d3d12_register() returns false.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "xllama/d3d12_capabilities.h"
#include "xllama/d3d12_submission.h"

namespace xllama {

// Rows per thread group and threads per group of every mmv kernel
// (shaders/ggml_d3d12_mmv_*.hlsl).
inline constexpr int kD3d12MmvRows = 4;
// Threads per group: 64 or 128, chosen per matmul by d3d12_mm_threads(). 16
// threads share one 256-element chunk, so threads/16 chunks are in flight.
inline constexpr int kD3d12MmvThreadsShort = 64;
inline constexpr int kD3d12MmvThreadsLong = 128;
inline constexpr int kD3d12LongKChunks = 16; // K >= 4096 → 128 threads
// Every kernel walks K in 256-element chunks (one Q4_K/Q6_K super-block, eight
// Q4_0 blocks).
inline constexpr int kD3d12Chunk = 256;
inline constexpr std::uint32_t kD3d12MaxGroups = 65535;

// Weight types the backend runs when their pipelines exist.
bool d3d12_weight_type_supported(ggml_type t);

// PSO slots 0–2 (Q4_0, Q4_K, Q6_K) are required at backend init. Slots 3–5
// (Q5_K, IQ4_XS, IQ3_XXS) are optional: one failed CreateComputePipelineState
// leaves that type on the CPU and keeps the rest of the backend.
inline constexpr unsigned kD3d12OptionalMmvQ5K = 1u << 0;
inline constexpr unsigned kD3d12OptionalMmvIq4Xs = 1u << 1;
inline constexpr unsigned kD3d12OptionalMmvIq3Xxs = 1u << 2;
inline constexpr unsigned kD3d12OptionalMmvAll =
    kD3d12OptionalMmvQ5K | kD3d12OptionalMmvIq4Xs | kD3d12OptionalMmvIq3Xxs;

inline unsigned d3d12_optional_mmv_bit(ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q5_K:
        return kD3d12OptionalMmvQ5K;
    case GGML_TYPE_IQ4_XS:
        return kD3d12OptionalMmvIq4Xs;
    case GGML_TYPE_IQ3_XXS:
        return kD3d12OptionalMmvIq3Xxs;
    default:
        return 0;
    }
}

inline bool d3d12_optional_mmv_ready(ggml_type t, unsigned ready) {
    const unsigned bit = d3d12_optional_mmv_bit(t);
    return bit == 0 || (ready & bit) != 0;
}

// 3×256 IQ3_XXS is a 98-byte unaligned-row correctness case. Packed GB/s is
// launch-overhead dominated, so the decode speed gate skips it.
inline bool d3d12_selftest_speed_gated(std::string_view type, int n, int k, int ncols) {
    if (ncols != 1)
        return false;
    return !(type == "iq3_xxs" && n == 3 && k == 256);
}

// Packed decode GB/s floors. scripts/verify-d3d12-selftest.py reads them, the
// tolerances below and d3d12_selftest_speed_gated from this header
// (scripts/d3d12_selftest_contract.py): keep each constant on one line.
// Q4 / Q5 / Q6 / IQ4_XS stay at the STREAM-class 100 GB/s kill. IQ3_XXS
// decodes a 256-entry grid per nibble, so it is compute-bound: the 55 GB/s
// floor is measured, not a target. It is derived from the committed Series S
// receipt bench/results/d3d12-selftest-151804d-20261124.csv (IQ3_XXS 2048×2048
// = 61.89 GB/s packed at 151804d), with about 11% margin for run-to-run
// variance (two pre-optimisation runs differed by about 1–2%) and for
// thermal/clock noise. A kernel regression below 55 GB/s fails. These floors
// are a gate, not a product speed claim.
inline constexpr double kD3d12SelftestDecodeMinGbs = 100.0;
inline constexpr double kD3d12SelftestIq3XxsDecodeMinGbs = 55.0;

inline double d3d12_selftest_decode_min_gbs(std::string_view type) {
    if (type == "iq3_xxs")
        return kD3d12SelftestIq3XxsDecodeMinGbs;
    return kD3d12SelftestDecodeMinGbs;
}

// What supports_op sees, as plain data (no ggml_tensor needed in tests).
struct D3d12MatmulDesc {
    ggml_type src0_type = GGML_TYPE_F32;
    std::int64_t ne00 = 0, ne01 = 0, ne02 = 1, ne03 = 1; // weight [K, N]
    std::int64_t ne10 = 0, ne11 = 0, ne12 = 1, ne13 = 1; // activations [K, M]
    ggml_type src1_type = GGML_TYPE_F32;
    ggml_type dst_type = GGML_TYPE_F32;
    bool src0_contiguous = true;
    bool src1_contiguous = true;
    bool src0_in_weight_buffer = false; // weight lives in a D3D12_Weights buffer
};

// The MUL_MAT rules of supports_op. `optional_ready` is the mask of optional
// MMV pipelines that created (kD3d12OptionalMmvAll when every shader loaded).
bool d3d12_mm_supported(const D3d12MatmulDesc& d, unsigned optional_ready = kD3d12OptionalMmvAll);

struct D3d12Dispatch {
    std::uint32_t groups_x = 0; // ceil(N / kD3d12MmvRows)
    std::uint32_t groups_y = 0; // ceil(columns / tile width); 0: nothing to run
    bool ok = false;            // within the 65535 group limit
};

// The shipping kernels take one column per group. The opt-in four-column
// prefill kernels (#778) take 4; other tile widths are rejected.
D3d12Dispatch d3d12_mm_dispatch(std::int64_t n, std::int64_t ncols, int columns_per_group = 1);

// d3d12-prefill-columns.txt: only an explicit "4" (surrounding whitespace
// allowed) enables the four-column prefill experiment. Anything else is 1.
int d3d12_prefill_columns(std::string_view config);

// What the backend is asked to enable beyond its shipping kernels. Each field
// is one opt-in; the default is the shipping configuration.
struct D3d12BackendOptions {
    bool rope = false;            // d3d12-rope.txt = 1
    bool bias_add = false;        // d3d12-bias-add.txt = 1
    bool gpu_quant = false;       // d3d12-gpu-quant.txt = 1 (ADR 0017)
    bool dispatch_timing = false; // d3d12-dispatch-timing.txt = 1 (#421)
    int prefill_columns = 1;      // d3d12-prefill-columns.txt = 4 (#778)
    // d3d12-segment.txt = 1 (#753): the GPU-resident layer segment. Its
    // kernels arrive one PR at a time; each one takes effect only with this on.
    bool segment = false;
};

// The options a set of knob files asks for: `read(name)` returns the text of
// one LocalState knob file, empty when it is absent. This is the one list of
// the backend's knob files and of how each is parsed; it asks for each name
// once.
D3d12BackendOptions
d3d12_backend_options_from(const std::function<std::string(const char* name)>& read);

// The same, from LocalState (local_knob.h). What the backend starts with unless
// a caller that owns the device supplies options (ggml_d3d12_set_options in
// src/bridge/ggml_d3d12_internal.h).
D3d12BackendOptions read_d3d12_backend_options();

// Tile width of one MUL_MAT: 4 only with the experiment on, a prefill batch
// (ncols > 1) and a weight type that has a four-column kernel (Q4_0, Q4_K,
// Q6_K). Decode and every other type keep the single-column kernel.
int d3d12_mm_columns_per_group(ggml_type weight, std::int64_t ncols, int prefill_columns);

// Kernel width for a K: 128 threads (8 chunks in flight) once K has at least
// kD3d12LongKChunks chunks, else 64 — measured both ways in D2a runs 1 and 2.
int d3d12_mm_threads(std::int64_t k);

// Activations go to the GPU the way the CPU backend feeds its own vec_dot:
// quantized by ggml's from_float of the weight's vec_dot type (Q4_0 → q8_0,
// Q4_K / Q5_K / Q6_K / IQ4_XS / IQ3_XXS → q8_K), one row of ggml blocks per
// column. The kernels then
// sum integers exactly, so GPU and CPU differ only in float summation order
// (#312: f32 activations changed greedy text).
ggml_type d3d12_activation_type(ggml_type weight);
void d3d12_quantize_activations(ggml_type weight, const float* x, std::size_t x_stride, int k,
                                int ncols, std::uint8_t* out);

// GPU activation quantize (opt-in, d3d12-gpu-quant.txt, ADR 0017): the same
// blocks as d3d12_quantize_activations, written on the GPU by
// shaders/ggml_d3d12_quantize_q8.hlsl. q8_0 runs one thread per pair of blocks,
// so K must be a multiple of 64; q8_K one 32-thread group per block, K a
// multiple of 256. Every d3d12 MUL_MAT has K % 256 == 0 (d3d12_mm_supported).
inline constexpr int kD3d12QuantQ80Threads = 64;
inline constexpr int kD3d12QuantQ8KThreads = 32;

struct D3d12QuantDispatch {
    std::uint32_t nblocks = 0;  // ggml blocks per column
    std::uint32_t units = 0;    // q8_0: block pairs per column; q8_K: blocks
    std::uint32_t groups_x = 0; // thread groups per column
    std::uint32_t groups_y = 0; // columns; 0: nothing to run
    bool ok = false;            // a supported type and shape within the group limit
};

// Whether a matmul input of `ncols` columns takes the GPU quantize when the
// knob is on: prefill batches only (ncols > 1). Measured on Series S
// (2026-12-01, package 1.12.0.3361): one quantize dispatch plus its barrier adds
// about 11 us (q8_K) to 36-49 us (q8_0) to a decode submission, more than the
// CPU quantize of one column costs, while a 512-column batch takes 65-114 us on
// the GPU against milliseconds on the CPU. Decode keeps the CPU quantize until
// the quantize lets a batch drop its flush.
inline bool d3d12_gpu_quant_applies(std::int64_t ncols) {
    return ncols > 1;
}

// The dispatch for `ncols` columns of `k` floats quantized to `activation`
// (GGML_TYPE_Q8_0 or GGML_TYPE_Q8_K); ok is false for anything else.
D3d12QuantDispatch d3d12_quant_dispatch(ggml_type activation, std::int64_t k, std::int64_t ncols);

// Host emulation of the shaders' per-thread lane mapping, unaligned loads and
// algebra, on activations quantized as above: y[c*y_stride + r] ≈ W[r,:] · x_c.
// `w` holds N rows of `w_row_bytes` packed ggml blocks. Tests and the console
// selftest compare against the CPU backend's vec_dot.
void d3d12_mmv_emulate(ggml_type t, const std::uint8_t* w, std::size_t w_row_bytes, const float* x,
                       std::size_t x_stride, float* y, std::size_t y_stride, int n, int k,
                       int ncols);

// --- GET_ROWS on a weight in D3D12_Weights (#309) ---
// A tied model reuses token_embd as the lm_head; llama.cpp then keeps the
// input copy on the CPU and duplicates the tensor into D3D12_Weights. With
// GET_ROWS on the GPU the embedding can live in D3D12_Weights once.

// Embedding types the GET_ROWS kernel dequantizes (the catalogue's tied
// embeddings are Q6_K: Coder-3B, LFM2.5-1.2B, LFM2.5-350M).
bool d3d12_get_rows_type_supported(ggml_type t);

struct D3d12GetRowsDesc {
    ggml_type src0_type = GGML_TYPE_F32;
    std::int64_t ne00 = 0, ne01 = 0, ne02 = 1, ne03 = 1; // weight [K, rows]
    ggml_type src1_type = GGML_TYPE_I32;
    std::int64_t ne10 = 0, ne11 = 1, ne12 = 1; // row ids
    ggml_type dst_type = GGML_TYPE_F32;
    bool src0_contiguous = true;
    bool src1_contiguous = true; // ids are staged with one memcpy
    bool src0_in_weight_buffer = false;
};

bool d3d12_get_rows_supported(const D3d12GetRowsDesc& d);

// Host emulation of shaders/ggml_d3d12_get_rows_q6_k.hlsl: y[i*y_stride + j] =
// dequantized W[ids[i], j]. Tests compare it with ggml's to_float bit for bit.
void d3d12_get_rows_emulate(ggml_type t, const std::uint8_t* w, std::size_t w_row_bytes,
                            const std::int32_t* ids, int n_ids, int k, float* y,
                            std::size_t y_stride);

// Whether llama_gpu.h places a model's token_embd in D3D12_Weights: only a
// tied embedding (no output.weight) of a type GET_ROWS supports, so the one
// copy serves both the input lookup and the lm_head.
bool d3d12_place_tied_embedding(ggml_type embd_type, bool has_output_weight);

// --- Bias ADD on a weight in D3D12_Weights ---
// build_qkv and build_ffn add an F32 bias right after a projection. On the CPU
// each such ADD cuts the scheduler's split, so a model with q/k/v biases
// (Qwen2.5) pays one submission per projection instead of one for all three.
// Only the bias form runs here: src1 a 1-D F32 weight in D3D12_Weights added to
// every column of a 2-D F32 activation. Residual adds (two activations) stay on
// the CPU. fp32 add is correctly rounded on D3D12 (D3D11.3 spec §3.1.3.1) and
// the shader preserves denormals, so the GPU result matches the CPU bit for bit.

inline constexpr int kD3d12AddThreads = 256; // threads per group of the ADD kernel

struct D3d12AddDesc {
    ggml_type src0_type = GGML_TYPE_F32;
    std::int64_t ne00 = 0, ne01 = 0, ne02 = 1, ne03 = 1; // activations [N, M]
    ggml_type src1_type = GGML_TYPE_F32;
    std::int64_t ne10 = 0, ne11 = 1, ne12 = 1, ne13 = 1; // bias [N]
    ggml_type dst_type = GGML_TYPE_F32;
    bool src0_rows_contiguous = true; // nb00 == sizeof(float)
    bool src1_contiguous = true;
    bool src1_in_weight_buffer = false; // bias lives in a D3D12_Weights buffer
};

bool d3d12_add_supported(const D3d12AddDesc& d);
// Also check the allocated owners of views, placement and the shader's F32 indices.
bool d3d12_add_supported(const ggml_tensor* op, ggml_backend_buffer_type_t weights_buft,
                         ggml_backend_buffer_type_t host_buft);

// --- ROPE on an F32 activation ---
// build_qkv rotates Q and K right after the bias ADD. On the CPU each ROPE cuts
// the scheduler's split, so q/k/v end up in two submissions. Here ROPE runs in
// the same submission as the projections. Only the plain form is placed: F32
// contiguous src0/dst of one shape, I32 positions (one per token), no
// freq_factors, no YaRN (ext_factor == 0), mode NORMAL or NEOX, n_offs == 0.
// Everything else stays on the CPU.
// The cos/sin table is computed on the CPU with the ggml-cpu formulas
// (rope_yarn, ggml_rope_cache_init) and read by the shader: sinf/cosf/powf on
// the GPU are not bit-exact against libm, the table costs n_dims/2 pairs per token.

inline constexpr int kD3d12RopeThreads = 128; // threads per group of the ROPE kernel
inline constexpr int kD3d12RopeModeNormal = 0;
inline constexpr int kD3d12RopeModeNeox = 2;
static_assert(kD3d12RopeModeNormal == GGML_ROPE_TYPE_NORMAL &&
                  kD3d12RopeModeNeox == GGML_ROPE_TYPE_NEOX,
              "ROPE mode values must match ggml.h");

struct D3d12RopeDesc {
    ggml_type src0_type = GGML_TYPE_F32;
    std::int64_t ne0 = 0, ne1 = 1, ne2 = 1, ne3 = 1; // [head_dim, heads, tokens, batch]
    ggml_type dst_type = GGML_TYPE_F32;
    bool same_shape = true; // dst has src0's shape
    bool src0_contiguous = true;
    bool dst_contiguous = true;
    // D3D12_Weights has no UAV flag, and the kernel binds src0 as a UAV: a
    // weight-buffer activation is refused (D3D12_Host and other host buffers
    // are fine; the latter are staged).
    bool src0_in_weight_buffer = false;
    // The compute path reads the positions, and an input outside D3D12_Host,
    // through the CPU: one already in a buffer that is not host-visible when
    // supports_op runs is refused here instead of reaching its asserts.
    bool src0_in_non_host_buffer = false;
    bool pos_in_non_host_buffer = false;
    ggml_type pos_type = GGML_TYPE_I32;
    std::int64_t ne_pos = 0; // positions
    bool has_freq_factors = false;
    int mode = kD3d12RopeModeNeox;
    int n_dims = 0;
    int n_offs = 0;
    float ext_factor = 0.0f;
};

bool d3d12_rope_supported(const D3d12RopeDesc& d);

// Threads along the x-dimension of a ROPE dispatch: the rotated pairs or the
// copied tail of a row, whichever is longer.
inline std::int64_t d3d12_rope_span(std::int64_t n_dims, std::int64_t ne0) {
    return n_dims / 2 > ne0 - n_dims ? n_dims / 2 : ne0 - n_dims;
}

struct D3d12RopeParams {
    int n_dims = 0;
    float freq_base = 10000.0f;
    float freq_scale = 1.0f;
    float attn_factor = 1.0f;
};

// Fill `table` (2 * n_dims / 2 floats: cos, sin per rotated pair) for one
// position, as ggml_rope_cache_init does with ext_factor == 0.
void d3d12_rope_cache(const D3d12RopeParams& p, std::int32_t pos, float* table);

// Host emulation of shaders/ggml_d3d12_rope_f32.hlsl over a dense [ne0, rows,
// tokens] activation (tests): x/y have ne0 * rows * tokens floats.
void d3d12_rope_emulate(const D3d12RopeParams& p, int mode, std::int64_t ne0, std::int64_t rows,
                        std::int64_t tokens, const std::int32_t* pos, const float* x, float* y);

// --- Segment small ops (#753, d3d12-segment.txt) ---
// RMS_NORM, ADD/MUL and GLU SWIGLU/GEGLU on F32 activations, so a layer's
// matmuls and the elementwise ops between them share one submission (the C0
// chain: attn_output->ADD->RMS_NORM->MUL->gate/up->SWIGLU->down->ADD->
// RMS_NORM->MUL->q/k/v->bias->ROPE; SET_ROWS/CPY KV and FLASH_ATTN_EXT stay
// on the CPU under C0). Every tensor is F32 with rows of ne0 floats at one
// stride (dims 1..3 flatten into rows); B of ADD/MUL is one row (broadcast
// over all rows) or A's shape, and may be a D3D12_Weights tensor (the
// RMSNorm gamma MUL). Partial broadcasts fall back to the CPU. The binary
// kernel is one precise fp32 op compiled with -denorm preserve: bit-equal
// with ggml-cpu for equal inputs. RMSNorm sums in fp32 (ggml-cpu in double)
// and GLU uses the GPU exp/tanh: close to, not bit-equal with, the CPU, and
// judged by the per-op float64 gates (NMSE <= 1e-7 class, ADR-0010 part 1).
// The knob is off by default; knob-off placement is byte-identical to main.

inline constexpr int kD3d12NormThreads = 256; // threads per group of the RMS_NORM kernel

// The segment rules of supports_op, buffer placement included: dst in the
// host buft (or unallocated yet), A in a host buffer (or unallocated), B
// likewise or in the weights buft (ADD/MUL only). Also checks view
// alignment, the strided extent against the owner and the shader's uint32
// indices (the add_view_addressable discipline, flattened over rows).
bool d3d12_segment_supported(const ggml_tensor* op, ggml_backend_buffer_type_t weights_buft,
                             ggml_backend_buffer_type_t host_buft);

// Host emulation of shaders/ggml_d3d12_rms_norm_f32.hlsl over `rows` rows of
// `n` floats: the 256-thread strided fp32 partial sums and their tree
// reduction, then y = x / sqrt(mean(x^2) + eps) in fp32. Tests compare
// against a float64 reference.
void d3d12_rms_norm_emulate(const float* x, std::size_t x_stride, float* y, std::size_t y_stride,
                            int n, int rows, float eps);

// Host emulation of shaders/ggml_d3d12_binary_f32.hlsl: y[r][i] =
// a[r][i] (+|*) b[(r % b_rows)][i], one precise fp32 op per element.
void d3d12_binary_emulate(bool is_mul, const float* a, std::size_t a_stride, const float* b,
                          std::size_t b_stride, int b_rows, float* y, std::size_t y_stride, int n,
                          int rows);

// Host emulation of shaders/ggml_d3d12_swiglu_f32.hlsl: y = act(a) * b with
// act = silu (SWIGLU) or the tanh-form gelu (GEGLU), ggml's constants. The
// host expf/tanhf stand in for the GPU's approximate ones: the emulation
// judges the algebra against float64, the WARP fixtures judge the GPU
// approximations.
void d3d12_glu_emulate(bool geglu, const float* a, std::size_t a_stride, const float* b,
                       std::size_t b_stride, float* y, std::size_t y_stride, int n, int rows);

// The D3D12_Weights buffer type, for llama's tensor_buft_overrides. Null
// until ggml_d3d12_register() succeeds (always on non-Windows).
ggml_backend_buffer_type_t ggml_d3d12_weights_buft();

// --- Attributable request counters (#421) ---

// Backend activity between two ggml_d3d12_take_stats() calls. The caller
// brackets a phase (prompt prefill, then decode) by taking once before and
// once after it. Times are measured on the CPU around each step, except
// gpu_ms, which sums GPU timestamp pairs (start/end of each submission) and is
// only meaningful when every submission had a valid pair: gpu_time_valid().
// No field derives CPU compute time from wall minus GPU time.
// --- Per-dispatch GPU timing (#421), opt-in ---
// With LocalState\d3d12-dispatch-timing.txt = "1" when the backend starts,
// every dispatch is followed by a UAV barrier and a GPU timestamp, so each
// dispatch's GPU time can be attributed to its kind below and to a layer
// derived from the weight or graph-node name. Nodes with no layer go in the
// explicit `unattributed` bucket. The barriers serialise dispatches that
// could otherwise overlap: that changes what is measured, so read absolute
// times only next to a run without the knob. Off, the backend path allocates
// and logs nothing extra.

// "1" (surrounding whitespace allowed) enables a LocalState flag file.
bool d3d12_flag_enabled(std::string_view config);

// Column classes of a dispatch: "1" (decode), "2-63", "64-511", "512+".
const char* d3d12_cols_class(std::int64_t ncols);

struct D3d12DispatchKind {
    std::string op;            // "mul_mat" | "get_rows" | "add" | "rope" | "quantize"
    std::string type;          // weight type name, e.g. "q4_0"; q8_0 / q8_K for "quantize"
    int threads = 0;           // 64 | 128 for mul_mat, kD3d12AddThreads for add, 0 for get_rows
    int columns_per_group = 1; // kernel variant (the single-column kernel is 1)
    std::string cols;          // d3d12_cols_class(ncols)
    bool operator==(const D3d12DispatchKind& o) const {
        return op == o.op && type == o.type && threads == o.threads &&
               columns_per_group == o.columns_per_group && cols == o.cols;
    }
};

struct D3d12DispatchRow {
    D3d12DispatchKind kind;
    std::uint64_t count = 0;
    double gpu_ms = 0.0;
    double weight_bytes = 0.0; // packed weight bytes the dispatches address
    std::uint64_t columns = 0; // activation columns (rows fetched for GET_ROWS)
};

class D3d12DispatchProfile {
  public:
    void add(const D3d12DispatchKind& kind, double gpu_ms, double weight_bytes, std::int64_t ncols);
    // A dispatch with an unavailable or non-increasing timestamp pair.
    void note_missing() {
        ++missing_;
    }
    std::uint64_t missing() const {
        return missing_;
    }
    bool empty() const {
        return rows_.empty() && missing_ == 0;
    }
    const std::vector<D3d12DispatchRow>& rows() const {
        return rows_;
    }
    // Rows by descending GPU time, ties in insertion order.
    std::vector<D3d12DispatchRow> sorted() const;

  private:
    std::vector<D3d12DispatchRow> rows_;
    std::uint64_t missing_ = 0;
};

// One "[xllama] d3d12-dispatch ..." line per kind, by descending GPU time, and
// a closing summary line with the number of untimed dispatches. Empty when
// the profile is empty (the knob is off or nothing ran).
std::string format_d3d12_dispatch_profile(const char* phase, const D3d12DispatchProfile& p);

// Label written for a missing layer index: nodes with no `blk.N` / `*-N`.
inline constexpr const char* kD3d12UnattributedLayer = "unattributed";

// Layer index from a GGUF tensor name or a llama.cpp graph node. Strips a
// scheduler wrap (`D3D12#blk.0.attn_q.weight#0`). Prefers `blk.<n>`; otherwise
// a trailing `-<n>` (`Qcur-0`, `l_out-15`). nullopt → unattributed. Never
// invents an index for `token_embd.weight`, `output.weight`, or similar.
std::optional<int> d3d12_layer_from_name(std::string_view name);
// Weight name first, then the graph node. nullopt if neither has a layer.
std::optional<int> d3d12_layer_from_names(std::string_view tensor_name, std::string_view node_name);
// "unattributed" or the decimal index. Host-tested so the log line stays stable.
std::string d3d12_layer_label(std::optional<int> layer);

// Aggregation key: one transformer layer (or unattributed) × one op.
struct D3d12LayerKey {
    std::optional<int> layer; // nullopt = unattributed
    std::string op;           // "mul_mat" | "get_rows" | "add" | "rope" | "quantize"
    bool operator==(const D3d12LayerKey& o) const {
        return layer == o.layer && op == o.op;
    }
};

struct D3d12LayerRow {
    D3d12LayerKey key;
    std::uint64_t count = 0;        // dispatches in this bucket
    std::uint64_t gpu_timed = 0;    // dispatches with an increasing timestamp pair
    std::uint64_t gpu_missing = 0;  // pair missing or not increasing
    std::uint64_t wait_timed = 0;   // dispatches whose submission had exec_wait and GPU timestamps
    std::uint64_t wait_missing = 0; // wait not reported: that submission's GPU timestamps missing
    double gpu_ms = 0.0;            // sum of valid per-dispatch GPU times; ignore if gpu_timed==0
    double wait_ms = 0.0; // sum of (exec_wait_ms − gpu_ms) shares; ignore if wait_timed==0
};

// Per phase × layer × op. gpu_ms is never filled in from wall time; wait_ms is
// never filled in when the submission's GPU timestamps are missing.
class D3d12LayerProfile {
  public:
    void add(const D3d12LayerKey& key, const std::optional<double>& gpu_ms,
             const std::optional<double>& wait_ms);
    bool empty() const {
        return rows_.empty();
    }
    const std::vector<D3d12LayerRow>& rows() const {
        return rows_;
    }
    // Layer index ascending, unattributed last; op name for ties.
    std::vector<D3d12LayerRow> sorted() const;

  private:
    std::vector<D3d12LayerRow> rows_;
};

// One "[xllama] d3d12-layer ..." line per (layer, op), then a summary. gpu_ms
// and wait_ms print as "missing" when that bucket has no valid timestamps —
// never 0. Empty when the profile is empty (knob off or nothing ran).
std::string format_d3d12_layer_profile(const char* phase, const D3d12LayerProfile& p);

// Deliver a timing (or a missing value) for every completed dispatch in an
// opted-in submission. Allocation failure skips map; Map failure returns null.
template <typename Map, typename Record>
bool d3d12_read_dispatch_times(bool requested, bool queries_recorded, std::size_t count,
                               std::uint64_t frequency, Map map, Record record) {
    if (!requested || count == 0)
        return false;
    const std::uint64_t* ticks = queries_recorded ? map() : nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        record(i, ticks ? d3d12c::timestamp_ms(ticks[i], ticks[i + 1], frequency) : std::nullopt);
    }
    return ticks != nullptr; // caller must unmap the successful readback
}

struct D3d12PhaseStats {
    std::uint64_t calls = 0;       // graph_compute calls that ran at least one op
    std::uint64_t submissions = 0; // ExecuteCommandLists + fence wait
    std::uint64_t dispatches = 0;  // MUL_MAT + GET_ROWS
    std::uint64_t ts_valid = 0;    // submissions with an increasing timestamp pair
    std::uint64_t ts_missing = 0;  // unsupported, unmapped or non-increasing pair
    double wall_ms = 0.0;          // whole graph_compute calls
    double quant_ms = 0.0;         // CPU q8 activation quantization
    double record_ms = 0.0;        // command-list reset/record/close
    double exec_wait_ms = 0.0;     // ExecuteCommandLists through fence completion
    double gpu_ms = 0.0;           // GPU timestamps; see gpu_time_valid()
    D3d12DispatchProfile dispatch; // per-dispatch timing, empty unless enabled
    D3d12LayerProfile layer;       // phase × layer × op; empty unless enabled
    // Why each graph submission was made (#753); together they equal
    // `submissions`, and one per graph_compute call that ran ops ends it.
    std::uint64_t flush_end = 0;     // the end of a graph_compute call
    std::uint64_t flush_input = 0;   // a matmul input written earlier in the same batch
    std::uint64_t flush_scratch = 0; // the staging scratch could not hold the next op
    bool gpu_time_valid() const {
        return submissions > 0 && ts_missing == 0;
    }
};

// One machine-readable log line, e.g.
// "[xllama] d3d12-phase phase=prefill calls=2 submissions=2 ... gpu_ms=12.345"
// gpu_ms is printed as "unavailable" unless gpu_time_valid().
std::string format_d3d12_phase(const char* phase, const D3d12PhaseStats& s);

// Return the counters accumulated since the previous call and reset them.
// False (and zeroed stats) when the backend is not available on this
// platform, so a missing measurement is never reported as zero activity.
bool ggml_d3d12_take_stats(D3d12PhaseStats* out);

// Register the backend with ggml (idempotent). False when D3D12 is unavailable
// (always on non-Windows). The device appears as a GPU device named "D3D12".
bool ggml_d3d12_register();

// True once a failed or timed-out submission has switched the backend off for
// the process. Never creates the device; false on non-Windows.
bool ggml_d3d12_disabled();

// --- Console selftest (d3d12be.flag) ---

D3d12DeviceCapabilities ggml_d3d12_device_capabilities();

struct D3d12SelftestRow {
    std::string type; // q4_0 | q4_k | q6_k | q5_k | iq4_xs | iq3_xxs | get_rows_q6_k | add_f32 |
                      // rope_{neox,norm}[_staged] | cache_add_q4_0
    int n = 0, k = 0, ncols = 0;
    // max |gpu - ref| / max |ref|; NMSE (sum e^2 / sum ref^2) for the rope_* rows
    double rel_err = 0.0;
    // GPU timestamp time (ms): median of 5 timed computes for the MUL_MAT rows,
    // one compute for get_rows, add and rope. cache_add_q4_0 is a correctness-only row.
    double gpu_ms = 0.0;
    double packed_gbs = 0.0;
    bool ok = false;
    bool d3d12_ran = false;
    // The failure reason; empty (written "-" in the CSV) when none. The rope_* rows carry
    // "nmse=… max_abs=… bit_identical=0|1", also when ok is true.
    std::string error;
};

// Against the CPU backend (q8 activations + ggml vec_dot): only float
// summation order may differ (#312, predeclared gate A).
inline constexpr double kD3d12SelftestRelTol = 1e-5;
// ROPE against ggml-cpu's ggml_rope_ext: normalised mean squared error (G2).
inline constexpr double kD3d12SelftestRopeNmseTol = 1e-7;
// #753 segment kernels vs ggml-cpu (ADR 0010 part 1 class): RMS_NORM, GLU and
// the chained segment graph are NMSE-gated at the same bound; the binary
// ADD/MUL rows are bit-exact (inputs keep every operand and result normal,
// so the Series S subnormal flush #757 cannot engage).
constexpr double kD3d12SelftestSegmentNmseTol = 1e-7;

const char* d3d12_selftest_csv_header();
std::string format_d3d12_selftest_row(const D3d12SelftestRow& r, const char* host_label);

// F32 ADD with DAZ+FTZ semantics: a subnormal input counts as zero of the same
// sign, and a subnormal sum becomes zero of the same sign. The Series S GPU
// applies this despite the DXIL fp32-denorm-mode=preserve attribute (#757).
float d3d12_add_f32_daz_ftz(float x, float y);

// A strided F32 view checked element by element against two references: the
// ggml-cpu result (exact) and the DAZ+FTZ one. Every float, padding included,
// must equal one of them bit for bit. `ftz` is true when at least one element
// matched only the DAZ+FTZ reference. On failure `first_mismatch` names the
// first float that matches neither ("i=… col=… elem=…|pad=… expected=0x…
// ftz=0x… got=0x…", no commas: it goes into a CSV field).
struct D3d12F32Match {
    bool ok = false;
    bool ftz = false;
    std::string first_mismatch;
};
D3d12F32Match d3d12_match_f32_exact_or_ftz(const float* actual, const float* exact,
                                           const float* ftz, std::size_t count, std::size_t stride,
                                           std::size_t offset, std::size_t width);

// Windows: run every type x shape through the backend and append rows.
// Non-Windows: one row with d3d12_ran=false.
void run_d3d12_selftest(std::vector<D3d12SelftestRow>* out);

} // namespace xllama
