// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "xllama/d3d12_quant_cache.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xllama {

#ifdef _WIN32
struct D3d12SelftestRow;
// The console and desktop WARP runner share the native readback and submission gate.
D3d12SelftestRow run_d3d12_cache_graphs(ggml_backend_t backend);
#endif

inline constexpr int kD3d12CacheTestWidth = 256;

struct D3d12CacheGraphCase {
    int offset, pitch; // In F32 elements. Each write covers two 128-element rows.
    bool same_owner;
};

inline constexpr D3d12CacheGraphCase kD3d12CacheGraphs[] = {
    {0, 128, false},   {-128, 128, false}, {128, 128, false}, {-256, 128, false},
    {256, 128, false}, {128, 192, false},  {0, 128, true},    {-128, 128, true},
    {128, 128, true},  {-256, 128, true},  {256, 128, true},  {128, 192, true},
};

inline bool d3d12_cache_case_flush_expected(D3d12CacheGraphCase scenario) {
    return scenario.same_owner || (scenario.offset < kD3d12CacheTestWidth &&
                                   scenario.offset + scenario.pitch + kD3d12CacheTestWidth / 2 > 0);
}

struct D3d12CacheReadback {
    bool dispatched = false;
    float before = 0, after_write = 0, after_host_edit = 0;
};

// Run the same ordered GGML graph on ggml-cpu in host CI and on the actual D3D12
// backend in the console selftest. Two explicit tensor owners can share an allocation.
inline std::string d3d12_check_cache_graph(ggml_backend_t backend,
                                           ggml_backend_buffer_type_t weights,
                                           ggml_backend_buffer_type_t host,
                                           D3d12CacheGraphCase scenario,
                                           D3d12CacheReadback& readback) {
    const auto [relative_offset, pitch, same_owner] = scenario;
    readback = {};
    constexpr int k = kD3d12CacheTestWidth, half = k / 2, count = 3 * k;
    const int offset = k + relative_offset; // the projected input spans [k, 2*k)
    const ggml_init_params params = {2 * ggml_graph_overhead() + 16 * ggml_tensor_overhead(),
                                     nullptr, true};
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    Context wctx(ggml_init(params), ggml_free), act(ggml_init(params), ggml_free);
    if (!wctx || !act)
        return "context allocation failed";
    auto* w = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q4_0, k, 1);
    auto* bias = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, half);
    Buffer wbuf(ggml_backend_alloc_ctx_tensors_from_buft(wctx.get(), weights),
                ggml_backend_buffer_free);
    Buffer arena(ggml_backend_buft_alloc_buffer(host, count * sizeof(float)),
                 ggml_backend_buffer_free);
    if (!wbuf || !arena)
        return "buffer allocation failed";
    auto* storage = ggml_new_tensor_1d(act.get(), GGML_TYPE_F32, count);
    auto* base = static_cast<float*>(ggml_backend_buffer_get_base(arena.get()));
    if (ggml_backend_tensor_alloc(arena.get(), storage, base) != GGML_STATUS_SUCCESS)
        return "activation binding failed";
    auto* writer_owner = storage;
    if (!same_owner) {
        writer_owner = ggml_new_tensor_1d(act.get(), GGML_TYPE_F32, pitch + half);
        if (ggml_backend_tensor_alloc(arena.get(), writer_owner, base + offset) !=
            GGML_STATUS_SUCCESS)
            return "aliased activation binding failed";
    }
    auto* x = ggml_view_1d(act.get(), storage, k, k * sizeof(float));
    auto* writer = ggml_view_2d(act.get(), writer_owner, half, 2, pitch * sizeof(float),
                                (same_owner ? offset : 0) * sizeof(float));
    auto* before = ggml_mul_mat(act.get(), w, x);
    auto* add = ggml_add_inplace(act.get(), writer, bias);
    auto* after = ggml_mul_mat(act.get(), w, x);
    auto* graph = ggml_new_graph(act.get());
    ggml_build_forward_expand(graph, before);
    ggml_build_forward_expand(graph, add);
    ggml_build_forward_expand(graph, after);
    auto* replay = ggml_new_graph(act.get());
    ggml_build_forward_expand(replay, after);
    Buffer results(ggml_backend_alloc_ctx_tensors_from_buft(act.get(), host),
                   ggml_backend_buffer_free);
    if (!results || !ggml_backend_supports_op(backend, before) ||
        !ggml_backend_supports_op(backend, add))
        return "projection or bias layout unsupported";

    std::array<float, k> ones;
    ones.fill(1.0f);
    std::vector<std::uint8_t> packed(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, ones.data(), packed.data(), 0, 1, k, nullptr);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    std::array<float, count> values;
    values.fill(127.0f);
    ggml_backend_tensor_set(bias, values.data(), 0, half * sizeof(float));
    ggml_backend_tensor_set(storage, values.data(), 0, sizeof(values));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        return "projection/add/projection graph failed";
    readback.dispatched = true;
    ggml_backend_tensor_get(before, &readback.before, 0, sizeof(float));
    ggml_backend_tensor_get(after, &readback.after_write, 0, sizeof(float));
    ggml_backend_tensor_get(storage, values.data(), 0, sizeof(values));
    float sum = 0;
    for (int i = 0; i < count; ++i) {
        const bool written = (offset <= i && i < offset + half) ||
                             (offset + pitch <= i && i < offset + pitch + half);
        const float expected = written ? 254.0f : 127.0f;
        if (values[i] != expected)
            return "in-place ADD readback differs";
        if (k <= i && i < 2 * k)
            sum += expected;
    }
    // The boundaries lie on Q8_0 blocks. All-one Q4_0 weights and each block's
    // constant 127 or 254 activation are exactly representable.
    if (readback.before != k * 127.0f || readback.after_write != sum)
        return "incorrect projection before=" + std::to_string(readback.before) +
               " after=" + std::to_string(readback.after_write) +
               " expected=" + std::to_string(sum);
    values.fill(-127.0f);
    ggml_backend_tensor_set(storage, values.data(), k * sizeof(float), k * sizeof(float));
    if (ggml_backend_graph_compute(backend, replay) != GGML_STATUS_SUCCESS)
        return "separate projection graph failed";
    ggml_backend_tensor_get(after, &readback.after_host_edit, 0, sizeof(float));
    if (readback.after_host_edit != -k * 127.0f)
        return "separate graph reused the old activation";

    // ggml-cpu supplies an executable numerical control on hosts without D3D12.
    // Check the shipping producer decision on these same allocated views there too.
    D3d12QuantCache pending;
    pending.note_write(add);
    if (pending.needs_flush(x) != d3d12_cache_case_flush_expected(scenario))
        return "incorrect producer boundary";
    pending.clear();
    return pending.needs_flush(x) ? "pending writer survived submission" : "";
}

} // namespace xllama
