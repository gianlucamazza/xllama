// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// The d3d12 ggml backend: the backend interface and graph compute.
// Built only with the llama.cpp backend (it links ggml) and only on Windows;
// elsewhere, and in the ORT-only UWP variant, this file compiles to nothing.
#ifdef XLLAMA_USE_LLAMA

    #if defined(_WIN32)

        #include "ggml_d3d12_gpu.h"
        #include "xllama/d3d12_barrier_ranges.h"
        #include "xllama/d3d12_quant_cache.h"

        #include <algorithm>
        #include <chrono>
        #include <cstdint>
        #include <cstdio>
        #include <cstring>
        #include <mutex>
        #include <optional>
        #include <vector>

namespace xllama {

namespace {

// --- Backend ---

const char* backend_name(ggml_backend_t) {
    return "D3D12";
}
void backend_free(ggml_backend_t b) {
    Gpu& g = gpu();
    {
        std::lock_guard<std::mutex> lock(g.stats.mu);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12: %llu graph_compute calls, %llu dispatches, %.1f ms wall "
                      "(%.1f ms GPU), %llu c4 dispatches\n",
                      static_cast<unsigned long long>(g.stats.n_calls),
                      static_cast<unsigned long long>(g.stats.n_dispatches), g.stats.wall_ms,
                      g.stats.gpu_ms, static_cast<unsigned long long>(g.stats.n_c4_dispatches));
        log_output(msg);
        // Its own line: the totals line above is parsed by the receipt tools.
        if (g.options.gpu_quant)
            log_output("[xllama] d3d12: " + std::to_string(g.stats.n_quant_dispatches) +
                       " gpu quantize dispatches\n");
        g.stats.n_calls = g.stats.n_dispatches = g.stats.n_c4_dispatches =
            g.stats.n_quant_dispatches = 0;
        g.stats.wall_ms = g.stats.gpu_ms = 0.0;
    }
    delete b;
}

// Grow the q8 activation scratch. Caller holds g.stats.mu and has nothing in flight.
bool ensure_xq(Gpu& g, std::size_t bytes) {
    if (bytes <= g.scratch.xq_bytes)
        return true;
    const std::size_t want = std::max<std::size_t>(bytes, std::size_t(1) << 20);
    g.scratch.xq.Reset();
    g.scratch.xq_ptr = nullptr;
    g.scratch.xq_bytes = 0;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_CUSTOM;
    hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    std::string err;
    g.scratch.xq = d3d12c::create_buffer_props(
        g.device.Get(), want, hp, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "D3D12_Xq", &err);
    void* p = nullptr;
    if (!g.scratch.xq || FAILED(g.scratch.xq->Map(0, nullptr, &p))) {
        log_output("[xllama] d3d12: q8 activation scratch allocation failed: " + err + "\n");
        Transfer::log_device_removed_once(g);
        g.scratch.xq.Reset();
        return false;
    }
    g.scratch.xq_ptr = static_cast<std::uint8_t*>(p);
    g.scratch.xq_bytes = want;
    return true;
}

// Room for `count` per-dispatch timestamps. Caller holds g.stats.mu, nothing in flight.
bool ensure_dts(Gpu& g, UINT count) {
    if (count <= g.timing.dts_cap)
        return true;
    const UINT want = std::max<UINT>(count, 256);
    g.timing.dts.Reset();
    g.timing.dts_rb.Reset();
    g.timing.dts_cap = 0;
    std::string err;
    g.timing.dts = d3d12c::create_timestamp_heap(g.device.Get(), want);
    if (!g.timing.dts)
        return false;
    g.timing.dts_rb = d3d12c::create_timestamp_readback(g.device.Get(), want, "dts_rb", &err);
    if (!g.timing.dts_rb) {
        g.timing.dts.Reset();
        return false;
    }
    g.timing.dts_cap = want;
    return true;
}

const char* dispatch_op_name(const ggml_tensor* node) {
    switch (node->op) {
    case GGML_OP_GET_ROWS:
        return "get_rows";
    case GGML_OP_ADD:
        return "add";
    case GGML_OP_ROPE:
        return "rope";
    case GGML_OP_RMS_NORM:
        return "rms_norm";
    case GGML_OP_MUL:
        return "mul";
    case GGML_OP_GLU:
        return "swiglu";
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
    const ggml_tensor* w = Transfer::dispatch_weight(node);
    D3d12DispatchKind k;
    k.type = ggml_type_name(w->type);
    k.cols = d3d12_cols_class(dispatch_columns(node));
    if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_MUL || node->op == GGML_OP_GLU) {
        k.op = dispatch_op_name(node);
        k.threads = kD3d12AddThreads;
    } else if (node->op == GGML_OP_ADD) {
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
            d3d12_mm_columns_per_group(w->type, node->ne[1], gpu().options.prefill_columns);
    }
    return k;
}

D3d12LayerKey dispatch_layer_key(const ggml_tensor* node) {
    D3d12LayerKey k;
    k.op = dispatch_op_name(node);
    const ggml_tensor* w = Transfer::dispatch_weight(node);
    const char* weight = w ? w->name : "";
    k.layer = d3d12_layer_from_names(weight, node->name);
    return k;
}

// Record and run one submission. Caller holds g.stats.mu.
bool submit_ops(Gpu& g, const std::vector<Op>& ops) {
    const bool ts = g.timing.ts && g.timing.ts_rb;
    const bool dt =
        ts && g.options.dispatch_timing && ensure_dts(g, static_cast<UINT>(ops.size() + 1));
    // A UAV barrier before each timestamp waits for the dispatch to finish, so
    // the interval between two timestamps belongs to one dispatch.
    D3D12_RESOURCE_BARRIER uav = {};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = nullptr;
    const double exec_before = g.stats.phase.exec_wait_ms;
    // Charged with n_dispatches, only once the list has run.
    std::uint64_t c4_dispatches = 0;
    std::uint64_t quant_dispatches = 0;
    const bool ran = Transfer::run_now(
        g,
        [&](ID3D12GraphicsCommandList* cl) {
            cl->SetComputeRootSignature(g.pipelines.root.Get());
            if (ts)
                cl->EndQuery(g.timing.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            if (dt)
                cl->EndQuery(g.timing.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            const D3D12_GPU_VIRTUAL_ADDRESS xq_va =
                g.scratch.xq ? g.scratch.xq->GetGPUVirtualAddress() : 0;
            UINT stamp = 0;
            const auto after_dispatch = [&]() {
                if (!dt)
                    return;
                cl->ResourceBarrier(1, &uav);
                cl->EndQuery(g.timing.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ++stamp);
            };
            // Matmuls and GET_ROWS in one submission are independent. A bias
            // ADD reads its projection's output and may hand its input's memory
            // to a later dispatch (gallocr reuse), so it is fenced by a UAV
            // barrier on both sides (dt already puts one after each dispatch).
            // A GPU quantize writes the q8 copy that later matmuls of this list
            // read, so one UAV barrier separates a run of quantizes from them.
            bool prev = false, prev_add = false, quant_pending = false;
            // #753 segment: one rule for every barrier. A dispatch waits (UAV
            // barrier) when it reads what an earlier unbarriered dispatch
            // wrote, or writes what one read or wrote (d3d12_barrier_ranges.h).
            // Ranges are CPU addresses of the mapped host buffer and of xq;
            // staged copies are CPU-written before submit and weight SRV reads
            // are immutable within a submission, so neither is tracked.
            const bool seg_mode = g.options.segment;
            D3d12BarrierTracker tracker;
            const auto xq_range = [&](std::size_t off, std::size_t bytes) {
                return d3d12_offset_range(reinterpret_cast<std::uintptr_t>(g.scratch.xq_ptr), off,
                                          bytes);
            };
            const auto track = [&](const Op& op) {
                std::vector<D3d12ByteRange> reads, writes;
                const ggml_tensor* n = op.node;
                if (op.quant) {
                    const ggml_tensor* x = n->src[1];
                    if (!op.staged)
                        reads.push_back(d3d12_tensor_byte_range(x));
                    writes.push_back(xq_range(op.xq_off, std::size_t(op.xq_row) * x->ne[1]));
                } else if (op.seg) {
                    if (op.sa.kind == Op::SegSrc::Direct)
                        reads.push_back(d3d12_tensor_byte_range(op.sa.t));
                    if (op.sb.kind == Op::SegSrc::Direct)
                        reads.push_back(d3d12_tensor_byte_range(op.sb.t));
                    writes.push_back(d3d12_tensor_byte_range(n));
                } else if (n->op == GGML_OP_MUL_MAT) {
                    reads.push_back(xq_range(op.xq_off, std::size_t(op.xq_row) * n->src[1]->ne[1]));
                    writes.push_back(d3d12_tensor_byte_range(n));
                } else {
                    if ((n->op == GGML_OP_ADD || n->op == GGML_OP_ROPE) && !op.staged)
                        reads.push_back(d3d12_tensor_byte_range(n->src[0]));
                    writes.push_back(d3d12_tensor_byte_range(n));
                }
                if (dt) { // after_dispatch barriers every dispatch: history restarts
                    tracker.reset();
                    tracker.needs_barrier(reads, writes);
                    return;
                }
                if (tracker.needs_barrier(reads, writes) && prev)
                    cl->ResourceBarrier(1, &uav);
            };
            for (const Op& op : ops) {
                const ggml_tensor* node = op.node;
                const ggml_tensor* w = node->src[0];
                if (seg_mode)
                    track(op);
                if (op.quant) {
                    const ggml_tensor* x = node->src[1];
                    const D3d12QuantDispatch qd = d3d12_quant_dispatch(
                        op.quant == 2 ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0, x->ne[0], x->ne[1]);
                    const std::uint32_t c[8] = {
                        qd.units,
                        static_cast<std::uint32_t>(op.staged ? x->ne[0] : x->nb[1] / sizeof(float)),
                        op.xq_row,
                        qd.nblocks,
                        0,
                        0,
                        0,
                        0};
                    if (!seg_mode && prev && !dt && prev_add)
                        cl->ResourceBarrier(1, &uav);
                    prev = true;
                    prev_add = false;
                    cl->SetPipelineState(g.pipelines.pso_quant[op.quant - 1].Get());
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                    // t0 is not read; bound to the matmul's weight so it is a valid SRV.
                    cl->SetComputeRootShaderResourceView(1, Transfer::bind_tensor(g, w));
                    cl->SetComputeRootUnorderedAccessView(2, xq_va + op.xq_off);
                    cl->SetComputeRootUnorderedAccessView(
                        3, op.staged ? xq_va + op.x_off : Transfer::bind_tensor(g, x));
                    cl->Dispatch(qd.groups_x, qd.groups_y, 1);
                    ++quant_dispatches;
                    quant_pending = true;
                    after_dispatch();
                    continue;
                }
                if (quant_pending) {
                    if (!seg_mode && !dt)
                        cl->ResourceBarrier(1, &uav);
                    quant_pending = false;
                    prev_add = false;
                }
                if (op.seg) {
                    prev = true;
                    // The GLU seg-3 binding reads B at u2; a Weight-kind B
                    // would bind A there and silently compute act(A) * A.
                    // supports_op refuses weight B for GLU; defend the binding.
                    GGML_ASSERT(op.seg != 3 || op.sb.kind != Op::SegSrc::Weight);
                    const auto va = [&](const Op::SegSrc& src) -> D3D12_GPU_VIRTUAL_ADDRESS {
                        return src.kind == Op::SegSrc::Staged
                                   ? xq_va + src.off
                                   : Transfer::bind_tensor(g, src.t) + src.off;
                    };
                    const bool b_srv = op.sb.kind == Op::SegSrc::Weight;
                    const D3D12_GPU_VIRTUAL_ADDRESS a_va = va(op.sa);
                    const D3D12_GPU_VIRTUAL_ADDRESS b_va =
                        op.sb.kind == Op::SegSrc::None ? a_va : va(op.sb);
                    // Unread slots still get a valid address: the A input.
                    cl->SetComputeRootShaderResourceView(1, b_srv ? b_va : a_va);
                    cl->SetComputeRootUnorderedAccessView(2, Transfer::bind_tensor(g, node));
                    cl->SetComputeRootUnorderedAccessView(3, a_va);
                    cl->SetComputeRootUnorderedAccessView(4, b_srv ? a_va : b_va);
                    const std::uint32_t y_stride =
                        op.rows > 1 ? static_cast<std::uint32_t>(node->nb[1] / sizeof(float))
                                    : op.n;
                    const UINT gx = (op.n + kD3d12AddThreads - 1) / kD3d12AddThreads;
                    if (op.seg == 1) {
                        std::uint32_t eps_bits;
                        std::memcpy(&eps_bits, node->op_params, sizeof(eps_bits));
                        const std::uint32_t c[8] = {op.n, op.sa.stride, y_stride, eps_bits, 0, 0, 0,
                                                    0};
                        cl->SetPipelineState(g.pipelines.pso_rms_norm.Get());
                        cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                        cl->Dispatch(op.rows, 1, 1);
                    } else if (op.seg == 2) {
                        const std::uint32_t c[8] = {op.n,
                                                    op.sa.stride,
                                                    op.sb.stride,
                                                    y_stride,
                                                    op.b_rows,
                                                    node->op == GGML_OP_MUL ? 1u : 0u,
                                                    b_srv ? 1u : 0u,
                                                    0};
                        cl->SetPipelineState(g.pipelines.pso_binary.Get());
                        cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                        cl->Dispatch(gx, op.rows, 1);
                    } else {
                        const std::uint32_t c[8] = {op.n,
                                                    op.sa.stride,
                                                    op.sb.stride,
                                                    y_stride,
                                                    ggml_get_glu_op(node) == GGML_GLU_OP_GEGLU ? 1u
                                                                                               : 0u,
                                                    0,
                                                    0,
                                                    0};
                        cl->SetPipelineState(g.pipelines.pso_swiglu.Get());
                        cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                        cl->Dispatch(gx, op.rows, 1);
                    }
                    after_dispatch();
                    continue;
                }
                const bool is_rope = node->op == GGML_OP_ROPE;
                const bool is_add = node->op == GGML_OP_ADD;
                const bool fenced = is_add || is_rope;
                if (!seg_mode && prev && !dt && (fenced || prev_add))
                    cl->ResourceBarrier(1, &uav);
                prev = true;
                prev_add = fenced;
                Transfer::bind_dispatch(g, cl, op, xq_va);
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
                    cl->SetPipelineState(g.pipelines.pso_rope.Get());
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
                    cl->SetPipelineState(g.pipelines.pso_add_bias.Get());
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
                    cl->SetPipelineState(g.pipelines.pso_get_rows.Get());
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                    cl->Dispatch(static_cast<UINT>(w->ne[0] / kD3d12Chunk),
                                 static_cast<UINT>(node->ne[1]), 1);
                    after_dispatch();
                    continue;
                }
                const int cpg =
                    d3d12_mm_columns_per_group(w->type, node->ne[1], g.options.prefill_columns);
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
                    pso = cpg == 4 ? g.pipelines.pso_c4[pi][wide].Get()
                                   : g.pipelines.pso[pi][wide].Get();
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
                cl->ResolveQueryData(g.timing.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                                     static_cast<UINT>(ops.size() + 1), g.timing.dts_rb.Get(), 0);
            if (ts) {
                cl->EndQuery(g.timing.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
                cl->ResolveQueryData(g.timing.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                     g.timing.ts_rb.Get(), 0);
            }
            return true;
        },
        &g.stats.phase);
    if (!ran)
        return false;
    bool ts_ok = false;
    double submission_gpu_ms = 0.0;
    if (ts && g.timing.ts_freq > 0) {
        void* p = nullptr;
        if (SUCCEEDED(g.timing.ts_rb->Map(0, nullptr, &p))) {
            const auto* t = static_cast<const std::uint64_t*>(p);
            const std::optional<double> elapsed =
                d3d12c::timestamp_ms(t[0], t[1], g.timing.ts_freq);
            const double ms = elapsed.value_or(0.0);
            g.stats.last_gpu_ms += ms;
            ts_ok = elapsed.has_value();
            if (ts_ok) {
                g.stats.phase.gpu_ms += ms;
                submission_gpu_ms = ms;
            }
            g.timing.ts_rb->Unmap(0, nullptr);
        }
    }
    ++(ts_ok ? g.stats.phase.ts_valid : g.stats.phase.ts_missing);
    // A valid submission can still contribute its wait when the per-dispatch
    // query heap/readback is unavailable. Compute the equal split once.
    const std::optional<double> wait_share =
        g.options.dispatch_timing && ts_ok && !ops.empty()
            ? std::optional<double>((g.stats.phase.exec_wait_ms - exec_before - submission_gpu_ms) /
                                    static_cast<double>(ops.size()))
            : std::nullopt;
    const bool mapped = d3d12_read_dispatch_times(
        g.options.dispatch_timing, dt, ops.size(), g.timing.ts_freq,
        [&]() -> const std::uint64_t* {
            void* p = nullptr;
            const D3D12_RANGE range = {0, (ops.size() + 1) * sizeof(std::uint64_t)};
            return SUCCEEDED(g.timing.dts_rb->Map(0, &range, &p))
                       ? static_cast<const std::uint64_t*>(p)
                       : nullptr;
        },
        [&](std::size_t i, const std::optional<double>& ms) {
            const ggml_tensor* node = ops[i].node;
            if (ops[i].quant) {
                const ggml_tensor* x = node->src[1];
                D3d12LayerKey lk = dispatch_layer_key(node);
                lk.op = "quantize";
                g.stats.phase.layer.add(lk, ms, wait_share);
                if (!ms) {
                    g.stats.phase.dispatch.note_missing();
                    return;
                }
                D3d12DispatchKind k;
                k.op = "quantize";
                k.type = ops[i].quant == 2 ? "q8_K" : "q8_0";
                k.threads = ops[i].quant == 2 ? kD3d12QuantQ8KThreads : kD3d12QuantQ80Threads;
                k.cols = d3d12_cols_class(x->ne[1]);
                g.stats.phase.dispatch.add(k, *ms, static_cast<double>(ggml_nbytes(x)), x->ne[1]);
                return;
            }
            g.stats.phase.layer.add(dispatch_layer_key(node), ms, wait_share);
            if (!ms) {
                g.stats.phase.dispatch.note_missing();
                return;
            }
            const ggml_tensor* w = Transfer::dispatch_weight(node);
            const double bytes = node->op == GGML_OP_ADD || node->op == GGML_OP_ROPE
                                     ? static_cast<double>(ggml_nbytes(w))
                                 : node->op == GGML_OP_GET_ROWS
                                     ? static_cast<double>(w->nb[1]) * node->ne[1]
                                     : static_cast<double>(w->nb[1]) * w->ne[1];
            g.stats.phase.dispatch.add(dispatch_kind(node), *ms, bytes, dispatch_columns(node));
        });
    if (mapped) {
        const D3D12_RANGE none = {0, 0};
        g.timing.dts_rb->Unmap(0, &none);
    }
    g.stats.n_dispatches += ops.size();
    g.stats.n_c4_dispatches += c4_dispatches;
    g.stats.n_quant_dispatches += quant_dispatches;
    g.stats.phase.dispatches += ops.size();
    return true;
}

ggml_status backend_graph_compute(ggml_backend_t, ggml_cgraph* cgraph) {
    Gpu& g = gpu();
    if (g.lifetime.disabled)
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
        case GGML_OP_RMS_NORM:
        case GGML_OP_MUL:
        case GGML_OP_GLU:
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

    std::lock_guard<std::mutex> lock(g.stats.mu);
    if (g.lifetime.disabled)
        return GGML_STATUS_FAILED;
    const auto t0 = std::chrono::steady_clock::now();
    g.stats.last_gpu_ms = 0.0;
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
    enum class Flush { End, Input, Scratch };
    auto flush = [&](Flush why) -> bool {
        if (ops.empty())
            return true;
        const bool ok = submit_ops(g, ops);
        if (ok)
            ++(why == Flush::End     ? g.stats.phase.flush_end
               : why == Flush::Input ? g.stats.phase.flush_input
                                     : g.stats.phase.flush_scratch);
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
            if (used + need_bytes(tab != nullptr) > g.scratch.xq_bytes) {
                if (!flush(Flush::Scratch))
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
                std::memcpy(g.scratch.xq_ptr + used, a->data, xbytes);
                o.xq_off = used;
                used += (xbytes + 255) & ~std::size_t(255);
            } else {
                o.staged = false;
            }
            if (!tab) {
                const auto* ids = static_cast<const std::int32_t*>(pos->data);
                auto* t = reinterpret_cast<float*>(g.scratch.xq_ptr + used);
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
        const bool bias_add = node->op == GGML_OP_ADD && node->src[1]->buffer &&
                              node->src[1]->buffer->buft == &kWeightsBuft && g.options.bias_add &&
                              d3d12_add_supported(node, &kWeightsBuft, &kHostBuft);
        if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_MUL || node->op == GGML_OP_GLU ||
            (node->op == GGML_OP_ADD && !bias_add)) {
            GGML_ASSERT(g.options.segment && node->buffer && node->buffer->buft == &kHostBuft);
            if (ggml_nelements(node) == 0)
                continue;
            Op o{node, 0, 0, false};
            o.n = static_cast<std::uint32_t>(node->ne[0]);
            o.rows = static_cast<std::uint32_t>(ggml_nrows(node));
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* b = node->src[1];
            std::size_t a_off = 0, b_off = 0;
            if (node->op == GGML_OP_RMS_NORM) {
                o.seg = 1;
                b = nullptr;
            } else if (node->op == GGML_OP_GLU) {
                o.seg = 3;
                if (!b) { // one source: the two halves of each row
                    const bool swapped = node->op_params[1] != 0;
                    b = a;
                    (swapped ? a_off : b_off) =
                        static_cast<std::size_t>(node->ne[0]) * sizeof(float);
                }
            } else {
                o.seg = 2;
                o.b_rows = static_cast<std::uint32_t>(ggml_nrows(b));
            }
            // Inputs outside our buffers are copied dense (n floats a row) into xq.
            const auto foreign = [&](const ggml_tensor* t) {
                return t && !(t->buffer &&
                              (t->buffer->buft == &kHostBuft || t->buffer->buft == &kWeightsBuft));
            };
            const std::size_t row_bytes = static_cast<std::size_t>(o.n) * sizeof(float);
            const auto staged_bytes = [&](const ggml_tensor* t, std::uint32_t rows) {
                return foreign(t) ? ((row_bytes * rows + 255) & ~std::size_t(255)) : 0;
            };
            const std::uint32_t brows = o.seg == 2 ? o.b_rows : o.rows;
            const std::size_t need = staged_bytes(a, o.rows) + staged_bytes(b, brows);
            if (need && used + need > g.scratch.xq_bytes && !flush(Flush::Scratch))
                return GGML_STATUS_FAILED;
            if (need && !ensure_xq(g, used + need))
                return GGML_STATUS_FAILED;
            const auto take = [&](const ggml_tensor* t, std::size_t off, std::uint32_t rows,
                                  Op::SegSrc& src) {
                src.t = t;
                if (!foreign(t)) {
                    src.kind =
                        t->buffer->buft == &kWeightsBuft ? Op::SegSrc::Weight : Op::SegSrc::Direct;
                    src.off = off;
                    src.stride =
                        rows > 1 ? static_cast<std::uint32_t>(t->nb[1] / sizeof(float)) : o.n;
                    return;
                }
                GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
                src.kind = Op::SegSrc::Staged;
                src.off = used;
                src.stride = o.n;
                // Rows are uniformly strided (supports_op), so row r is at r * nb[1].
                for (std::uint32_t r = 0; r < rows; ++r)
                    std::memcpy(g.scratch.xq_ptr + used + r * row_bytes,
                                static_cast<const std::uint8_t*>(t->data) + off + r * t->nb[1],
                                row_bytes);
                used += (row_bytes * rows + 255) & ~std::size_t(255);
            };
            take(a, a_off, o.rows, o.sa);
            GGML_ASSERT(o.sa.kind !=
                        Op::SegSrc::Weight); // A binds as a UAV; supports_op refuses it
            if (b)
                take(b, b_off, brows, o.sb);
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
                if (used + bytes > g.scratch.xq_bytes && !flush(Flush::Scratch))
                    return GGML_STATUS_FAILED;
                if (!ensure_xq(g, used + bytes))
                    return GGML_STATUS_FAILED;
                for (std::int64_t c = 0; c < a->ne[1]; ++c)
                    std::memcpy(g.scratch.xq_ptr + used + c * row,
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
            if (used + bytes > g.scratch.xq_bytes && !flush(Flush::Scratch))
                return GGML_STATUS_FAILED;
            if (!ensure_xq(g, used + bytes))
                return GGML_STATUS_FAILED;
            std::memcpy(g.scratch.xq_ptr + used, x->data, bytes);
            // The kernel does not bound-check rows; ggml-cpu asserts the same.
            const auto* ids = reinterpret_cast<const std::int32_t*>(g.scratch.xq_ptr + used);
            for (std::int64_t i = 0; i < x->ne[0]; ++i)
                GGML_ASSERT(ids[i] >= 0 && ids[i] < w->ne[1]);
            ops.push_back({node, used, 0, true});
            done.note_write(node);
            used += (bytes + 255) & ~std::size_t(255);
            continue;
        }
        // The CPU must see every earlier GPU write to the activation before it
        // can reuse or regenerate the q8 copy. flush waits and drops all staged copies.
        const ggml_type at = d3d12_activation_type(w->type);
        const int k = static_cast<int>(x->ne[0]);
        const int ncols = static_cast<int>(x->ne[1]);
        // #753 segment: an input this batch wrote is quantized on the GPU
        // after a barrier, so the layer stays in one submission. The write
        // already invalidated any stale q8 copy (note_write), so find()
        // below misses and the quantize dispatch regenerates it.
        const bool chain = g.options.segment && g.pipelines.pso_quant[0] &&
                           x->buffer->buft == &kHostBuft && d3d12_quant_dispatch(at, k, ncols).ok &&
                           done.needs_flush(x);
        if (!chain && done.needs_flush(x) && !flush(Flush::Input))
            return GGML_STATUS_FAILED;
        const std::uint32_t row = static_cast<std::uint32_t>(ggml_row_size(at, k));
        const D3d12QuantKey qk{d3d12_tensor_owner(x), x->data, x->nb[1], at, row};
        std::optional<D3d12QuantHit> q = done.find(qk, ncols);
        // GPU quantize (d3d12-gpu-quant.txt): a dispatch writes the q8 copy
        // instead of the CPU. The input was not written in this batch (the
        // needs_flush check above), so the dispatch reads finished data; an
        // input outside the backend's host buffer is copied dense into xq.
        const D3d12QuantDispatch qd = d3d12_quant_dispatch(at, k, ncols);
        if (!q && ((g.options.gpu_quant && qd.ok && d3d12_gpu_quant_applies(ncols)) || chain)) {
            const bool direct = x->buffer->buft == &kHostBuft;
            const std::size_t qbytes =
                (static_cast<std::size_t>(row) * ncols + 255) & ~std::size_t(255);
            const std::size_t xrow = static_cast<std::size_t>(k) * sizeof(float);
            const std::size_t fbytes =
                direct ? 0 : (xrow * static_cast<std::size_t>(ncols) + 255) & ~std::size_t(255);
            if (used + qbytes + fbytes > g.scratch.xq_bytes && !flush(Flush::Scratch))
                return GGML_STATUS_FAILED;
            if (!ensure_xq(g, used + qbytes + fbytes))
                return GGML_STATUS_FAILED;
            Op qo{node, used, row, !direct};
            qo.quant = at == GGML_TYPE_Q8_K ? 2 : 1;
            if (!direct) {
                qo.x_off = used + qbytes;
                for (int c = 0; c < ncols; ++c)
                    std::memcpy(g.scratch.xq_ptr + qo.x_off + c * xrow,
                                static_cast<const std::uint8_t*>(x->data) + c * x->nb[1], xrow);
            }
            ops.push_back(qo);
            q = done.insert(qk, used, ncols);
            used += qbytes + fbytes;
        }
        if (!q) {
            const std::size_t bytes = static_cast<std::size_t>(row) * ncols;
            if (used + bytes > g.scratch.xq_bytes && !flush(Flush::Scratch))
                return GGML_STATUS_FAILED;
            if (!ensure_xq(g, used + bytes))
                return GGML_STATUS_FAILED;
            const auto tq = std::chrono::steady_clock::now();
            d3d12_quantize_activations(w->type, static_cast<const float*>(x->data),
                                       x->nb[1] / sizeof(float), k, ncols, g.scratch.xq_ptr + used);
            g.stats.phase.quant_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq)
                    .count();
            q = done.insert(qk, used, ncols);
            used += (bytes + 255) & ~std::size_t(255); // root UAV addresses stay aligned
        }
        ops.push_back({node, q->off, q->row, true});
        done.note_write(node);
    }
    if (!flush(Flush::End))
        return GGML_STATUS_FAILED;
    const double call_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++g.stats.n_calls;
    g.stats.gpu_ms += g.stats.last_gpu_ms;
    g.stats.wall_ms += call_ms;
    ++g.stats.phase.calls;
    g.stats.phase.wall_ms += call_ms;
    return GGML_STATUS_SUCCESS;
}

} // namespace

bool ggml_d3d12_take_stats(D3d12PhaseStats* out) {
    return Transfer::take_phase_stats(out);
}

namespace d3d12_detail {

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

} // namespace d3d12_detail

} // namespace xllama

    #endif // _WIN32

#endif // XLLAMA_USE_LLAMA
