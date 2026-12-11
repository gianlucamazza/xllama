// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The d3d12 backend's submission, weight-transfer and dispatch-binding code,
// written against a backend description `B` instead of the D3D12 headers, so
// that the host suite runs this exact code on a queue double
// (tests/d3d12_queue_double.h, tests/test_d3d12_weight_transfer.cpp).
// src/bridge/ggml_d3d12_gpu.h instantiates it with the native types.
//
// B provides:
//   Gpu            the process state: device, queue, alloc, cl, submission (a
//                  d3d12c::Submission), bound_resources, disabled, ok,
//                  removed_reason_logged, staging, readback and their mapped
//                  pointers, phase, mu
//   BufCtx         a buffer's context: res, va, host, is_host
//   CommandList    what a recording callback receives (g.cl)
//   SubmittedList  the list type ExecuteCommandLists takes
//   Resource       a committed buffer
//   GpuAddress     a GPU virtual address
//   Result, kOk    the native status type and its success value
//   failed(Result) the native failure test
//   kStagingBytes  the size of the upload and readback rings
//   gpu()          the process state, created on first use
//   gpu_if_ready() the process state if it exists, else null (never creates it)
//   native(Gpu&)   the Native a d3d12c::Submission signals and observes through
//   log(const char*)
#pragma once

#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml_transfer.h"
#include "xllama/d3d12_submission.h"
#include "xllama/ggml_d3d12.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>

namespace xllama {

template <class B> struct D3d12Transfer {
    using Gpu = typename B::Gpu;
    using BufCtx = typename B::BufCtx;
    using CommandList = typename B::CommandList;
    using SubmittedList = typename B::SubmittedList;
    using Resource = typename B::Resource;
    using GpuAddress = typename B::GpuAddress;
    using Result = typename B::Result;

    static Gpu& gpu() {
        return B::gpu();
    }

    // DXGI_ERROR_DEVICE_REMOVED says the device is gone, not why, and every later
    // call fails the same way. GetDeviceRemovedReason is what tells a GPU hang
    // (DEVICE_HUNG, e.g. a dispatch past the timeout) from a driver reset or a
    // system removal, so it is logged once, at the first failure that sees it.
    static void log_device_removed_once(Gpu& g) {
        if (!g.device)
            return;
        const Result reason = g.device->GetDeviceRemovedReason();
        if (reason == B::kOk || g.lifetime.removed_reason_logged.exchange(true))
            return;
        char msg[128];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12: device removed, GetDeviceRemovedReason hr=0x%08lx\n",
                      static_cast<unsigned long>(reason));
        B::log(msg);
    }

    // During recording an allocation can be bound by several tensors or views.
    static void retain_resource(Gpu& g, Resource* resource, const std::uint8_t* host = nullptr,
                                std::size_t bytes = 0) {
        for (const auto& retained : g.lifetime.bound_resources)
            if (retained.resource.Get() == resource)
                return;
        auto& entry = g.lifetime.bound_resources.emplace_back();
        entry.resource = resource;
        entry.host = host;
        entry.bytes = bytes;
    }

    // One look at the outstanding submission, with g.stats.mu held. What it bound
    // is released only when the fence, or a removed device, settles it.
    static d3d12c::FenceResult poll_submission(Gpu& g) {
        auto native = B::native(g);
        return settle(g, g.lifetime.submission.poll(native));
    }

    static d3d12c::FenceResult settle(Gpu& g, d3d12c::FenceResult result) {
        if (result == d3d12c::FenceResult::removed)
            log_device_removed_once(g);
        if (!g.lifetime.submission.pending())
            g.lifetime.bound_resources.clear();
        return result;
    }

    // Record into the shared list and run it to completion. Caller holds g.stats.mu.
    // `stats` (graph submissions only) receives the record and execute+wait times.
    template <typename F>
    static bool run_now(Gpu& g, F&& record, D3d12PhaseStats* stats = nullptr,
                        Resource* weight = nullptr) {
        using clock = std::chrono::steady_clock;
        if (g.lifetime.disabled || g.lifetime.submission.pending())
            return false;
        if (g.lifetime.submission.exhausted()) {
            g.lifetime.disabled = true;
            return false; // The next target would be the device-removal sentinel.
        }
        const auto t0 = clock::now();
        if (B::failed(g.alloc->Reset()) || B::failed(g.cl->Reset(g.alloc.Get(), nullptr))) {
            B::log("[xllama] d3d12: command reset failed before submission; backend disabled\n");
            g.lifetime.disabled = true;
            return false;
        }
        bool recorded = false;
        try {
            if (weight)
                retain_resource(g, weight);
            recorded = record(g.cl.Get());
        } catch (const std::bad_alloc&) {
            B::log("[xllama] d3d12: insufficient memory to retain submission resources\n");
        }
        if (B::failed(g.cl->Close())) {
            B::log("[xllama] d3d12: command close failed before submission; backend disabled\n");
            g.lifetime.disabled = true;
            recorded = false;
        }
        if (!recorded) {
            g.lifetime.bound_resources.clear();
            return false;
        }
        const auto t1 = clock::now();
        SubmittedList* lists[] = {g.cl.Get()};
        if (!g.lifetime.submission.submit([&] { g.queue->ExecuteCommandLists(1, lists); })) {
            // Checked above under the same lock. A list that did not execute
            // must never be reported as complete.
            g.lifetime.bound_resources.clear();
            g.lifetime.disabled = true;
            return false;
        }
        // Graphs spin for the lowest latency; weight copies spin briefly and
        // then sleep. Both give up after d3d12c::kSubmissionWaitLimit.
        auto native = B::native(g);
        const auto result = settle(
            g, g.lifetime.submission.wait(native, weight ? d3d12c::WaitPolicy::spin_then_sleep
                                                         : d3d12c::WaitPolicy::spin));
        const bool ok = result == d3d12c::FenceResult::complete;
        if (!ok) {
            log_device_removed_once(g);
            g.lifetime.disabled = true;
            if (g.lifetime.submission.pending()) {
                std::uint64_t bytes = 0;
                for (const auto& entry : g.lifetime.bound_resources)
                    bytes += entry.resource->GetDesc().Width;
                char msg[192];
                std::snprintf(msg, sizeof(msg),
                              "[xllama] d3d12: submission unresolved; retained tensor buffers=%zu "
                              "bytes=%llu plus queue, pipelines and scratch\n",
                              g.lifetime.bound_resources.size(),
                              static_cast<unsigned long long>(bytes));
                B::log(msg);
            } else {
                log_device_removed_once(g);
                B::log("[xllama] d3d12: device removed during submission\n");
            }
        }
        if (stats) {
            stats->record_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            stats->exec_wait_ms +=
                std::chrono::duration<double, std::milli>(clock::now() - t1).count();
            ++stats->submissions;
        }
        return ok;
    }

    static void* buf_base(ggml_backend_buffer_t b) {
        auto* c = static_cast<BufCtx*>(b->context);
        return c->is_host ? static_cast<void*>(c->host)
                          : reinterpret_cast<void*>(static_cast<std::uintptr_t>(c->va));
    }

    static void buf_free(ggml_backend_buffer_t b) {
        delete static_cast<BufCtx*>(b->context);
    }

    static std::size_t tensor_offset(const ggml_tensor* t) {
        return static_cast<std::size_t>(static_cast<const std::uint8_t*>(t->data) -
                                        static_cast<const std::uint8_t*>(buf_base(t->buffer)));
    }

    static GpuAddress bind_tensor(Gpu& g, const ggml_tensor* t) {
        auto* buffer = static_cast<BufCtx*>(t->buffer->context);
        retain_resource(g, buffer->res.Get(), buffer->host, t->buffer->size);
        return buffer->va + tensor_offset(t);
    }

    // Only a reported, unresolved submission takes the slow path. An exposed CPU
    // pointer can also reach these callbacks as an untyped source or destination.
    static bool pending_host_access(const void* first, std::size_t size,
                                    const void* second = nullptr) {
        Gpu* ready = B::gpu_if_ready();
        if (!ready || size == 0 || !ready->lifetime.submission.unresolved())
            return false;
        Gpu& g = *ready;
        std::lock_guard<std::mutex> lock(g.stats.mu);
        for (const auto& retained : g.lifetime.bound_resources) {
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

    static void host_memset(ggml_backend_buffer_t, ggml_tensor* t, uint8_t v, size_t off,
                            size_t size) {
        auto* dst = static_cast<std::uint8_t*>(t->data) + off;
        if (!pending_host_access(dst, size))
            std::memset(dst, v, size);
    }

    static void host_set(ggml_backend_buffer_t, ggml_tensor* t, const void* data, size_t off,
                         size_t size) {
        auto* dst = static_cast<std::uint8_t*>(t->data) + off;
        if (!pending_host_access(dst, size, data))
            std::memcpy(dst, data, size);
    }

    static void host_get(ggml_backend_buffer_t, const ggml_tensor* t, void* data, size_t off,
                         size_t size) {
        const auto* src = static_cast<const std::uint8_t*>(t->data) + off;
        if (!pending_host_access(src, size, data))
            std::memcpy(data, src, size);
    }

    static bool host_cpy(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {
        if (!ggml_backend_buffer_is_host(src->buffer))
            return false;
        const auto size = ggml_nbytes(src);
        if (pending_host_access(src->data, size, dst->data))
            return false;
        std::memcpy(dst->data, src->data, size);
        return true;
    }

    static void host_clear(ggml_backend_buffer_t b, uint8_t v) {
        auto* dst = static_cast<BufCtx*>(b->context)->host;
        if (!pending_host_access(dst, b->size))
            std::memset(dst, v, b->size);
    }

    // D3D12_Weights: DEFAULT heap, filled through the staging ring. The buffer
    // stays in COMMON; buffers promote implicitly to COPY_DEST / shader read and
    // decay back at the end of each submission.
    static void weights_write(ggml_backend_buffer_t b, std::size_t dst_off, const void* data,
                              std::size_t size, int fill) {
        Gpu& g = gpu();
        std::lock_guard<std::mutex> lock(g.stats.mu);
        if (g.lifetime.disabled) {
            ++ggml_transfer_failures;
            return;
        }
        auto* c = static_cast<BufCtx*>(b->context);
        for (std::size_t done = 0; done < size;) {
            const std::size_t chunk = std::min<std::size_t>(size - done, B::kStagingBytes);
            if (data)
                std::memcpy(g.scratch.staging_ptr, static_cast<const std::uint8_t*>(data) + done,
                            chunk);
            else
                std::memset(g.scratch.staging_ptr, fill, chunk);
            const bool copied = run_now(
                g,
                [&](CommandList* cl) {
                    cl->CopyBufferRegion(c->res.Get(), dst_off + done, g.scratch.staging.Get(), 0,
                                         chunk);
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

    static void weights_set(ggml_backend_buffer_t b, ggml_tensor* t, const void* data, size_t off,
                            size_t size) {
        weights_write(b, tensor_offset(t) + off, data, size, 0);
    }

    static void weights_get(ggml_backend_buffer_t b, const ggml_tensor* t, void* data, size_t off,
                            size_t size) {
        Gpu& g = gpu();
        std::lock_guard<std::mutex> lock(g.stats.mu);
        auto* c = static_cast<BufCtx*>(b->context);
        const std::size_t src_off = tensor_offset(t) + off;
        for (std::size_t done = 0; done < size;) {
            const std::size_t chunk = std::min<std::size_t>(size - done, B::kStagingBytes);
            const bool copied = run_now(
                g,
                [&](CommandList* cl) {
                    cl->CopyBufferRegion(g.scratch.readback.Get(), 0, c->res.Get(), src_off + done,
                                         chunk);
                    return true;
                },
                nullptr, c->res.Get());
            if (!copied) {
                ++ggml_transfer_failures;
                return;
            }
            std::memcpy(static_cast<std::uint8_t*>(data) + done, g.scratch.readback_ptr, chunk);
            done += chunk;
        }
    }

    // One dispatch: a MUL_MAT (u1 = its quantized input) or a GET_ROWS (u1 = its
    // row ids), both staged in g.scratch.xq, or a bias ADD (u1 = its f32 input, read in
    // place from D3D12_Host, or staged in g.scratch.xq when it lives elsewhere).
    struct Op {
        const ggml_tensor* node;
        std::size_t xq_off;      // staged input in g.scratch.xq
        std::uint32_t xq_row;    // bytes per quantized column (MUL_MAT)
        bool staged = true;      // ADD/ROPE: false = u1 is src[0] itself
        std::size_t tab_off = 0; // ROPE: cos/sin table in g.scratch.xq
        int n_dims = 0;          // ROPE
        int mode = 0;            // ROPE
        int quant = 0;           // GPU quantize of node's input: 1 q8_0, 2 q8_K (ADR 0017)
        std::size_t x_off = 0;   // quantize: the staged F32 input in g.scratch.xq when `staged`
        // #753 segment ops (RMS_NORM, ADD/MUL, GLU): up to two F32 inputs.
        struct SegSrc {
            enum Kind { None, Direct, Staged, Weight } kind = None;
            const ggml_tensor* t = nullptr;
            std::size_t off = 0;      // Direct/Weight: bytes into t; Staged: offset in xq
            std::uint32_t stride = 0; // floats between rows
        };
        int seg = 0; // 0 none, 1 rms_norm, 2 binary, 3 glu
        SegSrc sa, sb;
        std::uint32_t n = 0, rows = 0, b_rows = 1;
    };

    // The weight a dispatch reads: src[0] for MUL_MAT / GET_ROWS, the bias for ADD.
    static const ggml_tensor* dispatch_weight(const ggml_tensor* node) {
        return node->op == GGML_OP_ADD ? node->src[1] : node->src[0];
    }

    // Root descriptors hold GPU addresses. Retain each tensor's underlying COM
    // allocation at the point it is bound, including direct mapped inputs and views.
    // The singleton already owns the scratch used for staged inputs and ROPE tables.
    static void bind_dispatch(Gpu& g, CommandList* cl, const Op& op, GpuAddress xq) {
        const ggml_tensor* node = op.node;
        if (node->op != GGML_OP_ROPE)
            cl->SetComputeRootShaderResourceView(1, bind_tensor(g, dispatch_weight(node)));
        cl->SetComputeRootUnorderedAccessView(2, bind_tensor(g, node));
        cl->SetComputeRootUnorderedAccessView(3, op.staged ? xq + op.xq_off
                                                           : bind_tensor(g, node->src[0]));
        if (node->op == GGML_OP_ROPE)
            cl->SetComputeRootUnorderedAccessView(4, xq + op.tab_off);
    }

    static void poll_submission_retirement() {
        // No state yet means no device was ever created: nothing to poll,
        // and a CPU-only request must not create one.
        Gpu* ready = B::gpu_if_ready();
        if (!ready || !ready->lifetime.submission.unresolved())
            return;
        Gpu& g = *ready;
        std::lock_guard<std::mutex> lock(g.stats.mu);
        if (g.lifetime.submission.pending())
            poll_submission(g);
    }

    static bool take_phase_stats(D3d12PhaseStats* out) {
        Gpu& g = gpu();
        std::lock_guard<std::mutex> lock(g.stats.mu);
        const bool available = g.init.ok && !g.lifetime.disabled;
        if (out)
            *out = available ? g.stats.phase : D3d12PhaseStats{};
        g.stats.phase = D3d12PhaseStats{};
        return available;
    }
};

} // namespace xllama
