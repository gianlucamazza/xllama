// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The d3d12 backend's submission, weight-transfer and dispatch-binding code,
// written against a backend description `B` instead of the D3D12 headers, so
// that the host suite runs this exact code on a queue double
// (tests/d3d12_queue_double.h, tests/test_d3d12_weight_transfer.cpp).
// src/bridge/ggml_d3d12.cpp instantiates it with the native types.
//
// B provides:
//   Gpu            the process state: device, queue, alloc, cl, submission_fence,
//                  bound_resources, submitted, submission_target, marker_accepted,
//                  disabled, ok, removed_reason_logged, staging, readback and
//                  their mapped pointers, phase, mu
//   BufCtx         a buffer's context: res, va, host, is_host
//   CommandList    what a recording callback receives (g.cl)
//   SubmittedList  the list type ExecuteCommandLists takes
//   Resource       a committed buffer
//   GpuAddress     a GPU virtual address
//   Result, kOk    the native status type and its success value
//   failed(Result) the native failure test
//   kStagingBytes  the size of the upload and readback rings
//   gpu()          the process state
//   yield()        one spin-wait pause
//   log(const char*)
#pragma once

#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml_transfer.h"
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
        if (reason == B::kOk || g.removed_reason_logged.exchange(true))
            return;
        char msg[128];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12: device removed, GetDeviceRemovedReason hr=0x%08lx\n",
                      static_cast<unsigned long>(reason));
        B::log(msg);
    }

    static inline std::atomic<bool> unresolved_submission{false};

    // During recording an allocation can be bound by several tensors or views.
    static void retain_resource(Gpu& g, Resource* resource, const std::uint8_t* host = nullptr,
                                std::size_t bytes = 0) {
        for (const auto& retained : g.bound_resources)
            if (retained.resource.Get() == resource)
                return;
        auto& entry = g.bound_resources.emplace_back();
        entry.resource = resource;
        entry.host = host;
        entry.bytes = bytes;
    }

    static void retire_submission(Gpu& g) {
        g.bound_resources.clear();
        g.submitted = false;
    }

    // Called with g.mu held. An unaccepted marker never proves completion.
    enum class SubmissionCompletion { complete, removed, pending, rejected };

    static SubmissionCompletion poll_submission(Gpu& g) {
        if (!g.marker_accepted) {
            if (B::failed(g.queue->Signal(g.submission_fence.Get(), g.submission_target))) {
                if (!B::failed(g.device->GetDeviceRemovedReason()))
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

    static constexpr auto kSubmissionWaitLimit = std::chrono::seconds(5);

    static SubmissionCompletion wait_submission(Gpu& g, bool spin) {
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
                B::yield();
            else
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // Record into the shared list and run it to completion. Caller holds g.mu.
    // `stats` (graph submissions only) receives the record and execute+wait times.
    template <typename F>
    static bool run_now(Gpu& g, F&& record, D3d12PhaseStats* stats = nullptr,
                        Resource* weight = nullptr) {
        using clock = std::chrono::steady_clock;
        if (g.disabled)
            return false;
        if (g.submission_target == UINT64_MAX - 1) {
            g.disabled = true;
            return false; // UINT64_MAX is the device-removal sentinel.
        }
        const auto t0 = clock::now();
        if (B::failed(g.alloc->Reset()) || B::failed(g.cl->Reset(g.alloc.Get(), nullptr))) {
            B::log("[xllama] d3d12: command reset failed before submission; backend disabled\n");
            g.disabled = true;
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
        SubmittedList* lists[] = {g.cl.Get()};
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
                std::uint64_t bytes = 0;
                for (const auto& entry : g.bound_resources)
                    bytes += entry.resource->GetDesc().Width;
                char msg[192];
                std::snprintf(msg, sizeof(msg),
                              "[xllama] d3d12: submission unresolved; retained tensor buffers=%zu "
                              "bytes=%llu plus queue, pipelines and scratch\n",
                              g.bound_resources.size(), static_cast<unsigned long long>(bytes));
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
        std::lock_guard<std::mutex> lock(g.mu);
        if (g.disabled) {
            ++ggml_transfer_failures;
            return;
        }
        auto* c = static_cast<BufCtx*>(b->context);
        for (std::size_t done = 0; done < size;) {
            const std::size_t chunk = std::min<std::size_t>(size - done, B::kStagingBytes);
            if (data)
                std::memcpy(g.staging_ptr, static_cast<const std::uint8_t*>(data) + done, chunk);
            else
                std::memset(g.staging_ptr, fill, chunk);
            const bool copied = run_now(
                g,
                [&](CommandList* cl) {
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

    static void weights_set(ggml_backend_buffer_t b, ggml_tensor* t, const void* data, size_t off,
                            size_t size) {
        weights_write(b, tensor_offset(t) + off, data, size, 0);
    }

    static void weights_get(ggml_backend_buffer_t b, const ggml_tensor* t, void* data, size_t off,
                            size_t size) {
        Gpu& g = gpu();
        std::lock_guard<std::mutex> lock(g.mu);
        auto* c = static_cast<BufCtx*>(b->context);
        const std::size_t src_off = tensor_offset(t) + off;
        for (std::size_t done = 0; done < size;) {
            const std::size_t chunk = std::min<std::size_t>(size - done, B::kStagingBytes);
            const bool copied = run_now(
                g,
                [&](CommandList* cl) {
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
        if (!unresolved_submission)
            return;
        Gpu& g = gpu();
        std::lock_guard<std::mutex> lock(g.mu);
        if (g.submitted)
            poll_submission(g);
        unresolved_submission = g.submitted;
    }

    static bool take_phase_stats(D3d12PhaseStats* out) {
        Gpu& g = gpu();
        std::lock_guard<std::mutex> lock(g.mu);
        const bool available = g.ok && !g.disabled;
        if (out)
            *out = available ? g.phase : D3d12PhaseStats{};
        g.phase = D3d12PhaseStats{};
        return available;
    }
};

} // namespace xllama
