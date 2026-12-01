// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// A synthetic queue, fence, device and buffers for D3d12Transfer on Linux, and
// the backend description that binds them (QueueDoubleBackend).
#pragma once
#include "ggml_d3d12_transfer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef NDEBUG
    #error "The queue double checks its own state with assert."
#endif

namespace {
using UINT64 = std::uint64_t;
using HRESULT = int;
constexpr HRESULT S_OK = 0;

template <class T> struct Handle {
    T* ptr;
    T* Get() {
        return ptr;
    }
    T* operator->() {
        return ptr;
    }
    explicit operator bool() const {
        return ptr != nullptr;
    }
};
struct Resource : std::enable_shared_from_this<Resource> {
    std::array<unsigned char, 8> bytes{};
    struct Desc {
        UINT64 Width;
    };
    Desc GetDesc() const {
        return {bytes.size()};
    }
};
struct Fence {
    UINT64 completed = 0;
    UINT64 GetCompletedValue() const {
        return completed;
    }
    int SetEventOnCompletion(UINT64, void*) {
        return 0;
    }
};
struct Allocator {
    const unsigned& outstanding;
    unsigned unsafe_resets = 0;
    bool fail_reset = false;
    int Reset() {
        if (fail_reset)
            return -1;
        if (!outstanding)
            return 0;
        ++unsafe_resets;
        return -1;
    }
};
struct Copy {
    Resource* dst = nullptr;
    size_t dst_offset = 0;
    Resource* src = nullptr;
    size_t src_offset = 0;
    size_t size = 0;
};
struct ID3D12GraphicsCommandList {
    Copy copy;
    std::array<std::uintptr_t, 5> roots{};
    void SetComputeRootShaderResourceView(unsigned index, std::uintptr_t address) {
        roots.at(index) = address;
    }
    void SetComputeRootUnorderedAccessView(unsigned index, std::uintptr_t address) {
        roots.at(index) = address;
    }
    bool fail_reset = false, fail_close = false;
    int Reset(Allocator*, void*) {
        copy = {};
        roots = {};
        return fail_reset ? -1 : 0;
    }
    int Close() {
        return fail_close ? -1 : 0;
    }
    void CopyBufferRegion(Resource* dst, size_t dst_offset, Resource* src, size_t src_offset,
                          size_t size) {
        copy = {dst, dst_offset, src, src_offset, size};
    }
};
using ID3D12CommandList = ID3D12GraphicsCommandList;

struct ID3D12CommandQueue {
    unsigned outstanding = 0, executes = 0, signals = 0;
    bool reject = true, removed = false, stall = false;
    unsigned reject_number = 0;
    Copy last_copy;
    void ExecuteCommandLists(unsigned count, ID3D12CommandList** lists) {
        assert(count == 1);
        last_copy = lists[0]->copy;
        ++executes;
        outstanding += count;
    }
    int Signal(Fence* fence, UINT64 value) {
        ++signals;
        if (reject || (reject_number && signals == reject_number))
            return -1; // A live queue still has work from ExecuteCommandLists.
        if (stall)
            return 0;
        complete(fence, value);
        return 0;
    }
    // The pending command is executed only while the fixture still owns its resources.
    void complete(Fence* fence, UINT64 value) {
        if (!removed && outstanding == 1 && last_copy.dst) {
            assert(last_copy.src_offset + last_copy.size <= last_copy.src->bytes.size());
            assert(last_copy.dst_offset + last_copy.size <= last_copy.dst->bytes.size());
            std::memcpy(last_copy.dst->bytes.data() + last_copy.dst_offset,
                        last_copy.src->bytes.data() + last_copy.src_offset, last_copy.size);
        }
        last_copy = {};
        fence->completed = removed ? UINT64_MAX : value;
        outstanding = 0;
    }
};
using ID3D12Resource = Resource;
using D3D12_GPU_VIRTUAL_ADDRESS = std::uintptr_t;
struct ResourceRef {
    void operator=(Resource* resource) {
        owner = resource->shared_from_this();
    }
    Resource* operator->() const {
        return owner.get();
    }
    Resource* Get() const {
        return owner.get();
    }
    std::shared_ptr<Resource> owner;
};
struct BoundResource {
    ResourceRef resource;
    const std::uint8_t* host = nullptr;
    std::size_t bytes = 0;
};
struct Device {
    ID3D12CommandQueue& queue;
    int GetDeviceRemovedReason() const {
        return queue.removed ? -1 : 0;
    }
};
using xllama::D3d12PhaseStats;
// The fields D3d12Transfer reads, grouped as in the backend's Gpu
// (src/bridge/ggml_d3d12_gpu.h).
struct Gpu {
    // `issued` is the fence value of the last submission before this state existed.
    explicit Gpu(UINT64 issued = 0) : lifetime(issued) {}
    ID3D12CommandQueue queue_state;
    Device device_state{queue_state};
    Handle<Device> device{&device_state};
    Fence copy_fence;
    Handle<Fence> submission_fence{&copy_fence};
    struct Lifetime {
        explicit Lifetime(UINT64 issued) : submission(issued) {}
        std::vector<BoundResource> bound_resources;
        xllama::d3d12c::Submission submission;
        bool disabled = false;
        std::atomic<bool> removed_reason_logged{false};
    } lifetime;
    struct Init {
        bool ok = true;
    } init;
    struct Stats {
        D3d12PhaseStats phase;
        std::mutex mu;
    } stats;
    Allocator allocator{queue_state.outstanding};
    ID3D12CommandList list;
    Handle<ID3D12CommandQueue> queue{&queue_state};
    Handle<Allocator> alloc{&allocator};
    Handle<ID3D12GraphicsCommandList> cl{&list};
    struct Scratch {
        Resource readback_store, staging_store;
        Handle<Resource> readback{&readback_store}, staging{&staging_store};
        unsigned char* readback_ptr = readback_store.bytes.data();
        unsigned char* staging_ptr = staging_store.bytes.data();
    } scratch;
};
Gpu* current;

// Model the last COM owner with a shared_ptr so a weak observer can detect its
// destruction without touching the allocation. The queue only runs copies in
// the accepted control. No command runs after the buffer is freed.
struct BufCtx {
    std::shared_ptr<Resource> owner = std::make_shared<Resource>();
    Handle<Resource> res{owner.get()};
    std::uintptr_t va = reinterpret_cast<std::uintptr_t>(owner->bytes.data());
    std::uint8_t* host = nullptr;
    bool is_host = false;
};

// What D3d12Transfer needs to know about this double.
struct QueueDoubleBackend {
    using Gpu = ::Gpu;
    using BufCtx = ::BufCtx;
    using CommandList = ID3D12GraphicsCommandList;
    using SubmittedList = ID3D12CommandList;
    using Resource = ::Resource;
    using GpuAddress = std::uintptr_t;
    using Result = HRESULT;
    static constexpr Result kOk = S_OK;
    static constexpr UINT64 kStagingBytes = 4;
    static bool failed(Result result) {
        return result < 0;
    }
    static Gpu& gpu() {
        return *current;
    }
    static Gpu* gpu_if_ready() {
        return current;
    }
    // The synthetic queue behind a d3d12c::Submission, on the real clock.
    struct Native {
        Gpu& g;
        bool signal(UINT64 target) {
            return g.queue->Signal(g.submission_fence.Get(), target) >= 0;
        }
        UINT64 completed() {
            return g.submission_fence->GetCompletedValue();
        }
        bool device_removed() {
            return g.device->GetDeviceRemovedReason() < 0;
        }
        bool arm(UINT64) {
            return false;
        }
        bool wait_event(std::chrono::milliseconds) {
            return false;
        }
        void yield() {}
        void sleep() {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::chrono::steady_clock::time_point now() {
            return std::chrono::steady_clock::now();
        }
    };
    static Native native(Gpu& g) {
        return {g};
    }
    static void log(const char*) {}
};
using Transfer = xllama::D3d12Transfer<QueueDoubleBackend>;
} // namespace
