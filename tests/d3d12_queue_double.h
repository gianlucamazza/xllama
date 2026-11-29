// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Linux stand-ins for synchronous submission and transfer receipts.
#pragma once
#include "d3d12_compute.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>

#ifdef NDEBUG
    #error "Build the evidence replay with assertions enabled."
#endif

namespace {
using xllama::d3d12c::wait_accepted_fence;
using UINT64 = std::uint64_t;
using DWORD = unsigned;
constexpr DWORD WAIT_OBJECT_0 = 0, WAIT_TIMEOUT = 258;
bool SUCCEEDED(int result) {
    return result >= 0;
}
bool FAILED(int result) {
    return result < 0;
}
void YieldProcessor() {}
#ifndef XLLAMA_CHECKED_WEIGHTS
DWORD WaitForSingleObject(void*, int) {
    return WAIT_TIMEOUT;
}
#endif

template <class T> struct Handle {
    T* ptr;
    T* Get() {
        return ptr;
    }
    T* operator->() {
        return ptr;
    }
};
struct Resource : std::enable_shared_from_this<Resource> {
    std::array<unsigned char, 8> bytes{};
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
    bool fail_reset = false, fail_close = false;
    int Reset(Allocator*, void*) {
        copy = {};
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
#ifdef XLLAMA_CHECKED_WEIGHTS
using ID3D12Resource = Resource;
struct WeightRef {
    std::shared_ptr<Resource> owner;
    void operator=(Resource* resource) {
        owner = resource->shared_from_this();
    }
    explicit operator bool() const {
        return static_cast<bool>(owner);
    }
    void Reset() {
        owner.reset();
    }
};
struct Device {
    ID3D12CommandQueue& queue;
    int GetDeviceRemovedReason() const {
        return queue.removed ? -1 : 0;
    }
};
void log_output(const char*) noexcept {}
#endif

struct QueueFence {
    Handle<Fence> fence_;
    struct {
        void* h = nullptr;
    } event_{};
    UINT64 value_ = 0;
#ifdef XLLAMA_CHECKED_WEIGHTS
    bool signal_and_wait(ID3D12CommandQueue*, bool) {
        assert(false && "this regression exercises weight transfers only");
        return false;
    }
#else
    bool signal_and_wait(ID3D12CommandQueue*, bool);
#endif
};
struct D3d12PhaseStats {
    double record_ms = 0, exec_wait_ms = 0;
    unsigned submissions = 0;
};
struct Gpu {
    ID3D12CommandQueue queue_state;
#ifdef XLLAMA_CHECKED_WEIGHTS
    Device device_state{queue_state};
    Handle<Device> device{&device_state};
    Fence copy_fence;
    Handle<Fence> weight_fence{&copy_fence};
    WeightRef pending_weight;
    UINT64 weight_target = 0;
    bool weight_marked = false;
    bool disabled = false;
#endif
    Fence fence_state;
    Allocator allocator{queue_state.outstanding};
    ID3D12CommandList list;
    Handle<ID3D12CommandQueue> queue{&queue_state};
    Handle<Allocator> alloc{&allocator};
    Handle<ID3D12GraphicsCommandList> cl{&list};
    QueueFence fence{{&fence_state}};
    Resource readback_store, staging_store;
    Handle<Resource> readback{&readback_store}, staging{&staging_store};
    unsigned char* readback_ptr = readback_store.bytes.data();
    unsigned char* staging_ptr = staging_store.bytes.data();
    std::mutex mu;
};
Gpu* current;
Gpu& gpu() {
    return *current;
}
} // namespace
