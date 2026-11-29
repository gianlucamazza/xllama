// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_compute.h"

#include <d3d12sdklayers.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using namespace xllama::d3d12c;

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::fflush(stderr);
        // A failed assertion can leave the queue gated. Do not unwind live GPU objects.
        std::_Exit(EXIT_FAILURE);
    }
}

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr))
        require(false, hr_message(operation, hr).c_str());
}

void check_debug_messages(ID3D12InfoQueue* info) {
    for (UINT64 i = 0; i < info->GetNumStoredMessagesAllowedByRetrievalFilter(); ++i) {
        SIZE_T size = 0;
        check(info->GetMessage(i, nullptr, &size), "GetMessage size");
        std::vector<unsigned char> bytes(size);
        auto* message = reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
        check(info->GetMessage(i, message, &size), "GetMessage");
        require(message->Severity > D3D12_MESSAGE_SEVERITY_ERROR, message->pDescription);
    }
}

// The slot is the only owner of the recording, both copy buffers and the queue.
// Reading in the destructor lets us validate the orphaned copy at retirement
// without taking a second reference to the readback buffer outside the slot.
struct Copy : ProbeCommands {
    inline static int constructed = 0;
    inline static int readbacks = 0;
    ComPtr<ID3D12Resource> upload;
    ComPtr<ID3D12Resource> readback;
    std::uint32_t expected = 0;

    Copy() {
        ++constructed;
    }

    void prepare(ID3D12Device* warp, std::uint32_t word) {
        device = warp;
        expected = word;
        std::string error;
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&alloc)),
              "CreateCommandAllocator");
        check(device->CreateCommandList(0, desc.Type, alloc.Get(), nullptr, IID_PPV_ARGS(&cl)),
              "CreateCommandList");
        if (!init_fence(error))
            require(false, error.c_str());

        upload = create_buffer(device.Get(), sizeof(word), D3D12_HEAP_TYPE_UPLOAD,
                               D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
                               "upload", &error);
        readback = create_buffer(device.Get(), sizeof(word), D3D12_HEAP_TYPE_READBACK,
                                 D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
                                 "readback", &error);
        require(upload && readback, error.c_str());
        const D3D12_RANGE none{0, 0}, written{0, sizeof(word)};
        void* mapped = nullptr;
        check(upload->Map(0, &none, &mapped), "Map upload");
        std::memcpy(mapped, &word, sizeof(word));
        upload->Unmap(0, &written);
        cl->CopyBufferRegion(readback.Get(), 0, upload.Get(), 0, sizeof(word));
        if (!close_list(error))
            require(false, error.c_str());
    }

    ~Copy() override {
        require(!pending(), "slot released an outstanding copy");
        const D3D12_RANGE range{0, sizeof(expected)}, none{0, 0};
        void* mapped = nullptr;
        check(readback->Map(0, &range, &mapped), "Map retired readback");
        std::uint32_t value = 0;
        std::memcpy(&value, mapped, sizeof(value));
        readback->Unmap(0, &none);
        require(value == expected, "retired copy returned stale bytes");
        ++readbacks;
    }
};

// Match gpustep's ownership boundary: allocator, lists and upload are local
// to a recording. Only the production slot can keep them alive on timeout.
struct SplitCopy : ProbeCommands {
    std::array<std::uint32_t, 2> expected{};
    ComPtr<ID3D12Resource> result;
    inline static int verified = 0;

    void measure(ID3D12Device* warp, ID3D12Fence* gate) {
        device = warp;
        expected = gate ? std::array<std::uint32_t, 2>{0x12345678, 0xfedcba98}
                        : std::array<std::uint32_t, 2>{0xcafef00d, 0xdeadbeef};
        std::string error;
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "split queue");
        if (!init_fence(error))
            require(false, error.c_str());
        ComPtr<ID3D12CommandAllocator> allocator;
        check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)),
              "split allocator");
        auto source =
            create_buffer(warp, sizeof(expected), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                          D3D12_RESOURCE_STATE_GENERIC_READ, "split upload", &error);
        result = create_buffer(warp, sizeof(expected), D3D12_HEAP_TYPE_READBACK,
                               D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
                               "split readback", &error);
        require(source && result, error.c_str());
        const D3D12_RANGE none{0, 0}, written{0, sizeof(expected)};
        void* mapped = nullptr;
        check(source->Map(0, &none, &mapped), "map split upload");
        std::memcpy(mapped, expected.data(), sizeof(expected));
        source->Unmap(0, &written);

        ProbeRecording batch(*this, allocator.Get(), {source.Get(), result.Get()});
        for (std::size_t i = 0; i < expected.size(); ++i) {
            ComPtr<ID3D12GraphicsCommandList> list;
            check(warp->CreateCommandList(0, desc.Type, allocator.Get(), nullptr,
                                          IID_PPV_ARGS(&list)),
                  "split list");
            const auto offset = i * sizeof(expected[0]);
            list->CopyBufferRegion(result.Get(), offset, source.Get(), offset, sizeof(expected[0]));
            if (!batch.close_and_add(list.Get(), error))
                require(false, error.c_str());
        }
        if (gate) {
            check(queue->Wait(gate, 1), "gate split batch");
            require(!batch.run_all(true, error) && pending() &&
                        error == "probe fence completion pending",
                    "gated split batch failed to time out pending");
        } else {
            // Exercise the sync mode as well as the all-list submission.
            for (std::size_t i = 0; i < expected.size(); ++i)
                if (!batch.run_one(i, true, error))
                    require(false, error.c_str());
        }
    }

    ~SplitCopy() override {
        require(!pending(), "retired an outstanding split batch");
        const D3D12_RANGE whole{0, sizeof(expected)}, none{0, 0};
        void* mapped = nullptr;
        check(result->Map(0, &whole, &mapped), "map retired splits");
        require(std::memcmp(mapped, expected.data(), sizeof(expected)) == 0,
                "split readback missing a list");
        result->Unmap(0, &none);
        ++verified;
    }
};

void verify_split_copies(ID3D12Device* device) {
    ComPtr<ID3D12Fence> gate;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)), "create split gate");
    auto& slot = probe_slot();
    require(slot.try_run<SplitCopy>([&](auto& copy) { copy.measure(device, gate.Get()); }),
            "initial splits refused");
    require(!slot.try_run<SplitCopy>([](auto&) {
        require(false, "reused pending split resources");
    }) && SplitCopy::verified == 0,
            "premature split readback");
    check(gate->Signal(1), "release split gate");
    const auto deadline = Clock::now() + 15s;
    while (Clock::now() < deadline) {
        if (slot.try_run<SplitCopy>([&](auto& copy) {
                require(SplitCopy::verified == 1, "old split batch unavailable at recovery");
                copy.measure(device, nullptr);
            })) {
            require(SplitCopy::verified == 2, "fresh split readback missing");
            std::puts("PASS gated multi-list spin wait, isolated recording lifetime and both split "
                      "readbacks");
            return;
        }
        std::this_thread::sleep_for(10ms);
    }
    require(false, "split recovery deadline exceeded");
}

} // namespace

int main() {
    ComPtr<ID3D12Debug> debug;
    check(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)), "D3D12GetDebugInterface");
    debug->EnableDebugLayer();
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter> adapter;
    ComPtr<ID3D12Device> device;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "EnumWarpAdapter");
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)),
          "D3D12CreateDevice(WARP)");
    ComPtr<ID3D12InfoQueue> info;
    check(device.As(&info), "ID3D12InfoQueue");
    ComPtr<ID3D12Fence> gate;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)), "Create gate");

    auto& slot = probe_slot();
    std::string error;
    Clock::duration elapsed{};
    require(slot.try_run<Copy>([&](Copy& copy) {
        copy.prepare(device.Get(), 0x1a2b3c4d);
        check(copy.queue->Wait(gate.Get(), 1), "Wait on closed gate");
        const auto begin = Clock::now();
        const bool complete = copy.execute(error);
        elapsed = Clock::now() - begin;
        require(!complete && copy.pending() && error == "probe fence completion pending",
                "blocked submission did not time out pending");
        require(elapsed >= 4500ms && elapsed < 20s, "five-second wait outside fixture bounds");
        require(!copy.reset_list(nullptr, error) && error == "probe allocator is still in use",
                "reset an in-flight allocator");
    }),
            "initial campaign refused");

    const auto retry_begin = Clock::now();
    for (int i = 0; i < 3; ++i)
        require(!slot.try_run<Copy>([](Copy&) { require(false, "admitted a blocked retry"); }),
                "accepted a blocked retry");
    const auto retry_time = Clock::now() - retry_begin;
    require(retry_time < 4s, "blocked retries incurred another fence timeout");
    require(Copy::constructed == 1 && Copy::readbacks == 0, "extra allocation or early readback");
    std::printf("blocked wait_ms=%.0f three_retries_ms=%.1f campaigns=%d readbacks=%d\n",
                std::chrono::duration<double, std::milli>(elapsed).count(),
                std::chrono::duration<double, std::milli>(retry_time).count(), Copy::constructed,
                Copy::readbacks);

    check(gate->Signal(1), "CPU release of queue gate");
    const auto deadline = Clock::now() + 15s;
    bool recovered = false;
    while (!recovered && Clock::now() < deadline) {
        recovered = slot.try_run<Copy>([&](Copy& fresh) {
            require(Copy::readbacks == 1, "fresh campaign preceded old readback");
            fresh.prepare(device.Get(), 0xfedcba98);
            if (!fresh.execute(error))
                require(false, error.c_str());
        });
        if (!recovered)
            std::this_thread::sleep_for(10ms);
    }
    require(recovered && Copy::constructed == 2 && Copy::readbacks == 2,
            "failed to recover and validate both copies");
    verify_split_copies(device.Get());
    check_debug_messages(info.Get());
    std::printf("PASS WARP debug layer: recovered campaigns=%d verified_readbacks=%d\n",
                Copy::constructed, Copy::readbacks);
}
