// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_queue_double.h"

namespace {
struct BufCtx {
    Handle<Resource> res;
};
struct Buffer {
    void* context;
};
using ggml_backend_buffer_t = Buffer*;
struct ggml_tensor {};
size_t tensor_offset(const ggml_tensor*) {
    return 0;
}
constexpr UINT64 kStagingBytes = 4;

// Verbatim from the pinned revision, emitted beside the executable.
#include "production.inc"

void report(const char* test, const Gpu& g) {
    std::cout << test << " execute=" << g.queue_state.executes
              << " signals=" << g.queue_state.signals
              << " outstanding=" << g.queue_state.outstanding
              << " resets_while_outstanding=" << g.allocator.unsafe_resets;
}
} // namespace

int main() {
    Resource resource;
    BufCtx context{{&resource}};
    Buffer buffer{&context};
    ggml_tensor tensor;

    Gpu read;
    current = &read;
    read.readback_store.bytes.fill(0xdd);
    std::array<unsigned char, 8> destination{};
    weights_get(&buffer, &tensor, destination.data(), 0, destination.size());
    const auto stale = std::count(destination.begin(), destination.end(), 0xdd);
    report("weights_get/rejected", read);
    std::cout << " stale_bytes_delivered=" << stale << '\n';
    assert(stale == 8 && read.queue_state.outstanding == 2 && read.allocator.unsafe_resets == 1);

    Gpu write;
    current = &write;
    const unsigned char payload[] = {1, 1, 1, 1, 2, 2, 2, 2};
    weights_write(&buffer, 0, payload, sizeof(payload), 0);
    report("weights_write/rejected", write);
    std::cout << " staging_first_byte=" << int(write.staging_ptr[0]) << '\n';
    assert(write.staging_ptr[0] == 2 && write.queue_state.outstanding == 2 &&
           write.allocator.unsafe_resets == 1);

    Gpu graph;
    current = &graph;
    const auto record = [](auto*) {};
    const bool first = run_now(graph, record);
    report("run_now/rejected", graph);
    std::cout << " returned_success=" << first << '\n';
    assert(!first && graph.queue_state.outstanding == 1);
    graph.queue_state.reject = false;
    const bool second = run_now(graph, record);
    report("run_now/next_accepted", graph);
    std::cout << " returned_success=" << second << '\n';
    assert(second && graph.queue_state.executes == 2 && graph.allocator.unsafe_resets == 1);

    Gpu removed;
    current = &removed;
    removed.queue_state.reject = false;
    removed.queue_state.removed = true;
    const bool lost = run_now(removed, record);
    report("run_now/accepted_removed", removed);
    std::cout << " returned_success=" << lost << '\n';
    assert(!lost);
}
