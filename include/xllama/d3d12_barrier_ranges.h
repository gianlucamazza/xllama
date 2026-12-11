// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Byte ranges a d3d12 segment dispatch reads and writes, and the UAV-barrier
// decision between consecutive dispatches of one submission (#753). A
// dispatch waits when it reads what an earlier unbarriered dispatch wrote
// (RAW), writes what one read (WAR), or writes what one wrote (WAW).
// Ranges are half-open [lo, hi) byte ranges over mapped host-buffer and
// scratch (xq) addresses; empty ranges never hazard. Staged copies are
// written before submit, so they are not tracked as GPU reads.
// Header-only, WinRT- and D3D12-free, host-testable. The segment submit
// path (PR B) records each dispatch through D3d12BarrierTracker and emits
// one UAV barrier when needs_barrier() says so; until segment dispatch
// lands, the submit path keeps its blanket barriers and this header is
// exercised by host tests only.
#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace xllama {

struct D3d12ByteRange {
    std::uintptr_t lo = 0;
    std::uintptr_t hi = 0; // exclusive; lo == hi is empty and never hazards

    bool empty() const {
        return lo >= hi;
    }
    bool overlaps(const D3d12ByteRange& o) const {
        return !empty() && !o.empty() && lo < o.hi && o.lo < hi;
    }
};

inline D3d12ByteRange d3d12_byte_range(const void* data, std::size_t bytes) {
    const auto lo = reinterpret_cast<std::uintptr_t>(data);
    return {lo, lo + bytes};
}

// A range inside a larger allocation: scratch (xq) slots and tensor views
// (base + view offset) are both addressed this way.
inline D3d12ByteRange d3d12_offset_range(std::uintptr_t base, std::size_t off, std::size_t bytes) {
    return {base + off, base + off + bytes};
}

// The byte extent a dispatch touches through a tensor: its data pointer
// (view offsets already applied by ggml) plus ggml_nbytes, the same strided
// extent the quant cache's needs_flush predicate assumes.
inline D3d12ByteRange d3d12_tensor_byte_range(const ggml_tensor* tensor) {
    return d3d12_byte_range(tensor->data, ggml_nbytes(tensor));
}

inline bool d3d12_any_overlap(const std::vector<D3d12ByteRange>& a,
                              const std::vector<D3d12ByteRange>& b) {
    for (const D3d12ByteRange& x : a)
        for (const D3d12ByteRange& y : b)
            if (x.overlaps(y))
                return true;
    return false;
}

// Records the read/write ranges of the dispatches since the last UAV
// barrier in one submission. needs_barrier() answers for the next dispatch
// and records it either way: when a barrier is taken, everything before it
// is ordered, so the history restarts from the current dispatch.
class D3d12BarrierTracker {
  public:
    bool needs_barrier(const std::vector<D3d12ByteRange>& reads,
                       const std::vector<D3d12ByteRange>& writes) {
        const bool hazard = d3d12_any_overlap(reads, writes_) || // RAW
                            d3d12_any_overlap(writes, reads_) || // WAR
                            d3d12_any_overlap(writes, writes_);  // WAW
        if (hazard)
            reset();
        reads_.insert(reads_.end(), reads.begin(), reads.end());
        writes_.insert(writes_.end(), writes.begin(), writes.end());
        return hazard;
    }

    // An externally emitted barrier (submission start, or the per-dispatch
    // barrier in dispatch-timing mode) orders everything before it.
    void reset() {
        reads_.clear();
        writes_.clear();
    }

  private:
    std::vector<D3d12ByteRange> reads_;
    std::vector<D3d12ByteRange> writes_;
};

} // namespace xllama
