// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Identity-keyed cache of CPU-quantized activations shared by matmuls in one
// d3d12 graph submission. Looked up by tensor owner, data pointer, column
// stride, type and row size — not by address alone. The graph allocator reuses
// memory, so two different tensors can occupy the same address.
// Header-only, WinRT- and D3D12-free, host-testable.
#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace xllama {

inline const ggml_tensor* d3d12_tensor_owner(const ggml_tensor* tensor) {
    while (tensor->view_src)
        tensor = tensor->view_src;
    return tensor;
}

struct D3d12QuantKey {
    const void* owner = nullptr;
    const void* data = nullptr;
    std::size_t stride = 0;
    ggml_type type = GGML_TYPE_F32;
    std::uint32_t row = 0;

    bool operator==(const D3d12QuantKey& o) const {
        return owner == o.owner && data == o.data && stride == o.stride && type == o.type &&
               row == o.row;
    }
};

struct D3d12QuantHit {
    std::size_t off = 0;
    std::uint32_t row = 0;
    int ncols = 0;
};

class D3d12QuantCache {
  public:
    std::optional<D3d12QuantHit> find(const D3d12QuantKey& key, int ncols) const {
        for (const Entry& e : entries_) {
            if (e.key == key && e.ncols >= ncols)
                return D3d12QuantHit{e.off, e.key.row, e.ncols};
        }
        return std::nullopt;
    }

    D3d12QuantHit insert(const D3d12QuantKey& key, std::size_t off, int ncols) {
        entries_.push_back({key, off, ncols});
        return {off, key.row, ncols};
    }

    void note_write(const ggml_tensor* tensor) {
        writes_.push_back(region(tensor));
        invalidate(tensor);
    }

    bool needs_flush(const ggml_tensor* input) const {
        const Region read = region(input);
        for (const Region& write : writes_) {
            // Preserve the producer boundary for views of one GGML owner. Separately
            // bound tensors may also share all or part of the same mapped storage.
            if (write.owner == read.owner ||
                (write.bytes && read.bytes &&
                 (write.address <= read.address ? read.address - write.address < write.bytes
                                                : write.address - read.address < read.bytes)))
                return true;
        }
        return false;
    }

    // #753 segment: a write that lands on a cached copy's source (no flush in
    // between) makes the copy stale, so drop it. The hit predicate mirrors
    // needs_flush above: same owner, or overlapping address ranges (the #766
    // distinct-owner fix), so a segment that skips the flush cannot reuse a
    // q8 copy whose source bytes changed.
    void invalidate(const ggml_tensor* tensor) {
        const Region w = region(tensor);
        const auto stale = [&w](const Entry& entry) {
            const auto address = reinterpret_cast<std::uintptr_t>(entry.key.data);
            const auto bytes = entry.key.stride * static_cast<std::size_t>(entry.ncols);
            return entry.key.owner == w.owner ||
                   (w.bytes && bytes &&
                    (w.address <= address ? address - w.address < w.bytes
                                          : w.address - address < bytes));
        };
        entries_.erase(std::remove_if(entries_.begin(), entries_.end(), stale), entries_.end());
    }

    void clear() {
        writes_.clear();
        entries_.clear();
    }

  private:
    struct Region {
        const ggml_tensor* owner;
        std::uintptr_t address;
        std::size_t bytes;
    };

    static Region region(const ggml_tensor* tensor) {
        return {d3d12_tensor_owner(tensor), reinterpret_cast<std::uintptr_t>(tensor->data),
                ggml_nbytes(tensor)};
    }

    std::vector<Region> writes_;
    struct Entry {
        D3d12QuantKey key;
        std::size_t off = 0;
        int ncols = 0;
    };
    std::vector<Entry> entries_;
};

} // namespace xllama
