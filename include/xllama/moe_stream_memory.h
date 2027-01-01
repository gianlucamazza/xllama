// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace xllama {

enum class MoeLoadStage { Model, Context, Running };

// CPU-only projection in bytes. Supply disjoint upper bounds beyond the pre-open
// process footprint. Both ceilings apply to the whole process including reserve.
// Cache storage is derived from the GGUF and slot count, never supplied twice.
struct MoeStreamMemory {
    uint64_t in_use = 0;
    uint64_t resident_weights = 0; // include alignment and any extra copies
    uint64_t context = 0;          // KV and recurrent state
    uint64_t workspace = 0;
    uint64_t output = 0;
    uint64_t metadata = 0; // provider, runtime and transient load overhead outside the cache
    uint64_t staging = 0;  // zero for direct reads into the arena
    uint64_t reserve = 0;
    uint64_t process_budget = 0;
    uint64_t app_quota = 0;

    // Re-sample after cache allocation. Charge the full metadata allowance
    // through context creation because runtime setup may still allocate it.
    // The sample covers existing allocations, including staging and cache.
    bool fits_remaining(MoeLoadStage stage, uint64_t used, uint64_t quota) const noexcept {
        uint64_t left = process_budget < quota ? process_budget : quota;
        const auto charge = [&left](uint64_t bytes) {
            if (!bytes || bytes > left)
                return false;
            left -= bytes;
            return true;
        };
        if (!charge(used) || !charge(reserve))
            return false;
        switch (stage) {
        case MoeLoadStage::Model:
            if (!charge(resident_weights))
                return false;
            [[fallthrough]];
        case MoeLoadStage::Context:
            return charge(context) && charge(workspace) && charge(output) && charge(metadata);
        case MoeLoadStage::Running:
            return true;
        }
        return false;
    }
};

} // namespace xllama
