// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Optional CPU expert streaming (#480): the routed per-expert matrices of a MoE
// GGUF stay in the file and are read, one expert at a time, into the bounded
// MoeExpertCache while CPU MUL_MAT_ID runs. Everything else loads resident.
//
// Only in a build configured with XLLAMA_ENABLE_MOE_STREAMING, whose llama.cpp
// carries patches/moe/ (the CPU expert-stream buffer type, ggml-cpu.h). WinRT-free.

#pragma once

#include "ggml-backend.h"
#include "llama.h"
#include "xllama/moe_expert_cache.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>

namespace xllama {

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
};

struct MoeExpertStreamOptions {
    size_t slots = 2;        // cache slots, each as large as the largest routed expert
    size_t budget_bytes = 0; // independent cache ceiling, zero disables only this check
    std::optional<MoeStreamMemory> memory; // absent for unbudgeted host parity runs
};

struct MoeExpertStreamPlan {
    std::string arch;
    size_t routed_tensors = 0;
    uint64_t routed_bytes = 0;               // what stays in the file
    uint64_t non_routed_bytes = 0;           // GGUF payload floor, excluding file padding
    size_t slot_bytes = 0;                   // largest routed expert slice
    std::optional<uint64_t> projected_bytes; // populated only for a checked process projection
    size_t cache_bytes = 0;                  // MoeExpertCache::required_bytes for the slots
};

// Threading contract (MoeExpertCache): open() and every llama_decode of the model
// run on one thread, which ggml's CPU backend makes the coordinator of each
// MUL_MAT_ID. The model must be freed before this object.
class MoeExpertStream {
  public:
    // Reads the GGUF header and refuses, before allocating the expert cache, a split
    // GGUF, an architecture outside moe_streaming.h, an expert tensor the table
    // does not route, an unsupported expert type or layout, or a cache above the
    // budget. With memory supplied, reject incomplete inputs, overflow and either
    // process ceiling being exceeded. Throws std::runtime_error naming the reason.
    static std::unique_ptr<MoeExpertStream> open(const std::string& gguf_path,
                                                 const MoeExpertStreamOptions& options);
    // The trusted caller binds the offset reader to this same verified, immutable
    // file. The stream retains both owners. Never use the stdio cursor concurrently.
    // Destroy the context and model before releasing the stream.
    static std::unique_ptr<MoeExpertStream> open_held(std::shared_ptr<FILE> file,
                                                      std::shared_ptr<MoeExpertReader> reader,
                                                      uint64_t bytes,
                                                      const MoeExpertStreamOptions& options);
    // Requires CPU, no mapping, lazy loading or extra buffers, and this stream's tensor overrides.
    llama_model* load_held_model(llama_model_params params) const;
    ~MoeExpertStream();
    MoeExpertStream(const MoeExpertStream&) = delete;
    MoeExpertStream& operator=(const MoeExpertStream&) = delete;

    const MoeExpertStreamPlan& plan() const noexcept;

    // Put these in llama_model_params::tensor_buft_overrides (NULL-terminated,
    // valid while this object lives). Routed tensors then go to the expert-stream
    // buffer type and llama.cpp never reads their bytes at load.
    const llama_model_tensor_buft_override* tensor_overrides() const noexcept;
    ggml_backend_buffer_type_t buffer_type() const noexcept;

    // After llama_model_load_from_file: throws unless every routed tensor of the
    // GGUF was allocated in the expert-stream buffer with its file shape and type.
    void check_bound() const;

    // A set flag makes the next expert read fail as cancelled.
    void set_stop(const std::atomic_bool* stop) noexcept;

    // Why the last acquire failed (a failed decode); empty when none did.
    const std::string& error() const noexcept;
    const MoeCacheCounters& counters() const noexcept;

    struct Impl; // opaque; public only for the ggml provider callbacks

  private:
    static std::unique_ptr<MoeExpertStream> open_impl(const std::string& gguf_path,
                                                      const MoeExpertStreamOptions& options,
                                                      std::unique_ptr<Impl> impl);
    explicit MoeExpertStream(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace xllama
