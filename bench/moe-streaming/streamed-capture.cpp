// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The streamed arm of the MoE parity campaign (#480, M2.3): feeds the token IDs
// of a resident-reference export through MoeExpertStream and writes the same
// full vocabulary rows. Nothing is sampled, so a divergence cannot change what
// is fed. scripts/moe-parity-campaign.py turns the output into verifier input.

#include "capture-threads.h"
#include "file-identity.h"
#include "ggml-backend.h"
#include "xllama/llama_batch.h"
#include "xllama/llama_raii.h"
#include "xllama/moe_expert_stream.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace {
namespace fs = std::filesystem;
using json = nlohmann::json;
using TokenIds = std::vector<llama_token>;

constexpr int kContext = 512; // the settings of resident-reference.cpp
constexpr int kExportSteps[] = {0, 1, 2, 3, 5, 9};

void write_bytes(const fs::path& path, const char* data, std::streamsize size) {
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    file.write(data, size);
    file.close();
}

json counters(const xllama::MoeCacheCounters& c) {
    return {{"requests", c.requests},
            {"hits", c.hits},
            {"evictions", c.evictions},
            {"requested_bytes", c.requested_bytes},
            {"logical_read_bytes", c.logical_read_bytes}};
}

void run_case(llama_model* model, const xllama::MoeExpertStream& stream, const fs::path& input,
              const fs::path& output, int threads) {
    std::ifstream file(input / "tokens.json");
    const json declared = json::parse(file);
    auto prompt = declared.at("prompt_token_ids").get<TokenIds>();
    auto continuation = declared.at("teacher_forced_token_ids").get<TokenIds>();
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (declared.at("vocab_size") != vocab_size || prompt.empty() ||
        continuation.size() != static_cast<size_t>(kExportSteps[std::size(kExportSteps) - 1]))
        throw std::runtime_error(input.string() + ": tokens do not fit the campaign");

    auto params = llama_context_default_params();
    params.n_ctx = kContext;
    params.n_batch = kContext;
    params.n_ubatch = kContext;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.offload_kqv = false;
    xllama::LlamaContextPtr ctx(llama_init_from_model(model, params));
    if (!ctx)
        throw std::runtime_error("cannot create the streamed context");

    moe_parity::check_threads(ctx.get(), threads);
    fs::create_directory(output);
    const auto before = stream.counters();
    const auto feed = [&](llama_token* ids, int count, int step) {
        xllama::LlamaBatchExtPtr batch(llama_batch_ext_init(ctx.get()));
        const int status = batch && xllama::batch_add_tokens(batch.get(), ids, count,
                                                             xllama::next_batch_pos(ctx.get()))
                               ? llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())
                               : -1;
        if (status != 0)
            throw std::runtime_error("streamed decode returned " + std::to_string(status) + ": " +
                                     stream.error());
        if (std::find(std::begin(kExportSteps), std::end(kExportSteps), step) ==
            std::end(kExportSteps))
            return;
        const float* row = llama_get_logits_ith(ctx.get(), -1);
        if (!row || !std::all_of(row, row + vocab_size, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("missing or nonfinite logit row");
        write_bytes(output / ("row-" + std::to_string(step) + ".bin"),
                    reinterpret_cast<const char*>(row),
                    static_cast<std::streamsize>(vocab_size) * sizeof(float));
    };
    feed(prompt.data(), static_cast<int>(prompt.size()), 0);
    for (size_t i = 0; i < continuation.size(); ++i)
        feed(&continuation[i], 1, static_cast<int>(i) + 1);

    auto delta = stream.counters();
    delta.requests -= before.requests;
    delta.hits -= before.hits;
    delta.evictions -= before.evictions;
    delta.requested_bytes -= before.requested_bytes;
    delta.logical_read_bytes -= before.logical_read_bytes;
    if (delta.requests == 0 || delta.logical_read_bytes == 0)
        throw std::runtime_error("no expert went through the stream");
    const std::string fed = json{{"vocab_size", vocab_size},
                                 {"prompt_token_ids", prompt},
                                 {"continuation_token_ids", continuation},
                                 {"cache", counters(delta)}}
                                .dump(2) +
                            "\n";
    write_bytes(output / "fed.json", fed.data(), static_cast<std::streamsize>(fed.size()));
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: moe-streamed-capture MODEL.gguf RESIDENT_DIR NEW_OUTPUT_DIR SLOTS\n";
        return 2;
    }
    try {
        const fs::path resident = argv[2];
        const fs::path output = argv[3];
        if (fs::exists(output))
            throw std::runtime_error("output directory already exists");
        const int threads = moe_parity::capture_threads();
        const char* disable_fusion = std::getenv("GGML_CPU_DISABLE_FUSION");
        if (!disable_fusion || std::string_view(disable_fusion) != "1")
            throw std::runtime_error("set GGML_CPU_DISABLE_FUSION=1 before launching");
        std::vector<fs::path> cases;
        for (const auto& entry : fs::directory_iterator(resident))
            if (entry.is_directory())
                cases.push_back(entry.path());
        std::sort(cases.begin(), cases.end());
        if (cases.empty())
            throw std::runtime_error("no case in the resident export");

        const auto model_file = moe_parity::file_identity(argv[1]);
        ggml_backend_load_all();
        xllama::MoeExpertStreamOptions options;
        options.slots = std::stoul(argv[4]);
        const auto stream = xllama::MoeExpertStream::open(argv[1], options);
        auto params = llama_model_default_params();
        ggml_backend_dev_t devices[] = {nullptr};
        params.devices = devices;
        params.n_gpu_layers = 0;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.lazy_mode = LLAMA_LAZY_MODE_OFF;
        params.use_extra_bufts = false;
        params.tensor_buft_overrides = stream->tensor_overrides();
        xllama::LlamaModelPtr model(llama_model_load_from_file(argv[1], params));
        if (!model)
            throw std::runtime_error("cannot load the streamed GGUF");
        moe_parity::require_unchanged(argv[1], model_file);
        stream->check_bound();

        fs::create_directories(output);
        for (const auto& input : cases)
            run_case(model.get(), *stream, input, output / input.filename(), threads);
        const auto& plan = stream->plan();
        const std::string summary =
            json{{"threads", threads},
                 {"cache_slots", options.slots},
                 {"arch", plan.arch},
                 {"routed_tensors", plan.routed_tensors},
                 {"routed_bytes", plan.routed_bytes},
                 {"slot_bytes", plan.slot_bytes},
                 {"cache_bytes", plan.cache_bytes},
                 {"cache", counters(stream->counters())},
                 {"model", {{"bytes", model_file.bytes}, {"sha256", model_file.sha256}}}}
                .dump(2) +
            "\n";
        write_bytes(output / "stream.json", summary.data(),
                    static_cast<std::streamsize>(summary.size()));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "streamed capture: " << error.what() << '\n';
        return 1;
    }
}
