// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "tensor_capture_eval.h"
#include "xllama/llama_batch.h"
#include "xllama/llama_raii.h"
#include "xllama/logit_dump.h"
#ifdef _WIN32
    #include "ggml_d3d12_internal.h"
    #include "llama_gpu.h"
    #include "warp_device.h"
#endif

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using nlohmann::json;
namespace fs = std::filesystem;

// Arms. windows-warp runs every knob off; windows-warp-segment turns the #753
// segment knob on (declaration v5 judges it against windows-warp);
// windows-warp-segment-products is that arm again with every weight MUL_MAT and
// its operand captured on the first prompt, for the exact-reference product
// check (scripts/check-matmul-reference.py). Capture adds synchronisation
// points, so that arm's logits and counters are not compared with anything.
static void capture(const std::string& model_path, const json& declaration, const std::string& arm,
                    const fs::path& output) {
    const bool products = arm == "windows-warp-segment-products";
    const bool segment = arm == "windows-warp-segment" || products;
    const bool warp = arm == "windows-warp" || segment;
    llama_model_params mp = llama_model_default_params();
    static ggml_backend_dev_t cpu_only[] = {nullptr};
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = false;
#ifdef _WIN32
    if (arm != "windows-cpu" && !warp)
        throw std::runtime_error("expected windows-cpu, windows-warp, windows-warp-segment or "
                                 "windows-warp-segment-products arm");
    if (segment && declaration.at("schema") != "xllama.control-declaration/v5")
        throw std::runtime_error("a segment arm needs a v5 declaration");
    if (warp) {
        // Explicit options: the run never depends on knob files in the working directory.
        xllama::D3d12BackendOptions options;
        options.segment = segment;
        options.bias_add = segment;
        if (!xllama::ggml_d3d12_set_options(options))
            throw std::runtime_error("D3D12 options: backend already initialised");
        std::string error;
        const auto device = xllama_test::create_warp_device(&error);
        if (!device || !xllama::ggml_d3d12_set_device({device, nullptr}))
            throw std::runtime_error("WARP device: " + error);
        const int want_layers = declaration.value("gpu_layers", 2); // v3: one block + output
        const int layers = xllama::apply_gguf_gpu_layers(want_layers, mp, model_path);
        if (layers != want_layers)
            throw std::runtime_error("D3D12 registration or model placement failed");
        xllama::apply_gguf_gpu_context(layers, cp, cp.n_ubatch);
        if (xllama::ggml_d3d12_snapshot().segment != segment)
            throw std::runtime_error(arm + " D3D12 snapshot.segment does not match the arm");
    }
#else
    if (arm != "linux-cpu")
        throw std::runtime_error("expected linux-cpu reference arm");
#endif
    xllama::TensorCaptureState products_capture;
    if (products) {
        xllama::TensorCaptureSpec spec;
        std::string error;
        // Every weight product of every evaluation, the output layer's included.
        if (!xllama::parse_tensor_capture_spec(
                "result_output;mode=full;max_mb=256;matmul_inputs=result_output", spec, error))
            throw std::runtime_error("capture spec: " + error);
        fs::create_directories(output);
        products_capture.writer =
            std::make_unique<xllama::TensorCaptureWriter>(output.string(), spec);
        cp.cb_eval = xllama::tensor_capture_eval;
        cp.cb_eval_user_data = &products_capture;
    }
    xllama::LlamaModelPtr model(llama_model_load_from_file(model_path.c_str(), mp));
    if (!model)
        throw std::runtime_error("cannot load fixture");
    const auto* vocab = llama_model_get_vocab(model.get());
    const int width = llama_vocab_n_tokens(vocab);
    const int prefill = declaration.at("prefill_tokens"), decode = declaration.at("decode_tokens");
    const bool v3 = declaration.at("schema") == "xllama.control-declaration/v3";
    const int expected_dispatches =
        declaration.at(v3 ? "q4_0_dispatches_per_call" : "dispatches_per_call");
    if (width != declaration.at("vocab_size").get<int>() || prefill <= 1 || decode <= 1)
        throw std::runtime_error("invalid fixture width or phase lengths");

    fs::create_directories(output);
    std::ofstream phases(output / "phases.csv");
    phases.exceptions(std::ios::failbit | std::ios::badbit);
    phases << "prompt,phase,position,tokens,calls,submissions,dispatches,flush_end,flush_input,"
              "flush_scratch\n";
    for (const auto& entry : declaration.at("prompts")) {
        const std::string id = entry.at("id"), text = entry.at("text");
        std::vector<llama_token> tokens(prefill + decode);
        const int count =
            llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()), tokens.data(),
                           static_cast<int>(tokens.size()), true, false);
        if (count != static_cast<int>(tokens.size()))
            throw std::runtime_error("unexpected prompt token count for " + id);
        xllama::LlamaContextPtr ctx(llama_init_from_model(model.get(), cp));
        if (!ctx)
            throw std::runtime_error("context initialization failed");
        xllama::LogitPositionsWriter writer((output / (id + ".bin")).string(), width);
        xllama::LlamaBatchExtPtr batch(llama_batch_ext_init(ctx.get()));
        if (!batch)
            throw std::runtime_error("batch initialization failed");
        for (int start = 0; start < count;) {
            const auto n = start == 0 ? prefill : 1;
            llama_batch_ext_clear(batch.get());
            // Request every vocabulary row, including prefill.
            if (!xllama::batch_add_tokens(batch.get(), tokens.data() + start, n, start,
                                          [](int) { return true; }))
                throw std::runtime_error("batch refused the tokens of " + id);
#ifdef _WIN32
            xllama::ggml_d3d12_take_stats(nullptr);
#endif
            if (products) {
                products_capture.writer->begin_eval();
                products_capture.active = true;
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
                throw std::runtime_error("decode failed for " + id);
            llama_synchronize(ctx.get());
            products_capture.active = false;
            if (llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) != start + n - 1)
                throw std::runtime_error("teacher-forced KV position mismatch");
            std::uint64_t calls = 0, submissions = 0, dispatches = 0;
            std::uint64_t flush_end = 0, flush_input = 0, flush_scratch = 0;
#ifdef _WIN32
            xllama::D3d12PhaseStats stats;
            const bool available = xllama::ggml_d3d12_take_stats(&stats);
            if (warp && !available)
                throw std::runtime_error("D3D12 counters unavailable");
            // The product callback splits the graph at each sampled MUL_MAT.
            if (segment && !products && stats.tracked_bias_submissions == 0)
                throw std::runtime_error(
                    "segment arm did not submit a tracked projection + bias ADD");
            calls = stats.calls;
            submissions = stats.submissions;
            dispatches = stats.dispatches;
            flush_end = stats.flush_end;
            flush_input = stats.flush_input;
            flush_scratch = stats.flush_scratch;
#endif
            const char* phase = start == 0 ? "prefill" : "decode";
            phases << id << ',' << phase << ',' << start << ',' << n << ',' << calls << ','
                   << submissions << ',' << dispatches << ',' << flush_end << ',' << flush_input
                   << ',' << flush_scratch << std::endl;
            // The declared count is the knob-off arm's. The segment arm adds
            // GPU dispatches for the small ops it moves off the CPU, so it may
            // exceed the declared count but never fall below it (#753).
            const auto want = static_cast<std::uint64_t>(expected_dispatches);
            const bool dispatch_ok = segment ? dispatches >= want : dispatches == want;
            if (warp ? (!dispatch_ok || !calls || !submissions)
                     : (calls || submissions || dispatches))
                throw std::runtime_error(arm + " " + id + " " + phase + " position " +
                                         std::to_string(start) +
                                         " dispatches=" + std::to_string(dispatches));
            for (int i = 0; i < n; ++i)
                if (!writer.append(start + i, llama_get_logits_ith(ctx.get(), i)))
                    throw std::runtime_error("failed to write full vocabulary row");
            start += n;
        }
        if (!writer.finish(declaration.at("model"), text, arm, 1, count))
            throw std::runtime_error("failed to finish logit dump");
        if (products)
            break; // one prompt covers every product of every layer
    }
    if (products) {
        const auto& w = *products_capture.writer;
        std::cout << "products capture: records=" << w.records() << " skipped=" << w.skipped()
                  << " bytes=" << w.bytes_written() << '\n';
        if (w.failed() || products_capture.transfers.failed() || w.records() == 0 ||
            w.skipped() != 0)
            throw std::runtime_error("products capture failed or incomplete");
    }
}

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        llama_backend_init();
        capture(argv[1], json::parse(std::ifstream(argv[2])), argv[3], argv[4]);
        llama_backend_free();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
