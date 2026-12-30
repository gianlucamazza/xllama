// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#if !defined(XLLAMA_READER_PROBE) || defined(XLLAMA_STORE_SKU)
    #error "Developer Mode Reader test only"
#endif

#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "uwp/windows_held_reader.h"
#include "xllama/ggml_d3d12.h"
#include "xllama/llama_batch.h"
#include "xllama/local_knob.h"
#include "xllama/moe_expert_stream.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include <winrt/Windows.System.h>

#include <filesystem>
#include <sstream>

namespace {
using namespace xllama::uwp;

bool gpu_case(ggml_backend_t backend, ggml_type type, int k, int rows, int lanes,
              std::ostringstream& result) {
    constexpr int experts = 4;
    constexpr int32_t route[] = {3, 0, 2, 3, 1, -1};
    constexpr int slots = 6;
    const size_t arena = ggml_graph_overhead_custom(32, false) + 16 * ggml_tensor_overhead();
    ggml_context_ptr wc(ggml_init({arena, nullptr, true}));
    ggml_context_ptr xc(ggml_init({arena, nullptr, true}));
    ggml_context_ptr cpu(ggml_init({arena, nullptr, true}));
    if (!wc || !xc || !cpu)
        return false;
    auto* w = ggml_new_tensor_3d(wc.get(), type, k, rows, experts);
    auto* x = ggml_new_tensor_3d(xc.get(), GGML_TYPE_F32, k, lanes, 1);
    auto* ids = ggml_new_tensor_2d(xc.get(), GGML_TYPE_I32, slots, 1);
    auto* y = ggml_mul_mat_id(xc.get(), w, x, ids);
    auto* ref_w = ggml_dup_tensor(cpu.get(), w);
    auto* ref_x = ggml_dup_tensor(cpu.get(), x);
    auto* ref_ids = ggml_dup_tensor(cpu.get(), ids);
    auto* ref = ggml_mul_mat_id(cpu.get(), ref_w, ref_x, ref_ids);
    ggml_backend_buffer_ptr wb(
        ggml_backend_alloc_ctx_tensors_from_buft(wc.get(), xllama::ggml_d3d12_weights_buft()));
    ggml_backend_buffer_ptr xb(ggml_backend_alloc_ctx_tensors(xc.get(), backend));
    ggml_backend_buffer_ptr cb(
        ggml_backend_alloc_ctx_tensors_from_buft(cpu.get(), ggml_backend_cpu_buffer_type()));
    result << " type=" << ggml_type_name(type) << " k=" << k << " rows=" << rows
           << " lanes=" << lanes;
    if (!wb || !xb || !cb || !ggml_backend_supports_op(backend, y))
        return false;
    std::mt19937 rng(481);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> f(static_cast<size_t>(k) * rows);
    for (int e = 0; e < experts; ++e) {
        for (float& v : f)
            v = uni(rng);
        ggml_quantize_chunk(type, f.data(), static_cast<uint8_t*>(ref_w->data) + e * w->nb[2], 0,
                            rows, k, nullptr);
    }
    for (int i = 0; i < k * lanes; ++i)
        static_cast<float*>(ref_x->data)[i] = uni(rng);
    std::memcpy(ref_ids->data, route, sizeof(route));
    ggml_backend_tensor_set(w, ref_w->data, 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, ref_x->data, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, route, 0, sizeof(route));
    std::memset(y->data, 0xff, ggml_nbytes(y));
    auto* ref_graph = ggml_new_graph_custom(cpu.get(), 32, false);
    ggml_build_forward_expand(ref_graph, ref);
    ggml_backend_ptr native(ggml_backend_cpu_init());
    if (!native)
        return false;
    ggml_backend_cpu_set_n_threads(native.get(), 1);
    if (ggml_backend_graph_compute(native.get(), ref_graph) != GGML_STATUS_SUCCESS)
        return false;
    auto* graph = ggml_new_graph_custom(xc.get(), 32, false);
    ggml_build_forward_expand(graph, y);
    xllama::D3d12PhaseStats stats;
    if (!xllama::ggml_d3d12_take_stats(nullptr) ||
        ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS ||
        !xllama::ggml_d3d12_take_stats(&stats))
        return false;
    double worst = 0;
    for (int slot = 0; slot < slots; ++slot) {
        double err = 0, norm = 0;
        for (int r = 0; r < rows; ++r) {
            const double a = static_cast<float*>(ref->data)[slot * rows + r];
            const double b = static_cast<float*>(y->data)[slot * rows + r];
            if (!std::isfinite(a) || !std::isfinite(b) || (route[slot] == -1 && (a != 0 || b != 0)))
                return false;
            err += (a - b) * (a - b);
            norm += a * a;
        }
        if (route[slot] >= 0 && norm == 0)
            return false;
        if (norm > 0)
            worst = std::max(worst, std::sqrt(err / norm));
    }
    result << " dispatches=" << stats.dispatches << " submissions=" << stats.submissions
           << " max_rel_l2=" << worst;
    if (stats.dispatches != 5 || stats.submissions != 1 || stats.flush_end != 1 ||
        stats.flush_input || stats.flush_scratch || worst > 1e-5)
        return false;
    std::memset(ids->data, 0xff, ggml_nbytes(ids));
    std::memset(y->data, 0xff, ggml_nbytes(y));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS ||
        !xllama::ggml_d3d12_take_stats(&stats) || stats.submissions || stats.dispatches ||
        stats.flush_end || stats.flush_input || stats.flush_scratch)
        return false;
    const auto* zeros = static_cast<const float*>(y->data);
    if (!std::all_of(zeros, zeros + ggml_nelements(y), [](float v) { return v == 0; }))
        return false;
    result << " skipped_submissions=" << stats.submissions << "\n";
    return true;
}

std::string gpu_probe() {
    ggml_backend_ptr backend(
        xllama::ggml_d3d12_register() ? ggml_backend_init_by_name("D3D12", nullptr) : nullptr);
    if (!backend)
        return "FAIL D3D12 unavailable\n";
    std::ostringstream result;
    for (int width : {1792, 1536}) {
        if (!gpu_case(backend.get(), GGML_TYPE_Q4_K, 2048, width, 1, result) ||
            !gpu_case(backend.get(), GGML_TYPE_Q4_K, width, 2048, 6, result) ||
            !gpu_case(backend.get(), GGML_TYPE_Q6_K, width, 2048, 6, result))
            return "FAIL gpu-experts\n" + result.str() + "\n";
    }
    return "PASS profile=gpu-experts\n" + result.str();
}

struct Input {
    const char* profile;
    const char* path;
    ExpectedFile expected;
    std::vector<llama_token> prompt{};
    std::vector<llama_token> expected_ids{};
};
const Input inputs[] = {
#include "reader-pins.inc"
};

void require(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}

constexpr uint64_t mib = 1024ULL * 1024ULL;
constexpr uint64_t budget = 3584 * mib;
constexpr uint64_t reserve = 256 * mib;

struct Pressure {
    Clock::time_point deadline;
    uint64_t peak = 0;

    bool stop() noexcept {
        try {
            using Memory = winrt::Windows::System::MemoryManager;
            const auto used = Memory::AppMemoryUsage();
            const auto limit = std::min<uint64_t>(budget, Memory::AppMemoryUsageLimit());
            peak = std::max<uint64_t>(peak, used);
            return !used || used >= limit || limit - used < reserve || Clock::now() >= deadline;
        } catch (...) {
            return true;
        }
    }
};

struct Drain {
    std::shared_ptr<WindowsInputControl> control;
    bool done = false;
    bool finish() noexcept {
        const auto until = Clock::now() + std::chrono::seconds(2);
        while (!done && Clock::now() < until)
            done = control->drain_to_terminal();
        return done;
    }
    ~Drain() {
        if (!done && !finish())
            xllama::log_output("[moe-reader] unresolved I/O, exiting probe process\n");
    }
};

std::string cpu_probe(const Input& input, size_t slots) {
    using Memory = winrt::Windows::System::MemoryManager;
    Pressure pressure{Clock::now() + std::chrono::minutes(5)};
    require(!pressure.stop() && !input.prompt.empty() && input.expected_ids.size() == 3,
            "CPU admission");
    llama_backend_init();
    const auto path = std::filesystem::u8path(xllama::resolve_local_path(input.path)).wstring();
    std::atomic_bool stop{false};
    auto source = open_windows_input_candidate(
        path, input.expected,
        [&](FILE* f, uint64_t size) { return digest_file(f, size, stop, pressure.deadline); },
        pressure.deadline, 1);
    source.validate_binding(source.file, 1);
    xllama::MoeExpertStreamOptions options;
    options.slots = slots;
    options.budget_bytes = 1536 * mib;
    auto& m = options.memory.emplace();
    m.in_use = Memory::AppMemoryUsage();
    m.app_quota = Memory::AppMemoryUsageLimit();
    m.process_budget = budget;
    m.reserve = reserve;
    m.resident_weights = 800 * mib;
    m.context = 128 * mib;
    m.workspace = 256 * mib;
    m.output = 16 * mib;
    m.metadata = 256 * mib;
    m.staging = xllama::staged::stage_limit;
    auto reader = source.make_reader(static_cast<size_t>(m.staging));
    Drain drain{source.control};
    auto stream =
        xllama::MoeExpertStream::open_held(std::shared_ptr<FILE>(source.file_anchor, source.file),
                                           reader, input.expected.bytes, options);
    const auto& plan = stream->plan();
    require(plan.arch == "lfm2moe" && plan.slot_bytes <= m.staging && plan.projected_bytes &&
                !pressure.stop(),
            "CPU plan");
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    params.devices = devices;
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    params.use_extra_bufts = false;
    params.tensor_buft_overrides = stream->tensor_overrides();
    source.validate_binding(source.file, 1);
    xllama::LlamaModelPtr model(stream->load_held_model(params));
    require(model && !pressure.stop(), "CPU model");
    stream->check_bound();
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = false;
    cp.abort_callback = [](void* data) { return static_cast<Pressure*>(data)->stop(); };
    cp.abort_callback_data = &pressure;
    xllama::LlamaContextPtr ctx(llama_init_from_model(model.get(), cp));
    require(ctx && !pressure.stop() && llama_n_threads(ctx.get()) == 4 &&
                llama_n_threads_batch(ctx.get()) == 4,
            "CPU context");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    require(vocab > 0, "missing vocabulary");
    auto tokens = input.prompt;
    std::ostringstream ids;
    for (const auto expected : input.expected_ids) {
        source.validate_binding(source.file, 1);
        xllama::LlamaBatchExtPtr batch(llama_batch_ext_init(ctx.get()));
        require(batch && xllama::batch_add_tokens(batch.get(), tokens.data(),
                                                  static_cast<int>(tokens.size()),
                                                  xllama::next_batch_pos(ctx.get())),
                "CPU batch");
        require(!pressure.stop() &&
                    llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 &&
                    stream->error().empty(),
                "CPU decode");
        const auto* row = llama_get_logits_ith(ctx.get(), -1);
        require(row && std::all_of(row, row + vocab, [](float v) { return std::isfinite(v); }),
                "nonfinite logits");
        const auto next = static_cast<llama_token>(std::max_element(row, row + vocab) - row);
        require(next == expected, "greedy token mismatch");
        ids << ' ' << next;
        tokens.assign(1, next);
    }
    const auto counters = stream->counters();
    require(drain.finish() && !pressure.stop(), "CPU terminal");
    source.validate_terminal(source.file, 1);
    const auto ledger = reader->ledger_after_drain();
    require(counters.requests && counters.logical_read_bytes &&
                counters.logical_read_bytes == ledger.committed_bytes &&
                ledger.submissions == ledger.terminal_operations && !ledger.first_native_error,
            "CPU read ledger");
    std::ostringstream result;
    result << "PASS profile=cpu-" << input.profile << "-" << slots
           << " bytes=" << input.expected.bytes << " projected=" << *plan.projected_bytes
           << " quota=" << m.app_quota << " sampled_usage=" << pressure.peak
           << " cache_bytes=" << plan.cache_bytes << " requests=" << counters.requests
           << " hits=" << counters.hits << " logical_bytes=" << counters.logical_read_bytes
           << " tokens=" << ids.str() << "\n";
    return result.str();
}

std::string probe(const Input& input) {
    const auto path = std::filesystem::u8path(xllama::resolve_local_path(input.path)).wstring();
    const auto deadline = Clock::now() + std::chrono::minutes(5);
    std::atomic_bool stop{false};
    auto admit = [&] {
        return open_windows_input_candidate(
            path, input.expected,
            [&](FILE* f, uint64_t size) { return digest_file(f, size, stop, deadline); }, deadline,
            1);
    };
    auto source = admit();
    const auto hash_ns = source.admission.hash_ns;
    const auto identity = source.admission.identity;
    require(!identity.empty(), "empty identity");
    auto reader = source.make_reader(4096);
    auto control = source.control;
    source.validate_binding(source.file, 1);
    unsigned char data[4096]{};
    unsigned char reference[4096]{};
    auto compare = [&](uint64_t offset) {
        require(_fseeki64(source.file, static_cast<int64_t>(offset), SEEK_SET) == 0 &&
                    fread(reference, 1, sizeof(reference), source.file) == sizeof(reference),
                "reference");
        require(reader->read(offset, data, sizeof(data)) == sizeof(data) &&
                    std::memcmp(data, reference, sizeof(data)) == 0,
                "offset mismatch");
    };
    compare(0);
    require(std::memcmp(data, "GGUF", 4) == 0, "GGUF magic");
    compare(input.expected.bytes / 2);
    control->request_stop(1);
    source.validate_terminal(source.file, 1);
    bool stopped = false;
    data[0] = 0xa5;
    try {
        reader->read(0, data, 1);
    } catch (const StoppedRead&) {
        stopped = true;
    }
    require(stopped && data[0] == 0xa5 && control->drain_to_terminal(), "stop/drain");
    require(!control->renew(1, deadline) && control->renew(2, deadline), "renew");
    source.validate_binding(source.file, 2);
    compare(input.expected.bytes - sizeof(data));
    require(control->drain_to_terminal(), "final drain");
    const auto stats = reader->ledger_after_drain();
    require(stats.submissions == 3 && stats.terminal_operations == 3 && stats.commits == 3 &&
                stats.committed_bytes == 3 * sizeof(data) && !stats.first_native_error,
            "ledger");
    reader.reset();
    source = {};
    control.reset();
    const auto reopened = admit();
    require(reopened.admission.identity == identity, "reopen identity");
    std::ostringstream result;
    result << "PASS profile=" << input.profile << " bytes=" << input.expected.bytes
           << " hash_ns=" << hash_ns << " rehash_ns=" << reopened.admission.hash_ns
           << " reads=" << stats.commits << " committed=" << stats.committed_bytes
           << " quota_mb=" << xllama::app_memory_limit_mb() << " ws_mb=" << xllama::working_set_mb()
           << "\n";
    return result.str();
}
} // namespace

void run_held_reader_probe(const std::string& profile) noexcept {
    try {
        std::string line = "FAIL invalid profile\n";
        if (profile == "gpu-experts")
            line = gpu_probe();
        for (const auto& input : inputs) {
            if (profile == input.profile)
                line = probe(input);
            if (!input.prompt.empty()) {
                for (const size_t slots : {2u, 512u})
                    if (profile ==
                        "cpu-" + std::string(input.profile) + "-" + std::to_string(slots))
                        line = cpu_probe(input, slots);
            }
        }
        xllama::log_output("[moe-reader] " + line);
        if (!xllama::write_local_receipt("moe-reader.txt", line, "done\n"))
            xllama::log_output("[moe-reader] receipt failed\n");
    } catch (const std::exception& e) {
        xllama::log_output("[moe-reader] FAIL ");
        xllama::log_output(e.what());
        xllama::log_output("\n");
        xllama::write_local_receipt("moe-reader.txt", "FAIL reader\n", "done\n");
    } catch (...) {
        xllama::log_output("[moe-reader] FAIL unknown\n");
    }
}
