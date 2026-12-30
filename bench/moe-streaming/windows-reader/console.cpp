// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#if !defined(XLLAMA_READER_PROBE) || defined(XLLAMA_STORE_SKU)
    #error "Developer Mode Reader test only"
#endif

#include "uwp/windows_held_reader.h"
#include "xllama/llama_batch.h"
#include "xllama/local_knob.h"
#include "xllama/moe_expert_stream.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <winrt/Windows.System.h>

#include <filesystem>
#include <sstream>

namespace {
using namespace xllama::uwp;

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
