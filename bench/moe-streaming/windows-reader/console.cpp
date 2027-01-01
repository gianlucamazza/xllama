// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#if !defined(XLLAMA_READER_PROBE) || defined(XLLAMA_STORE_SKU)
    #error "Developer Mode Reader test only"
#endif

#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "layer-trace.h"
#include "reader-drain.h"
#include "uwp/windows_held_reader.h"
#include "xllama/ggml_d3d12.h"
#include "xllama/llama_batch.h"
#include "xllama/local_knob.h"
#include "xllama/moe_expert_stream.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/reasoning_budget.h"
#include "xllama/streamed_job.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <winrt/Windows.System.h>

#include <filesystem>
#include <fstream>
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

using xllama::MoeLoadStage;

struct Pressure {
    const xllama::MoeStreamMemory& memory;
    Clock::time_point deadline;
    uint64_t peak = 0;

    bool stop(MoeLoadStage stage = MoeLoadStage::Running, bool* inject = nullptr) noexcept {
        try {
            using Memory = winrt::Windows::System::MemoryManager;
            const auto used = Memory::AppMemoryUsage();
            const auto limit = Memory::AppMemoryUsageLimit();
            peak = std::max<uint64_t>(peak, used);
            if (!memory.fits_remaining(stage, used, limit) || Clock::now() >= deadline)
                return true;
            if (!inject)
                return false;
            // Only a valid, admitted sample can witness synthetic pressure.
            // Admission above proves reserve > 0 and used + reserve fits.
            *inject = !memory.fits_remaining(stage, used, used + memory.reserve - 1);
            return *inject;
        } catch (...) {
            return true;
        }
    }
};

// Fixed ChatML fixtures on the two pinned tokenizers. For 24B prefill the same
// reasoning close used for a zero budget, then let the model end each turn.
std::vector<llama_token> turn_input(const llama_vocab* vocab, bool first, llama_token previous,
                                    bool close) {
    std::string text = first ? "" : "\n";
    text += "<|im_start|>user\n";
    text += first ? "Reply with only the digit 7." : "Repeat the digit.";
    text += "<|im_end|>\n<|im_start|>assistant\n";
    if (close) {
        text += "<think>";
        text += xllama::reasoning_budget_close_text();
        text += "\n\n";
    }
    std::vector<llama_token> tokens(63);
    const int count = llama_tokenize(vocab, text.data(), static_cast<int>(text.size()),
                                     tokens.data(), 63, first, true);
    require(count > 0 && count <= 63, "turn tokenization");
    tokens.resize(count);
    if (!first)
        tokens.insert(tokens.begin(), previous);
    return tokens;
}

// Race a targeted Stop with a staged read between two clean graph boundaries.
// Distinguish a stop before submission, a completed transfer and a real cancel.
uint64_t interrupt_read(WindowsInputCandidate& source, WindowsReader& reader, ReaderDrain& drain,
                        Clock::time_point deadline, std::ostringstream& facts) {
    auto control = source.control;
    require(drain.finish() && drain.renew(2, deadline), "stop turn");
    source.validate_binding(source.file, 2);
    const auto before = reader.ledger_after_drain();
    std::vector<unsigned char> data(xllama::staged::stage_limit, 0xa5);
    std::atomic_bool started{false};
    std::thread stopper([&] {
        while (!started.load(std::memory_order_acquire))
            std::this_thread::yield();
        const auto until = Clock::now() + std::chrono::microseconds(50);
        while (Clock::now() < until)
            std::this_thread::yield();
        control->request_stop(2);
    });
    bool stopped = false;
    try {
        started.store(true, std::memory_order_release);
        require(reader.read(0, data.data(), data.size()) == data.size(), "stop read size");
    } catch (const StoppedRead&) {
        stopped = true;
    } catch (...) {
        stopper.join();
        throw;
    }
    stopper.join();
    require(drain.finish(), "stop terminal");
    source.validate_terminal(source.file, 2);
    const auto after = reader.ledger_after_drain();
    require(after.submissions == after.terminal_operations, "stop ledger");
    if (stopped)
        require(std::all_of(data.begin(), data.end(), [](unsigned char b) { return b == 0xa5; }) &&
                    after.commits == before.commits,
                "cancelled bytes");
    unsigned char sentinel = 0xa5;
    bool refused = false;
    try {
        reader.read(0, &sentinel, 1);
    } catch (const StoppedRead&) {
        refused = true;
    }
    require(refused && sentinel == 0xa5 && drain.finish(), "late read");
    require(
        reader.cause_after_drain() == Cause::stopped &&
            (!after.first_native_error || (after.first_native_error == ERROR_OPERATION_ABORTED &&
                                           after.cancellations > before.cancellations)),
        "stop cause");
    require(!drain.renew(2, deadline) && drain.renew(3, deadline), "next turn");
    control->request_stop(2);
    source.validate_binding(source.file, 3);
    facts << " stop_submitted=" << (after.submissions - before.submissions)
          << " stop_committed=" << (after.commits - before.commits)
          << " cancels=" << (after.cancellations - before.cancellations)
          << " stop_error=" << after.first_native_error;
    return after.committed_bytes - before.committed_bytes;
}

enum class CpuMode { Smoke, Turns, Trace, Control, Layers, Decode, LateDecode, Stop, LowMemory };

// Only armed for a recovery fixture. Poll on the graph coordinator, after
// expert work has begun, without inspecting cache counters on a live graph.
struct GraphAbort {
    Pressure& pressure;
    WindowsInputControl& control;
    CpuMode mode;
    int polls = 0;
    bool injected = false;
    bool armed = false;
    Clock::time_point requested{};

    static bool poll(void* data) noexcept {
        auto& self = *static_cast<GraphAbort*>(data);
        if (!self.armed || ++self.polls != 350)
            return self.pressure.stop();
        self.requested = Clock::now();
        if (self.mode == CpuMode::LowMemory)
            return self.pressure.stop(MoeLoadStage::Running, &self.injected);
        if (self.pressure.stop())
            return true;
        if (self.mode == CpuMode::Stop) {
            self.control.request_stop(1);
            self.injected = true;
        }
        return self.injected;
    }
};

std::string cpu_probe(const Input& input, size_t slots, CpuMode mode, const std::string& profile,
                      const xllama::StreamedJob& job, Clock::time_point* requested = nullptr,
                      bool abort_decode = false) {
    using Memory = winrt::Windows::System::MemoryManager;
    const bool layers =
        mode == CpuMode::Layers || mode == CpuMode::Decode || mode == CpuMode::LateDecode;
    const bool aborting = mode == CpuMode::Stop || mode == CpuMode::LowMemory;
    const bool turns = mode != CpuMode::Smoke && !layers && !aborting;
    const bool trace = mode == CpuMode::Trace || mode == CpuMode::Control;
    xllama::MoeExpertStreamOptions options;
    auto& m = options.memory.emplace();
    m.process_budget = budget;
    m.reserve = reserve;
    Pressure pressure{m, Clock::now() + std::chrono::minutes(turns ? 12 : 5)};
    require(job.current() && !pressure.stop() && !input.prompt.empty() &&
                input.expected_ids.size() == 3,
            "CPU admission");
    llama_backend_init();
    const auto path = std::filesystem::u8path(xllama::resolve_local_path(input.path)).wstring();
    std::atomic_bool stop{false};
    auto source = open_windows_input_candidate(
        path, input.expected,
        [&](FILE* f, uint64_t size) { return digest_file(f, size, stop, pressure.deadline); },
        pressure.deadline, 1);
    source.validate_binding(source.file, 1);
    options.slots = slots;
    options.budget_bytes = 1536 * mib;
    m.in_use = Memory::AppMemoryUsage();
    m.app_quota = Memory::AppMemoryUsageLimit();
    m.resident_weights = 800 * mib;
    m.context = 128 * mib;
    m.workspace = 256 * mib;
    m.output = 16 * mib;
    m.metadata = 256 * mib;
    m.staging = xllama::staged::stage_limit;
    auto reader = source.make_reader(static_cast<size_t>(m.staging));
    std::unique_ptr<xllama::MoeExpertStream> stream;
    xllama::LlamaModelPtr model;
    GraphAbort abort{pressure, *source.control, mode};
    LayerTrace capture;
    capture.decode_steps = mode == CpuMode::LateDecode ? 58 : mode == CpuMode::Decode ? 10 : 0;
    xllama::LlamaContextPtr ctx;
    ReaderDrain drain{source.control};
    stream =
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
    require(job.current(), "stale selection");
    require(!pressure.stop(MoeLoadStage::Model), "CPU weight headroom");
    model.reset(stream->load_held_model(params));
    require(model && !pressure.stop(), "CPU model");
    stream->check_bound();
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = false;
    cp.abort_callback = GraphAbort::poll;
    cp.abort_callback_data = &abort;
    if (layers) {
        capture.file.open(std::filesystem::u8path(xllama::resolve_local_path("moe-reader.layers")),
                          std::ios::binary | std::ios::trunc);
        require(capture.file.good(), "layer trace open");
        cp.cb_eval = LayerTrace::eval;
        cp.cb_eval_user_data = &capture;
    }
    require(job.current() && !pressure.stop(MoeLoadStage::Context), "CPU context headroom");
    ctx.reset(llama_init_from_model(model.get(), cp));
    require(ctx && !pressure.stop() && llama_n_threads(ctx.get()) == 4 &&
                llama_n_threads_batch(ctx.get()) == 4,
            "CPU context");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    require(vocab > 0, "missing vocabulary");
    // Fixed prompts only. Stream one row at a time to keep the memory bound
    // independent of reply length. Only a completed receipt validates the file.
    std::ofstream rows;
    std::ostringstream trace_ids;
    if (trace) {
        require(vocab == 128000, "trace vocabulary");
        rows.open(std::filesystem::u8path(xllama::resolve_local_path("moe-reader.f32")),
                  std::ios::binary | std::ios::trunc);
        require(rows.good(), "trace open");
    }
    uint64_t turn = 1;
    auto process = [&](const std::vector<llama_token>& tokens) {
        require(job.current(), "selection changed");
        source.validate_binding(source.file, turn);
        xllama::LlamaBatchExtPtr batch(llama_batch_ext_init(ctx.get()));
        require(batch && xllama::batch_add_tokens(batch.get(), tokens.data(),
                                                  static_cast<int>(tokens.size()),
                                                  xllama::next_batch_pos(ctx.get())),
                "CPU batch");
        require(!pressure.stop(), "CPU headroom");
        return llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    };
    auto decode = [&](const std::vector<llama_token>& tokens) {
        require(process(tokens) == 0 && stream->error().empty(), "CPU decode");
        const auto* row = llama_get_logits_ith(ctx.get(), -1);
        require(row && std::all_of(row, row + vocab, [](float v) { return std::isfinite(v); }),
                "nonfinite logits");
        const auto next = static_cast<llama_token>(std::max_element(row, row + vocab) - row);
        if (trace) {
            rows.write(reinterpret_cast<const char*>(row),
                       static_cast<std::streamsize>(vocab) * sizeof(float));
            require(rows.good(), "trace write");
            trace_ids << ' ' << next;
        }
        return next;
    };
    std::ostringstream ids;
    uint64_t extra = 0;
    if (aborting) {
        require(requested, "missing abort timing");
        auto tokens = turn_input(llama_model_get_vocab(model.get()), true, LLAMA_TOKEN_NULL, false);
        if (abort_decode) {
            const auto first = decode(tokens);
            require(first == 124901, "recovery prefill");
            tokens.assign(1, first);
        }
        const auto before = stream->counters().requests;
        abort.armed = true;
        const int rc = process(tokens);
        require(rc == 2 && abort.injected && abort.polls == 350 && stream->error().empty() &&
                    stream->counters().requests > before,
                "graph abort missing");
        if (abort_decode)
            ids << " prefill_requests=" << before;
        *requested = abort.requested;
        require(drain.finish(), "abort terminal");
        if (mode == CpuMode::Stop) {
            unsigned char sentinel = 0xa5;
            bool refused = false;
            try {
                reader->read(0, &sentinel, 1);
            } catch (const StoppedRead&) {
                refused = true;
            }
            require(refused && sentinel == 0xa5, "late graph read");
        }
        ids << " abort_rc=" << rc << " polls=" << abort.polls;
    } else if (layers) {
        const auto tokens =
            turn_input(llama_model_get_vocab(model.get()), true, LLAMA_TOKEN_NULL, false);
        require(tokens.size() == 17 && vocab == 128000, "layer fixture");
        auto next = decode(tokens);
        require(next == 124901, "first token");
        if (capture.decode_steps) {
            ids << " generated=" << next;
            for (int step = 2; step <= capture.decode_steps; ++step) {
                next = decode({next});
                ids << ',' << next;
            }
        }
        require(capture.finish(), "layer trace incomplete");
        ids << " layers=" << capture.layers << " routers=" << capture.routers
            << " payload=" << capture.bytes << " next=" << next << " prompt=";
        for (auto token : tokens)
            ids << ' ' << token;
    } else if (turns) {
        const auto* vocabulary = llama_model_get_vocab(model.get());
        const bool close = std::string(input.profile) == "24b";
        llama_token last = LLAMA_TOKEN_NULL;
        for (int i = 1; i <= 2; ++i) {
            auto tokens = turn_input(vocabulary, i == 1, last, close);
            if (trace) {
                trace_ids << "\nprompt" << i;
                for (auto token : tokens)
                    trace_ids << ' ' << token;
                trace_ids << "\ngenerated" << i;
            }
            int generated = 0;
            // Pinned tokenizers: after </think> expect LF, 7 and <|im_end|>.
            // The 24B fixture already includes the close and whitespace.
            const llama_token answer[] = {207, 31, 124900};
            int visible = close ? 1 : -1;
            do {
                require(++generated <= 190, "turn limit");
                last = decode(tokens);
                if (visible >= 0) {
                    require(visible < 3 && last == answer[visible], "turn answer");
                    ++visible;
                } else if (last == 124902)
                    visible = 0;
                if (llama_vocab_is_eog(vocabulary, last)) {
                    require(visible == 3, "early turn end");
                    break;
                }
                tokens.assign(1, last);
            } while (true);
            ids << " turn" << i << "_tokens=" << generated;
            if (i == 1) {
                if (mode == CpuMode::Control) {
                    require(drain.finish() && drain.renew(3, pressure.deadline), "control renewal");
                } else {
                    extra = interrupt_read(source, *reader, drain, pressure.deadline, ids);
                }
                turn = 3;
            }
        }
        ids << " eog=2";
        if (trace) {
            rows.close();
            require(rows.good(), "trace close");
            ids << " vocab=" << vocab << trace_ids.str();
        }
    } else {
        auto tokens = input.prompt;
        for (const auto expected : input.expected_ids) {
            const auto next = decode(tokens);
            require(next == expected, "greedy token mismatch");
            ids << ' ' << next;
            tokens.assign(1, next);
        }
    }
    const auto counters = stream->counters();
    require(drain.finish() && !pressure.stop() && job.current(), "CPU terminal");
    source.validate_terminal(source.file, turn);
    const auto ledger = reader->ledger_after_drain();
    require(counters.requests && counters.logical_read_bytes &&
                counters.logical_read_bytes + extra == ledger.committed_bytes &&
                ledger.submissions == ledger.terminal_operations &&
                (!ledger.first_native_error ||
                 (turns && ledger.first_native_error == ERROR_OPERATION_ABORTED &&
                  ledger.cancellations)),
            "CPU read ledger");
    std::ostringstream result;
    result << "PASS profile=" << profile << " bytes=" << input.expected.bytes
           << " projected=" << *plan.projected_bytes << " quota=" << m.app_quota
           << " sampled_usage=" << pressure.peak << " cache_bytes=" << plan.cache_bytes
           << " requests=" << counters.requests << " hits=" << counters.hits
           << " logical_bytes=" << counters.logical_read_bytes
           << (mode == CpuMode::Smoke ? " tokens=" : "") << ids.str() << "\n";
    return result.str();
}

// Retire each interrupted graph and its verified file before acquiring
// a new slot. Never resume a partially updated recurrent context.
std::string recovery(const Input& input, xllama::ModelWriteGate& writers, bool abort_decode) {
    auto& hub = xllama::session_hub();
    auto& compute = xllama::process_compute_job_admission();
    std::ostringstream result;
    result << "PASS profile=" << (abort_decode ? "recover-decode-8b" : "recover-8b")
           << " bytes=" << input.expected.bytes << "\n";
    for (auto mode : {CpuMode::Stop, CpuMode::LowMemory, CpuMode::Smoke}) {
        const auto slots = mode == CpuMode::LowMemory ? 512u : 2u;
        const auto phase = mode == CpuMode::Stop        ? "stop"
                           : mode == CpuMode::LowMemory ? "pressure"
                                                        : "retry";
        Clock::time_point requested{};
        std::string line;
        {
            xllama::StreamedJob job(hub, compute, writers, hub.model_selection.begin());
            require(job.current(), "recovery slot busy");
            line = cpu_probe(input, slots, mode, phase, job, &requested, abort_decode);
            require(job.current(), "recovery selection");
        }
        const auto released = Clock::now();
        result << line;
        if (mode != CpuMode::Smoke) {
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(released - requested).count();
            result << "released_ms=" << ms
                   << " usage_after=" << winrt::Windows::System::MemoryManager::AppMemoryUsage()
                   << "\n";
        }
    }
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
    Ledger stats{};
    {
        ReaderDrain drain{control};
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
        require(stopped && data[0] == 0xa5 && drain.finish(), "stop/drain");
        require(!drain.renew(1, deadline) && drain.renew(2, deadline), "renew");
        source.validate_binding(source.file, 2);
        compare(input.expected.bytes - sizeof(data));
        require(drain.finish(), "final drain");
        stats = reader->ledger_after_drain();
        require(stats.submissions == 3 && stats.terminal_operations == 3 && stats.commits == 3 &&
                    stats.committed_bytes == 3 * sizeof(data) && !stats.first_native_error,
                "ledger");
    }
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

void run_held_reader_probe(const std::string& profile, xllama::ModelWriteGate& writers) noexcept {
    try {
        std::string line = "FAIL invalid profile\n";
        if (profile == "gpu-experts")
            line = gpu_probe();
        for (const auto& input : inputs) {
            if (profile == input.profile)
                line = probe(input);
            if ((profile == "recover-8b" || profile == "recover-decode-8b") &&
                std::string(input.profile) == "8b")
                line = recovery(input, writers, profile == "recover-decode-8b");
            if (!input.prompt.empty()) {
                for (const size_t slots : {2u, 512u}) {
                    const auto suffix = std::string(input.profile) + "-" + std::to_string(slots);
                    CpuMode mode;
                    if (profile == "cpu-" + suffix)
                        mode = CpuMode::Smoke;
                    else if (profile == "turns-" + suffix)
                        mode = CpuMode::Turns;
                    else if (std::string(input.profile) == "8b" && profile == "decode-" + suffix)
                        mode = CpuMode::Decode;
                    else if (std::string(input.profile) == "8b" && profile == "late-" + suffix)
                        mode = CpuMode::LateDecode;
                    else if (std::string(input.profile) == "8b" && profile == "layers-" + suffix)
                        mode = CpuMode::Layers;
                    else if (std::string(input.profile) == "8b" && profile == "trace-" + suffix)
                        mode = CpuMode::Trace;
                    else if (std::string(input.profile) == "8b" && profile == "control-" + suffix)
                        mode = CpuMode::Control;
                    else
                        continue;
                    {
                        auto& hub = xllama::session_hub();
                        xllama::StreamedJob job(hub, xllama::process_compute_job_admission(),
                                                writers, hub.model_selection.begin());
                        require(job.current(), "CPU slot busy");
                        line = cpu_probe(input, slots, mode, profile, job);
                        require(job.current(), "selection changed");
                    }
                }
            }
        }
        // Keep the ID arrays in the receipt only.
        const auto start = line.find("\nprompt1 ");
        xllama::log_output("[moe-reader] " +
                           (start == std::string::npos ? line : line.substr(0, start + 1)));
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
