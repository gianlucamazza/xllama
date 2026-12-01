// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/d3d12_fault_probe.h"

    #include <algorithm>
    #include <cstdio>
    #include <nlohmann/json.hpp>
    #include <utility>

namespace xllama {

namespace {

// The memory stages in the order the probe records them, with their receipt names.
template <typename Fn> void for_each_stage(const D3d12FaultMemoryTrace& m, Fn&& fn) {
    fn("before_init", m.before_init);
    fn("after_init", m.after_init);
    fn("after_weights", m.after_weights);
    fn("before_fault", m.before_fault);
    fn("after_fault", m.after_fault);
    fn("after_teardown", m.after_teardown);
    fn("after_retirement", m.after_retirement);
    fn("after_cpu_request", m.after_cpu_request);
}

// Null when the flag's size is one the probe runs, else its error.
const char* invalid_weight_mib(int weight_mib) {
    return d3d12_fault_weight_shape(weight_mib).rows == 0
               ? "d3d12fault.flag: weight size is not 1..1024 MiB"
               : nullptr;
}
static_assert(kD3d12FaultWeightMibMax == 1024, "the error text names the maximum");

} // namespace

bool d3d12_fault_probe_passes(const D3d12FaultProbeResult& r, std::string* why) {
    const auto fail = [why](std::string reason) {
        if (why)
            *why = std::move(reason);
        return false;
    };
    const auto ms = [](std::int64_t v) { return std::to_string(v) + " ms"; };
    if (!r.error.empty())
        return fail("probe error: " + r.error);
    if (r.weight_mib > 0 && r.weight_bytes < (static_cast<std::uint64_t>(r.weight_mib) << 20))
        return fail("weight of " + std::to_string(r.weight_bytes) +
                    " bytes is below the requested " + std::to_string(r.weight_mib) + " MiB");
    if (!r.control_ok)
        return fail("control graph failed");
    if (!(r.control_rel_err <= kD3d12SelftestRelTol)) // also a NaN
        return fail("control result exceeds the selftest tolerance");
    const std::uint64_t want_rows =
        std::min<std::uint64_t>(r.weight_rows, static_cast<std::uint64_t>(kD3d12FaultCheckedRows));
    if (r.control_rows_checked < 0 ||
        static_cast<std::uint64_t>(r.control_rows_checked) != want_rows)
        return fail("control compared " + std::to_string(r.control_rows_checked) + " of " +
                    std::to_string(want_rows) + " rows");
    if (r.blocked_status != "failed")
        return fail("blocked graph did not fail: status " + r.blocked_status);
    if (r.blocked_elapsed_ms < kD3d12FaultStallMinMs)
        return fail("blocked call returned after " + ms(r.blocked_elapsed_ms) + ", before the " +
                    ms(kD3d12FaultStallMinMs) + " wait limit");
    if (r.blocked_elapsed_ms >= kD3d12FaultStallMaxMs)
        return fail("blocked call took " + ms(r.blocked_elapsed_ms) + ", limit " +
                    ms(kD3d12FaultStallMaxMs));
    if (!r.after_fault.disabled)
        return fail("backend not disabled after the fault");
    if (!r.after_fault.pending)
        return fail("submission not pending after the fault");
    if (!r.after_fault.accepted)
        return fail("queue did not accept the marker");
    if (!r.after_fault.unresolved)
        return fail("submission not marked unresolved");
    if (r.after_fault.completed >= r.after_fault.target)
        return fail("fence already at the marker after the fault: the queue was not held");
    if (r.after_fault.pinned != kD3d12FaultPinnedBuffers)
        return fail(std::to_string(r.after_fault.pinned) +
                    " buffers pinned after the fault, expected " +
                    std::to_string(kD3d12FaultPinnedBuffers));
    // The weight's buffer is one of the two: the pin holds at least its bytes.
    if (r.after_fault.pinned_bytes < r.weight_bytes)
        return fail(std::to_string(r.after_fault.pinned_bytes) +
                    " bytes pinned after the fault, below the " + std::to_string(r.weight_bytes) +
                    "-byte weight");
    if (r.after_teardown.pinned != r.after_fault.pinned)
        return fail(
            "pinned buffers changed across GGML teardown: " + std::to_string(r.after_fault.pinned) +
            " then " + std::to_string(r.after_teardown.pinned));
    if (r.final_state.pinned != 0)
        return fail(std::to_string(r.final_state.pinned) +
                    " buffers still pinned after the release");
    if (r.retire_ms > kD3d12FaultRetireLimitMs)
        return fail("release took " + ms(r.retire_ms) + ", limit " + ms(kD3d12FaultRetireLimitMs));
    if (r.final_state.pending)
        return fail("submission still pending after the release");
    if (r.final_state.target != r.after_fault.target ||
        r.final_state.completed != r.final_state.target)
        return fail("fence did not reach the stalled marker: the release is not its completion");
    if (!r.final_state.disabled)
        return fail("backend re-enabled after the release");
    if (r.device_removed_reason_hresult != 0) {
        char hr[16];
        std::snprintf(hr, sizeof(hr), "0x%08x",
                      static_cast<unsigned>(r.device_removed_reason_hresult));
        return fail(std::string("device removed (") + hr +
                    "): the release is not a late completion");
    }
    if (r.cpu_gpu_layers_requested <= 0)
        return fail("CPU request asked for no GPU layers");
    if (!r.cpu_success)
        return fail("CPU request failed: " + r.cpu_error);
    if (r.cpu_tokens < 1)
        return fail("CPU request generated no token");
    if (r.cpu_gpu_layers != 0)
        return fail("CPU request ran with " + std::to_string(r.cpu_gpu_layers) + " GPU layers");
    // A large-weight run exists to measure memory (#882): it must have every
    // DXGI reading. The values themselves decide nothing.
    if (r.weight_mib > 0) {
        const char* missing = nullptr;
        for_each_stage(r.memory, [&missing](const char* stage, const D3d12FaultMemory& m) {
            if (!missing && !m.gpu_local_available)
                missing = stage;
        });
        if (missing)
            return fail(std::string("no DXGI local reading at ") + missing);
    }
    if (why)
        why->clear();
    return true;
}

std::string format_d3d12_fault_probe_json(const D3d12FaultProbeResult& r) {
    const auto snapshot = [](const D3d12FaultSnapshot& s) {
        return nlohmann::json{{"disabled", s.disabled}, {"pending", s.pending},
                              {"accepted", s.accepted}, {"unresolved", s.unresolved},
                              {"target", s.target},     {"completed", s.completed},
                              {"pinned", s.pinned},     {"pinned_bytes", s.pinned_bytes}};
    };
    nlohmann::json memory = nlohmann::json::object();
    for_each_stage(r.memory, [&memory](const char* stage, const D3d12FaultMemory& m) {
        memory[stage] = {{"working_set_mb", m.working_set_mb},
                         {"gpu_local_available", m.gpu_local_available},
                         {"gpu_local_usage_mb", m.gpu_local_usage_mb},
                         {"gpu_local_budget_mb", m.gpu_local_budget_mb}};
    });
    std::string why;
    const bool pass = d3d12_fault_probe_passes(r, &why);
    return nlohmann::json{
        {"schema_version", kD3d12FaultProbeSchema},
        {"host", r.host},
        {"app_memory_limit_mb", r.app_memory_limit_mb},
        {"weight",
         {{"mib_requested", r.weight_mib},
          {"rows", r.weight_rows},
          {"k", r.weight_k},
          {"bytes", r.weight_bytes}}},
        {"control",
         {{"ok", r.control_ok},
          {"rel_err", r.control_rel_err},
          {"rows_checked", r.control_rows_checked}}},
        {"blocked", {{"status", r.blocked_status}, {"elapsed_ms", r.blocked_elapsed_ms}}},
        {"after_fault", snapshot(r.after_fault)},
        {"after_teardown", snapshot(r.after_teardown)},
        {"final", snapshot(r.final_state)},
        {"retire_ms", r.retire_ms},
        {"device_removed_reason_hresult", r.device_removed_reason_hresult},
        {"memory", memory},
        {"cpu_request",
         {{"model", r.cpu_model},
          {"success", r.cpu_success},
          {"tokens", r.cpu_tokens},
          {"gpu_layers_requested", r.cpu_gpu_layers_requested},
          {"gpu_layers", r.cpu_gpu_layers},
          {"error", r.cpu_error}}},
        {"error", r.error},
        {"pass", pass},
        {"why", why}}
        .dump();
}

} // namespace xllama

    #if !defined(_WIN32)

namespace xllama {

D3d12FaultProbeResult run_d3d12_fault_probe(const std::string& host, const std::string& model,
                                            int weight_mib) {
    D3d12FaultProbeResult r;
    r.host = host;
    r.cpu_model = model;
    if (const char* invalid = invalid_weight_mib(weight_mib)) {
        r.error = invalid;
        return r;
    }
    r.weight_mib = weight_mib;
    r.error = "d3d12 unavailable on this platform";
    return r;
}

} // namespace xllama

    #else // _WIN32 — the probe itself

        #include "d3d12_compute.h"
        #include "ggml-alloc.h"
        #include "ggml-backend.h"
        #include "ggml.h"
        #include "ggml_d3d12_internal.h"
        #include "ggml_transfer.h"
        #include "xllama/inference.h"
        #include "xllama/platform.h"

        #include <chrono>
        #include <memory>
        #include <random>
        #include <thread>
        #include <vector>

namespace xllama {

namespace {

using Microsoft::WRL::ComPtr;

// The fence the probe's queue waits on. Signalling it releases the queue, also
// when the probe returns early with the queue still blocked.
struct Gate {
    ComPtr<ID3D12Fence> fence;
    ~Gate() {
        if (fence)
            fence->Signal(1);
    }
};

// One MUL_MAT the backend runs with no knob: a Q4_0 weight in D3D12_Weights
// times one F32 column in D3D12_Host, the layout of the selftest's MUL_MAT
// cases, with the selftest's weight generator and reference. The shape is
// d3d12_fault_weight_shape: 36 KiB without a size, else the flag's size.
struct MatmulGraph {
    static constexpr ggml_type kType = GGML_TYPE_Q4_0;
    // Weights are generated and uploaded this many floats at a time (8 MiB):
    // the small weight in one call, as before #882; a large one in slices, so
    // the probe never holds the whole matrix in its own memory.
    static constexpr std::size_t kSliceFloats = std::size_t{2} << 20;

    // Declared in the order free_all() must undo: members are destroyed in reverse.
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{nullptr, ggml_backend_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_w{nullptr, ggml_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_x{nullptr, ggml_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_g{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> wbuf{
        nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> xbuf{
        nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> galloc{nullptr, ggml_gallocr_free};
    ggml_tensor* w = nullptr;
    ggml_tensor* y = nullptr;
    ggml_cgraph* gf = nullptr;
    int rows = 0;
    int k = 0;
    int checked = 0;             // leading rows the reference covers
    std::vector<std::uint8_t> q; // those rows of the quantized weight
    std::vector<float> xf;       // the activation, for the reference

    // After ggml_d3d12_register() succeeded. Null on success, else the step that failed.
    const char* build(int weight_mib) {
        const D3d12FaultWeightShape shape = d3d12_fault_weight_shape(weight_mib);
        rows = shape.rows;
        k = shape.k;
        checked = std::min(rows, kD3d12FaultCheckedRows);
        backend.reset(ggml_backend_init_by_name("D3D12", nullptr));
        if (!backend)
            return "D3D12 backend init";
        ggml_init_params params = {};
        params.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
        params.no_alloc = true;
        ctx_w.reset(ggml_init(params));
        ctx_x.reset(ggml_init(params));
        ctx_g.reset(ggml_init(params));
        if (!ctx_w || !ctx_x || !ctx_g)
            return "GGML contexts";
        const ggml_backend_buffer_type_t host = ggml_backend_get_default_buffer_type(backend.get());
        w = ggml_new_tensor_2d(ctx_w.get(), kType, k, rows);
        ggml_tensor* x = ggml_new_tensor_2d(ctx_x.get(), GGML_TYPE_F32, k, 1);
        if (weight_mib > 0 && w->nb[1] != kD3d12FaultLargeRowBytes)
            return "large weight row size";
        wbuf.reset(
            ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), ggml_d3d12_weights_buft()));
        xbuf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_x.get(), host));
        if (!wbuf || !xbuf)
            return "GGML buffers";

        // The rng stream is the weights row by row, then the activation, so
        // the small weight has the bytes of the first run.
        std::mt19937 rng(714u);
        std::uniform_real_distribution<float> uni(-1.f, 1.f);
        const std::size_t row_bytes = w->nb[1];
        const int slice_rows =
            static_cast<int>(std::max<std::size_t>(1, kSliceFloats / static_cast<std::size_t>(k)));
        std::vector<std::uint8_t> slice(static_cast<std::size_t>(std::min(slice_rows, rows)) *
                                        row_bytes);
        q.resize(static_cast<std::size_t>(checked) * row_bytes);
        const GgmlTransferCheck transfers;
        for (int r0 = 0; r0 < rows && !transfers.failed(); r0 += slice_rows) {
            const int n = std::min(slice_rows, rows - r0);
            const std::size_t bytes = static_cast<std::size_t>(n) * row_bytes;
            d3d12_fill_quantized_uniform(kType, n, k, rng, slice);
            ggml_backend_tensor_set(w, slice.data(), static_cast<std::size_t>(r0) * row_bytes,
                                    bytes);
            if (r0 < checked)
                std::copy_n(slice.begin(),
                            static_cast<std::size_t>(std::min(n, checked - r0)) * row_bytes,
                            q.begin() + static_cast<std::ptrdiff_t>(r0 * row_bytes));
        }
        xf.resize(static_cast<std::size_t>(k));
        for (float& v : xf)
            v = uni(rng);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
        if (transfers.failed())
            return "weight upload";

        y = ggml_mul_mat(ctx_g.get(), w, x);
        gf = ggml_new_graph(ctx_g.get());
        ggml_build_forward_expand(gf, y);
        galloc.reset(ggml_gallocr_new(host));
        if (!galloc || !ggml_gallocr_alloc_graph(galloc.get(), gf))
            return "graph allocation";
        if (!ggml_backend_supports_op(backend.get(), y))
            return "MUL_MAT unsupported by the D3D12 backend";
        return nullptr;
    }

    ggml_status compute() {
        return ggml_backend_graph_compute(backend.get(), gf);
    }

    // The output's leading `checked` rows against the CPU backend's q8
    // vec_dot. False when the read was refused.
    bool rel_err(double* out) {
        std::vector<float> yf(static_cast<std::size_t>(checked));
        const GgmlTransferCheck transfers;
        ggml_backend_tensor_get(y, yf.data(), 0, yf.size() * sizeof(float));
        if (transfers.failed())
            return false;
        *out = d3d12_reference_rel_err(kType, q, w->nb[1], xf, yf, checked, k, 1);
        return true;
    }

    // Every GGML object: the graph's allocator and buffer, both tensor
    // buffers, the contexts, then the backend handle.
    void free_all() {
        galloc.reset();
        xbuf.reset();
        wbuf.reset();
        ctx_g.reset();
        ctx_x.reset();
        ctx_w.reset();
        backend.reset();
        w = y = nullptr;
        gf = nullptr;
    }
};

const char* status_text(ggml_status status) {
    switch (status) {
    case GGML_STATUS_FAILED:
        return "failed";
    case GGML_STATUS_SUCCESS:
        return "success";
    case GGML_STATUS_ALLOC_FAILED:
        return "alloc_failed";
    case GGML_STATUS_ABORTED:
        return "aborted";
    }
    return "unknown";
}

D3d12FaultSnapshot snapshot() {
    const D3d12BackendSnapshot s = ggml_d3d12_snapshot();
    D3d12FaultSnapshot out;
    out.disabled = s.disabled;
    out.pending = s.pending;
    out.accepted = s.accepted;
    out.unresolved = s.unresolved;
    out.target = s.target;
    out.completed = s.completed;
    out.pinned = s.pinned;
    out.pinned_bytes = s.pinned_bytes;
    return out;
}

// One line per stage as it ends, so an interrupted run still says how far it got.
void note(const std::string& line) {
    log_output("[xllama] d3d12fault: " + line + "\n");
}

// DXGI first: its first call opens the adapter it keeps for the process, so
// that cost is inside the before_init working set and not in a later stage.
D3d12FaultMemory memory_now() {
    const GpuMemInfo gpu = gpu_mem_info();
    D3d12FaultMemory m;
    m.gpu_local_available = gpu.available;
    m.gpu_local_usage_mb = gpu.current_mb;
    m.gpu_local_budget_mb = gpu.budget_mb;
    m.working_set_mb = working_set_mb();
    return m;
}

std::string describe(const D3d12FaultMemory& m) {
    return "ws_mb=" + std::to_string(m.working_set_mb) + " gpu_local_mb=" +
           (m.gpu_local_available
                ? std::to_string(m.gpu_local_usage_mb) + "/" + std::to_string(m.gpu_local_budget_mb)
                : std::string("unavailable"));
}

D3d12FaultMemory record(const char* stage) {
    const D3d12FaultMemory m = memory_now();
    note(std::string("memory ") + stage + " " + describe(m));
    return m;
}

std::string describe(const D3d12FaultSnapshot& s) {
    return "disabled=" + std::to_string(s.disabled) + " pending=" + std::to_string(s.pending) +
           " accepted=" + std::to_string(s.accepted) +
           " unresolved=" + std::to_string(s.unresolved) + " target=" + std::to_string(s.target) +
           " completed=" + std::to_string(s.completed) + " pinned=" + std::to_string(s.pinned) +
           " pinned_bytes=" + std::to_string(s.pinned_bytes);
}

std::int64_t ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                 start)
        .count();
}

} // namespace

D3d12FaultProbeResult run_d3d12_fault_probe(const std::string& host, const std::string& model,
                                            int weight_mib) {
    using clock = std::chrono::steady_clock;
    D3d12FaultProbeResult r;
    r.host = host;
    r.cpu_model = model;
    r.app_memory_limit_mb = app_memory_limit_mb();
    if (const char* invalid = invalid_weight_mib(weight_mib)) {
        r.error = invalid;
        return r;
    }
    r.weight_mib = weight_mib;
    // Before the probe's device and the backend's state exist.
    r.memory.before_init = record("before_init");

    // The probe owns the queue, so it can hold it; the backend gets both
    // before its state exists.
    std::string device_error;
    const ComPtr<ID3D12Device> device = d3d12c::create_device(&device_error);
    if (!device) {
        r.error = device_error;
        return r;
    }
    D3D12_COMMAND_QUEUE_DESC queue_desc = {};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    HRESULT hr = device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue));
    if (FAILED(hr)) {
        r.error = d3d12c::hr_message("CreateCommandQueue", hr);
        return r;
    }
    if (!ggml_d3d12_set_device({device, queue})) {
        r.error = "d3d12 backend already initialised";
        return r;
    }
    if (!ggml_d3d12_register()) {
        r.error = "d3d12 backend unavailable";
        return r;
    }
    // The backend state exists (pipelines, mapped upload and readback rings);
    // no tensor buffer does yet.
    r.memory.after_init = record("after_init");

    // Declared before the gate: an early return releases the queue first and
    // frees the graph after.
    MatmulGraph graph;
    const char* failed = graph.build(weight_mib);
    if (graph.w) {
        r.weight_rows = static_cast<std::uint64_t>(graph.rows);
        r.weight_k = static_cast<std::uint64_t>(graph.k);
        r.weight_bytes = ggml_nbytes(graph.w);
    }
    if (failed) {
        r.error = failed;
        return r;
    }
    r.memory.after_weights = record("after_weights");
    note("weight rows=" + std::to_string(r.weight_rows) + " k=" + std::to_string(r.weight_k) +
         " bytes=" + std::to_string(r.weight_bytes));
    r.control_ok = graph.compute() == GGML_STATUS_SUCCESS && graph.rel_err(&r.control_rel_err);
    if (r.control_ok)
        r.control_rows_checked = graph.checked;
    note("control ok=" + std::to_string(r.control_ok) + " rel_err=" +
         std::to_string(r.control_rel_err) + " rows=" + std::to_string(r.control_rows_checked));
    if (!r.control_ok || !(r.control_rel_err <= kD3d12SelftestRelTol)) {
        r.error =
            r.control_ok ? "control result exceeds the selftest tolerance" : "control graph failed";
        return r;
    }
    r.memory.before_fault = record("before_fault");

    Gate gate;
    hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate.fence));
    if (FAILED(hr)) {
        r.error = d3d12c::hr_message("CreateFence(gate)", hr);
        return r;
    }
    hr = queue->Wait(gate.fence.Get(), 1);
    if (FAILED(hr)) {
        r.error = d3d12c::hr_message("ID3D12CommandQueue::Wait", hr);
        return r;
    }
    note("queue blocked");
    const auto started = clock::now();
    const ggml_status blocked = graph.compute();
    r.blocked_elapsed_ms = ms_since(started);
    r.blocked_status = status_text(blocked);
    r.after_fault = snapshot();
    note("blocked status=" + r.blocked_status +
         " elapsed_ms=" + std::to_string(r.blocked_elapsed_ms));
    note("after_fault " + describe(r.after_fault));
    r.memory.after_fault = record("after_fault");
    if (blocked != GGML_STATUS_FAILED || !r.after_fault.disabled) {
        // Nothing to retire, and a CPU request would not be a fallback.
        r.error = "the blocked queue did not stall the graph";
        return r;
    }

    graph.free_all();
    r.after_teardown = snapshot();
    note("after_teardown " + describe(r.after_teardown));
    r.memory.after_teardown = record("after_teardown");

    hr = gate.fence->Signal(1);
    if (FAILED(hr)) {
        r.error = d3d12c::hr_message("ID3D12Fence::Signal(gate)", hr);
        return r;
    }
    const auto released = clock::now();
    const auto deadline = released + std::chrono::milliseconds(kD3d12FaultRetireLimitMs);
    for (;;) {
        // A disabled backend polls the outstanding submission here and stays off.
        (void)ggml_d3d12_register();
        r.final_state = snapshot();
        r.retire_ms = ms_since(released);
        if (r.final_state.pinned == 0 || clock::now() >= deadline)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    r.device_removed_reason_hresult = static_cast<std::uint32_t>(device->GetDeviceRemovedReason());
    note("final " + describe(r.final_state) + " retire_ms=" + std::to_string(r.retire_ms) + " " +
         d3d12c::hr_message("device_removed_reason",
                            static_cast<HRESULT>(r.device_removed_reason_hresult)));
    r.memory.after_retirement = record("after_retirement");

    // The fresh request: GPU layers are asked for and the disabled backend
    // must give none, so the shared one-shot path loads and decodes on the CPU.
    InferenceParams params;
    params.model_path = model;
    params.prompt = "Reply with one short sentence: what is a fence?";
    params.chat_template = true;
    params.n_predict = 16;
    params.greedy = true;
    params.n_gpu_layers = kD3d12FaultGpuLayersRequested;
    r.cpu_gpu_layers_requested = params.n_gpu_layers;
    const InferenceResult cpu = run_inference(params);
    r.cpu_success = cpu.success;
    r.cpu_tokens = cpu.n_eval;
    r.cpu_gpu_layers = cpu.gpu_layers;
    r.cpu_error = cpu.error_msg;
    r.memory.after_cpu_request = record("after_cpu_request");
    note("cpu success=" + std::to_string(r.cpu_success) +
         " tokens=" + std::to_string(r.cpu_tokens) +
         " gpu_layers_requested=" + std::to_string(r.cpu_gpu_layers_requested) + " gpu_layers=" +
         std::to_string(r.cpu_gpu_layers) + " err=" + (r.cpu_error.empty() ? "-" : r.cpu_error));
    return r;
}

} // namespace xllama

    #endif // _WIN32
#endif     // XLLAMA_USE_LLAMA
