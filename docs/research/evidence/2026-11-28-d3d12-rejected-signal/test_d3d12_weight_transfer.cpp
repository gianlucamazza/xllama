// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_queue_double.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <memory>

#ifdef XLLAMA_CHECKED_WEIGHTS
    #include "llama_transfer.h"
    #include <functional>

// These four front-door stubs call the real GGML transfer/scheduler selected by
// the fixture. Only the model/adapter containers and the outer llama entry points
// are doubled, so a marked transfer can be tested without shipping a GGUF.
struct llama_model {};
struct llama_adapter_lora {};
static llama_model model_object;
static llama_adapter_lora adapter_object;
static std::function<int()> evaluation;
static std::function<void()> load_weights;
static unsigned model_frees, adapter_frees;
llama_model* llama_model_load_from_file(const char*, llama_model_params) {
    load_weights();
    return &model_object;
}
void llama_model_free(llama_model* model) {
    assert(model == &model_object);
    ++model_frees;
}
llama_adapter_lora* llama_adapter_lora_init(llama_model*, const char*) {
    load_weights();
    return &adapter_object;
}
void llama_adapter_lora_free(llama_adapter_lora* adapter) {
    assert(adapter == &adapter_object);
    ++adapter_frees;
}
int32_t llama_decode(llama_context*, llama_batch) {
    return evaluation();
}
int32_t llama_encode(llama_context*, llama_batch) {
    return evaluation();
}
#endif

namespace {

// Model the last COM owner with a shared_ptr so a weak observer can detect its
// destruction without touching the allocation. The queue only runs copies in
// the accepted control. No command runs after the buffer is freed.
struct BufCtx {
    std::shared_ptr<Resource> owner = std::make_shared<Resource>();
    Handle<Resource> res{owner.get()};
    std::uintptr_t va = reinterpret_cast<std::uintptr_t>(owner->bytes.data());
    std::uint8_t* host = nullptr;
    bool is_host = false;
};
constexpr UINT64 kStagingBytes = 4;

#ifdef XLLAMA_CHECKED_WEIGHTS
using xllama::ggml_transfer_failures;
#endif
// Exact fence, recording, buffer and transfer definitions that
// d3d12_weight_transfer_source.py takes from src/bridge/ggml_d3d12.cpp at build time.
#include "production.inc"

void run_case(bool reject) {
    Gpu g;
    current = &g;
    auto* cpu = ggml_backend_cpu_init();
    assert(cpu);
    ggml_backend_cpu_set_n_threads(cpu, 1);
    auto* cpu_buft = ggml_backend_cpu_buffer_type();

    // The weight is private to this device. It accepts the source leaf and
    // declines SCALE, as dev_supports_op does. The only compute backend in
    // the fixture is the real ggml-cpu implementation.
    ggml_backend_device device{};
    ggml_backend_buffer_type weights_type{};
    weights_type.device = &device;
    weights_type.iface.get_name = [](ggml_backend_buffer_type_t) { return "ReplayWeights"; };
    weights_type.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 4; };
    device.context = &weights_type;
    device.iface.get_name = [](ggml_backend_dev_t) { return "ReplayDevice"; };
    device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; };
    device.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor* t) {
        return t->op == GGML_OP_NONE;
    };
    device.iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t type) {
        return type == dev->context || type == ggml_backend_cpu_buffer_type();
    };
    device.iface.get_buffer_type = [](ggml_backend_dev_t) {
        return ggml_backend_cpu_buffer_type();
    };
    ggml_backend gpu_backend{};
    gpu_backend.device = &device;
    gpu_backend.iface.get_name = [](ggml_backend_t) { return "ReplayDevice"; };

    auto* ctx = ggml_init({128 * 1024, nullptr, true});
    assert(ctx);
    ggml_tensor* input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(input, "source");
    auto* resource = new BufCtx;
    std::weak_ptr<Resource> observer = resource->owner;
    ggml_backend_buffer_i iface{};
    iface.get_base = buf_base;
    iface.set_tensor = weights_set;
    iface.get_tensor = weights_get;
    iface.free_buffer = buf_free;
    auto* buffer = ggml_backend_buffer_init(&weights_type, iface, resource, sizeof(float));
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    assert(ggml_backend_tensor_alloc(buffer, input, buf_base(buffer)) == GGML_STATUS_SUCCESS);

    // Upload a known value through the same public API used by the model loader.
    g.queue_state.reject = false;
    constexpr float expected_input = 3.0f;
    ggml_backend_tensor_set(input, &expected_input, 0, sizeof(expected_input));
    assert(g.queue_state.outstanding == 0 && g.queue_state.executes == 1);
    constexpr float old_readback = 7.0f;
    std::memcpy(g.readback_ptr, &old_readback, sizeof(old_readback));
    g.queue_state.reject = reject;

    ggml_tensor* output = ggml_scale(ctx, input, 2.0f);
    ggml_set_output(output);
    auto* graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_t backends[] = {&gpu_backend, cpu};
    ggml_backend_buffer_type_t buffers[] = {cpu_buft, cpu_buft};
    auto* sched = ggml_backend_sched_new(backends, buffers, 2, 16, false, false);
    assert(sched);
    assert(ggml_backend_sched_alloc_graph(sched, graph));
    assert(output->src[0] != input && ggml_backend_buffer_is_host(output->src[0]->buffer));
    // Direct consumers of a void getter can still run with their old destination.
    constexpr float old_host = 11.0f;
    ggml_backend_tensor_set(output->src[0], &old_host, 0, sizeof(old_host));
#ifdef XLLAMA_CHECKED_WEIGHTS
    ggml_status status = GGML_STATUS_FAILED;
    evaluation = [&]() {
        status = ggml_backend_sched_graph_compute(sched, graph);
        return static_cast<int>(status);
    };
    const int app_status = xllama::gguf_decode_checked(nullptr, {});
    assert(app_status == (reject ? -3 : 0));
#else
    const auto status = ggml_backend_sched_graph_compute(sched, graph);
#endif
    assert(status == GGML_STATUS_SUCCESS &&
           ggml_backend_sched_get_tensor_backend(sched, output) == cpu);
    float value = 0.0f;
    ggml_backend_tensor_get(output, &value, 0, sizeof(value));
    assert(g.queue_state.executes == 2 && g.queue_state.signals == 2);
#ifdef XLLAMA_CHECKED_WEIGHTS
    assert(value == 2.0f * (reject ? old_host : expected_input));
    assert(g.disabled == reject && g.submitted == reject);
    if (reject) {
        // A read into an already initialized caller destination leaves it intact.
        float untouched = old_host;
        xllama::GgmlTransferCheck transfer;
        ggml_backend_tensor_get(input, &untouched, 0, sizeof(untouched));
        assert(untouched == old_host && transfer.failed());
        // Loader or adapter construction can still return an object to the
        // bridge. The wrappers destroy it before returning a public model.
        const auto before_models = model_frees, before_adapters = adapter_frees;
        load_weights = [&]() { ggml_backend_tensor_set(input, &expected_input, 0, sizeof(float)); };
        assert(!xllama::gguf_load_checked("fixture", {}));
        assert(!xllama::gguf_adapter_checked(&model_object, "fixture"));
        assert(model_frees == before_models + 1 && adapter_frees == before_adapters + 1);
        evaluation = [&]() {
            load_weights();
            return 0;
        };
        assert(xllama::gguf_encode_checked(nullptr, {}) == -3);
        assert(g.queue_state.executes == 2 && g.queue_state.signals == 2);
    }
#else
    assert(value == 2.0f * (reject ? old_readback : expected_input));
#endif
    assert(g.queue_state.outstanding == (reject ? 1u : 0u));

    ggml_backend_sched_free(sched);
    assert(!observer.expired());
    ggml_backend_buffer_free(buffer);
#ifdef XLLAMA_CHECKED_WEIGHTS
    assert(observer.expired() == !reject);
    if (reject) {
        // Try another rejected marker, then accept one behind the same work.
        assert(poll_submission(g) == SubmissionCompletion::rejected && !observer.expired());
        g.queue_state.reject = false;
        assert(poll_submission(g) == SubmissionCompletion::complete && observer.expired());
        assert(g.queue_state.outstanding == 0 && g.queue_state.executes == 2 && g.disabled);
    }
    std::cout << "checked-scheduler/" << (reject ? "rejected" : "accepted")
              << " raw_ggml=success raw_cpu_scale=" << value << " xllama_status=" << app_status
              << " retained_until_marker=" << reject << '\n';
    evaluation = {};
    load_weights = {};
#else
    assert(observer.expired());
    std::cout << "ggml-scheduler/" << (reject ? "rejected" : "accepted")
              << " status=success cpu_scale=" << value << " expected=6"
              << " outstanding_at_owner_release=" << g.queue_state.outstanding << '\n';
#endif
    ggml_free(ctx);
    ggml_backend_free(cpu);
}
#ifdef XLLAMA_CHECKED_WEIGHTS
void recording_and_retirement() {
    for (int fault = 0; fault < 3; ++fault) {
        Gpu g;
        auto weight = std::make_shared<Resource>();
        g.allocator.fail_reset = fault == 0;
        g.list.fail_reset = fault == 1;
        g.list.fail_close = fault == 2;
        unsigned recordings = 0;
        assert(!run_now(
            g,
            [&](auto*) {
                ++recordings;
                return true;
            },
            nullptr, weight.get()));
        assert(recordings == static_cast<unsigned>(fault == 2));
        assert(g.disabled && !g.submitted && g.queue_state.executes == 0);
    }
    std::cout << "checked-recording/allocator_reset,list_reset,close execute=0 retained=0\n";

    for (bool allocation_failed : {false, true}) {
        Gpu failed;
        auto resource = std::make_shared<Resource>();
        const std::weak_ptr<Resource> observer = resource;
        assert(!run_now(failed, [&](auto*) {
            retain_resource(failed, resource.get());
            if (allocation_failed)
                throw std::bad_alloc();
            return false; // e.g. missing PSO after an earlier dispatch was recorded
        }));
        resource.reset();
        assert(observer.expired() && !failed.submitted && failed.queue_state.executes == 0);
    }
    Gpu exhausted;
    exhausted.submission_target = UINT64_MAX - 1;
    assert(!run_now(exhausted, [](auto*) { return true; }));
    assert(exhausted.disabled && !exhausted.submitted && exhausted.queue_state.executes == 0);
    Gpu g;
    auto weight = std::make_shared<Resource>();
    std::weak_ptr<Resource> observer = weight;
    g.queue_state.reject = false;
    g.queue_state.stall = true;
    const auto begin = std::chrono::steady_clock::now();
    assert(!run_now(g, [](auto*) { return true; }, nullptr, weight.get()));
    assert(std::chrono::steady_clock::now() - begin >= kSubmissionWaitLimit);
    weight.reset();
    assert(g.disabled && !observer.expired());
    assert(poll_submission(g) == SubmissionCompletion::pending && g.queue_state.signals == 1);
    g.queue_state.complete(g.submission_fence.Get(), g.submission_target);
    assert(poll_submission(g) == SubmissionCompletion::complete && observer.expired());
    std::cout << "checked-retirement/accepted_stall timeout_ms="
              << std::chrono::duration_cast<std::chrono::milliseconds>(kSubmissionWaitLimit).count()
              << " execute=1 signals=1 released_after_original_marker=1\n";

    for (bool initially_rejected : {false, true}) {
        Gpu removed;
        auto next = std::make_shared<Resource>();
        removed.queue_state.removed = true;
        removed.queue_state.reject = initially_rejected;
        assert(!run_now(removed, [](auto*) { return true; }, nullptr, next.get()));
        assert(removed.disabled && !removed.submitted);
    }
    std::cout << "checked-retirement/device_removed accepted_or_rejected released=1\n";
}

void chunk_boundaries() {
    for (bool upload : {false, true}) {
        for (unsigned reject_number : {1u, 2u}) {
            Gpu g;
            current = &g;
            auto* ctx = ggml_init({128 * 1024, nullptr, true});
            assert(ctx);
            auto* tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
            ggml_backend_buffer_i iface{};
            iface.get_base = buf_base;
            iface.set_tensor = weights_set;
            iface.get_tensor = weights_get;
            iface.free_buffer = buf_free;
            ggml_backend_buffer_type buft{};
            buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "ReplayWeights"; };
            buft.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 4; };
            auto* buf = new BufCtx;
            auto* buffer = ggml_backend_buffer_init(&buft, iface, buf, 8);
            assert(ggml_backend_tensor_alloc(buffer, tensor, buf_base(buffer)) ==
                   GGML_STATUS_SUCCESS);
            std::weak_ptr<Resource> observer = buf->owner;
            const std::array<unsigned char, 8> data = {1, 2, 3, 4, 5, 6, 7, 8};
            std::array<unsigned char, 8> destination{};
            destination.fill(0x55);
            buf->owner->bytes = upload ? destination : data;
            g.queue_state.reject = false;
            g.queue_state.reject_number = reject_number;
            xllama::GgmlTransferCheck transfer;
            if (upload)
                ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
            else
                ggml_backend_tensor_get(tensor, destination.data(), 0, destination.size());
            assert(transfer.failed() && g.disabled && g.queue_state.executes == reject_number);
            const auto& observed = upload ? buf->owner->bytes : destination;
            for (size_t i = 0; i < observed.size(); ++i)
                assert(observed[i] == (i < (reject_number - 1) * kStagingBytes ? data[i] : 0x55));
            const auto staging = g.staging_store.bytes;
            std::array<unsigned char, 8> next{};
            ggml_backend_tensor_set(tensor, next.data(), 0, next.size());
            assert(g.staging_store.bytes == staging && g.allocator.unsafe_resets == 0);
            ggml_backend_buffer_free(buffer);
            assert(!observer.expired() && g.queue_state.outstanding == 1);
            // The next model-load poll uses the same queue behind the old list.
            assert(unresolved_submission);
            poll_ggml_submission_retirement();
            assert(!unresolved_submission && observer.expired() && !g.queue_state.outstanding);
            ggml_free(ctx);
        }
    }
    std::cout << "checked-chunks/read,write failed_chunk=1,2 untouched_suffix=1 staging_reuse=0\n";
}

// The raw GGML graph entry uses the production root-binding and submission code.
// GPU arithmetic is represented by a queued copy of one bound word. The resource
// observer lets us destroy every GGML buffer/view before retiring a failed call.
enum class GraphFault { none, rejected, stalled, removed };
void graph_recording(GraphFault fault) {
    Gpu g;
    current = &g;
    g.queue_state.reject = fault == GraphFault::rejected;
    g.queue_state.stall = fault == GraphFault::stalled;
    g.queue_state.removed = fault == GraphFault::removed;

    ggml_backend_buffer_type type{};
    type.iface.get_name = [](ggml_backend_buffer_type_t) { return "GraphBuffer"; };
    type.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 4; };
    auto host_type = type;
    host_type.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
    ggml_backend_buffer_i iface{};
    iface.get_base = buf_base;
    iface.free_buffer = buf_free;
    auto host_iface = iface;
    host_iface.clear = host_clear;
    host_iface.memset_tensor = host_memset;
    host_iface.get_tensor = host_get;
    host_iface.set_tensor = host_set;
    host_iface.cpy_tensor = host_cpy;
    auto* ctx = ggml_init({128 * 1024, nullptr, true});
    assert(ctx);
    std::array<ggml_backend_buffer_t, 4> buffers{};
    std::array<std::weak_ptr<Resource>, 4> observers;
    std::array<ggml_tensor*, 4> view{};
    for (size_t i = 0; i < buffers.size(); ++i) {
        auto* owner = new BufCtx;
        owner->is_host = i != 0;
        owner->host = owner->is_host ? owner->owner->bytes.data() : nullptr;
        observers[i] = owner->owner;
        buffers[i] =
            ggml_backend_buffer_init(i ? &host_type : &type, i ? host_iface : iface, owner, 8);
        auto* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
        assert(ggml_backend_tensor_alloc(buffers[i], base, buf_base(buffers[i])) ==
               GGML_STATUS_SUCCESS);
        view[i] = ggml_view_1d(ctx, base, 1, sizeof(float));
        assert(ggml_backend_view_init(view[i]) == GGML_STATUS_SUCCESS);
    }
    auto* node = view[2];
    node->op = GGML_OP_ADD;
    node->src[0] = view[1]; // direct, mapped source
    node->src[1] = view[0]; // DEFAULT-heap bias
    constexpr float input = 3.0f;
    std::memcpy(view[1]->data, &input, sizeof(input));
    auto* graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, node);

    ggml_backend backend{};
    backend.context = &g;
    backend.iface.graph_compute = [](ggml_backend_t b, ggml_cgraph* graph) {
        Gpu& gpu = *static_cast<Gpu*>(b->context);
        auto* out = ggml_graph_node(graph, ggml_graph_n_nodes(graph) - 1);
        bool ok = run_now(
            gpu,
            [&](auto* list) {
                // Exercise each production binding layout. Every root address must
                // include the view offset. CPU-side inputs staged into xq never bind.
                const auto addr = [](const ggml_tensor* t) {
                    return reinterpret_cast<std::uintptr_t>(t->data);
                };
                constexpr std::uintptr_t scratch = 0x1000;
                ggml_tensor variant = *out;
                Op op{&variant, 256, 0, true, 512};
                for (auto kind : {GGML_OP_MUL_MAT, GGML_OP_GET_ROWS, GGML_OP_ADD, GGML_OP_ROPE}) {
                    variant.op = kind;
                    variant.src[0] =
                        kind == GGML_OP_ADD || kind == GGML_OP_ROPE ? out->src[0] : out->src[1];
                    list->roots = {};
                    bind_dispatch(gpu, list, op, scratch);
                    assert(list->roots[1] == (kind == GGML_OP_ROPE ? 0 : addr(out->src[1])));
                    assert(list->roots[2] == addr(out) && list->roots[3] == scratch + op.xq_off);
                    assert(list->roots[4] == (kind == GGML_OP_ROPE ? scratch + op.tab_off : 0));
                }
                assert(gpu.bound_resources.size() ==
                       2); // repeated views pin one owner per allocation
                for (auto kind : {GGML_OP_ROPE, GGML_OP_ADD}) {
                    variant.op = kind;
                    op.staged = false;
                    bind_dispatch(gpu, list, op, scratch);
                    assert(list->roots[2] == addr(out) && list->roots[3] == addr(out->src[0]));
                }
                assert(gpu.bound_resources.size() == 3);
                auto* src = static_cast<BufCtx*>(out->src[0]->buffer->context);
                auto* dst = static_cast<BufCtx*>(out->buffer->context);
                list->CopyBufferRegion(dst->res.Get(), list->roots[2] - dst->va, src->res.Get(),
                                       list->roots[3] - src->va, sizeof(float));
                return true;
            },
            &gpu.phase);
        return ok ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    };
    const auto start = std::chrono::steady_clock::now();
    const auto raw = ggml_backend_graph_compute(&backend, graph);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const bool success = fault == GraphFault::none;
    const bool pending = fault == GraphFault::rejected || fault == GraphFault::stalled;
    assert(raw == (success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED));
    assert(g.submitted == pending && g.disabled == !success);
    if (fault == GraphFault::stalled)
        assert(elapsed >= kSubmissionWaitLimit && elapsed < kSubmissionWaitLimit * 3);
    if (success) {
        float value = 0;
        std::memcpy(&value, node->data, sizeof(value));
        assert(value == input);
    } else {
        assert(ggml_backend_graph_compute(&backend, graph) == GGML_STATUS_FAILED);
    }

    D3d12PhaseStats phase;
    assert(ggml_d3d12_take_stats(&phase) == success && phase.submissions == (success ? 1u : 0u));
    float expected = input;
    if (pending) {
        constexpr float other = 55.0f;
        const auto rejected = [](auto action) {
            xllama::GgmlTransferCheck check;
            action();
            assert(check.failed());
        };
        float out = other;
        rejected([&] { ggml_backend_tensor_get(node, &out, 0, sizeof(out)); });
        assert(out == other);
        rejected([&] { ggml_backend_tensor_set(view[1], &other, 0, sizeof(other)); });
        rejected([&] { ggml_backend_tensor_memset(view[1], 0, 0, sizeof(float)); });
        rejected([&] { ggml_backend_buffer_clear(buffers[1], 0); });
        rejected([&] { assert(!ggml_backend_buffer_copy_tensor(view[1], view[3])); });
        rejected([&] { assert(!ggml_backend_buffer_copy_tensor(view[3], node)); });
        rejected([&] { ggml_backend_tensor_set(view[3], view[1]->data, 0, sizeof(float)); });
        rejected([&] { ggml_backend_tensor_get(view[3], view[1]->data, 0, sizeof(float)); });
        const auto first = reinterpret_cast<std::uintptr_t>(buf_base(buffers[1]));
        assert(pending_host_access(reinterpret_cast<void*>(first - 2), 3));
        assert(!pending_host_access(reinterpret_cast<void*>(first - 2), 2));
        assert(!pending_host_access(view[1]->data, 0));
        xllama::GgmlTransferCheck unrelated;
        ggml_backend_tensor_set(view[3], &other, 0, sizeof(other));
        ggml_backend_tensor_get(view[3], &out, 0, sizeof(out));
        assert(!unrelated.failed() && out == other);
        assert(std::memcmp(view[1]->data, &input, sizeof(float)) == 0);
        // GGML copies a host source directly into a CPU destination. This
        // bypasses our get_tensor. A previously exposed mapped pointer can
        // also change a late command's input without calling any backend.
        auto* cpu_dst = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        auto* cpu_buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64);
        assert(ggml_backend_tensor_alloc(cpu_buffer, cpu_dst,
                                         ggml_backend_buffer_get_base(cpu_buffer)) ==
               GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(cpu_dst, &other, 0, sizeof(other));
        ggml_backend_tensor_copy(node, cpu_dst);
        ggml_backend_tensor_get(cpu_dst, &out, 0, sizeof(out));
        assert(out == 0 && !unrelated.failed());
        ggml_backend_buffer_free(cpu_buffer);
        expected = 9.0f;
        std::memcpy(view[1]->data, &expected, sizeof(expected)); // stalled mock has not executed
    }
    ggml_free(ctx);
    for (auto buffer : buffers)
        ggml_backend_buffer_free(buffer);
    for (size_t i = 0; i < observers.size(); ++i)
        assert(observers[i].expired() == (!pending || i == 3));

    if (pending) {
        poll_ggml_submission_retirement();
        for (size_t i = 0; i < 3; ++i)
            assert(!observers[i].expired());
        const auto signals = g.queue_state.signals;
        if (fault == GraphFault::stalled)
            g.queue_state.complete(g.submission_fence.Get(), g.submission_target);
        else
            g.queue_state.reject = false;
        // Independent observer verifies the eventual write after GGML teardown.
        auto observed_output = observers[2].lock();
        poll_ggml_submission_retirement();
        float value = 0;
        std::memcpy(&value, observed_output->bytes.data() + sizeof(float), sizeof(value));
        assert(value == expected);
        observed_output.reset();
        assert(g.queue_state.signals == signals + (fault == GraphFault::rejected ? 1u : 0u));
        assert(g.disabled && !g.submitted && !unresolved_submission);
        for (const auto& observer : observers)
            assert(observer.expired());
    }
    assert(g.queue_state.executes == 1 && g.allocator.unsafe_resets == 0);
    std::cout << "checked-graph/"
              << (success                         ? "accepted"
                  : fault == GraphFault::rejected ? "rejected"
                  : fault == GraphFault::stalled  ? "stalled"
                                                  : "removed")
              << " raw_ggml=" << (success ? "success" : "failed")
              << " retained_owners=" << (pending ? 3 : 0) << " executes=1 unsafe_resets=0"
              << (pending ? " intercepted_callbacks=8 raw_cpu_copy=0 late_alias_input=9" : "")
              << '\n';
}

void independent_cpu_request() {
    auto* ctx = ggml_init({128 * 1024, nullptr, false});
    assert(ctx);
    auto* input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_f32(input, 3.0f);
    auto* output = ggml_scale(ctx, input, 2.0f);
    auto* graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);
    evaluation = [&]() { return static_cast<int>(ggml_graph_compute_with_ctx(ctx, graph, 1)); };
    assert(xllama::gguf_decode_checked(nullptr, {}) == 0 && ggml_get_f32_1d(output, 0) == 6.0f);
    evaluation = {};
    load_weights = [] {};
    assert(xllama::gguf_load_checked("cpu", {}) == &model_object);
    assert(xllama::gguf_adapter_checked(&model_object, "cpu") == &adapter_object);
    ggml_free(ctx);
    std::cout << "checked-scheduler/fresh_cpu xllama_status=0 cpu_scale=6\n";
}
#endif
} // namespace

int main() {
    run_case(false);
    run_case(true);
#ifdef XLLAMA_CHECKED_WEIGHTS
    recording_and_retirement();
    chunk_boundaries();
    for (auto fault :
         {GraphFault::none, GraphFault::rejected, GraphFault::stalled, GraphFault::removed})
        graph_recording(fault);
    independent_cpu_request();
#endif
}
