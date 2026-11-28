// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "queue-double.h"

#include <memory>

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

// Original fence, recording, buffer and transfer functions from the pinned revision.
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
    const auto status = ggml_backend_sched_graph_compute(sched, graph);
    assert(status == GGML_STATUS_SUCCESS &&
           ggml_backend_sched_get_tensor_backend(sched, output) == cpu);
    float value = 0.0f;
    ggml_backend_tensor_get(output, &value, 0, sizeof(value));
    assert(g.queue_state.executes == 2 && g.queue_state.signals == 2);
    assert(value == 2.0f * (reject ? old_readback : expected_input));
    assert(g.queue_state.outstanding == (reject ? 1u : 0u));

    ggml_backend_sched_free(sched);
    assert(!observer.expired());
    ggml_backend_buffer_free(buffer);
    assert(observer.expired());
    std::cout << "ggml-scheduler/" << (reject ? "rejected" : "accepted")
              << " status=success cpu_scale=" << value << " expected=6"
              << " outstanding_at_owner_release=" << g.queue_state.outstanding << '\n';
    ggml_free(ctx);
    ggml_backend_free(cpu);
}
} // namespace

int main() {
    run_case(false);
    run_case(true);
}
