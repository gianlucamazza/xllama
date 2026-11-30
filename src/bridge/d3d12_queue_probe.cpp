// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/d3d12_queue_probe.h"

    #include <cstdio>
    #include <nlohmann/json.hpp>
    #include <sstream>
    #include <utility>

namespace xllama {

namespace {

// The platform half of run_d3d12_queue_probe: `plan` is the sequence's steps.
void run_steps(D3d12QueueProbeResult& r, std::vector<D3d12QueueStep> plan);

// The step a sequence is read by: its COPY create, or the last create of a
// sequence without one (third-direct, third-compute).
std::size_t observed_step(const std::vector<D3d12QueueStep>& steps) {
    for (std::size_t i = 0; i < steps.size(); ++i)
        if (steps[i].kind == "create" && steps[i].queue_type == "copy")
            return i;
    return steps.size() - 1;
}

bool same_plan(const std::vector<D3d12QueueStep>& steps, const std::vector<D3d12QueueStep>& plan) {
    if (steps.size() != plan.size())
        return false;
    for (std::size_t i = 0; i < steps.size(); ++i)
        if (steps[i].kind != plan[i].kind || steps[i].queue_type != plan[i].queue_type ||
            steps[i].queue_step != plan[i].queue_step)
            return false;
    return true;
}

std::string join(const std::vector<std::string>& items) {
    std::string out;
    for (const auto& item : items)
        out += (out.empty() ? "" : ", ") + item;
    return out;
}

} // namespace

std::optional<std::vector<D3d12QueueStep>> d3d12_queue_sequence_steps(const std::string& name) {
    for (const auto& sequence : kD3d12QueueSequences) {
        if (name != sequence.name)
            continue;
        std::vector<D3d12QueueStep> steps;
        std::istringstream words(sequence.steps);
        for (std::string word; words >> word;) {
            D3d12QueueStep step;
            const std::string what = word.substr(1);
            if (word[0] == '+' && (what == "direct" || what == "compute" || what == "copy")) {
                step.kind = "create";
                step.queue_type = what;
                step.queue_step = static_cast<int>(steps.size());
            } else if (word[0] == '-' && what.size() == 1 && what[0] >= '0' &&
                       static_cast<std::size_t>(what[0] - '0') < steps.size() &&
                       steps[what[0] - '0'].kind == "create") {
                step.kind = "release";
                step.queue_step = what[0] - '0';
                step.queue_type = steps[step.queue_step].queue_type;
            } else {
                return std::nullopt; // a malformed row is not a sequence
            }
            steps.push_back(std::move(step));
        }
        return steps;
    }
    return std::nullopt;
}

std::string format_d3d12_queue_probe_json(const D3d12QueueProbeResult& r) {
    const auto state = [](const D3d12QueueDeviceState& s) {
        return nlohmann::json{{"device_removed_reason_hresult", s.device_removed_reason_hresult},
                              {"memory_queried", s.memory_queried},
                              {"local_budget_bytes", s.local_budget_bytes},
                              {"local_usage_bytes", s.local_usage_bytes}};
    };
    nlohmann::json steps = nlohmann::json::array();
    for (const auto& s : r.steps)
        steps.push_back({{"kind", s.kind},
                         {"queue_type", s.queue_type},
                         {"queue_step", s.queue_step},
                         {"create_hresult", s.create_hresult},
                         {"created", s.created},
                         {"released", s.released},
                         {"after", state(s.after)}});
    return nlohmann::json{{"schema_version", kD3d12QueueProbeSchema},
                          {"host", r.host},
                          {"sequence", r.sequence},
                          {"app_memory_limit_mb", r.app_memory_limit_mb},
                          {"before", state(r.before)},
                          {"steps", std::move(steps)},
                          {"error", r.error}}
        .dump();
}

const char* d3d12_queue_classification_text(D3d12QueueClassification classification) {
    switch (classification) {
    case D3d12QueueClassification::h1_type:
        return "H1_type";
    case D3d12QueueClassification::h2_count:
        return "H2_count";
    case D3d12QueueClassification::h3_order:
        return "H3_order";
    case D3d12QueueClassification::h4_memory_or_other:
        return "H4_memory_or_other";
    case D3d12QueueClassification::copy_available:
        return "copy_available";
    case D3d12QueueClassification::inconclusive:
        break;
    }
    return "inconclusive";
}

// The truth table is in the header. scripts/verify-d3d12-queues.py applies the
// same rule; tests/test_d3d12_queues.py holds the two to the same answers.
D3d12QueueVerdict
classify_d3d12_queue_receipts(const std::vector<D3d12QueueProbeResult>& receipts) {
    using C = D3d12QueueClassification;
    constexpr std::size_t kCopySequences = 4; // the first four rows of the table
    const auto inconclusive = [](std::string reason) {
        return D3d12QueueVerdict{C::inconclusive, std::move(reason)};
    };

    const D3d12QueueProbeResult* by_sequence[kD3d12QueueSequenceCount] = {};
    for (const auto& r : receipts) {
        std::size_t i = 0;
        while (i < kD3d12QueueSequenceCount && r.sequence != kD3d12QueueSequences[i].name)
            ++i;
        if (i == kD3d12QueueSequenceCount)
            return inconclusive("receipt for unknown sequence '" + r.sequence + "'");
        if (by_sequence[i])
            return inconclusive("two receipts for " + r.sequence);
        by_sequence[i] = &r;
    }
    std::vector<std::string> missing, hosts, limits;
    const auto add_once = [](std::vector<std::string>& seen, std::string value) {
        for (const auto& other : seen)
            if (other == value)
                return;
        seen.push_back(std::move(value));
    };
    for (std::size_t i = 0; i < kD3d12QueueSequenceCount; ++i) {
        if (!by_sequence[i]) {
            missing.push_back(kD3d12QueueSequences[i].name);
            continue;
        }
        add_once(hosts, by_sequence[i]->host);
        add_once(limits, std::to_string(by_sequence[i]->app_memory_limit_mb));
    }
    if (!missing.empty())
        return inconclusive("missing sequences: " + join(missing));
    if (hosts.size() > 1)
        return inconclusive("receipts declare different hosts: " + join(hosts));
    if (limits.size() > 1)
        return inconclusive("receipts record different app_memory_limit_mb: " + join(limits));

    bool created[kD3d12QueueSequenceCount] = {};
    for (std::size_t i = 0; i < kD3d12QueueSequenceCount; ++i) {
        const auto& r = *by_sequence[i];
        const std::string name = kD3d12QueueSequences[i].name;
        if (!r.error.empty())
            return inconclusive(name + ": probe error: " + r.error);
        if (r.before.device_removed_reason_hresult != 0) {
            char hr[16];
            std::snprintf(hr, sizeof(hr), "0x%08x",
                          static_cast<unsigned>(r.before.device_removed_reason_hresult));
            return inconclusive(name + ": device already removed before the first step (" + hr +
                                ")");
        }
        const auto plan = d3d12_queue_sequence_steps(name);
        if (!plan || plan->empty() || !same_plan(r.steps, *plan))
            return inconclusive(name + ": steps differ from the sequence table");
        const std::size_t observed = observed_step(r.steps);
        for (std::size_t s = 0; s < r.steps.size(); ++s)
            if (s != observed && r.steps[s].kind == "create" && !r.steps[s].created)
                return inconclusive(name + ": step " + std::to_string(s) + " (create " +
                                    r.steps[s].queue_type +
                                    ") was refused, which no hypothesis predicts");
        created[i] = r.steps[observed].created;
    }

    // Sequence names in [first, last) whose observed queue was created, or was not.
    const auto where = [&created](std::size_t first, std::size_t last, bool want) {
        std::vector<std::string> names;
        for (std::size_t i = first; i < last; ++i)
            if (created[i] == want)
                names.push_back(kD3d12QueueSequences[i].name);
        return join(names);
    };
    std::string copy, third;
    for (std::size_t i = 0; i < kD3d12QueueSequenceCount; ++i)
        (i < kCopySequences ? copy : third) += created[i] ? 'Y' : 'N';
    const std::string third_created = where(kCopySequences, kD3d12QueueSequenceCount, true);
    const std::string third_refused = where(kCopySequences, kD3d12QueueSequenceCount, false);

    if (copy == "YYYY")
        return {
            C::copy_available,
            "COPY was created in " + where(0, kCopySequences, true) +
                (third_refused.empty() ? "" : "; the third queue was refused in " + third_refused)};
    if (copy == "NNNN") {
        if (third == "YY")
            return {C::h1_type, "COPY was refused in all four sequences, also as the only queue, "
                                "and a third DIRECT and a third COMPUTE were created"};
        return inconclusive("COPY was refused in all four sequences as H1 predicts, but the third "
                            "queue was refused in " +
                            third_refused + ", which H1 does not predict");
    }
    if (copy == "YYNN") {
        if (third == "NN")
            return {C::h2_count, "the third queue was refused whatever its type (COPY, DIRECT, "
                                 "COMPUTE) and COPY was created as the first queue"};
        return inconclusive("the COPY results are the ones H2 predicts, but the third queue was "
                            "created in " +
                            third_created + ", which H2 does not predict");
    }
    if (copy == "YYNY") {
        if (third == "YY")
            return {C::h3_order,
                    "COPY was refused only after the COMPUTE queue was released (default-order); "
                    "it was created alone, first and with COMPUTE alive, and a third DIRECT and a "
                    "third COMPUTE were created"};
        return inconclusive("the COPY results are the ones H3 predicts, but the third queue was "
                            "refused in " +
                            third_refused + ", which H3 does not predict");
    }
    return {C::h4_memory_or_other, "COPY was created in " + where(0, kCopySequences, true) +
                                       " and refused in " + where(0, kCopySequences, false) +
                                       ", which neither H2 nor H3 predicts"};
}

D3d12QueueProbeResult run_d3d12_queue_probe(const std::string& host, const std::string& sequence) {
    D3d12QueueProbeResult r;
    r.host = host;
    r.sequence = sequence;
    auto plan = d3d12_queue_sequence_steps(sequence);
    if (!plan) {
        r.error = "unknown sequence '" + sequence + "'";
        return r;
    }
    run_steps(r, std::move(*plan));
    return r;
}

} // namespace xllama

    #if !defined(_WIN32)

namespace xllama {
namespace {

void run_steps(D3d12QueueProbeResult& r, std::vector<D3d12QueueStep>) {
    r.error = "d3d12 unavailable on this platform";
}

} // namespace
} // namespace xllama

    #else // _WIN32 — the probe itself

        #include "d3d12_compute.h"
        #include "xllama/platform.h"

namespace xllama {
namespace {

using Microsoft::WRL::ComPtr;

// One line per step as it ends, so an interrupted run still says how far it got.
void note(const std::string& line) {
    log_output("[xllama] d3d12queues: " + line + "\n");
}

std::string describe(const D3d12QueueDeviceState& s) {
    return d3d12c::hr_message("device_removed_reason",
                              static_cast<HRESULT>(s.device_removed_reason_hresult)) +
           " memory_queried=" + std::to_string(s.memory_queried) +
           " local_budget_bytes=" + std::to_string(s.local_budget_bytes) +
           " local_usage_bytes=" + std::to_string(s.local_usage_bytes);
}

D3D12_COMMAND_LIST_TYPE list_type(const std::string& queue_type) {
    if (queue_type == "compute")
        return D3D12_COMMAND_LIST_TYPE_COMPUTE;
    if (queue_type == "copy")
        return D3D12_COMMAND_LIST_TYPE_COPY;
    return D3D12_COMMAND_LIST_TYPE_DIRECT;
}

void run_steps(D3d12QueueProbeResult& r, std::vector<D3d12QueueStep> plan) {
    r.app_memory_limit_mb = app_memory_limit_mb();

    // The probe's own device, from the helper every probe uses. No GGML
    // backend is registered in this process, so no other queue exists on it.
    std::string device_error;
    const ComPtr<ID3D12Device> device = d3d12c::create_device(&device_error);
    if (!device) {
        r.error = device_error;
        return;
    }
    const ComPtr<IDXGIAdapter1> adapter = d3d12c::device_adapter(device.Get());
    const auto state = [&device, &adapter] {
        D3d12QueueDeviceState s;
        s.device_removed_reason_hresult =
            static_cast<std::uint32_t>(device->GetDeviceRemovedReason());
        s.memory_queried = d3d12c::query_local_video_memory(adapter.Get(), &s.local_budget_bytes,
                                                            &s.local_usage_bytes);
        return s;
    };
    r.before = state();
    note("before " + describe(r.before));

    // The queues receive no commands. queues[i] is what step i created. A
    // step after a refused create or a removed device still runs:
    // CreateCommandQueue on a removed device returns an HRESULT, and that
    // result is part of the record.
    r.steps = std::move(plan);
    std::vector<ComPtr<ID3D12CommandQueue>> queues(r.steps.size());
    for (std::size_t i = 0; i < r.steps.size(); ++i) {
        D3d12QueueStep& step = r.steps[i];
        std::string line = "step " + std::to_string(i) + " " + step.kind + " " + step.queue_type;
        if (step.kind == "create") {
            D3D12_COMMAND_QUEUE_DESC desc = {};
            desc.Type = list_type(step.queue_type);
            const HRESULT hr = device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queues[i]));
            step.create_hresult = static_cast<std::uint32_t>(hr);
            step.created = SUCCEEDED(hr) && queues[i];
            line += " " + d3d12c::hr_message("CreateCommandQueue", hr) +
                    " created=" + std::to_string(step.created);
        } else {
            ComPtr<ID3D12CommandQueue>& queue = queues[static_cast<std::size_t>(step.queue_step)];
            step.released = queue != nullptr;
            queue.Reset();
            line += " queue_step=" + std::to_string(step.queue_step) +
                    " released=" + std::to_string(step.released);
        }
        step.after = state();
        note(line + " " + describe(step.after));
    }
}

} // namespace
} // namespace xllama

    #endif // _WIN32
#endif     // XLLAMA_USE_LLAMA
