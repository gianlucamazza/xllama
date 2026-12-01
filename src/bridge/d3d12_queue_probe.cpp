// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/d3d12_queue_probe.h"

    #include <algorithm>
    #include <cstdio>
    #include <functional>
    #include <nlohmann/json.hpp>
    #include <sstream>
    #include <tuple>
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
            steps[i].queue_step != plan[i].queue_step || steps[i].state != plan[i].state)
            return false;
    return true;
}

std::string join(const std::vector<std::string>& items, const char* separator = ", ") {
    std::string out;
    for (const auto& item : items)
        out += (out.empty() ? "" : separator) + item;
    return out;
}

std::string hex(std::uint32_t value) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08x", static_cast<unsigned>(value));
    return text;
}

bool known_state(const std::string& name) {
    for (const char* state : kD3d12QueueStates)
        if (name == state)
            return true;
    return false;
}

template <std::size_t N>
const D3d12QueueSequence* find(const D3d12QueueSequence (&table)[N], const std::string& name) {
    for (const auto& sequence : table)
        if (name == sequence.name)
            return &sequence;
    return nullptr;
}

// What the receipts of one campaign must be before its rule is read: one per
// sequence of the table, one host, one designation, and per receipt no error,
// a device present before the first step and the table's steps. `check` adds
// the campaign's own per-receipt reading and returns why it cannot be read, or
// an empty string. On success `created` holds each sequence's observation in
// table order and the result is empty; otherwise it is the inconclusive reason.
// Why one receipt cannot be read by any campaign's rule: an error, a device
// removed before the first step, or steps that are not its sequence's.
std::string receipt_problem(const std::string& name, const D3d12QueueProbeResult& r) {
    if (!r.error.empty())
        return name + ": probe error: " + r.error;
    if (r.before.device_removed_reason_hresult != 0)
        return name + ": device already removed before the first step (" +
               hex(r.before.device_removed_reason_hresult) + ")";
    const auto plan = d3d12_queue_sequence_steps(name);
    if (!plan || plan->empty() || !same_plan(r.steps, *plan))
        return name + ": steps differ from the sequence table";
    return {};
}

using ReceiptCheck = std::function<std::string(
    const std::string& name, const D3d12QueueProbeResult& receipt, std::size_t observed)>;
template <std::size_t N>
std::string read_campaign(const std::vector<D3d12QueueProbeResult>& receipts,
                          const D3d12QueueSequence (&table)[N], const ReceiptCheck& check,
                          bool (&created)[N]) {
    const D3d12QueueProbeResult* by_sequence[N] = {};
    for (const auto& r : receipts) {
        std::size_t i = 0;
        while (i < N && r.sequence != table[i].name)
            ++i;
        if (i == N)
            return "receipt for unknown sequence '" + r.sequence + "'";
        if (by_sequence[i])
            return "two receipts for " + r.sequence;
        by_sequence[i] = &r;
    }
    std::vector<std::string> missing, hosts, limits;
    const auto add_once = [](std::vector<std::string>& seen, std::string value) {
        for (const auto& other : seen)
            if (other == value)
                return;
        seen.push_back(std::move(value));
    };
    for (std::size_t i = 0; i < N; ++i) {
        if (!by_sequence[i]) {
            missing.push_back(table[i].name);
            continue;
        }
        add_once(hosts, by_sequence[i]->host);
        add_once(limits, std::to_string(by_sequence[i]->app_memory_limit_mb));
    }
    if (!missing.empty())
        return "missing sequences: " + join(missing);
    if (hosts.size() > 1)
        return "receipts declare different hosts: " + join(hosts);
    if (limits.size() > 1)
        return "receipts record different app_memory_limit_mb: " + join(limits);

    for (std::size_t i = 0; i < N; ++i) {
        const auto& r = *by_sequence[i];
        const std::string name = table[i].name;
        const std::string basic = receipt_problem(name, r);
        if (!basic.empty())
            return basic;
        const std::size_t observed = observed_step(r.steps);
        const std::string problem = check(name, r, observed);
        if (!problem.empty())
            return problem;
        created[i] = r.steps[observed].created;
    }
    return {};
}

// Why an init step did not reach its stage, for the init and capture campaigns.
std::string init_stopped(const std::string& name, const D3d12QueueStep& init) {
    return name + ": init stopped after " +
           (init.stage_reached.empty() ? std::string("no stage") : init.stage_reached) +
           ", before " + init.state + " (" + init.failed_call + " hr=" + hex(init.create_hresult) +
           ")";
}

} // namespace

std::optional<std::vector<D3d12QueueStep>> d3d12_queue_sequence_steps(const std::string& name) {
    const D3d12QueueSequence* sequence = find(kD3d12QueueSequences, name);
    if (!sequence)
        sequence = find(kD3d12QueueStateSequences, name);
    if (!sequence)
        sequence = find(kD3d12QueueInitSequences, name);
    if (!sequence)
        sequence = find(kD3d12QueueCaptureSequences, name);
    if (!sequence)
        sequence = find(kD3d12QueueIsolateSequences, name);
    if (sequence) {
        std::vector<D3d12QueueStep> steps;
        std::istringstream words(sequence->steps);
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
            } else if (word[0] == '=' && known_state(what)) {
                step.kind = "state";
                step.state = what;
                step.queue_step = static_cast<int>(steps.size());
            } else if (word[0] == '@' && steps.empty() && d3d12_init_stage(what)) {
                // The init acquires the device: only as the first step.
                step.kind = "init";
                step.state = what;
                step.queue_step = 0;
            } else {
                return std::nullopt; // a malformed row is not a sequence
            }
            steps.push_back(std::move(step));
        }
        // A state or an init is read by the COPY create that follows it, the
        // last step; an init's device holds no probe-built state.
        bool has_state = false, has_init = false;
        for (const auto& step : steps) {
            has_state = has_state || step.kind == "state";
            has_init = has_init || step.kind == "init";
        }
        if ((has_state && has_init) ||
            ((has_state || has_init) &&
             (steps.back().kind != "create" || steps.back().queue_type != "copy")))
            return std::nullopt;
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
                         {"state", s.state},
                         {"create_hresult", s.create_hresult},
                         {"created", s.created},
                         {"released", s.released},
                         {"failed_call", s.failed_call},
                         {"stage_reached", s.stage_reached},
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

    bool created[kD3d12QueueSequenceCount] = {};
    const std::string problem = read_campaign(
        receipts, kD3d12QueueSequences,
        [](const std::string& name, const D3d12QueueProbeResult& r, std::size_t observed) {
            for (std::size_t s = 0; s < r.steps.size(); ++s)
                if (s != observed && r.steps[s].kind == "create" && !r.steps[s].created)
                    return name + ": step " + std::to_string(s) + " (create " +
                           r.steps[s].queue_type + ") was refused, which no hypothesis predicts";
            return std::string();
        },
        created);
    if (!problem.empty())
        return inconclusive(problem);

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

std::string d3d12_queue_state_verdict_text(const D3d12QueueStateVerdict& verdict) {
    switch (verdict.classification) {
    case D3d12QueueStateClassification::cause:
        return "cause:" + verdict.state;
    case D3d12QueueStateClassification::any_state:
        return "any_state";
    case D3d12QueueStateClassification::combination:
        return "combination";
    case D3d12QueueStateClassification::not_in_listed_state:
        return "not_in_listed_state";
    case D3d12QueueStateClassification::inconclusive:
        break;
    }
    return "inconclusive";
}

// The truth table is in the header. scripts/verify-d3d12-queues.py applies the
// same rule (--campaign state); tests/test_d3d12_queues.py holds the two to
// the same answers.
D3d12QueueStateVerdict
classify_d3d12_queue_state_receipts(const std::vector<D3d12QueueProbeResult>& receipts) {
    using C = D3d12QueueStateClassification;
    constexpr std::size_t kAlone = kD3d12QueueStateSequenceCount - 1; // the last row: all
    bool created[kD3d12QueueStateSequenceCount] = {};
    const std::string problem = read_campaign(
        receipts, kD3d12QueueStateSequences,
        [](const std::string& name, const D3d12QueueProbeResult& r, std::size_t observed) {
            // The COPY create reads the state only if all of it was built on a
            // device that was still there.
            for (std::size_t s = 0; s < observed; ++s)
                if (!r.steps[s].created)
                    return name + ": state " + r.steps[s].state + " was not built (" +
                           r.steps[s].failed_call + " hr=" + hex(r.steps[s].create_hresult) + ")";
            for (std::size_t s = 0; s < observed; ++s)
                if (r.steps[s].after.device_removed_reason_hresult != 0)
                    return name + ": device removed while the state was built (" +
                           hex(r.steps[s].after.device_removed_reason_hresult) +
                           "), before the COPY create";
            return std::string();
        },
        created);
    if (!problem.empty())
        return {C::inconclusive, {}, problem};

    // Rows 0..kAlone-1 build one state each, in kD3d12QueueStates order.
    std::vector<std::string> refused;
    for (std::size_t i = 0; i < kAlone; ++i)
        if (!created[i])
            refused.push_back(kD3d12QueueStates[i]);
    if (created[kAlone]) {
        if (refused.empty())
            return {C::not_in_listed_state,
                    {},
                    "COPY was created after each state alone and after all states together: the "
                    "cause is not in the listed state"};
        return {C::inconclusive,
                {},
                "COPY was refused after " + join(refused) +
                    " alone but created after all states together, which no prediction covers"};
    }
    if (refused.empty())
        return {C::combination,
                {},
                "COPY was created after each state alone and refused after all states together: "
                "the combination is needed"};
    if (refused.size() == 1)
        return {C::cause, refused[0],
                "COPY was refused after " + refused[0] +
                    " alone and after all states together, and created after each other state "
                    "alone"};
    return {C::any_state,
            {},
            "COPY was refused after each of " + join(refused) +
                " alone and after all states together: each of them suffices"};
}

std::optional<D3d12InitStage> d3d12_init_stage(const std::string& name) {
    for (std::size_t i = 0; i < kD3d12InitStageCount; ++i)
        if (name == kD3d12InitStages[i])
            return static_cast<D3d12InitStage>(i);
    return std::nullopt;
}

std::string d3d12_queue_init_verdict_text(const D3d12QueueInitVerdict& verdict) {
    switch (verdict.classification) {
    case D3d12QueueInitClassification::first_refusal_after:
        return "first_refusal_after:" + verdict.stage;
    case D3d12QueueInitClassification::never_refused:
        return "never_refused";
    case D3d12QueueInitClassification::non_monotonic:
        return "non_monotonic";
    case D3d12QueueInitClassification::inconclusive:
        break;
    }
    return "inconclusive";
}

// The truth table is in the header. scripts/verify-d3d12-queues.py applies the
// same rule (--campaign init); tests/test_d3d12_queues.py holds the two to the
// same answers.
D3d12QueueInitVerdict
classify_d3d12_queue_init_receipts(const std::vector<D3d12QueueProbeResult>& receipts) {
    using C = D3d12QueueInitClassification;
    bool created[kD3d12QueueInitSequenceCount] = {};
    const std::string problem = read_campaign(
        receipts, kD3d12QueueInitSequences,
        [](const std::string& name, const D3d12QueueProbeResult& r, std::size_t) {
            // The COPY create reads the stage only if the init reached it on a
            // device that was still there.
            const D3d12QueueStep& init = r.steps.front();
            if (!init.created)
                return init_stopped(name, init);
            if (init.after.device_removed_reason_hresult != 0)
                return name + ": device removed by the init (" +
                       hex(init.after.device_removed_reason_hresult) + "), before the COPY create";
            return std::string();
        },
        created);
    if (!problem.empty())
        return {C::inconclusive, {}, problem};

    // Row i of the table is stage i.
    std::vector<std::string> refused, later;
    std::size_t first = kD3d12QueueInitSequenceCount;
    for (std::size_t i = 0; i < kD3d12QueueInitSequenceCount; ++i) {
        if (!created[i]) {
            refused.push_back(kD3d12InitStages[i]);
            first = std::min(first, i);
        } else if (first < i) {
            later.push_back(kD3d12InitStages[i]);
        }
    }
    if (refused.empty())
        return {C::never_refused,
                {},
                std::string("COPY was created after every stage through ") +
                    kD3d12InitStages[kD3d12InitStageCount - 1] +
                    ": the refusal needs something the init and the selftest do not do"};
    if (!later.empty())
        return {C::non_monotonic,
                {},
                "COPY was refused after " + join(refused) + " and created after " + join(later) +
                    ", a later stage: the refusal does not persist"};
    if (first == 0)
        return {C::first_refusal_after, refused[0],
                "COPY was refused after every stage, from " + refused[0] + " on"};
    return {C::first_refusal_after, refused[0],
            std::string("COPY was created after each stage through ") +
                kD3d12InitStages[first - 1] + " and refused from " + refused[0] + " on"};
}

std::string d3d12_queue_capture_verdict_text(const D3d12QueueCaptureVerdict& verdict) {
    switch (verdict.classification) {
    case D3d12QueueCaptureClassification::reproduced:
        return "reproduced:" + join(verdict.sequences, ",");
    case D3d12QueueCaptureClassification::not_reproducible:
        return "not_reproducible";
    case D3d12QueueCaptureClassification::inconclusive:
        break;
    }
    return "inconclusive";
}

// The truth table is in the header. scripts/verify-d3d12-queues.py applies the
// same rule (--campaign capture); tests/test_d3d12_queues.py holds the two to
// the same answers.
D3d12QueueCaptureVerdict
classify_d3d12_queue_capture_receipts(const std::vector<D3d12QueueProbeResult>& receipts) {
    using C = D3d12QueueCaptureClassification;
    bool created[kD3d12QueueCaptureSequenceCount] = {};
    const std::string problem = read_campaign(
        receipts, kD3d12QueueCaptureSequences,
        [](const std::string& name, const D3d12QueueProbeResult& r, std::size_t observed) {
            // The COPY create reads the capture's order only if every step
            // before it did what the table says on a device that was still there.
            if (!r.steps.front().created)
                return init_stopped(name, r.steps.front());
            for (std::size_t s = 0; s < observed; ++s) {
                const D3d12QueueStep& step = r.steps[s];
                const std::string at = name + ": step " + std::to_string(s) + " (" + step.kind +
                                       " " + step.queue_type + ")";
                if (step.kind == "create" && !step.created)
                    return at + " was refused, before the COPY create";
                if (step.kind == "release" && !step.released)
                    return at + " found no queue to release, before the COPY create";
                if (step.after.device_removed_reason_hresult != 0)
                    return name + ": device removed after step " + std::to_string(s) + " (" +
                           step.kind + " " +
                           (step.queue_type.empty() ? step.state : step.queue_type) + ", " +
                           hex(step.after.device_removed_reason_hresult) +
                           "), before the COPY create";
            }
            return std::string();
        },
        created);
    if (!problem.empty())
        return {C::inconclusive, {}, problem};

    std::vector<std::string> refused, kept;
    for (std::size_t i = 0; i < kD3d12QueueCaptureSequenceCount; ++i)
        (created[i] ? kept : refused).push_back(kD3d12QueueCaptureSequences[i].name);
    if (refused.empty())
        return {C::not_reproducible,
                {},
                "COPY was created after the COMPUTE queue was created and released in every "
                "sequence: the refusal does not reproduce on this build and firmware"};
    const std::string where = kept.empty() ? std::string("every sequence")
                                           : join(refused) + " and created in " + join(kept);
    return {C::reproduced, refused,
            "COPY was refused after the COMPUTE queue was created and released in " + where};
}

const char* d3d12_queue_isolate_classification_text(D3d12QueueIsolateClassification c) {
    switch (c) {
    case D3d12QueueIsolateClassification::no_hang:
        return "no_hang";
    case D3d12QueueIsolateClassification::compute_release:
        return "compute_release";
    case D3d12QueueIsolateClassification::compute_queue:
        return "compute_queue";
    case D3d12QueueIsolateClassification::any_queue:
        return "any_queue";
    case D3d12QueueIsolateClassification::unclassified:
        return "unclassified";
    case D3d12QueueIsolateClassification::inconclusive:
        break;
    }
    return "inconclusive";
}

namespace {

std::string describe_step(const D3d12QueueStep& step) {
    return step.kind + " " + (step.queue_type.empty() ? step.state : step.queue_type);
}

// One isolate receipt whose basic checks passed: its observation, or why it
// cannot be read. The first removal ends the reading: a step after it ran on
// a removed device.
std::string observe_isolate(const std::string& name, const D3d12QueueProbeResult& r,
                            D3d12QueueIsolateObservation& o) {
    const D3d12QueueStep& init = r.steps.front();
    if (!init.created)
        return init_stopped(name, init);
    if (init.after.device_removed_reason_hresult != 0)
        return name + ": device removed after step 0 (" + describe_step(init) + ", " +
               hex(init.after.device_removed_reason_hresult) + "), before the queue steps";
    const std::size_t copy = observed_step(r.steps);
    o.sequence = name;
    o.copy_create_hresult = r.steps[copy].create_hresult;
    for (std::size_t s = 1; s < r.steps.size(); ++s) {
        const D3d12QueueStep& step = r.steps[s];
        if (step.after.device_removed_reason_hresult != 0) {
            o.removed_after_step = static_cast<int>(s);
            o.removed_reason_hresult = step.after.device_removed_reason_hresult;
            return {};
        }
        const std::string at =
            name + ": step " + std::to_string(s) + " (" + describe_step(step) + ")";
        if (step.kind == "create" && !step.created && s != copy)
            return at + " was refused (" + hex(step.create_hresult) + ") with the device present";
        if (step.kind == "release" && !step.released)
            return at + " found no queue to release, with the device present";
    }
    return {};
}

} // namespace

// The truth table is in the header. scripts/verify-d3d12-queues.py applies the
// same rule (--campaign isolate); tests/test_d3d12_queues.py holds the two to
// the same answers.
D3d12QueueIsolateVerdict
classify_d3d12_queue_isolate_receipts(const std::vector<D3d12QueueProbeResult>& receipts,
                                      std::size_t repeats) {
    using C = D3d12QueueIsolateClassification;
    constexpr std::size_t N = kD3d12QueueIsolateSequenceCount;
    const auto inconclusive = [](std::string reason) {
        D3d12QueueIsolateVerdict v;
        v.reason = std::move(reason);
        return v;
    };
    std::vector<const D3d12QueueProbeResult*> by_sequence[N];
    std::vector<std::size_t> index_of; // the table row of each receipt, in input order
    for (const auto& r : receipts) {
        std::size_t i = 0;
        while (i < N && r.sequence != kD3d12QueueIsolateSequences[i].name)
            ++i;
        if (i == N)
            return inconclusive("receipt for unknown sequence '" + r.sequence + "'");
        by_sequence[i].push_back(&r);
        index_of.push_back(i);
    }
    std::vector<std::string> counts, hosts, limits;
    const auto add_once = [](std::vector<std::string>& seen, std::string value) {
        if (std::find(seen.begin(), seen.end(), value) == seen.end())
            seen.push_back(std::move(value));
    };
    for (std::size_t i = 0; i < N; ++i) {
        if (by_sequence[i].size() != repeats)
            counts.push_back(std::string(kD3d12QueueIsolateSequences[i].name) + " " +
                             std::to_string(by_sequence[i].size()));
        for (const auto* r : by_sequence[i]) {
            add_once(hosts, r->host);
            add_once(limits, std::to_string(r->app_memory_limit_mb));
        }
    }
    if (!counts.empty())
        return inconclusive("receipt counts differ from " + std::to_string(repeats) +
                            " per sequence: " + join(counts));
    if (hosts.size() > 1)
        return inconclusive("receipts declare different hosts: " + join(hosts));
    if (limits.size() > 1)
        return inconclusive("receipts record different app_memory_limit_mb: " + join(limits));
    for (std::size_t i = 0; i < N; ++i) {
        for (const auto* r : by_sequence[i]) {
            const std::string name = kD3d12QueueIsolateSequences[i].name;
            std::string problem = receipt_problem(name, *r);
            D3d12QueueIsolateObservation unused;
            if (problem.empty())
                problem = observe_isolate(name, *r, unused);
            if (!problem.empty())
                return inconclusive(problem);
        }
    }

    D3d12QueueIsolateVerdict v;
    v.hangs.assign(N, 0);
    // Per sequence, each distinct removal (step, its action, reason) with its count.
    std::vector<std::pair<std::tuple<int, std::string, std::uint32_t>, int>> removals[N];
    std::vector<std::pair<std::pair<std::size_t, std::uint32_t>, int>> copy_refused;
    bool release_only = true; // every removal first seen right after a release step
    for (std::size_t n = 0; n < receipts.size(); ++n) {
        const std::size_t i = index_of[n];
        const auto& r = receipts[n];
        D3d12QueueIsolateObservation o;
        observe_isolate(r.sequence, r, o);
        v.observations.push_back(o);
        if (o.removed_after_step >= 0) {
            ++v.hangs[i];
            const auto& step = r.steps[static_cast<std::size_t>(o.removed_after_step)];
            release_only = release_only && step.kind == "release";
            const auto key = std::make_tuple(o.removed_after_step, describe_step(step),
                                             o.removed_reason_hresult);
            auto found = std::find_if(removals[i].begin(), removals[i].end(),
                                      [&](const auto& e) { return e.first == key; });
            if (found == removals[i].end())
                removals[i].push_back({key, 1});
            else
                ++found->second;
        } else if (o.copy_create_hresult != 0) {
            const auto key = std::make_pair(i, o.copy_create_hresult);
            auto found = std::find_if(copy_refused.begin(), copy_refused.end(),
                                      [&](const auto& e) { return e.first == key; });
            if (found == copy_refused.end())
                copy_refused.push_back({key, 1});
            else
                ++found->second;
        }
    }
    const auto times = [](int count) {
        return count > 1 ? " x" + std::to_string(count) : std::string();
    };
    std::vector<std::string> summary;
    for (std::size_t i = 0; i < N; ++i) {
        v.pattern += v.hangs[i] > 0 ? 'Y' : 'N';
        std::string line = std::string(kD3d12QueueIsolateSequences[i].name) + " " +
                           std::to_string(v.hangs[i]) + "/" + std::to_string(repeats);
        std::sort(removals[i].begin(), removals[i].end());
        std::vector<std::string> where;
        for (const auto& [key, count] : removals[i])
            where.push_back("step " + std::to_string(std::get<0>(key)) + " (" + std::get<1>(key) +
                            ", " + hex(std::get<2>(key)) + ")" + times(count));
        if (!where.empty())
            line += " removed after " + join(where);
        summary.push_back(line);
    }
    std::string details = "; " + join(summary, "; ");
    if (!copy_refused.empty()) {
        std::sort(copy_refused.begin(), copy_refused.end());
        std::vector<std::string> refused;
        for (const auto& [key, count] : copy_refused)
            refused.push_back(std::string(kD3d12QueueIsolateSequences[key.first].name) + " (" +
                              hex(key.second) + ")" + times(count));
        details += "; COPY refused with the device present: " + join(refused);
    }

    // R release a COMPUTE queue, H keep one, D DIRECT only (rows 0 2, 1 3, 4 5).
    const std::string& p = v.pattern;
    const bool r_hung = p[0] == 'Y' || p[2] == 'Y', h_hung = p[1] == 'Y' || p[3] == 'Y',
               d_hung = p[4] == 'Y' || p[5] == 'Y';
    std::string reading;
    if (!r_hung && !h_hung && !d_hung) {
        v.classification = C::no_hang;
        reading = "no launch of " + std::to_string(N * repeats) +
                  " removed the device, so the fourth run's hang did not reappear";
    } else if (d_hung) {
        if (r_hung || h_hung) {
            v.classification = C::any_queue;
            reading = "a DIRECT-only sequence hung as well as a COMPUTE sequence, so the hang does "
                      "not need a COMPUTE queue";
        } else {
            v.classification = C::unclassified;
            reading = "hang pattern " + p +
                      " matches no reading: only DIRECT-only sequences hung, and no sequence "
                      "with a COMPUTE queue did";
        }
    } else if (h_hung) {
        v.classification = C::compute_queue;
        reading = "a sequence that keeps its COMPUTE queue hung, and no DIRECT-only sequence did";
    } else if (release_only) {
        v.classification = C::compute_release;
        reading = "only sequences that release a COMPUTE queue hung, each removal right after "
                  "that release";
    } else {
        v.classification = C::unclassified;
        reading = "hang pattern " + p +
                  " matches no reading: only sequences that release a COMPUTE queue hung, but a "
                  "removal first appeared at another step than the release";
    }
    v.reason = reading + details;
    return v;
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

        #include <cstdlib>
        #include <memory>

        #include "d3d12_compute.h"
        #include "ggml_d3d12_internal.h" // the init campaign's ggml_d3d12_init_through
  // The backend's first compute kernel, for the pipeline state. Only the
        // compiled bytes: the probe registers no backend.
        #include "ggml_d3d12_mmv_q4_0_t64_dxil.h"
        #include "xllama/platform.h"

namespace xllama {
namespace {

using Microsoft::WRL::ComPtr;

// The backend's timestamp query heaps and their resolve buffers: the one it
// creates at init (2 queries, 256 bytes), and the dispatch timing's at its
// smallest (256 queries, 8 bytes each rounded up to 256).
constexpr UINT kTimestampQueries = 2;
constexpr UINT64 kTimestampResolveBytes = 256;
constexpr UINT kDispatchTimestampQueries = 256;
constexpr UINT64 kDispatchTimestampResolveBytes = 2048;

// Everything the state steps built. It outlives the COPY create and is
// released when the sequence ends, or kept until the process exits if the
// executed list's fence never completed.
struct HeldState {
    d3d12c::ProbeCommands executed; // DIRECT queue, fence, allocator and list
    ComPtr<ID3D12QueryHeap> timestamps;
    ComPtr<ID3D12Resource> timestamps_resolve;
    ComPtr<ID3D12QueryHeap> dispatch_timestamps;
    ComPtr<ID3D12Resource> dispatch_timestamps_resolve;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline;
    d3d12c::ProbeCommands commands; // allocator and list only, no queue
    ComPtr<ID3D12Resource> weights;
    ComPtr<ID3D12Resource> staging;
};

// Records a state that was not built: the call and its HRESULT.
bool not_built(D3d12QueueStep& step, const std::string& call, HRESULT hr) {
    step.created = false;
    step.failed_call = call;
    step.create_hresult = static_cast<std::uint32_t>(hr);
    return false;
}

// The same from a d3d12_compute error, "<call> hr=0x…", or a message with no
// HRESULT (a fence that did not complete), recorded as E_FAIL.
bool not_built(D3d12QueueStep& step, const std::string& error) {
    const std::size_t at = error.rfind(" hr=0x");
    if (at == std::string::npos)
        return not_built(step, error, E_FAIL);
    return not_built(step, error.substr(0, at),
                     static_cast<HRESULT>(std::strtoul(error.c_str() + at + 6, nullptr, 16)));
}

// One kind of state from kD3d12QueueStates on `device`, kept in `held`.
// Returns step.created.
bool build_state(ID3D12Device* device, HeldState& held, D3d12QueueStep& step) {
    std::string error;
    HRESULT hr = S_OK;
    step.created = true;
    if (step.state == "executed") {
        // The CommandContext the backend derives from: a DIRECT queue with its
        // fence, one allocator and list. One UAV barrier, executed and waited
        // on through the shared Submission fence rules.
        d3d12c::ProbeCommands& c = held.executed;
        c.device = device;
        if (!c.init_queue(&error) || !c.init_list(&error))
            return not_built(step, error);
        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; // null resource: every UAV access
        c.cl->ResourceBarrier(1, &barrier);
        if (!c.close_list(error) || !c.execute(error))
            return not_built(step, error);
    } else if (step.state == "timestamps") {
        D3D12_QUERY_HEAP_DESC desc = {};
        desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        desc.Count = kTimestampQueries;
        hr = device->CreateQueryHeap(&desc, IID_PPV_ARGS(&held.timestamps));
        if (FAILED(hr))
            return not_built(step, "CreateQueryHeap(2)", hr);
        held.timestamps_resolve = d3d12c::create_buffer(
            device, kTimestampResolveBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST, "ts_rb", &error);
        if (!held.timestamps_resolve)
            return not_built(step, error);
        desc.Count = kDispatchTimestampQueries;
        hr = device->CreateQueryHeap(&desc, IID_PPV_ARGS(&held.dispatch_timestamps));
        if (FAILED(hr))
            return not_built(step, "CreateQueryHeap(256)", hr);
        held.dispatch_timestamps_resolve = d3d12c::create_buffer(
            device, kDispatchTimestampResolveBytes, D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, "dts_rb", &error);
        if (!held.dispatch_timestamps_resolve)
            return not_built(step, error);
    } else if (step.state == "pipeline") {
        held.root = d3d12c::create_backend_root_sig(device, false, &error);
        if (!held.root)
            return not_built(step, error);
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
        desc.pRootSignature = held.root.Get();
        desc.CS.pShaderBytecode = kGgmlD3d12MmvQ40T64Dxil;
        desc.CS.BytecodeLength = kGgmlD3d12MmvQ40T64DxilSize;
        hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&held.pipeline));
        if (FAILED(hr))
            return not_built(step, "CreateComputePipelineState", hr);
    } else if (step.state == "commands") {
        // As the backend holds its allocator and list while it records: created
        // open, closed at init, then both reset for the next list, left open.
        d3d12c::ProbeCommands& c = held.commands;
        c.device = device;
        if (!c.init_list(&error) || !c.close_list(error) || !c.reset_list(nullptr, error))
            return not_built(step, error);
    } else if (step.state == "buffers") {
        held.weights = d3d12c::create_buffer(device, kD3d12QueueStateDefaultBytes,
                                             D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                                             D3D12_RESOURCE_STATE_COMMON, "D3D12_Weights", &error);
        if (!held.weights)
            return not_built(step, error);
        held.staging = d3d12c::create_buffer(device, kD3d12QueueStateUploadBytes,
                                             D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                             D3D12_RESOURCE_STATE_GENERIC_READ, "staging", &error);
        if (!held.staging)
            return not_built(step, error);
        void* mapped = nullptr; // mapped for its lifetime, as the backend's ring is
        hr = held.staging->Map(0, nullptr, &mapped);
        if (FAILED(hr))
            return not_built(step, "Map staging", hr);
    } else {
        return not_built(step, "unknown state " + step.state, E_INVALIDARG);
    }
    return true;
}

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

    // An init sequence's device is the backend's: its init step runs the
    // backend's own init through the stage it names and hands that device back.
    // Every other sequence creates the probe's own device with the helper every
    // probe uses; no GGML backend is registered then, so no other queue exists.
    const bool init_sequence = plan.front().kind == "init";
    D3d12InitThrough through;
    ComPtr<ID3D12Device> device;
    if (init_sequence) {
        through = ggml_d3d12_init_through(*d3d12_init_stage(plan.front().state));
        device = through.device;
        if (!device) {
            r.error = "d3d12 backend init: " +
                      (through.error.empty() ? std::string("no device") : through.error);
            return;
        }
    } else {
        std::string device_error;
        device = d3d12c::create_device(&device_error);
        if (!device) {
            r.error = device_error;
            return;
        }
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
    if (!init_sequence) {
        r.before = state();
        note("before " + describe(r.before));
    }

    // The queues receive no commands. queues[i] is what step i created; a
    // state step builds into `held`. A step after a refused create, a state
    // not built or a removed device still runs: CreateCommandQueue on a
    // removed device returns an HRESULT, and that result is part of the record.
    r.steps = std::move(plan);
    std::vector<ComPtr<ID3D12CommandQueue>> queues(r.steps.size());
    auto held = std::make_unique<HeldState>();
    for (std::size_t i = 0; i < r.steps.size(); ++i) {
        D3d12QueueStep& step = r.steps[i];
        std::string line =
            "step " + std::to_string(i) + " " + step.kind + " " +
            (step.kind == "create" || step.kind == "release" ? step.queue_type : step.state);
        if (step.kind == "init") {
            // Already run, before the device existed for the probe.
            const std::size_t asked = static_cast<std::size_t>(*d3d12_init_stage(step.state)) + 1;
            step.stage_reached = through.stages ? kD3d12InitStages[through.stages - 1] : "";
            step.created = through.stages == asked;
            if (!step.created)
                not_built(step, through.error.empty() ? "init stopped" : through.error);
            line += " reached=" + (step.stage_reached.empty() ? "-" : step.stage_reached);
            if (!step.created)
                line += " " + d3d12c::hr_message(step.failed_call.c_str(),
                                                 static_cast<HRESULT>(step.create_hresult));
        } else if (step.kind == "state") {
            build_state(device.Get(), *held, step);
            line += " built=" + std::to_string(step.created);
            if (!step.created)
                line += " " + d3d12c::hr_message(step.failed_call.c_str(),
                                                 static_cast<HRESULT>(step.create_hresult));
        } else if (step.kind == "create") {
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
    // A list whose fence never completed may still be in flight: its queue
    // and objects stay owned until the process exits.
    if (held->executed.pending())
        static_cast<void>(held.release());
}

} // namespace
} // namespace xllama

    #endif // _WIN32
#endif     // XLLAMA_USE_LLAMA
