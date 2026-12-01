// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/d3d12_queue_probe.h"

#include <algorithm>
#include <doctest/doctest.h>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

using namespace xllama;

namespace {

constexpr std::uint32_t kOutOfMemory = 0x8007000e; // what the Series S returned for COPY
constexpr std::uint32_t kDeviceHung = 0x887a0006;

// The step a sequence is read by: its COPY create, or the third create of the
// two sequences that have no COPY.
std::size_t observed_step(const std::vector<D3d12QueueStep>& steps) {
    for (std::size_t i = 0; i < steps.size(); ++i)
        if (steps[i].queue_type == "copy" && steps[i].kind == "create")
            return i;
    return steps.size() - 1;
}

// What a launch records when every create but the observed one succeeds.
D3d12QueueProbeResult receipt(const std::string& sequence, bool observed_created) {
    D3d12QueueProbeResult r;
    r.host = "xbox-series-s-declared";
    r.sequence = sequence;
    r.app_memory_limit_mb = 5120;
    r.before = {0, true, 8000000000ull, 1000000ull};
    r.steps = d3d12_queue_sequence_steps(sequence).value();
    if (r.steps.front().kind == "init")
        r.before = {}; // the backend's device does not exist before the init step
    const std::size_t observed = observed_step(r.steps);
    bool removed = false;
    for (std::size_t i = 0; i < r.steps.size(); ++i) {
        auto& s = r.steps[i];
        if (s.kind == "create") {
            s.created = i != observed || observed_created;
            s.create_hresult = s.created ? 0 : kOutOfMemory;
            removed = removed || !s.created;
        } else if (s.kind == "release") {
            s.released = true;
        } else {
            s.created = true; // a state step built, an init step that reached its stage
            if (s.kind == "init")
                s.stage_reached = s.state;
        }
        s.after = {removed ? kDeviceHung : 0, true, 8000000000ull, 1000000ull + 4096 * (i + 1)};
    }
    return r;
}

// One character per sequence, in table order: Y created, N refused, - no receipt.
std::vector<D3d12QueueProbeResult> receipts(const std::string& pattern) {
    REQUIRE(pattern.size() == kD3d12QueueSequenceCount);
    std::vector<D3d12QueueProbeResult> out;
    for (std::size_t i = 0; i < pattern.size(); ++i)
        if (pattern[i] != '-')
            out.push_back(receipt(kD3d12QueueSequences[i].name, pattern[i] == 'Y'));
    return out;
}

// The same for the state campaign's table.
std::vector<D3d12QueueProbeResult> state_receipts(const std::string& pattern) {
    REQUIRE(pattern.size() == kD3d12QueueStateSequenceCount);
    std::vector<D3d12QueueProbeResult> out;
    for (std::size_t i = 0; i < pattern.size(); ++i)
        if (pattern[i] != '-')
            out.push_back(receipt(kD3d12QueueStateSequences[i].name, pattern[i] == 'Y'));
    return out;
}

// The same for the init campaign's table.
std::vector<D3d12QueueProbeResult> init_receipts(const std::string& pattern) {
    REQUIRE(pattern.size() == kD3d12QueueInitSequenceCount);
    std::vector<D3d12QueueProbeResult> out;
    for (std::size_t i = 0; i < pattern.size(); ++i)
        if (pattern[i] != '-')
            out.push_back(receipt(kD3d12QueueInitSequences[i].name, pattern[i] == 'Y'));
    return out;
}

// The same for the capture campaign's table.
std::vector<D3d12QueueProbeResult> capture_receipts(const std::string& pattern) {
    REQUIRE(pattern.size() == kD3d12QueueCaptureSequenceCount);
    std::vector<D3d12QueueProbeResult> out;
    for (std::size_t i = 0; i < pattern.size(); ++i)
        if (pattern[i] != '-')
            out.push_back(receipt(kD3d12QueueCaptureSequences[i].name, pattern[i] == 'Y'));
    return out;
}

constexpr std::uint32_t kDeviceRemoved = 0x887a0005; // a create on a removed device

// What an isolate launch records: the init reaches its stage and every queue
// step succeeds; when `removed`, the device reports a removal from the step
// before the COPY create on (a release in the release sequences, as in the
// fourth run), and the COPY create then returns DXGI_ERROR_DEVICE_REMOVED.
D3d12QueueProbeResult isolate_receipt(const std::string& sequence, bool removed) {
    D3d12QueueProbeResult r = receipt(sequence, true);
    const std::size_t copy = observed_step(r.steps);
    for (std::size_t i = copy - 1; removed && i < r.steps.size(); ++i)
        r.steps[i].after.device_removed_reason_hresult = kDeviceHung;
    if (removed) {
        r.steps[copy].created = false;
        r.steps[copy].create_hresult = kDeviceRemoved;
    }
    return r;
}

// One character per isolate sequence, in table order: how many of its
// kD3d12QueueIsolateRepeats launches removed the device (0-9), or - for no
// receipt. The receipts come round-robin, as the driver launches them: every
// sequence once, then every sequence again; launch k of a sequence removes
// the device when k <= its count.
std::vector<D3d12QueueProbeResult> isolate_receipts(const std::string& pattern) {
    REQUIRE(pattern.size() == kD3d12QueueIsolateSequenceCount);
    std::vector<D3d12QueueProbeResult> out;
    for (std::size_t k = 1; k <= kD3d12QueueIsolateRepeats; ++k)
        for (std::size_t i = 0; i < pattern.size(); ++i)
            if (pattern[i] != '-')
                out.push_back(isolate_receipt(kD3d12QueueIsolateSequences[i].name,
                                              k <= static_cast<std::size_t>(pattern[i] - '0')));
    return out;
}

D3d12QueueProbeResult& of(std::vector<D3d12QueueProbeResult>& all, const std::string& sequence) {
    for (auto& r : all)
        if (r.sequence == sequence)
            return r;
    FAIL("no receipt for " << sequence);
    return all.front();
}

} // namespace

TEST_CASE("d3d12_queue_probe: the sequence table") {
    struct Step {
        const char* kind;
        const char* queue_type;
        int queue_step;
    };
    struct Row {
        const char* name;
        std::vector<Step> steps;
    };
    const Row rows[] = {
        {"copy-only", {{"create", "copy", 0}}},
        {"copy-first", {{"create", "copy", 0}, {"create", "direct", 1}, {"create", "compute", 2}}},
        {"default-order",
         {{"create", "direct", 0},
          {"create", "compute", 1},
          {"release", "compute", 1},
          {"create", "copy", 3}}},
        {"compute-held",
         {{"create", "direct", 0}, {"create", "compute", 1}, {"create", "copy", 2}}},
        {"third-direct",
         {{"create", "direct", 0}, {"create", "compute", 1}, {"create", "direct", 2}}},
        {"third-compute",
         {{"create", "direct", 0}, {"create", "compute", 1}, {"create", "compute", 2}}},
    };
    REQUIRE(kD3d12QueueSequenceCount == 6);
    for (std::size_t i = 0; i < kD3d12QueueSequenceCount; ++i) {
        CAPTURE(rows[i].name);
        CHECK(std::string(kD3d12QueueSequences[i].name) == rows[i].name);
        const auto steps = d3d12_queue_sequence_steps(rows[i].name);
        REQUIRE(steps);
        REQUIRE(steps->size() == rows[i].steps.size());
        for (std::size_t s = 0; s < steps->size(); ++s) {
            CAPTURE(s);
            const auto& step = (*steps)[s];
            CHECK(step.kind == rows[i].steps[s].kind);
            CHECK(step.queue_type == rows[i].steps[s].queue_type);
            CHECK(step.queue_step == rows[i].steps[s].queue_step);
            // A plan carries no result.
            CHECK(step.create_hresult == 0);
            CHECK_FALSE(step.created);
            CHECK_FALSE(step.released);
            CHECK_FALSE(step.after.memory_queried);
        }
    }
    CHECK(kD3d12QueueProbeSchema == 3);
}

TEST_CASE("d3d12_queue_probe: the state sequence table") {
    REQUIRE(kD3d12QueueStateCount == 5);
    const char* states[] = {"executed", "timestamps", "pipeline", "commands", "buffers"};
    for (std::size_t i = 0; i < kD3d12QueueStateCount; ++i)
        CHECK(std::string(kD3d12QueueStates[i]) == states[i]);
    const char* names[] = {"state-executed", "state-timestamps", "state-pipeline",
                           "state-commands", "state-buffers",    "state-all"};
    REQUIRE(kD3d12QueueStateSequenceCount == 6);
    for (std::size_t i = 0; i < kD3d12QueueStateSequenceCount; ++i) {
        CAPTURE(names[i]);
        CHECK(std::string(kD3d12QueueStateSequences[i].name) == names[i]);
        const auto steps = d3d12_queue_sequence_steps(names[i]);
        REQUIRE(steps);
        // One state step per kind (all five for state-all), then the COPY create.
        const std::size_t built = i < 5 ? 1 : 5;
        REQUIRE(steps->size() == built + 1);
        for (std::size_t s = 0; s < built; ++s) {
            CAPTURE(s);
            const auto& step = (*steps)[s];
            CHECK(step.kind == "state");
            CHECK(step.state == states[i < 5 ? i : s]);
            CHECK(step.queue_type.empty());
            CHECK(step.queue_step == static_cast<int>(s));
            CHECK_FALSE(step.created);
            CHECK(step.failed_call.empty());
        }
        const auto& copy = steps->back();
        CHECK(copy.kind == "create");
        CHECK(copy.queue_type == "copy");
        CHECK(copy.queue_step == static_cast<int>(built));
        CHECK(copy.state.empty());
    }
    // The first campaign's table is unchanged and the names do not overlap.
    for (const auto& queue : kD3d12QueueSequences)
        for (const auto& state : kD3d12QueueStateSequences)
            CHECK(std::string(queue.name) != state.name);
    // A state token names a listed state and cannot be released like a queue.
    CHECK(kD3d12QueueStateDefaultBytes == 524288ull * 18);
    CHECK(kD3d12QueueStateUploadBytes == 8ull << 20);
}

TEST_CASE("d3d12_queue_probe: an unknown sequence name is an error, never a default") {
    for (const char* name :
         {"", "copy", "COPY-ONLY", "copy-only ", "default", "third", "state", "executed",
          "state-ALL", "=executed +copy", "init", "init-DEVICE", "device", "@device +copy",
          "init-pipelines", "capture", "capture-SELFTEST", "@selftest +compute -1 +copy",
          "capture-selftest-direct "}) {
        CAPTURE(name);
        CHECK_FALSE(d3d12_queue_sequence_steps(name));
        const auto r = run_d3d12_queue_probe("xbox-series-s-declared", name);
        CHECK(r.error == "unknown sequence '" + std::string(name) + "'");
        CHECK(r.steps.empty());
        CHECK(r.sequence == name);
        CHECK(r.host == "xbox-series-s-declared");
    }
}

TEST_CASE("d3d12_queue_probe: no D3D12 on this platform") {
    const auto r = run_d3d12_queue_probe("xbox-unknown", "default-order");
    CHECK(r.error == "d3d12 unavailable on this platform");
    CHECK(r.host == "xbox-unknown");
    CHECK(r.sequence == "default-order");
    CHECK(r.steps.empty());
}

TEST_CASE("d3d12_queue_probe: the flag carries the declaration and the sequence") {
    const auto read = [](const std::string& text) {
        std::istringstream flag(text);
        return read_d3d12_queue_flag(flag);
    };
    for (const char* text : {"xbox-series-s\ncopy-only", "xbox-series-s\ncopy-only\n",
                             "xbox-series-s\r\ncopy-only\r\n"}) {
        CAPTURE(text);
        const auto flag = read(text);
        CHECK(flag.hardware == "xbox-series-s");
        CHECK(flag.sequence == "copy-only");
    }
    // No declaration: the first line is empty and the host stays unknown.
    CHECK(read("\nthird-compute\n").hardware.empty());
    CHECK(read("\nthird-compute\n").sequence == "third-compute");
    // A d3d12fault.flag-style flag names no sequence.
    CHECK(read("xbox-series-x").hardware == "xbox-series-x");
    CHECK(read("xbox-series-x").sequence.empty());
    CHECK(read("").sequence.empty());
    // The longest valid flag fits; a third line or an oversized flag is rejected whole.
    CHECK(read("xbox-series-x\r\ndefault-order\r\n").sequence == "default-order");
    CHECK(read("xbox-series-s\ncopy-only\nextra").hardware.empty());
    CHECK(read("xbox-series-s\ncopy-only\nextra").sequence.empty());
    const std::string oversized = "xbox-series-s\ncopy-only" + std::string(64, ' ');
    CHECK(read(oversized).hardware.empty());
    CHECK(read(oversized).sequence.empty());
}

TEST_CASE("d3d12_queue_probe: the receipt round-trips every field") {
    using nlohmann::json;
    auto r = receipt("default-order", false);
    r.steps[3].after.memory_queried = false;
    r.steps[3].after.local_budget_bytes = 0;
    r.steps[3].after.local_usage_bytes = 0;
    r.steps[0].after.local_budget_bytes = (std::uint64_t{1} << 40) + 1;
    const auto state = [](std::uint32_t removed, bool queried, std::uint64_t budget,
                          std::uint64_t usage) {
        return json{{"device_removed_reason_hresult", removed},
                    {"memory_queried", queried},
                    {"local_budget_bytes", budget},
                    {"local_usage_bytes", usage}};
    };
    const auto step = [](const char* kind, const char* type, int queue_step, std::uint32_t hr,
                         bool created, bool released, json after, const char* state = "",
                         const char* failed_call = "", const char* stage_reached = "") {
        return json{{"kind", kind},
                    {"queue_type", type},
                    {"queue_step", queue_step},
                    {"state", state},
                    {"create_hresult", hr},
                    {"created", created},
                    {"released", released},
                    {"failed_call", failed_call},
                    {"stage_reached", stage_reached},
                    {"after", std::move(after)}};
    };
    const json expected = {
        {"schema_version", 3},
        {"host", "xbox-series-s-declared"},
        {"sequence", "default-order"},
        {"app_memory_limit_mb", 5120},
        {"before", state(0, true, 8000000000ull, 1000000ull)},
        {"steps",
         {step("create", "direct", 0, 0, true, false,
               state(0, true, (std::uint64_t{1} << 40) + 1, 1004096ull)),
          step("create", "compute", 1, 0, true, false, state(0, true, 8000000000ull, 1008192ull)),
          step("release", "compute", 1, 0, false, true, state(0, true, 8000000000ull, 1012288ull)),
          step("create", "copy", 3, kOutOfMemory, false, false, state(kDeviceHung, false, 0, 0))}},
        {"error", ""},
    };
    const std::string text = format_d3d12_queue_probe_json(r);
    CHECK(text.find('\n') == std::string::npos);
    CHECK(json::parse(text) == expected);

    D3d12QueueProbeResult failed;
    failed.host = "xbox-unknown";
    failed.sequence = "quote \" and newline \n";
    failed.error = "unknown sequence 'quote \" and newline \n'";
    const json early = json::parse(format_d3d12_queue_probe_json(failed));
    CHECK(early.at("sequence") == "quote \" and newline \n");
    CHECK(early.at("error") == failed.error);
    CHECK(early.at("steps") == json::array());
    CHECK(early.at("before") == state(0, false, 0, 0));
    CHECK(early.at("app_memory_limit_mb") == 0);

    // A state step that was not built names the call and its HRESULT.
    auto built = receipt("state-all", false);
    built.steps[2].created = false;
    built.steps[2].create_hresult = kOutOfMemory;
    built.steps[2].failed_call = "CreateComputePipelineState";
    const json all = json::parse(format_d3d12_queue_probe_json(built));
    CHECK(all.at("sequence") == "state-all");
    CHECK(all.at("steps").size() == 6);
    CHECK(all.at("steps")[0] == step("state", "", 0, 0, true, false,
                                     state(0, true, 8000000000ull, 1004096ull), "executed"));
    CHECK(all.at("steps")[2] == step("state", "", 2, kOutOfMemory, false, false,
                                     state(0, true, 8000000000ull, 1012288ull), "pipeline",
                                     "CreateComputePipelineState"));
    CHECK(all.at("steps")[5] == step("create", "copy", 5, kOutOfMemory, false, false,
                                     state(kDeviceHung, true, 8000000000ull, 1024576ull)));

    // An init step records the stage it asked for and the last one reached.
    auto init = receipt("init-selftest", true);
    init.steps[0].created = false;
    init.steps[0].create_hresult = 0x80004005;
    init.steps[0].failed_call = "q4_0: graph_compute failed";
    init.steps[0].stage_reached = "backend";
    const json stopped = json::parse(format_d3d12_queue_probe_json(init));
    CHECK(stopped.at("before") == state(0, false, 0, 0));
    CHECK(stopped.at("steps")[0] == step("init", "", 0, 0x80004005, false, false,
                                         state(0, true, 8000000000ull, 1004096ull), "selftest",
                                         "q4_0: graph_compute failed", "backend"));
    CHECK(stopped.at("steps")[1] ==
          step("create", "copy", 1, 0, true, false, state(0, true, 8000000000ull, 1008192ull)));
}

TEST_CASE("d3d12_queue_probe: the classification names") {
    using C = D3d12QueueClassification;
    CHECK(std::string(d3d12_queue_classification_text(C::h1_type)) == "H1_type");
    CHECK(std::string(d3d12_queue_classification_text(C::h2_count)) == "H2_count");
    CHECK(std::string(d3d12_queue_classification_text(C::h3_order)) == "H3_order");
    CHECK(std::string(d3d12_queue_classification_text(C::h4_memory_or_other)) ==
          "H4_memory_or_other");
    CHECK(std::string(d3d12_queue_classification_text(C::copy_available)) == "copy_available");
    CHECK(std::string(d3d12_queue_classification_text(C::inconclusive)) == "inconclusive");
}

// tests/test_d3d12_queues.py reads this table and requires the same answers
// from scripts/verify-d3d12-queues.py.
TEST_CASE("d3d12_queue_probe: the truth table, one row per outcome and per conflict") {
    struct Case {
        const char*
            pattern; // copy-only copy-first default-order compute-held third-direct third-compute
        const char* classification;
        const char* reason;
    };
    const Case cases[] = {
        {"NNNNYY", "H1_type",
         "COPY was refused in all four sequences, also as the only queue, and a third DIRECT and "
         "a third COMPUTE were created"},
        {"YYNNNN", "H2_count",
         "the third queue was refused whatever its type (COPY, DIRECT, COMPUTE) and COPY was "
         "created as the first queue"},
        {"YYNYYY", "H3_order",
         "COPY was refused only after the COMPUTE queue was released (default-order); it was "
         "created alone, first and with COMPUTE alive, and a third DIRECT and a third COMPUTE "
         "were created"},
        {"YYYYYY", "copy_available",
         "COPY was created in copy-only, copy-first, default-order, compute-held"},
        {"YYYYNY", "copy_available",
         "COPY was created in copy-only, copy-first, default-order, compute-held; the third "
         "queue was refused in third-direct"},
        {"YYYYNN", "copy_available",
         "COPY was created in copy-only, copy-first, default-order, compute-held; the third "
         "queue was refused in third-direct, third-compute"},
        {"NYNNYY", "H4_memory_or_other",
         "COPY was created in copy-first and refused in copy-only, default-order, compute-held, "
         "which neither H2 nor H3 predicts"},
        {"YNNNNN", "H4_memory_or_other",
         "COPY was created in copy-only and refused in copy-first, default-order, compute-held, "
         "which neither H2 nor H3 predicts"},
        {"YYYNNN", "H4_memory_or_other",
         "COPY was created in copy-only, copy-first, default-order and refused in compute-held, "
         "which neither H2 nor H3 predicts"},
        {"NNNYYY", "H4_memory_or_other",
         "COPY was created in compute-held and refused in copy-only, copy-first, default-order, "
         "which neither H2 nor H3 predicts"},
        {"YNYNYN", "H4_memory_or_other",
         "COPY was created in copy-only, default-order and refused in copy-first, compute-held, "
         "which neither H2 nor H3 predicts"},
        {"NNNNNN", "inconclusive",
         "COPY was refused in all four sequences as H1 predicts, but the third queue was refused "
         "in third-direct, third-compute, which H1 does not predict"},
        {"NNNNYN", "inconclusive",
         "COPY was refused in all four sequences as H1 predicts, but the third queue was refused "
         "in third-compute, which H1 does not predict"},
        {"YYNNYY", "inconclusive",
         "the COPY results are the ones H2 predicts, but the third queue was created in "
         "third-direct, third-compute, which H2 does not predict"},
        {"YYNNNY", "inconclusive",
         "the COPY results are the ones H2 predicts, but the third queue was created in "
         "third-compute, which H2 does not predict"},
        {"YYNYNN", "inconclusive",
         "the COPY results are the ones H3 predicts, but the third queue was refused in "
         "third-direct, third-compute, which H3 does not predict"},
        {"YYNYNY", "inconclusive",
         "the COPY results are the ones H3 predicts, but the third queue was refused in "
         "third-direct, which H3 does not predict"},
        {"------", "inconclusive",
         "missing sequences: copy-only, copy-first, default-order, compute-held, third-direct, "
         "third-compute"},
        {"NNNN-Y", "inconclusive", "missing sequences: third-direct"},
        {"-YNYYY", "inconclusive", "missing sequences: copy-only"},
        {"YYYY--", "inconclusive", "missing sequences: third-direct, third-compute"},
    };
    for (const auto& c : cases) {
        CAPTURE(c.pattern);
        const auto verdict = classify_d3d12_queue_receipts(receipts(c.pattern));
        CHECK(std::string(d3d12_queue_classification_text(verdict.classification)) ==
              c.classification);
        CHECK(verdict.reason == c.reason);
    }
}

TEST_CASE("d3d12_queue_probe: every pattern has exactly the outcome the table gives it") {
    // All 64 complete patterns: the four named rows, and no other pattern
    // reaches H1, H2 or H3.
    int counts[6] = {};
    for (int bits = 0; bits < 64; ++bits) {
        std::string pattern;
        for (int i = 0; i < 6; ++i)
            pattern += (bits >> i) & 1 ? 'Y' : 'N';
        CAPTURE(pattern);
        const auto verdict = classify_d3d12_queue_receipts(receipts(pattern));
        CHECK_FALSE(verdict.reason.empty());
        CHECK(verdict.reason.find('\n') == std::string::npos);
        ++counts[static_cast<int>(verdict.classification)];
        using C = D3d12QueueClassification;
        const std::string copy = pattern.substr(0, 4);
        if (verdict.classification == C::h1_type)
            CHECK(pattern == "NNNNYY");
        if (verdict.classification == C::h2_count)
            CHECK(pattern == "YYNNNN");
        if (verdict.classification == C::h3_order)
            CHECK(pattern == "YYNYYY");
        if (verdict.classification == C::copy_available)
            CHECK(copy == "YYYY");
        if (verdict.classification == C::h4_memory_or_other)
            CHECK((copy != "NNNN" && copy != "YYYY" && copy != "YYNN" && copy != "YYNY"));
    }
    CHECK(counts[static_cast<int>(D3d12QueueClassification::h1_type)] == 1);
    CHECK(counts[static_cast<int>(D3d12QueueClassification::h2_count)] == 1);
    CHECK(counts[static_cast<int>(D3d12QueueClassification::h3_order)] == 1);
    CHECK(counts[static_cast<int>(D3d12QueueClassification::copy_available)] == 4);
    CHECK(counts[static_cast<int>(D3d12QueueClassification::h4_memory_or_other)] == 48);
    CHECK(counts[static_cast<int>(D3d12QueueClassification::inconclusive)] == 9);
}

TEST_CASE("d3d12_queue_probe: receipts that cannot be read together are inconclusive") {
    using C = D3d12QueueClassification;
    const auto inconclusive = [](const std::vector<D3d12QueueProbeResult>& all,
                                 const std::string& reason) {
        const auto verdict = classify_d3d12_queue_receipts(all);
        CHECK(verdict.classification == C::inconclusive);
        CHECK(verdict.reason == reason);
    };
    // The order of the receipts does not matter.
    auto all = receipts("NNNNYY");
    std::vector<D3d12QueueProbeResult> reversed(all.rbegin(), all.rend());
    CHECK(classify_d3d12_queue_receipts(reversed).classification == C::h1_type);

    SUBCASE("no receipt at all") {
        inconclusive({}, "missing sequences: copy-only, copy-first, default-order, compute-held, "
                         "third-direct, third-compute");
    }
    SUBCASE("a receipt for a name the table does not hold") {
        all.push_back(run_d3d12_queue_probe("xbox-series-s-declared", "copy-last"));
        inconclusive(all, "receipt for unknown sequence 'copy-last'");
    }
    SUBCASE("two receipts for one sequence") {
        all.push_back(receipt("compute-held", true));
        inconclusive(all, "two receipts for compute-held");
    }
    SUBCASE("different hosts") {
        of(all, "third-direct").host = "xbox-series-x-declared";
        inconclusive(all, "receipts declare different hosts: xbox-series-s-declared, "
                          "xbox-series-x-declared");
    }
    SUBCASE("different designations") {
        of(all, "copy-first").app_memory_limit_mb = 1024;
        inconclusive(all, "receipts record different app_memory_limit_mb: 5120, 1024");
    }
    SUBCASE("a probe error") {
        auto& r = of(all, "copy-first");
        r.steps.clear();
        r.error = "D3D12CreateDevice hr=0x887a0004";
        inconclusive(all, "copy-first: probe error: D3D12CreateDevice hr=0x887a0004");
    }
    SUBCASE("a device removed before the first step") {
        of(all, "default-order").before.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "default-order: device already removed before the first step "
                          "(0x887a0006)");
    }
    SUBCASE("steps that are not the sequence's") {
        of(all, "default-order").steps = d3d12_queue_sequence_steps("compute-held").value();
        inconclusive(all, "default-order: steps differ from the sequence table");
        all = receipts("NNNNYY");
        of(all, "copy-only").steps.clear();
        inconclusive(all, "copy-only: steps differ from the sequence table");
        all = receipts("NNNNYY");
        of(all, "third-compute").steps[2].queue_type = "copy";
        inconclusive(all, "third-compute: steps differ from the sequence table");
        all = receipts("NNNNYY");
        of(all, "default-order").steps[2].queue_step = 0;
        inconclusive(all, "default-order: steps differ from the sequence table");
    }
    SUBCASE("a refused queue that no hypothesis predicts") {
        auto& first = of(all, "compute-held").steps[0];
        first.created = false;
        first.create_hresult = kOutOfMemory;
        inconclusive(all, "compute-held: step 0 (create direct) was refused, which no hypothesis "
                          "predicts");
        all = receipts("YYYYYY");
        auto& late = of(all, "copy-first").steps[2];
        late.created = false;
        late.create_hresult = kOutOfMemory;
        inconclusive(all, "copy-first: step 2 (create compute) was refused, which no hypothesis "
                          "predicts");
    }
    SUBCASE("the removal reason alone does not change the reading") {
        // A create that succeeded on a device that reports a removal reason is
        // still a created queue; the reason is in the receipt for a person.
        all = receipts("YYYYYY");
        of(all, "copy-only").steps[0].after.device_removed_reason_hresult = kDeviceHung;
        CHECK(classify_d3d12_queue_receipts(all).classification == C::copy_available);
    }
}

TEST_CASE("d3d12_queue_probe: the state classification names") {
    using C = D3d12QueueStateClassification;
    CHECK(d3d12_queue_state_verdict_text({C::cause, "timestamps", "r"}) == "cause:timestamps");
    CHECK(d3d12_queue_state_verdict_text({C::any_state, "", "r"}) == "any_state");
    CHECK(d3d12_queue_state_verdict_text({C::combination, "", "r"}) == "combination");
    CHECK(d3d12_queue_state_verdict_text({C::not_in_listed_state, "", "r"}) ==
          "not_in_listed_state");
    CHECK(d3d12_queue_state_verdict_text({C::inconclusive, "", "r"}) == "inconclusive");
}

// tests/test_d3d12_queues.py reads this table too and requires the same
// answers from scripts/verify-d3d12-queues.py --campaign state.
TEST_CASE("d3d12_queue_probe: the state truth table, one row per outcome and per conflict") {
    struct StateCase {
        // state-executed state-timestamps state-pipeline state-commands state-buffers state-all
        const char* pattern;
        const char* classification;
        const char* reason;
    };
    const StateCase state_cases[] = {
        {"NYYYYN", "cause:executed",
         "COPY was refused after executed alone and after all states together, and created after "
         "each other state alone"},
        {"YNYYYN", "cause:timestamps",
         "COPY was refused after timestamps alone and after all states together, and created "
         "after each other state alone"},
        {"YYNYYN", "cause:pipeline",
         "COPY was refused after pipeline alone and after all states together, and created after "
         "each other state alone"},
        {"YYYNYN", "cause:commands",
         "COPY was refused after commands alone and after all states together, and created after "
         "each other state alone"},
        {"YYYYNN", "cause:buffers",
         "COPY was refused after buffers alone and after all states together, and created after "
         "each other state alone"},
        {"NNYYYN", "any_state",
         "COPY was refused after each of executed, timestamps alone and after all states "
         "together: each of them suffices"},
        {"YYNYNN", "any_state",
         "COPY was refused after each of pipeline, buffers alone and after all states together: "
         "each of them suffices"},
        {"NNNNNN", "any_state",
         "COPY was refused after each of executed, timestamps, pipeline, commands, buffers alone "
         "and after all states together: each of them suffices"},
        {"YYYYYN", "combination",
         "COPY was created after each state alone and refused after all states together: the "
         "combination is needed"},
        {"YYYYYY", "not_in_listed_state",
         "COPY was created after each state alone and after all states together: the cause is "
         "not in the listed state"},
        {"NYYYYY", "inconclusive",
         "COPY was refused after executed alone but created after all states together, which no "
         "prediction covers"},
        {"YNNYYY", "inconclusive",
         "COPY was refused after timestamps, pipeline alone but created after all states "
         "together, which no prediction covers"},
        {"NNNNNY", "inconclusive",
         "COPY was refused after executed, timestamps, pipeline, commands, buffers alone but "
         "created after all states together, which no prediction covers"},
        {"------", "inconclusive",
         "missing sequences: state-executed, state-timestamps, state-pipeline, state-commands, "
         "state-buffers, state-all"},
        {"YYYYY-", "inconclusive", "missing sequences: state-all"},
    };
    for (const auto& c : state_cases) {
        CAPTURE(c.pattern);
        const auto verdict = classify_d3d12_queue_state_receipts(state_receipts(c.pattern));
        CHECK(d3d12_queue_state_verdict_text(verdict) == c.classification);
        CHECK(verdict.reason == c.reason);
    }
}

TEST_CASE("d3d12_queue_probe: every state pattern has exactly the outcome the table gives it") {
    using C = D3d12QueueStateClassification;
    int counts[5] = {};
    for (int bits = 0; bits < 64; ++bits) {
        std::string pattern;
        for (int i = 0; i < 6; ++i)
            pattern += (bits >> i) & 1 ? 'Y' : 'N';
        CAPTURE(pattern);
        const auto verdict = classify_d3d12_queue_state_receipts(state_receipts(pattern));
        CHECK_FALSE(verdict.reason.empty());
        CHECK(verdict.reason.find('\n') == std::string::npos);
        ++counts[static_cast<int>(verdict.classification)];
        const std::string alone = pattern.substr(0, 5);
        const auto refused = static_cast<int>(std::count(alone.begin(), alone.end(), 'N'));
        const bool all_refused = pattern[5] == 'N';
        CHECK((verdict.classification == C::cause) == (all_refused && refused == 1));
        CHECK((verdict.classification == C::any_state) == (all_refused && refused >= 2));
        CHECK((verdict.classification == C::combination) == (all_refused && refused == 0));
        CHECK((verdict.classification == C::not_in_listed_state) == (pattern == "YYYYYY"));
        if (verdict.classification == C::cause)
            CHECK(verdict.state == kD3d12QueueStates[alone.find('N')]);
        else
            CHECK(verdict.state.empty());
    }
    CHECK(counts[static_cast<int>(C::cause)] == 5);
    CHECK(counts[static_cast<int>(C::any_state)] == 26);
    CHECK(counts[static_cast<int>(C::combination)] == 1);
    CHECK(counts[static_cast<int>(C::not_in_listed_state)] == 1);
    CHECK(counts[static_cast<int>(C::inconclusive)] == 31);
}

TEST_CASE("d3d12_queue_probe: state receipts that cannot be read together are inconclusive") {
    using C = D3d12QueueStateClassification;
    const auto inconclusive = [](const std::vector<D3d12QueueProbeResult>& all,
                                 const std::string& reason) {
        const auto verdict = classify_d3d12_queue_state_receipts(all);
        CHECK(verdict.classification == C::inconclusive);
        CHECK(verdict.reason == reason);
    };
    auto all = state_receipts("YNYYYN");
    std::vector<D3d12QueueProbeResult> reversed(all.rbegin(), all.rend());
    CHECK(d3d12_queue_state_verdict_text(classify_d3d12_queue_state_receipts(reversed)) ==
          "cause:timestamps");
    // Each campaign reads only its own table.
    CHECK(classify_d3d12_queue_receipts(all).reason ==
          "receipt for unknown sequence 'state-executed'");

    SUBCASE("a receipt of the queue campaign") {
        all.push_back(receipt("copy-only", true));
        inconclusive(all, "receipt for unknown sequence 'copy-only'");
    }
    SUBCASE("two receipts for one sequence") {
        all.push_back(receipt("state-pipeline", true));
        inconclusive(all, "two receipts for state-pipeline");
    }
    SUBCASE("different hosts and designations") {
        of(all, "state-all").host = "xbox-series-x-declared";
        inconclusive(all, "receipts declare different hosts: xbox-series-s-declared, "
                          "xbox-series-x-declared");
        all = state_receipts("YNYYYN");
        of(all, "state-buffers").app_memory_limit_mb = 1024;
        inconclusive(all, "receipts record different app_memory_limit_mb: 5120, 1024");
    }
    SUBCASE("a probe error and a device removed before the first step") {
        auto& r = of(all, "state-commands");
        r.steps.clear();
        r.error = "D3D12CreateDevice hr=0x887a0004";
        inconclusive(all, "state-commands: probe error: D3D12CreateDevice hr=0x887a0004");
        all = state_receipts("YNYYYN");
        of(all, "state-executed").before.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "state-executed: device already removed before the first step "
                          "(0x887a0006)");
    }
    SUBCASE("steps that are not the sequence's") {
        of(all, "state-all").steps = d3d12_queue_sequence_steps("state-buffers").value();
        inconclusive(all, "state-all: steps differ from the sequence table");
        all = state_receipts("YNYYYN");
        of(all, "state-executed").steps[0].state = "buffers";
        inconclusive(all, "state-executed: steps differ from the sequence table");
    }
    SUBCASE("a state that was not built") {
        auto& pipeline = of(all, "state-pipeline").steps[0];
        pipeline.created = false;
        pipeline.create_hresult = kOutOfMemory;
        pipeline.failed_call = "CreateComputePipelineState";
        inconclusive(all, "state-pipeline: state pipeline was not built "
                          "(CreateComputePipelineState hr=0x8007000e)");
        all = state_receipts("YYYYYY");
        auto& executed = of(all, "state-all").steps[0];
        executed.created = false;
        executed.create_hresult = 0x80004005;
        executed.failed_call = "fence wait";
        inconclusive(all, "state-all: state executed was not built (fence wait hr=0x80004005)");
    }
    SUBCASE("a device removed before the COPY create") {
        of(all, "state-executed").steps[0].after.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "state-executed: device removed while the state was built "
                          "(0x887a0006), before the COPY create");
        // Any state step that reports a removal, not only the last one.
        all = state_receipts("YYYYYY");
        of(all, "state-all").steps[1].after.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "state-all: device removed while the state was built (0x887a0006), "
                          "before the COPY create");
    }
}

TEST_CASE("d3d12_queue_probe: the init stages and the init sequence table") {
    const char* stages[] = {"device",        "queue",           "list",       "root",
                            "pipelines_mmv", "pipelines_other", "timestamps", "staging",
                            "backend",       "first_dispatch",  "selftest"};
    REQUIRE(kD3d12InitStageCount == 11);
    // init_gpu's stages end with staging; the rest follow it.
    CHECK(kD3d12InitGpuStageCount == 8);
    CHECK(std::string(kD3d12InitStages[kD3d12InitGpuStageCount - 1]) == "staging");
    REQUIRE(kD3d12QueueInitSequenceCount == kD3d12InitStageCount);
    for (std::size_t i = 0; i < kD3d12InitStageCount; ++i) {
        CAPTURE(stages[i]);
        CHECK(std::string(kD3d12InitStages[i]) == stages[i]);
        const auto stage = d3d12_init_stage(stages[i]);
        REQUIRE(stage);
        CHECK(static_cast<std::size_t>(*stage) == i);
        const std::string name = std::string("init-") + stages[i];
        CHECK(std::string(kD3d12QueueInitSequences[i].name) == name);
        const auto steps = d3d12_queue_sequence_steps(name);
        REQUIRE(steps);
        REQUIRE(steps->size() == 2);
        const auto& init = (*steps)[0];
        CHECK(init.kind == "init");
        CHECK(init.state == stages[i]);
        CHECK(init.queue_type.empty());
        CHECK(init.queue_step == 0);
        CHECK_FALSE(init.created);
        CHECK(init.stage_reached.empty());
        const auto& copy = (*steps)[1];
        CHECK(copy.kind == "create");
        CHECK(copy.queue_type == "copy");
        CHECK(copy.queue_step == 1);
    }
    for (const char* name : {"", "Device", "init-device", "staging ", "selftests", "executed"}) {
        CAPTURE(name);
        CHECK_FALSE(d3d12_init_stage(name));
    }
    // The three campaigns' names do not overlap.
    for (const auto& init : kD3d12QueueInitSequences) {
        for (const auto& queue : kD3d12QueueSequences)
            CHECK(std::string(queue.name) != init.name);
        for (const auto& state : kD3d12QueueStateSequences)
            CHECK(std::string(state.name) != init.name);
    }
}

TEST_CASE("d3d12_queue_probe: the init classification names") {
    using C = D3d12QueueInitClassification;
    CHECK(d3d12_queue_init_verdict_text({C::first_refusal_after, "root", "r"}) ==
          "first_refusal_after:root");
    CHECK(d3d12_queue_init_verdict_text({C::never_refused, "", "r"}) == "never_refused");
    CHECK(d3d12_queue_init_verdict_text({C::non_monotonic, "", "r"}) == "non_monotonic");
    CHECK(d3d12_queue_init_verdict_text({C::inconclusive, "", "r"}) == "inconclusive");
}

// tests/test_d3d12_queues.py reads this table too and requires the same
// answers from scripts/verify-d3d12-queues.py --campaign init.
TEST_CASE("d3d12_queue_probe: the init truth table, one row per outcome and per conflict") {
    struct InitCase {
        // device queue list root pipelines_mmv pipelines_other timestamps staging backend
        // first_dispatch selftest
        const char* pattern;
        const char* classification;
        const char* reason;
    };
    const InitCase init_cases[] = {
        {"NNNNNNNNNNN", "first_refusal_after:device",
         "COPY was refused after every stage, from device on"},
        {"YNNNNNNNNNN", "first_refusal_after:queue",
         "COPY was created after each stage through device and refused from queue on"},
        {"YYYYNNNNNNN", "first_refusal_after:pipelines_mmv",
         "COPY was created after each stage through root and refused from pipelines_mmv on"},
        {"YYYYYYYYNNN", "first_refusal_after:backend",
         "COPY was created after each stage through staging and refused from backend on"},
        {"YYYYYYYYYNN", "first_refusal_after:first_dispatch",
         "COPY was created after each stage through backend and refused from first_dispatch on"},
        {"YYYYYYYYYYN", "first_refusal_after:selftest",
         "COPY was created after each stage through first_dispatch and refused from selftest on"},
        {"YYYYYYYYYYY", "never_refused",
         "COPY was created after every stage through selftest: the refusal needs something the "
         "init and the selftest do not do"},
        {"YYYNYYYYYYY", "non_monotonic",
         "COPY was refused after root and created after pipelines_mmv, pipelines_other, "
         "timestamps, staging, backend, first_dispatch, selftest, a later stage: the refusal does "
         "not persist"},
        {"YYYYYYYNNYN", "non_monotonic",
         "COPY was refused after staging, backend, selftest and created after first_dispatch, a "
         "later stage: the refusal does not persist"},
        {"NYNYNYNYNYN", "non_monotonic",
         "COPY was refused after device, list, pipelines_mmv, timestamps, backend, selftest and "
         "created after queue, root, pipelines_other, staging, first_dispatch, a later stage: the "
         "refusal does not persist"},
        {"-----------", "inconclusive",
         "missing sequences: init-device, init-queue, init-list, init-root, init-pipelines_mmv, "
         "init-pipelines_other, init-timestamps, init-staging, init-backend, init-first_dispatch, "
         "init-selftest"},
        {"YYYYYYYYYY-", "inconclusive", "missing sequences: init-selftest"},
    };
    for (const auto& c : init_cases) {
        CAPTURE(c.pattern);
        const auto verdict = classify_d3d12_queue_init_receipts(init_receipts(c.pattern));
        CHECK(d3d12_queue_init_verdict_text(verdict) == c.classification);
        CHECK(verdict.reason == c.reason);
    }
}

TEST_CASE("d3d12_queue_probe: every init pattern has exactly the outcome the table gives it") {
    using C = D3d12QueueInitClassification;
    int counts[4] = {};
    for (int bits = 0; bits < 2048; ++bits) {
        std::string pattern;
        for (int i = 0; i < 11; ++i)
            pattern += (bits >> i) & 1 ? 'Y' : 'N';
        CAPTURE(pattern);
        const auto verdict = classify_d3d12_queue_init_receipts(init_receipts(pattern));
        CHECK_FALSE(verdict.reason.empty());
        CHECK(verdict.reason.find('\n') == std::string::npos);
        ++counts[static_cast<int>(verdict.classification)];
        const std::size_t first_n = pattern.find('N');
        const bool monotonic =
            first_n == std::string::npos || pattern.find('Y', first_n) == std::string::npos;
        CHECK((verdict.classification == C::never_refused) == (first_n == std::string::npos));
        CHECK((verdict.classification == C::first_refusal_after) ==
              (monotonic && first_n != std::string::npos));
        CHECK((verdict.classification == C::non_monotonic) == !monotonic);
        if (verdict.classification == C::first_refusal_after)
            CHECK(verdict.stage == kD3d12InitStages[first_n]);
        else
            CHECK(verdict.stage.empty());
    }
    CHECK(counts[static_cast<int>(C::first_refusal_after)] == 11);
    CHECK(counts[static_cast<int>(C::never_refused)] == 1);
    CHECK(counts[static_cast<int>(C::non_monotonic)] == 2036);
    CHECK(counts[static_cast<int>(C::inconclusive)] == 0);
}

TEST_CASE("d3d12_queue_probe: init receipts that cannot be read together are inconclusive") {
    using C = D3d12QueueInitClassification;
    const auto inconclusive = [](const std::vector<D3d12QueueProbeResult>& all,
                                 const std::string& reason) {
        const auto verdict = classify_d3d12_queue_init_receipts(all);
        CHECK(verdict.classification == C::inconclusive);
        CHECK(verdict.reason == reason);
    };
    auto all = init_receipts("YYYYNNNNNNN");
    std::vector<D3d12QueueProbeResult> reversed(all.rbegin(), all.rend());
    CHECK(d3d12_queue_init_verdict_text(classify_d3d12_queue_init_receipts(reversed)) ==
          "first_refusal_after:pipelines_mmv");
    // Each campaign reads only its own table.
    CHECK(classify_d3d12_queue_state_receipts(all).reason ==
          "receipt for unknown sequence 'init-device'");
    CHECK(classify_d3d12_queue_receipts(all).reason ==
          "receipt for unknown sequence 'init-device'");

    SUBCASE("a receipt of another campaign") {
        all.push_back(receipt("state-all", true));
        inconclusive(all, "receipt for unknown sequence 'state-all'");
    }
    SUBCASE("two receipts for one sequence") {
        all.push_back(receipt("init-root", false));
        inconclusive(all, "two receipts for init-root");
    }
    SUBCASE("different hosts and designations") {
        of(all, "init-selftest").host = "xbox-series-x-declared";
        inconclusive(all, "receipts declare different hosts: xbox-series-s-declared, "
                          "xbox-series-x-declared");
        all = init_receipts("YYYYNNNNNNN");
        of(all, "init-queue").app_memory_limit_mb = 1024;
        inconclusive(all, "receipts record different app_memory_limit_mb: 5120, 1024");
    }
    SUBCASE("a probe error and steps that are not the sequence's") {
        auto& r = of(all, "init-list");
        r.steps.clear();
        r.error = "d3d12 backend init: D3D12CreateDevice hr=0x887a0004";
        inconclusive(all, "init-list: probe error: d3d12 backend init: D3D12CreateDevice "
                          "hr=0x887a0004");
        all = init_receipts("YYYYNNNNNNN");
        of(all, "init-root").steps = d3d12_queue_sequence_steps("init-list").value();
        inconclusive(all, "init-root: steps differ from the sequence table");
    }
    SUBCASE("an init that did not reach its stage") {
        auto& init = of(all, "init-pipelines_mmv").steps[0];
        init.created = false;
        init.create_hresult = kOutOfMemory;
        init.failed_call = "CreateComputePipelineState";
        init.stage_reached = "root";
        inconclusive(all, "init-pipelines_mmv: init stopped after root, before pipelines_mmv "
                          "(CreateComputePipelineState hr=0x8007000e)");
        all = init_receipts("YYYYYYYYYYY");
        auto& first = of(all, "init-device").steps[0];
        first.created = false;
        first.create_hresult = 0x80004005;
        first.failed_call = "adapter is not cache-coherent UMA";
        first.stage_reached = "";
        inconclusive(all, "init-device: init stopped after no stage, before device (adapter is "
                          "not cache-coherent UMA hr=0x80004005)");
    }
    SUBCASE("a device removed by the init, before the COPY create") {
        of(all, "init-selftest").steps[0].after.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "init-selftest: device removed by the init (0x887a0006), before the "
                          "COPY create");
        // A removal recorded before the first step is read as for the other campaigns.
        all = init_receipts("YYYYNNNNNNN");
        of(all, "init-device").before.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "init-device: device already removed before the first step "
                          "(0x887a0006)");
    }
}

TEST_CASE("d3d12_queue_probe: the capture sequence table") {
    struct Step {
        const char* kind;
        const char* queue_type;
        int queue_step;
        const char* state;
    };
    struct Row {
        const char* name;
        std::vector<Step> steps;
    };
    // The init step is step 0, so a release names the COMPUTE create by its
    // index counted from the init step: -1 after one create, -2 after two.
    const Row rows[] = {
        {"capture-backend",
         {{"init", "", 0, "backend"},
          {"create", "compute", 1, ""},
          {"release", "compute", 1, ""},
          {"create", "copy", 3, ""}}},
        {"capture-selftest",
         {{"init", "", 0, "selftest"},
          {"create", "compute", 1, ""},
          {"release", "compute", 1, ""},
          {"create", "copy", 3, ""}}},
        {"capture-selftest-direct",
         {{"init", "", 0, "selftest"},
          {"create", "direct", 1, ""},
          {"create", "compute", 2, ""},
          {"release", "compute", 2, ""},
          {"create", "copy", 4, ""}}},
    };
    REQUIRE(kD3d12QueueCaptureSequenceCount == 3);
    for (std::size_t i = 0; i < kD3d12QueueCaptureSequenceCount; ++i) {
        CAPTURE(rows[i].name);
        CHECK(std::string(kD3d12QueueCaptureSequences[i].name) == rows[i].name);
        const auto steps = d3d12_queue_sequence_steps(rows[i].name);
        REQUIRE(steps);
        REQUIRE(steps->size() == rows[i].steps.size());
        for (std::size_t s = 0; s < steps->size(); ++s) {
            CAPTURE(s);
            const auto& step = (*steps)[s];
            CHECK(step.kind == rows[i].steps[s].kind);
            CHECK(step.queue_type == rows[i].steps[s].queue_type);
            CHECK(step.queue_step == rows[i].steps[s].queue_step);
            CHECK(step.state == rows[i].steps[s].state);
            CHECK_FALSE(step.created);
            CHECK_FALSE(step.released);
            CHECK(step.stage_reached.empty());
        }
        // Each release frees the COMPUTE queue its sequence created.
        const auto& release = (*steps)[steps->size() - 2];
        CHECK((*steps)[static_cast<std::size_t>(release.queue_step)].kind == "create");
        CHECK((*steps)[static_cast<std::size_t>(release.queue_step)].queue_type == "compute");
    }
    // The four campaigns' names do not overlap.
    for (const auto& capture : kD3d12QueueCaptureSequences) {
        for (const auto& queue : kD3d12QueueSequences)
            CHECK(std::string(queue.name) != capture.name);
        for (const auto& state : kD3d12QueueStateSequences)
            CHECK(std::string(state.name) != capture.name);
        for (const auto& init : kD3d12QueueInitSequences)
            CHECK(std::string(init.name) != capture.name);
        // The flag holds the declaration and the name in 64 bytes.
        std::istringstream flag("xbox-series-s\r\n" + std::string(capture.name) + "\r\n");
        CHECK(read_d3d12_queue_flag(flag).sequence == capture.name);
    }
}

TEST_CASE("d3d12_queue_probe: the capture classification names") {
    using C = D3d12QueueCaptureClassification;
    CHECK(d3d12_queue_capture_verdict_text({C::reproduced, {"capture-backend"}, "r"}) ==
          "reproduced:capture-backend");
    CHECK(d3d12_queue_capture_verdict_text(
              {C::reproduced, {"capture-backend", "capture-selftest-direct"}, "r"}) ==
          "reproduced:capture-backend,capture-selftest-direct");
    CHECK(d3d12_queue_capture_verdict_text({C::not_reproducible, {}, "r"}) == "not_reproducible");
    CHECK(d3d12_queue_capture_verdict_text({C::inconclusive, {}, "r"}) == "inconclusive");
}

// tests/test_d3d12_queues.py reads this table too and requires the same
// answers from scripts/verify-d3d12-queues.py --campaign capture.
TEST_CASE("d3d12_queue_probe: the capture truth table, one row per outcome") {
    struct CaptureCase {
        // capture-backend capture-selftest capture-selftest-direct
        const char* pattern;
        const char* classification;
        const char* reason;
    };
    const CaptureCase capture_cases[] = {
        {"YYY", "not_reproducible",
         "COPY was created after the COMPUTE queue was created and released in every sequence: "
         "the refusal does not reproduce on this build and firmware"},
        {"NYY", "reproduced:capture-backend",
         "COPY was refused after the COMPUTE queue was created and released in capture-backend "
         "and created in capture-selftest, capture-selftest-direct"},
        {"YNY", "reproduced:capture-selftest",
         "COPY was refused after the COMPUTE queue was created and released in capture-selftest "
         "and created in capture-backend, capture-selftest-direct"},
        {"YYN", "reproduced:capture-selftest-direct",
         "COPY was refused after the COMPUTE queue was created and released in "
         "capture-selftest-direct and created in capture-backend, capture-selftest"},
        {"NNY", "reproduced:capture-backend,capture-selftest",
         "COPY was refused after the COMPUTE queue was created and released in capture-backend, "
         "capture-selftest and created in capture-selftest-direct"},
        {"YNN", "reproduced:capture-selftest,capture-selftest-direct",
         "COPY was refused after the COMPUTE queue was created and released in capture-selftest, "
         "capture-selftest-direct and created in capture-backend"},
        {"NNN", "reproduced:capture-backend,capture-selftest,capture-selftest-direct",
         "COPY was refused after the COMPUTE queue was created and released in every sequence"},
        {"---", "inconclusive",
         "missing sequences: capture-backend, capture-selftest, capture-selftest-direct"},
        {"YY-", "inconclusive", "missing sequences: capture-selftest-direct"},
    };
    for (const auto& c : capture_cases) {
        CAPTURE(c.pattern);
        const auto verdict = classify_d3d12_queue_capture_receipts(capture_receipts(c.pattern));
        CHECK(d3d12_queue_capture_verdict_text(verdict) == c.classification);
        CHECK(verdict.reason == c.reason);
    }
}

TEST_CASE("d3d12_queue_probe: every capture pattern has exactly the outcome the table gives it") {
    using C = D3d12QueueCaptureClassification;
    int counts[3] = {};
    for (int bits = 0; bits < 8; ++bits) {
        std::string pattern;
        std::vector<std::string> refused;
        for (std::size_t i = 0; i < kD3d12QueueCaptureSequenceCount; ++i) {
            const bool created = (bits >> i) & 1;
            pattern += created ? 'Y' : 'N';
            if (!created)
                refused.push_back(kD3d12QueueCaptureSequences[i].name);
        }
        CAPTURE(pattern);
        const auto verdict = classify_d3d12_queue_capture_receipts(capture_receipts(pattern));
        CHECK_FALSE(verdict.reason.empty());
        CHECK(verdict.reason.find('\n') == std::string::npos);
        ++counts[static_cast<int>(verdict.classification)];
        CHECK((verdict.classification == C::not_reproducible) == refused.empty());
        CHECK((verdict.classification == C::reproduced) == !refused.empty());
        CHECK(verdict.sequences == refused);
    }
    CHECK(counts[static_cast<int>(C::reproduced)] == 7);
    CHECK(counts[static_cast<int>(C::not_reproducible)] == 1);
    CHECK(counts[static_cast<int>(C::inconclusive)] == 0);
}

TEST_CASE("d3d12_queue_probe: capture receipts that cannot be read together are inconclusive") {
    using C = D3d12QueueCaptureClassification;
    const auto inconclusive = [](const std::vector<D3d12QueueProbeResult>& all,
                                 const std::string& reason) {
        const auto verdict = classify_d3d12_queue_capture_receipts(all);
        CHECK(verdict.classification == C::inconclusive);
        CHECK(verdict.sequences.empty());
        CHECK(verdict.reason == reason);
    };
    auto all = capture_receipts("YNY");
    std::vector<D3d12QueueProbeResult> reversed(all.rbegin(), all.rend());
    CHECK(d3d12_queue_capture_verdict_text(classify_d3d12_queue_capture_receipts(reversed)) ==
          "reproduced:capture-selftest");
    // Each campaign reads only its own table.
    CHECK(classify_d3d12_queue_init_receipts(all).reason ==
          "receipt for unknown sequence 'capture-backend'");
    CHECK(classify_d3d12_queue_state_receipts(all).reason ==
          "receipt for unknown sequence 'capture-backend'");
    CHECK(classify_d3d12_queue_receipts(all).reason ==
          "receipt for unknown sequence 'capture-backend'");

    SUBCASE("a receipt of another campaign") {
        all.push_back(receipt("init-selftest", true));
        inconclusive(all, "receipt for unknown sequence 'init-selftest'");
    }
    SUBCASE("two receipts for one sequence") {
        all.push_back(receipt("capture-backend", false));
        inconclusive(all, "two receipts for capture-backend");
    }
    SUBCASE("different hosts and designations") {
        of(all, "capture-selftest").host = "xbox-series-x-declared";
        inconclusive(all, "receipts declare different hosts: xbox-series-s-declared, "
                          "xbox-series-x-declared");
        all = capture_receipts("YNY");
        of(all, "capture-selftest-direct").app_memory_limit_mb = 1024;
        inconclusive(all, "receipts record different app_memory_limit_mb: 5120, 1024");
    }
    SUBCASE("a probe error and steps that are not the sequence's") {
        auto& r = of(all, "capture-backend");
        r.steps.clear();
        r.error = "d3d12 backend init: D3D12CreateDevice hr=0x887a0004";
        inconclusive(all, "capture-backend: probe error: d3d12 backend init: D3D12CreateDevice "
                          "hr=0x887a0004");
        all = capture_receipts("YNY");
        of(all, "capture-selftest").steps =
            d3d12_queue_sequence_steps("capture-selftest-direct").value();
        inconclusive(all, "capture-selftest: steps differ from the sequence table");
        // The init campaign's selftest row is not the capture's.
        all = capture_receipts("YNY");
        of(all, "capture-selftest").steps = d3d12_queue_sequence_steps("init-selftest").value();
        inconclusive(all, "capture-selftest: steps differ from the sequence table");
    }
    SUBCASE("an init that did not reach its stage") {
        auto& init = of(all, "capture-selftest").steps[0];
        init.created = false;
        init.create_hresult = 0x80004005;
        init.failed_call = "q4_0: graph_compute failed";
        init.stage_reached = "first_dispatch";
        inconclusive(all, "capture-selftest: init stopped after first_dispatch, before selftest "
                          "(q4_0: graph_compute failed hr=0x80004005)");
    }
    SUBCASE("a COMPUTE or DIRECT create that was refused") {
        auto& compute = of(all, "capture-backend").steps[1];
        compute.created = false;
        compute.create_hresult = kOutOfMemory;
        inconclusive(all, "capture-backend: step 1 (create compute) was refused, before the COPY "
                          "create");
        all = capture_receipts("YNY");
        auto& direct = of(all, "capture-selftest-direct").steps[1];
        direct.created = false;
        direct.create_hresult = kOutOfMemory;
        inconclusive(all, "capture-selftest-direct: step 1 (create direct) was refused, before "
                          "the COPY create");
    }
    SUBCASE("a COMPUTE queue that was not released") {
        of(all, "capture-selftest-direct").steps[3].released = false;
        inconclusive(all, "capture-selftest-direct: step 3 (release compute) found no queue to "
                          "release, before the COPY create");
    }
    SUBCASE("a device removed before the COPY create") {
        of(all, "capture-selftest").steps[0].after.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "capture-selftest: device removed after step 0 (init selftest, "
                          "0x887a0006), before the COPY create");
        all = capture_receipts("YNY");
        of(all, "capture-selftest-direct").steps[3].after.device_removed_reason_hresult =
            kDeviceHung;
        inconclusive(all, "capture-selftest-direct: device removed after step 3 (release "
                          "compute, 0x887a0006), before the COPY create");
        // A removal recorded before the first step is read as for the other campaigns.
        all = capture_receipts("YNY");
        of(all, "capture-backend").before.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "capture-backend: device already removed before the first step "
                          "(0x887a0006)");
    }
}

TEST_CASE("d3d12_queue_probe: the isolate sequence table") {
    struct Step {
        const char* kind;
        const char* queue_type;
        int queue_step;
        const char* state;
    };
    struct Row {
        const char* name;
        std::vector<Step> steps;
    };
    // All after the whole selftest, on the backend's device; the init step is
    // step 0, so a release names the create it frees by that count.
    const Step init = {"init", "", 0, "selftest"};
    const Row rows[] = {
        {"isolate-compute-release",
         {init,
          {"create", "compute", 1, ""},
          {"release", "compute", 1, ""},
          {"create", "copy", 3, ""}}},
        {"isolate-compute-held", {init, {"create", "compute", 1, ""}, {"create", "copy", 2, ""}}},
        {"isolate-direct-compute-release",
         {init,
          {"create", "direct", 1, ""},
          {"create", "compute", 2, ""},
          {"release", "compute", 2, ""},
          {"create", "copy", 4, ""}}},
        {"isolate-direct-compute-held",
         {init,
          {"create", "direct", 1, ""},
          {"create", "compute", 2, ""},
          {"create", "copy", 3, ""}}},
        {"isolate-direct", {init, {"create", "direct", 1, ""}, {"create", "copy", 2, ""}}},
        {"isolate-direct-release",
         {init,
          {"create", "direct", 1, ""},
          {"release", "direct", 1, ""},
          {"create", "copy", 3, ""}}},
    };
    REQUIRE(kD3d12QueueIsolateSequenceCount == 6);
    CHECK(kD3d12QueueIsolateRepeats == 3);
    for (std::size_t i = 0; i < kD3d12QueueIsolateSequenceCount; ++i) {
        CAPTURE(rows[i].name);
        CHECK(std::string(kD3d12QueueIsolateSequences[i].name) == rows[i].name);
        const auto steps = d3d12_queue_sequence_steps(rows[i].name);
        REQUIRE(steps);
        REQUIRE(steps->size() == rows[i].steps.size());
        for (std::size_t s = 0; s < steps->size(); ++s) {
            CAPTURE(s);
            const auto& step = (*steps)[s];
            CHECK(step.kind == rows[i].steps[s].kind);
            CHECK(step.queue_type == rows[i].steps[s].queue_type);
            CHECK(step.queue_step == rows[i].steps[s].queue_step);
            CHECK(step.state == rows[i].steps[s].state);
        }
    }
    // isolate-direct-compute-release is the fourth run's capture-selftest-direct, and
    // isolate-compute-release its capture-selftest, step for step.
    const auto same = [](const char* a, const char* b) {
        const auto x = d3d12_queue_sequence_steps(a).value();
        const auto y = d3d12_queue_sequence_steps(b).value();
        REQUIRE(x.size() == y.size());
        for (std::size_t s = 0; s < x.size(); ++s) {
            CHECK(x[s].kind == y[s].kind);
            CHECK(x[s].queue_type == y[s].queue_type);
            CHECK(x[s].queue_step == y[s].queue_step);
            CHECK(x[s].state == y[s].state);
        }
    };
    same("isolate-direct-compute-release", "capture-selftest-direct");
    same("isolate-compute-release", "capture-selftest");
    // The five campaigns' names do not overlap, and each fits the flag.
    for (const auto& isolate : kD3d12QueueIsolateSequences) {
        for (const auto& queue : kD3d12QueueSequences)
            CHECK(std::string(queue.name) != isolate.name);
        for (const auto& state : kD3d12QueueStateSequences)
            CHECK(std::string(state.name) != isolate.name);
        for (const auto& init_row : kD3d12QueueInitSequences)
            CHECK(std::string(init_row.name) != isolate.name);
        for (const auto& capture : kD3d12QueueCaptureSequences)
            CHECK(std::string(capture.name) != isolate.name);
        std::istringstream flag("xbox-series-s\r\n" + std::string(isolate.name) + "\r\n");
        CHECK(read_d3d12_queue_flag(flag).sequence == isolate.name);
    }
}

TEST_CASE("d3d12_queue_probe: the isolate classification names") {
    using C = D3d12QueueIsolateClassification;
    CHECK(std::string(d3d12_queue_isolate_classification_text(C::no_hang)) == "no_hang");
    CHECK(std::string(d3d12_queue_isolate_classification_text(C::compute_release)) ==
          "compute_release");
    CHECK(std::string(d3d12_queue_isolate_classification_text(C::compute_queue)) ==
          "compute_queue");
    CHECK(std::string(d3d12_queue_isolate_classification_text(C::any_queue)) == "any_queue");
    CHECK(std::string(d3d12_queue_isolate_classification_text(C::unclassified)) == "unclassified");
    CHECK(std::string(d3d12_queue_isolate_classification_text(C::inconclusive)) == "inconclusive");
}

// tests/test_d3d12_queues.py reads this table too and requires the same
// answers from scripts/verify-d3d12-queues.py --campaign isolate.
TEST_CASE("d3d12_queue_probe: the isolate truth table, one row per outcome") {
    struct IsolateCase {
        // Launches that removed the device, of 3, per sequence in table order:
        // compute-release, compute-held, direct-compute-release,
        // direct-compute-held, direct, direct-release.
        const char* pattern;
        const char* classification;
        const char* reason;
    };
    const IsolateCase isolate_cases[] = {
        {"000000", "no_hang",
         "no launch of 18 removed the device, so the fourth run's hang did not reappear; "
         "isolate-compute-release 0/3; isolate-compute-held 0/3; isolate-direct-compute-release "
         "0/3; isolate-direct-compute-held 0/3; isolate-direct 0/3; isolate-direct-release 0/3"},
        {"100000", "compute_release",
         "only sequences that release a COMPUTE queue hung, each removal right after that "
         "release; isolate-compute-release 1/3 removed after step 2 (release compute, "
         "0x887a0006); isolate-compute-held 0/3; isolate-direct-compute-release 0/3; "
         "isolate-direct-compute-held 0/3; isolate-direct 0/3; isolate-direct-release 0/3"},
        {"203000", "compute_release",
         "only sequences that release a COMPUTE queue hung, each removal right after that "
         "release; isolate-compute-release 2/3 removed after step 2 (release compute, "
         "0x887a0006) x2; isolate-compute-held 0/3; isolate-direct-compute-release 3/3 removed "
         "after step 3 (release compute, 0x887a0006) x3; isolate-direct-compute-held 0/3; "
         "isolate-direct 0/3; isolate-direct-release 0/3"},
        {"110000", "compute_queue",
         "a sequence that keeps its COMPUTE queue hung, and no DIRECT-only sequence did; "
         "isolate-compute-release 1/3 removed after step 2 (release compute, 0x887a0006); "
         "isolate-compute-held 1/3 removed after step 1 (create compute, 0x887a0006); "
         "isolate-direct-compute-release 0/3; isolate-direct-compute-held 0/3; isolate-direct "
         "0/3; isolate-direct-release 0/3"},
        {"000100", "compute_queue",
         "a sequence that keeps its COMPUTE queue hung, and no DIRECT-only sequence did; "
         "isolate-compute-release 0/3; isolate-compute-held 0/3; isolate-direct-compute-release "
         "0/3; isolate-direct-compute-held 1/3 removed after step 2 (create compute, "
         "0x887a0006); isolate-direct 0/3; isolate-direct-release 0/3"},
        {"100010", "any_queue",
         "a DIRECT-only sequence hung as well as a COMPUTE sequence, so the hang does not need a "
         "COMPUTE queue; isolate-compute-release 1/3 removed after step 2 (release compute, "
         "0x887a0006); isolate-compute-held 0/3; isolate-direct-compute-release 0/3; "
         "isolate-direct-compute-held 0/3; isolate-direct 1/3 removed after step 1 (create "
         "direct, 0x887a0006); isolate-direct-release 0/3"},
        {"000001", "unclassified",
         "hang pattern NNNNNY matches no reading: only DIRECT-only sequences hung, and no "
         "sequence with a COMPUTE queue did; isolate-compute-release 0/3; isolate-compute-held "
         "0/3; isolate-direct-compute-release 0/3; isolate-direct-compute-held 0/3; "
         "isolate-direct 0/3; isolate-direct-release 1/3 removed after step 2 (release direct, "
         "0x887a0006)"},
        {"------", "inconclusive",
         "receipt counts differ from 3 per sequence: isolate-compute-release 0, "
         "isolate-compute-held 0, isolate-direct-compute-release 0, isolate-direct-compute-held "
         "0, isolate-direct 0, isolate-direct-release 0"},
        {"10000-", "inconclusive",
         "receipt counts differ from 3 per sequence: isolate-direct-release 0"},
    };
    for (const auto& c : isolate_cases) {
        CAPTURE(c.pattern);
        const auto verdict = classify_d3d12_queue_isolate_receipts(isolate_receipts(c.pattern));
        CHECK(d3d12_queue_isolate_classification_text(verdict.classification) ==
              std::string(c.classification));
        CHECK(verdict.reason == c.reason);
    }
}

TEST_CASE("d3d12_queue_probe: every isolate pattern has exactly the outcome the table gives it") {
    using C = D3d12QueueIsolateClassification;
    // Per sequence: any of its launches removed the device. A release
    // sequences, B compute-held sequences, C DIRECT-only sequences.
    const auto expected = [](const std::string& p) {
        const bool a = p[0] == 'Y' || p[2] == 'Y', b = p[1] == 'Y' || p[3] == 'Y',
                   c = p[4] == 'Y' || p[5] == 'Y';
        if (!a && !b && !c)
            return C::no_hang;
        if (c)
            return a || b ? C::any_queue : C::unclassified;
        return b ? C::compute_queue : C::compute_release;
    };
    int counts[6] = {};
    for (int bits = 0; bits < 64; ++bits) {
        std::string pattern, hangs;
        for (std::size_t i = 0; i < kD3d12QueueIsolateSequenceCount; ++i) {
            pattern += ((bits >> i) & 1) ? 'Y' : 'N';
            hangs += ((bits >> i) & 1) ? '1' : '0';
        }
        CAPTURE(pattern);
        const auto verdict = classify_d3d12_queue_isolate_receipts(isolate_receipts(hangs));
        CHECK(verdict.classification == expected(pattern));
        CHECK(verdict.pattern == pattern);
        REQUIRE(verdict.hangs.size() == kD3d12QueueIsolateSequenceCount);
        for (std::size_t i = 0; i < kD3d12QueueIsolateSequenceCount; ++i)
            CHECK(verdict.hangs[i] == (pattern[i] == 'Y' ? 1 : 0));
        CHECK(verdict.observations.size() ==
              kD3d12QueueIsolateSequenceCount * kD3d12QueueIsolateRepeats);
        CHECK_FALSE(verdict.reason.empty());
        CHECK(verdict.reason.find('\n') == std::string::npos);
        if (verdict.classification == C::unclassified)
            CHECK(verdict.reason.find("hang pattern " + pattern + " ") == 0);
        ++counts[static_cast<int>(verdict.classification)];

        // The release step condition: the same pattern with every removal first
        // seen after the COPY create instead.
        auto late = isolate_receipts(hangs);
        for (auto& r : late)
            for (std::size_t s = 1; s + 1 < r.steps.size(); ++s)
                r.steps[s].after.device_removed_reason_hresult = 0;
        const auto moved = classify_d3d12_queue_isolate_receipts(late);
        CHECK(moved.pattern == pattern);
        CHECK(moved.classification ==
              (expected(pattern) == C::compute_release ? C::unclassified : expected(pattern)));
    }
    CHECK(counts[static_cast<int>(C::no_hang)] == 1);
    CHECK(counts[static_cast<int>(C::compute_release)] == 3);
    CHECK(counts[static_cast<int>(C::compute_queue)] == 12);
    CHECK(counts[static_cast<int>(C::any_queue)] == 45);
    CHECK(counts[static_cast<int>(C::unclassified)] == 3);
    CHECK(counts[static_cast<int>(C::inconclusive)] == 0);
}

TEST_CASE("d3d12_queue_probe: the isolate observation is the first removal and the COPY create") {
    SUBCASE("a release-sequence hang first seen at another step is unclassified") {
        auto all = isolate_receipts("100000");
        auto& r = of(all, "isolate-compute-release");
        r.steps[2].after.device_removed_reason_hresult = 0;
        const auto verdict = classify_d3d12_queue_isolate_receipts(all);
        CHECK(verdict.classification == D3d12QueueIsolateClassification::unclassified);
        CHECK(verdict.reason ==
              "hang pattern YNNNNN matches no reading: only sequences that release a COMPUTE "
              "queue hung, but a removal first appeared at another step than the release; "
              "isolate-compute-release 1/3 removed after step 3 (create copy, 0x887a0006); "
              "isolate-compute-held 0/3; isolate-direct-compute-release 0/3; "
              "isolate-direct-compute-held 0/3; isolate-direct 0/3; isolate-direct-release 0/3");
    }
    SUBCASE("each launch's observation, in the order the receipts came") {
        const auto verdict = classify_d3d12_queue_isolate_receipts(isolate_receipts("100000"));
        REQUIRE(verdict.observations.size() == 18);
        const auto& first = verdict.observations[0];
        CHECK(first.sequence == "isolate-compute-release");
        CHECK(first.removed_after_step == 2);
        CHECK(first.removed_reason_hresult == kDeviceHung);
        CHECK(first.copy_create_hresult == kDeviceRemoved);
        const auto& second = verdict.observations[6]; // its second launch
        CHECK(second.sequence == "isolate-compute-release");
        CHECK(second.removed_after_step == -1);
        CHECK(second.removed_reason_hresult == 0);
        CHECK(second.copy_create_hresult == 0);
    }
    SUBCASE("a COPY refused with the device present is recorded, not a hang") {
        auto all = isolate_receipts("000000");
        auto& copy = of(all, "isolate-direct").steps[2];
        copy.created = false;
        copy.create_hresult = kOutOfMemory;
        const auto verdict = classify_d3d12_queue_isolate_receipts(all);
        CHECK(verdict.classification == D3d12QueueIsolateClassification::no_hang);
        CHECK(verdict.reason ==
              "no launch of 18 removed the device, so the fourth run's hang did not reappear; "
              "isolate-compute-release 0/3; isolate-compute-held 0/3; "
              "isolate-direct-compute-release 0/3; isolate-direct-compute-held 0/3; "
              "isolate-direct 0/3; isolate-direct-release 0/3; COPY refused with the device "
              "present: isolate-direct (0x8007000e)");
    }
    SUBCASE("a refused create followed by a removal is the removal") {
        auto all = isolate_receipts("000000");
        auto& r = of(all, "isolate-compute-held");
        r.steps[1].created = false;
        r.steps[1].create_hresult = kOutOfMemory;
        for (std::size_t s = 1; s < r.steps.size(); ++s)
            r.steps[s].after.device_removed_reason_hresult = kDeviceHung;
        const auto verdict = classify_d3d12_queue_isolate_receipts(all);
        CHECK(verdict.classification == D3d12QueueIsolateClassification::compute_queue);
        CHECK(verdict.observations[1].removed_after_step == 1);
    }
    SUBCASE("the counts follow any order of the receipts") {
        auto all = isolate_receipts("203000");
        std::reverse(all.begin(), all.end());
        CHECK(classify_d3d12_queue_isolate_receipts(all).reason ==
              classify_d3d12_queue_isolate_receipts(isolate_receipts("203000")).reason);
    }
}

TEST_CASE("d3d12_queue_probe: isolate receipts that cannot be read together are inconclusive") {
    using C = D3d12QueueIsolateClassification;
    const auto inconclusive = [](const std::vector<D3d12QueueProbeResult>& all,
                                 const std::string& reason) {
        const auto verdict = classify_d3d12_queue_isolate_receipts(all);
        CHECK(verdict.classification == C::inconclusive);
        CHECK(verdict.pattern.empty());
        CHECK(verdict.hangs.empty());
        CHECK(verdict.observations.empty());
        CHECK(verdict.reason == reason);
    };
    auto all = isolate_receipts("100000");
    // Each campaign reads only its own table.
    CHECK(classify_d3d12_queue_capture_receipts(all).reason ==
          "receipt for unknown sequence 'isolate-compute-release'");
    CHECK(classify_d3d12_queue_init_receipts(all).reason ==
          "receipt for unknown sequence 'isolate-compute-release'");
    CHECK(classify_d3d12_queue_receipts(all).reason ==
          "receipt for unknown sequence 'isolate-compute-release'");

    SUBCASE("a receipt of another campaign") {
        all.push_back(receipt("capture-selftest-direct", true));
        inconclusive(all, "receipt for unknown sequence 'capture-selftest-direct'");
    }
    SUBCASE("a receipt too many or too few") {
        all.push_back(isolate_receipt("isolate-direct", false));
        inconclusive(all, "receipt counts differ from 3 per sequence: isolate-direct 4");
        all = isolate_receipts("100000");
        all.erase(all.begin() + 1); // the first isolate-compute-held
        inconclusive(all, "receipt counts differ from 3 per sequence: isolate-compute-held 2");
        // With another repeat count the same set is short.
        CHECK(classify_d3d12_queue_isolate_receipts(isolate_receipts("100000"), 4).reason ==
              "receipt counts differ from 4 per sequence: isolate-compute-release 3, "
              "isolate-compute-held 3, isolate-direct-compute-release 3, "
              "isolate-direct-compute-held 3, isolate-direct 3, isolate-direct-release 3");
    }
    SUBCASE("different hosts and designations") {
        of(all, "isolate-direct").host = "xbox-series-x-declared";
        inconclusive(all, "receipts declare different hosts: xbox-series-s-declared, "
                          "xbox-series-x-declared");
        all = isolate_receipts("100000");
        of(all, "isolate-direct-release").app_memory_limit_mb = 1024;
        inconclusive(all, "receipts record different app_memory_limit_mb: 5120, 1024");
    }
    SUBCASE("a probe error and steps that are not the sequence's") {
        auto& r = of(all, "isolate-compute-release");
        r.steps.clear();
        r.error = "d3d12 backend init: D3D12CreateDevice hr=0x887a0004";
        inconclusive(all, "isolate-compute-release: probe error: d3d12 backend init: "
                          "D3D12CreateDevice hr=0x887a0004");
        all = isolate_receipts("100000");
        of(all, "isolate-direct").steps =
            d3d12_queue_sequence_steps("isolate-direct-compute-held").value();
        inconclusive(all, "isolate-direct: steps differ from the sequence table");
    }
    SUBCASE("an init that did not reach its stage") {
        auto& init = of(all, "isolate-direct").steps[0];
        init.created = false;
        init.create_hresult = 0x80004005;
        init.failed_call = "q4_0: graph_compute failed";
        init.stage_reached = "first_dispatch";
        inconclusive(all, "isolate-direct: init stopped after first_dispatch, before selftest "
                          "(q4_0: graph_compute failed hr=0x80004005)");
    }
    SUBCASE("a device removed by the init or before it") {
        of(all, "isolate-direct").steps[0].after.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "isolate-direct: device removed after step 0 (init selftest, "
                          "0x887a0006), before the queue steps");
        all = isolate_receipts("100000");
        of(all, "isolate-direct").before.device_removed_reason_hresult = kDeviceHung;
        inconclusive(all, "isolate-direct: device already removed before the first step "
                          "(0x887a0006)");
    }
    SUBCASE("a DIRECT or COMPUTE create refused with the device present") {
        auto& compute = of(all, "isolate-compute-held").steps[1];
        compute.created = false;
        compute.create_hresult = kOutOfMemory;
        inconclusive(all, "isolate-compute-held: step 1 (create compute) was refused "
                          "(0x8007000e) with the device present");
        all = isolate_receipts("100000");
        auto& direct = of(all, "isolate-direct").steps[1];
        direct.created = false;
        direct.create_hresult = kOutOfMemory;
        inconclusive(all, "isolate-direct: step 1 (create direct) was refused (0x8007000e) with "
                          "the device present");
    }
    SUBCASE("a release that found no queue with the device present") {
        of(all, "isolate-direct-release").steps[2].released = false;
        inconclusive(all, "isolate-direct-release: step 2 (release direct) found no queue to "
                          "release, with the device present");
    }
}
