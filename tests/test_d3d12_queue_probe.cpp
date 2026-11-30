// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/d3d12_queue_probe.h"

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
    const std::size_t observed = observed_step(r.steps);
    bool removed = false;
    for (std::size_t i = 0; i < r.steps.size(); ++i) {
        auto& s = r.steps[i];
        if (s.kind == "create") {
            s.created = i != observed || observed_created;
            s.create_hresult = s.created ? 0 : kOutOfMemory;
            removed = removed || !s.created;
        } else {
            s.released = true;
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
    CHECK(kD3d12QueueProbeSchema == 1);
}

TEST_CASE("d3d12_queue_probe: an unknown sequence name is an error, never a default") {
    for (const char* name : {"", "copy", "COPY-ONLY", "copy-only ", "default", "third"}) {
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
                         bool created, bool released, json after) {
        return json{{"kind", kind},
                    {"queue_type", type},
                    {"queue_step", queue_step},
                    {"create_hresult", hr},
                    {"created", created},
                    {"released", released},
                    {"after", std::move(after)}};
    };
    const json expected = {
        {"schema_version", 1},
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
