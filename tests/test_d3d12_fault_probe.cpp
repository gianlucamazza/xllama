// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/d3d12_fault_probe.h"

#include <doctest/doctest.h>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>

using namespace xllama;

namespace {

// What a Series S run is expected to record.
D3d12FaultProbeResult passing() {
    D3d12FaultProbeResult r;
    r.host = "xbox-series-s-declared";
    r.app_memory_limit_mb = 5120;
    r.control_ok = true;
    r.control_rel_err = 2.5e-7;
    r.blocked_status = "failed";
    r.blocked_elapsed_ms = 5003;
    r.after_fault = {true, true, true, true, 2, 1, 2, 131072};
    r.after_teardown = r.after_fault;
    r.final_state = {true, false, false, false, 2, 2, 0, 0};
    r.retire_ms = 4;
    r.ws_before_fault_mb = 120;
    r.ws_after_fault_mb = 121;
    r.ws_after_teardown_mb = 121;
    r.ws_after_retirement_mb = 120;
    r.cpu_model = "lfm25-350m";
    r.cpu_success = true;
    r.cpu_tokens = 16;
    r.cpu_gpu_layers_requested = kD3d12FaultGpuLayersRequested;
    r.cpu_gpu_layers = 0;
    return r;
}

} // namespace

TEST_CASE("d3d12_fault_probe: the limits follow the submission protocol") {
    CHECK(kD3d12FaultPinnedBuffers == 2);
    CHECK(kD3d12FaultStallMinMs == 5000);
    CHECK(kD3d12FaultStallMinMs < kD3d12FaultStallMaxMs);
    CHECK(kD3d12FaultRetireLimitMs == 10000);
}

TEST_CASE("d3d12_fault_probe: the expected receipt passes") {
    std::string why = "stale";
    CHECK(d3d12_fault_probe_passes(passing(), &why));
    CHECK(why.empty());
    CHECK(d3d12_fault_probe_passes(passing()));
    auto r = passing();
    r.blocked_elapsed_ms = kD3d12FaultStallMinMs;
    r.retire_ms = kD3d12FaultRetireLimitMs;
    r.control_rel_err = kD3d12SelftestRelTol;
    r.cpu_tokens = 1;
    CHECK(d3d12_fault_probe_passes(r));
}

TEST_CASE("d3d12_fault_probe: each failed condition is named") {
    struct Case {
        const char* why;
        std::function<void(D3d12FaultProbeResult&)> break_it;
    };
    const Case cases[] = {
        {"probe error: CreateCommandQueue hr=0x8007000e",
         [](auto& r) { r.error = "CreateCommandQueue hr=0x8007000e"; }},
        {"control graph failed", [](auto& r) { r.control_ok = false; }},
        {"control result exceeds the selftest tolerance",
         [](auto& r) { r.control_rel_err = 2e-5; }},
        {"control result exceeds the selftest tolerance",
         [](auto& r) { r.control_rel_err = std::numeric_limits<double>::infinity(); }},
        {"control result exceeds the selftest tolerance",
         [](auto& r) { r.control_rel_err = std::numeric_limits<double>::quiet_NaN(); }},
        {"blocked graph did not fail: status success",
         [](auto& r) { r.blocked_status = "success"; }},
        {"blocked call returned after 4999 ms, before the 5000 ms wait limit",
         [](auto& r) { r.blocked_elapsed_ms = 4999; }},
        {"blocked call took 20000 ms, limit 20000 ms",
         [](auto& r) { r.blocked_elapsed_ms = 20000; }},
        {"backend not disabled after the fault", [](auto& r) { r.after_fault.disabled = false; }},
        {"submission not pending after the fault", [](auto& r) { r.after_fault.pending = false; }},
        {"queue did not accept the marker", [](auto& r) { r.after_fault.accepted = false; }},
        {"submission not marked unresolved", [](auto& r) { r.after_fault.unresolved = false; }},
        {"1 buffers pinned after the fault, expected 2",
         [](auto& r) { r.after_fault.pinned = r.after_teardown.pinned = 1; }},
        {"0 buffers pinned after the fault, expected 2",
         [](auto& r) { r.after_fault.pinned = r.after_teardown.pinned = 0; }},
        {"fence already at the marker after the fault: the queue was not held",
         [](auto& r) { r.after_fault.completed = r.after_fault.target; }},
        {"3 buffers pinned after the fault, expected 2",
         [](auto& r) { r.after_fault.pinned = r.after_teardown.pinned = 3; }},
        {"pinned buffers changed across GGML teardown: 2 then 1",
         [](auto& r) { r.after_teardown.pinned = 1; }},
        {"pinned buffers changed across GGML teardown: 2 then 3",
         [](auto& r) { r.after_teardown.pinned = 3; }},
        {"1 buffers still pinned after the release", [](auto& r) { r.final_state.pinned = 1; }},
        {"release took 10001 ms, limit 10000 ms", [](auto& r) { r.retire_ms = 10001; }},
        {"submission still pending after the release",
         [](auto& r) { r.final_state.pending = true; }},
        {"fence did not reach the stalled marker: the release is not its completion",
         [](auto& r) { r.final_state.completed = 1; }},
        {"fence did not reach the stalled marker: the release is not its completion",
         [](auto& r) { r.final_state.target = r.final_state.completed = 3; }},
        {"backend re-enabled after the release", [](auto& r) { r.final_state.disabled = false; }},
        {"device removed (0x887a0005): the release is not a late completion",
         [](auto& r) { r.device_removed_reason_hresult = 0x887A0005u; }},
        {"CPU request asked for no GPU layers", [](auto& r) { r.cpu_gpu_layers_requested = 0; }},
        {"CPU request failed: no .gguf file in model dir",
         [](auto& r) {
             r.cpu_success = false;
             r.cpu_error = "no .gguf file in model dir";
         }},
        {"CPU request generated no token", [](auto& r) { r.cpu_tokens = 0; }},
        {"CPU request ran with 12 GPU layers", [](auto& r) { r.cpu_gpu_layers = 12; }},
    };
    for (const auto& c : cases) {
        CAPTURE(c.why);
        auto r = passing();
        c.break_it(r);
        std::string why;
        CHECK_FALSE(d3d12_fault_probe_passes(r, &why));
        CHECK(why == c.why);
        CHECK_FALSE(d3d12_fault_probe_passes(r));
    }
}

TEST_CASE("d3d12_fault_probe: a default result fails on its first missing step") {
    std::string why;
    CHECK_FALSE(d3d12_fault_probe_passes(D3d12FaultProbeResult{}, &why));
    CHECK(why == "control graph failed");
}

TEST_CASE("d3d12_fault_probe: the receipt round-trips every field and carries the verdict") {
    using nlohmann::json;
    auto r = passing();
    r.device_removed_reason_hresult = 0;
    const auto snapshot = [](const D3d12FaultSnapshot& s) {
        return json{{"disabled", s.disabled}, {"pending", s.pending},
                    {"accepted", s.accepted}, {"unresolved", s.unresolved},
                    {"target", s.target},     {"completed", s.completed},
                    {"pinned", s.pinned},     {"pinned_bytes", s.pinned_bytes}};
    };
    const json expected = {
        {"schema_version", 1},
        {"host", "xbox-series-s-declared"},
        {"app_memory_limit_mb", 5120},
        {"control", {{"ok", true}, {"rel_err", 2.5e-7}}},
        {"blocked", {{"status", "failed"}, {"elapsed_ms", 5003}}},
        {"after_fault", snapshot(r.after_fault)},
        {"after_teardown", snapshot(r.after_teardown)},
        {"final", snapshot(r.final_state)},
        {"retire_ms", 4},
        {"device_removed_reason_hresult", 0},
        {"working_set_mb",
         {{"before_fault", 120},
          {"after_fault", 121},
          {"after_teardown", 121},
          {"after_retirement", 120}}},
        {"cpu_request",
         {{"model", "lfm25-350m"},
          {"success", true},
          {"tokens", 16},
          {"gpu_layers_requested", kD3d12FaultGpuLayersRequested},
          {"gpu_layers", 0},
          {"error", ""}}},
        {"error", ""},
        {"pass", true},
        {"why", ""},
    };
    const std::string text = format_d3d12_fault_probe_json(r);
    CHECK(text.find('\n') == std::string::npos);
    CHECK(json::parse(text) == expected);

    r.after_fault.pinned_bytes = (std::uint64_t{1} << 40) + 1;
    r.after_teardown.pinned = 1;
    r.cpu_error = "quote \" and newline \n";
    const json failed = json::parse(format_d3d12_fault_probe_json(r));
    CHECK(failed.at("after_fault").at("pinned_bytes") == (std::uint64_t{1} << 40) + 1);
    CHECK(failed.at("cpu_request").at("error") == "quote \" and newline \n");
    CHECK(failed.at("pass") == false);
    CHECK(failed.at("why") == "pinned buffers changed across GGML teardown: 2 then 1");

    // A corrupt control output has no finite error; JSON has no infinity.
    r.control_rel_err = std::numeric_limits<double>::infinity();
    const json corrupt = json::parse(format_d3d12_fault_probe_json(r));
    CHECK(corrupt.at("control").at("rel_err").is_null());
    CHECK(corrupt.at("why") == "control result exceeds the selftest tolerance");
}

TEST_CASE("d3d12_fault_probe: no D3D12 on this platform") {
    const auto r = run_d3d12_fault_probe("xbox-unknown", "lfm25-350m");
    CHECK(r.error == "d3d12 unavailable on this platform");
    CHECK(r.host == "xbox-unknown");
    CHECK(r.cpu_model == "lfm25-350m");
    std::string why;
    CHECK_FALSE(d3d12_fault_probe_passes(r, &why));
    CHECK(why == "probe error: d3d12 unavailable on this platform");
}
