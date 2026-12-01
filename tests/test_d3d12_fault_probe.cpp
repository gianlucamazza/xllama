// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/d3d12_fault_probe.h"

#include <doctest/doctest.h>
#include <functional>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>

using namespace xllama;

namespace {

D3d12FaultMemory mem(std::uint64_t ws, std::uint64_t gpu) {
    return {ws, true, gpu, 3801};
}

// What a Series S run is expected to record.
D3d12FaultProbeResult passing() {
    D3d12FaultProbeResult r;
    r.host = "xbox-series-s-declared";
    r.app_memory_limit_mb = 5120;
    r.weight_mib = 0;
    r.weight_rows = 256;
    r.weight_k = 256;
    r.weight_bytes = 36864;
    r.control_ok = true;
    r.control_rel_err = 2.5e-7;
    r.control_rows_checked = 256;
    r.blocked_status = "failed";
    r.blocked_elapsed_ms = 5003;
    r.after_fault = {true, true, true, true, 2, 1, 2, 131072};
    r.after_teardown = r.after_fault;
    r.final_state = {true, false, false, false, 2, 2, 0, 0};
    r.retire_ms = 4;
    r.memory = {mem(40, 0),  mem(60, 17), mem(60, 17), mem(62, 18),
                mem(62, 18), mem(61, 18), mem(61, 18), mem(70, 18)};
    r.cpu_model = "lfm25-350m";
    r.cpu_success = true;
    r.cpu_tokens = 16;
    r.cpu_gpu_layers_requested = kD3d12FaultGpuLayersRequested;
    r.cpu_gpu_layers = 0;
    return r;
}

// The same receipt with a 512 MiB weight (#882).
void make_large(D3d12FaultProbeResult& r) {
    r.weight_mib = 512;
    r.weight_rows = 58255;
    r.weight_k = kD3d12FaultLargeK;
    r.weight_bytes = 58255 * kD3d12FaultLargeRowBytes;
    r.after_fault.pinned_bytes = r.weight_bytes + 233472;
    r.after_teardown = r.after_fault;
}

D3d12FaultProbeResult passing_large() {
    auto r = passing();
    make_large(r);
    return r;
}

} // namespace

TEST_CASE("d3d12_fault_probe: the weight shape for each flag size") {
    CHECK(ggml_row_size(GGML_TYPE_Q4_0, kD3d12FaultLargeK) == kD3d12FaultLargeRowBytes);
    CHECK(ggml_row_size(GGML_TYPE_Q4_0, kD3d12FaultSmallK) * kD3d12FaultSmallRows == 36864);
    const auto small = d3d12_fault_weight_shape(0);
    CHECK(small.rows == 256);
    CHECK(small.k == 256);
    for (int mib : {1, 64, 512, kD3d12FaultWeightMibMax}) {
        CAPTURE(mib);
        const auto s = d3d12_fault_weight_shape(mib);
        const std::uint64_t want = static_cast<std::uint64_t>(mib) << 20;
        CHECK(s.k == kD3d12FaultLargeK);
        CHECK(static_cast<std::uint64_t>(s.rows) * kD3d12FaultLargeRowBytes >= want);
        CHECK(static_cast<std::uint64_t>(s.rows - 1) * kD3d12FaultLargeRowBytes < want);
        CHECK(d3d12_mm_dispatch(s.rows, 1).ok);
    }
    CHECK(d3d12_fault_weight_shape(512).rows == 58255);
    for (int bad : {-1, kD3d12FaultWeightMibMax + 1}) {
        CAPTURE(bad);
        CHECK(d3d12_fault_weight_shape(bad).rows == 0);
        CHECK(d3d12_fault_weight_shape(bad).k == 0);
    }
}

TEST_CASE("d3d12_fault_probe: the flag carries the declaration and an optional size") {
    const auto read = [](const std::string& text) {
        std::istringstream in(text);
        return read_d3d12_fault_flag(in);
    };
    struct FlagCase {
        std::string text;
        std::string hardware;
        int weight_mib;
    };
    const FlagCase flag_cases[] = {
        {"", "", 0},
        {"xbox-series-s", "xbox-series-s", 0},
        {"xbox-series-s\r\n", "xbox-series-s", 0},
        {"xbox-series-s\n512", "xbox-series-s", 512},
        {"xbox-series-s\r\n512\r\n", "xbox-series-s", 512},
        {"\n64", "", 64},
        {"xbox-series-s\n1024", "xbox-series-s", 1024},
        {"xbox-series-s\n1025", "xbox-series-s", -1},
        {"xbox-series-s\n0", "xbox-series-s", -1},
        {"xbox-series-s\n-5", "xbox-series-s", -1},
        {"xbox-series-s\n512 MiB", "xbox-series-s", -1},
        {"xbox-series-s\n512\nmore", "", -1},
        {std::string(64, 'x'), "", -1},
    };
    for (const auto& c : flag_cases) {
        CAPTURE(c.text);
        const auto flag = read(c.text);
        CHECK(flag.hardware == c.hardware);
        CHECK(flag.weight_mib == c.weight_mib);
    }
    CHECK(read(std::string(63, 'x')).hardware == std::string(63, 'x'));
}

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
    r.after_fault.pinned_bytes = r.after_teardown.pinned_bytes = r.weight_bytes;
    CHECK(d3d12_fault_probe_passes(r));

    std::string large_why = "stale";
    CHECK(d3d12_fault_probe_passes(passing_large(), &large_why));
    CHECK(large_why.empty());
    // Memory values are recordings: no reading, or any value, decides a small run.
    r = passing();
    r.memory = {};
    CHECK(d3d12_fault_probe_passes(r));
    r = passing_large();
    r.memory.after_retirement.working_set_mb = r.memory.before_fault.working_set_mb + 600;
    r.memory.after_teardown.gpu_local_usage_mb = 0;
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
        {"weight of 536870911 bytes is below the requested 512 MiB",
         [](auto& r) {
             make_large(r);
             r.weight_bytes = 536870911;
         }},
        {"control graph failed", [](auto& r) { r.control_ok = false; }},
        {"control result exceeds the selftest tolerance",
         [](auto& r) { r.control_rel_err = 2e-5; }},
        {"control result exceeds the selftest tolerance",
         [](auto& r) { r.control_rel_err = std::numeric_limits<double>::infinity(); }},
        {"control result exceeds the selftest tolerance",
         [](auto& r) { r.control_rel_err = std::numeric_limits<double>::quiet_NaN(); }},
        {"control compared 255 of 256 rows", [](auto& r) { r.control_rows_checked = 255; }},
        {"control compared 0 of 256 rows",
         [](auto& r) {
             make_large(r);
             r.control_rows_checked = 0;
         }},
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
        {"36863 bytes pinned after the fault, below the 36864-byte weight",
         [](auto& r) { r.after_fault.pinned_bytes = 36863; }},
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
        {"no DXGI local reading at before_init",
         [](auto& r) {
             make_large(r);
             r.memory.before_init.gpu_local_available = false;
         }},
        {"no DXGI local reading at after_cpu_request",
         [](auto& r) {
             make_large(r);
             r.memory.after_cpu_request.gpu_local_available = false;
         }},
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
    const auto memory = [](const D3d12FaultMemory& m) {
        return json{{"working_set_mb", m.working_set_mb},
                    {"gpu_local_available", m.gpu_local_available},
                    {"gpu_local_usage_mb", m.gpu_local_usage_mb},
                    {"gpu_local_budget_mb", m.gpu_local_budget_mb}};
    };
    const json expected = {
        {"schema_version", 2},
        {"host", "xbox-series-s-declared"},
        {"app_memory_limit_mb", 5120},
        {"weight", {{"mib_requested", 0}, {"rows", 256}, {"k", 256}, {"bytes", 36864}}},
        {"control", {{"ok", true}, {"rel_err", 2.5e-7}, {"rows_checked", 256}}},
        {"blocked", {{"status", "failed"}, {"elapsed_ms", 5003}}},
        {"after_fault", snapshot(r.after_fault)},
        {"after_teardown", snapshot(r.after_teardown)},
        {"final", snapshot(r.final_state)},
        {"retire_ms", 4},
        {"device_removed_reason_hresult", 0},
        {"memory",
         {{"before_init", memory(r.memory.before_init)},
          {"after_init", memory(r.memory.after_init)},
          {"after_weights", memory(r.memory.after_weights)},
          {"before_fault", memory(r.memory.before_fault)},
          {"after_fault", memory(r.memory.after_fault)},
          {"after_teardown", memory(r.memory.after_teardown)},
          {"after_retirement", memory(r.memory.after_retirement)},
          {"after_cpu_request", memory(r.memory.after_cpu_request)}}},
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
    CHECK(expected.at("memory").at("after_init").at("gpu_local_usage_mb") == 17);
    CHECK(expected.at("memory").at("before_init").at("working_set_mb") == 40);

    const json large = json::parse(format_d3d12_fault_probe_json(passing_large()));
    CHECK(large.at("weight") == json{{"mib_requested", 512},
                                     {"rows", 58255},
                                     {"k", kD3d12FaultLargeK},
                                     {"bytes", 58255 * kD3d12FaultLargeRowBytes}});
    CHECK(large.at("pass") == true);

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
    for (int mib : {0, 512}) {
        CAPTURE(mib);
        const auto r = run_d3d12_fault_probe("xbox-unknown", "lfm25-350m", mib);
        CHECK(r.error == "d3d12 unavailable on this platform");
        CHECK(r.host == "xbox-unknown");
        CHECK(r.cpu_model == "lfm25-350m");
        CHECK(r.weight_mib == mib);
        std::string why;
        CHECK_FALSE(d3d12_fault_probe_passes(r, &why));
        CHECK(why == "probe error: d3d12 unavailable on this platform");
    }
}

TEST_CASE("d3d12_fault_probe: a size the flag reader refused is the error, not a default") {
    for (int mib : {-1, kD3d12FaultWeightMibMax + 1}) {
        CAPTURE(mib);
        const auto r = run_d3d12_fault_probe("xbox-series-s-declared", "lfm25-350m", mib);
        CHECK(r.error == "d3d12fault.flag: weight size is not 1..1024 MiB");
        CHECK(r.weight_mib == 0);
        CHECK(r.weight_bytes == 0);
    }
}
