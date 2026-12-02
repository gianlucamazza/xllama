#include <doctest/doctest.h>

#include "xllama/debug_dashboard.h"

#include <algorithm>
#include <string>
#include <vector>

using xllama::ApiActivity;
using xllama::compose_debug_dashboard;
using xllama::debug_dashboard_flag_basename;
using xllama::debug_dashboard_opt_in;
using xllama::debug_dashboard_settings_key;
using xllama::DebugAdmissionState;
using xllama::DebugDashboardInputs;
using xllama::DebugLanState;
using xllama::decode_tokens_per_second;
using xllama::format_debug_dashboard;
using xllama::InferenceResult;
using xllama::kDebugUnavailable;
using xllama::prompt_tokens_per_second;

TEST_CASE("debug dashboard is off unless a setting or flag opts in") {
    CHECK_FALSE(debug_dashboard_opt_in(false, false));
    CHECK(debug_dashboard_opt_in(true, false));
    CHECK(debug_dashboard_opt_in(false, true));
    CHECK(debug_dashboard_opt_in(true, true));
}

TEST_CASE("debug dashboard flag and settings keys are portable basenames") {
    const std::string flag(debug_dashboard_flag_basename());
    const std::string key(debug_dashboard_settings_key());
    CHECK(flag == "debug-dashboard.flag");
    CHECK(key == "debug_dashboard");
    CHECK(flag.find('/') == std::string::npos);
    CHECK(flag.find('\\') == std::string::npos);
    CHECK(flag.find(':') == std::string::npos);
    CHECK(key.find('/') == std::string::npos);
    CHECK(key.find('\\') == std::string::npos);
}

TEST_CASE("debug dashboard marks unread sources unavailable") {
    const auto snap = compose_debug_dashboard({});
    CHECK_FALSE(snap.resident_model.available);
    CHECK_FALSE(snap.session_loaded.available);
    CHECK_FALSE(snap.n_ctx.available);
    CHECK_FALSE(snap.n_gpu_layers.available);
    CHECK_FALSE(snap.gpu_layers.available);
    CHECK_FALSE(snap.lora_path.available);
    CHECK(snap.preloading.available);
    CHECK_FALSE(snap.preloading.value);
    CHECK_FALSE(snap.lan_state.available);
    CHECK_FALSE(snap.lan_port.available);
    CHECK_FALSE(snap.lan_requests.available);
    CHECK_FALSE(snap.lan_connected.available);
    CHECK_FALSE(snap.lan_in_flight.available);
    CHECK_FALSE(snap.decode_tok_s.available);
    CHECK_FALSE(snap.prompt_tok_s.available);
    CHECK_FALSE(snap.t_p_eval_ms.available);
    CHECK_FALSE(snap.t_eval_ms.available);
    CHECK_FALSE(snap.queue_depth.available);
    REQUIRE(snap.admission.available);
    CHECK(snap.admission.value == DebugAdmissionState::Idle);
}

TEST_CASE("debug dashboard reports a resident hub snapshot") {
    DebugDashboardInputs in;
    in.hub_snapshot_available = true;
    in.session_loaded = true;
    in.resident_model_id = "lfm25-350m";
    in.n_ctx = 2048;
    in.n_gpu_layers = 12;
    in.gpu_layers = 12;
    in.lora_path = "adapters/tone.gguf";
    in.preloading = false;

    const auto snap = compose_debug_dashboard(in);
    REQUIRE(snap.resident_model.available);
    CHECK(snap.resident_model.value == "lfm25-350m");
    REQUIRE(snap.session_loaded.available);
    CHECK(snap.session_loaded.value);
    REQUIRE(snap.n_ctx.available);
    CHECK(snap.n_ctx.value == 2048);
    REQUIRE(snap.n_gpu_layers.available);
    CHECK(snap.n_gpu_layers.value == 12);
    REQUIRE(snap.gpu_layers.available);
    CHECK(snap.gpu_layers.value == 12);
    REQUIRE(snap.lora_path.available);
    CHECK(snap.lora_path.value == "adapters/tone.gguf");
}

TEST_CASE("debug dashboard reports an empty hub as no resident model") {
    DebugDashboardInputs in;
    in.hub_snapshot_available = true;
    in.session_loaded = false;

    const auto snap = compose_debug_dashboard(in);
    REQUIRE(snap.session_loaded.available);
    CHECK_FALSE(snap.session_loaded.value);
    REQUIRE(snap.resident_model.available);
    CHECK(snap.resident_model.value.empty());
    CHECK_FALSE(snap.n_ctx.available);
    CHECK_FALSE(snap.n_gpu_layers.available);
    CHECK_FALSE(snap.gpu_layers.available);
}

TEST_CASE("debug dashboard shows the applied GPU layers, and the request when it differs") {
    using xllama::format_debug_gpu_layers;
    const auto some = [](int v) { return xllama::DebugMetric<int>::make(v); };
    CHECK(format_debug_gpu_layers(some(99), some(99)) == "99");
    CHECK(format_debug_gpu_layers(some(0), some(0)) == "0");
    // The catalogue asked for the GPU and the model loaded on the CPU.
    CHECK(format_debug_gpu_layers(some(0), some(99)) == "0 (requested 99)");
    CHECK(format_debug_gpu_layers(some(12), {}) == "12");
    // A request is not a reading: it never stands in for the applied count.
    CHECK(format_debug_gpu_layers({}, some(99)) == "unavailable (requested 99)");
    CHECK(format_debug_gpu_layers({}, {}) == kDebugUnavailable);
    // #1032: the layers placed (the request capped at the model's layers + 1)
    // and the bytes measured in D3D12_Weights; zero bytes add nothing.
    const auto bytes = [](uint64_t v) { return xllama::DebugMetric<uint64_t>::make(v); };
    CHECK(format_debug_gpu_layers(some(17), some(99), bytes(692'879'360)) ==
          "17 (requested 99), 660.8 MiB on D3D12");
    CHECK(format_debug_gpu_layers(some(17), some(17), bytes(1'048'576)) == "17, 1.0 MiB on D3D12");
    CHECK(format_debug_gpu_layers(some(17), some(99), bytes(0)) == "17 (requested 99)");
    CHECK(format_debug_gpu_layers(some(0), some(0), {}) == "0");

    DebugDashboardInputs in;
    in.hub_snapshot_available = true;
    in.session_loaded = true;
    in.resident_model_id = "qwen25-coder-3b";
    in.n_gpu_layers = 99;
    in.gpu_layers = 0;
    const auto snap = compose_debug_dashboard(in);
    REQUIRE(snap.gpu_layers.available);
    CHECK(snap.gpu_layers.value == 0);
    REQUIRE(snap.n_gpu_layers.available);
    CHECK(snap.n_gpu_layers.value == 99);
    const std::string text = format_debug_dashboard(snap);
    CHECK(text.find("  gpu layers: 0 (requested 99)\n") != std::string::npos);
    CHECK(text.find("n_gpu_layers") == std::string::npos);

    in.gpu_layers = 99;
    CHECK(format_debug_dashboard(compose_debug_dashboard(in)).find("  gpu layers: 99\n") !=
          std::string::npos);
}

TEST_CASE("debug dashboard derives tok/s only from measured inference timings") {
    InferenceResult ok;
    ok.success = true;
    ok.n_p_eval = 80;
    ok.t_p_eval_ms = 2000.0;
    ok.n_eval = 40;
    ok.t_eval_ms = 1000.0;
    ok.t_first_token_ms = 2100.0;
    ok.n_prompt = 80;

    const auto decode = decode_tokens_per_second(ok);
    const auto prompt = prompt_tokens_per_second(ok);
    REQUIRE(decode.available);
    REQUIRE(prompt.available);
    CHECK(decode.value == doctest::Approx(40.0));
    CHECK(prompt.value == doctest::Approx(40.0));

    DebugDashboardInputs in;
    in.last_inference = ok;
    const auto snap = compose_debug_dashboard(in);
    REQUIRE(snap.decode_tok_s.available);
    REQUIRE(snap.prompt_tok_s.available);
    REQUIRE(snap.t_p_eval_ms.available);
    REQUIRE(snap.t_eval_ms.available);
    REQUIRE(snap.t_first_token_ms.available);
    CHECK(snap.decode_tok_s.value == doctest::Approx(40.0));
    CHECK(snap.n_eval.value == 40);
    CHECK(snap.n_prompt.value == 80);
}

TEST_CASE("debug dashboard shows D3D12 phase totals only when the turn measured them") {
    // A CPU turn measured nothing: the rows say so instead of showing zeros.
    InferenceResult cpu;
    cpu.success = true;
    DebugDashboardInputs in;
    in.last_inference = cpu;
    auto snap = compose_debug_dashboard(in);
    CHECK_FALSE(snap.d3d12_prefill.available);
    CHECK_FALSE(snap.d3d12_decode.available);
    std::string text = format_debug_dashboard(snap);
    CHECK(text.find("  d3d12 prefill: unavailable\n") != std::string::npos);
    CHECK(text.find("  d3d12 decode: unavailable\n") != std::string::npos);

    InferenceResult gpu = cpu;
    gpu.gpu_layers = 99;
    gpu.d3d12_prefill = xllama::D3d12PhaseTotals{1280, 16};
    gpu.d3d12_decode = xllama::D3d12PhaseTotals{0, 0}; // measured, no GPU work
    in.last_inference = gpu;
    snap = compose_debug_dashboard(in);
    REQUIRE(snap.d3d12_prefill.available);
    CHECK(snap.d3d12_prefill.value.dispatches == 1280);
    CHECK(snap.d3d12_prefill.value.submissions == 16);
    REQUIRE(snap.d3d12_decode.available);
    text = format_debug_dashboard(snap);
    CHECK(text.find("  d3d12 prefill: 1280 dispatches, 16 submissions\n") != std::string::npos);
    CHECK(text.find("  d3d12 decode: 0 dispatches, 0 submissions\n") != std::string::npos);

    // A turn that failed during decode still shows the prefill it measured.
    InferenceResult failed;
    failed.d3d12_prefill = xllama::D3d12PhaseTotals{64, 2};
    in.last_inference = failed;
    snap = compose_debug_dashboard(in);
    CHECK(snap.d3d12_prefill.available);
    CHECK_FALSE(snap.d3d12_decode.available);
}

TEST_CASE("debug dashboard leaves tok/s unavailable without timings") {
    InferenceResult missing;
    missing.success = true;
    missing.n_eval = 10;
    missing.t_eval_ms = 0.0;
    missing.n_p_eval = 0;
    missing.t_p_eval_ms = 0.0;
    CHECK_FALSE(decode_tokens_per_second(missing).available);
    CHECK_FALSE(prompt_tokens_per_second(missing).available);

    DebugDashboardInputs in;
    in.last_inference = missing;
    const auto snap = compose_debug_dashboard(in);
    CHECK_FALSE(snap.decode_tok_s.available);
    CHECK_FALSE(snap.prompt_tok_s.available);
    CHECK_FALSE(snap.t_eval_ms.available);
    CHECK_FALSE(snap.t_p_eval_ms.available);
}

TEST_CASE("debug dashboard does not invent tok/s for a failed inference") {
    InferenceResult fail;
    fail.success = false;
    fail.n_eval = 8;
    fail.t_eval_ms = 400.0;
    CHECK_FALSE(decode_tokens_per_second(fail).available);

    DebugDashboardInputs in;
    in.last_inference = fail;
    CHECK_FALSE(compose_debug_dashboard(in).decode_tok_s.available);
}

TEST_CASE("debug dashboard copies LAN activity including connected clients") {
    ApiActivity activity;
    const auto t0 = ApiActivity::Clock::now();
    auto client = activity.client();
    auto ticket = activity.begin("chat", t0);
    ticket.model("phi4-mini");
    activity.busy();

    DebugDashboardInputs in;
    in.lan_status_available = true;
    in.lan_state = DebugLanState::Running;
    in.lan_port = 11434;
    in.activity_available = true;
    in.activity = activity.snapshot(t0 + std::chrono::seconds(2));

    const auto snap = compose_debug_dashboard(in);
    REQUIRE(snap.lan_state.available);
    CHECK(snap.lan_state.value == DebugLanState::Running);
    REQUIRE(snap.lan_port.available);
    CHECK(snap.lan_port.value == 11434);
    REQUIRE(snap.lan_requests.available);
    CHECK(snap.lan_requests.value == 1);
    REQUIRE(snap.lan_busy.available);
    CHECK(snap.lan_busy.value == 1);
    REQUIRE(snap.lan_connected.available);
    CHECK(snap.lan_connected.value == 1);
    REQUIRE(snap.lan_in_flight.available);
    CHECK(snap.lan_in_flight.value.find("chat") != std::string::npos);
    CHECK(snap.lan_in_flight.value.find("phi4-mini") != std::string::npos);

    ticket.done(200, "", t0 + std::chrono::seconds(3));
    client = {};
    in.activity = activity.snapshot(t0 + std::chrono::seconds(4));
    const auto after = compose_debug_dashboard(in);
    REQUIRE(after.lan_in_flight.available);
    CHECK(after.lan_in_flight.value == "idle");
    REQUIRE(after.lan_connected.available);
    CHECK(after.lan_connected.value == 0);
    REQUIRE(after.lan_ok.available);
    CHECK(after.lan_ok.value == 1);
}

TEST_CASE("debug dashboard admission uses existing busy signals only") {
    DebugDashboardInputs idle;
    CHECK(compose_debug_dashboard(idle).admission.value == DebugAdmissionState::Idle);

    DebugDashboardInputs preload;
    preload.preloading = true;
    CHECK(compose_debug_dashboard(preload).admission.value == DebugAdmissionState::Preloading);

    DebugDashboardInputs gui;
    gui.gui_generating = true;
    CHECK(compose_debug_dashboard(gui).admission.value == DebugAdmissionState::Busy);

    DebugDashboardInputs train;
    train.gui_training = true;
    CHECK(compose_debug_dashboard(train).admission.value == DebugAdmissionState::Busy);

    DebugDashboardInputs diffuse;
    diffuse.gui_diffusing = true;
    CHECK(compose_debug_dashboard(diffuse).admission.value == DebugAdmissionState::Busy);

    ApiActivity activity;
    auto ticket = activity.begin("chat");
    DebugDashboardInputs api;
    api.activity_available = true;
    api.activity = activity.snapshot();
    CHECK(compose_debug_dashboard(api).admission.value == DebugAdmissionState::Busy);
    ticket.done(200);
}

TEST_CASE("debug dashboard queue depth stays unavailable unless supplied") {
    CHECK_FALSE(compose_debug_dashboard({}).queue_depth.available);

    DebugDashboardInputs in;
    in.queue_depth = 2;
    const auto snap = compose_debug_dashboard(in);
    REQUIRE(snap.queue_depth.available);
    CHECK(snap.queue_depth.value == 2);
}

TEST_CASE("debug dashboard text uses unavailable instead of placeholder numbers") {
    const std::string text = format_debug_dashboard(compose_debug_dashboard({}));
    CHECK(text.find(kDebugUnavailable) != std::string::npos);
    CHECK(text.find("resident:") != std::string::npos);
    CHECK(text.find("connected clients:") != std::string::npos);
    CHECK(text.find("decode tok/s:") != std::string::npos);
    CHECK(text.find("Admission") != std::string::npos);
    CHECK(text.find("queue:") != std::string::npos);
    CHECK(text.find("idle") != std::string::npos);
    CHECK(text.find("999") == std::string::npos);
    CHECK(text.find("TODO") == std::string::npos);
    CHECK(text.find("lorem") == std::string::npos);
}

namespace {
std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t end = text.find('\n', pos);
        out.push_back(text.substr(pos, end - pos));
        pos = end == std::string::npos ? text.size() : end + 1;
    }
    return out;
}
} // namespace

TEST_CASE("compact debug dashboard: a fixed number of rows, each short enough for one line") {
    using xllama::format_debug_dashboard_compact;
    // Nothing read: every row is still there, and says so.
    const auto empty = lines_of(format_debug_dashboard_compact(compose_debug_dashboard({})));
    CHECK(empty.size() == static_cast<std::size_t>(xllama::kDebugDashboardCompactLines));
    // Long values: the rows are clipped, never wrapped or added.
    xllama::DebugDashboardSnapshot s;
    s.resident_model = {true, std::string(200, 'm')};
    s.session_loaded = {true, true};
    s.n_ctx = {true, 32768};
    s.n_gpu_layers = {true, 99};
    s.gpu_layers = {true, 17};
    s.gpu_weight_bytes = {true, 692900659ull};
    s.lan_last_error = {true, std::string(300, 'e')};
    s.lan_in_flight = {true, std::string(120, 'f')};
    s.d3d12_prefill = {true, {123456789, 123456789}};
    s.d3d12_decode = {true, {123456789, 123456789}};
    const auto full = lines_of(format_debug_dashboard_compact(s));
    CHECK(full.size() == static_cast<std::size_t>(xllama::kDebugDashboardCompactLines));
    for (const auto& line : full)
        CHECK_MESSAGE(
            line.size() <= static_cast<std::size_t>(xllama::kDebugDashboardCompactMaxChars), line);
    CHECK(full[0].size() == static_cast<std::size_t>(xllama::kDebugDashboardCompactMaxChars));
    CHECK(full[0].rfind("...") == full[0].size() - 3);
}

TEST_CASE("compact debug dashboard: the rows the owner asked for, from the same readings") {
    using xllama::format_debug_dashboard_compact;
    xllama::DebugDashboardSnapshot s;
    s.resident_model = {true, "lfm25-1.2b-instruct"};
    s.session_loaded = {true, true};
    s.n_ctx = {true, 2048};
    s.n_gpu_layers = {true, 99};
    s.gpu_layers = {true, 17};
    s.gpu_weight_bytes = {true, 692900659ull};
    s.decode_tok_s = {true, 82.6};
    s.n_eval = {true, 19};
    s.live_decode_tok_s = {true, 75.7};
    s.live_tokens = {true, 19};
    s.prompt_tok_s = {true, 213.6};
    s.n_p_eval = {true, 25};
    s.t_first_token_ms = {true, 117.8};
    s.d3d12_prefill = {true, {188, 144}};
    s.d3d12_decode = {true, {1786, 1368}};
    s.lan_state = {true, xllama::DebugLanState::Running};
    s.lan_port = {true, 11434};
    s.lan_connected = {true, 0};
    s.lan_requests = {true, 3};
    s.lan_ok = {true, 2};
    s.lan_failed = {true, 1};
    s.lan_busy = {true, 0};
    s.lan_in_flight = {true, ""};
    s.lan_last_error = {true, ""};
    s.admission = {true, xllama::DebugAdmissionState::Idle};
    const auto rows = lines_of(format_debug_dashboard_compact(s));
    REQUIRE(rows.size() == 7);
    CHECK(rows[0] == "model: lfm25-1.2b-instruct, loaded: yes, n_ctx 2048");
    // The GPU row is the full dashboard's value, not a second wording of it.
    CHECK(rows[1] == "gpu layers: " + xllama::format_debug_gpu_layers(s.gpu_layers, s.n_gpu_layers,
                                                                      s.gpu_weight_bytes));
    CHECK(rows[2] == "decode: 82.6 tok/s, 19 tokens; live 75.7 tok/s, 19 tokens");
    CHECK(rows[3] == "prompt: 213.6 tok/s, 25 tokens, first token 117.8 ms");
    CHECK(rows[4] == "d3d12: prefill 188 dispatches, 144 submissions; decode 1786 dispatches, "
                     "1368 submissions");
    CHECK(rows[5] == "LAN: running, port 11434, 0 clients, 3 requests (2 ok, 1 failed, 0 busy), in "
                     "flight: idle");
    CHECK(rows[6] == "admission: idle, queue: unavailable, last error: none");
    // A reading that was not taken says so; it is never a zero.
    xllama::DebugDashboardSnapshot none;
    const auto blank = lines_of(format_debug_dashboard_compact(none));
    CHECK(blank[2] ==
          "decode: unavailable, tokens unavailable; live unavailable, tokens unavailable");
    CHECK(blank[4] == "d3d12: prefill unavailable; decode unavailable");
    // The full text is unchanged by the compact one (the dump's contract).
    CHECK(format_debug_dashboard(s).find("  gpu layers: 17 (requested 99)") != std::string::npos);
}
