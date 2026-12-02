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

TEST_CASE("debug dashboard columns: whole sections, each once, short enough for one screen") {
    using xllama::split_debug_dashboard_columns;
    const std::string text = format_debug_dashboard(compose_debug_dashboard({}));
    const auto cols = split_debug_dashboard_columns(text);
    REQUIRE(cols.size() == static_cast<std::size_t>(xllama::kDebugDashboardColumns));
    // Every line of the text is in exactly one column.
    std::size_t total = 0;
    for (const auto& c : cols)
        total += c.size();
    CHECK(total == text.size());
    for (const char* title : {"Model\n", "LAN\n", "Inference\n", "Admission\n"}) {
        int holders = 0;
        for (const auto& c : cols)
            holders += c.find(title) != std::string::npos;
        CHECK_MESSAGE(holders == 1, title);
    }
    // A section is never cut: each column starts on a section title, and the
    // columns are shown in the order of their first section.
    CHECK(cols[0].rfind("Model\n", 0) == 0);
    CHECK(cols[1].rfind("LAN\n", 0) == 0);
    CHECK(cols[2].rfind("Inference\n", 0) == 0);
    // The panel is one screen tall: a row added to a section has to keep every
    // column within this, or the panel is cut off again (#1040). The limit was
    // measured on a 1080p frame from the console, not estimated.
    for (const auto& c : cols)
        CHECK(std::count(c.begin(), c.end(), '\n') <= xllama::kDebugDashboardColumnMaxLines);
}

TEST_CASE("debug dashboard columns: the tallest sections go to the shortest columns") {
    using xllama::split_debug_dashboard_columns;
    using Columns = std::vector<std::string>;
    // Four sections of 2, 2, 5 and 1 lines.
    const std::string text = "A\n  a\nB\n  b\nC\n  c\n  c\n  c\n  c\nD\n";
    // Two columns: C (5) alone, then A, B and D fill the other (5). Within a
    // column the sections keep the text's order; the column that holds the
    // earliest section comes first.
    CHECK(split_debug_dashboard_columns(text, 2) ==
          Columns{"A\n  a\nB\n  b\nD\n", "C\n  c\n  c\n  c\n  c\n"});
    // Three columns: C | A, D | B.
    CHECK(split_debug_dashboard_columns(text, 3) ==
          Columns{"A\n  a\nD\n", "B\n  b\n", "C\n  c\n  c\n  c\n  c\n"});
    // Fewer sections than columns, or no text: the extra columns are empty and last.
    CHECK(split_debug_dashboard_columns("A\n  a\n", 3) == Columns{"A\n  a\n", "", ""});
    CHECK(split_debug_dashboard_columns("", 2) == Columns{"", ""});
    // One column is the text.
    CHECK(split_debug_dashboard_columns(text, 1) == Columns{text});
}
