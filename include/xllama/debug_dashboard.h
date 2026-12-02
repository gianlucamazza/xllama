// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Optional debug dashboard: compose real runtime readings for the UI.
// Callers supply already-observed values (SessionHub under mtx, ApiActivity
// snapshot, last InferenceResult). Missing sources stay unavailable — this
// header does not invent, animate, or placeholder numbers.
// Header-only and WinRT-free so it is host-testable (tests/test_debug_dashboard.cpp).

#pragma once

#include "xllama/api_activity.h"
#include "xllama/inference_params.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xllama {

inline constexpr const char* kDebugDashboardFlagName = "debug-dashboard.flag";
inline constexpr const char* kDebugDashboardSettingsKey = "debug_dashboard";
// LocalState file the autopilot dump_dashboard action writes: the panel's text
// (format_debug_dashboard), whether or not the panel is shown. A host check
// reads the strings the tests pin instead of a screenshot (#1040).
inline constexpr const char* kDebugDashboardDumpName = "debug-dashboard.txt";
inline constexpr const char* kDebugUnavailable = "unavailable";

inline std::string_view debug_dashboard_flag_basename() {
    return kDebugDashboardFlagName;
}

inline std::string_view debug_dashboard_settings_key() {
    return kDebugDashboardSettingsKey;
}

// Off unless a persisted setting or a LocalState flag opts in. Either source
// is enough; neither is a host-specific path.
inline bool debug_dashboard_opt_in(bool settings_enabled, bool flag_present) {
    return settings_enabled || flag_present;
}

enum class DebugAdmissionState { Idle, Preloading, Busy };

enum class DebugLanState { Unavailable, Stopped, Starting, Running, Error };

template <typename T> struct DebugMetric {
    bool available = false;
    T value{};

    static DebugMetric make(T v) {
        return DebugMetric{true, std::move(v)};
    }
    static DebugMetric none() {
        return {};
    }
};

struct DebugDashboardInputs {
    // Fill only when the caller observed SessionHub under mtx (or try_lock).
    bool hub_snapshot_available = false;
    bool session_loaded = false;
    std::string resident_model_id;
    std::optional<int> n_ctx;
    std::optional<int> n_gpu_layers; // the request (SessionHub::params)
    std::optional<int> gpu_layers;   // what the session placed (Session::gpu_layers)
    std::optional<uint64_t>
        gpu_weight_bytes; // measured in D3D12_Weights (Session::gpu_weight_bytes)
    std::optional<std::string> lora_path;
    bool preloading = false;

    bool lan_status_available = false;
    DebugLanState lan_state = DebugLanState::Unavailable;
    int lan_port = 0;

    bool activity_available = false;
    ApiActivity::Snapshot activity;

    std::optional<InferenceResult> last_inference;
    std::optional<double> live_decode_tok_s;
    std::optional<int> live_tokens;

    bool gui_generating = false;
    bool gui_diffusing = false;
    bool gui_training = false;

    // No queue exists on current main; leave unset so the snapshot says so.
    std::optional<uint64_t> queue_depth;
};

struct DebugDashboardSnapshot {
    DebugMetric<std::string> resident_model;
    DebugMetric<bool> session_loaded;
    DebugMetric<int> n_ctx;
    DebugMetric<int> n_gpu_layers;          // requested
    DebugMetric<int> gpu_layers;            // applied
    DebugMetric<uint64_t> gpu_weight_bytes; // measured placement on D3D12
    DebugMetric<std::string> lora_path;
    DebugMetric<bool> preloading;

    DebugMetric<DebugLanState> lan_state;
    DebugMetric<int> lan_port;
    DebugMetric<uint64_t> lan_requests;
    DebugMetric<uint64_t> lan_ok;
    DebugMetric<uint64_t> lan_failed;
    DebugMetric<uint64_t> lan_busy;
    DebugMetric<uint64_t> lan_connected;
    DebugMetric<std::string> lan_in_flight;
    DebugMetric<std::string> lan_last_error;

    DebugMetric<double> decode_tok_s;
    DebugMetric<double> prompt_tok_s;
    DebugMetric<double> t_p_eval_ms;
    DebugMetric<double> t_eval_ms;
    DebugMetric<double> t_first_token_ms;
    DebugMetric<int> n_prompt;
    DebugMetric<int> n_p_eval;
    DebugMetric<int> n_eval;
    DebugMetric<int> live_tokens;
    DebugMetric<double> live_decode_tok_s;
    // D3D12 backend work of the last turn, by phase. Unavailable for a turn
    // that did not measure the phase (a CPU turn); never zeros in its place.
    DebugMetric<D3d12PhaseTotals> d3d12_prefill;
    DebugMetric<D3d12PhaseTotals> d3d12_decode;

    DebugMetric<DebugAdmissionState> admission;
    DebugMetric<uint64_t> queue_depth;
};

inline DebugMetric<double> decode_tokens_per_second(const InferenceResult& r) {
    if (!r.success || r.n_eval <= 0 || r.t_eval_ms <= 0.0)
        return {};
    return {true, static_cast<double>(r.n_eval) / (r.t_eval_ms / 1000.0)};
}

inline DebugMetric<double> prompt_tokens_per_second(const InferenceResult& r) {
    if (!r.success || r.n_p_eval <= 0 || r.t_p_eval_ms <= 0.0)
        return {};
    return {true, static_cast<double>(r.n_p_eval) / (r.t_p_eval_ms / 1000.0)};
}

inline DebugAdmissionState admission_state(const DebugDashboardInputs& in) {
    if (in.preloading)
        return DebugAdmissionState::Preloading;
    const bool api_busy = in.activity_available && in.activity.in_flight.has_value();
    if (api_busy || in.gui_generating || in.gui_diffusing || in.gui_training)
        return DebugAdmissionState::Busy;
    return DebugAdmissionState::Idle;
}

inline const char* admission_state_label(DebugAdmissionState s) {
    switch (s) {
    case DebugAdmissionState::Preloading:
        return "preloading";
    case DebugAdmissionState::Busy:
        return "busy";
    case DebugAdmissionState::Idle:
        return "idle";
    }
    return kDebugUnavailable;
}

inline const char* lan_state_label(DebugLanState s) {
    switch (s) {
    case DebugLanState::Stopped:
        return "stopped";
    case DebugLanState::Starting:
        return "starting";
    case DebugLanState::Running:
        return "running";
    case DebugLanState::Error:
        return "error";
    case DebugLanState::Unavailable:
        break;
    }
    return kDebugUnavailable;
}

inline DebugDashboardSnapshot compose_debug_dashboard(const DebugDashboardInputs& in) {
    DebugDashboardSnapshot s;
    s.preloading = {true, in.preloading};
    s.admission = {true, admission_state(in)};

    if (in.hub_snapshot_available) {
        s.session_loaded = {true, in.session_loaded};
        if (in.session_loaded) {
            s.resident_model = {true, in.resident_model_id};
            if (in.n_ctx)
                s.n_ctx = {true, *in.n_ctx};
            if (in.n_gpu_layers)
                s.n_gpu_layers = {true, *in.n_gpu_layers};
            if (in.gpu_layers)
                s.gpu_layers = {true, *in.gpu_layers};
            if (in.gpu_weight_bytes)
                s.gpu_weight_bytes = {true, *in.gpu_weight_bytes};
            s.lora_path = {true, in.lora_path.value_or(std::string{})};
        } else {
            s.resident_model = {true, std::string{}};
        }
    }

    if (in.lan_status_available)
        s.lan_state = {true, in.lan_state};
    if (in.lan_status_available && in.lan_port > 0)
        s.lan_port = {true, in.lan_port};

    if (in.activity_available) {
        s.lan_requests = {true, in.activity.requests};
        s.lan_ok = {true, in.activity.ok};
        s.lan_failed = {true, in.activity.failed};
        s.lan_busy = {true, in.activity.busy};
        s.lan_connected = {true, in.activity.connected};
        if (in.activity.in_flight) {
            std::string line = in.activity.in_flight->endpoint;
            if (!in.activity.in_flight->model.empty())
                line += " · " + in.activity.in_flight->model;
            char buf[32];
            std::snprintf(buf, sizeof(buf), " · %.1fs", in.activity.in_flight->elapsed_s);
            line += buf;
            s.lan_in_flight = {true, std::move(line)};
        } else {
            s.lan_in_flight = {true, std::string("idle")};
        }
        if (in.activity.last_error)
            s.lan_last_error = {true, in.activity.last_error->message};
        else
            s.lan_last_error = {true, std::string{}};
    }

    if (in.last_inference) {
        const InferenceResult& r = *in.last_inference;
        s.decode_tok_s = decode_tokens_per_second(r);
        s.prompt_tok_s = prompt_tokens_per_second(r);
        if (r.t_p_eval_ms > 0.0)
            s.t_p_eval_ms = {true, r.t_p_eval_ms};
        if (r.t_eval_ms > 0.0)
            s.t_eval_ms = {true, r.t_eval_ms};
        if (r.t_first_token_ms > 0.0)
            s.t_first_token_ms = {true, r.t_first_token_ms};
        if (r.n_prompt > 0)
            s.n_prompt = {true, r.n_prompt};
        if (r.n_p_eval > 0)
            s.n_p_eval = {true, r.n_p_eval};
        if (r.n_eval > 0)
            s.n_eval = {true, r.n_eval};
        if (r.d3d12_prefill)
            s.d3d12_prefill = {true, *r.d3d12_prefill};
        if (r.d3d12_decode)
            s.d3d12_decode = {true, *r.d3d12_decode};
    }

    if (in.live_decode_tok_s)
        s.live_decode_tok_s = {true, *in.live_decode_tok_s};
    if (in.live_tokens)
        s.live_tokens = {true, *in.live_tokens};
    if (in.queue_depth)
        s.queue_depth = {true, *in.queue_depth};
    return s;
}

inline std::string format_debug_bool(const DebugMetric<bool>& m) {
    if (!m.available)
        return kDebugUnavailable;
    return m.value ? "yes" : "no";
}

inline std::string format_debug_text(const DebugMetric<std::string>& m, const char* empty_label) {
    if (!m.available)
        return kDebugUnavailable;
    if (m.value.empty())
        return empty_label;
    return m.value;
}

template <typename T> std::string format_debug_count(const DebugMetric<T>& m) {
    if (!m.available)
        return kDebugUnavailable;
    return std::to_string(m.value);
}

inline std::string format_debug_fixed(const DebugMetric<double>& m, const char* fmt) {
    if (!m.available)
        return kDebugUnavailable;
    char buf[64];
    std::snprintf(buf, sizeof(buf), fmt, m.value);
    return buf;
}

inline std::string format_debug_d3d12_phase(const DebugMetric<D3d12PhaseTotals>& m) {
    if (!m.available)
        return kDebugUnavailable;
    return std::to_string(m.value.dispatches) + " dispatches, " +
           std::to_string(m.value.submissions) + " submissions";
}

// The layers on the GPU are the applied count. The request is shown next to it
// only when it differs (a model that asked for the GPU and loaded on the CPU),
// and never in its place.
// A layer count does not prove the weights moved, so the bytes measured in
// D3D12_Weights follow it when there are any.
inline std::string format_debug_gpu_layers(const DebugMetric<int>& applied,
                                           const DebugMetric<int>& requested,
                                           const DebugMetric<uint64_t>& weight_bytes = {}) {
    std::string out = format_debug_count(applied);
    if (requested.available && !(applied.available && applied.value == requested.value))
        out += " (requested " + std::to_string(requested.value) + ")";
    if (weight_bytes.available && weight_bytes.value > 0) {
        char mib[32];
        std::snprintf(mib, sizeof(mib), ", %.1f MiB on D3D12",
                      static_cast<double>(weight_bytes.value) / (1024.0 * 1024.0));
        out += mib;
    }
    return out;
}

// Multi-line UTF-8 for the optional UI panel. Labels stay stable so tests and
// the console can grep the same strings.
inline std::string format_debug_dashboard(const DebugDashboardSnapshot& s) {
    std::ostringstream out;
    out << "Model\n";
    out << "  resident: " << format_debug_text(s.resident_model, "none") << "\n";
    out << "  loaded: " << format_debug_bool(s.session_loaded) << "\n";
    out << "  n_ctx: " << format_debug_count(s.n_ctx) << "\n";
    out << "  gpu layers: "
        << format_debug_gpu_layers(s.gpu_layers, s.n_gpu_layers, s.gpu_weight_bytes) << "\n";
    out << "  lora: " << format_debug_text(s.lora_path, "none") << "\n";
    out << "  preloading: " << format_debug_bool(s.preloading) << "\n";
    out << "LAN\n";
    out << "  state: "
        << (s.lan_state.available ? lan_state_label(s.lan_state.value) : kDebugUnavailable) << "\n";
    out << "  port: " << format_debug_count(s.lan_port) << "\n";
    out << "  connected clients: " << format_debug_count(s.lan_connected) << "\n";
    out << "  requests: " << format_debug_count(s.lan_requests) << "\n";
    out << "  ok: " << format_debug_count(s.lan_ok) << "\n";
    out << "  failed: " << format_debug_count(s.lan_failed) << "\n";
    out << "  busy: " << format_debug_count(s.lan_busy) << "\n";
    out << "  in flight: " << format_debug_text(s.lan_in_flight, "idle") << "\n";
    out << "  last error: " << format_debug_text(s.lan_last_error, "none") << "\n";
    out << "Inference\n";
    out << "  decode tok/s: " << format_debug_fixed(s.decode_tok_s, "%.1f") << "\n";
    out << "  prompt tok/s: " << format_debug_fixed(s.prompt_tok_s, "%.1f") << "\n";
    out << "  prompt time: " << format_debug_fixed(s.t_p_eval_ms, "%.1f ms") << "\n";
    out << "  eval time: " << format_debug_fixed(s.t_eval_ms, "%.1f ms") << "\n";
    out << "  time to first token: " << format_debug_fixed(s.t_first_token_ms, "%.1f ms") << "\n";
    out << "  prompt tokens: " << format_debug_count(s.n_prompt) << "\n";
    out << "  prefill tokens: " << format_debug_count(s.n_p_eval) << "\n";
    out << "  decode tokens: " << format_debug_count(s.n_eval) << "\n";
    out << "  live decode tok/s: " << format_debug_fixed(s.live_decode_tok_s, "%.1f") << "\n";
    out << "  live tokens: " << format_debug_count(s.live_tokens) << "\n";
    out << "  d3d12 prefill: " << format_debug_d3d12_phase(s.d3d12_prefill) << "\n";
    out << "  d3d12 decode: " << format_debug_d3d12_phase(s.d3d12_decode) << "\n";
    out << "Admission\n";
    out << "  state: "
        << (s.admission.available ? admission_state_label(s.admission.value) : kDebugUnavailable)
        << "\n";
    out << "  queue: " << format_debug_count(s.queue_depth) << "\n";
    return out.str();
}

// The panel shows the text in columns so it is short. As one column of about
// thirty lines inside the scrolling chat body it was taller than the screen,
// cut off at the top, and it scrolled away after a turn (#1040). It now sits in
// its own row above the scrolling body, so it is always whole, and its height
// is what it takes from the chat below it. A column holds whole sections (a
// section starts at a line that is not indented). The sections are placed
// tallest first, each in the column that is shortest so far; inside a column
// they keep the text's order, and the columns are shown in the order of their
// first section. With today's sections that is Model + Admission | LAN |
// Inference: 10, 10 and 13 lines.
//
// kDebugDashboardColumnMaxLines bounds the panel's height. Measured on 1080p
// Device Portal frames from a Series S (2 December 2026): a 14 px line takes
// about 33.6 px and the area between the header and the buttons is about
// 620 px, so 14 lines leave the chat about 130 px. tests/test_debug_dashboard.cpp
// holds the full dashboard to the limit: a row that makes a column taller
// fails on the host, and the answer is another column, not a taller panel.
// kDebugDashboardColumnWeights are the columns' relative widths: the Inference
// column is wider so its longest rows (the d3d12 phase totals) do not wrap.
inline constexpr int kDebugDashboardColumns = 3;
inline constexpr int kDebugDashboardColumnMaxLines = 14;
inline constexpr double kDebugDashboardColumnWeights[kDebugDashboardColumns] = {1.0, 1.0, 1.5};

inline std::vector<std::string>
split_debug_dashboard_columns(const std::string& text, int columns = kDebugDashboardColumns) {
    std::vector<std::string> sections;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t end = text.find('\n', pos);
        end = end == std::string::npos ? text.size() : end + 1;
        if (text[pos] != ' ' || sections.empty())
            sections.emplace_back();
        sections.back().append(text, pos, end - pos);
        pos = end;
    }
    const auto lines = [](const std::string& s) {
        return static_cast<std::size_t>(std::count(s.begin(), s.end(), '\n'));
    };
    const std::size_t n = columns > 0 ? static_cast<std::size_t>(columns) : 1;
    // Tallest first (ties keep the text's order), each into the shortest column.
    std::vector<std::size_t> by_height(sections.size());
    for (std::size_t i = 0; i < by_height.size(); ++i)
        by_height[i] = i;
    std::stable_sort(by_height.begin(), by_height.end(), [&](std::size_t a, std::size_t b) {
        return lines(sections[a]) > lines(sections[b]);
    });
    std::vector<std::vector<std::size_t>> members(n);
    std::vector<std::size_t> height(n, 0);
    for (const std::size_t i : by_height) {
        const std::size_t column = static_cast<std::size_t>(
            std::min_element(height.begin(), height.end()) - height.begin());
        members[column].push_back(i);
        height[column] += lines(sections[i]);
    }
    for (auto& m : members)
        std::sort(m.begin(), m.end());
    // Empty columns last, the others by their first section.
    std::stable_sort(members.begin(), members.end(),
                     [](const std::vector<std::size_t>& a, const std::vector<std::size_t>& b) {
                         if (a.empty() || b.empty())
                             return !a.empty() && b.empty();
                         return a.front() < b.front();
                     });
    std::vector<std::string> out(n);
    for (std::size_t c = 0; c < n; ++c)
        for (const std::size_t i : members[c])
            out[c] += sections[i];
    return out;
}

} // namespace xllama
