// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Receipt bodies of the console probes whose measurement is WinRT-only.
//
// The KV-reuse bench, the microphone probe, the diffusion pipeline and the ASR
// probe run only inside the UWP package, so their CSV and JSON bodies used to
// be formatted there too, where no host test could reach them. The drivers and
// scorers on the host parse those bytes (scripts/bench-xbox-kv.sh,
// probe-mic.sh, probe-asr.sh with score-asr-probe.py, console_taesd_result.py).
// The measurement stays in uwp/; what a receipt looks like is decided here and
// pinned by tests/test_receipt_format.cpp.
//
// Every function is pure: it takes the measured values and returns the body
// with LF line ends. The caller writes it (local_knob.h, write_local_receipt).
#pragma once

#include "xllama/json_utils.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace xllama {

// ---------------------------------------------------------------------------
// bench-kv-result.csv (bench-kv.flag): turn-2 prefill with and without KV reuse
// ---------------------------------------------------------------------------

struct BenchKvRow {
    std::string model;
    double prefill1_ms = 0; // turn 1, cold
    int n_p1 = 0;
    double prefill2_reuse_ms = 0; // turn 2, only the new turn appended
    int n_p2_reuse = 0;
    double prefill2_cold_ms = 0; // turn 2, whole context re-prefilled
    int n_p2_cold = 0;
    double speedup = 0;      // cold / reuse; 0 when the reuse turn has no time
    double decode_tok_s = 0; // turn 2 with reuse
    int n_ctx = 0;
    std::string host;
    std::string date;  // UTC, %Y-%m-%dT%H:%M:%SZ
    int run_index = 0; // last column; 0 = single run
};

inline const char* bench_kv_csv_header() {
    return "model,prefill1_ms,n_p1,prefill2_reuse_ms,n_p2_reuse,prefill2_cold_ms,n_p2_cold,"
           "speedup,decode_tok_s,n_ctx,host,date,run_index\n";
}

inline std::string format_bench_kv_row(const BenchKvRow& r) {
    char mid[2048]; // five %f cells of any double fit
    std::snprintf(mid, sizeof(mid), ",%.1f,%d,%.1f,%d,%.1f,%d,%.2f,%.2f,%d,", r.prefill1_ms, r.n_p1,
                  r.prefill2_reuse_ms, r.n_p2_reuse, r.prefill2_cold_ms, r.n_p2_cold, r.speedup,
                  r.decode_tok_s, r.n_ctx);
    return r.model + mid + r.host + "," + r.date + "," + std::to_string(r.run_index) + "\n";
}

// ---------------------------------------------------------------------------
// mic-result.json (mic.flag): what AppContainer audio capture answered
// ---------------------------------------------------------------------------

// One listed capture device, recorded on its own (a headset and a USB
// microphone are separate devices; the speech settings choose between them).
struct MicDeviceCapture {
    std::string id;
    std::string name;
    bool is_default = false;
    std::string input_node_status = "not-attempted";
    std::uint64_t samples = 0;
    double rms = -1.0;
    double peak = -1.0;
};

// The WinRT status enums are carried by name, never as a derived verdict; the
// defaults are the state of a probe that threw before it asked anything. The
// top-level capture is the system default endpoint; |devices| holds one
// capture per listed device.
struct MicProbeReceipt {
    int audiograph_type_present = 0;
    int mediacapture_type_present = 0;
    // AppCapability("microphone").CheckAccess(): the consent the system has
    // recorded for this package (Allowed, DeniedByUser, DeniedBySystem,
    // UserPromptRequired, NotDeclaredByApp). It separates "the user said no"
    // from "the platform says no" before any device is opened.
    std::string capability_access = "not-attempted";
    std::string graph_status = "not-attempted";
    std::string input_node_status = "not-attempted";
    std::uint32_t sample_rate = 0;
    std::uint32_t channels = 0;
    int capture_ms = 0;
    std::uint64_t samples = 0;
    double rms = -1.0; // -1 = nothing captured
    double peak = -1.0;
    std::vector<MicDeviceCapture> devices;
    std::string error;
};

inline std::string format_mic_probe_json(const MicProbeReceipt& r) {
    char num[160];
    std::string j = "{\n";
    j += "  \"audiograph_type_present\": " + std::to_string(r.audiograph_type_present) + ",\n";
    j += "  \"mediacapture_type_present\": " + std::to_string(r.mediacapture_type_present) + ",\n";
    j += "  \"capability_access\": \"" + json_escape(r.capability_access) + "\",\n";
    j += "  \"graph_status\": \"" + json_escape(r.graph_status) + "\",\n";
    j += "  \"input_node_status\": \"" + json_escape(r.input_node_status) + "\",\n";
    j += "  \"sample_rate\": " + std::to_string(r.sample_rate) + ",\n";
    j += "  \"channels\": " + std::to_string(r.channels) + ",\n";
    j += "  \"capture_ms\": " + std::to_string(r.capture_ms) + ",\n";
    j += "  \"samples\": " + std::to_string(r.samples) + ",\n";
    std::snprintf(num, sizeof(num), "  \"rms\": %.8f,\n  \"peak\": %.8f,\n", r.rms, r.peak);
    j += num;
    j += "  \"devices\": [";
    for (std::size_t i = 0; i < r.devices.size(); ++i) {
        const MicDeviceCapture& d = r.devices[i];
        j += i ? ",\n    {" : "\n    {";
        j += "\"id\": \"" + json_escape(d.id) + "\", \"name\": \"" + json_escape(d.name) +
             "\", \"is_default\": " + (d.is_default ? "true" : "false") +
             ", \"input_node_status\": \"" + json_escape(d.input_node_status) +
             "\", \"samples\": " + std::to_string(d.samples);
        std::snprintf(num, sizeof(num), ", \"rms\": %.8f, \"peak\": %.8f}", d.rms, d.peak);
        j += num;
    }
    j += r.devices.empty() ? "],\n" : "\n  ],\n";
    j += "  \"error\": \"" + json_escape(r.error) + "\"\n}\n";
    return j;
}

// ---------------------------------------------------------------------------
// diffuse-result.csv (diffuse.flag and the in-app image pipeline)
// ---------------------------------------------------------------------------

struct DiffuseResultRow {
    std::string model; // model directory name
    int steps = 0;
    std::uint32_t seed = 0;
    double te_ms = 0;
    double unet_ms = 0;
    double unet_ms_per_step = 0;
    double vae_ms = 0;
    double total_ms = 0;
    int image_hw = 0; // square output, pixels per side
    std::string date; // UTC, %Y-%m-%dT%H:%M:%SZ
    std::size_t process_peak_ws_mb = 0;
};

inline const char* diffuse_result_csv_header() {
    return "model,steps,seed,te_ms,unet_ms,unet_ms_per_step,vae_ms,total_ms,resolution,"
           "date,process_peak_ws_mb\n";
}

inline std::string format_diffuse_result_row(const DiffuseResultRow& r) {
    char mid[2048]; // five %f cells of any double fit
    std::snprintf(mid, sizeof(mid), ",%d,%u,%.1f,%.1f,%.1f,%.1f,%.1f,%dx%d,", r.steps,
                  static_cast<unsigned>(r.seed), r.te_ms, r.unet_ms, r.unet_ms_per_step, r.vae_ms,
                  r.total_ms, r.image_hw, r.image_hw);
    return r.model + mid + r.date + "," + std::to_string(r.process_peak_ws_mb) + "\n";
}

// ---------------------------------------------------------------------------
// asr-result.json (asr.flag): Whisper load, per-run timings, transcripts
// ---------------------------------------------------------------------------

struct AsrProbeRun {
    int run_index = 0;
    double convert_ms = 0; // parse_wav + prepare_asr_input (16 kHz mono, energy)
    double process_ms = 0; // OgaLoadAudiosFromBuffers + feature extraction
    double generate_ms = 0;
    std::size_t tokens = 0; // generated tokens, forced prompt excluded
};

struct AsrProbeClip {
    std::string file;
    std::size_t bytes = 0;
    double source_seconds = 0;
    double active_seconds = 0;
    bool has_speech = false;
    std::vector<AsrProbeRun> runs;
    std::string text;
};

// Everything the result file carries. Filled as the probe advances and
// serialised once, so a failure at any step still writes valid JSON with the
// fields reached so far plus the error.
struct AsrProbeResult {
    std::string model;
    std::string language;
    std::string hint;
    int runs_per_clip = 0;
    std::size_t app_memory_limit_mb = 0;
    // format_asr_memory_fields snapshots; an empty one is left out of the body.
    std::string before_load, after_load, final_mem;
    double load_ms = -1;
    std::vector<AsrProbeClip> clips;
    std::string status = "ok"; // "ok" or "error:<message>"
};

// The members of one memory snapshot object, without the braces.
inline std::string format_asr_memory_fields(std::size_t peak_ws_mb, std::size_t working_set_mb,
                                            std::size_t gpu_current_mb, std::size_t gpu_budget_mb) {
    return "\"peak_ws_mb\": " + std::to_string(peak_ws_mb) +
           ", \"working_set_mb\": " + std::to_string(working_set_mb) +
           ", \"gpu_current_mb\": " + std::to_string(gpu_current_mb) +
           ", \"gpu_budget_mb\": " + std::to_string(gpu_budget_mb);
}

inline std::string format_asr_probe_json(const AsrProbeResult& r) {
    std::string j = "{\n";
    j += "  \"model\": \"" + json_escape(r.model) + "\",\n";
    j += "  \"language\": \"" + json_escape(r.language) + "\",\n";
    j += "  \"hint\": \"" + json_escape(r.hint) + "\",\n";
    j += "  \"runs_per_clip\": " + std::to_string(r.runs_per_clip) + ",\n";
    j += "  \"app_memory_limit_mb\": " + std::to_string(r.app_memory_limit_mb) + ",\n";
    if (!r.before_load.empty())
        j += "  \"before_load\": {" + r.before_load + "},\n";
    if (!r.after_load.empty())
        j += "  \"after_load\": {" + r.after_load + "},\n";
    char b[200];
    std::snprintf(b, sizeof(b), "  \"load_ms\": %.1f,\n", r.load_ms);
    j += b;
    j += "  \"clips\": [";
    for (std::size_t c = 0; c < r.clips.size(); ++c) {
        const AsrProbeClip& clip = r.clips[c];
        j += c ? ",\n" : "\n";
        std::snprintf(b, sizeof(b),
                      ", \"source_seconds\": %.3f, \"active_seconds\": %.3f, \"has_speech\": %s",
                      clip.source_seconds, clip.active_seconds, clip.has_speech ? "true" : "false");
        j += "    {\"file\": \"" + json_escape(clip.file) +
             "\", \"bytes\": " + std::to_string(clip.bytes) + b + ", \"runs\": [";
        for (std::size_t i = 0; i < clip.runs.size(); ++i) {
            const AsrProbeRun& t = clip.runs[i];
            std::snprintf(b, sizeof(b),
                          "%s{\"run_index\": %d, \"convert_ms\": %.1f, \"process_ms\": %.1f, "
                          "\"generate_ms\": %.1f, \"tokens\": %zu}",
                          i ? ", " : "", t.run_index, t.convert_ms, t.process_ms, t.generate_ms,
                          t.tokens);
            j += b;
        }
        j += "], \"text\": \"" + json_escape(clip.text) + "\"}";
    }
    j += r.clips.empty() ? "],\n" : "\n  ],\n";
    if (!r.final_mem.empty())
        j += "  \"final\": {" + r.final_mem + "},\n";
    j += "  \"status\": \"" + json_escape(r.status) + "\"\n}\n";
    return j;
}

} // namespace xllama
