// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The receipt bodies of the console probes whose measurement is WinRT-only.
// The drivers and scorers on the host parse these bytes
// (scripts/bench-xbox-kv.sh, probe-mic.sh, probe-asr.sh + score-asr-probe.py,
// console_taesd_result.py), so each case pins a whole body.
#include "xllama/receipt_format.h"

#include <doctest/doctest.h>

#include <string>

TEST_CASE("bench-kv receipt: header and row bytes") {
    CHECK(std::string(xllama::bench_kv_csv_header()) ==
          "model,prefill1_ms,n_p1,prefill2_reuse_ms,n_p2_reuse,prefill2_cold_ms,n_p2_cold,"
          "speedup,decode_tok_s,n_ctx,host,date,run_index\n");

    xllama::BenchKvRow row;
    row.model = "lfm25-350m-q4km.gguf";
    row.prefill1_ms = 1234.56;
    row.n_p1 = 321;
    row.prefill2_reuse_ms = 78.94;
    row.n_p2_reuse = 17;
    row.prefill2_cold_ms = 1501.21;
    row.n_p2_cold = 418;
    row.speedup = 19.0176;
    row.decode_tok_s = 41.237;
    row.n_ctx = 2048;
    row.host = "xbox-series-s-declared";
    row.date = "2026-12-01T10:20:30Z";
    row.run_index = 2;
    CHECK(xllama::format_bench_kv_row(row) ==
          "lfm25-350m-q4km.gguf,1234.6,321,78.9,17,1501.2,418,19.02,41.24,2048,"
          "xbox-series-s-declared,2026-12-01T10:20:30Z,2\n");
}

TEST_CASE("bench-kv receipt: a failed reuse turn is a zero speedup, not a missing cell") {
    xllama::BenchKvRow row;
    row.model = "m";
    row.host = "unknown";
    row.date = "d";
    CHECK(xllama::format_bench_kv_row(row) == "m,0.0,0,0.0,0,0.0,0,0.00,0.00,0,unknown,d,0\n");
}

TEST_CASE("mic receipt: a refused capture") {
    xllama::MicProbeReceipt r;
    r.audiograph_type_present = 1;
    r.mediacapture_type_present = 1;
    r.graph_status = "Success";
    r.capability_access = "DeniedByUser";
    r.input_node_status = "AccessDenied";
    r.capture_ms = 3000;
    CHECK(xllama::format_mic_probe_json(r) == "{\n"
                                              "  \"audiograph_type_present\": 1,\n"
                                              "  \"mediacapture_type_present\": 1,\n"
                                              "  \"capability_access\": \"DeniedByUser\",\n"
                                              "  \"graph_status\": \"Success\",\n"
                                              "  \"input_node_status\": \"AccessDenied\",\n"
                                              "  \"sample_rate\": 0,\n"
                                              "  \"channels\": 0,\n"
                                              "  \"capture_ms\": 3000,\n"
                                              "  \"samples\": 0,\n"
                                              "  \"rms\": -1.00000000,\n"
                                              "  \"peak\": -1.00000000,\n"
                                              "  \"devices\": [],\n"
                                              "  \"error\": \"\"\n"
                                              "}\n");
}

TEST_CASE("mic receipt: a capture with samples, and an escaped error") {
    xllama::MicProbeReceipt r;
    r.audiograph_type_present = 1;
    r.graph_status = "Success";
    r.input_node_status = "Success";
    r.sample_rate = 48000;
    r.channels = 2;
    r.capture_ms = 3000;
    r.samples = 5000000000ULL; // above 32 bits
    r.rms = 0.012345678912;
    r.peak = 0.5;
    r.error = "hresult 0x80070005: \"denied\"\n";
    CHECK(xllama::format_mic_probe_json(r) ==
          "{\n"
          "  \"audiograph_type_present\": 1,\n"
          "  \"mediacapture_type_present\": 0,\n"
          "  \"capability_access\": \"not-attempted\",\n"
          "  \"graph_status\": \"Success\",\n"
          "  \"input_node_status\": \"Success\",\n"
          "  \"sample_rate\": 48000,\n"
          "  \"channels\": 2,\n"
          "  \"capture_ms\": 3000,\n"
          "  \"samples\": 5000000000,\n"
          "  \"rms\": 0.01234568,\n"
          "  \"peak\": 0.50000000,\n"
          "  \"devices\": [],\n"
          "  \"error\": \"hresult 0x80070005: \\\"denied\\\"\\n\"\n"
          "}\n");
}

TEST_CASE("mic receipt: one capture per listed device") {
    xllama::MicProbeReceipt r;
    r.graph_status = "Success";
    r.input_node_status = "Success";
    xllama::MicDeviceCapture headset;
    headset.id = "\\\\?\\SWD#MMDEVAPI#{headset}";
    headset.name = "Headset Microphone";
    headset.is_default = true;
    headset.input_node_status = "Success";
    headset.samples = 288000;
    headset.rms = 0.0191;
    headset.peak = 0.297;
    xllama::MicDeviceCapture usb;
    usb.id = "usb";
    usb.name = "Microphone (USB \"Audio\")";
    usb.input_node_status = "DeviceNotAvailable";
    r.devices = {headset, usb};
    const std::string json = xllama::format_mic_probe_json(r);
    CHECK(json.find("  \"devices\": [\n    {\"id\": \"\\\\\\\\?\\\\SWD#MMDEVAPI#{headset}\", "
                    "\"name\": \"Headset Microphone\", \"is_default\": true, "
                    "\"input_node_status\": \"Success\", \"samples\": 288000, "
                    "\"rms\": 0.01910000, \"peak\": 0.29700000},\n") != std::string::npos);
    CHECK(json.find("    {\"id\": \"usb\", \"name\": \"Microphone (USB \\\"Audio\\\")\", "
                    "\"is_default\": false, \"input_node_status\": \"DeviceNotAvailable\", "
                    "\"samples\": 0, \"rms\": -1.00000000, \"peak\": -1.00000000}\n  ],\n") !=
          std::string::npos);
}

TEST_CASE("mic receipt: the defaults are the not-attempted state") {
    const xllama::MicProbeReceipt r;
    const std::string json = xllama::format_mic_probe_json(r);
    CHECK(json.find("\"capability_access\": \"not-attempted\"") != std::string::npos);
    CHECK(json.find("\"graph_status\": \"not-attempted\"") != std::string::npos);
    CHECK(json.find("\"input_node_status\": \"not-attempted\"") != std::string::npos);
    CHECK(json.find("\"rms\": -1.00000000") != std::string::npos);
}

TEST_CASE("diffuse receipt: header and row bytes") {
    CHECK(std::string(xllama::diffuse_result_csv_header()) ==
          "model,steps,seed,te_ms,unet_ms,unet_ms_per_step,vae_ms,total_ms,resolution,"
          "date,process_peak_ws_mb\n");

    xllama::DiffuseResultRow row;
    row.model = "sd-turbo-dml-fp16";
    row.steps = 4;
    row.seed = 4294967295u;
    row.te_ms = 120.04;
    row.unet_ms = 8000.26;
    row.unet_ms_per_step = 2000.065;
    row.vae_ms = 950.0;
    row.total_ms = 9070.3;
    row.image_hw = 512;
    row.date = "2026-12-01T10:20:30Z";
    row.process_peak_ws_mb = 3456;
    CHECK(xllama::format_diffuse_result_row(row) ==
          "sd-turbo-dml-fp16,4,4294967295,120.0,8000.3,2000.1,950.0,9070.3,512x512,"
          "2026-12-01T10:20:30Z,3456\n");
}

TEST_CASE("asr receipt: memory fields") {
    CHECK(xllama::format_asr_memory_fields(812, 640, 0, 4096) ==
          "\"peak_ws_mb\": 812, \"working_set_mb\": 640, \"gpu_current_mb\": 0, "
          "\"gpu_budget_mb\": 4096");
}

TEST_CASE("asr receipt: a failure before the model loads") {
    xllama::AsrProbeResult r;
    r.app_memory_limit_mb = 5120;
    r.status = "error:asr_model.txt is missing or empty";
    CHECK(xllama::format_asr_probe_json(r) ==
          "{\n"
          "  \"model\": \"\",\n"
          "  \"language\": \"\",\n"
          "  \"hint\": \"\",\n"
          "  \"runs_per_clip\": 0,\n"
          "  \"app_memory_limit_mb\": 5120,\n"
          "  \"load_ms\": -1.0,\n"
          "  \"clips\": [],\n"
          "  \"status\": \"error:asr_model.txt is missing or empty\"\n"
          "}\n");
}

TEST_CASE("asr receipt: two clips, measured runs and memory snapshots") {
    xllama::AsrProbeResult r;
    r.model = "whisper-tiny-cpu-int8";
    r.language = "en";
    r.hint = "xllama \"console\"";
    r.runs_per_clip = 2;
    r.app_memory_limit_mb = 5120;
    r.before_load = xllama::format_asr_memory_fields(100, 90, 0, 4096);
    r.after_load = xllama::format_asr_memory_fields(300, 280, 0, 4096);
    r.final_mem = xllama::format_asr_memory_fields(420, 310, 0, 4096);
    r.load_ms = 1234.56;

    xllama::AsrProbeClip a;
    a.file = "asr-clip0.wav";
    a.bytes = 320044;
    a.source_seconds = 10.0006;
    a.active_seconds = 7.25;
    a.has_speech = true;
    a.runs.push_back({0, 12.34, 456.78, 2345.67, 31});
    a.runs.push_back({1, 11.0, 400.04, 2000.0, 31});
    a.text = "Hello,\nworld.";
    r.clips.push_back(a);

    xllama::AsrProbeClip b;
    b.file = "asr-clip1.wav";
    b.bytes = 44;
    r.clips.push_back(b);

    CHECK(xllama::format_asr_probe_json(r) ==
          "{\n"
          "  \"model\": \"whisper-tiny-cpu-int8\",\n"
          "  \"language\": \"en\",\n"
          "  \"hint\": \"xllama \\\"console\\\"\",\n"
          "  \"runs_per_clip\": 2,\n"
          "  \"app_memory_limit_mb\": 5120,\n"
          "  \"before_load\": {\"peak_ws_mb\": 100, \"working_set_mb\": 90, "
          "\"gpu_current_mb\": 0, \"gpu_budget_mb\": 4096},\n"
          "  \"after_load\": {\"peak_ws_mb\": 300, \"working_set_mb\": 280, "
          "\"gpu_current_mb\": 0, \"gpu_budget_mb\": 4096},\n"
          "  \"load_ms\": 1234.6,\n"
          "  \"clips\": [\n"
          "    {\"file\": \"asr-clip0.wav\", \"bytes\": 320044, \"source_seconds\": 10.001, "
          "\"active_seconds\": 7.250, \"has_speech\": true, \"runs\": ["
          "{\"run_index\": 0, \"convert_ms\": 12.3, \"process_ms\": 456.8, "
          "\"generate_ms\": 2345.7, \"tokens\": 31}, "
          "{\"run_index\": 1, \"convert_ms\": 11.0, \"process_ms\": 400.0, "
          "\"generate_ms\": 2000.0, \"tokens\": 31}], \"text\": \"Hello,\\nworld.\"},\n"
          "    {\"file\": \"asr-clip1.wav\", \"bytes\": 44, \"source_seconds\": 0.000, "
          "\"active_seconds\": 0.000, \"has_speech\": false, \"runs\": [], \"text\": \"\"}\n"
          "  ],\n"
          "  \"final\": {\"peak_ws_mb\": 420, \"working_set_mb\": 310, "
          "\"gpu_current_mb\": 0, \"gpu_budget_mb\": 4096},\n"
          "  \"status\": \"ok\"\n"
          "}\n");
}

TEST_CASE("mic receipt: a long error text does not cut the JSON short") {
    // The UWP writer built this body in a 1024-byte buffer, so an error past
    // about 700 bytes lost the closing brace. The one intended difference.
    xllama::MicProbeReceipt r;
    r.error = std::string(4000, 'e');
    const std::string json = xllama::format_mic_probe_json(r);
    CHECK(json.size() > 4000);
    CHECK(json.substr(json.size() - 5) == "e\"\n}\n");
}
