// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// asr-probe.cpp — headless Whisper transcription probe (#555, card H16.6a).
//
// Question: does a GenAI-format Whisper export (built by the onnxruntime-genai
// 0.14.1 model builder) load and transcribe inside the AppContainer, on the
// CPU EP and on the patched DML stack, and at what wall time and peak?
// It is a measurement probe, not a product surface: no UI, no catalogue
// entry, no SessionHub residency.
//
// Contract (all files in LocalState, driven by scripts/probe-asr.sh):
//   asr.flag            -> triggers this mode at launch (consumed by App.cpp)
//   asr_model.txt       -> model directory under LocalState\models\ (required)
//   asr_language.txt    -> Whisper language code (optional; default "en")
//   asr_hint.txt        -> vocabulary hint, previous-text context (optional)
//   asr_runs.txt        -> runs per clip, 1..8 (optional; default 4: run 0 is
//                          the warm-up, runs 1..3 are the measured ones)
//   asr-clip<N>.wav     -> N = 0, 1, ... until the first missing index (≤ 16).
//                          Each run parses, converts to 16 kHz mono and checks
//                          energy (audio_pcm.h) before the Transcriber, the
//                          path the product takes for a capture or an upload.
//   asr-result.json     -> load time, per-run timings, transcript, peaks
//   asr-result.json.done-> "ok" or "error:<message>", written on every exit
//
// Audio durations, RTF and WER are computed on the host from the WAV files it
// uploaded; the probe reports wall times and text only. Transcription goes
// through xllama::asr::Transcriber, the same code the product surfaces use.

#include "inference-bridge.h"

#if defined(XLLAMA_UWP) && defined(XLLAMA_USE_ORT)

    #include "xllama/asr.h"
    #include "xllama/audio_pcm.h"
    #include "xllama/json_utils.h"
    #include "xllama/local_knob.h"
    #include "xllama/path_utils.h"
    #include "xllama/platform.h"
    #include "xllama/utf8_utils.h"

    #include <chrono>
    #include <cstdio>
    #include <optional>
    #include <stdexcept>
    #include <string>
    #include <vector>

namespace xllama::bridge {

namespace {

constexpr int kMaxClips = 16;

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void write_text(const char* name, const std::string& text) {
    FILE* fp = _wfopen(utf8_to_wstring(resolve_local_path(name)).c_str(), L"wb");
    if (fp) {
        fwrite(text.data(), 1, text.size(), fp);
        fclose(fp);
    }
}

// Raw bytes of LocalState\|name|. Not read_local_file: that one normalises
// text (drops CR before LF, trims trailing whitespace) and would corrupt PCM.
std::optional<std::string> read_local_binary(const std::string& name) {
    FILE* fp = _wfopen(utf8_to_wstring(resolve_local_path(name)).c_str(), L"rb");
    if (!fp)
        return std::nullopt;
    std::string bytes;
    char buf[1 << 16];
    size_t n = 0;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        bytes.append(buf, n);
    const bool ok = !ferror(fp);
    fclose(fp);
    if (!ok)
        return std::nullopt;
    return bytes;
}

std::string memory_fields() {
    const GpuMemInfo gpu = gpu_mem_info();
    char b[256];
    snprintf(b, sizeof(b),
             "\"peak_ws_mb\": %zu, \"working_set_mb\": %zu, \"gpu_current_mb\": %zu, "
             "\"gpu_budget_mb\": %zu",
             peak_working_set_mb(), working_set_mb(), gpu.current_mb, gpu.budget_mb);
    return b;
}

struct RunTiming {
    int run_index = 0;
    double convert_ms = 0; // parse_wav + prepare_asr_input (16 kHz mono, energy)
    double process_ms = 0; // OgaLoadAudiosFromBuffers + feature extraction
    double generate_ms = 0;
    size_t tokens = 0; // generated tokens, forced prompt excluded
};

struct ClipResult {
    std::string file;
    size_t bytes = 0;
    double source_seconds = 0;
    double active_seconds = 0;
    bool has_speech = false;
    std::vector<RunTiming> runs;
    std::string text;
};

// Everything the result file carries. Filled as the probe advances and
// serialised once, so a failure at any step still writes valid JSON with the
// fields reached so far plus the error.
struct ProbeResult {
    std::string model;
    std::string language;
    std::string hint;
    int runs_per_clip = 0;
    std::string before_load, after_load, final_mem;
    double load_ms = -1;
    std::vector<ClipResult> clips;
    std::string status = "ok";
};

std::string to_json(const ProbeResult& r) {
    std::string j = "{\n";
    j += "  \"model\": \"" + json_escape(r.model) + "\",\n";
    j += "  \"language\": \"" + json_escape(r.language) + "\",\n";
    j += "  \"hint\": \"" + json_escape(r.hint) + "\",\n";
    j += "  \"runs_per_clip\": " + std::to_string(r.runs_per_clip) + ",\n";
    j += "  \"app_memory_limit_mb\": " + std::to_string(app_memory_limit_mb()) + ",\n";
    if (!r.before_load.empty())
        j += "  \"before_load\": {" + r.before_load + "},\n";
    if (!r.after_load.empty())
        j += "  \"after_load\": {" + r.after_load + "},\n";
    char b[200];
    snprintf(b, sizeof(b), "  \"load_ms\": %.1f,\n", r.load_ms);
    j += b;
    j += "  \"clips\": [";
    for (size_t c = 0; c < r.clips.size(); ++c) {
        const ClipResult& clip = r.clips[c];
        j += c ? ",\n" : "\n";
        snprintf(b, sizeof(b),
                 ", \"source_seconds\": %.3f, \"active_seconds\": %.3f, \"has_speech\": %s",
                 clip.source_seconds, clip.active_seconds, clip.has_speech ? "true" : "false");
        j += "    {\"file\": \"" + json_escape(clip.file) +
             "\", \"bytes\": " + std::to_string(clip.bytes) + b + ", \"runs\": [";
        for (size_t i = 0; i < clip.runs.size(); ++i) {
            const RunTiming& t = clip.runs[i];
            snprintf(b, sizeof(b),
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

void run_probe(ProbeResult& r) {
    r.model = read_local_text("asr_model.txt");
    if (r.model.empty())
        throw std::runtime_error("asr_model.txt is missing or empty");
    r.language = read_local_text_or("asr_language.txt", "en");
    r.hint = read_local_text("asr_hint.txt");
    switch (asr::check_request(r.language, r.hint)) {
    case asr::RequestError::None:
        break;
    case asr::RequestError::InvalidLanguage:
        throw std::runtime_error("asr_language.txt is not a Whisper language");
    case asr::RequestError::SpecialTokenInHint:
        throw std::runtime_error("asr_hint.txt contains a special token");
    }
    r.runs_per_clip = read_local_int_in("asr_runs.txt", 4, 1, 8);
    log_output("[xllama] asr: model " + r.model + ", runs " + std::to_string(r.runs_per_clip) +
               "\n");

    r.before_load = memory_fields();
    auto t0 = std::chrono::steady_clock::now();
    asr::Transcriber transcriber(resolve_model_path(r.model));
    r.load_ms = ms_since(t0);
    r.after_load = memory_fields();
    log_output("[xllama] asr: model loaded in " + std::to_string(static_cast<int>(r.load_ms)) +
               " ms\n");

    for (int i = 0; i < kMaxClips; ++i) {
        const std::string name = "asr-clip" + std::to_string(i) + ".wav";
        const auto wav = read_local_binary(name);
        if (!wav)
            break;
        r.clips.push_back({});
        ClipResult& clip = r.clips.back();
        clip.file = name;
        clip.bytes = wav->size();
        for (int run = 0; run < r.runs_per_clip; ++run) {
            RunTiming t;
            t.run_index = run;
            const auto c0 = std::chrono::steady_clock::now();
            std::string error;
            const auto pcm = audio::parse_wav(*wav, &error);
            if (!pcm)
                throw std::runtime_error(name + ": " + error);
            const auto input = audio::prepare_asr_input(*pcm);
            t.convert_ms = ms_since(c0);
            if (!input)
                throw std::runtime_error(name + ": longer than " +
                                         std::to_string(static_cast<int>(audio::kAsrMaxSeconds)) +
                                         " s (audio_too_long)");
            clip.source_seconds = input->source_seconds();
            clip.active_seconds = input->energy().active_seconds;
            clip.has_speech = input->energy().has_speech;
            const asr::Transcript tr = transcriber.transcribe(*input, r.language, r.hint);
            t.process_ms = tr.timings.process_ms;
            t.generate_ms = tr.timings.generate_ms;
            t.tokens = tr.timings.tokens;
            clip.text = tr.text;
            clip.runs.push_back(t);
            log_output(
                "[xllama] asr: " + name + " run " + std::to_string(run) + " " +
                std::to_string(static_cast<int>(t.convert_ms + t.process_ms + t.generate_ms)) +
                " ms\n");
        }
    }
    if (r.clips.empty())
        throw std::runtime_error("no asr-clip0.wav in LocalState");
    r.final_mem = memory_fields();
}

} // namespace

void run_asr_probe() {
    ProbeResult r;
    try {
        run_probe(r);
    } catch (const std::exception& e) {
        r.status = std::string("error:") + e.what();
    } catch (...) {
        r.status = "error:unknown exception";
    }
    write_text("asr-result.json", to_json(r));
    write_text("asr-result.json.done", r.status + "\n");
    log_output("[xllama] asr: done (" + r.status + ")\n");
}

} // namespace xllama::bridge

#else

    #include "xllama/path_utils.h"
    #include "xllama/platform.h"
    #include "xllama/utf8_utils.h"

    #include <cstdio>

namespace xllama::bridge {
void run_asr_probe() {
    #ifdef XLLAMA_UWP
    // llama.cpp-only lane: no ORT GenAI, so nothing to probe. Still write the
    // marker so the host script reports this instead of timing out.
    log_output("[xllama] asr: built without ORT (XLLAMA_USE_ORT unset)\n");
    if (FILE* fp =
            _wfopen(utf8_to_wstring(resolve_local_path("asr-result.json.done")).c_str(), L"w")) {
        fputs("error:built without ORT\n", fp);
        fclose(fp);
    }
    #endif
}
} // namespace xllama::bridge

#endif
