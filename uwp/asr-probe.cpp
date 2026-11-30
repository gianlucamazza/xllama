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
//   asr_prompt.txt      -> forced decoder prompt (optional; default English
//                          transcribe, no timestamps)
//   asr_runs.txt        -> runs per clip, 1..8 (optional; default 4: run 0 is
//                          the warm-up, runs 1..3 are the measured ones)
//   asr-clip<N>.wav     -> N = 0, 1, ... until the first missing index (≤ 16).
//                          Fed as an in-memory buffer (OgaLoadAudiosFromBuffers),
//                          the path the product would use for a capture.
//   asr-result.json     -> load time, per-run timings, transcript, peaks
//   asr-result.json.done-> "ok" or "error:<message>", written on every exit
//
// Audio durations, RTF and WER are computed on the host from the WAV files it
// uploaded; the probe reports wall times and text only.

#include "inference-bridge.h"

#if defined(XLLAMA_UWP) && defined(XLLAMA_USE_ORT)

    #include "xllama/json_utils.h"
    #include "xllama/local_knob.h"
    #include "xllama/ort_raii.h"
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

constexpr const char* kDefaultPrompt = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>";
constexpr int kMaxClips = 16;
constexpr int kMaxLength = 448; // Whisper decoder max_target_positions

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
    double process_ms = 0; // OgaLoadAudiosFromBuffers + feature extraction
    double generate_ms = 0;
    size_t tokens = 0;
};

struct ClipResult {
    std::string file;
    size_t bytes = 0;
    std::vector<RunTiming> runs;
    std::string text;
};

// Everything the result file carries. Filled as the probe advances and
// serialised once, so a failure at any step still writes valid JSON with the
// fields reached so far plus the error.
struct ProbeResult {
    std::string model;
    std::string prompt;
    int runs_per_clip = 0;
    std::string before_load, after_load, final_mem;
    double load_ms = -1;
    std::vector<ClipResult> clips;
    std::string status = "ok";
};

std::string to_json(const ProbeResult& r) {
    std::string j = "{\n";
    j += "  \"model\": \"" + json_escape(r.model) + "\",\n";
    j += "  \"prompt\": \"" + json_escape(r.prompt) + "\",\n";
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
        j += "    {\"file\": \"" + json_escape(clip.file) +
             "\", \"bytes\": " + std::to_string(clip.bytes) + ", \"runs\": [";
        for (size_t i = 0; i < clip.runs.size(); ++i) {
            const RunTiming& t = clip.runs[i];
            snprintf(b, sizeof(b),
                     "%s{\"run_index\": %d, \"process_ms\": %.1f, \"generate_ms\": %.1f, "
                     "\"tokens\": %zu}",
                     i ? ", " : "", t.run_index, t.process_ms, t.generate_ms, t.tokens);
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

// One transcription of `wav`. Returns the decoded text of the full sequence.
std::string transcribe_once(OgaModel* model, OgaMultiModalProcessor* processor,
                            const std::string& prompt, const std::string& wav, RunTiming& t) {
    auto t0 = std::chrono::steady_clock::now();
    const void* data[] = {wav.data()};
    const size_t sizes[] = {wav.size()};
    OgaAudios* raw_audios = nullptr;
    oga_check(OgaLoadAudiosFromBuffers(data, sizes, 1, &raw_audios), "OgaLoadAudiosFromBuffers");
    OgaAudiosPtr audios(raw_audios);

    OgaNamedTensors* raw_inputs = nullptr;
    oga_check(OgaProcessorProcessAudios(processor, prompt.c_str(), audios.get(), &raw_inputs),
              "OgaProcessorProcessAudios");
    OgaNamedTensorsPtr inputs(raw_inputs);
    t.process_ms = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    OgaGeneratorParams* raw_params = nullptr;
    oga_check(OgaCreateGeneratorParams(model, &raw_params), "OgaCreateGeneratorParams");
    OgaGeneratorParamsPtr params(raw_params);
    oga_check(OgaGeneratorParamsSetSearchNumber(params.get(), "max_length", kMaxLength),
              "max_length");
    oga_check(OgaGeneratorParamsSetSearchBool(params.get(), "do_sample", false), "do_sample");

    OgaGenerator* raw_gen = nullptr;
    oga_check(OgaCreateGenerator(model, params.get(), &raw_gen), "OgaCreateGenerator");
    OgaGeneratorPtr gen(raw_gen);
    oga_check(OgaGenerator_SetInputs(gen.get(), inputs.get()), "OgaGenerator_SetInputs");
    while (!OgaGenerator_IsDone(gen.get()))
        oga_check(OgaGenerator_GenerateNextToken(gen.get()), "OgaGenerator_GenerateNextToken");
    t.generate_ms = ms_since(t0);

    t.tokens = OgaGenerator_GetSequenceCount(gen.get(), 0);
    const int32_t* seq = OgaGenerator_GetSequenceData(gen.get(), 0);
    const char* out = nullptr;
    oga_check(OgaProcessorDecode(processor, seq, t.tokens, &out), "OgaProcessorDecode");
    std::string text = out ? out : "";
    OgaDestroyString(out);
    return text;
}

void run_probe(ProbeResult& r) {
    r.model = read_local_text("asr_model.txt");
    if (r.model.empty())
        throw std::runtime_error("asr_model.txt is missing or empty");
    r.prompt = read_local_text_or("asr_prompt.txt", kDefaultPrompt);
    r.runs_per_clip = read_local_int_in("asr_runs.txt", 4, 1, 8);
    log_output("[xllama] asr: model " + r.model + ", runs " + std::to_string(r.runs_per_clip) +
               "\n");

    r.before_load = memory_fields();
    auto t0 = std::chrono::steady_clock::now();
    OgaModel* raw_model = nullptr;
    oga_check(OgaCreateModel(resolve_model_path(r.model).c_str(), &raw_model), "OgaCreateModel");
    OgaModelPtr model(raw_model);
    OgaMultiModalProcessor* raw_proc = nullptr;
    oga_check(OgaCreateMultiModalProcessor(model.get(), &raw_proc), "OgaCreateMultiModalProcessor");
    OgaMultiModalProcessorPtr processor(raw_proc);
    r.load_ms = ms_since(t0);
    r.after_load = memory_fields();
    log_output("[xllama] asr: model loaded in " + std::to_string(static_cast<int>(r.load_ms)) +
               " ms\n");

    for (int i = 0; i < kMaxClips; ++i) {
        const std::string name = "asr-clip" + std::to_string(i) + ".wav";
        const auto wav = read_local_binary(name);
        if (!wav)
            break;
        r.clips.push_back({name, wav->size(), {}, {}});
        ClipResult& clip = r.clips.back();
        for (int run = 0; run < r.runs_per_clip; ++run) {
            RunTiming t;
            t.run_index = run;
            clip.text = transcribe_once(model.get(), processor.get(), r.prompt, *wav, t);
            clip.runs.push_back(t);
            log_output("[xllama] asr: " + name + " run " + std::to_string(run) + " " +
                       std::to_string(static_cast<int>(t.process_ms + t.generate_ms)) + " ms\n");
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
