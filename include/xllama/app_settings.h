// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The app's persisted settings (LocalState\settings.json): one model, one
// parser and one writer, WinRT-free and host-tested. MainPage only binds it to
// the UI.
//
// The previous hand-written reader skipped unknown keys up to the next
// whitespace (an unknown string value with spaces, or a nested object,
// desynchronised it), parsed numbers with stoi/stof unguarded (a corrupt file
// threw out of page init) and applied no range; the writer rounded floats to
// two decimals. Here every field is validated on its own: a missing, mistyped
// or out-of-range value takes that field's default, unknown keys are ignored
// at any depth, and malformed JSON yields the defaults plus an error to log.
//
// Sampling holds only the values the user chose: an unset field inherits the
// model's value, then the global default (model_sampling.h, the "user" layer).
// Files before schema 2 wrote all four values whether chosen or not; a value
// equal to the old global default reads back unset, so it inherits.
#pragma once

#include "xllama/chat_prompt.h"      // kDefaultSystemPrompt
#include "xllama/inference_params.h" // kDefaultNPredict
#include "xllama/model_sampling.h"
#include "xllama/reasoning_budget.h" // kReasoningBudgetOff
#include "xllama/sampling.h"         // sampling_defaults

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// Ranges the Settings dialog offers and settings.json must respect. The
// dialog builds its sliders from these, so the two cannot drift.
namespace settings_limits {
inline constexpr float kTemperatureMin = 0.0f;
inline constexpr float kTemperatureMax = 2.0f;
inline constexpr float kTopPMin = 0.0f;
inline constexpr float kTopPMax = 1.0f;
inline constexpr float kRepetitionPenaltyMin = 1.0f;
inline constexpr float kRepetitionPenaltyMax = 2.0f;
inline constexpr int kTopKMin = 1;
inline constexpr int kTopKMax = 200;
inline constexpr int kNPredictMin = 16;
inline constexpr int kNPredictMax = 2048;
// Reasoning budget (#680, reasoning_budget.h): kReasoningBudgetOff (-1) or
// 0..kReasoningBudgetMax tokens, below the largest reply limit.
inline constexpr int kReasoningBudgetMax = kNPredictMax - kNPredictMin;
inline constexpr int kRoutingMin = 0; // RoutingMode::CpuOnly
inline constexpr int kRoutingMax = 2; // RoutingMode::Auto
} // namespace settings_limits

inline constexpr const char kDefaultGpuModel[] = "smollm2-360m-dml-fp16-v2";
inline constexpr const char kSettingsFileName[] = "settings.json";
// Written as "schema"; 2 = sampling holds only the user's own values.
inline constexpr int kAppSettingsSchema = 2;

struct AppSettings {
    std::string system_prompt = kDefaultSystemPrompt;
    std::string model; // UTF-8 catalogue id; empty = not chosen (caller falls back)
    bool kv_reuse = true;
    bool debug_dashboard = false;
    int routing = 0; // RoutingMode as int
    std::string gpu_model = kDefaultGpuModel;
    bool diffuse_taesd_vae = false;
    std::uint32_t diffuse_seed = 0; // 0 = choose a random seed per image
    // Train on my feedback also takes samples sent over the LAN API, and samples
    // of no recorded origin. Off: samples rated on the pad only.
    bool train_on_lan_samples = false;
    SamplingOverrides sampling; // the user's own values; unset = the model's
    int n_predict = kDefaultNPredict;
    // sampling.reasoning_budget in settings.json (#680): the most tokens a
    // thinking model spends in <think> per chat turn before the app closes the
    // block; -1 = no budget (the default). It counts inside n_predict and
    // applies only to a turn that reasons on the llama.cpp backend
    // (chat_reasoning_budget).
    int reasoning_budget = kReasoningBudgetOff;
    // GUI dictation (ADR 0016 §7). No default language or model: both stay
    // empty until the first dictation's setup dialog, or Settings, picks them.
    // The language is a Whisper code (asr::whisper_languages); any other value
    // is rejected and reads back empty. The model is a catalogue id.
    std::string dictation_language;
    std::string dictation_model;
    // DeviceInformation id of a pinned microphone; empty = the system default
    // (mic_select.h).
    std::string dictation_device;

    bool operator==(const AppSettings& o) const;
};

struct AppSettingsLoad {
    AppSettings settings;
    // Non-empty when the text is not a JSON object: every field is default.
    std::string error;
    // Keys present but rejected (wrong type or out of range), so they took the
    // default, e.g. "sampling.top_k". For the log, not for the user.
    std::vector<std::string> rejected;
};

AppSettingsLoad parse_app_settings(std::string_view json);

// The chat model the app has selected: settings.json "model", else the
// LocalState model.txt knob; empty when neither names one. |settings_json| is
// nullopt when settings.json is absent. LoadSettings starts the app from it, and
// DELETE /api/delete reads it to refuse that model (trained_model.h).
std::string selected_model_id(const std::optional<std::string>& settings_json,
                              const std::string& model_txt);

// Pretty-printed JSON object with a trailing newline. Floats are written with
// the shortest text that reads back as the same float.
std::string format_app_settings(const AppSettings& s);

} // namespace xllama
