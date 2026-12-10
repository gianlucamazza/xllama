// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/autopilot.h"

#include "xllama/asr.h"
#include "xllama/benchmark_identity.h"
#include "xllama/dictation.h"

#include <algorithm>
#include <array>

namespace xllama {

namespace {

// Ops the driver implements. Adding one here without adding a branch to ApRun
// makes a script that validates and then fails at run time, so the two lists
// belong together; check-coherence.py asserts the documentation side.
constexpr std::array<const char*, 29> kOps = {"send",
                                              "new_chat",
                                              "load_chat",
                                              "set_model",
                                              "set_api",
                                              "api_token",
                                              "set_routing",
                                              "set_sampling",
                                              "set_kv_reuse",
                                              "set_taesd",
                                              "set_system_prompt",
                                              "wait_idle",
                                              "generate_image",
                                              "mark",
                                              "show_pane",
                                              "rate",
                                              "start_train",
                                              "train_status",
                                              "gpu_selftest",
                                              "dump_logits",
                                              "dump_dashboard",
                                              "focus",
                                              "press",
                                              "wait",
                                              "set_dictation",
                                              "dictate_wav",
                                              "dictate_hold",
                                              "dictate_discard",
                                              "quit"};

// Bottom-bar buttons focus/press drive, in bar order. The driver maps each
// name to the real Button; press goes through its automation peer, so the
// Click handler the pad runs is the one that runs.
constexpr std::array<const char*, 8> kBarTargets = {"settings", "new",     "history", "image",
                                                    "address",  "dictate", "run",     "cancel"};

// Panes show_pane can open. Each is a ContentDialog with an existing coroutine
// behind it; the op reuses those rather than rebuilding any UI.
constexpr std::array<const char*, 3> kPanes = {"settings", "history", "image"};

// The pane name is an ASCII keyword, so a byte-wise narrowing is enough and
// keeps this header-free of platform string helpers.
std::string wide_to_narrow_ascii(const std::wstring& w) {
    std::string s;
    s.reserve(w.size());
    for (wchar_t c : w)
        s.push_back(c < 128 ? static_cast<char>(c) : '?');
    return s;
}

std::string where(size_t i, const std::string& op) {
    return "action " + std::to_string(i) + " " + op + ": ";
}

} // namespace

bool autopilot_op_known(const std::string& op) {
    return std::find_if(kOps.begin(), kOps.end(), [&](const char* k) { return op == k; }) !=
           kOps.end();
}

bool autopilot_bar_target_known(const std::string& target, bool store_sku) {
    if (store_sku && (target == "image" || target == "address" || target == "dictate"))
        return false;
    return std::find_if(kBarTargets.begin(), kBarTargets.end(),
                        [&](const char* k) { return target == k; }) != kBarTargets.end();
}

bool validate_autopilot_script(const std::vector<AutopilotAction>& actions, bool store_sku,
                               std::string& err) {
    if (actions.empty()) {
        err = "empty 'actions'";
        return false;
    }

    for (size_t i = 0; i < actions.size(); ++i) {
        const AutopilotAction& a = actions[i];

        if (!autopilot_op_known(a.op)) {
            err = "action " + std::to_string(i) + ": unknown op '" + a.op + "'";
            return false;
        }

        if (a.op == "send" || a.op == "load_chat" || a.op == "set_model" ||
            a.op == "generate_image" || a.op == "dump_logits" || a.op == "rate" ||
            a.op == "set_dictation" || a.op == "dictate_wav") {
            // Every one of these carries its payload in the same slot, and an
            // empty one is never meaningful: an empty send generates from
            // nothing, an empty model name clears the selection, an empty chat
            // id cannot resolve to a file.
            if (a.arg.empty()) {
                err = where(i, a.op) + "missing or empty payload";
                return false;
            }
        }

        // Both rendez-vous ops need a label: the host matches it to decide which
        // state a screenshot belongs to, and waiting for one that never arrives
        // is a silent hang rather than an error.
        if ((a.op == "mark" || a.op == "show_pane") && a.label.empty()) {
            err = where(i, a.op) + "'label' is required";
            return false;
        }

        if (a.op == "show_pane") {
            const std::string pane = wide_to_narrow_ascii(a.arg);
            if (std::find_if(kPanes.begin(), kPanes.end(),
                             [&](const char* k) { return pane == k; }) == kPanes.end()) {
                err = where(i, a.op) + "'name' must be one of settings|history|image";
                return false;
            }
        }

        if (a.op == "set_routing" && (a.routing < 0 || a.routing > 2)) {
            err = where(i, a.op) + "'routing' must be 0..2";
            return false;
        }

        if (a.op == "set_sampling") {
            if (a.temperature < 0 && a.top_p < 0 && a.top_k < 0 && a.repetition_penalty < 0 &&
                a.n_predict < 0) {
                err = where(i, a.op) +
                      "no sampling key (temperature/top_p/top_k/repetition_penalty/n_predict)";
                return false;
            }
            // The others degrade safely downstream (temperature <= 0 falls back
            // to greedy, top_k <= 0 disables filtering, repetition_penalty <= 0
            // is skipped, n_predict is capped), but top_p outside (0, 1]
            // violates the GenAI contract.
            if (a.top_p >= 0 && !(a.top_p > 0.0 && a.top_p <= 1.0)) {
                err = where(i, a.op) + "'top_p' must be in (0, 1]";
                return false;
            }
        }

        // 'enabled' defaulting to false would make a missing key mean "disable",
        // so an op that silently did nothing would still be reported as applied.
        if ((a.op == "set_kv_reuse" || a.op == "set_taesd") && !a.has_enabled) {
            err = where(i, a.op) + "'enabled' is required";
            return false;
        }

        // Clearing the system prompt to "" is legitimate, so presence of the key
        // is what is required, not a non-empty value.
        if ((a.op == "set_system_prompt" || a.op == "dump_logits") && !a.has_text) {
            err = where(i, a.op) + "'text' is required";
            return false;
        }

        if (a.op == "set_api" && store_sku) {
            err = where(i, a.op) + "LAN API not available in Store SKU";
            return false;
        }

        // #1195: the Settings token buttons, by name.
        if (a.op == "api_token") {
            if (store_sku) {
                err = where(i, a.op) + "LAN API not available in Store SKU";
                return false;
            }
            if (a.arg != L"make" && a.arg != L"remove") {
                err = where(i, a.op) + "'name' must be make or remove";
                return false;
            }
        }

        if (a.op == "rate" && store_sku) {
            err = where(i, a.op) + "feedback not available in Store SKU";
            return false;
        }

        // GUI dictation (ADR 0016 §7). The Store package declares no
        // microphone, so neither op exists there.
        const bool mic_op = a.op == "dictate_hold" || a.op == "dictate_discard";
        if ((a.op == "set_dictation" || a.op == "dictate_wav" || mic_op) && store_sku) {
            err = where(i, a.op) + "dictation not available in Store SKU";
            return false;
        }
        // No default language: the script names one, and only a Whisper code
        // can be transcribed.
        if (a.op == "set_dictation" && !asr::is_whisper_language(a.language)) {
            err = where(i, a.op) + "'language' must be a Whisper language code";
            return false;
        }
        // The live-microphone ops record for a stated time: no default, since
        // a missing key would otherwise mean a tap.
        if (mic_op &&
            (!a.has_hold_ms || a.hold_ms < kDictateHoldMinMs || a.hold_ms > kDictateHoldMaxMs)) {
            err = where(i, a.op) + "'hold_ms' must be " + std::to_string(kDictateHoldMinMs) + ".." +
                  std::to_string(kDictateHoldMaxMs);
            return false;
        }
        if (a.has_hold_ms && !mic_op) {
            err = where(i, a.op) + "'hold_ms' is only read by dictate_hold and dictate_discard";
            return false;
        }
        if (a.has_language && a.op != "set_dictation") {
            err = where(i, a.op) + "'language' is only read by set_dictation";
            return false;
        }
        // The clip is read from LocalState by name; a path could reach
        // anywhere the app can read.
        if (a.op == "dictate_wav" && !a.arg.empty() && !is_dictation_clip_name(a.arg)) {
            err = where(i, a.op) + "'name' must be a LocalState file name ending in .wav";
            return false;
        }

        // The declaration labels the selftest rows (benchmark_identity.h). A
        // value that is not a SKU name would label them xbox-unknown without a
        // word, and on any other op nothing reads it: both are script errors.
        if (a.has_hardware) {
            if (a.op != "gpu_selftest") {
                err = where(i, a.op) + "'hardware' is only read by gpu_selftest";
                return false;
            }
            if (!is_benchmark_hardware(a.hardware)) {
                err = where(i, a.op) + "'hardware' must be xbox-series-s or xbox-series-x";
                return false;
            }
        }

        if ((a.op == "focus" || a.op == "press") &&
            !autopilot_bar_target_known(a.target, store_sku)) {
            err = where(i, a.op) + "unknown target '" + a.target + "'";
            return false;
        }
        if (!a.target.empty() && a.op != "focus" && a.op != "press") {
            err = where(i, a.op) + "'target' is only read by focus and press";
            return false;
        }

        if (a.op == "wait" && (a.wait_seconds < 1 || a.wait_seconds > kAutopilotMaxWaitSeconds)) {
            err =
                where(i, a.op) + "'seconds' must be 1.." + std::to_string(kAutopilotMaxWaitSeconds);
            return false;
        }

        if (a.op == "generate_image" && a.steps < 1) {
            err = where(i, a.op) + "'steps' must be >= 1";
            return false;
        }

        if (a.timeout.count() < 0) {
            err = where(i, a.op) + "'timeout_s' must not be negative";
            return false;
        }
    }
    return true;
}

} // namespace xllama
