// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The autopilot script contract: what a valid action list is, checked before
// any of it runs.
//
// The driver itself (MainPageController::ApRun) can only live on UWP — it
// dispatches to XAML on the UI thread. The *contract* does not need XAML, and
// keeping it here makes it host-testable, which is the only way this subsystem
// gets tested at all: every console gate is scripted through it.
#pragma once

#include "xllama/api_port.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace xllama {

// One parsed autopilot action. Filled by the JSON parser on the UWP side; kept
// WinRT-free so validation and tests need neither XAML nor a console.
struct AutopilotAction {
    std::string op; // send|new_chat|load_chat|set_model|set_api|api_token|set_routing|set_sampling|
                    // set_kv_reuse|set_taesd|set_system_prompt|wait_idle|generate_image|
                    // mark|show_pane|rate|start_train|train_status|gpu_selftest|dump_logits|
                    // dump_dashboard|focus|press|wait|set_dictation|dictate_wav|
                    // dictate_hold|dictate_discard|quit
    std::wstring arg; // text / id / model, pane or start_train name / image prompt / rate label /
                      // dictation model / LocalState WAV name
    // The name the host waits for at a rendez-vous, kept in its own slot rather
    // than sharing `arg`. show_pane carries BOTH a pane name and a label, and
    // the parser's single payload slot fills from the first key it finds with
    // "name" ahead of "label" — so sharing would have dropped the label in
    // silence and left the host waiting for a mark that never matched.
    std::wstring label; // mark / show_pane
    // focus / press: a bottom-bar button by name (autopilot_bar_target_known).
    // Its own slot: the payload loop would otherwise take "text" or "name".
    std::string target;
    int wait_seconds{-1}; // wait: plain sleep; -1 = key missing
    // gpu_selftest: the operator's hardware declaration, the one d3d12be.flag
    // carries for the headless selftest (benchmark_identity.h). Absent, the
    // rows are labelled xbox-unknown.
    std::string hardware;
    bool has_hardware{false}; // 'hardware' was present: a value that is not a
                              // SKU name is refused, not read as "undeclared"
    // set_dictation: the Whisper language GUI dictation transcribes in. Only
    // set_dictation reads it, so it is refused on any other op.
    std::string language;
    bool has_language{false};
    // dictate_hold / dictate_discard: how long the microphone records before
    // X is released (or B pressed), in [kDictateHoldMinMs, kDictateHoldMaxMs].
    int hold_ms{0};
    bool has_hold_ms{false};
    int steps{1}; // generate_image (diffusion/request.h contract)
    std::uint32_t seed{42};
    bool enabled{false};            // set_api / set_kv_reuse / set_taesd
    bool has_enabled{false};        // 'enabled' was present (set_kv_reuse and set_taesd
                                    // require it: the default would silently mean "disable")
    bool has_text{false};           // 'text' was present (set_system_prompt/dump_logits require it;
                                    // clearing the prompt to "" is a legitimate value)
    int port{api::kDefaultApiPort}; // set_api
    int routing{-1};                // set_routing (0=CPU, 1=GPU, 2=auto)
    double temperature{-1};         // set_sampling; negative = leave unchanged
    double top_p{-1};               //
    int top_k{-1};                  //
    double repetition_penalty{-1};  //
    int n_predict{-1};              //
    std::chrono::seconds timeout{0}; // 0 = per-op default
};

// `wait` sleeps at most this long per action. A screenshot run needs about
// the 30 s reveal window plus margin; anything longer is a stuck script.
inline constexpr int kAutopilotMaxWaitSeconds = 120;

// Bottom-bar buttons focus/press can name: settings|new|history|image|address|
// dictate|run|cancel, in bar order. image, address and dictate do not exist in
// the Store SKU (dictate also needs an ORT build; the driver reports a missing
// button at run time).
bool autopilot_bar_target_known(const std::string& target, bool store_sku);
// The bounds of hold_ms. Below 200 ms a press is a tap, not speech; above
// 25 s the recording would run into the 30 s cap (audio::kAsrMaxSeconds),
// which ends it without the release the op exists to test.
inline constexpr int kDictateHoldMinMs = 200;
inline constexpr int kDictateHoldMaxMs = 25000;

// Every op the driver implements. Also the list check-coherence.py holds the
// documentation side of.
bool autopilot_op_known(const std::string& op);

// Check the whole list before the first action runs. Returns false + err.
//
// Why up front rather than per action, which is where these checks used to
// live: the driver mutates real, persistent state — settings.json, the chats
// folder, the selected model. A bad op name or an out-of-range value in action
// 7 was previously discovered after actions 0..6 had already been applied, so a
// typo in a gate script left the console in a half-scripted state and reported
// a failure that reads exactly like a product failure. Nothing here touches the
// device, so there is no reason to find out late.
//
// |store_sku| exists because set_api, rate (no feedback buttons) and the
// dictation ops (the Store package declares no microphone) are rejected in the
// Store SKU, and taking it as a parameter rather than reading a macro is what
// makes both branches testable on the host.
//
// Runtime conditions stay in the driver on purpose: whether a chat file exists,
// whether a port binds, whether the UI is busy. Those are not properties of the
// script.
bool validate_autopilot_script(const std::vector<AutopilotAction>& actions, bool store_sku,
                               std::string& err);

} // namespace xllama
