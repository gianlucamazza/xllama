// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// mic-capture.h — microphone capture through AudioGraph (speech-to-text P3).
//
// One recorder serves the mic.flag probe and, next, GUI dictation: it opens
// an AudioGraph in the speech category with an input node on the chosen
// device (empty id: the system default endpoint, see xllama/mic_select.h),
// keeps the captured frames in memory only, at most audio::kAsrMaxSeconds of
// them, and hands them back as audio::Pcm for audio::prepare_asr_input. The
// device rule (default unless pinned, fall back and say so) is decided in
// xllama/mic_select.h; this file only talks to WinRT.
//
// Blocking: open() waits on WinRT async operations, so it must not run on the
// UI thread. The frame handler runs on the audio engine thread and never
// throws across it (a throw there ends the process).
#pragma once

#include "xllama/audio_pcm.h"
#include "xllama/mic_select.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xllama::bridge {

// The longest wait on one WinRT call while opening or listing a device. A
// call that waits on a consent prompt nobody can answer (a headless process
// shows no UI) comes back as status "Timeout" instead of hanging the caller.
inline constexpr std::chrono::milliseconds kMicCallLimit{10000};

// Every capture device the system lists, with the current default marked.
// Empty when enumeration fails, times out or nothing is attached; |status|,
// when given, says which: "ok", "Timeout" or "error".
std::vector<CaptureDevice> list_capture_devices(std::string* status = nullptr);

// Microphone consent from the app window. A headless probe has no window, so
// the system cannot ask the user, and an app with no recorded consent gets
// AccessDenied (Series S, 1.12.0.3462; App privacy cannot be changed in
// Developer Mode). This opens a MediaCapture audio session from the UI thread,
// which raises the system prompt the user answers with the pad, and hands
// |done| the outcome on the UI thread: "Allowed", "Denied", "NoDevice" or
// "error 0x...". GUI dictation asks this way on first use. Call on the UI
// thread; it returns at once and finishes asynchronously.
using MicConsentDone = std::function<void(const std::string& outcome)>;
void request_mic_consent(MicConsentDone done);

// The same request for a console check: when LocalState\mic-consent.flag is
// present (consumed), request_mic_consent runs and the outcome goes to
// mic-consent-result.txt, the outcome on the first line, then the recorded
// access (mic_capability_access) before and after the request on the second.
// Call on the UI thread.
void start_mic_consent_if_requested();

// AppCapability("microphone").CheckAccess() by name: the consent the system has
// recorded for this package. "Allowed", "DeniedByUser", "DeniedBySystem",
// "UserPromptRequired" or "NotDeclaredByApp"; "Unsupported" when the type is
// absent, "error 0x..." when the call throws. Does not prompt.
std::string mic_capability_access();

struct MicOpenResult {
    // AudioGraphCreationStatus and AudioDeviceNodeCreationStatus by name, or
    // "Timeout" when the call did not finish within kMicCallLimit.
    std::string graph_status = "not-attempted";
    std::string input_status = "not-attempted";
    std::uint32_t sample_rate = 0;
    std::uint32_t channels = 0;
    bool ok() const {
        return input_status == "Success";
    }
};

class MicRecorder {
  public:
    MicRecorder();
    ~MicRecorder();
    MicRecorder(const MicRecorder&) = delete;
    MicRecorder& operator=(const MicRecorder&) = delete;

    // Opens the graph and an input node on |device_id| (empty: the system
    // default endpoint). Statuses come back by name: AccessDenied (the sandbox
    // refused) and DeviceNotAvailable (nothing attached) are different answers.
    // A call past kMicCallLimit is cancelled and reported as "Timeout".
    // Throws winrt::hresult_error on an unexpected WinRT failure.
    MicOpenResult open(const std::string& device_id);

    // Start and stop capturing; frames past kAsrMaxSeconds are dropped.
    void start();
    void stop();

    // The interleaved float samples captured since open(), moved out.
    audio::Pcm take();

    // Over every captured sample so far: count, RMS and peak (-1 before any).
    std::uint64_t samples() const;
    double rms() const;
    double peak() const;
    // RMS of the most recent audio quantum, for a level meter.
    float level() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace xllama::bridge
