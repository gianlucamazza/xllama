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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xllama::bridge {

// Every capture device the system lists, with the current default marked.
// Empty when enumeration fails or nothing is attached.
std::vector<CaptureDevice> list_capture_devices();

struct MicOpenResult {
    std::string graph_status = "not-attempted"; // AudioGraphCreationStatus, by name
    std::string input_status = "not-attempted"; // AudioDeviceNodeCreationStatus, by name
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
