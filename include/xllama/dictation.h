// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// GUI push-to-talk dictation (speech-to-text P3, ADR 0016 §7): the decisions
// the UWP page makes around a transcription, kept WinRT-free so they are
// host-tested. The capture is uwp/mic-capture.h, the device rule
// xllama/mic_select.h, the transcription the shared bridge helper over
// xllama/asr.h.
//
// Contract:
//  - No default language or model. Both come from settings.json, set by the
//    first dictation's setup dialog or by Settings; until both are set,
//    dictation opens that dialog instead of recording.
//  - The transcript is inserted at the prompt box's caret and never sent.
//  - Audio stays in memory: nothing here, nor the page, writes it anywhere.
#pragma once

#include "xllama/asr.h"
#include "xllama/catalogue.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// Both choices are made and the language is one Whisper knows.
bool dictation_configured(std::string_view language, std::string_view model);

// The catalogue entries the setup dialog and Settings offer: role
// "transcription" with something the app can download, in catalogue order.
std::vector<const ManifestEntry*> transcription_models(const std::vector<ManifestEntry>& entries);

// One line of the dictation model choice: the display name, the download size
// and the measured working-set headroom the model adds while it transcribes
// (ManifestEntry::headroom_mb), e.g.
// "Whisper base (CPU · speech-to-text) · ~397 MB · ~650 MB of memory while
// transcribing".
std::wstring format_transcription_choice_label(const ManifestEntry& e);

// The prompt box after inserting a transcript at the caret. |caret| and
// |selection| are UTF-16 indexes as TextBox reports them; a selection is
// replaced, as typing would. A space separates the transcript from a word
// directly before or after it. An empty (all-blank) transcript changes nothing.
struct DictationInsert {
    std::wstring text;
    std::size_t caret = 0; // just past the inserted transcript
};
DictationInsert insert_dictation(const std::wstring& text, std::size_t caret, std::size_t selection,
                                 const std::wstring& transcript);

// What one dictation came to, from the transcript the shared helper returned.
enum class DictationResult {
    Text,     // text to insert
    NoSpeech, // the audio held no speech, or the model heard none
    TooLong,  // longer than audio::kAsrMaxSeconds (a WAV clip; the mic stops there)
    TimedOut, // the run passed its budget and was ended
    Failed,   // a refused request or an error; detail says which
};

struct DictationOutcome {
    DictationResult result = DictationResult::Failed;
    std::string text;   // Text only
    std::string detail; // Failed only
};

DictationOutcome dictation_outcome(const asr::Transcript& transcript);

// "text", "no speech", "too long", "timed out", "failed": the log line's and
// the autopilot receipt's name for a result.
const char* dictation_result_name(DictationResult result);

// The status line for an outcome other than Text.
std::wstring dictation_status(const DictationOutcome& outcome);

// The status line when the recorded microphone consent blocks dictation, from
// mic_capability_access() by name; nullopt when recording may go ahead
// (Allowed, or a prompt the app can raise). In Developer Mode a refusal cannot
// be changed in App privacy: reinstalling the package resets it.
std::optional<std::wstring> mic_access_refusal(std::string_view access);

// The status line for a MicRecorder::open that failed, from its statuses by
// name (AccessDenied and DeviceNotAvailable are different answers).
// |capture_device_listed| says whether the system still lists a capture
// device: a muted headset microphone opens as DeviceNotAvailable while the
// headset is listed, so the line must not say that no microphone is connected.
std::wstring mic_open_failure(std::string_view graph_status, std::string_view input_status,
                              bool capture_device_listed);

// "Listening 3 s ▮▮▮▯▯ — release X to finish" (hold) or "... press A to
// finish" (button): whole seconds and the last quantum's RMS level as five
// bars.
std::wstring format_recording_status(double seconds, float level, bool hold);

// A LocalState file name an autopilot dictate_wav may read: a plain name (no
// directory, no "..") ending in ".wav".
bool is_dictation_clip_name(std::wstring_view name);

} // namespace xllama
