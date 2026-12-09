// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/dictation.h"

#include "xllama/audio_pcm.h"
#include "xllama/model_recommendation.h"
#include "xllama/routing_policy.h"
#include "xllama/utf8_utils.h"

#include <algorithm>
#include <cmath>
#include <cwctype>

namespace xllama {

namespace {

bool is_blank(wchar_t c) {
    return std::iswspace(static_cast<wint_t>(c)) != 0;
}

} // namespace

bool dictation_configured(std::string_view language, std::string_view model) {
    return !model.empty() && asr::is_whisper_language(language);
}

std::vector<const ManifestEntry*> transcription_models(const std::vector<ManifestEntry>& entries) {
    std::vector<const ManifestEntry*> out;
    for (const ManifestEntry& e : entries) {
        if (e.hf_base_url.empty() || e.files.empty())
            continue; // nothing the app can download
        if (role_is_transcription(wstring_to_utf8(e.role)))
            out.push_back(&e);
    }
    return out;
}

std::wstring format_transcription_choice_label(const ManifestEntry& e) {
    static const std::wstring sep = L" · ";
    std::wstring out = e.display.empty() ? e.name : e.display;
    const std::wstring size = format_download_size(catalogue_entry_bytes(e));
    if (!size.empty())
        out += sep + size;
    if (e.headroom_mb > 0)
        out += sep + L"~" + std::to_wstring(e.headroom_mb) + L" MB of memory while transcribing";
    return out;
}

DictationInsert insert_dictation(const std::wstring& text, std::size_t caret, std::size_t selection,
                                 const std::wstring& transcript) {
    const std::size_t start = std::min(caret, text.size());
    const std::size_t end = start + std::min(selection, text.size() - start);
    std::size_t first = 0;
    std::size_t last = transcript.size();
    while (first < last && is_blank(transcript[first]))
        ++first;
    while (last > first && is_blank(transcript[last - 1]))
        --last;
    if (first == last)
        return {text, start};

    std::wstring piece = transcript.substr(first, last - first);
    if (start > 0 && !is_blank(text[start - 1]))
        piece.insert(piece.begin(), L' ');
    std::size_t caret_after = start + piece.size();
    if (end < text.size() && !is_blank(text[end])) {
        piece.push_back(L' ');
        ++caret_after; // past the separator, ready for the next word
    }
    DictationInsert out;
    out.text = text.substr(0, start) + piece + text.substr(end);
    out.caret = caret_after;
    return out;
}

DictationOutcome dictation_outcome(const asr::Transcript& transcript) {
    DictationOutcome out;
    if (transcript.error == asr::RequestError::InvalidLanguage) {
        out.result = DictationResult::Failed;
        out.detail = "the dictation language is not a Whisper language";
        return out;
    }
    if (transcript.error == asr::RequestError::SpecialTokenInHint) {
        out.result = DictationResult::Failed;
        out.detail = "the vocabulary hint contains a special token";
        return out;
    }
    if (transcript.timed_out) {
        out.result = DictationResult::TimedOut;
        return out;
    }
    if (!transcript.ran_model || transcript.text.empty()) {
        out.result = DictationResult::NoSpeech;
        return out;
    }
    out.result = DictationResult::Text;
    out.text = transcript.text;
    return out;
}

const char* dictation_result_name(DictationResult result) {
    switch (result) {
    case DictationResult::Text:
        return "text";
    case DictationResult::NoSpeech:
        return "no speech";
    case DictationResult::TooLong:
        return "too long";
    case DictationResult::TimedOut:
        return "timed out";
    case DictationResult::Failed:
        return "failed";
    }
    return "unknown";
}

std::wstring dictation_status(const DictationOutcome& outcome) {
    switch (outcome.result) {
    case DictationResult::Text:
        return L"Dictation added to the prompt. Edit it, then press Run to send.";
    case DictationResult::NoSpeech:
        return L"No speech heard. Hold X and speak, or check the microphone in Settings.";
    case DictationResult::TooLong: {
        const int max_s = static_cast<int>(audio::kAsrMaxSeconds);
        return L"Dictation is limited to " + std::to_wstring(max_s) + L" seconds of audio.";
    }
    case DictationResult::TimedOut:
        return L"Transcription took too long and was stopped. Try a shorter phrase.";
    case DictationResult::Failed:
        break;
    }
    return L"Dictation failed: " +
           utf8_to_wstring(outcome.detail.empty() ? std::string("see xllama.log") : outcome.detail);
}

std::optional<std::wstring> mic_access_refusal(std::string_view access) {
    if (access == "DeniedByUser")
        return std::wstring(L"Microphone access was denied for xllama. In Developer Mode it "
                            L"cannot be changed in Settings: reinstalling the app asks again.");
    if (access == "DeniedBySystem")
        return std::wstring(L"Microphone access is turned off for apps on this console "
                            L"(system privacy settings).");
    if (access == "NotDeclaredByApp")
        return std::wstring(L"This build of xllama does not declare the microphone.");
    return std::nullopt;
}

std::wstring mic_open_failure(std::string_view graph_status, std::string_view input_status,
                              bool capture_device_listed) {
    if (input_status == "AccessDenied")
        return L"Microphone access denied. Reinstalling the app asks again.";
    if (input_status == "DeviceNotAvailable" || graph_status == "DeviceNotAvailable") {
        if (capture_device_listed)
            return L"The microphone is not available. If the headset microphone is muted, "
                   L"unmute it, then try again.";
        return L"No microphone found. Connect a headset or a USB microphone and try again.";
    }
    if (input_status == "Timeout" || graph_status == "Timeout")
        return L"The microphone did not respond. Try again.";
    return L"Cannot open the microphone (" +
           utf8_to_wstring(
               std::string(input_status == "not-attempted" ? graph_status : input_status)) +
           L").";
}

std::wstring format_recording_status(double seconds, float level, bool hold) {
    // Five bars over -60..-10 dBFS: quiet room noise shows none, normal speech
    // into a headset fills most of them.
    int bars = 0;
    if (level > 0.0f) {
        const double db = 20.0 * std::log10(static_cast<double>(level));
        bars = static_cast<int>(std::clamp((db + 60.0) / 10.0, 0.0, 5.0));
    }
    std::wstring meter;
    for (int i = 0; i < 5; ++i)
        meter += i < bars ? L'▮' : L'▯';
    const int whole = seconds > 0 ? static_cast<int>(seconds) : 0;
    return L"Listening " + std::to_wstring(whole) + L" s " + meter +
           (hold ? L" — release X to finish" : L" — press A to finish, B to discard");
}

bool is_dictation_clip_name(std::wstring_view name) {
    constexpr std::wstring_view ext = L".wav";
    if (name.size() <= ext.size())
        return false;
    if (name.find_first_of(L"\\/:") != std::wstring_view::npos)
        return false;
    if (name.find(L"..") != std::wstring_view::npos)
        return false;
    std::wstring tail(name.substr(name.size() - ext.size()));
    std::transform(tail.begin(), tail.end(), tail.begin(),
                   [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
    return tail == ext;
}

} // namespace xllama
