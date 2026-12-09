// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// GUI dictation decisions (xllama/dictation.h): what the page does around a
// transcription, without a console or a microphone.

#include "xllama/dictation.h"

#include "xllama/catalogue.h"

#include <doctest/doctest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using xllama::DictationResult;

namespace {

xllama::ManifestEntry entry(const wchar_t* name, const wchar_t* role, int headroom = 0) {
    xllama::ManifestEntry e;
    e.name = name;
    e.display = std::wstring(name) + L" display";
    e.role = role;
    e.hf_base_url = L"https://example.invalid/models";
    e.files.push_back({L"encoder.onnx", L"remote-encoder.onnx", 95000000});
    e.headroom_mb = headroom;
    return e;
}

} // namespace

TEST_CASE("dictation: configured needs a Whisper language and a model, no defaults") {
    CHECK_FALSE(xllama::dictation_configured("", ""));
    CHECK_FALSE(xllama::dictation_configured("it", ""));
    CHECK_FALSE(xllama::dictation_configured("", "whisper-base-cpu-fp32"));
    CHECK_FALSE(xllama::dictation_configured("italian", "whisper-base-cpu-fp32"));
    CHECK(xllama::dictation_configured("it", "whisper-base-cpu-fp32"));
    CHECK(xllama::dictation_configured("haw", "whisper-small-dml-fp16"));
}

TEST_CASE("dictation: the model choice lists downloadable transcription entries only") {
    std::vector<xllama::ManifestEntry> entries = {
        entry(L"chat", L""),
        entry(L"whisper-base", L"transcription", 650),
        entry(L"embed", L"embedding"),
        entry(L"whisper-small", L"transcription", 1150),
    };
    xllama::ManifestEntry local_only = entry(L"whisper-local", L"transcription");
    local_only.hf_base_url.clear();
    entries.push_back(local_only);

    const auto models = xllama::transcription_models(entries);
    REQUIRE(models.size() == 2);
    CHECK(models[0]->name == L"whisper-base");
    CHECK(models[1]->name == L"whisper-small");

    CHECK(xllama::format_transcription_choice_label(*models[0]) ==
          L"whisper-base display · ~95 MB · ~650 MB of memory while transcribing");
    // An unmeasured headroom says nothing rather than a number nobody measured.
    xllama::ManifestEntry unmeasured = entry(L"w", L"transcription", 0);
    CHECK(xllama::format_transcription_choice_label(unmeasured) == L"w display · ~95 MB");
}

TEST_CASE("dictation: the shipped catalogue offers its Whisper models") {
    std::ifstream in(MANIFEST_JSON_PATH, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    std::vector<std::string> skipped;
    const auto catalogue = xllama::parse_catalogue(ss.str(), &skipped);
    REQUIRE(skipped.empty());
    const auto models = xllama::transcription_models(catalogue);
    CHECK(models.size() >= 2);
    for (const auto* e : models)
        CHECK_MESSAGE(e->headroom_mb > 0, "a transcription model without a measured headroom");
}

TEST_CASE("dictation: the transcript goes in at the caret with separating spaces") {
    using xllama::insert_dictation;
    // Empty box.
    auto r = insert_dictation(L"", 0, 0, L" Hello there.");
    CHECK(r.text == L"Hello there.");
    CHECK(r.caret == 12);
    // After a word: a space first.
    r = insert_dictation(L"Say", 3, 0, L"hello");
    CHECK(r.text == L"Say hello");
    CHECK(r.caret == 9);
    // After a space: none added.
    r = insert_dictation(L"Say ", 4, 0, L"hello");
    CHECK(r.text == L"Say hello");
    // Before a word: a space after, and the caret past it.
    r = insert_dictation(L"world", 0, 0, L"hello");
    CHECK(r.text == L"hello world");
    CHECK(r.caret == 6);
    // In the middle of two words.
    r = insert_dictation(L"ab", 1, 0, L"X");
    CHECK(r.text == L"a X b");
    CHECK(r.caret == 4);
    // A selection is replaced.
    r = insert_dictation(L"one two three", 4, 3, L"2");
    CHECK(r.text == L"one 2 three");
    CHECK(r.caret == 5);
    // A caret past the end is clamped.
    r = insert_dictation(L"hi", 99, 5, L"there");
    CHECK(r.text == L"hi there");
    // Nothing to insert: the box is unchanged.
    r = insert_dictation(L"keep", 2, 0, L"  \n");
    CHECK(r.text == L"keep");
    CHECK(r.caret == 2);
}

TEST_CASE("dictation: outcome from the transcript") {
    xllama::asr::Transcript t;
    CHECK(xllama::dictation_outcome(t).result == DictationResult::NoSpeech); // no model run

    t.ran_model = true;
    CHECK(xllama::dictation_outcome(t).result == DictationResult::NoSpeech); // nothing heard

    t.text = "ciao a tutti";
    auto o = xllama::dictation_outcome(t);
    CHECK(o.result == DictationResult::Text);
    CHECK(o.text == "ciao a tutti");

    t.timed_out = true;
    t.text.clear();
    CHECK(xllama::dictation_outcome(t).result == DictationResult::TimedOut);

    xllama::asr::Transcript refused;
    refused.error = xllama::asr::RequestError::InvalidLanguage;
    o = xllama::dictation_outcome(refused);
    CHECK(o.result == DictationResult::Failed);
    CHECK_FALSE(o.detail.empty());
    CHECK(xllama::dictation_status(o).find(L"Whisper language") != std::wstring::npos);
}

TEST_CASE("dictation: every non-text outcome has its own status line") {
    std::vector<std::wstring> seen;
    for (auto r : {DictationResult::NoSpeech, DictationResult::TooLong, DictationResult::TimedOut,
                   DictationResult::Failed}) {
        xllama::DictationOutcome o;
        o.result = r;
        const std::wstring s = xllama::dictation_status(o);
        CHECK_FALSE(s.empty());
        for (const auto& prev : seen)
            CHECK(prev != s);
        seen.push_back(s);
    }
}

TEST_CASE("dictation: recorded consent that blocks the microphone is named") {
    CHECK_FALSE(xllama::mic_access_refusal("Allowed"));
    CHECK_FALSE(xllama::mic_access_refusal("UserPromptRequired")); // the app asks
    CHECK_FALSE(xllama::mic_access_refusal("Unsupported"));        // open() answers instead
    const auto user = xllama::mic_access_refusal("DeniedByUser");
    const auto system = xllama::mic_access_refusal("DeniedBySystem");
    REQUIRE(user);
    REQUIRE(system);
    CHECK(*user != *system);
    CHECK(user->find(L"reinstall") != std::wstring::npos);
}

TEST_CASE("dictation: a failed open says whether it was access or the device") {
    const auto denied = xllama::mic_open_failure("Success", "AccessDenied", true);
    const auto none = xllama::mic_open_failure("Success", "DeviceNotAvailable", false);
    const auto no_graph = xllama::mic_open_failure("DeviceNotAvailable", "not-attempted", false);
    CHECK(denied.find(L"denied") != std::wstring::npos);
    CHECK(none.find(L"No microphone") != std::wstring::npos);
    CHECK(no_graph == none);
    CHECK(xllama::mic_open_failure("Success", "Timeout", true).find(L"respond") !=
          std::wstring::npos);
    CHECK(
        xllama::mic_open_failure("UnknownFailure", "not-attempted", true).find(L"UnknownFailure") !=
        std::wstring::npos);
}

TEST_CASE("dictation: a listed microphone that will not open is not called missing (#1139)") {
    // A muted headset microphone opens as DeviceNotAvailable while the system
    // still lists the headset (Series S, 1.12.0.3644).
    const auto muted = xllama::mic_open_failure("Success", "DeviceNotAvailable", true);
    CHECK(muted.find(L"No microphone") == std::wstring::npos);
    CHECK(muted.find(L"muted") != std::wstring::npos);
    CHECK(xllama::mic_open_failure("DeviceNotAvailable", "not-attempted", true) == muted);
    // Nothing listed: the line still says to connect one.
    CHECK(xllama::mic_open_failure("Success", "DeviceNotAvailable", false)
              .find(L"Connect a headset") != std::wstring::npos);
}

TEST_CASE("dictation: recording status shows whole seconds, a meter and how to finish") {
    const auto silent = xllama::format_recording_status(2.7, 0.0f, true);
    CHECK(silent.find(L"Listening 2 s") == 0);
    CHECK(silent.find(L"▮") == std::wstring::npos); // no bar on silence
    CHECK(silent.find(L"release X") != std::wstring::npos);
    const auto loud = xllama::format_recording_status(0.0, 0.5f, false);
    CHECK(loud.find(L"▯") == std::wstring::npos); // -6 dBFS fills the meter
    CHECK(loud.find(L"press A") != std::wstring::npos);
}

TEST_CASE("dictation: an autopilot clip is a plain LocalState .wav name") {
    CHECK(xllama::is_dictation_clip_name(L"dictate-clip.wav"));
    CHECK(xllama::is_dictation_clip_name(L"CLIP.WAV"));
    CHECK_FALSE(xllama::is_dictation_clip_name(L".wav"));
    CHECK_FALSE(xllama::is_dictation_clip_name(L"clip.mp3"));
    CHECK_FALSE(xllama::is_dictation_clip_name(L"models\\clip.wav"));
    CHECK_FALSE(xllama::is_dictation_clip_name(L"../clip.wav"));
    CHECK_FALSE(xllama::is_dictation_clip_name(L"C:clip.wav"));
    CHECK_FALSE(xllama::is_dictation_clip_name(L""));
}

TEST_CASE("dictation: every result has its own receipt name") {
    std::vector<std::string> seen;
    for (auto r : {DictationResult::Text, DictationResult::NoSpeech, DictationResult::TooLong,
                   DictationResult::TimedOut, DictationResult::Failed}) {
        const std::string name = xllama::dictation_result_name(r);
        CHECK_FALSE(name.empty());
        for (const auto& prev : seen)
            CHECK(prev != name);
        seen.push_back(name);
    }
    CHECK(std::string(xllama::dictation_result_name(DictationResult::Text)) == "text");
    CHECK(std::string(xllama::dictation_result_name(DictationResult::NoSpeech)) == "no speech");
}
