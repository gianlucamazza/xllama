// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/asr.h"

#ifdef XLLAMA_USE_ORT
    #include <nlohmann/json.hpp>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace xllama::asr;

TEST_CASE("asr: Whisper language codes") {
    for (const char* code : {"en", "it", "de", "fr", "es", "zh", "ja", "haw", "jw", "su"})
        CHECK(is_whisper_language(code));
    for (const char* code : {"", "EN", "It", "eng", "ita", "xx", "en-US", "e", "auto", "yue"})
        CHECK_FALSE(is_whisper_language(code));
}

TEST_CASE("asr: request check before any model loads") {
    CHECK(check_request("en") == RequestError::None);
    CHECK(check_request("it", "Xbox, LFM2.5") == RequestError::None);
    CHECK(check_request("en", "a < b | c") == RequestError::None);
    CHECK(check_request("xx") == RequestError::InvalidLanguage);
    CHECK(check_request("") == RequestError::InvalidLanguage);
    CHECK(check_request("en", "<|translate|>") == RequestError::SpecialTokenInHint);
    CHECK(check_request("en", "words <|en|> more") == RequestError::SpecialTokenInHint);
    // The language is checked first: a request with both faults names it.
    CHECK(check_request("xx", "<|en|>") == RequestError::InvalidLanguage);
    CHECK(kWhisperHintTokens == 223);
    CHECK(kTranscribeBudget >= std::chrono::seconds(30)); // above any measured run
}

TEST_CASE("asr: the budget knob can only shorten the budget (#1059)") {
    using std::chrono::milliseconds;
    CHECK(transcribe_budget("") == kTranscribeBudget);
    CHECK(transcribe_budget("250") == milliseconds(250));
    CHECK(transcribe_budget("250\r\n") == milliseconds(250));
    CHECK(transcribe_budget("1") == milliseconds(1));
    CHECK(transcribe_budget(std::to_string(kTranscribeBudget.count())) == kTranscribeBudget);
    CHECK(transcribe_budget(std::to_string(kTranscribeBudget.count() + 1)) == kTranscribeBudget);
    CHECK(transcribe_budget("0") == kTranscribeBudget);
    CHECK(transcribe_budget("-5") == kTranscribeBudget);
    CHECK(transcribe_budget("250ms") == kTranscribeBudget);
}

TEST_CASE("asr: forced decoder prompt") {
    CHECK(whisper_prompt("en") ==
          std::string("<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"));
    CHECK(whisper_prompt("it", "") ==
          std::string("<|startoftranscript|><|it|><|transcribe|><|notimestamps|>"));
    // The hint is previous-text context, with Whisper's leading space; outer
    // whitespace is trimmed and a blank hint is no hint.
    CHECK(whisper_prompt("it", "  Xbox, LFM2.5  ") ==
          std::string("<|startofprev|> Xbox, LFM2.5<|startoftranscript|><|it|><|transcribe|>"
                      "<|notimestamps|>"));
    CHECK(whisper_prompt("en", " \t\n") ==
          std::string("<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"));
    // The prompt always ends with the token the decoder output is cut after.
    CHECK(whisper_prompt("de", "x")->size() > kForcedPromptEnd.size());
    CHECK(whisper_prompt("de", "x")->compare(whisper_prompt("de", "x")->size() -
                                                 kForcedPromptEnd.size(),
                                             kForcedPromptEnd.size(), kForcedPromptEnd) == 0);

    CHECK_FALSE(whisper_prompt("xx"));
    CHECK_FALSE(whisper_prompt(""));
    // No special tokens through the hint: the task and timestamps stay fixed.
    CHECK_FALSE(whisper_prompt("en", "<|translate|>"));
    CHECK_FALSE(whisper_prompt("en", "words <|en|> more"));
    // A lone '<' or '|' is ordinary text.
    CHECK(whisper_prompt("en", "a < b | c"));
}

TEST_CASE("asr: generated tokens start after the forced prompt") {
    const std::int32_t end = 50363;
    const std::vector<std::int32_t> plain = {50258, 50259, 50359, end, 400, 401};
    CHECK(first_generated_index(plain.data(), plain.size(), end) == 4);
    // With a hint, the prompt is longer; the cut is after the last end token.
    const std::vector<std::int32_t> hinted = {50361, 10, 11, 50258, 50259, 50359, end, 7};
    CHECK(first_generated_index(hinted.data(), hinted.size(), end) == 7);
    // Nothing generated yet.
    CHECK(first_generated_index(plain.data(), 4, end) == 4);
    // No end token: keep everything rather than drop text.
    const std::vector<std::int32_t> none = {1, 2, 3};
    CHECK(first_generated_index(none.data(), none.size(), end) == 0);
    CHECK(first_generated_index(nullptr, 0, end) == 0);
}

// #916: the reference rule, openai/whisper tokenizer.py non_speech_tokens.
TEST_CASE("asr: non-speech tokens follow the reference rule") {
    // A fake tokenizer: single-character symbols and " -", " '" are one token;
    // longer symbols are two; a musical note is two tokens but still counts.
    std::map<std::string, std::int32_t> one;
    std::int32_t next = 100;
    auto encode = [&](const std::string& text) -> std::vector<std::int32_t> {
        const bool spaced = !text.empty() && text[0] == ' ';
        const std::string body = spaced ? text.substr(1) : text;
        bool note = false;
        for (const char* n : {"♩", "♪", "♫", "♬", "♭", "♮", "♯"})
            note = note || body == n;
        if (body.size() == 1 || text == " -" || text == " '") {
            auto it = one.find(text);
            if (it == one.end())
                it = one.emplace(text, next++).first;
            return {it->second};
        }
        if (note)
            return {static_cast<std::int32_t>(spaced ? 900 : 901), 902};
        return {7, 8};
    };
    const std::vector<std::int32_t> ids = whisper_non_speech_tokens(encode);
    CHECK(std::is_sorted(ids.begin(), ids.end()));
    CHECK(std::adjacent_find(ids.begin(), ids.end()) == ids.end());
    auto has = [&](std::int32_t id) { return std::binary_search(ids.begin(), ids.end(), id); };
    CHECK(has(one.at(" -")));
    CHECK(has(one.at(" '")));
    CHECK(has(one.at("[")));
    CHECK(has(one.at(" [")));
    CHECK(has(900)); // musical notes: first token, whatever their length
    CHECK(has(901));
    CHECK_FALSE(has(7)); // multi-token symbols are left alone
    CHECK_FALSE(has(902));

    const std::vector<std::string>& symbols = whisper_non_speech_symbols();
    for (const char* s : {"[", "(", "\"", "「", "<<<", "-(", "♪♪♪", "♯"})
        CHECK(std::find(symbols.begin(), symbols.end(), s) != symbols.end());
    CHECK(std::find(symbols.begin(), symbols.end(), "a") == symbols.end());

    std::vector<float> row(10, 1.0f);
    suppress_logits(row.data(), row.size(), {2, 9, 10, -1});
    CHECK(std::isinf(row[2]));
    CHECK(row[2] < 0.0f);
    CHECK(std::isinf(row[9]));
    CHECK(row[0] == 1.0f);
    suppress_logits(nullptr, 0, {1});
}

#ifdef XLLAMA_USE_ORT
namespace {

// Lower-case words without punctuation; "mr" spelled out as LibriSpeech does.
std::vector<std::string> words(const std::string& text) {
    std::vector<std::string> out;
    std::string w;
    auto flush = [&] {
        if (w == "mr")
            w = "mister";
        if (!w.empty())
            out.push_back(w);
        w.clear();
    };
    for (char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '\'')
            w += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        else
            flush();
    }
    flush();
    return out;
}

} // namespace

// The catalogue Whisper export (XLLAMA_TEST_ASR_MODEL; the linux-ort CI job
// fetches whisper-base-cpu-fp32) on the LibriSpeech fixture in
// tests/fixtures/asr (CC BY 4.0, see its README). Skipped when the model is
// not provided; CI fails if it did not run.
TEST_CASE("asr: Transcriber on a real Whisper export") {
    const char* model = std::getenv("XLLAMA_TEST_ASR_MODEL");
    if (!model || !*model) {
        MESSAGE("XLLAMA_TEST_ASR_MODEL not set: skipped");
        return;
    }
    const std::string wav_path =
        std::string(XLLAMA_TEST_FIXTURE_DIR) + "/asr/librispeech-1272-128104-0000.wav";
    std::ifstream f(wav_path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(f)), {});
    std::string error;
    const auto pcm = xllama::audio::parse_wav(bytes, &error);
    REQUIRE_MESSAGE(pcm, error);
    const auto input = xllama::audio::prepare_asr_input(*pcm);
    REQUIRE(input);
    REQUIRE(input->energy().has_speech);

    Transcriber t(model);
    const Transcript plain = t.transcribe(*input, "en");
    MESSAGE(plain.text);
    CHECK(plain.ran_model);
    CHECK(plain.error == RequestError::None);
    CHECK(plain.hint_tokens == 0);
    const std::vector<std::string> expected =
        words("MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS "
              "GOSPEL");
    CHECK(words(plain.text) == expected);
    // No outer whitespace: Whisper's first token carries a leading space.
    REQUIRE_FALSE(plain.text.empty());
    CHECK(plain.text.front() != ' ');
    CHECK(plain.text.back() != ' ');
    CHECK(plain.timings.tokens > 0);
    CHECK(plain.timings.generate_ms > 0.0);

    // A run past its budget is ended and reported, not left hanging, and the
    // model stays usable for the next call (#1059).
    const Transcript cut = t.transcribe(*input, "en", {}, std::chrono::milliseconds(1));
    CHECK(cut.timed_out);
    CHECK(cut.ran_model);
    CHECK(cut.text.empty());
    const Transcript after_cut = t.transcribe(*input, "en");
    CHECK_FALSE(after_cut.timed_out);
    CHECK(words(after_cut.text) == expected);
    CHECK_FALSE(plain.timed_out);

    // A hint guides the decoder; it is not decoded back into the text.
    const std::string hint = "Zyxwvut";
    const Transcript hinted = t.transcribe(*input, "en", hint);
    MESSAGE(hinted.text);
    CHECK(hinted.hint_tokens > 0);
    CHECK(hinted.text.find(hint) == std::string::npos);
    CHECK(words(hinted.text) == expected);

    // The hint window (#911): " the" is one token, so a hint of N words is N
    // tokens. 223 reach the decoder unchanged; 300 reach it as their last 223.
    const auto repeat = [](const char* word, int n) {
        std::string out;
        for (int i = 0; i < n; ++i)
            out += (i ? " " : "") + std::string(word);
        return out;
    };
    CHECK(t.transcribe(*input, "en", repeat("the", 223)).hint_tokens == kWhisperHintTokens);
    const Transcript long_hint = t.transcribe(*input, "en", repeat("the", 300));
    CHECK(long_hint.hint_tokens == kWhisperHintTokens);
    CHECK(long_hint.timings.tokens > 0);

    // A refused request never runs the model.
    for (const auto& [language, bad_hint, error] :
         {std::tuple{"xx", "", RequestError::InvalidLanguage},
          std::tuple{"en", "<|translate|>", RequestError::SpecialTokenInHint}}) {
        const Transcript refused = t.transcribe(*input, language, bad_hint);
        CHECK(refused.error == error);
        CHECK_FALSE(refused.ran_model);
        CHECK(refused.text.empty());
    }

    // Silence never reaches the model.
    xllama::audio::Pcm silent;
    silent.sample_rate = xllama::audio::kAsrSampleRate;
    silent.channels = 1;
    silent.samples.assign(xllama::audio::kAsrSampleRate * 2, 0.0f);
    const Transcript none = t.transcribe(*xllama::audio::prepare_asr_input(silent), "en");
    CHECK_FALSE(none.ran_model);
    CHECK(none.text.empty());

    // Noise let past the gate (no background estimate, so the absolute bar
    // alone decides): the decoder may still write words, but never a
    // non-speech annotation such as "[Musica]" or "♪" (#916).
    xllama::audio::Pcm noise;
    noise.sample_rate = xllama::audio::kAsrSampleRate;
    noise.channels = 1;
    std::uint32_t state = 916;
    for (int i = 0; i < xllama::audio::kAsrSampleRate * 3; ++i) {
        state = state * 1664525u + 1013904223u;
        noise.samples.push_back((static_cast<float>(state >> 8) / (1u << 24) - 0.5f) * 0.06f);
    }
    xllama::audio::SpeechEnergyOptions no_floor;
    no_floor.floor_min_seconds = 1e9;
    const auto noisy = xllama::audio::prepare_asr_input(noise, no_floor);
    REQUIRE(noisy);
    REQUIRE(noisy->energy().has_speech);
    for (const char* language : {"en", "it"}) {
        const Transcript n = t.transcribe(*noisy, language);
        const std::string shown = std::string(language) + ": " + n.text;
        MESSAGE(shown);
        CHECK(n.ran_model);
        for (const char* mark : {"[", "]", "(", ")", "♪", "<|"})
            CHECK(n.text.find(mark) == std::string::npos);
    }

    // The language list is exactly the tokenizer's language tokens.
    std::ifstream tf(std::string(model) + "/tokenizer.json");
    REQUIRE(tf.is_open());
    const nlohmann::json tok = nlohmann::json::parse(tf);
    std::set<std::string> from_tokenizer;
    for (const auto& added : tok.at("added_tokens")) {
        const std::string content = added.at("content").get<std::string>();
        static const std::regex lang("<\\|([a-z]{2,3})\\|>");
        std::smatch m;
        if (std::regex_match(content, m, lang))
            from_tokenizer.insert(m[1]);
    }
    std::set<std::string> listed;
    for (std::string_view code : whisper_languages())
        listed.insert(std::string(code));
    CHECK(listed.size() == whisper_languages().size());
    CHECK(listed == from_tokenizer);
}
#endif
