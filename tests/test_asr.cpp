// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/asr.h"

#ifdef XLLAMA_USE_ORT
    #include <nlohmann/json.hpp>
#endif

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <string>
#include <vector>

using namespace xllama::asr;

TEST_CASE("asr: Whisper language codes") {
    for (const char* code : {"en", "it", "de", "fr", "es", "zh", "ja", "haw", "jw", "su"})
        CHECK(is_whisper_language(code));
    for (const char* code : {"", "EN", "It", "eng", "ita", "xx", "en-US", "e", "auto", "yue"})
        CHECK_FALSE(is_whisper_language(code));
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

#ifdef XLLAMA_USE_ORT
// A GenAI Whisper export (XLLAMA_TEST_ASR_MODEL) and an English speech WAV
// (XLLAMA_TEST_ASR_WAV). Skipped when either is unset.
TEST_CASE("asr: Transcriber on a real Whisper export") {
    const char* model = std::getenv("XLLAMA_TEST_ASR_MODEL");
    const char* wav_path = std::getenv("XLLAMA_TEST_ASR_WAV");
    if (!model || !*model || !wav_path || !*wav_path) {
        MESSAGE("XLLAMA_TEST_ASR_MODEL / XLLAMA_TEST_ASR_WAV not set: skipped");
        return;
    }
    std::ifstream f(wav_path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(f)), {});
    std::string error;
    const auto pcm = xllama::audio::parse_wav(bytes, &error);
    REQUIRE_MESSAGE(pcm, error);
    const xllama::audio::AsrInput input = xllama::audio::prepare_asr_input(*pcm);
    REQUIRE(input.energy.has_speech);

    Transcriber t(model);
    const Transcript plain = t.transcribe(input, *whisper_prompt("en"));
    MESSAGE(plain.text);
    CHECK(plain.ran_model);
    CHECK_FALSE(plain.text.empty());
    CHECK(plain.timings.tokens > 0);
    CHECK(plain.timings.generate_ms > 0.0);

    // A hint guides the decoder; it is not decoded back into the text.
    const std::string hint = "Zyxwvut";
    const Transcript hinted = t.transcribe(input, *whisper_prompt("en", hint));
    MESSAGE(hinted.text);
    CHECK(hinted.text.find(hint) == std::string::npos);

    // Silence never reaches the model.
    xllama::audio::Pcm silent;
    silent.sample_rate = xllama::audio::kAsrSampleRate;
    silent.channels = 1;
    silent.samples.assign(xllama::audio::kAsrSampleRate * 2, 0.0f);
    const Transcript none =
        t.transcribe(xllama::audio::prepare_asr_input(silent), *whisper_prompt("en"));
    CHECK_FALSE(none.ran_model);
    CHECK(none.text.empty());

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
