// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Whisper speech-to-text: the one transcriber the console dictation, the LAN
// route and the asr.flag probe share (#555).
//
// The pure part (language codes, the forced decoder prompt, where generated
// tokens start) is host-tested. The Transcriber needs ORT GenAI and exists
// only in builds with XLLAMA_USE_ORT.
//
// Contract:
//  - Decoding is greedy with max_length 448 (the decoder's position limit).
//  - The language is always given. There is no auto-detection: it costs a
//    decoding step and is unreliable on a short phrase.
//  - A vocabulary hint goes before <|startoftranscript|> as Whisper's
//    previous-text context (<|startofprev|>). It cannot carry special tokens,
//    so a client cannot switch the task to <|translate|> or turn timestamps
//    on through it.
//  - The returned text holds the generated tokens only. The forced prompt,
//    hint included, is decoded out (it would otherwise lead the transcript).
//    Outer whitespace is trimmed: Whisper's first token carries a leading
//    space.
//  - Audio enters only as audio::AsrInput (audio_pcm.h): 16 kHz mono, already
//    measured for energy. Input without speech returns empty text without
//    running the model, because Whisper invents text on silence.
//  - Every step suppresses what the reference decoder suppresses: non-speech
//    symbols, the task and context special tokens and timestamps; the first
//    step also suppresses a blank and end-of-text.
#pragma once

#include "xllama/audio_pcm.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama::asr {

inline constexpr int kWhisperMaxLength = 448;
// The token that ends the forced prompt; generated text starts after it.
inline constexpr std::string_view kForcedPromptEnd = "<|notimestamps|>";

// The 99 language codes of the multilingual Whisper tokenizer, in its order
// (ISO 639-1 plus Whisper's "haw" and "jw"). Kept here so a request can be
// refused before a model loads; the Whisper test checks it against the
// export's tokenizer.json.
const std::array<std::string_view, 99>& whisper_languages();

// True for a code in whisper_languages().
bool is_whisper_language(std::string_view code);

// The forced decoder prompt for |language| with an optional |hint|, e.g.
// "<|startofprev|> Quilter<|startoftranscript|><|it|><|transcribe|><|notimestamps|>".
// nullopt when the language is not a Whisper language or the hint contains
// "<|" (a special token).
std::optional<std::string> whisper_prompt(std::string_view language, std::string_view hint = {});

// Index of the first generated token in a full sequence: one past the last
// |prompt_end| token, or 0 when there is none.
std::size_t first_generated_index(const std::int32_t* sequence, std::size_t count,
                                  std::int32_t prompt_end);

// Whisper's standard decoding suppressions (#916), as in the reference decoder
// (openai/whisper decoding.py, MIT): GenAI applies none of them, so Whisper
// writes "[Musica]" or "♪" on noise. Ported from openai/whisper
// tokenizer.py non_speech_tokens (Copyright (c) 2022 OpenAI, MIT License).
//
// The symbols whose tokens the reference never lets Whisper emit.
const std::vector<std::string>& whisper_non_speech_symbols();

// Text to token ids, without special tokens (the tokenizer's plain encode).
using TokenEncoder = std::function<std::vector<std::int32_t>(const std::string&)>;

// The reference non_speech_tokens: the ids of " -" and " '", then, for each
// symbol with and without a leading space, its token when it encodes to a
// single token (always the first token for the musical notes). Sorted, unique.
std::vector<std::int32_t> whisper_non_speech_tokens(const TokenEncoder& encode);

// Set the listed ids of a logits row to -infinity. Ids outside the row are
// ignored.
void suppress_logits(float* logits, std::size_t vocab, const std::vector<std::int32_t>& ids);

struct Timings {
    double process_ms = 0.0;  // audio decode + feature extraction
    double generate_ms = 0.0; // encoder + greedy decode
    std::size_t tokens = 0;   // generated tokens (forced prompt excluded)
};

struct Transcript {
    std::string text;
    Timings timings;
    bool ran_model = false; // false when the input had no speech
};

#ifdef XLLAMA_USE_ORT
// A loaded Whisper export (GenAI model builder layout: genai_config.json,
// audio_processor_config.json, encoder and decoder). Construction loads the
// model and throws std::runtime_error on failure. Not thread-safe: callers
// hold the compute permit.
class Transcriber {
  public:
    explicit Transcriber(const std::string& model_dir);
    ~Transcriber();
    Transcriber(const Transcriber&) = delete;
    Transcriber& operator=(const Transcriber&) = delete;

    // Transcribe prepared audio (audio::prepare_asr_input) with the given
    // forced prompt (whisper_prompt). Throws std::runtime_error on a GenAI
    // error.
    Transcript transcribe(const audio::AsrInput& input, const std::string& prompt);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif

} // namespace xllama::asr
