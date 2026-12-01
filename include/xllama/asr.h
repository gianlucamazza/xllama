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
//    on through it. Only its last kWhisperHintTokens tokens are used, as in
//    the reference decoder, so a long hint cannot take the transcript's room
//    in max_length.
//  - The returned text holds the generated tokens only. The forced prompt,
//    hint included, is decoded out (it would otherwise lead the transcript).
//    Outer whitespace is trimmed: Whisper's first token carries a leading
//    space.
//  - Audio enters only as audio::AsrInput (audio_pcm.h), which only
//    audio::prepare_asr_input makes: 16 kHz mono, at most 30 s, measured for
//    energy. Input without speech returns empty text without running the
//    model, because Whisper invents text on silence.
//  - The Transcriber checks language and hint itself (check_request); a
//    caller may check first to refuse a request before loading a model.
//  - A transcription has a time budget (kTranscribeBudget by default). Past
//    it, the run is ended through GenAI's terminate_session and comes back as
//    Transcript::timed_out with no text, instead of hanging its caller (#1059).
//    The model stays loaded and usable for the next call.
//  - Every step suppresses what the reference decoder suppresses: non-speech
//    symbols, the task and context special tokens and timestamps; the first
//    step also suppresses a blank and end-of-text.
#pragma once

#include "xllama/audio_pcm.h"

#include <array>
#include <chrono>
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
// Whisper's previous-text window: n_text_ctx / 2 - 1 (openai/whisper
// decoding.py), the most hint tokens the decoder is given.
inline constexpr std::size_t kWhisperHintTokens = kWhisperMaxLength / 2 - 1;

// The 99 language codes of the multilingual Whisper tokenizer, in its order
// (ISO 639-1 plus Whisper's "haw" and "jw"). Kept here so a request can be
// refused before a model loads; the Whisper test checks it against the
// export's tokenizer.json.
const std::array<std::string_view, 99>& whisper_languages();

// True for a code in whisper_languages().
bool is_whisper_language(std::string_view code);

// Why a request cannot be transcribed, known before any model loads.
enum class RequestError {
    None,
    InvalidLanguage,    // not in whisper_languages()
    SpecialTokenInHint, // the hint contains "<|"
};

RequestError check_request(std::string_view language, std::string_view hint = {});

// The forced decoder prompt for |language| with an optional |hint|, e.g.
// "<|startofprev|> Quilter<|startoftranscript|><|it|><|transcribe|><|notimestamps|>".
// nullopt when check_request refuses them. The hint is used as given: the
// Transcriber applies the token window before calling this.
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

// The default budget of one transcription: encoder and decoding, after the
// audio is prepared. The slowest measured case, a 30 s clip on whisper-small
// DML at RTF 0.41, takes about 12 s; five times that leaves room for a loaded
// console without letting a stalled run hang dictation or the LAN route.
inline constexpr std::chrono::milliseconds kTranscribeBudget{60000};

// A LocalState diagnostic knob that can only shorten the budget, so a console
// check can show a run being ended on the real device (#1059, #1063). Read by
// the asr.flag probe and the LAN route alike; GUI dictation does not read it.
inline constexpr const char* kTranscribeBudgetKnob = "asr_budget_ms.txt";

// The budget for the knob's text: whole milliseconds in [1, kTranscribeBudget];
// anything else (absent, empty, unparsable, out of range) is kTranscribeBudget.
std::chrono::milliseconds transcribe_budget(std::string_view knob_text);

struct Timings {
    double process_ms = 0.0;  // audio decode + feature extraction
    double generate_ms = 0.0; // encoder + greedy decode
    std::size_t tokens = 0;   // generated tokens (forced prompt excluded)
};

struct Transcript {
    std::string text;
    Timings timings;
    bool ran_model = false; // false when the input had no speech or was refused
    RequestError error = RequestError::None;
    std::size_t hint_tokens = 0; // hint tokens the decoder was given
    bool timed_out = false;      // the run passed its budget and was ended: no text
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

    // Transcribe prepared audio in |language| with an optional vocabulary
    // |hint|. A refused language or hint comes back in Transcript::error
    // without running the model. A run past |budget| is ended and comes back
    // as Transcript::timed_out. Throws std::runtime_error on a GenAI error.
    Transcript transcribe(const audio::AsrInput& input, std::string_view language,
                          std::string_view hint = {},
                          std::chrono::milliseconds budget = kTranscribeBudget);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif

} // namespace xllama::asr
