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
//  - Decoding is greedy with max_length 448 (the decoder's position limit),
//    with the reference decoder's temperature fallback when the greedy text
//    fails (#1093, see "Fallback decoding" below).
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
//    The budget covers every fallback attempt: when it ends a fallback
//    attempt, the best attempt that finished is returned instead.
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

// Fallback decoding (#1093), after the reference decoder (openai/whisper
// transcribe.py, MIT): greedy decoding can fall into a repetition loop and run
// to max_length (444 tokens of repeated text from 17.8 s of speech on Series
// S). An attempt fails when it does not end with end-of-text, when its text
// compresses better than kCompressionRatioThreshold, or when its average token
// log-probability is below kLogprobThreshold; the next temperature of
// kFallbackTemperatures is then tried, sampling with a fixed seed so a
// transcription stays reproducible. Deviations from the reference: one sample
// per temperature (best_of 1), no no-speech probability (GenAI exposes no
// logits at <|startoftranscript|>; the energy check covers silence), and a
// runaway attempt is ended early (is_runaway) so a fallback fits the budget.
inline constexpr double kCompressionRatioThreshold = 2.4;
inline constexpr double kLogprobThreshold = -1.0;
inline constexpr std::array<float, 6> kFallbackTemperatures = {0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f};
// The random seed of every sampled attempt.
inline constexpr int kFallbackSeed = 1093;
// The shortest text is_runaway judges: about 50 tokens, so a loop is ended
// after roughly a ninth of max_length while a short legitimate repeat ("no,
// no, no") is left to the full-length checks.
inline constexpr std::size_t kRunawayMinBytes = 200;

// The reference's compression ratio, len(text) / len(zlib.compress(text)),
// estimated without zlib: a greedy LZ77 parse with DEFLATE's window (32 KiB)
// and match lengths (3-258), costing 1 byte per literal, 3 per match and 8 of
// framing. On 52 host transcripts it agrees with zlib at the 2.4 threshold in
// every case: normal text measures at most 1.33, repetition loops 2.5 and up.
double compression_ratio(std::string_view text);

// log softmax(logits)[id], the log-probability the reference sums per token.
// -infinity for an id outside the row.
double token_logprob(const float* logits, std::size_t vocab, std::int32_t id);

// One decoding of the audio.
struct DecodeAttempt {
    float temperature = 0.0f;
    std::string text;         // trimmed
    std::size_t tokens = 0;   // generated tokens, end-of-text included
    bool ended = false;       // generated end-of-text before max_length
    double avg_logprob = 0.0; // sum of token log-probabilities / (tokens without end-of-text + 1)
    double compression_ratio = 0.0;
};

// The reference's needs_fallback, plus a decode that never generated
// end-of-text (max_length reached or ended by is_runaway).
bool needs_fallback(const DecodeAttempt& attempt);

// True when partial text already compresses beyond the threshold at
// kRunawayMinBytes or more: the attempt is a loop and is ended early.
bool is_runaway(std::string_view text);

// The attempt to return: the first that does not need a fallback, else the
// best failed one (compression ratio within the threshold, then ended with
// end-of-text, then the highest average log-probability; earliest on a tie).
// |attempts| must not be empty.
std::size_t best_attempt(const std::vector<DecodeAttempt>& attempts);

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
    double generate_ms = 0.0; // encoder + decoding, every attempt
    std::size_t tokens = 0;   // generated tokens of the returned attempt (forced prompt excluded)
};

struct Transcript {
    std::string text;
    Timings timings;
    bool ran_model = false; // false when the input had no speech or was refused
    RequestError error = RequestError::None;
    std::size_t hint_tokens = 0; // hint tokens the decoder was given
    bool timed_out = false;      // the run passed its budget and was ended: no text
    std::size_t attempts = 0;    // decodings run (1 when greedy passed)
    float temperature = 0.0f;    // of the returned attempt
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
