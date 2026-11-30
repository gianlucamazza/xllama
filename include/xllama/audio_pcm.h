// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Speech input audio: the one place that turns a capture or an uploaded WAV
// into the 16 kHz mono signal the Whisper transcriber takes (#555).
//
// Both surfaces use it: the console dictation (AudioGraph frames, 48 kHz
// stereo on a headset, uwp-constraints.md §10d) and the LAN route
// POST /v1/audio/transcriptions (an untrusted WAV upload). Converting here
// rather than inside ORT GenAI matters for latency: on the Series S the
// GenAI audio processor spent 154-616 ms on 48 kHz stereo clips against
// 10-132 ms on the same clips at 16 kHz mono (host harness, #555).
//
// Contract:
//  - parse_wav accepts RIFF/WAVE with PCM 8/16/24/32-bit integer or 32-bit
//    float samples (WAVE_FORMAT_EXTENSIBLE included), 1-8 channels and
//    8-192 kHz. Every chunk is bounds-checked; anything else is an error with
//    a message, never a crash or a guess. A data chunk longer than the file
//    (a streaming writer's placeholder size) is read up to the end of the file.
//  - Samples are floats in [-1, 1].
//  - resample() is a windowed-sinc (Blackman) low-pass resampler. It keeps
//    content below the lower Nyquist frequency and suppresses what would
//    alias.
//  - measure_speech() is an energy check, not a voice activity detector:
//    push-to-talk already says when the user speaks. It exists because
//    Whisper invents text on silence, so a clip with no frame above the
//    threshold is not transcribed at all.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama::audio {

// What the Whisper feature extractor expects.
inline constexpr int kAsrSampleRate = 16000;

// Interleaved samples, frames = samples.size() / channels.
struct Pcm {
    int sample_rate = 0;
    int channels = 0;
    std::vector<float> samples;

    double seconds() const {
        return (sample_rate > 0 && channels > 0)
                   ? static_cast<double>(samples.size()) / channels / sample_rate
                   : 0.0;
    }
};

// Decode a WAV file held in memory. nullopt with |error| set when the bytes
// are not a supported WAV (the LAN route answers 415 with that message).
std::optional<Pcm> parse_wav(std::string_view bytes, std::string* error = nullptr);

// Average of the channels, one float per frame.
std::vector<float> downmix_mono(const Pcm& pcm);

// Resample a mono signal from |from_rate| to |to_rate| (both > 0). Output
// length is round(input * to_rate / from_rate). Equal rates return a copy.
std::vector<float> resample(const std::vector<float>& mono, int from_rate, int to_rate);

// Energy check over 20 ms frames of a mono signal. A frame is active when its
// RMS reaches active_rms and stands floor_ratio above the clip's own
// background: the RMS of its floor_percentile quietest frame (#916).
// Stationary noise never stands above itself: pink noise at -45 and -35 dBFS
// measured 0.02-0.04 s active, against 5.0 s with the absolute bar alone,
// while the #555 speech clips keep about 90 % of their active frames.
struct SpeechEnergyOptions {
    // 1e-3 is the bar of the §10d microphone gate, where speech into a headset
    // measured RMS 0.0191.
    float active_rms = 1e-3f;
    // 10 dB. At 6 dB the same noise still measured 0.5-0.6 s active.
    float floor_ratio = 3.1623f;
    double floor_percentile = 0.10;
    // The background needs this much audio to be estimated; a shorter clip uses
    // active_rms alone.
    double floor_min_seconds = 0.5;
    // Less active audio than this is no speech (a click or a button tap). A
    // spoken "sì" measured 0.24 s active.
    double min_active_seconds = 0.1;
    // Kept around the active span when trimming.
    double pad_seconds = 0.2;
};

struct SpeechEnergy {
    double rms = 0.0;             // whole signal
    float peak = 0.0f;            // max |sample|
    double noise_floor = 0.0;     // background frame RMS (0 when not estimated)
    double active_seconds = 0.0;  // frames that count as active
    bool has_speech = false;      // active_seconds >= min_active_seconds
    std::size_t first_active = 0; // sample index of the first active frame
    std::size_t end_active = 0;   // one past the last active frame's end
};

SpeechEnergy measure_speech(const std::vector<float>& mono, int sample_rate,
                            const SpeechEnergyOptions& options = {});

// The active span of |mono| with options.pad_seconds of context on each side.
// Returns the input unchanged when it has no speech.
std::vector<float> trim_to_speech(const std::vector<float>& mono, int sample_rate,
                                  const SpeechEnergy& energy,
                                  const SpeechEnergyOptions& options = {});

// A 16-bit PCM mono WAV file (clipped to [-1, 1]).
std::string encode_wav_pcm16(const std::vector<float>& mono, int sample_rate);

// One Whisper window: the longest audio a request may carry. Longer audio is
// refused, not cut (the contract's audio_too_long), because the feature
// extractor would silently drop everything after the window.
inline constexpr double kAsrMaxSeconds = 30.0;

class AsrInput;

// Downmix, resample to kAsrSampleRate, measure and trim. nullopt when the
// audio is longer than kAsrMaxSeconds.
std::optional<AsrInput> prepare_asr_input(const Pcm& pcm, const SpeechEnergyOptions& options = {});

// Everything a transcription request needs from its audio, done once. Only
// prepare_asr_input makes one, so the rate, the length limit, the energy
// check and the trim hold by type for every caller.
class AsrInput {
  public:
    const std::vector<float>& mono16k() const {
        return mono16k_;
    } // trimmed, padded
    double source_seconds() const {
        return source_seconds_;
    } // as received
    const SpeechEnergy& energy() const {
        return energy_;
    } // before trimming

  private:
    AsrInput() = default;
    friend std::optional<AsrInput> prepare_asr_input(const Pcm&, const SpeechEnergyOptions&);

    std::vector<float> mono16k_;
    double source_seconds_ = 0.0;
    SpeechEnergy energy_;
};

} // namespace xllama::audio
