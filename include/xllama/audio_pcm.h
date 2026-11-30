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

// Energy check over 20 ms frames of a mono signal.
struct SpeechEnergyOptions {
    // Frame RMS at or above this counts as active. 1e-3 is the bar of the
    // §10d microphone gate, where speech into a headset measured RMS 0.0191.
    // Provisional until the #555 silence and noise clips are measured.
    float active_rms = 1e-3f;
    // Less active audio than this is treated as no speech (a button tap).
    double min_active_seconds = 0.25;
    // Kept around the active span when trimming.
    double pad_seconds = 0.2;
};

struct SpeechEnergy {
    double rms = 0.0;             // whole signal
    float peak = 0.0f;            // max |sample|
    double active_seconds = 0.0;  // frames at or above active_rms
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

// Everything a transcription request needs from its audio, done once.
struct AsrInput {
    std::vector<float> mono16k;  // trimmed to speech (with padding)
    double source_seconds = 0.0; // duration of the audio as received
    SpeechEnergy energy;         // measured before trimming, at 16 kHz
};

// Downmix, resample to kAsrSampleRate, measure and trim. The caller checks
// source_seconds against its duration cap and energy.has_speech before
// running the model.
AsrInput prepare_asr_input(const Pcm& pcm, const SpeechEnergyOptions& options = {});

} // namespace xllama::audio
