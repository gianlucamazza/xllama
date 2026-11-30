// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/audio_pcm.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace xllama::audio;

namespace {

constexpr double kPi = 3.14159265358979323846;

void put_u16(std::string& s, std::uint16_t v) {
    s.push_back(static_cast<char>(v & 0xFF));
    s.push_back(static_cast<char>(v >> 8));
}

void put_u32(std::string& s, std::uint32_t v) {
    for (int i = 0; i < 4; ++i)
        s.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

// A WAV file with one fmt chunk (optionally extensible), optional extra
// chunks before data, and |data| as the payload.
std::string make_wav(std::uint16_t format, int channels, int rate, int bits,
                     const std::string& data, const std::string& extra_chunks = {},
                     bool extensible = false, std::uint32_t data_size_override = 0) {
    std::string fmt;
    put_u16(fmt, extensible ? 0xFFFE : format);
    put_u16(fmt, static_cast<std::uint16_t>(channels));
    put_u32(fmt, static_cast<std::uint32_t>(rate));
    put_u32(fmt, static_cast<std::uint32_t>(rate * channels * bits / 8));
    put_u16(fmt, static_cast<std::uint16_t>(channels * bits / 8));
    put_u16(fmt, static_cast<std::uint16_t>(bits));
    if (extensible) {
        put_u16(fmt, 22);                               // cbSize
        put_u16(fmt, static_cast<std::uint16_t>(bits)); // valid bits
        put_u32(fmt, 0);                                // channel mask
        put_u16(fmt, format);                           // subformat GUID first two bytes
        fmt.append("\x00\x00\x00\x00\x10\x00\x80\x00\x00\xAA\x00\x38\x9B\x71", 14);
    }
    std::string body = "WAVE";
    body += "fmt ";
    put_u32(body, static_cast<std::uint32_t>(fmt.size()));
    body += fmt;
    body += extra_chunks;
    body += "data";
    put_u32(body,
            data_size_override ? data_size_override : static_cast<std::uint32_t>(data.size()));
    body += data;
    if (data.size() % 2)
        body.push_back('\0');
    std::string out = "RIFF";
    put_u32(out, static_cast<std::uint32_t>(body.size()));
    return out + body;
}

std::string pcm16_bytes(const std::vector<std::int16_t>& v) {
    std::string s;
    for (std::int16_t x : v)
        put_u16(s, static_cast<std::uint16_t>(x));
    return s;
}

std::vector<float> sine(double freq, int rate, double seconds, float amplitude = 0.5f) {
    std::vector<float> out(static_cast<std::size_t>(seconds * rate));
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = amplitude * static_cast<float>(std::sin(2.0 * kPi * freq * i / rate));
    return out;
}

double rms(const std::vector<float>& v, std::size_t from = 0, std::size_t to = 0) {
    if (to == 0)
        to = v.size();
    double acc = 0.0;
    for (std::size_t i = from; i < to; ++i)
        acc += static_cast<double>(v[i]) * v[i];
    return to > from ? std::sqrt(acc / static_cast<double>(to - from)) : 0.0;
}

} // namespace

TEST_CASE("audio_pcm: PCM16 mono and stereo") {
    const std::string mono = make_wav(1, 1, 16000, 16, pcm16_bytes({0, 16384, -32768, 32767}));
    std::string err;
    auto p = parse_wav(mono, &err);
    REQUIRE(p);
    CHECK(err.empty());
    CHECK(p->sample_rate == 16000);
    CHECK(p->channels == 1);
    REQUIRE(p->samples.size() == 4);
    CHECK(p->samples[0] == 0.0f);
    CHECK(p->samples[1] == doctest::Approx(0.5f));
    CHECK(p->samples[2] == -1.0f);
    CHECK(p->samples[3] == doctest::Approx(1.0f).epsilon(1e-4));

    const std::string stereo = make_wav(1, 2, 48000, 16, pcm16_bytes({16384, -16384, 8192, 8192}));
    p = parse_wav(stereo);
    REQUIRE(p);
    CHECK(p->channels == 2);
    const std::vector<float> m = downmix_mono(*p);
    REQUIRE(m.size() == 2);
    CHECK(m[0] == doctest::Approx(0.0f));
    CHECK(m[1] == doctest::Approx(0.25f));
    CHECK(p->seconds() == doctest::Approx(2.0 / 48000.0));
}

TEST_CASE("audio_pcm: float32, 24-bit, 8-bit and extensible formats") {
    std::string f32;
    const float vals[] = {0.25f, -0.75f};
    for (float v : vals) {
        std::uint32_t u;
        std::memcpy(&u, &v, 4);
        put_u32(f32, u);
    }
    auto p = parse_wav(make_wav(3, 1, 44100, 32, f32));
    REQUIRE(p);
    CHECK(p->samples[0] == 0.25f);
    CHECK(p->samples[1] == -0.75f);

    p = parse_wav(make_wav(3, 1, 44100, 32, f32, {}, /*extensible=*/true));
    REQUIRE(p);
    CHECK(p->samples[1] == -0.75f);

    // 24-bit: 0x400000 = +0.5, 0xC00000 = -0.5
    const std::string s24("\x00\x00\x40\x00\x00\xC0", 6);
    p = parse_wav(make_wav(1, 1, 16000, 24, s24));
    REQUIRE(p);
    CHECK(p->samples[0] == doctest::Approx(0.5f));
    CHECK(p->samples[1] == doctest::Approx(-0.5f));

    // 8-bit is unsigned with 128 as zero.
    p = parse_wav(make_wav(1, 1, 8000, 8, std::string("\x80\xC0", 2)));
    REQUIRE(p);
    CHECK(p->samples[0] == 0.0f);
    CHECK(p->samples[1] == doctest::Approx(0.5f));
}

TEST_CASE("audio_pcm: unknown chunks are skipped, odd sizes padded") {
    std::string list = "LIST";
    put_u32(list, 3);
    list += std::string("abc\0", 4); // odd payload + pad byte
    auto p = parse_wav(make_wav(1, 1, 16000, 16, pcm16_bytes({100, 200}), list));
    REQUIRE(p);
    CHECK(p->samples.size() == 2);
}

TEST_CASE("audio_pcm: a placeholder data size reads to the end of the file") {
    auto p = parse_wav(make_wav(1, 1, 16000, 16, pcm16_bytes({1, 2, 3}), {}, false, 0xFFFFFFFFu));
    REQUIRE(p);
    CHECK(p->samples.size() == 3);
}

TEST_CASE("audio_pcm: malformed or unsupported input is an error, not a crash") {
    const std::string good = make_wav(1, 1, 16000, 16, pcm16_bytes({1, 2}));
    std::string err;
    CHECK_FALSE(parse_wav("", &err));
    CHECK_FALSE(err.empty());
    CHECK_FALSE(parse_wav("RIFF", &err));
    CHECK_FALSE(parse_wav("RIFX" + good.substr(4), &err));
    CHECK_FALSE(parse_wav(good.substr(0, 8) + "AVI " + good.substr(12), &err));
    // Every truncation of a valid file fails cleanly or yields what is there.
    for (std::size_t n = 0; n < good.size(); ++n) {
        auto p = parse_wav(good.substr(0, n));
        if (p)
            CHECK(p->samples.size() <= 2);
    }
    CHECK_FALSE(parse_wav(make_wav(2, 1, 16000, 16, pcm16_bytes({1})), &err)); // ADPCM
    CHECK(err.find("format") != std::string::npos);
    CHECK_FALSE(parse_wav(make_wav(1, 1, 16000, 12, pcm16_bytes({1})), &err));
    CHECK_FALSE(parse_wav(make_wav(1, 0, 16000, 16, pcm16_bytes({1})), &err));
    CHECK_FALSE(parse_wav(make_wav(1, 9, 16000, 16, pcm16_bytes({1})), &err));
    CHECK_FALSE(parse_wav(make_wav(1, 1, 1000, 16, pcm16_bytes({1})), &err));
    CHECK_FALSE(parse_wav(make_wav(1, 1, 400000, 16, pcm16_bytes({1})), &err));
    CHECK_FALSE(parse_wav(make_wav(1, 1, 16000, 16, ""), &err)); // no samples
    // data before fmt
    std::string body = "WAVEdata";
    put_u32(body, 2);
    body += pcm16_bytes({1});
    std::string bad = "RIFF";
    put_u32(bad, static_cast<std::uint32_t>(body.size()));
    CHECK_FALSE(parse_wav(bad + body, &err));
}

TEST_CASE("audio_pcm: resample keeps in-band tones and rejects aliases") {
    // 1 kHz at 48 kHz -> 16 kHz: same tone, same level.
    const auto in = sine(1000.0, 48000, 1.0);
    const auto out = resample(in, 48000, 16000);
    CHECK(out.size() == 16000);
    const auto ref = sine(1000.0, 16000, 1.0);
    // Skip the filter edges; compare the steady state.
    double err = 0.0;
    for (std::size_t i = 200; i < 15800; ++i)
        err = std::max(err, static_cast<double>(std::fabs(out[i] - ref[i])));
    CHECK(err < 0.01);

    // 7 kHz is below the new 8 kHz Nyquist: kept.
    CHECK(rms(resample(sine(7000.0, 48000, 1.0), 48000, 16000), 200, 15800) > 0.3);
    // 11 kHz would alias to 5 kHz: suppressed by more than 40 dB.
    CHECK(rms(resample(sine(11000.0, 48000, 1.0), 48000, 16000), 200, 15800) < 0.5 / 100.0 * 0.71);

    // A non-integer ratio (44.1 kHz) also works.
    const auto o441 = resample(sine(440.0, 44100, 1.0), 44100, 16000);
    CHECK(o441.size() == 16000);
    CHECK(rms(o441, 200, 15800) == doctest::Approx(0.5 / std::sqrt(2.0)).epsilon(0.02));

    // Upsampling 8 kHz -> 16 kHz keeps the tone.
    const auto up = resample(sine(500.0, 8000, 1.0), 8000, 16000);
    CHECK(up.size() == 16000);
    CHECK(rms(up, 200, 15800) == doctest::Approx(0.5 / std::sqrt(2.0)).epsilon(0.02));

    // Same rate is a copy; empty stays empty.
    CHECK(resample(ref, 16000, 16000) == ref);
    CHECK(resample({}, 48000, 16000).empty());
}

TEST_CASE("audio_pcm: energy check and trimming") {
    const int rate = kAsrSampleRate;
    std::vector<float> clip(static_cast<std::size_t>(rate * 2), 0.0f); // 2 s silence
    SpeechEnergy e = measure_speech(clip, rate);
    CHECK_FALSE(e.has_speech);
    CHECK(e.active_seconds == 0.0);

    // 0.5 s of speech-level signal (RMS ~0.014) from 1.0 s to 1.5 s.
    const auto tone = sine(300.0, rate, 0.5, 0.02f);
    std::copy(tone.begin(), tone.end(), clip.begin() + rate);
    e = measure_speech(clip, rate);
    CHECK(e.has_speech);
    CHECK(e.active_seconds == doctest::Approx(0.5).epsilon(0.1));
    CHECK(e.first_active == doctest::Approx(rate).epsilon(0.03));
    const auto trimmed = trim_to_speech(clip, rate, e);
    // 0.5 s of speech + 0.2 s padding on each side.
    CHECK(static_cast<double>(trimmed.size()) / rate == doctest::Approx(0.9).epsilon(0.05));

    // A click shorter than min_active_seconds is not speech.
    std::vector<float> tap(static_cast<std::size_t>(rate), 0.0f);
    const auto blip = sine(300.0, rate, 0.06, 0.02f);
    std::copy(blip.begin(), blip.end(), tap.begin());
    CHECK_FALSE(measure_speech(tap, rate).has_speech);

    // Hiss below the threshold is not speech.
    std::vector<float> hiss(static_cast<std::size_t>(rate));
    for (std::size_t i = 0; i < hiss.size(); ++i)
        hiss[i] = (i % 2 ? 1 : -1) * 5e-4f;
    CHECK_FALSE(measure_speech(hiss, rate).has_speech);
}

// #916: stationary noise is not speech at any level, and a monosyllable is.
TEST_CASE("audio_pcm: the noise floor rejects noise and keeps short words") {
    const int rate = kAsrSampleRate;
    // Deterministic low-passed noise (a pink-ish background), scaled to |dbfs|.
    auto noise = [rate](double seconds, double dbfs) {
        std::vector<float> out(static_cast<std::size_t>(seconds * rate));
        std::uint32_t state = 916;
        double low = 0.0;
        for (float& s : out) {
            state = state * 1664525u + 1013904223u;
            const double white = static_cast<double>(state >> 8) / (1u << 24) * 2.0 - 1.0;
            low = 0.95 * low + 0.05 * white;
            s = static_cast<float>(low);
        }
        const double gain = std::pow(10.0, dbfs / 20.0) / rms(out);
        for (float& s : out)
            s = static_cast<float>(s * gain);
        return out;
    };

    for (double dbfs : {-60.0, -45.0, -35.0}) {
        CAPTURE(dbfs);
        const SpeechEnergy e = measure_speech(noise(5.0, dbfs), rate);
        CHECK_FALSE(e.has_speech);
        CHECK(e.active_seconds < SpeechEnergyOptions{}.min_active_seconds);
    }
    const SpeechEnergy loud = measure_speech(noise(5.0, -35.0), rate);
    CHECK(loud.noise_floor > 0.0);

    // A 0.24 s word (RMS about -26 dBFS) in digital silence and in -45 dBFS noise.
    const auto word = sine(220.0, rate, 0.24, 0.07f);
    std::vector<float> quiet(static_cast<std::size_t>(rate * 1.5), 0.0f);
    std::copy(word.begin(), word.end(), quiet.begin() + rate / 2);
    const SpeechEnergy in_silence = measure_speech(quiet, rate);
    CHECK(in_silence.has_speech);
    CHECK(in_silence.active_seconds == doctest::Approx(0.24).epsilon(0.15));

    std::vector<float> noisy = noise(2.0, -45.0);
    for (std::size_t i = 0; i < word.size(); ++i)
        noisy[static_cast<std::size_t>(rate) + i] += word[i];
    const SpeechEnergy in_noise = measure_speech(noisy, rate);
    CHECK(in_noise.has_speech);
    CHECK(in_noise.active_seconds == doctest::Approx(0.24).epsilon(0.15));
    CHECK(in_noise.first_active == doctest::Approx(rate).epsilon(0.03));

    // Too short to estimate a background: the absolute bar alone decides.
    const SpeechEnergy short_clip = measure_speech(sine(220.0, rate, 0.3, 0.07f), rate);
    CHECK(short_clip.noise_floor == 0.0);
    CHECK(short_clip.has_speech);
}

TEST_CASE("audio_pcm: WAV round trip and prepare_asr_input") {
    const auto tone = sine(440.0, kAsrSampleRate, 0.5, 0.25f);
    const std::string wav = encode_wav_pcm16(tone, kAsrSampleRate);
    auto p = parse_wav(wav);
    REQUIRE(p);
    CHECK(p->sample_rate == kAsrSampleRate);
    CHECK(p->channels == 1);
    REQUIRE(p->samples.size() == tone.size());
    CHECK(p->samples[100] == doctest::Approx(tone[100]).epsilon(1e-3));
    // Clipping: out-of-range input saturates.
    auto clipped = parse_wav(encode_wav_pcm16({2.0f, -2.0f}, 16000));
    REQUIRE(clipped);
    CHECK(clipped->samples[0] == doctest::Approx(1.0f).epsilon(1e-4));
    CHECK(clipped->samples[1] == doctest::Approx(-1.0f).epsilon(1e-4));

    // 48 kHz stereo capture: 1 s silence, 1 s speech-level tone, 1 s silence.
    Pcm cap;
    cap.sample_rate = 48000;
    cap.channels = 2;
    const auto voice = sine(300.0, 48000, 1.0, 0.05f);
    for (int sec = 0; sec < 3; ++sec)
        for (std::size_t i = 0; i < 48000; ++i) {
            const float v = sec == 1 ? voice[i] : 0.0f;
            cap.samples.push_back(v);
            cap.samples.push_back(v);
        }
    const auto in = prepare_asr_input(cap);
    REQUIRE(in);
    CHECK(in->source_seconds() == doctest::Approx(3.0));
    CHECK(in->energy().has_speech);
    CHECK(static_cast<double>(in->mono16k().size()) / kAsrSampleRate ==
          doctest::Approx(1.4).epsilon(0.05));
}

// #911: the core owns its input rules, so no caller can skip them.
static_assert(!std::is_default_constructible_v<AsrInput>,
              "only prepare_asr_input makes an AsrInput");
static_assert(!std::is_constructible_v<AsrInput, std::vector<float>>,
              "only prepare_asr_input makes an AsrInput");

TEST_CASE("audio_pcm: prepare_asr_input refuses more than one Whisper window") {
    const auto clip = [](double seconds) {
        Pcm pcm;
        pcm.sample_rate = 48000;
        pcm.channels = 2;
        pcm.samples.assign(static_cast<std::size_t>(seconds * 48000) * 2, 0.0f);
        return pcm;
    };
    CHECK(kAsrMaxSeconds == 30.0);
    const auto at_limit = prepare_asr_input(clip(30.0));
    REQUIRE(at_limit);
    CHECK(at_limit->source_seconds() == doctest::Approx(30.0));
    CHECK_FALSE(prepare_asr_input(clip(31.0)));
    CHECK_FALSE(prepare_asr_input(clip(30.001)));
}
