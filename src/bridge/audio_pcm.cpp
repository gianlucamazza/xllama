// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/audio_pcm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace xllama::audio {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::uint16_t kFormatPcm = 1;
constexpr std::uint16_t kFormatFloat = 3;
constexpr std::uint16_t kFormatExtensible = 0xFFFE;
constexpr int kMinRate = 8000;
constexpr int kMaxRate = 192000;
constexpr int kMaxChannels = 8;
// Zero crossings of the sinc on each side of the centre, at the output
// cutoff. 16 gives > 60 dB of alias rejection with the Blackman window.
constexpr int kSincZeroCrossings = 16;
// Polyphase tables beyond this many phases fall back to direct evaluation.
constexpr long kMaxPhases = 4096;
constexpr double kFrameSeconds = 0.02;

std::uint16_t u16(const unsigned char* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

std::uint32_t u32(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

bool fail(std::string* error, const char* message) {
    if (error)
        *error = message;
    return false;
}

double blackman(double x) { // x in [-1, 1]
    return 0.42 + 0.5 * std::cos(kPi * x) + 0.08 * std::cos(2.0 * kPi * x);
}

// Low-pass windowed-sinc tap at distance d input samples, for a cutoff of
// |cutoff| (fraction of the input Nyquist) and half-width |half| samples.
double tap(double d, double cutoff, double half) {
    if (std::fabs(d) >= half)
        return 0.0;
    const double x = cutoff * d;
    const double sinc = x == 0.0 ? 1.0 : std::sin(kPi * x) / (kPi * x);
    return cutoff * sinc * blackman(d / half);
}

} // namespace

std::optional<Pcm> parse_wav(std::string_view bytes, std::string* error) {
    const auto* b = reinterpret_cast<const unsigned char*>(bytes.data());
    const std::size_t n = bytes.size();
    if (n < 12 || std::memcmp(b, "RIFF", 4) != 0 || std::memcmp(b + 8, "WAVE", 4) != 0) {
        fail(error, "not a RIFF/WAVE file");
        return std::nullopt;
    }
    std::uint16_t format = 0;
    int channels = 0, rate = 0, bits = 0, block = 0;
    bool have_fmt = false;
    std::size_t pos = 12;
    while (pos + 8 <= n) {
        const unsigned char* id = b + pos;
        const std::size_t declared = u32(b + pos + 4);
        const std::size_t body = pos + 8;
        const std::size_t avail = n - body;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            if (declared < 16 || declared > avail) {
                fail(error, "truncated or invalid fmt chunk");
                return std::nullopt;
            }
            format = u16(b + body);
            channels = u16(b + body + 2);
            rate = static_cast<int>(u32(b + body + 4));
            block = u16(b + body + 12);
            bits = u16(b + body + 14);
            if (format == kFormatExtensible) {
                if (declared < 40) {
                    fail(error, "truncated WAVE_FORMAT_EXTENSIBLE fmt chunk");
                    return std::nullopt;
                }
                format = u16(b + body + 24); // first two bytes of the subformat GUID
            }
            have_fmt = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (!have_fmt) {
                fail(error, "data chunk before fmt chunk");
                return std::nullopt;
            }
            if (format != kFormatPcm && format != kFormatFloat) {
                fail(error, "unsupported WAV sample format (PCM or IEEE float only)");
                return std::nullopt;
            }
            const bool pcm_bits =
                format == kFormatPcm && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
            if (!pcm_bits && !(format == kFormatFloat && bits == 32)) {
                fail(error, "unsupported WAV bit depth");
                return std::nullopt;
            }
            if (channels < 1 || channels > kMaxChannels) {
                fail(error, "unsupported WAV channel count");
                return std::nullopt;
            }
            if (rate < kMinRate || rate > kMaxRate) {
                fail(error, "unsupported WAV sample rate");
                return std::nullopt;
            }
            const int bytes_per_sample = bits / 8;
            if (block != bytes_per_sample * channels) {
                fail(error, "inconsistent WAV block alignment");
                return std::nullopt;
            }
            // A streaming writer may leave a placeholder size: read what is there.
            const std::size_t size = std::min(declared, avail);
            const std::size_t frames = size / static_cast<std::size_t>(block);
            if (frames == 0) {
                fail(error, "WAV file has no samples");
                return std::nullopt;
            }
            Pcm pcm;
            pcm.sample_rate = rate;
            pcm.channels = channels;
            pcm.samples.resize(frames * static_cast<std::size_t>(channels));
            const unsigned char* s = b + body;
            for (float& out : pcm.samples) {
                switch (bits) {
                case 8:
                    out = (static_cast<int>(s[0]) - 128) / 128.0f;
                    break;
                case 16:
                    out = static_cast<std::int16_t>(u16(s)) / 32768.0f;
                    break;
                case 24: {
                    std::int32_t v = s[0] | (s[1] << 8) | (s[2] << 16);
                    if (v & 0x800000)
                        v |= ~0xFFFFFF;
                    out = static_cast<float>(v) / 8388608.0f;
                    break;
                }
                default:
                    if (format == kFormatFloat) {
                        std::uint32_t u = u32(s);
                        std::memcpy(&out, &u, 4);
                        if (!std::isfinite(out))
                            out = 0.0f;
                        out = std::clamp(out, -1.0f, 1.0f);
                    } else {
                        out = static_cast<float>(static_cast<std::int32_t>(u32(s)) / 2147483648.0);
                    }
                }
                s += bytes_per_sample;
            }
            if (error)
                error->clear();
            return pcm;
        }
        // Next chunk: payloads are padded to an even size.
        const std::size_t step = declared + (declared & 1);
        if (step > avail)
            break;
        pos = body + step;
    }
    fail(error, have_fmt ? "no data chunk" : "no fmt chunk");
    return std::nullopt;
}

std::vector<float> downmix_mono(const Pcm& pcm) {
    if (pcm.channels <= 0)
        return {};
    const std::size_t ch = static_cast<std::size_t>(pcm.channels);
    std::vector<float> out(pcm.samples.size() / ch);
    for (std::size_t f = 0; f < out.size(); ++f) {
        float acc = 0.0f;
        for (std::size_t c = 0; c < ch; ++c)
            acc += pcm.samples[f * ch + c];
        out[f] = acc / static_cast<float>(ch);
    }
    return out;
}

std::vector<float> resample(const std::vector<float>& mono, int from_rate, int to_rate) {
    if (from_rate <= 0 || to_rate <= 0 || mono.empty())
        return {};
    if (from_rate == to_rate)
        return mono;
    const long g = std::gcd(static_cast<long>(from_rate), static_cast<long>(to_rate));
    const long up = to_rate / g; // output step numerator (phases)
    const long down = from_rate / g;
    const double cutoff = std::min(1.0, static_cast<double>(to_rate) / from_rate);
    const double half = kSincZeroCrossings / cutoff; // in input samples
    const long width = static_cast<long>(std::ceil(half));
    const std::size_t out_len = static_cast<std::size_t>(
        std::llround(static_cast<double>(mono.size()) * to_rate / from_rate));
    std::vector<float> out(out_len);
    const long in_len = static_cast<long>(mono.size());

    // Output n sits at input position n * down / up = base + phase / up.
    const bool table = up <= kMaxPhases;
    std::vector<double> taps;
    const long span = 2 * width + 1;
    if (table) {
        taps.resize(static_cast<std::size_t>(up * span));
        for (long ph = 0; ph < up; ++ph) {
            const double frac = static_cast<double>(ph) / up;
            for (long k = -width; k <= width; ++k)
                taps[static_cast<std::size_t>(ph * span + (k + width))] =
                    tap(frac - static_cast<double>(k), cutoff, half);
        }
    }
    for (std::size_t n = 0; n < out_len; ++n) {
        const long long num = static_cast<long long>(n) * down;
        const long base = static_cast<long>(num / up);
        const long ph = static_cast<long>(num % up);
        const double frac = static_cast<double>(ph) / up;
        // Taps whose input index falls outside the signal are skipped: the
        // range is clamped once here rather than tested per tap.
        const long k_lo = std::max(-width, -base);
        const long k_hi = std::min(width, in_len - 1 - base);
        double acc = 0.0;
        if (table) {
            const double* h = taps.data() + ph * span + width;
            const float* x = mono.data() + base;
            for (long k = k_lo; k <= k_hi; ++k)
                acc += h[k] * x[k];
        } else {
            for (long k = k_lo; k <= k_hi; ++k)
                acc += tap(frac - static_cast<double>(k), cutoff, half) *
                       mono[static_cast<std::size_t>(base + k)];
        }
        out[n] = static_cast<float>(acc);
    }
    return out;
}

SpeechEnergy measure_speech(const std::vector<float>& mono, int sample_rate,
                            const SpeechEnergyOptions& options) {
    SpeechEnergy e;
    if (mono.empty() || sample_rate <= 0)
        return e;
    double total = 0.0;
    for (float s : mono) {
        total += static_cast<double>(s) * s;
        e.peak = std::max(e.peak, std::fabs(s));
    }
    e.rms = std::sqrt(total / static_cast<double>(mono.size()));

    const std::size_t frame =
        std::max<std::size_t>(1, static_cast<std::size_t>(kFrameSeconds * sample_rate));
    std::vector<double> frame_rms;
    frame_rms.reserve(mono.size() / frame + 1);
    for (std::size_t start = 0; start < mono.size(); start += frame) {
        const std::size_t end = std::min(mono.size(), start + frame);
        double acc = 0.0;
        for (std::size_t i = start; i < end; ++i)
            acc += static_cast<double>(mono[i]) * mono[i];
        frame_rms.push_back(std::sqrt(acc / static_cast<double>(end - start)));
    }

    double threshold = options.active_rms;
    if (static_cast<double>(mono.size()) >= options.floor_min_seconds * sample_rate) {
        std::vector<double> sorted = frame_rms;
        const std::size_t k = std::min(
            sorted.size() - 1, static_cast<std::size_t>(options.floor_percentile *
                                                        static_cast<double>(sorted.size())));
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(k),
                         sorted.end());
        e.noise_floor = sorted[k];
        threshold = std::max(threshold, e.noise_floor * options.floor_ratio);
    }

    std::size_t active_frames = 0;
    bool any = false;
    for (std::size_t f = 0; f < frame_rms.size(); ++f) {
        if (frame_rms[f] < threshold)
            continue;
        ++active_frames;
        if (!any)
            e.first_active = f * frame;
        e.end_active = std::min(mono.size(), (f + 1) * frame);
        any = true;
    }
    e.active_seconds = static_cast<double>(active_frames * frame) / sample_rate;
    e.has_speech = any && e.active_seconds >= options.min_active_seconds;
    return e;
}

std::vector<float> trim_to_speech(const std::vector<float>& mono, int sample_rate,
                                  const SpeechEnergy& energy, const SpeechEnergyOptions& options) {
    if (!energy.has_speech || energy.end_active <= energy.first_active ||
        energy.end_active > mono.size())
        return mono;
    const std::size_t pad = static_cast<std::size_t>(options.pad_seconds * sample_rate);
    const std::size_t from = energy.first_active > pad ? energy.first_active - pad : 0;
    const std::size_t to = std::min(mono.size(), energy.end_active + pad);
    return std::vector<float>(mono.begin() + static_cast<std::ptrdiff_t>(from),
                              mono.begin() + static_cast<std::ptrdiff_t>(to));
}

std::string encode_wav_pcm16(const std::vector<float>& mono, int sample_rate) {
    const std::uint32_t data_bytes = static_cast<std::uint32_t>(mono.size() * 2);
    std::string out;
    out.reserve(44 + data_bytes);
    auto put16 = [&out](std::uint16_t v) {
        out.push_back(static_cast<char>(v & 0xFF));
        out.push_back(static_cast<char>(v >> 8));
    };
    auto put32 = [&out](std::uint32_t v) {
        for (int i = 0; i < 4; ++i)
            out.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
    };
    out += "RIFF";
    put32(36 + data_bytes);
    out += "WAVEfmt ";
    put32(16);
    put16(kFormatPcm);
    put16(1);
    put32(static_cast<std::uint32_t>(sample_rate));
    put32(static_cast<std::uint32_t>(sample_rate) * 2);
    put16(2);
    put16(16);
    out += "data";
    put32(data_bytes);
    for (float s : mono) {
        const float c = std::clamp(s, -1.0f, 1.0f);
        put16(static_cast<std::uint16_t>(static_cast<std::int16_t>(std::lrint(c * 32767.0f))));
    }
    return out;
}

std::optional<AsrInput> prepare_asr_input(const Pcm& pcm, const SpeechEnergyOptions& options) {
    if (pcm.seconds() > kAsrMaxSeconds)
        return std::nullopt;
    AsrInput in;
    in.source_seconds_ = pcm.seconds();
    std::vector<float> mono = resample(downmix_mono(pcm), pcm.sample_rate, kAsrSampleRate);
    in.energy_ = measure_speech(mono, kAsrSampleRate, options);
    in.mono16k_ = trim_to_speech(mono, kAsrSampleRate, in.energy_, options);
    return in;
}

} // namespace xllama::audio
