// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

// Inter-token latency (ITL) from per-token decode instants.
//
// The decode loops (decode_loop.h, decode_loop_ort.h) stamp one steady_clock
// instant per generated token, at the point the token is counted in n_gen_tok:
// right after it is sampled, before the next forward pass. The gap between two
// consecutive stamps is therefore one decode step: forward pass, sampling and
// the per-token host work. It is NOT the gap between streamed text pieces: a
// piece can be empty (a dropped special token) or held back by the ORT
// tokenizer stream until a UTF-8 sequence completes, so on_token is not one
// call per token.
//
// The first token has no predecessor in the decode stream; its latency is
// TTFT (ttft_ms), so it contributes no ITL sample. With prompt-lookup
// speculation, tokens committed from one verify batch arrive together and their
// gaps are near zero; that is the latency a stream reader sees.

#include <algorithm>
#include <chrono>
#include <optional>
#include <vector>

namespace xllama {

using TokenClock = std::chrono::steady_clock;

/// Gaps between consecutive token instants, in milliseconds. Fewer than two
/// instants yield no sample.
inline std::vector<double> inter_token_latencies_ms(const std::vector<TokenClock::time_point>& t) {
    std::vector<double> out;
    if (t.size() < 2)
        return out;
    out.reserve(t.size() - 1);
    for (std::size_t i = 1; i < t.size(); ++i)
        out.push_back(std::chrono::duration<double, std::milli>(t[i] - t[i - 1]).count());
    return out;
}

/// Nearest-rank percentile: the smallest sample such that at least |pct| percent
/// of the samples are less than or equal to it. With N samples sorted
/// ascending, the 1-based rank is ceil(pct * N / 100), computed in integers so
/// no rounding moves a rank. The result is always an observed sample, never an
/// interpolation. No samples, or |pct| outside [1, 100], yield nullopt.
inline std::optional<double> percentile_nearest_rank(std::vector<double> samples, int pct) {
    if (samples.empty() || pct < 1 || pct > 100)
        return std::nullopt;
    const std::size_t n = samples.size();
    const std::size_t rank = (static_cast<std::size_t>(pct) * n + 99) / 100; // ceil, >= 1
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(rank - 1),
                     samples.end());
    return samples[rank - 1];
}

/// ITL p50 / p95 / p99 in milliseconds. Each is nullopt when fewer than two
/// tokens were generated: no gap was measured, which is not a zero gap.
struct ItlPercentiles {
    std::optional<double> p50;
    std::optional<double> p95;
    std::optional<double> p99;
};

inline ItlPercentiles itl_percentiles(const std::vector<TokenClock::time_point>& token_times) {
    const std::vector<double> itl = inter_token_latencies_ms(token_times);
    return {percentile_nearest_rank(itl, 50), percentile_nearest_rank(itl, 95),
            percentile_nearest_rank(itl, 99)};
}

} // namespace xllama
