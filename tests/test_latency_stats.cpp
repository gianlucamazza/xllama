// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/latency_stats.h"

#include <chrono>
#include <vector>

using xllama::TokenClock;

namespace {

std::vector<TokenClock::time_point> instants(std::initializer_list<int> offsets_ms) {
    const TokenClock::time_point t0{};
    std::vector<TokenClock::time_point> out;
    for (int ms : offsets_ms)
        out.push_back(t0 + std::chrono::milliseconds(ms));
    return out;
}

} // namespace

TEST_CASE("latency_stats: the first token is TTFT, not an ITL sample") {
    CHECK(xllama::inter_token_latencies_ms({}).empty());
    CHECK(xllama::inter_token_latencies_ms(instants({250})).empty());

    const std::vector<double> itl = xllama::inter_token_latencies_ms(instants({250, 260, 285}));
    REQUIRE(itl.size() == 2);
    CHECK(itl[0] == doctest::Approx(10.0));
    CHECK(itl[1] == doctest::Approx(25.0));
}

TEST_CASE("latency_stats: no gap measured is unavailable, never zero") {
    for (const auto& t : {instants({}), instants({7})}) {
        const xllama::ItlPercentiles p = xllama::itl_percentiles(t);
        CHECK_FALSE(p.p50.has_value());
        CHECK_FALSE(p.p95.has_value());
        CHECK_FALSE(p.p99.has_value());
    }
    // Two tokens: one real gap, so every percentile is that gap.
    const xllama::ItlPercentiles one = xllama::itl_percentiles(instants({0, 12}));
    REQUIRE(one.p50.has_value());
    CHECK(*one.p50 == doctest::Approx(12.0));
    CHECK(*one.p99 == doctest::Approx(12.0));
}

TEST_CASE("latency_stats: nearest-rank percentile picks an observed sample") {
    using xllama::percentile_nearest_rank;
    CHECK_FALSE(percentile_nearest_rank({}, 50).has_value());
    CHECK_FALSE(percentile_nearest_rank({1.0}, 0).has_value());
    CHECK_FALSE(percentile_nearest_rank({1.0}, 101).has_value());

    // Unsorted input; rank = ceil(pct * N / 100).
    const std::vector<double> four{40.0, 10.0, 30.0, 20.0};
    CHECK(*percentile_nearest_rank(four, 50) == 20.0);  // rank 2
    CHECK(*percentile_nearest_rank(four, 51) == 30.0);  // rank ceil(2.04) = 3
    CHECK(*percentile_nearest_rank(four, 95) == 40.0);  // rank 4
    CHECK(*percentile_nearest_rank(four, 100) == 40.0); // the maximum
    CHECK(*percentile_nearest_rank(four, 1) == 10.0);   // the minimum

    // Integer ranks are exact where floating point would land on 18.999...:
    // 95 * 20 / 100 = 19 exactly, so p95 is the 19th sample, not the 20th.
    std::vector<double> twenty;
    for (int i = 1; i <= 20; ++i)
        twenty.push_back(static_cast<double>(i));
    CHECK(*percentile_nearest_rank(twenty, 95) == 19.0);
    CHECK(*percentile_nearest_rank(twenty, 99) == 20.0);
    CHECK(*percentile_nearest_rank(twenty, 50) == 10.0);
}

TEST_CASE("latency_stats: one slow step shows in the tail, not the median") {
    // 100 tokens: 98 gaps of 10 ms and one 200 ms stall (99 gaps).
    std::vector<TokenClock::time_point> t;
    const TokenClock::time_point t0{};
    int ms = 0;
    for (int i = 0; i < 100; ++i) {
        t.push_back(t0 + std::chrono::milliseconds(ms));
        ms += (i == 50) ? 200 : 10;
    }
    const xllama::ItlPercentiles p = xllama::itl_percentiles(t);
    CHECK(*p.p50 == doctest::Approx(10.0));
    CHECK(*p.p95 == doctest::Approx(10.0));  // rank ceil(94.05) = 95 of 99
    CHECK(*p.p99 == doctest::Approx(200.0)); // rank ceil(98.01) = 99 of 99
}
