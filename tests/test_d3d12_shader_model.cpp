// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/d3d12_shader_model.h"

#include <doctest/doctest.h>

#include <vector>

using namespace xllama;

namespace {

// A runtime that knows models up to `runtime_max` and a device whose highest
// supported model is `device_max`. CheckFeatureSupport returns the lower of the
// request and the device's model, or E_INVALIDARG for an unknown request.
struct FakeRuntime {
    unsigned runtime_max;
    unsigned device_max;
    std::vector<unsigned> requests;

    std::int32_t operator()(unsigned requested, unsigned* highest) {
        requests.push_back(requested);
        if (requested > runtime_max)
            return kD3d12HresultInvalidArg;
        *highest = requested < device_max ? requested : device_max;
        return 0;
    }
};

} // namespace

TEST_CASE("d3d12_shader_model: runtime knows 6.9, first query answers") {
    FakeRuntime rt{0x69, 0x66, {}};
    const auto r = d3d12_query_shader_model([&](unsigned m, unsigned* h) { return rt(m, h); });
    CHECK(r.known);
    CHECK(r.highest == 0x66);
    CHECK(rt.requests == std::vector<unsigned>{0x69});
    CHECK(d3d12_shader_model_meets_6_4(r));
    CHECK(d3d12_shader_model_decline_reason(r).empty());
    CHECK(d3d12_shader_model_text(r.highest) == "6.6");
}

TEST_CASE("d3d12_shader_model: runtime knows up to 6.5, steps down on E_INVALIDARG") {
    FakeRuntime rt{0x65, 0x67, {}};
    const auto r = d3d12_query_shader_model([&](unsigned m, unsigned* h) { return rt(m, h); });
    CHECK(r.known);
    CHECK(r.highest == 0x65);
    CHECK(rt.requests == std::vector<unsigned>{0x69, 0x68, 0x67, 0x66, 0x65});
    CHECK(d3d12_shader_model_meets_6_4(r));
}

TEST_CASE("d3d12_shader_model: device reporting 6.3 is declined with the model named") {
    FakeRuntime rt{0x69, 0x63, {}};
    const auto r = d3d12_query_shader_model([&](unsigned m, unsigned* h) { return rt(m, h); });
    CHECK(r.known);
    CHECK(r.highest == 0x63);
    CHECK_FALSE(d3d12_shader_model_meets_6_4(r));
    CHECK(d3d12_shader_model_decline_reason(r) ==
          "adapter shader model 6.3 is below 6.4 (dot4add_i8packed)");
}

TEST_CASE("d3d12_shader_model: device reporting exactly 6.4 is accepted") {
    FakeRuntime rt{0x64, 0x64, {}};
    const auto r = d3d12_query_shader_model([&](unsigned m, unsigned* h) { return rt(m, h); });
    CHECK(r.highest == 0x64);
    CHECK(d3d12_shader_model_meets_6_4(r));
}

TEST_CASE("d3d12_shader_model: every request E_INVALIDARG ends the walk and declines") {
    int calls = 0;
    const auto r = d3d12_query_shader_model([&](unsigned, unsigned*) {
        ++calls;
        return kD3d12HresultInvalidArg;
    });
    CHECK(calls == 11); // 6.9 .. 6.0, then 5.1: no infinite loop
    CHECK_FALSE(r.known);
    CHECK_FALSE(d3d12_shader_model_meets_6_4(r));
    CHECK(d3d12_shader_model_decline_reason(r) ==
          "shader model query failed (hr=0x80070057); kernels need 6.4");
}

TEST_CASE("d3d12_shader_model: another failure stops the walk without evidence") {
    int calls = 0;
    const auto r = d3d12_query_shader_model([&](unsigned, unsigned*) {
        ++calls;
        return static_cast<std::int32_t>(0x80004005u); // E_FAIL
    });
    CHECK(calls == 1);
    CHECK_FALSE(r.known);
    CHECK_FALSE(d3d12_shader_model_meets_6_4(r));
}
