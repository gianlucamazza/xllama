// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <cstddef>

namespace xllama {

// One nonempty, densely packed row of pinned ggml-cpu F32 RMS_NORM + MUL.
// This is a CPU test reference, including the separately measured DAZ/FTZ mode.
inline void d3d12_rms_norm_mul_reference(const float* input, const float* weight, float* output,
                                         std::size_t count, float epsilon, bool daz_ftz) {
    const auto f32 = [daz_ftz](float value) {
        return daz_ftz && std::fpclassify(value) == FP_SUBNORMAL ? std::copysign(0.0f, value)
                                                                 : value;
    };
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float x = f32(input[i]);
        sum += static_cast<double>(f32(x * x));
    }
    const float mean = f32(static_cast<float>(sum / static_cast<double>(count)));
    const float root = f32(std::sqrt(f32(mean + f32(epsilon))));
    const float scale = f32(1.0f / root);
    for (std::size_t i = 0; i < count; ++i)
        output[i] = f32(f32(f32(input[i]) * scale) * f32(weight[i]));
}

} // namespace xllama
