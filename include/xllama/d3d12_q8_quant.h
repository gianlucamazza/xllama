// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Host twin of a GPU q8 activation quantizer for the d3d12 GGML backend
// (ADR 0017, docs/adr/0017-gpu-q8-activation-quantization.md). A GPU kernel
// must produce the same block bytes as the console's CPU reference: ggml-cpu's
// x86 AVX2 quantize_row_q8_0 for block_q8_0 and quantize_row_q8_K_ref for
// block_q8_K. These functions spell out the arithmetic such a kernel can use at
// shader model 6.4: fp32 division and fp16 conversion done exactly on integers,
// because D3D12 does not round fp32 division correctly. Tests compare them with
// ggml byte for byte (tests/test_d3d12_q8_quant.cpp); a kernel is then compared
// with them.
//
// Based on the opt-in GPU quantizer by Chorss (Chorss/xllama 6d8ad64, 621985e,
// MIT), taken as the host twin only. No kernel, knob or backend change here.
// Portable: no WinRT, no D3D12, no ggml types.
#pragma once

#include <cstdint>

namespace xllama {

inline constexpr int kD3d12Q8_0BlockBytes = 34;  // fp16 d + int8 qs[32]
inline constexpr int kD3d12Q8_KBlockBytes = 292; // float d + int8 qs[256] + int16 bsums[16]
// Lanes of one q8_K block in the kernel's reduction tree (8 values per lane).
inline constexpr int kD3d12QuantQ8KLanes = 32;

// a / b on fp32 bit patterns, correctly rounded to nearest even, with x86
// divss NaN, infinity and zero rules (the first NaN operand, quieted).
std::uint32_t d3d12_f32_div_rn(std::uint32_t a, std::uint32_t b);

// fp32 bit pattern to fp16, round to nearest even, as F16C _mm_cvtps_ph(x, 0).
std::uint16_t d3d12_f32_to_f16_rn(std::uint32_t a);

// One row of k floats (k % 32 == 0) into k / 32 block_q8_0, as the kernel does.
void d3d12_quantize_q8_0_emulate(const float* x, int k, std::uint8_t* out);

// One row of k floats (k % 256 == 0) into k / 256 block_q8_K, as the kernel
// does: a parallel first-index maximum over kD3d12QuantQ8KLanes lanes, bsums
// from lane pairs. A block with no |x| above zero is written as all zeros.
void d3d12_quantize_q8_K_emulate(const float* x, int k, std::uint8_t* out);

} // namespace xllama
