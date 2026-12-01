// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Host twin of the GPU q8 activation quantizer (ADR 0017 E1, #753). Independent
// implementation; prior art: Chorss's GPU quantizer (see docs/community-forks.md).
//
// The functions reconstruct, in portable C++17, the arithmetic a cs_6_4 kernel
// has to match so a GPU q8 block is byte-identical to the console CPU reference:
// ggml-cpu's x86 AVX2 quantize_row_q8_0, and quantize_row_q8_K_ref. Division and
// the fp16 conversion are integer bit-ops with fixed-trip loops (no float
// division) so the same steps port to HLSL SM 6.4. Host only: no kernel, knob,
// default or backend path.
#pragma once

#include <cstdint>

namespace xllama {

// Bytes in one Q8_0 block: little-endian fp16 d, then 32 int8 quants.
inline constexpr int kD3d12Q80BlockBytes = 34;
// Bytes in one Q8_K block: little-endian fp32 d, 256 int8 quants, 16 int16 bsums.
inline constexpr int kD3d12Q8KBlockBytes = 292;
inline constexpr int kD3d12Q80BlockK = 32;
inline constexpr int kD3d12Q8KBlockK = 256;

// IEEE 754-2008 binary32 a/b, roundTiesToEven, on the operands' bit patterns.
// Specials follow x86 DIVSS: if a is NaN, return a with the quiet bit (bit 22)
// set; else if b is NaN, return b quieted; inf/inf and 0/0 yield the x86 default
// QNaN 0xFFC00000; finite/0 and inf/finite yield signed inf; finite/inf and
// 0/finite yield signed zero. The sign of a numeric result is the XOR of the
// operand signs. Subnormal operands and results are preserved. Only 32-bit
// integer operations and fixed-trip loops; no float division.
std::uint32_t d3d12_f32_div_rn(std::uint32_t a, std::uint32_t b);

// F16C VCVTPS2PH with immediate 0 (roundTiesToEven) on a binary32 bit pattern.
// Results with magnitude >= 65520 become signed inf. fp32 zeros and subnormals
// become signed zero. Inf keeps its sign. A NaN keeps its sign, sets the quiet
// bit, and keeps the top payload bits. fp16 subnormal results are rounded
// correctly.
std::uint16_t d3d12_f32_to_f16_rn(std::uint32_t a);

// Pack k F32 values into Q8_0 blocks of kD3d12Q80BlockBytes bytes each.
//
// Precondition: k >= 0 and k % 32 == 0. On violation the function returns false
// and writes nothing (it does not drop a tail). k == 0 is success and a no-op;
// x and out may then be null.
//
// For each block of 32: amax is the AVX2 reduction of |x| (sign bit cleared),
// combining the four 8-wide vectors in load order, then the high/low 128-bit
// halves, then the 64-bit halves, then the two scalars. Each lane max is
// (a > b ? a : b), matching MAXPS NaN behaviour. d = f16(amax / 127) via
// d3d12_f32_div_rn and d3d12_f32_to_f16_rn. The inverse scale is 127 / amax
// when amax is not 0, else 0 (both divisions via d3d12_f32_div_rn). Each
// quant is x * id, rounded half to even like CVTPS2DQ (NaN or out of int32
// range -> INT_MIN) and saturated to [-128, 127] as PACKSSDW/PACKSSWB.
bool d3d12_quantize_q8_0_emulate(const float* x, std::int64_t k, void* out);

// Pack k F32 values into Q8_K blocks of kD3d12Q8KBlockBytes bytes each.
//
// Precondition: k >= 0 and k % 256 == 0. On violation the function returns
// false and writes nothing. k == 0 is success and a no-op; x and out may then
// be null.
//
// For each block of 256: max is the signed value of largest |x|, first index
// winning ties, a NaN never winning. It is computed as 32 lanes of 8 values
// (indices t, t+32, …, t+224) plus a pairwise tree (larger |x| wins; equal |x|
// keeps the smaller index) so a 32-thread group matches a serial first-index
// search. If no |x| > 0 (including an all-NaN block), all 292 bytes are zero.
//
// Otherwise iscale = -127 / max via d3d12_f32_div_rn. Each q is
// min(127, nearest_int(iscale * x)) with the product rounded to fp32 before
// the magic-number nearest_int (no FMA); a non-finite product yields 0.
// bsums[g] is the int16 sum of q[16g .. 16g+15]. d = 1 / iscale via
// d3d12_f32_div_rn.
//
// When |max| is so small that iscale overflows to inf (ggml's nearest_int is
// then undefined), every q is 0 and d is 0. When max is ±inf, iscale is ±0
// and d is the matching signed inf.
bool d3d12_quantize_q8_K_emulate(const float* x, std::int64_t k, void* out);

} // namespace xllama
