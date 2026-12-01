# ADR 0017: Arithmetic contract for GPU q8 activation quantization

Status: Accepted, 2026-12-01, under the maintainer's delegation in the #694 research phase. Applies to the d3d12 GGML backend ([#753](https://github.com/gianlucamazza/xllama/issues/753)). It changes no code, default or gate by itself: each implementation still passes the verification order below.

## Context

Before every d3d12 `MUL_MAT` the CPU packs the F32 activations into q8 blocks: Q8_0 for Q4_0 weights and Q8_K for the other five types (`d3d12_quantize_activations` in the d3d12 backend, `src/bridge/ggml_d3d12*.cpp`). This has two costs.

- **Time.** On Series S it costs 3.25 ms of a Qwen2.5-Coder-3B decode token and 26 ms of a 247-token LFM2.5-1.2B prefill. Both figures are in the [December 1 checkpoint](../research/gpu-acceleration-report.md#time-budget-per-token-from-committed-receipts).
- **Segment boundaries.** A matmul whose input was produced on the GPU in the same submission cannot be packed by the CPU, so the backend ends the submission first. A contiguous GPU segment (`RMS_NORM` + `MUL` → q8 → matmul) is therefore impossible without a GPU quantizer. [gguf-gpu-decode.md](../gguf-gpu-decode.md#remaining-cuts-and-the-order-to-remove-them-proposal) already states that this change of arithmetic contract needs a decision first.

Today's contract is implicit: the GPU kernels consume exactly the bytes ggml-cpu produced. Three fork implementations exist ([verdicts](../community-forks.md#per-commit-verdicts-2026-12-01-589-590)):

- **Chorss (`6d8ad64`, `621985e`).** Reproduces the console CPU path step by step and is bit-identical on the host.
- **Christopher Bearman (`5d797e1`).** Allows ±1 per quant and a 10⁻⁵ relative difference in the block scale.
- **Sco-a.** Skips q8 entirely with F32 activations.

The CPU reference itself depends on the build. The console's MSVC `/arch:AVX2` ggml-cpu uses the AVX2 `quantize_row_q8_0` (`id = 127/amax`, ties to even) and `quantize_row_q8_K_ref`. A build without AVX2 uses `quantize_row_q8_0_ref` (`id = 1/d`, ties away from zero). The Series S GPU flushes fp32 subnormals even when the shader asks to preserve them ([§7a](../uwp-constraints.md#7a--fp32-denormals-are-flushed-on-the-d3d12-gpu-series-s)).

## Decision

1. **The contract is byte identity with a named CPU function and build.** A GPU quantizer must produce the same block bytes as `quantize_row_q8_0` in the MSVC `/arch:AVX2` x64 ggml-cpu build at the current pin (for Q8_0), and `quantize_row_q8_K_ref` (for Q8_K). This includes the fp16 scale and, for Q8_K, the `bsums`. The ADR names functions, not "ggml-cpu". A pin bump or a build-flag change that alters the reference reopens it. Rechecked at the v0.8.0 pin `8642541b`: both functions are unchanged against `d8123504`.
2. **One class of difference is allowed: subnormal inputs flushed by the device.** The allowance applies only where the console flushes, and only to blocks whose result differs solely by treating subnormal inputs as zero, as the bias ADD contract (#757) does. The test suite must enumerate these blocks explicitly.
3. **No tolerance contract.** A quantizer that allows ±1 per quant or a relative scale error is not admitted under this ADR. It would make a GPU segment's logits depend on rounding paths that ADR 0010's reference spread does not measure. An F32-activation matmul (no q8) is a different kernel with its own ADR 0010 control, not an implementation of this contract.
4. **Verification order:**
   - a host twin of the kernel's arithmetic against the named functions, over ties, subnormals, zero, NaN and Inf blocks, and random rows of real activations;
   - a WARP run of the HLSL;
   - a Series S selftest row with `d3d12_ran=1` and a byte comparison;
   - an ADR 0010 full-model control with the knob on;
   - a paired performance campaign.
     The knob stays opt-in and off until all of these pass.

## Alternatives and consequences

- **ADR 0010 tolerance only.** Accept any quantizer whose full-model logits pass ADR 0010. This is cheaper to implement, but the evidence would hold only for the models and prompts measured, and every later kernel change would need a full control.
- **Keep the CPU quantize.** This keeps every segment boundary and the per-token cost measured above.

Byte identity costs more shader work. Divisions and the fp16 conversion must be done exactly on integers. The in-tree host twin of experiment E1 ([#753](https://github.com/gianlucamazza/xllama/issues/753)), an independent implementation compared byte for byte with the named functions, shows this is feasible at SM 6.4; Chorss's fork quantizer (`6d8ad64`, `621985e`) is prior art only, and no fork code is taken. In exchange, any GPU segment can be checked against the CPU at the block level, and no new reference spread is needed.

## Exceptions and review

A measured case where byte identity is unachievable on the console beyond the subnormal class above reopens this ADR, as do a change to the pinned ggml quantizers or a change to the UWP build's CPU flags. Record the affected blocks, the measured logit effect under ADR 0010, and the owner.
