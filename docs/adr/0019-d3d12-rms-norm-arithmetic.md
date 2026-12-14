# ADR 0019 — Arithmetic contract for D3D12 RMS_NORM + MUL

**Status:** Proposed

## Context

The #753 GPU segment will eventually keep the normalization preceding a
weight product on the GPU. RMS_NORM is a reduction. Its result depends on the
order and precision of the sum, and a GPU tree reduction followed by
reciprocal square root will generally round differently from the CPU loop.
[ADR 0017](0017-gpu-q8-activation-quantization.md) owns the separate Q8
quantizer contract.

## Decision

Qualify F32 RMS_NORM and its broadcast MUL against the pinned ggml-cpu
`ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>` on Windows
MSVC Release with the shipping `/arch:AVX2` path. Record the package,
llama.cpp pin and compiler flags with each reference dump. Also capture the
unfused CPU norm when its intermediate remains visible to another consumer.
The CPU computes each square in float, accumulates in `ggml_float` (double),
rounds the mean to float, and forms the scale with `1.0f / sqrtf(mean + eps)`.
The fused path multiplies by the scale and the broadcast weight.

Operator parity applies to rows with finite F32 inputs and broadcast weights
for which the reference produces a positive finite `mean + eps` and finite
outputs. Use a finite positive normal epsilon for qualification. A zero
denominator, including when a subnormal epsilon flushes to zero, or a
reference square that overflows to infinity places the row outside this
comparison domain.

Reuse the `1e-7` operator NMSE limit from
[ADR 0010](0010-logit-parity-reference-spread.md) per tested output tensor
against that CPU result. Record max
absolute error and reject non-finite results for finite supported inputs.
For zero reference energy, require zero output after applying the
[Series S DAZ/FTZ rule](../uwp-constraints.md#7a--fp32-denormals-are-flushed-on-the-d3d12-gpu-series-s).
For the DAZ/FTZ reference, flush each subnormal float operand and
each rounded subnormal float result to signed zero. This includes the
square, mean conversion, scale computation and both multiplies. Keep the
double accumulation in its original precision. Record the raw and
DAZ/FTZ comparisons separately. Accept the latter only on a device with receipt evidence of
that behavior. Every padding byte must be preserved.

Use the actual pinned GGML graph to determine whether the norm and multiply
may be paired. Both operations must belong to the same backend split.
If a consumer of the norm intermediate requires it, preserve that
intermediate at its original boundary. For the first implementation, decline
fusion in that situation. Reject unsupported layouts in scheduling so they
reach their existing CPU path.

## Validation

- Test real prefill and decode shapes and small fixtures for signed zero,
  subnormals, mixed magnitudes, epsilon, a broadcast weight, padded strides
  and aliased views. Test both a successful pair and a forced CPU split.
- Run the opt-in path on WARP and the MSVC CI package on Series S. Apply
  ADR 0010 model-level logit gates and compare the flag-off output with the
  control byte for byte.
- Apply the separate ADR 0017 byte-identity gate to the quantizer using the
  exact same F32 input in both arms. End-to-end logits cover the effect of
  changes from normalization before quantization.
