# Series S resident split SwiGLU

The opt-in candidate in [PR #1221](https://github.com/gianlucamazza/xllama/pull/1221)
ran on Xbox Series S with unified CI MSVC package `1.13.0.3914` and
Qwen2.5-Coder-1.5B Q4_K_M. The split F32 gate and up activations pass
through SwiGLU and feed activation packing on the GPU. The timed arms
both enabled bias ADD, the segment and GPU activation quantization.
Only `d3d12-swiglu.txt` differs between the arms. The switch is off by
default.

## Model control

The phase receipt compares two prompts with the switch off and on. Both
prompts had 340 and 311 prefill submissions respectively, and 170 and 142
single-token decode submissions. The active branch records 56 SwiGLU
dispatches in prefill and 28 in decode per prompt. For those prompts it
also records 27 prefill scratch flushes, with zero in decode. The same
declaration and CPU inputs as the [RMS campaign](../2026-12-11-d3d12-rms-series-s/README.md)
bind the 16-prompt ADR 0010 comparison.

ADR 0010 passed on 5,024 prefill positions across the 16 prompts. The
KLD ratio upper bound was 1.0244 against 1.95 and the upper bound on the
top-token agreement deficit was 0.00813 against 0.01.

## Paired timing

The 20 matched pairs used `bench/prompts/long-1k.txt` and alternating AB
and BA order. Both arms used 4,096 context, microbatch 512, 99 requested
GPU layers, six CPU threads, greedy sampling, 128 generated tokens with
EOG ignored, and dispatch timing off. Ratios use B/A and the intervals
use the paired bootstrap in `scripts/paired-bench-summary.py`.

| Metric                       | Median | 95% confidence interval |
| ---------------------------- | -----: | ----------------------: |
| Prefill throughput           | 1.0346 |        [1.0338, 1.0352] |
| Decode throughput            | 1.1353 |        [1.1310, 1.1399] |
| Time to first token          | 0.9665 |        [0.9660, 0.9674] |
| Peak working-set delta (MiB) |      0 |                  [0, 0] |

Every pair saved 28 prefill submissions and added 56 prefill dispatches.
For 128 generated tokens, the candidate saved 3,584 decode submissions
and added 7,168 decode dispatches. This saves 28 submissions per token.

The plain and tool-proposal disconnect checks both recovered within 7 s.
The resulting log records the client-disconnected abort and verifies
that SwiGLU ran. The validation restored the console settings and app
state.
