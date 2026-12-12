# Series S direct prefill Q8 activation quantization

The opt-in #753 candidate in [PR #1217](https://github.com/gianlucamazza/xllama/pull/1217)
ran on Xbox Series S with unified CI MSVC package `1.13.0.3903` and
Qwen2.5-Coder-1.5B Q4_K_M. The operator keeps a direct fused
RMS_NORM/MUL result in the current submission for GPU activation
quantization and the following weight products.

A matched prompt with both switches on in packages `1.13.0.3890` and
`1.13.0.3903` showed 398 and 340 prefill submissions respectively.
All 58 removed submissions were input flushes. The prefill dispatch
count and the decode phase counters were unchanged. The two captures
cover the same 338 prefill positions and match byte for byte.

The full candidate model comparison against the archived RMS CPU arms
passed ADR 0010 at 5,024 prefill positions across 16 prompts. All candidate
logit dumps and position sidecars also match the earlier RMS segment
with CPU activation quantization byte for byte.

## Paired timing

The 20 matched pairs used the unified candidate package with the segment
enabled in both arms. Arm B also enabled GPU activation quantization.
Ratios use B/A and the intervals use a paired bootstrap.

| Metric                       | Median | 95% confidence interval |
| ---------------------------- | -----: | ----------------------: |
| Prefill throughput           | 1.2095 |        [1.2074, 1.2111] |
| Decode throughput            | 0.9997 |        [0.9958, 1.0040] |
| Time to first token          | 0.8268 |        [0.8257, 0.8283] |
| Peak working-set delta (MiB) | 6.0000 |        [5.0000, 6.0000] |

The disconnect gate passed for plain and tool-proposal streams.

Every timed pair recorded 276 more prefill dispatches and 54 fewer
prefill submissions with GPU activation quantization. Decode dispatch
and submission counts matched in all pairs.
