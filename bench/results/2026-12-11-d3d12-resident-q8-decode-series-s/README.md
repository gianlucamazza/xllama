# Series S direct single-column Q8_K activation quantization

The opt-in #753 candidate in [PR #1219](https://github.com/gianlucamazza/xllama/pull/1219)
ran on Xbox Series S with unified CI MSVC package `1.13.0.3908` and
Qwen2.5-Coder-1.5B Q4_K_M. The GPU packs single-column Q8_K when a direct
fused RMS_NORM/MUL producer is still in the submission.

The single-column diagnostic pairs two prompts at microbatch 1 against
unified package `1.13.0.3903`. Both packages use segment and GPU
activation quantization on, bias ADD on, and dispatch timing off. All
638 prefill logit rows and their position metadata were byte-identical.
For each prompt, the separate decode phase used 170 submissions and
28 input flushes, down from 199 submissions and 57 flushes. The data and
hash files record the full phase counters and both capture identities.
The baseline package digest is recorded with its [prefill evidence](../2026-12-11-d3d12-resident-q8-series-s/README.md).

## Paired timing

Both arms use `1.13.0.3908`, bias ADD and the RMS_NORM/MUL segment.
Arm B enables GPU activation quantization. Dispatch timing is off in both
arms. The long prompt has 905 tokens, context 4096 and microbatch 512.
Both arms generate 128 tokens with EOG ignored, greedy sampling, six CPU
threads and 99 requested GPU layers. AB and BA alternate across the 20
pairs. Each ratio is B/A. Use the paired bootstrap in
`scripts/paired-bench-summary.py` with `--report prefill,decode,ttft,peak`.

This switch also enables the previously measured prefill acceleration.
The cross-package control above isolates the single-column change in
phase counters. The timing below measures the effect of the complete
activation-quantization switch on this package.

| Metric                       | Median | 95% confidence interval |
| ---------------------------- | -----: | ----------------------: |
| Prefill throughput           | 1.2089 |        [1.2079, 1.2102] |
| Decode throughput            | 1.0434 |        [1.0399, 1.0465] |
| Time to first token          | 0.8272 |        [0.8264, 0.8279] |
| Peak working-set delta (MiB) |      5 |                  [5, 6] |

Every pair recorded 56 fewer prefill submissions and 278 additional
prefill dispatches. For 128 generated tokens, the candidate used 3,712
fewer decode submissions and 3,712 additional dispatches. That is 29
fewer submissions per generated token. The segment and GPU activation
quantization remain opt-in.

After a client disconnected during plain and tool-proposal streams, the
next requests returned HTTP 200 in 7 s and 8 s, respectively. The phase
receipts confirm that the fused path ran. The validation restored the
console settings and the previous application state.
