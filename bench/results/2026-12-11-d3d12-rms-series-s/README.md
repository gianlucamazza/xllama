# Series S RMS_NORM and broadcast MUL segment

The opt-in #753 candidate in [PR #1215](https://github.com/gianlucamazza/xllama/pull/1215)
ran on Xbox Series S with unified CI MSVC package `1.13.0.3890` from
`389711fe` and Qwen2.5-Coder-1.5B Q4_K_M. The experiment compared
GPU segment off and on against the console CPU baseline and the pinned
Linux CPU reference. Both GPU arms requested 99 GPU layers, enabled bias
ADD, left GPU activation quantization off, and disabled dispatch timing.
All arms captured every second prefill position with a 512-token microbatch.
The hashes identify the raw logits and metadata. The distribution JSON files
record the two ADR 0010 verdicts against the preregistered declaration.

Both GPU arms passed across 5,024 prefill positions in 16 prompts.
The max confidence bounds for the candidate were 1.035 for the KLD ratio and
0.0055 for the top-token deficit. The segment-off logits and position metadata
were byte-identical to the segment-off arm of the ADD campaign in package
`1.13.0.3872`.

The phase counts confirm GPU execution for 899 fused prefill operations and
464 fused decode operations. The increase in submissions matches the added
input flushes before CPU activation quantization. The decode counts describe
the logit probe's single generated token per prompt.

The paired timing run used `bench/prompts/long-1k.txt`, alternating AB and
BA in 20 pairs. Each arm ran greedy generation with a 4096-token context,
six threads, a 512-token microbatch, 128 generated tokens and
end-of-generation tokens ignored. Ratios are B/A with bootstrap 95%
confidence intervals.

| Metric                       | Median | 95% confidence interval |
| ---------------------------- | -----: | ----------------------: |
| Prefill throughput           | 0.9990 |        [0.9974, 1.0006] |
| Decode throughput            | 0.8633 |        [0.8587, 0.8653] |
| Time to first token          | 1.0010 |        [0.9994, 1.0026] |
| Peak working-set delta (MiB) |      0 |             [-1.0, 0.5] |

The decode regression applies to the opt-in segment with CPU activation
quantization. Default routing leaves the segment disabled. After client
disconnects during plain and tool-proposal streams, the next requests
returned HTTP 200 in 7 s and 8 s, respectively.
