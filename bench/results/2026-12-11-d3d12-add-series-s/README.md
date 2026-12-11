# Series S projection and bias ADD control

This is the #753 opt-in projection and adjacent bias ADD control from
[PR #1211](https://github.com/gianlucamazza/xllama/pull/1211). The Xbox
Series S ran the unified CI MSVC package `1.13.0.3872` from `28b81950`
with Qwen2.5-Coder-1.5B Q4_K_M. Both arms enable bias ADD and request 99
GPU layers. Arm B also enables the D3D12 segment switch.

The prefill capture compares raw FP32 logits and position metadata across
the 16 declared prompts. The hashes identify the source dumps.
`logit-identity.json` records the per-prompt byte comparisons.
`phase-off.txt` and `phase-on.txt` record the D3D12 activity for those
captures. The WARP v5 receipts preserve the distribution and product
comparisons for the pinned synthetic model fixture.

`series-s-3866-segment-layout.txt` preserves the earlier dispatch-timed
layout trace from unified package `1.13.0.3866` (`16b7955c`). The
layer-zero Q projection and bias ADD are dispatches 0 and 1 in the same
submission in prefill and decode. The timing campaign uses the later
package with dispatch timing disabled.

The WARP fixture changes bias offloading with the segment switch. The
Series S logits comparison isolates the tracker by enabling bias ADD in
both arms. WARP product capture splits submissions to read intermediate
tensors, and the Series S phase counters verify tracker execution.

The paired timing run uses the repository's `bench-paired-knob.sh` with
`bench/prompts/long-1k.txt`, alternating AB and BA in 20 pairs. Each arm
runs greedy generation with a 4096-token context, six threads, a 512-token
microbatch, 128 generated tokens and end-of-generation tokens ignored. The
arm checks verify the segment and bias settings and require tracked bias
submissions only in B. The bootstrap report uses
`paired-bench-summary.py --report prefill,decode,ttft,peak`.

Across the 20 pairs the candidate-to-control medians were 0.9994 for
prefill throughput, 0.9978 for decode throughput and 1.0005 for time to first
token. The median peak working-set delta was 0 MiB. The intervals for all
three runtime ratios included 1. The paired receipts cover this model and
configuration on Series S.
The prefill and decode dispatch and submission counts matched in every
pair. After client disconnects during both plain and tool-proposal streams,
the next requests returned HTTP 200 in 7 s and 8 s.
