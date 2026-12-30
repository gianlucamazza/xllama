# Four-worker CPU parity on Linux (2026-12-30)

This run addresses the full-checkpoint worker check in [#480](https://github.com/gianlucamazza/xllama/issues/480). Both arms used four CPU threads for batch and decode. The [capture tools](../../../../bench/moe-streaming/README.md#running-the-8b-campaign) checked both counts on each context. These counts describe the configured thread pool. They do not measure simultaneous worker activity for each operator.

| LFM2.5 Q4_K_M              | Declaration committed before streaming                                          | Resident rows | 2 slots | 512 slots | Maximum absolute difference |
| -------------------------- | ------------------------------------------------------------------------------- | ------------- | ------- | --------- | --------------------------- |
| [8B-A1B](8b/report.json)   | [f99ebbaa](../../../../bench/moe-streaming/parity-preparation-8b-v080-t4.json)  | 24            | 24/24   | 24/24     | 0                           |
| [24B-A2B](24b/report.json) | [637b1739](../../../../bench/moe-streaming/parity-preparation-24b-v080-t4.json) | 24            | 24/24   | 24/24     | 0                           |

## Protocol

- Built candidate `e42300d9` with the optional CPU patch on llama.cpp `8642541b` in the Debug `linux-moe` preset. Both arms call the same per-expert CPU kernel, with fusion and repacking off. The streamed path holds the slice between worker barriers.
- Used `XLLAMA_MOE_THREADS=4` and `GGML_CPU_DISABLE_FUSION=1`. Each checkpoint kept its own previous prompts, tokenizer, teacher-forced IDs, six positions, cache profiles and thresholds. The resident row hashes matched the previous single-thread references. Each reference passed preflight and was committed locally before either of its streamed arms ran.
- The two cache sizes ran concurrently. Each report compares the streamed logits against the corresponding four-thread reference. Every pair had zero NMSE, the same top token and full top-10 overlap. The original single-thread campaigns remain separate.
- Each directory contains the resident input record, two stream summaries, the build record, the sealed receipt and the verifier report. Logical reads include page cache hits. Raw rows stay outside Git.

## Limits

These runs test numerical agreement. The [native fixtures](../../../../tests/test_moe_expert_stream.cpp) cover injected read errors and cancellation. The [readiness report](../../moe-upstream-readiness.md#supported-scope-of-the-optional-cpu-path) describes the feature limits. Total session memory admission, held-file I/O on Windows, Xbox package validation and GPU execution remain open. No timing or physical SSD throughput conclusion follows from this campaign.

## Cache checks

On the same candidate, the optional Linux suite passed the native fixture cases. A separate default build without the optional patches passed CTest. For [#479](https://github.com/gianlucamazza/xllama/issues/479) we compiled the portable cache test alone with GCC, ASan and UBSan against the instrumented `ggml-base` from `linux-asan` with `XLLAMA_ENABLE_UBSAN=ON`. The cache tests and the separate `test-admission-allocation` executable passed with leak detection enabled. The cache tests use a fake synchronous Reader, including for cancellation and worker lifetime checks. They do not exercise pending Windows I/O.
