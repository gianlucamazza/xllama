# ADR 0010 control, LFM2.5-1.2B, rerun after the shared D3D12 submission path (2026-11-30)

The GPU control of `lfm25-1.2b-instruct` (QAD Q4_0) run again, unchanged,
after the GGML D3D12 backend moved onto the shared submission path
(#877, #887, #888, #889, #891, #897, #900). It answers the "CPU reference
logits" item of [#714](https://github.com/gianlucamazza/xllama/issues/714):
did that work change what the GPU path computes?

**Verdict: PASS on both parts, and every dump is byte-identical to the
[2026-11-16 control](../2026-11-16-adr0010-control-lfm25-1.2b/README.md).**

## Declaration

[`declaration.json`](declaration.json) is the file of the 2026-11-16 control
(SHA-256 `f9390695d0dc394fcbbe0b37541f83bed7b055a8017f7a4159c806faef4317cc`,
merged in PR #465 on 2026-11-15). Nothing was declared for this run: the
limits, the prompts and the floor are the ones frozen then, before this code
existed. The prompts are in that control's `prompts/` directory.

## Run

- Xbox Series S, Game designation. Package `xllama_1.12.0.2988_x64.msix`, CI
  `build-uwp` run 46475224408, SHA-256
  `eaf7603ecca052463881c34b7341ac94e2bf424a68a4d0ca7fa8988b9368acf9`, built
  from `c64e6528` (PR #905's head, with `main` merged at `d06f3e77`).
- That source contains the whole stack above. It does not contain the fault
  probe (#908), which adds a headless flag and gives two selftest helpers
  external linkage; it changes no code a chat or a logit dump runs.
- Console GPU arm: `gpu_layers` 99, 17 of 17 layers offloaded. Console CPU
  arm: `gpu_layers` 0. UI process, autopilot `wait_idle` and `dump_logits`,
  one app start per prompt, `n_ubatch` 512, logit stride 2, as on 2026-11-16.
- Host floor arm: a Release build of the current tree with
  `GGML_CPU_REPACK=OFF`, the floor the declaration names.
- Model: the catalogue `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf`, SHA-256
  `bb741ebb…`, checked on the host copy.

Both console arms were first started on package 1.12.0.2983 the same day; the
host ran out of memory during the CPU arm and the run was stopped. Its data
are not used. Both arms were then run in full on 2988, in one session.

## Result

### Part 1, every weight product against an exact reference: PASS

| Capture                          | Records | GPU arm, worst NMSE | CPU arm, worst NMSE | Limit |
| -------------------------------- | ------: | ------------------: | ------------------: | ----: |
| `k1`, 41 tokens, layers 0 to 15  |      92 |             1.7e-14 |             8.2e-14 |  1e-7 |
| `t01`, 538 tokens, layers 0 to 5 |      68 |             6.5e-15 |             7.9e-14 |  1e-7 |

### Part 2, output distribution against the declared floor: PASS

5,284 positions over sixteen prompts, each arm against the console CPU arm.

|                     | Console GPU | Host no-repack (the declared floor) |
| ------------------- | ----------: | ----------------------------------: |
| Mean KL divergence  |     1.66e-3 |                             1.61e-3 |
| Top-token agreement |      0.9731 |                              0.9727 |

- KL-divergence ratio 1.035, 95 % upper bound 1.068, limit 1.95.
- Top-token agreement deficit −0.04 points, upper bound 0.17 points, margin 1.

### Identical to the 2026-11-16 control

[`dump-hashes.json`](dump-hashes.json) lists the SHA-256 of each
per-position dump of this run. All 48 (sixteen prompts for the console GPU
arm, the console CPU arm and the host floor arm) equal the hashes recorded in
the 2026-11-16 receipt, taken on package 1.7.0.1587. The GPU path produces
the same bytes at every recorded position as it did before the submission
code was replaced, and so do the two CPU arms.

The caveat of the 2026-11-16 control stands unchanged, since the data are the
same: against the host Release build instead of the declared floor, the
top-token bound is just over the margin.

## Not retained

The per-position dumps (about 1.3 GB per arm) and the captures are not
committed. The verdict files are in [`verdicts/`](verdicts/).
