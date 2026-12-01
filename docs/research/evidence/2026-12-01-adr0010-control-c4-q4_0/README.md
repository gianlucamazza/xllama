# ADR 0010 control of the rebuilt four-column Q4_0 kernel, by identity (2026-12-01)

This is the control of the four-column Q4_0 prefill kernel that [#778](https://github.com/gianlucamazza/xllama/issues/778) rebuilt (`d3d12-prefill-columns.txt` = `4`, merged opt-in in #779). It is experiment E3, part 1, of the [December 1 checkpoint](../../gpu-acceleration-report.md).

**Verdict: PASS.** On all 16 prompts, the per-position logit dump of the four-column arm is byte-identical to the single-column GPU arm of the [2026-11-30 control rerun](../2026-11-30-adr0010-control-lfm25-1.2b-rerun/README.md). That arm passed both parts of the [amended ADR 0010](../../../adr/0010-logit-parity-reference-spread.md), so the four-column arm passes them with the same figures.

## Why identity is the test

The rebuilt shader hoists the activation work out of the row loop. Each output still adds the same terms in the same order ([design note](../../../gguf-gpu-decode.md#2026-11-29-four-column-q4_0-rebuilt-778-opt-in-off-by-default)), so the expected result is the same bytes, not merely a close distribution. The 2026-11-16 control of the first four-column kernel used the same test ([evidence](../2026-11-16-adr0010-control-c4/README.md)). Nothing was declared for this run. The prompts, the limits and the reference are the ones frozen for the [2026-11-16 LFM2.5-1.2B control](../2026-11-16-adr0010-control-lfm25-1.2b/README.md) (`prompts/t01` to `t16`, declaration merged in PR #465).

## Run

- **Device and package.** Xbox Series S, Game designation, package `GianlucaMazza.xllama_1.12.0.3230_x64__pj67f1fcj4n14`, already installed by the console queue. It is CI `build-uwp` run 46624394243, built from `797d211b` on `refactor/d3d12-split-backend` (#1001, the stage 3 split of `ggml_d3d12.cpp`). That source contains #779 and the llama.cpp v0.8.0 pin.
- **Arm settings.** `gpu_layers` 99 (17 of 17 layers offloaded), the knob at `4`. UI process, autopilot `wait_idle` and `dump_logits`, one app start per prompt, `n_ubatch` 512, logit stride 2, as in the reference runs.
- **When.** 2026-12-01, 11:14 to 11:22 UTC.
- **Model.** The catalogue `lfm25-1.2b-instruct` (LFM2.5-1.2B Instruct QAD Q4_0).
- **Driver.** `run.sh` calls the console-arm driver used by the earlier controls, which is not in this repository: set `CONSOLE_ARM` to it, or `run.sh` stops before touching the console. `run.sh` also stops if the arm exits non-zero or an earlier `console-gpu-c4/` is present, so `verify.py` never judges stale dumps. `verify.py` writes `receipt.json` and fails unless the reference holds exactly `t01` to `t16` (`tests/test_adr0010_c4_q4_0_verify.py`).

## Result

| Check                                                              | Result                                     |
| ------------------------------------------------------------------ | ------------------------------------------ |
| Dumps byte-identical to the single-column GPU hashes of 2026-11-30 | 16 of 16                                   |
| Dump size equals positions × vocabulary × 4 from its sidecar       | 16 of 16                                   |
| `prefill_columns=4` in the run log                                 | 16 of 16                                   |
| Four-column dispatches per prompt                                  | 186 in every run (two ubatches)            |
| Positions                                                          | 5,284 (538 to 824 prompt tokens, stride 2) |

The reference hashes are themselves equal to those of the 2026-11-16 control on package 1.7.0.1587. The single-column GPU path, and now the four-column Q4_0 path, have produced the same bytes across the shared submission path (#714), the llama.cpp v0.8.0 pin (#741) and the stage 3 split.

## What this does and does not show

- It shows the rebuilt Q4_0 kernel computes exactly what the single-column kernel computes on LFM2.5-1.2B, partial last tiles included: the second ubatch of 11 of the 16 prompts ends in a tile of 1, 2 or 3 columns, and the other 5 end on a full tile.
- It does not cover Coder-3B. The Q4_K and Q6_K four-column blobs are the #414 ones, unchanged, and passed their own control on 2026-11-16.
- It says nothing about speed. The #313 paired campaign for #778 is still `NOT_RUN`, and the kernel stays off by default until it passes.
- One console, one run.

## Files

- `receipt.json`: the package, then per prompt the SHA-256, the byte count and the expected byte count, `prefill_columns` and the four-column dispatch count, then the verdict.
- `logs/`: the lines of each run's `xllama.log` that the verdict reads.
- `verify.py` and `run.sh`: the verifier and the driver wrapper.
- **Not committed:** the dumps themselves (1.29 GiB). Their hashes are in the receipt.
