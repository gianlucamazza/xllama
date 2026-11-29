# Four-column Q4_0 per-dispatch diagnostic on the Series S, 2026-11-29

Gate 1 of [#778](https://github.com/gianlucamazza/xllama/issues/778): does the
rebuilt four-column Q4_0 prefill shader of
[#779](https://github.com/gianlucamazza/xllama/pull/779) beat the
single-column kernel per dispatch? The rebuilt shader reads each activation
block once per chunk instead of once per weight row. #778 froze the rule
before this run: the four-column time must be at most 0.65 times the
single-column time at 64 and at 128 threads, and 1.0 or more falsifies the
hypothesis. This is a diagnostic, not a benchmark campaign.

## Setup

- **Package:** `xllama_1.11.1.2759_x64.msix`, sha256
  `71d911eb6353add1bb644c4a40e95d59787acb7b1f128c04218a47bbf5d0783e`. It is built from
  6c6e48ef, the draft #824 integration branch (main with the D3D12 PRs, #825
  and #779), workflow run 46304021081. The app is designated **Game**.
- **Model and prompt:** LFM2.5-1.2B Q4_0, `long-1k` prompt (1000 tokens).
- **Bench settings:** `bench-xbox-ort.sh` with ctx 2048, n_predict 128 with ignore-eog, 6 threads
  and 99 GPU layers. Each arm is two launches; the first is a warmup and is
  dropped.
- **Knobs:** `d3d12-dispatch-timing.txt` = 1 in both arms. Arm A has no
  `d3d12-prefill-columns.txt`; arm B has `4`. Arm B's boot log shows
  `prefill_columns=4`, and its backend reports 178 four-column dispatches; arm
  A reports 0.

The bench rows are in
[`bench/results/2026-11-29-c4-dispatch-timing/`](../../../../bench/results/2026-11-29-c4-dispatch-timing/).
The `d3d12` log lines of both launches of each arm are next to this file. The
parsed numbers are in [`result.json`](result.json).

## Result: PASS

Prefill GPU time per Q4_0 dispatch on the recorded run, four-column over
single-column:

| Threads | Columns | Single-column ms | Four-column ms | Ratio | #414 shader ([2026-11-16](../2026-11-16-d3d12-dispatch-timing/README.md)) |
| ------: | ------- | ---------------: | -------------: | ----: | ------------------------------------------------------------------------: |
|      64 | 512+    |          16.6837 |        10.3087 | 0.618 |                                                                      1.25 |
|      64 | 64–511  |          15.9195 |         9.8257 | 0.617 |                                                                         — |
|     128 | 512+    |          30.3399 |        16.8063 | 0.554 |                                                                      1.14 |
|     128 | 64–511  |          28.8523 |        16.0226 | 0.555 |                                                                         — |

Both thread widths are under 0.65, so gate 1 passes. The dropped warmup
launches give the same picture (0.618 and 0.555 for `512+`). Prefill GPU
time over the phase is 3302 ms single-column against 1984 ms four-column
(0.60). Phase wall time is 3440 against 2123 ms. One-column dispatches stay
on the single-column kernel in both arms (`cpg=1`, `cols=1`).

### Reading

- **The fix works.** Hoisting the activation load and reduction out of the row loop
  turns the Q4_0 tile from 1.25× and 1.14× slower than single-column (the
  #414 shader) into a 0.62× and 0.55× win. That is in line with the K-quant
  four-column tiles measured on 2026-11-16 (0.49 to 0.55).
- **Limits of this run.** One run per arm on one console, with the dispatch-timing barriers on.
  It locates the effect but gives no interval, and it says nothing about
  end-to-end prefill, decode, TTFT or memory.
- **Still NOT_RUN:** gate A on the restored kernels, the amended ADR 0010
  control and the paired #313 campaign. The gate A tail cases ran correctly
  on this package, but the verifier rejected their row names; the fix is in
  #779. The knob stays off by default whatever this result says. A default
  change needs the ADR 0010 control and the campaign.
