# 2026-12-08 headline remeasure on the v1.13.0 release package

v1.13 moved llama.cpp to v0.8.0 (#741) and changed the text bench to tokenise its templated prompt with special
tokens (#862, rows tagged `-proto2`). This run re-measures the six headline rows on the installed v1.13.0
release package with `scripts/bench-headline-remeasure.sh`, using the protocol in `bench/benchmark-summary.json`
(`headline_protocol` and each row's `protocol`).

- Package: `xllama_1.13.0.3683_x64.msix`, CI `xllama-appx` from the `build-uwp` push run 48027934188 on main
  `690cdb40`, SHA-256 `3319d04bc7139944eca9884efedb118162d207c7289209020afd652918211198` (release record in
  [`../2026-12-08-v1130-series-s-release/`](../2026-12-08-v1130-series-s-release/README.md)).
- Harness: the scripts at `690cdb40`, with `XLLAMA_EXPECTED_PFN` set to the release package and
  `--hardware xbox-series-s` (an operator declaration; Device Portal `/api/os/info` reported `Xbox Series S` the
  same day).
- Settings: `--threads 6 --runs 4 --max-length 0 --ignore-eog`, `--ctx 2048 --n-predict 512`. Two rows differ:
  LFM2.5-1.2B uses `--n-predict 256`, and its d3d12 row adds `--gpu-layers 99`; Qwen2.5-Coder-1.5B uses `--ctx 4096`.
  Run 1 is a warmup; runs 2–4 are recorded. The invocations are in `logs/protocol.txt`.
- Before each row the app was stopped, and the idle gate read Device Portal `systemperf` until three consecutive
  samples had the CPU load and every GPU engine at or under the thresholds (`logs/*-idle-gate.txt`).
- No other client used the console during the run (09:49–10:03 UTC).
- No external power, ambient or thermal data was taken, so there is no sidecar. These are 3-run medians, not
  publication-grade measurements.

| Row                       | Decode tok/s median (runs)    | v0.8.0 B decode | Δ     | v1.12.0 decode | Δ     | Prefill tok/s (v0.8.0 B) | TTFT ms (v0.8.0 B) | Peak WS MB (v0.8.0 B) |
| ------------------------- | ----------------------------- | --------------- | ----- | -------------- | ----- | ------------------------ | ------------------ | --------------------- |
| LFM2.5-230M CPU t6        | 128.92 (128.92/129.20/128.86) | 128.00          | +0.7% | 126.98         | +1.5% | 642.3 (638.1)            | 432 (434)          | 237 (236)             |
| LFM2.5-350M CPU t6        | 98.92 (98.92/98.81/98.93)     | 98.22           | +0.7% | 98.28          | +0.7% | 376.7 (376.9)            | 736 (736)          | 310 (310)             |
| LFM2.5-1.2B d3d12 g99     | 75.02 (76.49/74.80/75.02)     | 74.91           | +0.1% | 74.41          | +0.8% | 261.0 (260.7)            | 1063 (1064)        | 861 (861)             |
| LFM2.5-1.2B CPU t6        | 40.28 (40.28/40.19/40.29)     | 40.08           | +0.5% | 39.84          | +1.1% | 110.5 (110.5)            | 2507 (2508)        | 778 (783)             |
| Qwen2.5-Coder-1.5B CPU t6 | 25.85 (25.85/25.90/25.85)     | 25.68           | +0.7% | 26.15          | -1.1% | 104.0 (104.0)            | 2608 (2607)        | 1175 (1173)           |
| LFM2-2.6B CPU t6          | 18.00 (17.97/18.00/18.02)     | 17.83           | +1.0% | 18.11          | -0.6% | 59.9 (59.9)              | 4625 (4621)        | 1626 (1627)           |

"v0.8.0 B" is the mean of the six recorded runs of the candidate arm in
[`2026-12-01-llama-v080-series-s`](../2026-12-01-llama-v080-series-s/README.md) (B1, B2). That arm used the same
pin, protocol (`-proto2`) and token counts (277 prompt tokens on the LFM models, 271 on Coder). Against it,
median decode moved by +0.1% to +1.0%, and prefill, time to first token and peak working set are within 0.7%.
The v1.12.0 figures come from [`2026-11-30-v1120-remeasure`](../2026-11-30-v1120-remeasure/README.md), measured
on the previous pin with the old prompt tokenisation (298 and 292 prompt tokens). That comparison spans a
protocol change, so it is descriptive only: −1.1% to +1.5% on decode. No row regressed by more than 2% against
either reference. These are separate three-run campaigns, not a paired margin.

These rows replace the six headline rows in `bench/benchmark-summary.json`.

## Not in scope

- Power, thermal and Series X figures.
