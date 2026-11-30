# 2026-11-30 headline remeasure on the v1.12.0 release package

v1.12 merged changes to prefill and the D3D12 backend: GGML graph operands and weight transfers are retained
until D3D12 work retires (#767, #770), overlapping writes are honoured before a quantized activation is reused
(#766), and a stop sequence inside a token now ends the reply (#790). This run re-measures the six headline rows
on the installed v1.12.0 release package with `scripts/bench-headline-remeasure.sh`, the protocol in
`bench/benchmark-summary.json` (`headline_protocol` and each row's `protocol`).

- Package: `xllama_1.12.0.2849_x64.msix`, CI `xllama-appx` from `build-uwp` push run 46386113875 on main
  `2763685e`, SHA-256 `c975584faa0351fc172a91cefcd2dc0ffa61221ff40ad042710269a16109f950` (release record in
  [`../2026-11-30-v1120-series-s-release/`](../2026-11-30-v1120-series-s-release/README.md)).
- Harness: the scripts at `2763685e`, `XLLAMA_EXPECTED_PFN` set to the release package, `--hardware xbox-series-s`
  (operator declaration; Device Portal `/api/os/info` reported `Xbox Series S` the same day).
- Settings: `--threads 6 --runs 4 --max-length 0 --ignore-eog`, `--ctx 2048 --n-predict 512`, except LFM2.5-1.2B
  (`--n-predict 256`; d3d12 row with `--gpu-layers 99`) and Qwen2.5-Coder-1.5B (`--ctx 4096`). Run 1 is warmup;
  runs 2–4 are recorded. Invocations are in `logs/protocol.txt`.
- Before each row the app was stopped and the idle gate read Device Portal `systemperf` until three consecutive
  samples had CPU load and every GPU engine at or under the thresholds (`logs/*-idle-gate.txt`).
- No external power, ambient or thermal data was taken, so there is no sidecar. These are 3-run medians, not
  publication-grade measurements.

| Row                       | Decode tok/s median (runs)    | v1.11.0 decode | Δ     | Prefill tok/s (v1.11.0) | Peak WS MB (v1.11.0) |
| ------------------------- | ----------------------------- | -------------- | ----- | ----------------------- | -------------------- |
| LFM2.5-230M CPU t6        | 126.98 (126.98/126.68/127.04) | 126.87         | +0.1% | 624.1 (626.1)           | 234 (237)            |
| LFM2.5-350M CPU t6        | 98.28 (98.35/97.82/98.28)     | 97.32          | +1.0% | 371.6 (371.6)           | 311 (311)            |
| LFM2.5-1.2B d3d12 g99     | 74.41 (74.41/74.37/75.99)     | 74.03          | +0.5% | 256.2 (256.5)           | 861 (861)            |
| LFM2.5-1.2B CPU t6        | 39.84 (39.86/39.84/39.80)     | 39.73          | +0.3% | 109.3 (109.3)           | 786 (786)            |
| Qwen2.5-Coder-1.5B CPU t6 | 26.15 (26.15/26.16/26.15)     | 26.15          | +0.0% | 104.7 (104.4)           | 1176 (1176)          |
| LFM2-2.6B CPU t6          | 18.11 (18.10/18.11/18.11)     | 18.09          | +0.1% | 58.0 (57.8)             | 1629 (1629)          |

The v1.11.0 figures are the medians of runs 2–4 in
[`2026-11-27-v1110-remeasure`](../2026-11-27-v1110-remeasure/README.md), measured with the same protocol and the
same token counts (298 prompt tokens on the LFM models, 292 on Coder; fixed-length decode). Median decode moved by
0.0% to +1.0% and median prefill by −0.3% to +0.3%; no row regressed. These are separate three-run campaigns, so
the comparison is descriptive, not a paired margin.

These rows replace the six headline rows in `bench/benchmark-summary.json`.

## Not in scope

- The text bench (`bench.flag`) renders the chat template but tokenises its markers (such as `<|im_start|>`) as
  plain text: `uwp/inference-bridge.cpp` does not set `params.chat_template`, which `run_inference_llama` uses as
  `parse_special`. The GUI and the LAN API parse them as special tokens. The rows here and in v1.11.0 share that
  condition, so they compare with each other; prompt token counts and time to first token may differ from the chat
  path. A fix would change the bench protocol and is tracked separately.
- Power, thermal and Series X figures.
