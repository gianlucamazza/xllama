# 2026-12-10 LFM2-2.6B d3d12 headline row (E12 catalogue change)

The headline row that the `lfm2-2.6b` catalogue entry's `measured` block copies once the entry runs on the
d3d12 backend (`gpu_layers` 99). That change follows row E12 of the
[GPU acceleration report](../../../docs/research/gpu-acceleration-report.md#experiment-backlog), which passed
its ADR 0010 control and the paired speed rule preregistered on
[#704](https://github.com/gianlucamazza/xllama/issues/704)
([E12 result](../../../docs/research/evidence/2026-12-09-adr0010-control-lfm2-2.6b/README.md#result)).

- Package: `xllama_1.13.0.3833_x64.msix`, CI `xllama-appx` from `build-uwp` run 48323903379 (run number 3833)
  on main `e47efa27`, SHA-256 `b850a359bbeb6e460113afc6a1c37f6e992dd0c5bc95f2cdcd82a2d80ecdbaa7`. This is a
  main CI package, not a release package.
- Harness: `scripts/bench-headline-remeasure.sh --hardware xbox-series-s` (an operator declaration) at
  `fb6fea38`, with the new LFM2-2.6B d3d12 row added to `bench/benchmark-summary.json` as a headline row for
  the run, so that the script measured it with the shared settings and the idle gate. The script measures every
  headline row, so the six existing rows were measured too; the invocations are in `logs/protocol.txt`, and
  every row passed the Device Portal idle gate first (`logs/*-idle-gate.txt`). In the committed summary the new
  row is an ordinary row without a `protocol` block: headline rows all come from one release remeasure
  (`tests/test_bench_headline_remeasure.py`), and this is a main CI package. The next release remeasure can
  promote it.
- Settings, from `headline_protocol`: `--threads 6 --runs 4 --max-length 0 --ignore-eog`, each row's `ctx`,
  `n_predict` and `gpu_layers`. Run 1 is a warmup; runs 2–4 are recorded.
- No other client used the console during the run (04:14–04:30 UTC). No power, ambient or thermal data was
  taken. These are 3-run medians, not publication-grade measurements.

| Row                       | Decode tok/s median (runs)    | Prefill tok/s | TTFT ms | Peak WS MB | GPU current MB |
| ------------------------- | ----------------------------- | ------------: | ------: | ---------: | -------------: |
| LFM2-2.6B d3d12 g99       | 39.02 (39.62/39.02/38.99)     |          96.5 |    2873 |       1706 |           1505 |
| LFM2-2.6B CPU t6          | 18.29 (18.29/18.29/18.28)     |          60.1 |    4609 |       1626 |              0 |
| LFM2.5-1.2B d3d12 g99     | 75.38 (75.38/75.37/76.58)     |         262.9 |    1055 |        861 |            678 |
| LFM2.5-1.2B CPU t6        | 40.29 (40.29/40.25/40.37)     |         110.7 |    2504 |        778 |              0 |
| Qwen2.5-Coder-1.5B CPU t6 | 26.34 (26.35/26.30/26.34)     |         104.4 |    2597 |       1175 |              0 |
| LFM2.5-350M CPU t6        | 99.19 (99.67/99.16/99.19)     |         379.7 |     730 |        310 |              0 |
| LFM2.5-230M CPU t6        | 129.08 (128.62/129.17/129.08) |         645.0 |     430 |        237 |              0 |

Only `lfm2-2.6b-q4km-d3d12-g99-eog.csv` is a summary source (the LFM2-2.6B d3d12 row of
`bench/benchmark-summary.json`). The other six rows keep their
[2026-12-08 release remeasure](../2026-12-08-v1130-remeasure/README.md) sources; their figures here agree with
that run within 1.9% on decode, and they are kept as the same-session reference for the new row.

The d3d12 row's peak working set (1706 MB) plus its GPU current (1505 MB) is 3211 MB, within the 3584 MiB
the E12 rule set for the sum.
