# ADR 0010 control and speed campaign, Granite-4.2-3B (E11, 2026-12-03)

Declared before any capture under it, for row E11 of the
[GPU acceleration report](../../gpu-acceleration-report.md#experiment-backlog):
does D3D12 offload (`gpu_layers` 99) speed up `granite42-3b` (Granite-4.2-3B
Q4_K_M, the catalogue file, SHA-256 `e0406663…`) the way it does Coder-3B,
with the GPU arm passing ADR 0010? The run and its verdict follow the declaration below.

## What is declared

[`declaration.json`](declaration.json), schema `xllama.control-declaration/v3`
(ADR 0010 as amended on 2026-11-15 and 2026-11-29).

- **Prompts.** The seventeen prompts of the
  [2026-11-16 LFM2.5 control](../2026-11-16-adr0010-control-lfm25-1.2b/README.md),
  copied unchanged (`prompts/`, SHA-256 in the declaration): `k1` for the
  reference captures and `t01`–`t16` for the distribution.
- **Part 1, reference.** `k1` through layer 39, so one capture covers all 40
  layers of the model, and `t01` through layer 5. NMSE limit `1e-7`, the
  value of every earlier control.
- **Part 2, distribution.** KL ratio limit 1.95, top-token margin 0.01,
  confidence 0.95, at least 4,000 positions, 2,000 bootstrap resamples, seed
  1: the values of the earlier controls.
- **KL floor.** `ulps` 2 and `logit_abs_limit` 128.0, so the floor is
  `1.1641532182693481e-10` nats (`scripts/control-parity.py` recomputes it).
  128 is a premise about this model's logits, not a tolerance: if any logit of
  any arm reaches it, the comparator rejects the input and the control has to
  be declared again, not judged.

The model has 40 layers of Q4_K and Q6_K weights, both read by the D3D12
backend.

## Arms, as in the earlier controls

Console GPU arm `gpu_layers` 99 and console CPU arm `gpu_layers` 0 on the same
package, UI process, autopilot `wait_idle` and `dump_logits`, one app start per
prompt, `n_ubatch` 512, logit stride 2; host floor arm a Release build with
`GGML_CPU_REPACK=OFF`.

## Run

- Xbox Series S, Developer Mode, Game designation. Package `xllama_1.13.0.3833_x64.msix`, CI `xllama-appx` from `build-uwp` run 48323903379 (run number 3833) on main `e47efa27`, SHA-256 `b850a359bbeb6e460113afc6a1c37f6e992dd0c5bc95f2cdcd82a2d80ecdbaa7`; the console scripts ran from a clean worktree at that commit.
- Console CPU arm `gpu_layers` 0 and console GPU arm `gpu_layers` 99 on that package, model id `granite42-3b`. Every GPU-arm run logged all layers resolved to the GPU, every CPU-arm run none.
- Host floor arm: a Release build with `GGML_CPU_REPACK=OFF` on the same llama.cpp pin (`8642541b`), on the host copy of the file, SHA-256 checked.
- Judged by `scripts/control-parity.py reference` and `distribution` against `declaration.json` (SHA-256 `fbc32d213f37b25be709cfed58c8979ea3cacae998fb8443850ddd1853821948`), merged before any console arm ran.

Two things went wrong before the verdict, and neither changes it:

- The first start found `granite42-3b` missing from the console: every run fell back and dumped nothing. The model was pulled from the signed catalogue (`POST /api/pull`) and the arms were run again from the start.
- The pulls left 291 MB free on `Q:`, and the `t01` reference capture of both arms failed to write (`tensor capture write failed` after 27 records). The two `t01` captures were taken again once there was room, on the same package; the reference figures below are from that capture. The distribution dumps were complete on the first pass and are the ones judged.

## Result

**Verdict: control FAIL, so the speed campaign was not run (the preregistered stop).**

### Part 1, every weight product against an exact reference: PASS

| Capture | Records | GPU arm, worst NMSE | CPU arm, worst NMSE | Limit |
| ------- | ------: | ------------------: | ------------------: | ----: |
| `k1`    |     280 |             6.9e-14 |             3.0e-12 |  1e-7 |
| `t01`   |      84 |             3.5e-14 |             4.8e-13 |  1e-7 |

### Part 2, output distribution against the declared floor: FAIL

5,163 positions over sixteen prompts, each arm against the console CPU arm.

|                     | Console GPU | Host no-repack (the declared floor) |
| ------------------- | ----------: | ----------------------------------: |
| Mean KL divergence  |    1.59e-02 |                            1.63e-02 |
| Top-token agreement |      0.9299 |                              0.9322 |

- KL-divergence ratio 0.975, 95 % upper bound 1.044, limit 1.95.
- Top-token agreement deficit +0.23 points, upper bound +1.06 points, margin 1. **This bound fails the margin.**

## Not retained

The per-position dumps and the tensor captures are not committed. [`dump-hashes.json`](dump-hashes.json) lists the SHA-256 of every per-position dump of the three arms; the verdict files are in [`verdicts/`](verdicts/).
