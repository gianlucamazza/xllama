# ADR 0010 control and speed campaign, LFM2-2.6B (E12, 2026-12-09)

Declared before any console capture under it, for row E12 of the
[GPU acceleration report](../../gpu-acceleration-report.md#experiment-backlog):
does D3D12 offload (`gpu_layers` 99) speed up `lfm2-2.6b` (`LFM2-2.6B-Q4_K_M.gguf`, the catalogue
file, SHA-256 `384bc877…`) the way it does Coder-3B, with the GPU arm passing
ADR 0010? The [2026-12-09 tensor census](../2026-12-09-d3d12-tensor-census-catalogue/README.md)
puts all of its dense matmul bytes within the D3D12 kernels. The run and its verdict follow the declaration below.

## What is declared

[`declaration.json`](declaration.json), schema `xllama.control-declaration/v3`
(ADR 0010 as amended on 2026-11-15 and 2026-11-29). It differs from the
[E11 declaration](../2026-12-03-adr0010-control-granite42-3b/README.md) only
in `model` and in the last reference layer.

- **Prompts.** The seventeen prompts of the
  [2026-11-16 LFM2.5 control](../2026-11-16-adr0010-control-lfm25-1.2b/README.md),
  copied unchanged (`prompts/`, SHA-256 in the declaration): `k1` for the
  reference captures and `t01`–`t16` for the distribution.
- **Part 1, reference.** `k1` through layer 29, so one capture covers all
  30 layers of the model, and `t01` through layer 5. NMSE limit `1e-7`.
- **Part 2, distribution.** KL ratio limit 1.95, top-token margin 0.01,
  confidence 0.95, at least 4,000 positions, 2,000 bootstrap resamples, seed
  1: the values of the earlier controls.
- **KL floor.** `ulps` 2 and `logit_abs_limit` 128.0, so the floor is
  `1.1641532182693481e-10` nats (`scripts/control-parity.py` recomputes it).
  128 is a premise about this model's logits, not a tolerance: if any logit of
  any arm reaches it, the comparator rejects the input and the control has to
  be declared again, not judged.

The model has 30 layers of Q4_K and Q6_K weights, both read by the D3D12
backend.

## Arms, as in the earlier controls

Console GPU arm `gpu_layers` 99 and console CPU arm `gpu_layers` 0 on the same
package, UI process, autopilot `wait_idle` and `dump_logits`, one app start per
prompt, `n_ubatch` 512, logit stride 2; host floor arm a Release build with
`GGML_CPU_REPACK=OFF`.

## Run

- Xbox Series S, Developer Mode, Game designation. Package `xllama_1.13.0.3833_x64.msix`, CI `xllama-appx` from `build-uwp` run 48323903379 (run number 3833) on main `e47efa27`, SHA-256 `b850a359bbeb6e460113afc6a1c37f6e992dd0c5bc95f2cdcd82a2d80ecdbaa7`; the console scripts ran from a clean worktree at that commit.
- Console CPU arm `gpu_layers` 0 and console GPU arm `gpu_layers` 99 on that package, model id `lfm2-2.6b`. Every GPU-arm run logged all layers resolved to the GPU, every CPU-arm run none.
- Host floor arm: a Release build with `GGML_CPU_REPACK=OFF` on the same llama.cpp pin (`8642541b`), on the host copy of the file, SHA-256 checked.
- Judged by `scripts/control-parity.py reference` and `distribution` against `declaration.json` (SHA-256 `704b425347a5623a13ef02e2f55ab7fb750ff19a6b780c63fcf8ea06ef0137af`), merged before any console arm ran.

## Result

**Verdict: PASS.** The control passes both parts; decode B/A 2.069, 95 % interval [2.066, 2.072] against the preregistered lower bound of 1.5; arm B's working set plus GPU current at most 3214 MiB (limit 3584).

### Part 1, every weight product against an exact reference: PASS

| Capture | Records | GPU arm, worst NMSE | CPU arm, worst NMSE | Limit |
| ------- | ------: | ------------------: | ------------------: | ----: |
| `k1`    |     166 |             3.5e-14 |             6.3e-13 |  1e-7 |
| `t01`   |      68 |             2.4e-14 |             4.9e-13 |  1e-7 |

### Part 2, output distribution against the declared floor: PASS

5,286 positions over sixteen prompts, each arm against the console CPU arm.

|                     | Console GPU | Host no-repack (the declared floor) |
| ------------------- | ----------: | ----------------------------------: |
| Mean KL divergence  |    5.89e-03 |                            5.79e-03 |
| Top-token agreement |      0.9537 |                              0.9565 |

- KL-divergence ratio 1.017, 95 % upper bound 1.049, limit 1.95.
- Top-token agreement deficit +0.28 points, upper bound +0.87 points, margin 1.

### Speed, 20 paired ABBA runs

`scripts/bench-paired-knob.sh --pairs 20 --prompt bench/prompts/long-1k.txt --ctx 2048 --n-predict 128 --ignore-eog --b-arg --gpu-layers --b-arg 99`, every arm's load log checked (arm A no layer offloaded, arm B every layer). Raw cell: [`bench/results/2026-12-09-gpu-candidates-paired/cells/lfm2-2.6b/long-1k/`](../../../../bench/results/2026-12-09-gpu-candidates-paired/cells/lfm2-2.6b/long-1k/).

| B/A             |  Median |  95 % interval |
| --------------- | ------: | -------------: |
| decode (judged) |   2.069 | [2.066, 2.072] |
| prefill         |   1.601 | [1.599, 1.603] |
| TTFT            |   0.625 | [0.624, 0.625] |
| peak WS delta   | +43 MiB | [+43, +46] MiB |

`paired-bench-summary.py --gates` accepts only the #313 C4 models and applies #313's margins, so the summary is `--report` (the same paired bootstrap, 10,000 resamples, seed 20261107) with the preregistered rule applied to its interval; `verdict.json` in the cell records both.

## Load memory (added 2026-12-10, #1204)

`logs/cpu-t01-memory.txt` and `logs/gpu-t01-memory.txt` are the buffer-size and working-set lines of the t01
distribution run of each arm, taken from the console log without other change. On the GPU arm llama.cpp keeps a
1.00 MiB CPU weight buffer and a 1487.99 MiB `D3D12_Weights` buffer, and the working set grows from 115 MB after
D3D12 init to 1623 MB after the model load; on the CPU arm the CPU and CPU_REPACK buffers (350.45 + 1138.50 MiB)
bring it to 1599 MB. The DEFAULT-heap weights count in the working set as the CPU weights do
([`docs/uwp-constraints.md`](../../../uwp-constraints.md) §14b).

## Not retained

The per-position dumps and the tensor captures are not committed. [`dump-hashes.json`](dump-hashes.json) lists the SHA-256 of every per-position dump of the three arms; the verdict files are in [`verdicts/`](verdicts/).
