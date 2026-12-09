# ADR 0010 control declaration, Llama-3.2-3B Instruct Q4_K_M (E16, 2026-12-09)

Declared before any console capture under it, for row E16 of the
[GPU acceleration report](../../gpu-acceleration-report.md#experiment-backlog):
does D3D12 offload (`gpu_layers` 99) speed up `llama32-3b` on a Q4_K_M file the
way it does Coder-3B, with the GPU arm passing ADR 0010? The catalogue ships
Q3_K_S, which the D3D12 backend cannot read (21% of the dense bytes, the
[2026-12-09 tensor census](../2026-12-09-d3d12-tensor-census-catalogue/README.md)).
The candidate is `Llama-3.2-3B-Instruct-Q4_K_M.gguf` from the catalogue entry's
publisher (`unsloth/Llama-3.2-3B-Instruct-GGUF`, revision `e7d0997e`), SHA-256
`6c99cc00…`, fully readable by type and shape. Both arms run this file; the
CPU arm is also the measurement a catalogue change would need. This directory
holds only the declaration and its prompts; the run and its verdict are added
after the console arms.

## What is declared

[`declaration.json`](declaration.json), schema `xllama.control-declaration/v3`
(ADR 0010 as amended on 2026-11-15 and 2026-11-29). It differs from the
[E11 declaration](../2026-12-03-adr0010-control-granite42-3b/README.md) only
in `model` and in the last reference layer.

- **Prompts.** The seventeen prompts of the
  [2026-11-16 LFM2.5 control](../2026-11-16-adr0010-control-lfm25-1.2b/README.md),
  copied unchanged (`prompts/`, SHA-256 in the declaration): `k1` for the
  reference captures and `t01`–`t16` for the distribution.
- **Part 1, reference.** `k1` through layer 27, so one capture covers all
  28 layers of the model, and `t01` through layer 5. NMSE limit `1e-7`.
- **Part 2, distribution.** KL ratio limit 1.95, top-token margin 0.01,
  confidence 0.95, at least 4,000 positions, 2,000 bootstrap resamples, seed
  1: the values of the earlier controls.
- **KL floor.** `ulps` 2 and `logit_abs_limit` 128.0, so the floor is
  `1.1641532182693481e-10` nats (`scripts/control-parity.py` recomputes it).
  128 is a premise about this model's logits, not a tolerance: if any logit of
  any arm reaches it, the comparator rejects the input and the control has to
  be declared again, not judged.

The model has 28 layers of Q4_K and Q6_K weights, both read by the D3D12
backend.

## Arms, as in the earlier controls

Console GPU arm `gpu_layers` 99 and console CPU arm `gpu_layers` 0 on the same
package, UI process, autopilot `wait_idle` and `dump_logits`, one app start per
prompt, `n_ubatch` 512, logit stride 2; host floor arm a Release build with
`GGML_CPU_REPACK=OFF`.
