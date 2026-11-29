# Phase 15 — reverse engineering & inference optimization

> **Living SSOT for the RE + optimization campaign** that aims to make the
> 3B–4B class usable on Xbox Series S. Performance numbers still live in
> [benchmarks.md](benchmarks.md) / `bench/results/`; hypotheses inventory in
> [phase7-hypotheses.md](phase7-hypotheses.md); checklist in
> [`../ROADMAP.md`](../ROADMAP.md) Phase 15. This file owns **campaign method,
> workstream status, and decision log** so those pages do not grow a second
> narrative table.
>
> Qwen2.5-Coder-3B figures here are benchmark receipts (model under a
> non-commercial research licence; not in the catalogue).

**Currency:** 2026-10-02 — **WS-E D3 + FA**: the ggml backend `d3d12` with
q8 activations passed every product criterion on both gate models (D2-r2:
decode 1.60× Coder-3B, 1.64× LFM2.5-1.2B, H9 parity, peak within 200 MiB of
the CPU). **D3 shipped**: LFM2.5-1.2B remains the GPU default; Coder-3B D3
rows are receipts (withdrawn 2026-10-25)
([gguf-gpu-decode.md](gguf-gpu-decode.md)). The FA fix (Flash Attention kept on the GPU path) brings decode to 1.90× / 1.88×. Before: H6.3 K3, own `rows` Q4_K
GEMV **143.06 GB/s packed** (2026-10-01). Earlier: 2026-08-08. Attack order: **W2 closed for product default**
(console M3 FAIL ≥1.4× gate → stays opt-in OFF); **W3 gpubw M6 PASS** —
Series S STREAM **119.07 GB/s** (checksum_ok, 1 GiB) ≥ 100 GB/s kill → **H6 eng
motivated**.

## Goal

Raise perceived decode (and/or TTFT) for coding/quality tiers without violating
AppContainer limits and without reopening falsified paths. The binding
constraint is **bytes read per token / effective bandwidth**, not framework
quality ([ROADMAP.md](../ROADMAP.md) Phase 15).

## Baseline freeze (do not re-measure without cause)

Headline console rows from [benchmarks.md](benchmarks.md) (Series S, t6):

| Role                        | Model                   |   Decode | Prefill | Peak MiB | Source                       |
| --------------------------- | ----------------------- | -------: | ------: | -------: | ---------------------------- |
| Default chat                | LFM2.5-350M Q4_K_M      | **89.7** |   441.0 |      320 | `phase17-console-2026-08-26` |
| Balanced                    | LFM2.5-1.2B Q4_K_M      | **37.9** |    76.2 |      811 | `phase7-lfm`                 |
| Quality                     | LFM2-2.6B Q4_K_M        | **18.4** |    32.0 |     1623 | `phase7-lfm`                 |
| Coding 3B (Phase 15 target) | Qwen2.5-Coder-3B Q4_K_M | **14.0** |    46.2 |     2116 | `phase14-console`            |
| Peer dense 3B               | Llama-3.2-3B Q3_K_S     | **14.2** |    19.5 |     1824 | `phase7-scale`               |

LFM2-2.6B **18.4** is the `phase7-lfm` freeze; superseded by 17.9
([benchmarks.md](benchmarks.md)).

Physics already measured (cite, do not re-derive):

| Fact                                                         | Home                                                       |
| ------------------------------------------------------------ | ---------------------------------------------------------- |
| CPU decode ~12–13 GB/s effective; membw ceiling              | [benchmarks.md](benchmarks.md) membw section, `membw.flag` |
| Bus 224 GB/s theoretical                                     | ROADMAP Phase 15                                           |
| DML fp16 ~34 GB/s; int4 non-fused GEMM                       | [uwp-constraints.md](uwp-constraints.md) §5/§12            |
| GGUF UWP = heap (no mmap)                                    | [uwp-constraints.md](uwp-constraints.md) §1                |
| t6 cap (t7/t8 livelock)                                      | §5f                                                        |
| One resident model (`SessionHub`)                            | [architecture.md](architecture.md)                         |
| H2 MoE FAIL; draft-model speculative FAIL on chat            | [phase7-hypotheses.md](phase7-hypotheses.md)               |
| Prompt-lookup pregate 1.53× code / 1.00× chat (host physics) | `bench/results/phase15-spec-pregate.csv`                   |
| Prompt-lookup **console M3** 1.04× code / 0.99× chat         | `bench/results/phase15-spec-w2-console.csv`                |

## Findings (W2 closed — read this before reopening)

1. **Host pregate ≠ console tok/s.** Pregate predicted ~1.53× on code from
   acceptance × prefill:decode ratio on a throttled host. On Series S the same
   path measures **1.04×** (`qwen25-coder-3b`, t6, n_predict=96, median of
   recorded runs). Speculation **fires** (code ~32 accepts / ~62 drafts) but
   multi-token verify still streams weights; BW-bound decode does not turn
   partial accepts into ≥1.4×.
2. **Lead-first correctness.** Draft tokens must not share the lead’s first
   classic decode batch: old [lead+draft] logits diverge from greedy even with
   zero accepts. Fix: classic lead commit, then draft-only verify batch
   (`decode_loop.h`). Host greedy MATCH after that.
3. **Hybrid / SWA KV cannot tail-rewind.** `seq_rm` refuse → abort generation +
   clear error; probe disables prompt-lookup for that model, does not corrupt
   shipping `lfm25-350m`.
4. **Product default OFF.** Opt-in only: CLI `--prompt-lookup`,
   `SessionParams::prompt_lookup`, headless `bench_prompt_lookup.txt`.
5. **Console package path for measurement:** CI MSVC `xllama-appx` + openappx.
   Linux uwp-crossbuild ≥ 0.5.1 launches (2026-08-08) but is not the
   measurement path — ORT/GenAI and bench parity unproven; see
   [crossbuild-console.md](crossbuild-console.md).

## Do not reopen

GPU decode@360M · DML int4 decode config-only · mmap load win · extdata→1B fp16
GPU · MoE H2 · draft-model speculative as default · host tok/s as product claims ·
**prompt-lookup as product default without a new ≥1.4× console CSV** · treating
any crossbuild variant as a **shipping/measurement** path until ORT/GenAI and
bench parity with CI are proven on device (launch alone was proven 2026-08-08,
store `/MD` + dual-CRT + uwp-crossbuild ≥ 0.5.1 — that reopened launch, not
shipping).

## Method

1. Hypothesis card: claim, measure, PASS, FAIL, kill — written **before** eng.
2. One variable per CSV; `run_index` ≥ 3 for shipping claims; median + min–max.
3. Host timings are **not** product tok/s (throttled). Host is for TDD and
   acceptance rates only.
4. GPU/EP claims need checksum or logit parity (silent CPU fallback is a real
   failure mode).
5. Same-PR SSOT update; console `validate-console.sh all` before ship.
6. FAIL → “Do not reopen” within a day + issue close with CSV.

### RE tooling inventory

| Tool                | Path / entry                                                             | Use                                         |
| ------------------- | ------------------------------------------------------------------------ | ------------------------------------------- |
| CPU STREAM          | `membw.flag` / `xllama-cli --membw` / `include/xllama/membw.h`           | Decode BW ceiling                           |
| RAM ceiling         | `ramceil.flag`                                                           | Heap upper bound                            |
| DML profile         | `scripts/profile-dml-run.sh`, `analyze_ort_profile.py`                   | EP / fused node                             |
| GPU util sample     | `scripts/xbox-gpu-sample.sh`                                             | WDP systemperf                              |
| Spec pregate        | `scripts/bench-spec-pregate.sh`, `analyze-spec-pregate.py`               | H3 host prediction                          |
| Spec W2 host A/B    | `scripts/bench-spec-w2.sh`                                               | TDD / acceptance rates (not product tok/s)  |
| Spec W2 console A/B | `scripts/bench-spec-w2-console.sh`                                       | M3 gate on Series S                         |
| GPU STREAM (W3)     | `gpubw.flag` / `scripts/bench-gpubw.sh` / `include/xllama/gpubw.h`       | Own CS read + checksum; kill 100 GB/s       |
| Q4_K GEMV (H6.2)    | `gpugemv.flag` / `scripts/bench-gpugemv.sh` / `include/xllama/gpugemv.h` | wave32 + naive A/B; G2 40 GB/s packed; K1=8 |
| Logit parity        | `scripts/validate-logit-parity.sh`                                       | DML correctness                             |
| GPU mem             | `gpu_mem_info()` in `platform.cpp`                                       | VRAM budget                                 |

### Opaque surfaces (RE targets)

| Surface                                | Status                                                                      |
| -------------------------------------- | --------------------------------------------------------------------------- |
| DirectML `DmlFusedNode` / low-bit GEMM | Understood: no fused int4; not fixable in-app                               |
| DML RMSNorm kernel                     | Worked around (`-v2` asset); watch driver updates                           |
| Driver metacommands                    | Opt-out experiment FAIL; not the #91 cause                                  |
| ggml Q4_K CPU kernels / repack         | Repack enabled (#155); decode still BW-bound                                |
| #130 max_length valley mechanism       | **closed** product-mitigated 2026-08-08 (§5e warm-up + max_length saturate) |
| RDNA2 outside DirectML                 | **W3 M6 PASS** — own CS STREAM **119.07 GB/s** on Series S                  |

## Workstreams

| ID   | Name                              | Issue | Status                                                                                                                                                                                                                                                                                                                                                                                                 |
| ---- | --------------------------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| WS0  | Baseline freeze + this doc        | —     | **done** (this file)                                                                                                                                                                                                                                                                                                                                                                                   |
| WS-A | W2 prompt-lookup speculative      | #210  | **closed for default** — host PASS; console M3 **1.04× FAIL** gate; opt-in remains                                                                                                                                                                                                                                                                                                                     |
| WS-B | W3 gpubw STREAM + Q4 GEMV spike   | #211  | **closed PASS** — STREAM **119.07 GB/s** Series S (`1.5.2.853`); Q4 GEMV moves to #228                                                                                                                                                                                                                                                                                                                 |
| WS-C | #130 DML valley mechanism profile | #130  | **closed** mitigation-only (no new RE)                                                                                                                                                                                                                                                                                                                                                                 |
| WS-D | H5 BitNet desk survey             | —     | **done 2026-08-10 — NO-GO**, no artefact to survey (M8)                                                                                                                                                                                                                                                                                                                                                |
| WS-E | H6/H7 GGUF GPU path               | #228  | **K3 (H6.3, 2026-10-01)** — `rows` median **143.06** GB/s packed, `dot4` 136.94, G1 PASS 3/3 (CI `1.6.0.1113`); D1 = `D2-matmul-only`; D2 FAIL → D2-r2 PASS → **D3 shipped** (GPU default for LFM2.5-1.2B (Coder-3B: D3 receipt only; withdrawn 2026-10-25, non-commercial research licence)); FA fix decode **1.90× / 1.88×** (CI `1.6.0.1163`); open #313 ([gguf-gpu-decode.md](gguf-gpu-decode.md)) |

### WS-A detail (W2)

| Slice | Content                                               | Gate                                                                                                                                                                                                                                                                                             |
| ----- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| W2.1  | `prompt_lookup_draft` pure function                   | **done** — host doctest                                                                                                                                                                                                                                                                          |
| W2.2  | multi-token verify (`llama_batch_init`, same sampler) | **done** — `decode_loop.h`                                                                                                                                                                                                                                                                       |
| W2.3  | rollback + runtime degrade on `seq_rm` refuse         | **done** — per-generation disable                                                                                                                                                                                                                                                                |
| W2.4  | `SessionParams` / CLI `--prompt-lookup`, default OFF  | **done**                                                                                                                                                                                                                                                                                         |
| W2.5  | console A/B `qwen25-coder-3b`                         | **done 2026-08-07** — CI package `1.5.2.920`, Series S t6, n_predict=96, runs=3. Code **14.15 → 14.74 tok/s (1.04×) FAIL** ≥1.4×; chat 14.70 → 14.56 (0.99×) PASS ≥0.98×. Peak ~2.0 GB. Spec active: code ~32/62 draft accepts; chat low draft. CSV: `bench/results/phase15-spec-w2-console.csv` |

Regression must-pass: `longchat`, `kvsnap`, `gguf`, shipping default `lfm25-350m`
unchanged (hybrid cache cannot tail-rewind — probe disables, does not corrupt).

### WS-B kill criterion (predeclared) — **applied 2026-08-08**

Own compute-shader STREAM read on ~1 GB VRAM buffer, checksum-verified:

- **&lt; 100 GB/s** → H6 “Do not reopen”, close #211
- **≥ 100 GB/s** → open H6 eng plan

**Result:** **119.07 GB/s** → PASS → #211 closed as research gate; eng continues in
**#228**. Never use the Agility D3D12 factory; headless `gpubw.flag` only.

### WS-E / H6.1 — Q4_K GEMV density (measure only)

Own CS that reads ggml-compatible `block_q4_K` (144 B), dequants in register,
and accumulates `y = Wx` (no fp16 materialize). Headless `gpugemv.flag` /
CLI `--gpugemv` / `scripts/bench-gpugemv.sh`.

| Gate              | Criterion                                              |
| ----------------- | ------------------------------------------------------ |
| G1 correctness    | `d3d12_ran` + residual vs CPU ref ≤ 1e-2 (or checksum) |
| G2 density (soft) | G1 + **packed_gbs ≥ 40** (packed Q4_K bytes / s)       |

Default tile: N=K=8192 (~36 MiB packed). CSV:
`bench/results/phase15-gpugemv.csv`.

**Console 2026-08-08 (CI `1.5.2.860`):** `packed_gbs=2.15`,
`max_abs_err≈4.6e-5`, `checksum_ok=1`, `d3d12_ran=1` → **G1 PASS / G2 FAIL**.
Quoted as-is from `bench/results/phase15-gpugemv.csv`:

```
n,k,iterations,packed_mb,packed_gbs,max_abs_err,checksum_ok,d3d12_ran,checksum,expected,host,date,error
8192,8192,3,36.000,2.15,4.57764e-05,1,1,19259594,19262242,xbox-series-s,2026-08-08T00:59:22Z,-
```

Naive one-thread-per-row kernel is **compute-bound**, not BW-bound; does not
disprove denser CS designs, but **this spike does not clear soft density ≥40**.
**No product tok/s claim.**

### WS-E / H6.2 — wave32 Q4_K GEMV (**K2**, measured 2026-08-21)

H6.2 replaces the H6.1 _candidate_ with `[numthreads(32,1,1)]` one-wave-per-row,
LDS transpose (`gs[pass*nload+lane]` / `gs[lane*9+q]`), streamed X, `f16tof32`,
LDS-red (gpubw tree; no WaveActiveSum blob). Naive is re-timed as A/B under the
dispatch-only timer. **G2 stays 40. K1 = 8 GB/s, G1 required on all 3 recorded
runs.** Default kernel `wave32`. Headless `gpugemv.flag` only; not a Session
backend.

CSV: `bench/results/phase15-gpugemv-h62.csv`. `scripts/bench-gpugemv.sh` defaults
to that path and **refuses** to overwrite `phase15-gpugemv.csv` without
`--force`.

| Verdict               | Condition on G1-passing `wave32` median                            |
| --------------------- | ------------------------------------------------------------------ |
| K3                    | G1 all 3 and median ≥ 40 → follow-up GGUF GPU decode _design_ only |
| K2                    | G1 all 3 and 8 ≤ median < 40 → park with the number                |
| K1                    | G1 all 3 and median < 8 → close #228, Do not reopen H6             |
| Not a density verdict | G1 FAIL on any recorded run                                        |

**Console 2026-08-21 (CI MSVC `1.5.5.922`, run 32469166818, N=K=8192, 3 recorded
runs, GPU timestamp):** G1 PASS on all 3 for both kernels. Campaign kernel
`wave32` median **25.4** GB/s packed (24.89–26.02), `max_abs_err≈3.59e-4` →
**K2**. Retimed `naive` median **1.96** (A/B only). G2 stays 40. No Session
backend. No product tok/s.

### WS-E / H6.3 — multi-row Q4_K GEMV (**K3**, measured 2026-10-01)

**Diagnosis of H6.2.** At K=8192 each wave32 lane owns a whole block (256 MAC
in series) and loads 1 KiB of fp32 X per 144 B of W — ~256 MB of X cache
traffic for 36 MB of packed weights, one row per group, LDS transpose plus two
barriers. It is load-issue/ALU-bound, not DRAM-bound, which is why it sits at
21% of STREAM.

H6.3 adds two denser candidates with the llama.cpp Vulkan `mul_mat_vec_q4_k`
shape: 64 threads × **4 rows** per group, 16 threads per block, 16 weights per
thread, X held in registers and reused across the 4 rows, W read straight from
the raw buffer (no LDS transpose, no barriers in the main loop). Lane mapping:
`gpugemv_rows_lane()` in `include/xllama/gpugemv.h`.

| Kernel | Shader                          | Profile | Activation                                        |
| ------ | ------------------------------- | ------- | ------------------------------------------------- |
| `rows` | `shaders/gpugemv_q4k_rows.hlsl` | cs_6_0  | fp32                                              |
| `dot4` | `shaders/gpugemv_q4k_dot4.hlsl` | cs_6_4  | q8 (int8 + fp32 scale per 32), `dot4add_i8packed` |

`dot4` quantizes X on the host like llama.cpp's CPU `vec_dot_q4_K_q8_K`
quantizes activations, so G1 compares it with `gpugemv_cpu_ref` on the
q8-roundtripped X: the gate measures the kernel, not the activation quant.
Without shader model 6.4 the run records `error=adapter shader model <m> is below 6.4`
(or `shader model query failed` when no query succeeds; #796),
`d3d12_ran=0` → **not a density verdict** for that kernel (never K1).

Gates unchanged: **G1 as H6.1, G2 = 40, K1 = 8, ladder per kernel**; the
campaign verdict is the best G1-passing median among `wave32`/`rows`/`dot4`
(`gpugemv_campaign_verdict`). Host tests emulate both shaders' per-thread
algebra (`gpugemv_rows_emulate`, `gpugemv_dot4_emulate`) against the CPU ref.
CSV: `bench/results/phase15-gpugemv-h63.csv` (`scripts/bench-gpugemv.sh`
default; H6.1 and H6.2 CSVs refuse overwrite without `--force`). K3 opens a
GGUF GPU decode _design_ only — no Session backend, no product tok/s.

**Console 2026-10-01 (CI MSVC `1.6.0.1113`, run 36921695098, N=K=8192, 3
recorded runs per kernel, GPU timestamp):** G1 PASS on all 3 for every kernel.

| Kernel   | Median packed GB/s | Range         | max_abs_err | Ladder |
| -------- | -----------------: | ------------- | ----------: | ------ |
| `naive`  |               2.10 | 1.98–2.17     |     4.58e-5 | (A/B)  |
| `wave32` |              25.12 | 25.06–25.87   |     3.59e-4 | K2     |
| `rows`   |         **143.06** | 140.52–144.54 |     3.66e-4 | **K3** |
| `dot4`   |             136.94 | 135.37–138.05 |     5.26e-4 | K3     |

**Campaign verdict K3** (`rows`). `wave32` reproduces H6.2 (25.4 → 25.12).
`rows` is above our own STREAM figure (119.07 GB/s, 1 GiB) and below the
224 GB/s bus: the gpubw kernel is not a bus ceiling, only a floor our D3D12
code reached. CPU-side Execute+fence timing (`packed_gbs_cpu`, 121–124 GB/s on
runs 2–3) agrees within launch overhead. `dot4` does not beat `rows`: once X
lives in registers the fp32 kernel is already bandwidth-bound, so int8 X buys
nothing at this shape. CSV `bench/results/phase15-gpugemv-h63.csv`.

What K3 does **not** say: no tok/s. One GEMV tile is not a decode step
(attention, norms, RoPE, KV, sampling, per-token dispatch and host↔GPU sync
are all unmeasured), and the GPU budget ([uwp-constraints.md](uwp-constraints.md)
§7) bounds which GGUF fits. The next step is a decode **design** doc with its
own predeclared gate; SessionHub and the CPU default are unchanged.

## Milestones

| M     | Deliverable                                      | Exit                                                                                                                                                                                                                                                                                    |
| ----- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| M0    | This doc + ROADMAP/README links                  | done                                                                                                                                                                                                                                                                                    |
| M1    | W2.1–W2.3 host + tests                           | ctest PASS                                                                                                                                                                                                                                                                              |
| M2    | W2.4 opt-in + host acceptance CSV                | acceptance vs pregate                                                                                                                                                                                                                                                                   |
| M3    | Console W2 A/B + full gates                      | **measured** — code 1.04× **FAIL** gate; chat OK; peak OK                                                                                                                                                                                                                               |
| M4    | Product default decision (after M3 numbers)      | **OFF** (opt-in only); CHANGELOG                                                                                                                                                                                                                                                        |
| M5    | gpubw STREAM spike (code + flag + DXIL)          | **done** (eng); multi-dim Dispatch for 1 GiB; host helpers unit-tested                                                                                                                                                                                                                  |
| M6    | console measure vs 100 GB/s                      | **PASS** — Series S **119.07 GB/s**, checksum_ok, 1024 MB, CI `1.5.2.853`; CSV `bench/results/phase15-gpubw.csv`                                                                                                                                                                        |
| M7    | #130 closed                                      | **done** product-mitigated 2026-08-08                                                                                                                                                                                                                                                   |
| M8    | H5 survey note                                   | **NO-GO (2026-08-10)** — runtime is ready (`bitnet` is in the pin) but no sub-4B model trained at ≤2 bits publishes weights; QAT literature ships recipes, not checkpoints. See `docs/phase7-hypotheses.md` H5                                                                          |
| M9    | H6.1 Q4_K GEMV measure (code + flag + DXIL)      | **measured** — G1 PASS / G2 FAIL                                                                                                                                                                                                                                                        |
| M9+   | H6 full decode eng                               | **reopened by K3 → D1/D2/D2-r2/D3** (2026-10-01/02): ggml backend `d3d12`, GPU default for LFM2.5-1.2B (Coder-3B: D3 receipt only; withdrawn 2026-10-25, non-commercial research licence), verdict per model in [gguf-gpu-decode.md](gguf-gpu-decode.md); parked 2026-08-08 before that |
| M9+++ | H6.3 rows/dot4 GEMV measure (code + flag + DXIL) | **measured K3** — Series S CI `1.6.0.1113`, `rows` median **143.06** GB/s packed, `dot4` 136.94, G1 PASS 3/3. CSV `bench/results/phase15-gpugemv-h63.csv`                                                                                                                               |
| M9++  | H6.2 wave32 GEMV measure (code + flag + DXIL)    | **measured K2** — Series S CI `1.5.5.922`, wave32 median **25.4** GB/s packed, G1 PASS; G2=40 not cleared. CSV `bench/results/phase15-gpugemv-h62.csv`                                                                                                                                  |

## Decision log

| Date       | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-07-29 | H3 pregate: draft-model rejected; prompt-lookup proceeds (k=2)                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| 2026-07-30 | H2 MoE FAIL on console; W1 closed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 2026-07-30 | Shared `decode_loop.h` groundwork for W2                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 2026-08-07 | Campaign plan: W2 first; speculative default **after** M3; console this week                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2026-08-07 | W2.1: `include/xllama/speculative.h` `prompt_lookup_draft` (n=2, k=2)                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 2026-08-07 | W2.2–W2.4: verify batch + seq_rm degrade + `--prompt-lookup` / `SessionParams` default OFF; host suite green                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2026-08-07 | W2 fixes: always trim verify tail; `rewind_failed` aborts + clears KV; headless `bench_prompt_lookup.txt`; host `bench-spec-w2.sh` + console `bench-spec-w2-console.sh`                                                                                                                                                                                                                                                                                                                                                          |
| 2026-08-07 | Console path: **uwp-crossbuild** `build-project.sh --property XllamaBackend=unified` → **openappx** pack/sign/deploy (not Windows VM)                                                                                                                                                                                                                                                                                                                                                                                            |
| 2026-08-07 | **Correctness fix:** commit lead with classic decode first; draft batch only after lead. Old [lead+draft] batch diverged from greedy even with 0 accepts. Host greedy MATCH after fix.                                                                                                                                                                                                                                                                                                                                           |
| 2026-08-07 | **uwp-crossbuild gotchas for xllama:** (1) VCLibs PackageDependency in AppxManifest; (2) `ops.h` CACHE_LINE_SIZE under clang-cl; (3) store-CRT + `libcpmt` MT is incorrect for `/MD` (gotcha 21). **Resolution for product launch:** use **CI MSVC** (`build-uwp` / `xllama-appx`). Crossbuild `/MT` and experimental store-`/MD`+sanitized-libcpmt **link** but fail Xbox activation `0x8027025b` (registry/KERNEL32 imports vs CI APP-CRT). hello-uwp still launches. Details: [crossbuild-console.md](crossbuild-console.md). |
| 2026-08-07 | Host tests: full suite PASS after W2. Control deploy: CI package `1.5.2.910` launches and loads GGUF on Series S.                                                                                                                                                                                                                                                                                                                                                                                                                |
| 2026-08-07 | **M3 console A/B (W2.5):** `qwen25-coder-3b` CI W2 `1.5.2.920`. Code 1.04× FAIL (≥1.4×); chat 0.99×. Speculation works (code ~50% draft accept) but BW-bound console does not convert accepts into ≥1.4× tok/s. **Product default remains OFF.** Next campaign focus: W3 gpubw (#211).                                                                                                                                                                                                                                           |
| 2026-08-08 | **Docs consolidated:** Findings section above; H3 card in phase7 updated; model-matrix gap closed; crossbuild launch path remains CI-only. PR #226 holds the W2 eng + CSVs.                                                                                                                                                                                                                                                                                                                                                      |
| 2026-08-08 | **W3 gpubw spike (#211) eng:** `include/xllama/gpubw.h`, AOT DXIL `shaders/gpubw_stream.hlsl` → `shaders/generated/gpubw_stream_dxil.h`, UWP `gpubw.flag` / CLI `--gpubw`, `scripts/bench-gpubw.sh`. System `D3D12CreateDevice` only (no Agility). Multi-dim Dispatch for 1 GiB (≤65535/dim).                                                                                                                                                                                                                                    |
| 2026-08-08 | **M6 console gpubw PASS:** Series S CI package `1.5.2.853`, 1 GiB buffer, 3 iters, **read=119.07 GB/s**, `checksum_ok=1`, `d3d12_ran=1` → kill gate **PASS** (≥100). CSV: `bench/results/phase15-gpubw.csv`. **H6 eng is motivated** (own CS beats DirectML BW lens).                                                                                                                                                                                                                                                            |
| 2026-08-08 | **#211 closed** as the research/measure gate (PASS). Eng handoff: **#228**. PR #227 carries the probe + multi-dim Dispatch + docs.                                                                                                                                                                                                                                                                                                                                                                                               |
| 2026-08-08 | **H6.1 eng start (#228):** `gpugemv` Q4_K GEMV density probe (AOT DXIL, system D3D12, pure CPU ref). Soft G2 ≥40 GB/s packed; G1 residual. Not a SessionHub backend.                                                                                                                                                                                                                                                                                                                                                             |
| 2026-08-08 | **H6.1 console:** Series S `1.5.2.860`, N=K=8192, **packed_gbs=2.15**, max_abs_err≈4.6e-5 → **G1 PASS / G2 FAIL**. Naive CS compute-bound. CSV `bench/results/phase15-gpugemv.csv`.                                                                                                                                                                                                                                                                                                                                              |
| 2026-08-08 | **H6 eng parked (#228).** Binding constraint remains bytes/token; G2 FAIL shows no free ride on STREAM 119 GB/s. No full GGUF GPU backend without new density PASS or explicit gate rewrite. Focus → product hygiene.                                                                                                                                                                                                                                                                                                            |
| 2026-08-21 | **H6.2 eng start (#228):** wave32 Q4_K GEMV density probe (LDS-red, dispatch-only timer, naive A/B). G2 stays 40; K1=8 requires G1. Not a SessionHub backend.                                                                                                                                                                                                                                                                                                                                                                    |
| 2026-08-21 | **H6.2 console K2:** CI MSVC `1.5.5.922`, Series S, N=K=8192, 3 recorded runs. `wave32` G1 PASS all 3, median **packed_gbs=25.4** (24.89–26.02); retimed `naive` median **1.96**. CSV `bench/results/phase15-gpugemv-h62.csv`. **K2 park** — 8 ≤ 25.4 < 40. G2 stays 40. No Session GPU backend. #228 remains parked.                                                                                                                                                                                                            |
| 2026-10-01 | **H6.3 eng start (#228):** `rows` (cs_6_0) and `dot4` (cs_6_4, q8 X) multi-row Q4_K GEMV, 4 rows × 64 threads, X in registers, no LDS transpose. Diagnosis: wave32 is load-issue bound on fp32 X (~256 MB cache traffic per 36 MB W). Gates unchanged (G2 40, K1 8). Not a SessionHub backend.                                                                                                                                                                                                                                   |
| 2026-10-01 | **H6.3 console K3:** CI MSVC `1.6.0.1113` (run 36921695098), Series S, N=K=8192, 3 recorded runs per kernel. G1 PASS all. Medians: `rows` **143.06**, `dot4` 136.94, `wave32` 25.12 (reproduces H6.2), `naive` 2.10 GB/s packed. **K3** — follow-up is a GGUF GPU decode _design_ only. No Session backend, no product tok/s.                                                                                                                                                                                                    |
| 2026-10-01 | **GGUF GPU decode design + D1 predeclared:** ggml backend `d3d12` (matmul-only first, opt-in), cost model and D1 gates (round trip ≤ 100 µs, simulated Coder-3B token ≤ 40 ms with CPU sync, heap BW, in-XAML run) in [gguf-gpu-decode.md](gguf-gpu-decode.md). Probe `gpustep.flag` / `gpustep-inproc.flag`.                                                                                                                                                                                                                    |
| 2026-10-01 | **D1 console = `D2-matmul-only`:** CI `1.6.0.1117`, round trip 49.7 µs, simulated Coder-3B token 21.16 ms (sync) / 14.74 ms (no sync), in-XAML PASS, weights in DEFAULT heaps. CSV `bench/results/phase15-gpustep-d1.csv`; details in [gguf-gpu-decode.md](gguf-gpu-decode.md).                                                                                                                                                                                                                                                  |
| 2026-10-02 | **D2a = PASS:** ggml backend `d3d12` selftest on Series S (CI `1.6.0.1125`), 12/12 correct vs ggml dequant, every decode shape ≥ 102 GB/s after two speed-FAIL runs fixed by a per-K kernel width. See [gguf-gpu-decode.md](gguf-gpu-decode.md).                                                                                                                                                                                                                                                                                 |
| 2026-10-02 | **D2 = FAIL:** opt-in GGUF layers on the d3d12 backend (CI `1.6.0.1138`): decode 1.59× / 1.58× and prefill 1.32× / 1.74× (Coder-3B / LFM2.5-1.2B), `validate-console.sh all` PASS; peak RAM +539 / +265 MiB and Coder-3B H9 5/8 vs 6/8. Default stays CPU. See [gguf-gpu-decode.md](gguf-gpu-decode.md).                                                                                                                                                                                                                         |
| 2026-10-02 | **D2-r2:** q8 activations (gate A PASS, CI `1.6.0.1144`) plus a one-copy tied embedding and a smaller compute reserve (CI `1.6.0.1148`). LFM2.5-1.2B **PASS**: decode 1.62×, prefill 1.81×, peak +163 MiB, H9 6/8 = 6/8. Coder-3B **FAIL** on RAM only: +220 MiB at P ≈ 1000, over the 200 MiB limit. RAM criterion decided before the run. See [gguf-gpu-decode.md](gguf-gpu-decode.md).                                                                                                                                        |
| 2026-10-02 | **D2-r2 = PASS** (CI `1.6.0.1156`): after zero-size ops stopped forcing weight copies to the CPU, Coder-3B passes too (+125 MiB at P ≈ 1000; decode 1.60×). LFM2.5-1.2B decodes 1.64×. H9 6/8 = 6/8 on both, validate ALL PASS. See [gguf-gpu-decode.md](gguf-gpu-decode.md).                                                                                                                                                                                                                                                    |
| 2026-10-02 | **D3 shipped** (CI `1.6.0.1159`): Qwen2.5-Coder-3B and LFM2.5-1.2B decoded on the d3d12 backend by default (catalogue `gpu_layers`; the operator file overrides). Default-configuration validate ALL PASS, H9 unchanged. See [gguf-gpu-decode.md](gguf-gpu-decode.md).                                                                                                                                                                                                                                                           |
| 2026-08-08 | **v1.5.3.0 shipped** (PR #230, tag `v1.5.3.0`, MSIX `1.5.3.873`): dual-CRT package architecture + AppContainer PE hygiene + History/title product fixes. Product launch remains CI MSVC. Series S `validate-console.sh all` **9/9 PASS**. W2 stays opt-in OFF; H6 remains parked.                                                                                                                                                                                                                                                |
| 2026-08-08 | **#216 closed** (PR #232): serialize #170b snapshot save vs next generate; Series S `all` ×6 PASS (kvsnap 551→19).                                                                                                                                                                                                                                                                                                                                                                                                               |
| 2026-08-08 | **#223 closed** (PR #234): catalogue `n_predict` 1024 + console gate `thinkdone` (short happy path); hard multi-step may still exhaust CoT. Suite **10** gates. CSV `bench/results/phase15-thinking-complete.csv`.                                                                                                                                                                                                                                                                                                               |
| 2026-08-08 | **#130 closed** product-mitigated (max_length saturate + dml_warmup; mechanism not node-proven). **v1.5.4.0** cut.                                                                                                                                                                                                                                                                                                                                                                                                               |
| 2026-11-24 | F0 desk: Granite-4.0-H-Tiny (`granitehybrid`) enters the #273 funnel as #525. Official Q3_K_S GGUF on pin `d812350`; first Mamba2-class hit of the #275 reopen condition (arch on pin + GGUF in the envelope). Host T1 / #512 snapshot and Series S T3 receipts in `bench/results/2026-11-24-granite40-h-tiny/`. The #273 row is [model-matrix.md](model-matrix.md) §I1. Does not reopen H2.                                                                                                                                     |

## Inference choices at the current pin

Assessment at xllama `62a577e`, 2026-11-27. The shipping GGUF path calls the llama.cpp library from the xllama CLI and Session. Features in upstream `llama-server` need their own integration, even where the same source tree builds them. An experiment below starts on host CPU. Each intended console SKU needs its own package, placement evidence and numerical validation. An upstream paper or speed measurement on another accelerator establishes a mechanism only.

### Decoding and serving

| Technique and implementation maturity                                                                                                                   | Resource trade-off                                                                                                                                                                                                      | Decision and discriminating test                                                                                                                                                                                                                                                                            |
| ------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Prompt lookup / n-grams. xllama already verifies drafts from token history in its shared GGUF loop.                                                     | Bounded draft, a history search and extra logit rows. It pays off when accepted tokens save more work than search, verification and KV rollback cost.                                                                   | Keep opt-in. W2 measured mixed results. Compare edit, repetition and open chat with the existing host and console W2 scripts. Record actual accepted/drafted, fixed-output latency, rejected-tail cleanup and the next clean request.                                                                       |
| Separate draft model. The pin has a target/draft verifier upstream.                                                                                     | A second set of weights, KV and draft work competes for the same memory and bandwidth. Check tokenizer IDs, special tokens and the longest verification batch.                                                          | The previous H3 chat screen failed. Reopen for an identified fitting pair and workload only. Compare target-only against verified output, latency tails and total working set at equal context.                                                                                                             |
| MTP heads and EAGLE-family feature drafting. The pin lists `draft-mtp` and `draft-eagle3`. EAGLE-3 consumes intermediate target features.               | Requires compatible learned heads or a paired artifact, intermediate activations, extra logit rows and successful rollback. Eligibility is checkpoint-specific.                                                         | Host experiment for a supported exact pair with fixed file hashes. Compare greedy output first, then target-distribution agreement under sampling. Measure head extraction, draft and verifier time, acceptance and peak memory separately.                                                                 |
| Early-exit self-speculation (LayerSkip). Research checkpoints train intermediate exits.                                                                 | Shares weights, adds intermediate-state retention and full-depth verification. Arbitrarily skipping layers changes predictions.                                                                                         | Defer until a compatible trained exit and supported verifier exist in the selected backend. Run the same tests as MTP, including fallback on rejection.                                                                                                                                                     |
| Continuous batching and paged KV. Upstream server slots and vLLM PagedAttention target concurrent sequences. xllama admits one compute job per process. | A queue and more active sequences can improve aggregate output at the cost of per-request latency, additional KV, block bookkeeping and cancellation isolation. DirectML restricts concurrent Run calls on one session. | Retain single-session admission on console. If measured load justifies multiple sequences, compare upstream host slots with the current concurrent-client busy baseline. Measure successful requests/s, busy rate, individual P95 and KV peak. Test cancellation and isolation before any product decision. |

The acceptance count alone cannot predict latency. At nonzero temperature, exact speculative sampling requires a verification scheme that preserves the target distribution. A change in random-number consumption can change one seeded transcript even when the distributions agree. See the [pinned upstream speculator](https://github.com/ggml-org/llama.cpp/blob/d81235049384534c167caea52b85a694f6103d14/docs/speculative.md), [speculative sampling](https://proceedings.mlr.press/v202/leviathan23a.html), [MTP](https://arxiv.org/abs/2404.19737), [EAGLE-3](https://arxiv.org/abs/2503.01840), [LayerSkip](https://aclanthology.org/2024.acl-long.681/), [PagedAttention](https://arxiv.org/abs/2309.06180) and the [DirectML EP restrictions](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html).

### Attention, precision and checkpoint selection

| Technique and implementation maturity                                                                                                                                                   | Benefit, cost and numerical risk                                                                                                                                                                 | Decision and discriminating test                                                                                                                                                                                                                                                                                                                                                             |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Flash Attention. GGUF contexts use the pinned implementation. The D3D12 matmul configuration keeps KQV on CPU and requests FA for auto.                                                 | Tiling reduces intermediate traffic. Actual execution depends on the attention backend, tensor shape, mask and dtype. Floating-point reduction order can change.                                 | Retain qualified paths. Compare FA auto/on/off at fixed prompt and cache type, short and long prefill, then decode. Capture placement and use [ADR 0010](adr/0010-logit-parity-reference-spread.md) for GPU arithmetic.                                                                                                                                                                      |
| GQA / MQA and sliding-window attention. The GGUF checkpoint supplies KV-head counts and layer-specific windows.                                                                         | Fewer KV heads reduce bytes per position. Windowed layers restrict accessible history and may cap state. Global layers in mixed models still grow.                                               | Adopt model-declared semantics. Compare memory slopes and retrieval across the window boundary. Include full-attention layers, distinct K/V dimensions and padding in admission.                                                                                                                                                                                                             |
| Quantized KV and mixed precision. GGUF exposes K and V types. xllama can request Q8_0 K/V with FA and has a session fallback.                                                           | Quantization saves KV memory, adds dequantization and rounding. A recurrent state's memory need differs from a Transformer's KV slope.                                                           | Keep optional per model. Record requested and effective dtype, context reached, peak and decode. Pair f16/Q8_0 on short and near-limit contexts with teacher-forced KL, top-token agreement and long-context retrieval.                                                                                                                                                                      |
| Prefix reuse and snapshots. The resident Session and hybrid prefix checkpoint are already implemented.                                                                                  | Reuse avoids repeated prefill. A snapshot costs memory and restore time. An invalidated prefix can silently alter logits.                                                                        | Keep session-local reuse and bjoern2088's credited hybrid idea. Test exact-prefix, one-token divergence, adapter/model switch and cancellation against fresh prefill. Cross-request shared prefix blocks need a demonstrated multi-slot workload.                                                                                                                                            |
| Context compression, pruning or summarization. These transform the history presented to the model.                                                                                      | May reduce prefill and cache size while losing facts, tool arguments or instructions. A changed history invalidates cached state.                                                                | Keep experimental, explicit and reversible. Compare retrieval at several depths, tool transcripts, task quality and time to answer against the full history.                                                                                                                                                                                                                                 |
| Weight-only K-quants, INT4/INT8, importance matrices and per-tensor mixed quantization. The pinned host quantizer supports `--imatrix`, `--tensor-type` and output/embedding overrides. | Smaller resident weights and reads per token can trade accuracy for bandwidth. Scale/group metadata and fallback to other kernels affect actual bytes and speed. Calibration costs host compute. | Start with one source checkpoint, quantizer commit and calibration-corpus digest. Compare real file bytes, operator coverage, peak, TTFT, prefill and decode. Judge perplexity on held-out text and task quality with the same tokenizer. Requantizing an already lossy artifact confounds the comparison.                                                                                   |
| Activation precision. Local D3D12 weight matmuls already support particular quantized operand paths. ONNX uses the exported graph and the chosen EP.                                    | A packed weight format alone says nothing about activation precision or executed dot instructions. Exact operand quantization, accumulator width, tiling and fallback can dominate.              | Keep model/operator allowlists. At matched operand types, validate kernels against dequantized references and compare whole-model logits. Qualify each extra type independently against its actual CPU/default route.                                                                                                                                                                        |
| SSMs (Mamba/Mamba-2), RWKV and linear/recurrent attention. The pin contains Mamba, RWKV and DeltaNet-family code.                                                                       | Fixed-size per-sequence state can save memory at long context. Recurrent state may be expensive to snapshot or rewind, and backends differ in scan/update kernel support.                        | Test an actual convertible checkpoint per family on CPU. Measure bytes vs context, first/next turn, reset, rollback, long-range recall and steady decode. A loader or synthetic shape alone qualifies neither quality nor GPU execution.                                                                                                                                                     |
| Hybrid Transformer/SSM and sparse MoE. The pin includes Granite hybrid and multiple MoE graphs.                                                                                         | Hybrid full-attention layers still grow KV. MoE reduces active weights per token, while resident weights or SSD misses can dominate capacity or latency.                                         | Retain measured resident candidates and use [the MoE campaign](superpowers/plans/2026-11-24-moe-engineering-program.md) for streamed parity and CPU/GPU gates. [PR #699](https://github.com/gianlucamazza/xllama/pull/699) maps candidate architectures to tensor layouts. Measure answer latency including reasoning tokens. Changing top-k routing requires a separate quality evaluation. |

For ordinary full-attention layers, the unpadded KV payload per token is the sum over layers of KV heads times (key width × key bytes plus value width × value bytes). Quantized types have block overhead. Use upstream graph sizing for the actual context, alignment, recurrent state and placement. Primary references include [FlashAttention](https://arxiv.org/abs/2205.14135), [GQA](https://aclanthology.org/2023.emnlp-main.298/), [MQA](https://arxiv.org/abs/1911.02150), [sliding windows](https://arxiv.org/abs/2310.06825), the [pinned quantizer](https://github.com/ggml-org/llama.cpp/blob/d81235049384534c167caea52b85a694f6103d14/tools/quantize/README.md), [Mamba](https://arxiv.org/abs/2312.00752), [RWKV](https://arxiv.org/abs/2305.13048) and [linear attention](https://proceedings.mlr.press/v119/katharopoulos20a.html).

### Bounded calibration and heterogeneous execution

Run calibration offline with the existing benchmark and session controls. Start with the catalogue route. Test one knob at a time, then a small set of feasible combinations. Bound the candidate count, repetitions, time, memory and SSD reads before the run. Use the existing admission estimate and actual process/device budgets before each trial. A measured two-turn chat and a single long prefill can prefer different settings.

| Candidate group                                | Experiment boundary                                                                                                                                                                                                                                                                                               |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Backend, CPU threads and GPU layers            | Compare CPU first, then the model's qualified GGML/D3D12 layer placements or allowlisted ONNX route. Record actual backend, layers, CPU fallback, submissions and waits. Vary decode and batch threads independently where supported.                                                                             |
| Batch, microbatch, context and KV precision    | Within admitted limits, vary logical batch separately from physical microbatch. Hold input and output token counts fixed. Report actual context after any fallback, TTFT, P95 decode latency and peak at the largest requested context. A shorter context or lower-precision cache changes the service delivered. |
| Operator placement and GPU specialization      | Use the backend's supported-op query, built-in scheduler and established CPU fallback. Keep intermediates on one device where the graph permits it. Compare full-request latency and copies at the same token count, including CPU sampling and synchronization.                                                  |
| Expert cache, prefetch and CPU/GPU/SSD overlap | After the CPU parity gate, sweep cache bytes and bounded in-flight reads against a no-prefetch control. Verify selected expert IDs, logical vs physical reads if available, overlap from traces, tail stall and memory peaks. GPU expert staging waits for the separate GPU gate.                                 |

A reusable profile would record model and adapter hashes, tokenizer, effective quantization, prompt/context class, device SKU, CPU features, adapter/driver and D3D capability results, OS build, package SHA, backend gitlink or DLL hashes and policy version. Any changed key invalidates the measurement. A candidate applies only after its numerical and memory gates and a repeatable paired improvement on that device. Manual settings take precedence within admission and capability limits. A missing or stale profile resolves through the existing catalogue/CPU fallback. Calibration takes place during a separate benchmark run.

### Upstream qualification checkpoint

On 2026-11-27 xllama pinned llama.cpp `d8123504` (0.6.0 development series) with bundled ggml 0.26.0. The latest published llama.cpp release was [v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0) at `17152752`, with ggml 1.1.1, per-tensor quantization targeting a file-size/bit budget and upstream server scheduling changes. Evaluate those in the existing [pin-update issue #522](https://github.com/gianlucamazza/xllama/issues/522). The two UWP source inventories, all current patches, the CPU smoke and the candidate console package need requalification together.

The release source contains the K-shift buffer guard (0003), recurrent zero-fill (0004) and parser control-character escaping (0006). These are removal candidates on a pin change. [PR #700](https://github.com/gianlucamazza/xllama/pull/700) demonstrates why a passing patch check alone cannot establish that a backport is still needed. The upstream LFM2 parser passes `allow_undeclared = true` while local 0007 restricts this behavior to auto tool choice. Test required, named and auto tool policies, including the prefix behavior from 0005. Keep the AppContainer guards (0001) pending an equivalent implementation and a packaged PE import audit. See the [patch inventory](../patches/README.md) and [upstream LFM2 parser](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/common/parsers/lfm2.cpp).

The [vendor lifecycle](vendor-lifecycle-plan.md) owns ORT/GenAI pins and package removal gates. Microsoft's DirectML is in sustained engineering. Windows ML and AMD HIP remain desktop comparisons with their own OS, provider and device requirements. Xbox AppContainer support requires separate package and device evidence. [Microsoft DirectML](https://learn.microsoft.com/en-us/windows/ai/directml/dml) · [Windows ML](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/overview) · [AMD Windows system requirements](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html).

Reuse the [fork inventory and contribution credits](community-forks.md). Chorss' D3D12 placement/timing, Christopher Bearman's D3D12 kernels and Stan's SSD expert path have separate review and target gates. Each proposed default needs a receipt from the target package and console. [GPU work #589](https://github.com/gianlucamazza/xllama/issues/589) · [#590](https://github.com/gianlucamazza/xllama/issues/590) · [SSD work #479](https://github.com/gianlucamazza/xllama/issues/479).

## Related issues

- #210 W2 prompt-lookup — **closed** (eng opt-in shipped; product default OFF after M3)
- #211 W3 gpubw gate — **closed PASS** (119.07 GB/s); PR #227
- #228 H6 eng follow-up — **K3** after H6.3 (`rows` console median 143.06 GB/s packed); D2-r2 PASS, D3 shipped (GPU default for LFM2.5-1.2B (Coder-3B: D3 receipt only; withdrawn 2026-10-25, non-commercial research licence)), FA fix (decode 1.90× / 1.88×); #309 #310 closed; open follow-up #313 ([gguf-gpu-decode.md](gguf-gpu-decode.md))
- #130 DML max_length valley — **closed** product-mitigated 2026-08-08
- #216 kvsnap save race — **closed** PR #232 (`all` ×6)
- #223 thinking-tier completion — **closed** PR #234 (`thinkdone` + n_predict 1024)
