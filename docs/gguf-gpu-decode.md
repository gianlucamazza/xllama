# GGUF GPU decode — design, gates and verdicts

> **SSOT for the GGUF GPU decode design** (H6 follow-up, #228): architecture,
> cost model, predeclared gates (D1, D2, D2-r2, D3, FA) and their verdicts.
> Kernel evidence lives in [phase15-re-opt.md](phase15-re-opt.md) (WS-E /
> H6.3). The gate tables here are verdict evidence, read from the CSVs in
> `bench/results/` (listed in `bench/README.md`); shipped defaults stay in
> [benchmarks.md](benchmarks.md). Platform limits are only in
> [uwp-constraints.md](uwp-constraints.md).

**Status (2026-11-16):** the GPU path is verified correct on both gate
models under the amended ADR 0010: every weight product matches an exact
reference and the output is as close to the CPU's as another CPU build's
([LFM2.5-1.2B](research/evidence/2026-11-16-adr0010-control-lfm25-1.2b/README.md),
[Coder-3B](research/evidence/2026-11-15-adr0010-control-2/README.md)). The
four-column prefill kernel (#414) is correct (output byte-identical) but
failed its preregistered performance campaign: 1.5 times faster prefill on
Coder-3B, 15 % slower on LFM2.5-1.2B
([campaign](research/evidence/2026-11-16-c4-performance/README.md)). It is
not promoted: #414 is closed without merge and its branch is kept. #778 rebuilds
the Q4_0 four-column shader, opt-in and off, under a new preregistration. The dated sections below record each step as it happened; a
"stay stopped" in an earlier section is superseded by the later ones.

**Status (2026-10-25):** the shipping catalogue GPU default is LFM2.5-1.2B.
Qwen2.5-Coder-1.5B (the coding option) runs on the CPU; it has no D2-r2
receipt. Qwen2.5-Coder-3B is not in the catalogue (benchmark; model under a
non-commercial research licence); its D3 numbers below stay as receipts.

**Status (2026-10-02): D3 shipped.** Qwen2.5-Coder-3B and LFM2.5-1.2B decoded
on the d3d12 backend by default (catalogue `gpu_layers`); other GGUF models
stay on the CPU. History: D1 = `D2-matmul-only`; D2a = PASS; D2 = FAIL (peak
RAM, Coder-3B H9). **D2-r2 = PASS** on both gate models (q8 activations,
one-copy tied embedding, smaller compute reserve, zero-size ops kept on the
GPU; CI `1.6.0.1156`): Coder-3B decodes 1.60× and LFM2.5-1.2B 1.64×. Next is
D3, the per-model default (done; see below). `gguf_gpu_layers.txt` remains
the operator override. **FA fix (CI `1.6.0.1163`):** the GPU path keeps Flash
Attention like the CPU path. Decode is now 1.90× (Coder-3B) and 1.88×
(LFM2.5-1.2B).

## Why

GGUF decode on Series S is bandwidth-bound on the CPU (~12–13 GB/s effective,
[phase15-re-opt.md](phase15-re-opt.md) baseline). H6.3 measured our own D3D12
Q4*K GEMV at **143.06 GB/s packed** (`bench/results/phase15-gpugemv-h63.csv`,
K3). The predeclared ladder sends K3 to a decode \_design*, not a backend: one
GEMV tile is not a decode step. This document fixes the architecture and the
gates before any backend code exists.

## Architecture

A **ggml backend `d3d12`**, owned by xllama (`src/bridge/`, not the
`llama.cpp/` submodule), statically linked and registered at runtime with
`ggml_backend_register()` before the model loads. The API is public
(`ggml-backend.h`); no dlopen ([uwp-constraints.md](uwp-constraints.md) §3).

The GGUF loader requests layers from the catalogue or the operator override.
An eligible device is cache-coherent UMA and reports
[shader model](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_shader_model)
6.4 or higher: every kernel is `cs_6_4` and uses
[`dot4add_i8packed`](https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/hlsl-shader-model-6-4-features-for-direct3d-12).
The query starts at 6.9 and steps down while the runtime returns
`E_INVALIDARG` for a model it does not know
([`d3d12_shader_model.h`](../include/xllama/d3d12_shader_model.h), #796). A device
that fails either check is declined before any pipeline state is created, with
the reason in the log. With an eligible device, llama.cpp selects a buffer type
per weight and schedules each graph node on a backend that can execute it.
If registration fails, the load starts on CPU. The probes and backend share
the system D3D12 runtime through `d3d12_dyn`. The application reads the logits
on CPU and uses its existing sampler and resident session.
[Layer and context setup](../src/bridge/llama_gpu.h) · [Platform limits](uwp-constraints.md)

Rejected: the ggml Vulkan backend (no Vulkan in the AppContainer); DirectML
(no fused low-bit GEMM, [uwp-constraints.md](uwp-constraints.md) §12); a
hand-written forward pass outside ggml (duplicates llama.cpp per-architecture
code — LFM2 short-conv, Qwen biases — and splits the sampler chain).

### GGML operator coverage

These are the cases in `dev_supports_op` at [827c22a](https://github.com/gianlucamazza/xllama/commit/827c22af2d361a4b6e185e332a50ef9a3c335609).
`D3D12_Weights` holds read-only weights. `D3D12_Host` lets both processors
access activations. A layer count alone cannot establish which operators
executed. `InferenceResult::gpu_layers` is the request capped at the model's
layers + 1, as in llama.cpp's "offloaded N/M layers" log line. A weight whose
type no kernel reads stays in a CPU buffer inside a "GPU" layer. The measured
placement is `gpu_weight_bytes`, the bytes in `D3D12_Weights` (log line
`gguf gpu layers placed: …`), and execution is the D3D12 phase counters
([#1032](https://github.com/gianlucamazza/xllama/issues/1032)). The predicates are in the
[placement rules](../src/bridge/ggml_d3d12_rules.cpp), the dispatch loop in the
[backend](../src/bridge/ggml_d3d12_graph.cpp) and the HLSL in [shaders](../shaders).

| ggml node                                         | When it can run on D3D12                                                                                                                                                                                                                                                                                               | Work performed                                                                                                                                                                                                                                                                    |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MUL_MAT`                                         | Contiguous 2-D weight in `D3D12_Weights`, contiguous F32 activations with matching inner dimension K, F32 output. K is positive and divisible by 256. Nonempty dispatches must fit the group limits. Q4_0, Q4_K and Q6_K pipelines are required. Q5_K, IQ4_XS and IQ3_XXS each need both thread widths for their type. | The CPU packs Q8_0 activations for Q4_0 weights and Q8_K for the other five types. One GPU group handles up to four output rows for one activation column. Zero output columns require no dispatch. Q8_0 **weights** and batched 3-D matmuls stay on CPU.                         |
| `GET_ROWS`                                        | Contiguous 2-D Q6_K weight in `D3D12_Weights`, a contiguous vector of I32 row IDs, F32 output, row width divisible by 256 and within dispatch limits. The loader places a tied Q6_K `token_embd` there when the GGUF has no separate output weight.                                                                    | The CPU stages and checks row IDs. The GPU dequantizes just the selected rows.                                                                                                                                                                                                    |
| `ADD`                                             | The bias knob is on, its pipeline initialized and the operands match a 2-D F32 activation with contiguous elements within each row plus one contiguous, matching-width F32 bias vector in `D3D12_Weights`.                                                                                                             | The GPU adds the shared bias to each column. Residual adds stay on CPU. [Bias ADD contract](#bias-add-on-the-gpu-opt-in-experimental)                                                                                                                                             |
| `ROPE`                                            | Its own knob is on and the pipeline initialized. Contiguous F32 inputs/outputs with equal shape, one I32 position per token, NORMAL or NEOX mode and an even rotation width that fits the head. Host visibility, shape, scaling and dispatch limits are checked.                                                       | The CPU constructs the sin/cos table. The GPU rotates each head and copies the unrotated tail. [RoPE contract](#rope-on-d3d12-opt-in-step-1-of-the-cuts-below)                                                                                                                    |
| `NONE`, `RESHAPE`, `VIEW`, `PERMUTE`, `TRANSPOSE` | The backend accepts these metadata nodes.                                                                                                                                                                                                                                                                              | No shader dispatch. A view can still give a later arithmetic node an unsupported layout.                                                                                                                                                                                          |
| `RMS_NORM` and broadcast `MUL`                    | With the segment switch and the required pipelines. Supported rows are contiguous F32, with a matching read-only weight vector for MUL. An adjacent pair fuses when it belongs to one GGML backend split and the norm intermediate has no other consumer.                                                              | Unsupported layouts keep the CPU path. The next CPU activation quantization waits for the GPU producer.                                                                                                                                                                           |
| Split `SWIGLU`                                    | With `d3d12-swiglu.txt` = `1`, the segment and GPU activation quantization. The gate and up activations and output are contiguous, equal F32 shapes in backend host buffers.                                                                                                                                           | The quantizer can consume the SwiGLU result in the same submission, including single-column Q8_K.                                                                                                                                                                                 |
| Single-query `FLASH_ATTN_EXT`                     | With `d3d12-flash-decode.txt` = `1` and the optional pipeline ready. One F32 query, width 64, 32 query heads, eight interleaved F16 KV heads, one stream, and a packed F16 mask over at most 2,048 even-padded keys. The cache and output require `D3D12_Host`.                                                        | The scheduler uses the CPU for other attention layouts, prefill, and CPU-owned KV.                                                                                                                                                                                                |
| Remaining graph operations                        | The scheduler uses another backend. In the product GGUF graph this is CPU.                                                                                                                                                                                                                                             | Includes other elementwise operations, `SET_ROWS` KV writes, `FLASH_ATTN_EXT`, short convolution and `MUL_MAT_ID` expert projections. With GPU layers enabled, the context keeps the KV cache and attention on CPU and preserves CPU Flash Attention when requested through AUTO. |

The [Linux tests](../tests/test_ggml_d3d12.cpp) exercise placement rules and
CPU emulations. A device receipt comes from `d3d12be.flag` and records
`d3d12_ran=1` for each executed shape. The [Series S v1.8.1 evidence](../bench/results/2026-11-24-v181-series-s-release/README.md)
includes separate knob-off, bias and RoPE self-tests and matched RoPE on/off
logits on three models. [#504](https://github.com/gianlucamazza/xllama/pull/504)
records the earlier Series S paired bias ADD campaign on package `1.7.0.1702`.
Series S paired performance for RoPE remains a [proposal](#series-s-rope-preregistration-proposal).

### Submission contract

After `ExecuteCommandLists` a caller has to know whether the GPU finished, the
device was removed, or the work is still outstanding. `d3d12c::Submission`
(`include/xllama/d3d12_submission.h`, portable and host-tested) is the one
place that decides. The design record is
[2026-11-30-d3d12-submission-protocol.md](superpowers/plans/2026-11-30-d3d12-submission-protocol.md).

- Only a fence value the queue accepted a signal for establishes completion.
- A fence value of `UINT64_MAX` is device removal. So is a rejected signal when
  either the fence reads `UINT64_MAX` or `GetDeviceRemovedReason` fails; a
  rejected signal on a live device leaves the submission pending.
- A wait gives up after `kSubmissionWaitLimit` (5 s) and reports the submission
  pending. It does not report failure of the work: the GPU may still run it.
- While a submission is pending, its owner keeps everything the list
  references and starts no other submission. A later poll settles it.

The GPU probes wait through it with an event, or by spinning. The GGML
backend uses the same type: a graph submission spins, a weight copy spins for
200 µs and then sleeps in 1 ms steps. What a backend submission bound stays
owned until the submission is settled, and any outcome other than completion
disables the backend for the process
([#714](https://github.com/gianlucamazza/xllama/issues/714)).

#### Preregistered check of the shared submission path

Moving the backend's submission code into `D3d12Transfer` and onto
`Submission` must not change what a decode costs. Written before any console
run:

- **Arms.** Base: the commit on `main` before `D3d12Transfer`. Candidate: the
  backend on `Submission`. One Series S under the Game designation, the same
  model file.
- **Packages.** Four MSVC CI packages with rising revisions, installed in
  place in the order A1, B1, B2, A2 (A is the base, B the candidate). ABBA
  cannot be done with two packages: the same version cannot be installed
  again in place, and a lower one is a downgrade. A1 and A2 are two builds of
  the base commit, B1 and B2 two builds of the candidate commit. The receipt
  records each revision, commit and SHA-256.
- **Correctness.** `scripts/bench-d3d12-selftest.sh --hardware xbox-series-s
--capabilities` on each package: `GATE=PASS`.
- **Speed.** `scripts/bench-xbox-ort.sh lfm25-1.2b-instruct --gpu-layers 99
--hardware xbox-series-s` with `--ignore-eog` and greedy sampling, the
  settings of the bias ADD control above. Decode, prefill and time to first
  token of the candidate must lie within the #503 equivalence range,
  0.98–1.02× of the base.
- **Per-submission overhead.** From `scripts/parse_d3d12_layer_log.py
--phase-summary`, `(record_ms + exec_wait_ms − gpu_ms) / submissions` for
  the decode phase. The submission and dispatch counts of the two arms must be
  identical. The candidate fails if its mean over its two runs exceeds the
  base mean by more than 2 % **and** by more than the difference between the
  two base runs.
- **Outcome.** A pass allows both changes to merge. A fail on speed or
  overhead: a third package with `D3d12Transfer` alone says which change is
  responsible; that one is reworked and the check repeated. A selftest
  failure stops the run.

**Result (2026-11-30): PASS.** Selftest `GATE=PASS` on all four packages.
The candidate's decode, prefill and time to first token are 1.006×, 1.005×
and 0.995× of the base. Submission and dispatch counts are identical. The
overhead per decode submission is 48.23 µs against 48.25 µs. Packages, raw
rows and limits:
[bench/results/2026-11-30-d3d12-shared-submission](../bench/results/2026-11-30-d3d12-shared-submission/README.md).

## Cost model

```
t_token = Σ_splits (t_rt + bytes_split / BW) + t_cpu_rest
```

- **BW** = 143.06 GB/s (H6.3 `rows`, `kGpustepRowsBwGbs`).
- **Split rule (assumption, D2 verifies with `ggml_backend_sched_get_n_splits`):**
  adjacent matmuls sharing an input run in one split — q/k/v, o, gate+up,
  down — so ~4 splits per layer plus the `lm_head`.
- **t_rt** — one CPU↔GPU round trip per split — and **t_cpu_rest** (norms,
  RoPE, attention, conv, sampling on the CPU) are unknown. D1 measures t_rt and
  the whole step; t_cpu_rest is measured in D2.

**Measured later:** the four-split rule undercounts. Coder-3B decode takes
about 218 submissions per token (FA result below), 6 per layer plus the
`lm_head`, not 145; Bielik-4.5B takes 421. See "Remaining cuts" under the bias
ADD section for the cause and the order to remove them.

Model tables (`gpustep_model()`, `include/xllama/gpustep.h`) come from the
GGUF headers (LFM2.5 QAD Q4_0) and the Qwen2.5-3B config plus the llama.cpp
Q4_K_M promotion rule (Coder-3B):

| Model                 | Splits | Bytes / token | GEMV at BW | + t_rt 20 µs |  + 50 µs | + 100 µs |
| --------------------- | -----: | ------------: | ---------: | -----------: | -------: | -------: |
| `qwen25-coder-3b`     |    145 |       1923 MB |   13.44 ms |     16.34 ms | 20.69 ms | 27.94 ms |
| `lfm25-1.2b-instruct` |     65 |        693 MB |    4.84 ms |      6.14 ms |  8.09 ms | 11.34 ms |
| `lfm25-350m`          |     65 |        217 MB |    1.51 ms |      2.81 ms |  4.76 ms |  8.01 ms |

**Projection, not a claim** — matmul+sync time only, without t_cpu_rest.
`xllama-cli --gpustep` prints this table. The smaller the model, the larger the
share of fixed per-split cost: GPU decode is a 1B–3B lever first.

## Risks and the gate that settles each

| Risk                                                                                                                             | Settled by    |
| -------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| Round trips dominate (~145 per Coder-3B token)                                                                                   | D1a, D1b      |
| A system D3D12 device fails inside the XAML process (chat and LAN API live there; every GPU probe so far was headless)           | D1d           |
| Copies are avoidable on unified memory (weights/activations in a CPU-visible heap)                                               | D1c (informs) |
| Prefill: weights in the GPU buffer also send prefill matmuls to the GPU — needs a batched kernel or CPU-side prefill             | D2 prefill    |
| Numerics: fp32 accumulation order differs from the CPU, greedy text can diverge                                                  | D2 H9         |
| ORT DirectML (Agility factory) in the same process after our device exists (`routing` gate)                                      | D2 gates      |
| GPU budget ([uwp-constraints.md](uwp-constraints.md) §7) and contention with diffusion/DML (audit Proposal C, compute admission) | D2 peak / D3  |

## Phases and predeclared gates

All console gates run on the CI MSVC package (`xllama-appx`), never a
crossbuild.

### D1 — probe (`gpustep`, measure-only)

`gpustep.flag` (headless) and `gpustep-inproc.flag` (inside the XAML process,
after `Window.Activate()`), `scripts/bench-gpustep.sh`, CSV
`bench/results/phase15-gpustep-d1.csv`. Sections: `caps` (UMA,
CacheCoherentUMA), `heap` (N=K=8192 GEMV with W in DEFAULT / UPLOAD / CUSTOM
WRITE_BACK-L0), `rt` (N=256 K=2048: host X → GPU → host Y; event-copy,
spin-copy, spin-zerocopy), `step` (one simulated token per model; `sync` = CPU
round trip per split, `nosync` = all splits in one submit). Q6_K matmuls are
simulated as bytes-equivalent Q4_K rows.

| Gate  | Criterion                                                                                                                       |
| ----- | ------------------------------------------------------------------------------------------------------------------------------- |
| D1-G1 | `rt` copy variants and the DEFAULT `heap` GEMV match the CPU reference (tolerance as gpugemv G1) in the headless process        |
| D1a   | best headless `rt` median ≤ **100 µs**                                                                                          |
| D1b   | headless `qwen25-coder-3b/sync` median ≤ **40 ms** (40 + ≤ 11 ms CPU work = 51 ms = 1.4× the CPU 14.0 tok/s, `phase14-console`) |
| D1c   | decision only: best CPU-visible heap ≥ 0.9× DEFAULT GEMV BW → host-visible buffers in D2, else DEFAULT + copies                 |
| D1d   | in-XAML run: D1-G1 holds and no device-removed / HRESULT error                                                                  |

Ladder (`gpustep_evaluate`, printed by `xllama-cli --gpustep-verdict`; the command exits 1 on `NotAVerdict`):

| Verdict          | Condition                                                    | Next                                           |
| ---------------- | ------------------------------------------------------------ | ---------------------------------------------- |
| `D2-matmul-only` | D1-G1 + D1a + D1b + D1d                                      | D2 as designed above                           |
| `D2-fused`       | D1d, but D1a or D1b fails while the `nosync` step is ≤ 40 ms | D2 claims more ops per split (fewer syncs)     |
| `park-3b`        | D1d, and even the `nosync` step misses 40 ms                 | park #228 with the number                      |
| `park-gui`       | D1d fails                                                    | park for GUI/API (headless-only is no product) |
| `NotAVerdict`    | a required row is missing or D1-G1 fails headless            | fix the probe, rerun                           |

### D1 result (2026-10-01)

CI MSVC package `1.6.0.1117` (run 36927534262), Series S, both processes,
`bench/results/phase15-gpustep-d1.csv`. Every row `ok=1`, `d3d12_ran=1`;
`caps`: UMA = 1, CacheCoherentUMA = 1.

| Measure                                                 | Headless            | In-XAML             |
| ------------------------------------------------------- | ------------------- | ------------------- |
| `rt` spin-zerocopy / spin-copy / event-copy (median µs) | 49.7 / 53.1 / 56.9  | 61.0 / 60.8 / 71.0  |
| `rt` p90, best variant (µs)                             | 53.8                | 155.3               |
| `heap` DEFAULT / UPLOAD / CUSTOM (GB/s)                 | 144.4 / 57.7 / 57.8 | 118.7 / 52.1 / 53.9 |
| `qwen25-coder-3b` sync / nosync (ms)                    | **21.16** / 14.74   | 21.50 / 14.90       |
| `lfm25-1.2b-instruct` sync / nosync (ms)                | 8.50 / 5.68         | 8.66 / 5.69         |
| `lfm25-350m` sync / nosync (ms)                         | 4.89 / 2.26         | 4.97 / 2.27         |

| Gate  | Result                                                                                        |
| ----- | --------------------------------------------------------------------------------------------- |
| D1-G1 | PASS (headless and in-XAML)                                                                   |
| D1a   | PASS — 49.7 µs ≤ 100                                                                          |
| D1b   | PASS — 21.16 ms ≤ 40                                                                          |
| D1c   | **DEFAULT + copy** — CPU-visible heaps read at 0.40× DEFAULT (57.8 vs 144.4 GB/s) despite UMA |
| D1d   | PASS — the system D3D12 device works next to the compositor                                   |

**Ladder: `D2-matmul-only`.** What the numbers say:

- The cost model holds: Coder-3B `sync` 21.16 ms against 20.69 ms projected at
  t_rt = 50 µs; `nosync` 14.74 ms against 13.44 ms of pure GEMV.
- Sync costs ~6.4 ms per Coder-3B token (145 splits × ~44 µs): real, but
  inside the gate. D2-fused stays an optimisation, not a prerequisite.
- Weights go in DEFAULT heaps. UMA is real (`cc_uma=1`) but CPU-visible pages
  halve GPU read bandwidth; only small per-split activations go through upload
  and readback buffers (zero-copy X/Y saves ~3 µs per round trip).
- In-XAML: medians match headless, the p90 round trip triples (155 µs) and
  DEFAULT-heap GEMV drops 18% — the compositor shares the GPU. D2 must be
  measured in the UI process, not only headless.
- Still no tok/s: CPU-side ops (t_cpu_rest) are not in any of these numbers.

The `gpugemv` rerun on the same package (regression check for the
`d3d12_compute` refactor) gave `rows` 138.11 GB/s (−3.5% vs 143.06, inside
±5%), `wave32` 24.99, `dot4` 139.50 — K3 unchanged.

### D2 — implementation (decided against the pinned llama.cpp)

`include/xllama/ggml_d3d12.h` + `src/bridge/ggml_d3d12_*.cpp`, a GPU-type ggml
device registered with `ggml_backend_register()`:

- **Two buffer types.** llama.cpp lists a GPU device's _default_ buft before
  its extra bufts, and the scheduler allocates activations in the default one.
  So the default is **`D3D12_Host`** (CUSTOM heap, WRITE_BACK/L0,
  `is_host`): CPU→GPU copies become `memcpy`, the CPU reads results in place,
  one round trip per split (the D1 zero-copy path). Weights go to the extra
  buft **`D3D12_Weights`** (DEFAULT heap, D1c).
- **`supports_op`** accepts `MUL_MAT` only when the weight already lives in
  `D3D12_Weights` (Q4_0 / Q4_K / Q6_K / Q5_K / IQ4_XS / IQ3_XXS, K multiple of
  256, contiguous, 2-D; F32 activations). llama.cpp's per-weight buft probe
  therefore skips the host buft; norms, biases, short-conv, `token_embd`
  (until D2-r2) and other types fall back to the CPU list by themselves.
- **Kernels** `shaders/ggml_d3d12_mmv_{q4_0,q4_k,q6_k,q5_k,iq4_xs,iq3_xxs}.hlsl`: the H6.3 `rows`
  layout plus a column index for prefill; Q4_0 (18 B) and Q6_K (210 B) blocks
  are read with 2-byte-aligned dword loads (Coder-3B Q6_K `ffn_down` rows are
  9030 B). Weight tensors get 16 B of padding: root descriptors have no bounds
  check. Two blobs per type, 64 or 128 threads per group,
  picked by K (`d3d12_mm_threads`: 128 from K = 4096): long-K `ffn_down`
  needs 8 chunks in flight, short K starves them (D2a runs 1 and 2).
- **`graph_compute`**: root constants + root SRV/UAVs per matmul, one submit,
  spin fence; the call returns with the work done.
- **Since D2-r2:**
  - each matmul input is quantized on the CPU by ggml's `from_float` (q8_0
    or q8_K) into a CPU-visible scratch; a matmul reading another matmul's
    output in the same batch waits for that batch;
  - `GET_ROWS` (Q6_K) runs for a tied `token_embd`;
  - `llama_gpu.h` caps `n_outputs_max` at what the context requests: 1, or
    1 + draft with prompt lookup; embedding contexts keep llama.cpp's
    default.
  - The selftest compares MUL_MAT with the CPU backend (rel ≤ 1e-5) and
    GET_ROWS bit for bit.

The original D2a console gate used Q4_0, Q4_K and Q6_K weights, ggml's
dequantizers as the reference (`rel_err ≤ 1e-2`) and a 100 GB/s packed
decode floor from GPU timestamps. Since D2-r2 the reference uses ggml-cpu's
activation quantizer and `vec_dot` (`rel_err ≤ 1e-5`). The current device profile
exercises decode and seven-column prefill for all six weight types, plus
512-column prefill for all except IQ3_XXS. The 3×256 IQ3_XXS case exercises
98-byte rows and has only a correctness gate. The 2048×2048 IQ3_XXS decode
floor is 55 GB/s, based on the [61.89 GB/s Series S receipt](../bench/results/d3d12-selftest-151804d-20261124.csv).
Decode rows for the other five types retain the 100 GB/s floor.
The floors assume the Game designation
([store-edition.md D1](store-edition.md#d1--game-vs-app-designation)).
The verifier reads it from the run's `app_memory_limit_mb` log line. Under App it
checks correctness only and reports `GATE=CORRECTNESS-PASS`.

For the current gate, replay an off-profile receipt with
`python3 scripts/verify-d3d12-selftest.py RECEIPT.csv`. The default profile
requires all six matmul types at their declared shapes and both GET_ROWS
shapes. The shapes, the tolerances and the throughput floors are not written in the
verifier: `scripts/d3d12_selftest_contract.py` reads them from the selftest's
own tables (`kSelftestCases`, `kSelftestGetRowsCases` and, for the opt-in
knobs, `kSelftestRopeCases`, `kSelftestPrefillTailCases` and
`kSelftestGpuQuantCases` in `src/bridge/ggml_d3d12_selftest.cpp`) and from the constants in
`include/xllama/ggml_d3d12.h`, and stops with an error when one no longer
matches. Each case must occur exactly once and carry the console writer's
`xbox-series-s` host label and a UTC timestamp in `YYYY-MM-DDTHH:MM:SSZ` format. Select `--require-bias-add` or
`--require-rope` for the corresponding enabled knob and provide
`--run-log LOG` when replaying. The console driver captures the current run's
log automatically. For capability testing, `--allow-unavailable-mmv` removes
an optional type's cases only when the run log records its pipeline creation
failure. Release checks use the full profile by default.

With `d3d12-bias-add.txt = 1`, `--require-activation-cache` also requires
the `cache_add_q4_0` correctness row. It runs twelve single-column Q4_0
projection → in-place F32 ADD → projection graphs. GGML views cover the same
bytes, either half of the projection input, or an adjacent range. The ADD
also runs with a padded row stride. The fixture uses both shared GGML owners
and independent owners bound into one mapped allocation. It reads back both
projections and the whole activation, changes the input on the CPU, and
checks a second graph submission. Each case requires four dispatches.
Independent adjacent ranges need two submissions including the replay. An
overlap or a shared owner needs three. The host test runs the same graphs
on ggml-cpu and checks the producer decision on those tensors. The run log
records the three projection readbacks and submission/dispatch counts per
layout. The Windows Server 2025 WARP test runs the same native gate with the
production weights upload, mapped heap, graph recorder, DXIL and fence.
Its dedicated executable creates a WARP device and hands it to the backend
with `ggml_d3d12_set_device` (`src/bridge/ggml_d3d12_internal.h`, #897); until
then it substituted WARP by renaming `create_device` at compile time. The
November 28 run
recorded 24 graph evaluations, 34 submissions and 48 dispatches across all
twelve layouts. [WARP receipt](../bench/results/2026-11-28-d3d12-activation-cache-warp.json).

The [Series S cache regression receipt](../bench/results/2026-12-11-d3d12-cache-series-s/README.md)
covers the existing dispatch path after #1207. The
[Series S Q8_0 self-test receipt](../bench/results/2026-12-11-d3d12-q8-0-series-s/README.md)
records the separate #1208 candidate and its throughput gate failure. The
[Q8_0 model control](../bench/results/2026-12-11-d3d12-q8-0-model-control/README.md)
records its separate ADR 0010 distribution result.

The identity key from #534 keeps an allocator's new tensor from hitting the
previous owner's quantized copy. An earlier write through a different owner
can also change the existing input. The backend now compares its mapped byte
span before reusing or creating that copy. A padded write conservatively
includes its stride gaps. This follows Christopher Bearman's overlap work
([fork commit](https://github.com/christopherbearman/xllama/commit/5d797e1))
and the segment qualification in [#753](https://github.com/gianlucamazza/xllama/issues/753).

### Windows WARP full-model logit control

The `model-capture` and `model-compare` jobs of the [WARP workflow](../.github/workflows/d3d12-warp.yml) load a
2.1 MiB, one-layer GGUF through llama.cpp. The 256-wide model has Q4_0 weights
for the FFN gate and output projection. All three arms read the same model
bytes. The Windows CPU and WARP arms use the same executable, and Linux
builds an independent CPU reference from the same pin. Each of eight prompts
uses a 12-token prefill and five teacher-forced decode calls. Every WARP call
must execute two D3D12 dispatches. Both CPU arms require zero GPU dispatches.

The [frozen declaration](../tests/windows/d3d12-model/declaration.json) applies
the [ADR 0010](adr/0010-logit-parity-reference-spread.md) distribution test to 136 complete
19-logit rows per arm. CI retains the F32 rows, SHA-256 digests, per-position
errors, phase counters and bootstrap verdict. The Windows CPU arm supplies
the baseline and the Linux CPU arm supplies the measured reference spread.
This synthetic software-adapter control provides host evidence. Console
model qualification still uses its declared Xbox models, prompts and hardware.
The [2026-11-28 hosted run](research/evidence/2026-11-28-warp-model-logits/README.md)
failed the frozen KL-ratio bound. All 136 top tokens matched. The two CPU
arms were byte-identical, so that bound was zero. The workflow now judges
the [v3 declaration](../tests/windows/d3d12-model/declaration-v3.json),
which adds the float32 KL floor of the
[2026-11-29 amendment](adr/0010-logit-parity-reference-spread.md#amendment-2026-11-29)
(2⁻⁴³ nats, two ulps below a logit magnitude of 4) for a zero spread. The
v2 declaration stays unchanged and still reproduces the 2026-11-28 FAIL.

The same jobs also run a second fixture for the #753 layer segment
(`scripts/cpu-smoke-fixture.py --warp-segment`): two Qwen2-architecture layers
with grouped-query attention, q/k/v biases and neox RoPE, Q4_K projections and
FFN, and Q6_K `ffn_down` and output, the weight types of Qwen2.5-Coder-3B
Q4_K_M. gguf-py cannot quantize K types, so its blocks are drawn at random with
a fixed small scale, which the fixture's pinned SHA-256 freezes. `phases.csv`
records the flush reasons above per evaluation, and `report.py` requires them
to account for every submission.

Its first declaration
([v4](../tests/windows/d3d12-model/declaration-segment.json), v3's criterion)
failed with every knob off: the two CPU arms agree on K-quant weights to a
mean KL of 9.4e-17 but not bit for bit, so the ratio bound (1.9e-16) falls
below float32 resolution and rejects any GPU summation order. The WARP arm
agreed on all 136 top tokens; 7 positions in 3 prompts differ by up to 3.5e-3,
the q8 rounding flips of ADR 0010
([#753](https://github.com/gianlucamazza/xllama/issues/753#issuecomment-7374013510)).
That verdict stands. The
[v5 declaration](../tests/windows/d3d12-model/declaration-segment-gate.json),
posted before any knob-on arm, reports the knob-off arm against the CPU
(`baseline-report.json`: top-1 agreement, largest difference, flipped
positions) without judging it, and judges a knob-on arm against the knob-off
arm as the floor: mean-KL ratio at most 2.0, a top-1 deficit of at most 0.01
and no lower top-1 agreement than the floor, plus the exact-reference product
check (NMSE 1e-7) on every weight product.

The knob is `d3d12-segment.txt` = `1` (LocalState, read once per process, log
line `d3d12: segment=`). It gathers the segment's kernels as they land, one PR
each. The Windows model job runs
two more arms of `capture.cpp` on this fixture: `windows-warp-segment` (the knob
on) and `windows-warp-segment-products` (the knob on, every weight `MUL_MAT`
and its operand captured on the first prompt through `tensor_capture_eval.h`,
the callback the CLI uses). Both WARP arms set their options explicitly, so no
knob file in the working directory can change them. The compare job judges
the first with `control-parity.py distribution` (schema v5: `--cpu-host` is the
knob-off arm) and the second with `check-matmul-reference.py`, at the
declaration's limit. A capture adds synchronisation points, so the capture
arm's logits and counters are not compared with anything.

The RMS_NORM path accepts contiguous F32 rows and the standalone multiply
accepts a broadcast F32 weight. With the segment flag enabled, the device
claims each supported op when all of the corresponding pipelines are
available. It can fuse an adjacent norm and multiply within one split if
the norm intermediate has only that consumer and is not an output. The
split keeps the parent graph's use counts. A visible intermediate or split
boundary keeps the two operations separate. CPU packing of GPU-produced
activations still waits for the producing submission. The model WARP arms
exercise the projection and bias segment, and the graph-ownership harness
explicitly enables RMS_NORM/MUL and exercises the fused and split schedules.

### Console fault probe (`d3d12fault.flag`)

The [WARP graph-ownership fixture](../tests/windows/d3d12-graph-ownership/README.md)
shows on a software adapter that a stalled submission keeps the buffers it
bound. The fault probe records the same sequence on the console, in the
installed package ([#714](https://github.com/gianlucamazza/xllama/issues/714)).
It is a headless diagnostic: it replaces the UI process, is absent from the
Store SKU, and adds no switch to the chat or LAN process. It needs no knob of its own. The backend's
opt-in knob files (`d3d12-bias-add.txt`, `d3d12-rope.txt`,
`d3d12-prefill-columns.txt`, `d3d12-gpu-quant.txt`, `d3d12-dispatch-timing.txt`,
`d3d12-segment.txt`, `d3d12-swiglu.txt`) still apply if present, as for
any process that registers the backend, so a receipt is
comparable with another only when none of them, or the same ones, were set.
The fixture stalls the opt-in bias ADD, and the probe stalls the operator that
ships, one `MUL_MAT` of a 256×256 Q4_0 weight in `D3D12_Weights` with one F32
column in `D3D12_Host`. That is the layout of the selftest's `MUL_MAT` cases,
with the selftest's weight generator and CPU reference.

The backend learns its opt-ins in one place. `init_gpu` starts from a
`D3d12BackendOptions` value: the one `read_d3d12_backend_options` builds from the
knob files in LocalState, or the one a caller that owns the run supplied with
`ggml_d3d12_set_options` before anything touched the backend (the
graph-ownership WARP harness does; the cache harness keeps the files).
`d3d12_backend_options_from` is the one list of the knob files and of how each
is parsed, and the host suite tests it.

The flag can name a weight size
([#882](https://github.com/gianlucamazza/xllama/issues/882)).
`d3d12fault.flag` is at most 64 bytes: the hardware declaration
(`xbox-series-s`, `xbox-series-x`, or empty), then optionally a second line
with a size in MiB, 1 to `kD3d12FaultWeightMibMax` (1024). Without a second
line the probe is the one above, byte for byte. With one, the weight is
`kD3d12FaultLargeK` (16384) columns and as many rows as reach the size
(`d3d12_fault_weight_shape`; 512 MiB is 58255 rows, 536878080 bytes), so the
stalled submission pins a model-sized `D3D12_Weights` buffer. A second line
that is not such a size, a third line or an oversized flag is the receipt's
`error`; no size is a default. The probe generates and uploads a large weight
8 MiB of floats at a time and keeps a host copy of only its first
`kD3d12FaultCheckedRows` (256) rows. The control compares those rows with the
CPU reference: the probe then holds no second copy of the weight in its own
working set, which is what it measures, and the reference costs one
256×16384 matrix on the console's CPU instead of the whole one. The small
weight has 256 rows, so its control still compares every row.

`run_d3d12_fault_probe` (`src/bridge/d3d12_fault_probe.cpp`) does this:

1. Records memory (`before_init`), then creates a device and a DIRECT queue
   and hands both to the backend with `ggml_d3d12_set_device`, before the
   backend exists. The flag is the only caller of that function in the
   package. It records memory again once the backend is registered
   (`after_init`) and once the weight is uploaded (`after_weights`).
2. Runs the graph once as a control and compares the output with the CPU
   backend's q8 `vec_dot`, as the selftest does, and records memory
   (`before_fault`).
3. Blocks its queue with `ID3D12CommandQueue::Wait` on a fence it owns and
   runs the graph again. The backend's wait gives up after
   `kSubmissionWaitLimit` and the call fails.
4. Records the backend snapshot and memory (`after_fault`), frees the graph's
   allocator with its buffer, both tensor buffers, the contexts and the
   backend handle, and records both again (`after_teardown`).
5. Signals its fence and polls `ggml_d3d12_register()`, which retires the
   outstanding submission of a disabled backend, until nothing is pinned, and
   records memory (`after_retirement`).
6. Calls `run_inference` on the chosen chat model (settings.json `model`, else `model.txt`) with GPU layers requested.
   The disabled backend offers none, so the load and the decode run on the CPU.
   It records memory once more (`after_cpu_request`).

Each memory record is `working_set_mb()`, the figure `admit_memory` charges a
load against, and the DXGI local usage and budget of `gpu_mem_info()`
(`IDXGIAdapter3::QueryVideoMemoryInfo`), read first so that the adapter it
keeps for the process is already inside `before_init`. `after_init` minus
`before_init` is what the backend state keeps resident for the whole process,
also once it is disabled: the device and DIRECT queue, the pipelines, and the
two 8 MiB mapped upload and readback rings. Its activation scratch (`xq`,
never shrunk) first exists after the control, inside `before_fault`.

The process logs one `[xllama] d3d12fault:` line per step and writes
`d3d12fault-result.json` with a `.done` marker. Receipt, schema 2 (schema 1,
the first run's, had no `weight`, no `control.rows_checked`, and four working
set values in `working_set_mb` instead of `memory`):

| Field                                    | Content                                                                                                                               |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `host`, `app_memory_limit_mb`            | The operator's hardware declaration and the process memory limit                                                                      |
| `weight`                                 | `mib_requested` (0: the small weight), and the weight built: `rows`, `k`, `bytes`                                                     |
| `control`                                | `ok` (it ran and its output was read), `rel_err`, max \|gpu − cpu\| / max \|cpu\| (`null` when not finite), and `rows_checked`        |
| `blocked`                                | `status` of the blocked call (`failed`, `success`, `alloc_failed`, `aborted`) and `elapsed_ms`                                        |
| `after_fault`, `after_teardown`, `final` | Snapshots: `disabled`, `pending`, `accepted`, `unresolved`, `target`, `completed`, `pinned`, `pinned_bytes`                           |
| `retire_ms`                              | From the signal until nothing was pinned, or until the poll gave up                                                                   |
| `device_removed_reason_hresult`          | `GetDeviceRemovedReason` when the poll ended                                                                                          |
| `memory`                                 | Per stage, `before_init` to `after_cpu_request`: `working_set_mb`, `gpu_local_available`, `gpu_local_usage_mb`, `gpu_local_budget_mb` |
| `cpu_request`                            | `model`, `success`, `tokens`, `gpu_layers_requested`, `gpu_layers` (layers actually placed on the backend), `error`                   |
| `error`                                  | The step that ended the probe early, empty when it ran through                                                                        |
| `pass`, `why`                            | The device's own verdict and the first condition that failed                                                                          |

The pass rule is `d3d12_fault_probe_passes`
([d3d12_fault_probe.h](../include/xllama/d3d12_fault_probe.h)):

- the probe reported no error; with a size, the weight is at least that size;
- the control ran with `rel_err` within `kD3d12SelftestRelTol` over the
  first `kD3d12FaultCheckedRows` rows, or every row of a smaller weight;
- the blocked call returned `failed` after at least `kSubmissionWaitLimit`
  and in less than `kD3d12FaultStallMaxMs`;
- right after it the backend was disabled and the submission was pending,
  accepted by the queue and unresolved, with exactly
  `kD3d12FaultPinnedBuffers` (2) buffers pinned holding at least the weight's
  bytes;
- the pinned count was the same after every GGML object was freed;
- after the signal nothing was pinned within `kD3d12FaultRetireLimitMs`, the
  submission was no longer pending, the backend was still disabled, and the
  device was not removed (a removed device also releases the buffers, which
  would not show a late completion);
- the fence was below the stalled marker after the fault and has reached
  exactly that marker at the end, so the release is that list's completion;
- the CPU request asked for GPU layers, succeeded, generated at least one
  token and placed no layer on the backend;
- with a size, every memory record has a DXGI local reading.

`scripts/bench-d3d12-fault.sh` drives a run and keeps the receipt and the
run's log slice; `--weight-mib N` writes the size on the flag's second line. `scripts/verify-d3d12-fault.py` reads the limits from the
headers, applies the rule to the recorded fields and requires the same verdict
and reason as the receipt's `pass` and `why`, so the two copies of the rule
cannot drift unnoticed. It requires the receipt's `weight.mib_requested` to be
the size the driver asked for, 0 without one. With the log it also requires the probe's
`pass=1` line and the load path's
`gguf gpu layers: d3d12 backend unavailable, using the CPU` line.

The pinned count is exact. The dispatch binds the weight's `D3D12_Weights`
buffer and the output's `D3D12_Host` buffer, and the backend records each
resource once. The activation is quantized on the CPU into the backend's own
scratch buffer, which belongs to the backend state and is never pinned, so
the activation's host buffer is not bound. Any other count means the retained
set is not what the dispatch bound.

The memory fields are recordings. The rule sets no bound on them: whether
the pinned weight is in the working set is what a large run measures, not a
condition of it. The verifier prints every record and the differences below.

**First console run (2026-11-30): `GATE=PASS`.** Series S, Game, package
`1.12.0.2983`. The blocked graph failed after 5000 ms with two buffers
pinned; they stayed pinned across GGML teardown and were released 1 ms after
the queue; the request that followed ran on the CPU. Receipt:
[bench/results/2026-11-30-d3d12-fault](../bench/results/2026-11-30-d3d12-fault/README.md).

#### Large-weight runs: preregistration (#882)

**This subsection is a preregistration.** It was written with the large-weight
mode and its host tests, before any console run with a size. A run is read by
the rule below; the rule is not adjusted to a result.

The question: after a submission times out, the backend keeps the buffers that
submission bound until the fence settles, and with the hub reload
([ADR 0007 amendment](adr/0007-session-spec.md#amendment-2026-11-30-a-disabled-backend-ends-reuse))
the next request loads the model again on the CPU next to them.
`admit_memory` (`src/bridge/session_llama.cpp`) charges that load against
`working_set_mb()`. Are the pinned `D3D12_Weights` bytes in that working set on
the Series S?

What is run, on the Series S under the Game designation, with the CI MSVC
package of the commit that adds this mode, no backend knob file present, and
a chat model chosen and provisioned. Each run is its own launch:

```bash
./scripts/bench-d3d12-fault.sh --hardware xbox-series-s --weight-mib 512 \
    --out bench/results/<date>-d3d12-fault-large/d3d12-fault-512mib.json
./scripts/bench-d3d12-fault.sh --hardware xbox-series-s --weight-mib 128 \
    --out bench/results/<date>-d3d12-fault-large/d3d12-fault-128mib.json
```

512 MiB is the order of a catalogue model's weights; 128 MiB checks that what
512 MiB shows scales with the size and is not a fixed cost. A run is read only
if its verifier prints `GATE=PASS`; a failed run is reported with its reason
and is not evidence for either outcome.

Let P be the receipt's `after_fault.pinned_bytes` in MiB, and, in working set
MB:

- the pin's charge on load, W = `after_weights` − `after_init`;
- the pin's release, R = `after_teardown` − `after_retirement` (GGML has freed
  every object at `after_teardown`, so only the pin holds the buffers until
  the release).

| Outcome                    | Both runs show                          | What #882 then does                                                                                                                                              |
| -------------------------- | --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **In the working set**     | W ≥ 0.9 P and R ≥ 0.9 P                 | The ADR 0007 amendment states it and cites the receipts. Admission already refuses a reload that would not fit; no code change.                                  |
| **Not in the working set** | W ≤ 0.1 P and R ≤ 0.1 P                 | Admission for a load made while a submission is outstanding charges the pinned bytes explicitly, in `memory_admission.h`, with a host test.                      |
| **Inconclusive**           | anything else, or the two runs disagree | Neither change is made. The receipts are recorded with what they show, and the next step is decided from them, in a new preregistration if it needs another run. |

The DXGI local usage is recorded at the same stages and read next to the
working set, but it does not decide the outcome: admission charges a CPU
reload against the working set. The backend's own footprint,
`after_init` − `before_init` in working set and in DXGI local usage, is
reported from both runs as recorded; it outlives a disable for the whole
process, so it adds to the pinned bytes during the reload whichever outcome
holds. In these runs the request after the fault starts after the release,
as in the first run; the receipts measure the pinned bytes, not a reload
overlapping them. Whichever outcome holds, `docs/gguf-gpu-decode.md` then
states what a request gets while the queue is still stalled.

**Result (2026-12-01, run once as written): in the working set.** On package
1.12.0.3201 under Game, both runs passed the gate. 512 MiB: P 512.2 MiB, W
+509 MB, R +512 MB. 128 MiB: P 128.1 MiB, W +125 MB, R +128 MB. The backend
state's footprint is +43 MB of working set and +17 MB of DXGI local usage.
Receipts:
[`bench/results/2026-12-01-d3d12-fault-large/`](../bench/results/2026-12-01-d3d12-fault-large/README.md).

**What a request gets while the queue is still stalled.** The backend is
disabled and the next request loads the model again on the CPU. Memory
admission charges that load against a working set that already holds the
pinned weights, so the request is served on the CPU when the model fits next
to them, and is refused with the usual admission message when it does not.
Once the fence settles, the pinned buffers leave the working set and the next
request is admitted against what remains.

### Console queue probe (`d3d12queues.flag`)

The selftest's capability capture created a temporary COMPUTE queue and a
temporary COPY queue on the backend's live device. On the Series S under the
Game designation the COPY `CreateCommandQueue` returned `0x8007000E`
(`E_OUTOFMEMORY`) and `GetDeviceRemovedReason` then returned `0x887A0006`
(`DXGI_ERROR_DEVICE_HUNG`); under App all three queues were created
([2026-11-29 queue receipts](../bench/results/2026-11-29-d3d12-queue-capabilities/README.md)).
The capture no longer creates queues
([#933](https://github.com/gianlucamazza/xllama/issues/933)). Those receipts do
not say why the platform refuses the queue; the queue probe is the experiment
that separates the explanations
([#941](https://github.com/gianlucamazza/xllama/issues/941)).

It is a headless diagnostic: it replaces the UI process, is absent from the
Store SKU, and adds no switch or knob to the chat or LAN process. It creates
its own device with `d3d12c::create_device`, the helper of the other probes,
registers no GGML backend and loads no model, so no queue exists on the device
but the ones a sequence creates. The queues receive no commands.

**This section is a preregistration.** The hypotheses, their predictions and
the decision rule below were written, and the classifier
`classify_d3d12_queue_receipts`
([d3d12_queue_probe.h](../include/xllama/d3d12_queue_probe.h)) was written with
its host tests, before any console run of the probe. The classifier is the
test: a run is read by its output, and the rule is not adjusted to a result.

One difference from the recorded failures is known in advance. There the
DIRECT queue was the backend's: it had run the selftest's kernels, and the
device held the backend's pipelines, heaps and buffers. The probe's device
holds nothing but the queues of its sequence. If `default-order` creates the
COPY queue here, the refusal depends on that state and not on the queues
alone; the classification is then `copy_available`, and the conclusion is
that this probe does not reproduce the failure, not that the platform always
grants the queue.

| Hypothesis                                                                          | Predicts                                                                                                                                              |
| ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| H1 type: no COPY engine is exposed in this partition                                | COPY fails whatever the order, even as the only queue                                                                                                 |
| H2 count: a third queue is refused whatever its type                                | a third DIRECT or a third COMPUTE fails too; COPY as the first or second queue succeeds                                                               |
| H3 order / lifetime: the failure follows the release of the temporary COMPUTE queue | COPY created with the COMPUTE queue still alive, or before it, succeeds; in the capture's order (DIRECT, COMPUTE created and released, COPY) it fails |
| H4 real memory: the create needs memory the partition does not have                 | none of the above patterns; correlates with the DXGI local budget and usage                                                                           |

Device removal is sticky for the process, and a second `D3D12CreateDevice` in
the same process returns the same device, so each sequence runs in its own
launch. The flag names the sequence. The table has one home,
`kD3d12QueueSequences` in the header; each step creates a queue of one type
and keeps it, or releases the queue an earlier step created:

| Sequence        | Steps                                       | What it varies                         |
| --------------- | ------------------------------------------- | -------------------------------------- |
| `copy-only`     | COPY                                        | COPY as the only queue                 |
| `copy-first`    | COPY, DIRECT, COMPUTE                       | COPY before the other two              |
| `default-order` | DIRECT, COMPUTE, release that COMPUTE, COPY | the capability capture's order         |
| `compute-held`  | DIRECT, COMPUTE, COPY                       | COPY as the third queue, COMPUTE alive |
| `third-direct`  | DIRECT, COMPUTE, DIRECT                     | a third queue that is not COPY         |
| `third-compute` | DIRECT, COMPUTE, COMPUTE                    | a third queue that is not COPY         |

`d3d12queues.flag` is two lines, at most 64 bytes: the hardware declaration
(`xbox-series-s`, `xbox-series-x`, or empty), as in `d3d12fault.flag`, then the
sequence name. A name the table does not hold, a missing second line, a third
line or an oversized flag is the receipt's `error`; no sequence is a default.

After each step the probe reads `GetDeviceRemovedReason` and the DXGI local
segment's budget and current usage (`QueryVideoMemoryInfo`, through the helper
the capability capture uses). A step after a refused create or a removed
device is still attempted and recorded: `CreateCommandQueue` on a removed
device returns an `HRESULT`, and that result is data. The process logs one
`[xllama] d3d12queues:` line per step and writes `d3d12queues-result.json`
with a `.done` marker. Receipt, schema 2; schema 1, the first run's, has no
`state` or `failed_call` and is still read:

| Field                 | Content                                                                                                                                                                                                                                                                                      |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `host`, `sequence`    | The operator's hardware declaration and the sequence name from the flag                                                                                                                                                                                                                      |
| `app_memory_limit_mb` | The process memory limit, which records the designation of that launch, App or Game ([uwp-constraints.md](uwp-constraints.md) §5)                                                                                                                                                            |
| `before`              | The device state before the first step: `device_removed_reason_hresult`, `memory_queried`, `local_budget_bytes`, `local_usage_bytes`                                                                                                                                                         |
| `steps`               | One object per step: `kind` (`create`, `release`, `state`), `queue_type` (`direct`, `compute`, `copy`; empty for a state step), `queue_step` (the step that creates the queue; its own index for a state step), `state`, `create_hresult`, `created`, `released`, `failed_call`, and `after` |
| `steps[].after`       | The device state right after the step, with the fields of `before`                                                                                                                                                                                                                           |
| `error`               | Why no step ran (unknown sequence, no device); empty otherwise, and `steps` is empty when it is set                                                                                                                                                                                          |

**Decision rule.** One observation per sequence: `Y` when the queue was
created, `N` when it was refused. For the four COPY sequences it is the COPY
create; for `third-direct` and `third-compute` it is the third create.

| COPY created in `copy-only`, `copy-first`, `default-order`, `compute-held` | Third queue created in `third-direct`, `third-compute` | Classification       |
| -------------------------------------------------------------------------- | ------------------------------------------------------ | -------------------- |
| N N N N                                                                    | Y Y                                                    | `H1_type`            |
| Y Y N N                                                                    | N N                                                    | `H2_count`           |
| Y Y N Y                                                                    | Y Y                                                    | `H3_order`           |
| Y Y Y Y                                                                    | any                                                    | `copy_available`     |
| N N N N                                                                    | anything but Y Y                                       | `inconclusive`       |
| Y Y N N                                                                    | anything but N N                                       | `inconclusive`       |
| Y Y N Y                                                                    | anything but Y Y                                       | `inconclusive`       |
| any other mix of Y and N                                                   | any                                                    | `H4_memory_or_other` |

Every hypothesis has to explain the failure that was observed, so H1, H2 and
H3 each predict `N` for `default-order`; H2 reads the released COMPUTE queue
as still counted there. The three `inconclusive` rows are a COPY pattern one
hypothesis predicts with third-queue results it does not, and the reason names
the sequences that conflict. H4 has no rule of its own: it is a COPY pattern
that neither H2 nor H3 predicts. Whether it follows the recorded budget and
usage is read from the receipts by a person; the classifier does not decide it.

The result is also `inconclusive`, before the table is read, when a sequence
is missing, when the receipts declare different hosts or memory limits (the
designation changed between launches), and when a receipt has an error, its
device was already removed before the first step, its steps are not the
sequence's, or a create other than the observed one was refused, which no
hypothesis predicts.

`scripts/bench-d3d12-queues.sh` runs the six sequences and keeps each receipt
with that launch's log lines. `scripts/verify-d3d12-queues.py` reads the
sequence table from the header, checks every receipt against it, recomputes
the classification, writes it as `d3d12-queues-classification.json`, and on a
later replay refuses a directory whose recorded classification differs. The
rule exists twice, in C++ and in the verifier; `tests/test_d3d12_queues.py`
runs the verifier over the truth-table cases of
`tests/test_d3d12_queue_probe.cpp`, so the two cannot drift unnoticed.

**First console run (2026-11-30, Series S, Game): `copy_available`.** Every
queue of all six sequences was created, the COPY queue included, with the
device intact
([receipts](../bench/results/2026-11-30-d3d12-queue-probe/README.md)). This is
the outcome named above as "does not reproduce the failure": on an empty
device the console grants the queue in every order, so queue type, queue count
and the released COMPUTE queue do not explain the recorded refusals by
themselves. Those happened on the backend's device after the selftest's work,
with 18 MiB of a 3801 MiB budget in use. The next experiment, tracked in
[#941](https://github.com/gianlucamazza/xllama/issues/941), creates the COPY
queue on a probe-owned device that first holds backend-like state.

#### Second experiment: backend-like state before the COPY create

**This subsection is a preregistration**, written with the classifier
`classify_d3d12_queue_state_receipts`
([d3d12_queue_probe.h](../include/xllama/d3d12_queue_probe.h)) and its host
tests before any console run of these sequences. No result is recorded yet.

The question: which state of the backend's device makes the console refuse the
COPY queue. The probe still owns its device and its process, registers no GGML
backend and loads no model. Each launch builds one kind of state on the probe's
device, keeps it alive, then creates one COPY queue, the observation. The six
sequences are the state campaign, `kD3d12QueueStateSequences` in the header,
selected by the flag's second line like the first six:

| Sequence           | State built before the COPY create                                                                                                                                                        | If the create then fails                              |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| `state-executed`   | A DIRECT queue with its fence, allocator and list (`d3d12c::ProbeCommands`, the backend's `CommandContext`) that executed one list, a UAV barrier, and was waited on through `Submission` | executed work on a queue is what matters              |
| `state-timestamps` | The backend's two timestamp query heaps and readback resolve buffers: 2 queries and 256 bytes (init), 256 queries and 2048 bytes (dispatch timing at its smallest)                        | query resources matter                                |
| `state-pipeline`   | The backend's root signature without ROPE (`d3d12c::create_backend_root_sig`, the backend's own) and its first pipeline, the q4_0 64-thread MMV kernel                                    | pipeline state matters                                |
| `state-commands`   | A DIRECT allocator and list as the backend holds them while it records: created, closed, then both reset and left open                                                                    | command objects matter                                |
| `state-buffers`    | A committed DEFAULT buffer of 9437184 bytes (q4_0 8192 × 2048, the selftest's first weight tensor) and the 8 MiB UPLOAD staging ring, mapped                                              | allocated resources matter, even far below the budget |
| `state-all`        | All five, in that order                                                                                                                                                                   | the combination is needed                             |

Each state is a `state` step in the receipt: `created` is true when every
object of it was built; otherwise `failed_call` names the first call that
failed and `create_hresult` holds its `HRESULT`, or `E_FAIL` when the failure
has none (a fence that did not complete). The device's removal reason and
local memory are read after every step, as for the queue steps.

The run: `./scripts/bench-d3d12-queues.sh --campaign state --hardware
xbox-series-s --out <record>`, one launch per sequence, on the Series S under
the Game designation, the designation the refusals were recorded under. Every
receipt records `app_memory_limit_mb`, so a launch under App is visible and
makes the set `inconclusive`. Under App, if the designation can be switched,
the same campaign runs into a second directory.

**Decision rule.** One observation per sequence: `Y` when the COPY queue was
created, `N` when it was refused.

| Each state alone (`state-executed` … `state-buffers`) | `state-all` | Classification        | Reading                                                                                  |
| ----------------------------------------------------- | ----------- | --------------------- | ---------------------------------------------------------------------------------------- |
| exactly one `N`                                       | `N`         | `cause:<state>`       | that state alone is enough: it names the cause                                           |
| two or more `N`                                       | `N`         | `any_state`           | each of the named states is enough; the reason lists them in the table's order           |
| all `Y`                                               | `N`         | `combination`         | no state alone, all of them together                                                     |
| all `Y`                                               | `Y`         | `not_in_listed_state` | the refusal needs something this list does not hold; next, bisect the backend's own init |
| at least one `N`                                      | `Y`         | `inconclusive`        | a state enough alone but not together with the others, which no prediction covers        |

For `any_state`, the classifier does not rank the states by size; which of the
named states is the smallest is read by a person, and the next experiment
starts from it. The result is also `inconclusive`, before the table is read,
for the same reasons as the queue campaign (a missing or duplicate sequence,
different hosts or memory limits, a probe error, a device removed before the
first step, steps that are not the sequence's), and for two of its own: a
state that was not built, and a device that reports a removal after any state
step, before the COPY create. In both the COPY create did not follow the
listed state on a live device.

`scripts/verify-d3d12-queues.py --campaign state` applies the same rule and
`tests/test_d3d12_queues.py` holds it to the doctest's truth table, as for the
first campaign. The first campaign's receipts are read as before: the
recorded run still classifies as `copy_available`.

**Result (2026-12-01, run once as written): `not_in_listed_state`.** On
package 1.12.0.3201 under Game, the COPY queue was created after each of the
five states alone and after all of them together. The refusal on the
backend's own device needs something this list does not hold; the next step
is bisecting the backend's own init. Receipts:
[`bench/results/2026-12-01-d3d12-queue-state/`](../bench/results/2026-12-01-d3d12-queue-state/README.md).

#### Third experiment: the backend's own init, one stage per launch

**This subsection is a preregistration**, written with the classifier
`classify_d3d12_queue_init_receipts`
([d3d12_queue_probe.h](../include/xllama/d3d12_queue_probe.h)) and its host
tests before any console run of these sequences. No result is recorded yet.

The question: after which step of its own init does the d3d12 backend's
device refuse the COPY queue. The two campaigns above created the queue on a
probe-owned device, empty and then holding backend-like state, and neither
reproduced the refusal. This campaign uses the backend itself. Each launch
runs the backend's real init on the backend's own device (the one `init_gpu`
acquires with `d3d12c::create_device`), stops after one stage, then creates
one COPY queue on that device, the observation. It is the one campaign of the
probe that touches the GGML backend; it still loads no model.

The stages are the backend's init in the order it runs, `kD3d12InitStages` in
the header. Each stage includes every stage before it. The first eight end in
`init_gpu` (`src/bridge/ggml_d3d12_init.cpp`), which marks the end of each with
`stop_after`; the last three are the calls the headless selftest makes once
`init_gpu` has run:

| Sequence               | The backend has, before the COPY create                                                                                    |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `init-device`          | its device, LUID, shader-model and `ARCHITECTURE1` queries, the cache-coherent UMA and `cs_6_4` checks                     |
| `init-queue`           | and its DIRECT queue with the fence                                                                                        |
| `init-list`            | and its DIRECT allocator and list, created and closed                                                                      |
| `init-root`            | and its root signature                                                                                                     |
| `init-pipelines_mmv`   | and the twelve MMV pipelines (six weight types, 64 and 128 threads)                                                        |
| `init-pipelines_other` | and the Q6_K `GET_ROWS` pipeline (the knob pipelines are not created: the run has no knob file)                            |
| `init-timestamps`      | and the 2-query timestamp heap with its 256-byte readback buffer                                                           |
| `init-staging`         | and the 8 MiB UPLOAD staging and READBACK rings, mapped: `init_gpu` is complete                                            |
| `init-backend`         | and `ggml_d3d12_register` with one backend handle, freed as the selftest frees its own                                     |
| `init-first_dispatch`  | and the selftest's first matmul case, q4_0 8192 × 2048 with one column: warm-up, five timed runs, readback                 |
| `init-selftest`        | and the whole selftest, `run_d3d12_selftest`, in place of the first case alone: the work done before the recorded refusals |

The stop exists only for this probe. `ggml_d3d12_init_through`
([ggml_d3d12_internal.h](../src/bridge/ggml_d3d12_internal.h)) lowers the
number of `init_gpu` stages to run before the backend's first use; by default
it is all of them, so the product path runs the init it ran before, and a
stopped init leaves the backend unavailable for that process.
`tests/test_d3d12_queues.py` checks that `init_gpu` marks each stage once, in
the header's order, and that only `ggml_d3d12_init_through` lowers the limit.

The record behind the question is mixed. The recorded refusals came after the
whole selftest (`init-selftest` reproduces that state). Before #841 the capture
ran after the init and before any selftest case, and the COPY create was
refused then too
([#829](https://github.com/gianlucamazza/xllama/issues/829)), but that capture
created and released a COMPUTE queue first, which this campaign does not.

Each receipt's init step is an `init` step in schema 3: `state` names the stage
it asked for, `stage_reached` the last stage that completed, `created` is true
when the two are the same; otherwise `failed_call` holds the error that stopped
the init and `create_hresult` its `HRESULT`, or `E_FAIL` when it has none (a
selftest case that did not run). An init sequence has no device before its
init step, so `before` is empty. The device's removal reason and local memory
are read after the init step and after the COPY create.

The run: `./scripts/bench-d3d12-queues.sh --campaign init --hardware
xbox-series-s --out <record>`, one launch per stage, on the Series S under the
Game designation, the designation the refusals were recorded under, with no
d3d12 knob file in LocalState, as in the recorded refusals. The init logs each
knob it reads, and the verifier refuses a launch whose log shows one set. Under
App, if the designation can be switched, the same campaign runs into a second
directory.

**Decision rule.** One observation per sequence, in stage order: `Y` when the
COPY queue was created, `N` when it was refused.

| Pattern over the eleven stages          | Classification                | Reading                                                                    | Next step                                                                                                                                                    |
| --------------------------------------- | ----------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Y` up to a stage, `N` from it on       | `first_refusal_after:<stage>` | what that stage adds to the backend's device is enough for the refusal     | bisect inside that stage, its objects one at a time in init order; then build the same objects on a probe-owned device to tell whether the device matters    |
| `N` from the first stage on             | `first_refusal_after:device`  | the backend's device refuses COPY before it holds any object               | compare how the backend and the first experiment acquire and query the device; repeat `copy-only` after the backend's queries                                |
| `Y` everywhere                          | `never_refused`               | neither the init nor the selftest is enough                                | the capture's own order after the selftest: COMPUTE created and released, then COPY, on the backend's device, the one difference left from the recorded runs |
| an `N` followed by a `Y` at later stage | `non_monotonic`               | a refusal that a later stage does not keep, which no single cause explains | run the campaign once more to see whether the refusal reproduces at all, before any further bisection                                                        |
| a set that cannot be read               | `inconclusive`                | see below                                                                  | fix what the reason names and run the campaign again                                                                                                         |

The result is also `inconclusive`, before the table is read, for the same
reasons as the other campaigns (a missing or duplicate sequence, different
hosts or memory limits, a probe error, a device removed before the first step,
steps that are not the sequence's), and for two of its own: an init that did
not reach its stage, and a device that reports a removal after the init step,
before the COPY create. In both the COPY create did not follow that stage on a
live device.

`scripts/verify-d3d12-queues.py --campaign init` applies the same rule and
`tests/test_d3d12_queues.py` holds it to the doctest's truth table, as for the
other campaigns. The recorded runs of the first two campaigns are read as
before: `copy_available` (schema 1) and `not_in_listed_state` (schema 2).

**Result (2026-12-01, run once as written): `never_refused`.** On package
1.12.0.3207 (#989) under Game, every stage was reached with HRESULT 0 and the
COPY queue was created after each, on the backend's own device, with no
device removed. The `selftest` stage was reached with HRESULT 0; the
selftest's per-case gate is not recorded in this receipt. Next, as
preregistered: the capture's own order after the selftest, a COMPUTE queue
created and released before the COPY one. Receipts:
[`bench/results/2026-12-01-d3d12-queue-init/`](../bench/results/2026-12-01-d3d12-queue-init/README.md).

#### Fourth experiment: the capture's own order on the backend's device

**This subsection is a preregistration**, written with the classifier
`classify_d3d12_queue_capture_receipts`
([d3d12_queue_probe.h](../include/xllama/d3d12_queue_probe.h)) and its host
tests before any console run of these sequences. No result is recorded yet.
It is the last experiment planned for
[#941](https://github.com/gianlucamazza/xllama/issues/941).

The question: does the old capability capture's own order of queue creations
make the backend's device refuse the COPY queue. The third campaign ran the
backend's init and the whole selftest on the backend's device and created the
COPY queue alone after each stage. The one difference left from the recorded
refusals is what the capture did on that device before its COPY create: it
created a COMPUTE queue and released it. The first experiment ran that order
(`default-order`) on an empty probe-owned device, where the COPY queue was
created. This campaign runs it on the backend's device.

Each launch runs the backend's own init through a stage, with the third
campaign's `@<stage>` step and the same entry point, then the capture's queue
steps on that device, then one COPY create, the observation. The init step is
step 0 of the receipt, so a release names the queue it frees by that count.
The three sequences are the capture campaign, `kD3d12QueueCaptureSequences`
in the header:

| Sequence                  | Steps, by receipt index                                                  | What it reproduces                                                                                                                       |
| ------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `capture-backend`         | 0 init through `backend`, 1 COMPUTE, 2 release step 1, 3 COPY            | the capture as it ran before #841: after the init, before any selftest case ([#829](https://github.com/gianlucamazza/xllama/issues/829)) |
| `capture-selftest`        | 0 init through `selftest`, 1 COMPUTE, 2 release step 1, 3 COPY           | the capture as it ran in the recorded refusals: after the whole selftest                                                                 |
| `capture-selftest-direct` | 0 init through `selftest`, 1 DIRECT, 2 COMPUTE, 3 release step 2, 4 COPY | the first experiment's `default-order` after the selftest: a probe DIRECT queue beside the backend's own, then the same order            |

Receipts stay schema 3: the init step records `stage_reached` as in the third
campaign, and the queue steps are the first campaign's `create` and `release`
steps. The device's removal reason and local memory are read after every
step.

The run: `./scripts/bench-d3d12-queues.sh --campaign capture --hardware
xbox-series-s --out <record>`, one launch per sequence, on the Series S under
the Game designation, the designation the refusals were recorded under, with
no d3d12 knob file in LocalState. As for the third campaign, the verifier
refuses a launch whose log shows a knob set. Under App, if the designation can
be switched, the same campaign runs into a second directory.

**Decision rule.** One observation per sequence: `Y` when the COPY queue was
created, `N` when it was refused.

| `capture-backend`, `capture-selftest`, `capture-selftest-direct` | Classification           | Reading                                                                                                                    | Next step                                                                                                                                                                                                                                                          |
| ---------------------------------------------------------------- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Y Y Y`                                                          | `not_reproducible`       | the capture's order is granted on the backend's device too; with the first three campaigns, every known difference was run | [#941](https://github.com/gianlucamazza/xllama/issues/941) records the refusal as not reproducible on the current build and firmware; the [uwp-constraints.md](uwp-constraints.md) §15a queue cells cite all four campaigns; the issue can close as not determined |
| at least one `N`                                                 | `reproduced:<sequences>` | the refusing sequences, listed in the table's order, name the trigger                                                      | see below; §15a then cites the trigger                                                                                                                                                                                                                             |
| a set that cannot be read                                        | `inconclusive`           | see below                                                                                                                  | fix what the reason names and run the campaign again                                                                                                                                                                                                               |

For `reproduced`, the refusing sequences say what the trigger needs, and the
next step follows from them:

- `capture-backend` among them: the order on the initialised device is
  enough, without any selftest work. Next, the same order after each earlier
  init stage, to find the first stage that admits the refusal.
- `capture-selftest` among them and `capture-backend` not: the selftest's
  work is part of the trigger. Next, the same order after
  `first_dispatch`, to tell the first case from the whole selftest.
- Only `capture-selftest-direct`: the probe's second DIRECT queue is part of
  the trigger. Next, a DIRECT and a COPY create after the selftest without the
  COMPUTE steps.

The result is also `inconclusive`, before the table is read, for the same
reasons as the other campaigns (a missing or duplicate sequence, different
hosts or memory limits, a probe error, a device removed before the first step,
steps that are not the sequence's), and for its own: an init that did not
reach its stage, a COMPUTE or DIRECT create that was refused, a release that
found no queue, and a device that reports a removal after any step before the
COPY create. In each the COPY create did not follow the capture's order on a
live device.

`scripts/verify-d3d12-queues.py --campaign capture` applies the same rule and
`tests/test_d3d12_queues.py` holds it to the doctest's truth table, as for the
other campaigns. The recorded runs of the first two campaigns are still read
as before.

**Result (2026-12-01, run once as written): `inconclusive`.** On package
1.12.0.3213 (#993) under Game, `capture-backend` and `capture-selftest`
created the COPY queue with the device intact. In `capture-selftest-direct`
`GetDeviceRemovedReason` returned `0x887A0006` (`DXGI_ERROR_DEVICE_HUNG`)
right after step 3, the COMPUTE release, and the COPY create then returned
`0x887A0005`; the rule does not read a COPY create on a removed device. A first
attempt was aborted when a Device Portal request timed out before its second
launch and is not counted, but its one receipt is kept: there
`capture-backend`, with no extra DIRECT queue and no selftest case, also
reported `0x887A0006` right after its COMPUTE release. So in four launches of
this package the device hung twice, each time right after a COMPUTE queue was
released on the backend's device, and the same sequence hung once and not
once. None of the first three campaigns removed the device; the original Game
capability receipt ended in `0x887A0006` too. Each sequence ran once per
attempt, so this names no trigger and says nothing yet about repeatability.
Receipts:
[`bench/results/2026-12-01-d3d12-queue-capture/`](../bench/results/2026-12-01-d3d12-queue-capture/README.md).

#### Fifth experiment: which queue steps hang the device, repeated

**This subsection is a preregistration**, written with the classifier
`classify_d3d12_queue_isolate_receipts`
([d3d12_queue_probe.h](../include/xllama/d3d12_queue_probe.h)) and its host
tests before any console run of these sequences. No result is recorded yet.

The question: which queue steps on the backend's device, after the selftest,
make it hang. The fourth run's device hung twice in four launches, each time
right after a COMPUTE queue was released, once with an extra DIRECT queue
(`capture-selftest-direct`) and once without one or any selftest case
(`capture-backend`, aborted attempt); the same `capture-backend` sequence ran
once more without a hang. The hang is intermittent, so every sequence runs
several times and the observation is whether a sequence ever hangs.

Every sequence runs the backend's init through `selftest` (step 0), then its
queue steps, then one COPY create. The six sequences are the isolate campaign,
`kD3d12QueueIsolateSequences` in the header, in three groups:

| Group               | Sequence                         | Steps, by receipt index                                                           |
| ------------------- | -------------------------------- | --------------------------------------------------------------------------------- |
| R: COMPUTE released | `isolate-compute-release`        | 0 init, 1 COMPUTE, 2 release step 1, 3 COPY (`capture-selftest`)                  |
| H: COMPUTE kept     | `isolate-compute-held`           | 0 init, 1 COMPUTE, 2 COPY                                                         |
| R: COMPUTE released | `isolate-direct-compute-release` | 0 init, 1 DIRECT, 2 COMPUTE, 3 release step 2, 4 COPY (`capture-selftest-direct`) |
| H: COMPUTE kept     | `isolate-direct-compute-held`    | 0 init, 1 DIRECT, 2 COMPUTE, 3 COPY                                               |
| D: DIRECT only      | `isolate-direct`                 | 0 init, 1 DIRECT, 2 COPY                                                          |
| D: DIRECT only      | `isolate-direct-release`         | 0 init, 1 DIRECT, 2 release step 1, 3 COPY                                        |

The run: `./scripts/bench-d3d12-queues.sh --campaign isolate --hardware
xbox-series-s --out <record>`, on the Series S under the Game designation, with
no d3d12 knob file in LocalState. Each sequence runs `R` = 3 times
(`--repeat`, default `kD3d12QueueIsolateRepeats`), one launch each: 18
launches, round-robin (all six, then all six again), so that drift and the
after-effects of a hang spread across the sequences instead of falling on one.
Launch `k` of a sequence is `d3d12-queues-<sequence>-r<k>.json` with its log.
In the fourth run a launch that ran the selftest took about one minute of wall
time from flag upload to fetched receipt, so the campaign takes about 20
minutes. The verifier requires exactly `R` complete receipts per sequence and
refuses a launch whose log shows a knob set.

Each launch records whether the device was removed (`GetDeviceRemovedReason`
not `S_OK` after any step, the COPY create included), the first step after
which the removal appears, its `HRESULT`, and the COPY create's `HRESULT`. Per
sequence the reason prints `hangs/R` and the step, action and `HRESULT` of
each removal.

**What the product does.** The shipping d3d12 backend never creates or
releases a COMPUTE queue. Its one queue is the DIRECT queue of
`d3d12c::CommandContext::init_queue`
([d3d12_compute.cpp](../src/bridge/d3d12_compute.cpp), `desc.Type =
D3D12_COMMAND_LIST_TYPE_DIRECT`), kept for the backend's lifetime and dropped
only with its device (`g.queue.Reset()` in `ggml_d3d12_init.cpp` before a new
device is created). In `src/` and `uwp/` the only `D3D12_COMMAND_LIST_TYPE_COMPUTE`
and `D3D12_COMMAND_LIST_TYPE_COPY` are in the queue probe
(`d3d12_queue_probe.cpp`), and the capability capture creates no queue since
#933. Queues that ONNX Runtime and DirectML create inside their own DLLs are
outside this search. So a `compute_release` result characterizes the platform
([uwp-constraints.md](uwp-constraints.md) §15a), not a defect of the shipping
backend.

**Decision rule.** One observation per sequence: `Y` when any of its `R`
launches removed the device, `N` when none did. Every one of the 64 patterns
has exactly one row:

| R       | H       | D       | Patterns | Classification                                                                    | Reading                                                                                           | Next step                                                                                                                                                                                                                                                          |
| ------- | ------- | ------- | -------: | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| all `N` | all `N` | all `N` |        1 | `no_hang`                                                                         | the hang did not reappear in 18 launches                                                          | §15a records the fourth run's rate, 2 hangs in 4 launches (95 % interval 7–93 %), and that 0 in 18 bounds the rate below 15 % (95 %) on this build and firmware; [#941](https://github.com/gianlucamazza/xllama/issues/941) closes as not reproducible beyond that |
| any `Y` | all `N` | all `N` |        3 | `compute_release`, when every removal first appeared right after the release step | releasing a COMPUTE queue on the backend's device can hang it; keeping one, or a DIRECT, does not | §15a records that a COMPUTE release on the backend's device can hang it under Game, with these receipts; #941 closes as determined. The product needs no change: it never releases a COMPUTE queue                                                                 |
| any `Y` | all `N` | all `N` | (same 3) | `unclassified`, when a removal first appeared at another step                     | a release sequence hung, but not right after its release                                          | read the named steps; next, the same release sequences again with the device state read after every call, not only after every step                                                                                                                                |
| any     | any `Y` | all `N` |       12 | `compute_queue`                                                                   | a COMPUTE queue that is kept is enough; the release is not needed                                 | next probe: a COMPUTE queue created on the backend's device before the selftest (`@backend`) and kept, repeated, to tell the queue from the selftest's work                                                                                                        |
| any     | any     | any `Y` |       45 | `any_queue`, when R or H also has a `Y`                                           | a DIRECT-only sequence hangs too: the hang does not need a COMPUTE queue                          | next probe: the init through `selftest` with no queue step and the COPY create alone, repeated (`init-selftest` R times), to tell any extra queue from the selftest's own aftermath                                                                                |
| all `N` | all `N` | any `Y` |        3 | `unclassified`                                                                    | only DIRECT-only sequences hung, and none with a COMPUTE queue, which no reading predicts         | run the campaign again before any probe is built on it; the reason names the pattern                                                                                                                                                                               |

The reason of an `unclassified` result starts with `hang pattern <pattern>`.
A COPY create refused on a device that is still there is not a hang: the
reason lists it with its `HRESULT` (an `E_OUTOFMEMORY` there would be the
original refusal, and is read by a person beside the classification).

The limits are known in advance. With `R` = 3, a sequence whose true hang rate
per launch were the fourth run's 50 % would show no hang with probability 1/8;
a group of two sequences, 6 launches, with 1/64. A group's `N` is therefore
much stronger evidence than one sequence's, and the table reads groups. The
rule does not compare rates between sequences.

The result is also `inconclusive`, before the table is read: a receipt for a
name this table does not hold, a sequence without exactly `R` receipts,
receipts that declare different hosts or memory limits, a probe error, a
device removed before the first step, steps that are not the sequence's, an
init that did not reach its stage, a device removed by the init itself, and,
before the first removal, a DIRECT or COMPUTE create that was refused or a
release that found no queue. In each the queue steps did not run as listed on
a live device.

`scripts/verify-d3d12-queues.py --campaign isolate [--repeat R]` applies the
same rule and `tests/test_d3d12_queues.py` holds it to the doctest's truth
table, as for the other campaigns. The recorded runs of the earlier campaigns
keep their verdicts.

**Result (2026-12-01, run once as written): `compute_release`.** On package
1.12.0.3219 (#994) under Game, 18 launches, no launch timeout. Sequences
that release a COMPUTE queue removed the device in 4 of 6 launches
(`isolate-compute-release` 1/3, `isolate-direct-compute-release` 3/3), each
time right after the release, with `0x887A0006`. COMPUTE kept: 0 of 6. DIRECT
only, created or released: 0 of 6. One console, one firmware, Game only. The
device hang follows a COMPUTE release on the backend's device after the
selftest; the mechanism is not known. The shipping backend never releases a
COMPUTE queue, so this is recorded in
[`uwp-constraints.md` §15a](uwp-constraints.md#15a--xbox-series-s) and #941
closes as determined. Receipts:
[`bench/results/2026-12-01-d3d12-queue-isolate/`](../bench/results/2026-12-01-d3d12-queue-isolate/README.md).

### D2a result (2026-10-01/02, three console runs)

`scripts/bench-d3d12-selftest.sh`, GPU timestamps, rel_err against ggml's
dequantizers (all runs: 12/12 correct, rel_err ≤ 1.7e-7):

| Decode shape (n × k) | Run 1, 64 threads | Run 2, 128 threads | Run 3, width by K |
| -------------------- | ----------------: | -----------------: | ----------------: |
| q4_0 8192 × 2048     |             127.0 |              118.2 |         **116.9** |
| q4_0 2048 × 8192     |          **90.6** |              104.7 |         **104.0** |
| q4_k 11008 × 2048    |             144.9 |              132.5 |         **143.6** |
| q4_k 2048 × 11008    |             127.4 |              130.3 |         **129.6** |
| q6_k 2048 × 11008    |          **94.3** |              100.7 |         **102.3** |
| q6_k 65536 × 1024    |             110.7 |           **64.1** |         **114.4** |
| D2a                  |              FAIL |               FAIL |          **PASS** |

GB/s packed, CI packages `1.6.0.1123` / `1124` / `1125`; CSVs
`bench/results/d2a-d3d12-selftest{,-t128,-adaptive}.csv`. Run 1 starved
long-K matmuls (512 groups for N = 2048); run 2 starved short K (4 chunks for
8 slots); run 3 picks the width per K and passes every decode case. The
q4_0 8192 × 2048 row sits ~10 GB/s below run 1 at the same width — run-to-run
spread on a 9.4 MB matmul (identical blob), not a code difference. Prefill
columns run at ~3–5.5 µs per column at 1024 × 1024; the prefill gate is D2b's.

### D2 — product gate (written before D1, measured in D2b)

`qwen25-coder-3b` first, `lfm25-1.2b-instruct` second, both with
`n_gpu_layers` = all against the same package's CPU t6 run:

- decode ≥ **1.4×** CPU (median of 3 recorded runs, prefill and decode reported
  separately);
- prefill at P=1000 ≥ **0.9×** CPU;
- H9 score ≥ the CPU run on the same model;
- peak RAM ≤ CPU run; GPU memory ≤ budget;
- `validate-console.sh all` PASS with the backend enabled (includes `routing`,
  i.e. ORT DirectML after our device).

### D2b — integration (opt-in, default off)

- `src/bridge/llama_gpu.h` is the one place a GPU-layer request becomes llama
  params:
  - `devices` = `{D3D12}`, `n_gpu_layers`, `no_host`;
  - `offload_kqv = false`;
  - persistent CPU threadpools (`llama_attach_threadpool`): without them,
    ggml-cpu builds a pool per split.
  - Both paths use it: `run_inference_llama` (CLI, headless bench) and
    `LlamaSession` (GUI, LAN API).
- The device reports `D3D12_Host` as its host buft. llama.cpp then puts the
  CPU backend's compute buffer there, `supports_buft` accepts it, and splits
  share activations in place: one 305 MiB compute buffer instead of 322 + 81
  on Coder-3B, and no input copies.
- `SessionHub` reloads when the GPU-layer request changes (weights move between
  buffer types).
- **How to enable (experimental):**
  - `LocalState\gguf_gpu_layers.txt` with a layer count (`99` = all) for GUI and
    API sessions;
  - `bench_gpu_layers.txt` via `scripts/bench-xbox-ort.sh --gpu-layers N`
    (host tag `-gN`, CSV `backend` = `d3d12`);
  - `xllama-cli --gpu-layers N` (no D3D12 on Linux → CPU).
  - `--ignore-eog` (`bench_ignore_eog.txt`, tag `-noeog`) decodes exactly
    `n_predict` tokens so both arms time the same length.

### D2 result (2026-10-02, CI `1.6.0.1138`)

`bench/results/2026-10-02-d2-gguf-gpu-hostbuft.csv`: median of runs 2–4,
standard-512 prompt and 256 tokens for decode, long-1k (P ≈ 950–1000) for
prefill, CPU t6 against `--gpu-layers 99` on the same package.

| Criterion                 | Coder-3B (Q4_K_M)            | LFM2.5-1.2B (QAD Q4_0)         | LFM2.5-350M (informative) |
| ------------------------- | ---------------------------- | ------------------------------ | ------------------------- |
| decode ≥ 1.4×             | **PASS** 14.4 → 22.8 (1.59×) | **PASS** 39.6 → 62.5 (1.58×)   | 99.9 → 95.3 (0.95×)       |
| prefill P=1000 ≥ 0.9×     | **PASS** 45.6 → 60.1 (1.32×) | **PASS** 108.7 → 189.3 (1.74×) | 368 → 546 (1.48×)         |
| peak RAM ≤ CPU            | **FAIL** 2044 → 2583 MiB     | **FAIL** 783 → 1048 MiB        | 311 → 514 MiB             |
| GPU memory ≤ budget (§7)  | PASS 1851                    | PASS 678                       | 224                       |
| H9 ≥ CPU                  | **FAIL** 6/8 → 5/8           | **PASS** 6/8 → 6/8             | —                         |
| `validate-console.sh all` | PASS (knob = 99)             | PASS (knob = 99)               | —                         |

**D2 = FAIL** — peak RAM on both gate models, H9 on Coder-3B; every speed
criterion passes.

- **H9** (`bench/results/2026-10-02-d2-h9-{cpu,gpu}.jsonl`, LAN API, XAML
  process, temperature 0, two identical runs per arm): on Coder-3B,
  `constrained_summary` becomes one sentence instead of the three-item list.
  The d3d12 matmuls take f32 activations where ggml-cpu quantizes them to q8,
  and greedy text diverges (#312).
- **UI process:** the same H9 requests end to end (load and prefill
  included) run 7.34 → 11.17 tok/s on Coder-3B (1.52×) and 14.13 → 21.93 on
  LFM2.5-1.2B (1.55×).
- **Peak RAM:** on UMA the DEFAULT-heap weights count in the working set like
  CPU weights, so the excess is what the GPU path adds. Coder-3B load log:
  - 244 MiB: llama.cpp duplicates the tied `token_embd` into `D3D12_Weights`
    as the lm_head; it also stays on the CPU for `GET_ROWS`;
  - ~300 MB: the D3D12 runtime and the larger compute reservation.
- **Tied lm_head on the CPU** (`-ocpu` rows in
  `2026-10-02-d2-gguf-gpu-final.csv`, CI `1.6.0.1137`): Coder-3B peak 2620 →
  2110 MiB, still above the CPU's 2044, and LFM2.5-1.2B decode 1.37×, below the
  gate. Removed rather than kept as a per-model switch.

Follow-ups: peak RAM #309, CPU-side split cost #310, numerics #312,
multi-column prefill #313.

### D2-r2 — fixing the two failures (predeclared 2026-10-02, before any run)

The gate below is the D2 gate unchanged, re-measured after two fixes.

**Fix A, numerics (#312).** Activations are quantized on the CPU with ggml's
own `from_float` into the weight's `vec_dot_type`, exactly as the CPU
backend feeds its `vec_dot`: q8_0 for Q4_0, q8_K for Q4_K and Q6_K. The
kernels sum integers with `dot4add_i8packed` (cs_6_4), so GPU and CPU differ
only in float summation order. Gate A:

- console selftest (`scripts/bench-d3d12-selftest.sh`): 12/12 cases within
  rel 1e-5 of the CPU backend's q8 `vec_dot` (host emulation: ≤ 3.6e-7), and
  every decode shape ≥ 100 GB/s packed;
- H9 via the LAN API ≥ the CPU run on Coder-3B and LFM2.5-1.2B.

**Gate A result (2026-10-02, CI `1.6.0.1144`): PASS.**

- **Selftest** (`bench/results/2026-10-02-d2r2-gatea-selftest.csv`): 12/12
  cases within ≤ 2.9e-7 of the CPU backend. Decode shapes run at 109–164 GB/s
  packed; q4_k 11008 × 2048 went from 143.6 to 164.0, q6_k 65536 × 1024 from
  114.4 to 137.7.
- **H9** (`2026-10-02-d2r2-gatea-h9-{cpu,gpu}.jsonl`, LAN API, XAML process):
  Coder-3B 6/8 = 6/8 and LFM2.5-1.2B 6/8 = 6/8, failing the same tasks as the
  CPU. Text is not byte-identical (float summation order), quality is.
- **UI process end to end:** 1.52× (Coder-3B) and 1.49× (LFM2.5-1.2B).

**Fix B, peak RAM (#309).**

- One copy of a tied `token_embd`: `GET_ROWS` on the GPU, and the weight
  placed in `D3D12_Weights`.
- Working-set attribution of the remaining excess.

**Fix B result so far (CI `1.6.0.1148`, one run each, `[xllama] ws` log).**

- The tied embedding is one copy: the CPU model buffer drops from 244 MiB to
  0.9 MiB.
- `n_outputs_max = 1` shrinks the committed compute reserve on Coder-3B from
  305 to 88 MiB.
- Peak RAM: Coder-3B 2583 → 2203 MiB (CPU 2044), LFM2.5-1.2B 1048 → 946 MiB
  (CPU 783).
- What remains:
  - ~44 MB: the D3D12 runtime at init, a fixed cost of any GPU use in the
    process;
  - the GPU compute buffer, committed when it is created (88 MiB on Coder-3B,
    152 on 1.2B), where the CPU's malloc'd buffer only counts pages it
    touches.

**RAM criterion for D2-r2 and D3** (the user's decision, 2026-10-02, before
the D2-r2 run). Because of the fixed runtime cost, "peak ≤ CPU" cannot pass
on any GPU path. The criterion it guarded is a product one: GPU mode must
never push a model past the budget it fits on the CPU. Recorded as:

- peak RAM with GPU layers within the product peak gate every
  catalogue model meets ([uwp-constraints.md](uwp-constraints.md) §14b);
- **Δ ≤ 200 MiB** over the same package's CPU run;
- GPU memory ≤ the GPU budget ([uwp-constraints.md](uwp-constraints.md) §7).

**D2-r2:**

- the D2 speed, H9 and `validate-console.sh all` criteria, unchanged;
- the RAM criterion above;
- same scripts on the merged head's package.

A model that fails a criterion keeps the CPU default.

### D2-r2 result (2026-10-02, CI `1.6.0.1156`)

Evidence:

- `bench/results/2026-10-02-d2r2-gguf-gpu-final.csv`: median of runs 2–4,
  same prompts and arms as D2;
- H9 from `2026-10-02-d2r2-final-h9-{cpu,gpu}.jsonl` (LAN API, XAML process);
- `validate-console.sh all` with the knob at 99, and again without it.

| Criterion                          | Coder-3B (Q4_K_M)              | LFM2.5-1.2B (QAD Q4_0)         |
| ---------------------------------- | ------------------------------ | ------------------------------ |
| decode ≥ 1.4×                      | **PASS** 14.14 → 22.69 (1.60×) | **PASS** 40.0 → 65.5 (1.64×)   |
| prefill P=1000 ≥ 0.9×              | **PASS** 45.7 → 58.2 (1.27×)   | **PASS** 108.9 → 198.4 (1.82×) |
| peak ≤ 3584 MiB, Δ ≤ 200 MiB (512) | **PASS** 2044 → 2203 (+159)    | **PASS** 783 → 946 (+163)      |
| same, P ≈ 1000                     | **PASS** 2078 → 2203 (+125)    | **PASS** 806 → 962 (+156)      |
| GPU memory ≤ budget (§7)           | PASS 1851                      | PASS 678                       |
| H9 ≥ CPU                           | **PASS** 6/8 = 6/8             | **PASS** 6/8 = 6/8             |
| `validate-console.sh all`          | PASS (knob = 99 and off)       | PASS (knob = 99 and off)       |

UI process, H9 requests end to end: 7.27 → 11.33 tok/s on Coder-3B (1.56×)
and 14.87 → 23.19 on LFM2.5-1.2B (1.56×). LFM2.5-350M (informative): decode
0.99×, peak +98 MiB; it is never a candidate.

**Verdict: D2-r2 PASS on Coder-3B and LFM2.5-1.2B.** Both are D3 candidates
for a GPU default.

**History of the run.**

- The first D2-r2 run (CI `1.6.0.1148`, `2026-10-02-d2r2-gguf-gpu.csv`)
  failed Coder-3B at P ≈ 1000 with +220 MiB.
- Cause: on a prompt longer than one ubatch, the ubatches without output rows
  give the last layer a zero-column FFN. The backend refused it, and the
  scheduler copied those weights, `token_embd` included, out of
  `D3D12_Weights` to the CPU.
- Fix: zero-size ops are accepted as no-ops. Coder-3B now measures +125 MiB,
  and `validate genroom` no longer times out with the knob on.

### D3 — product decision

Default on/off per model in `docs/model-matrix.md` after D2; the
measured-is-not-shipped ladder applies. Candidates after D2-r2: Coder-3B and
LFM2.5-1.2B. LFM2.5-350M and smaller stay on the CPU.

**Mechanism.**

- A catalogue entry carries `gpu_layers` (`uwp/models/manifest.json`, 0 or
  absent = CPU).
- `resolve_gguf_gpu_layers` (`routing_policy.h`) gives the GUI and the LAN
  API the entry value. The operator file `gguf_gpu_layers.txt` overrides it
  whenever it exists; `0` forces the CPU.

**D3 rule (predeclared 2026-10-02, before the D3 runs).**

- An entry gets `gpu_layers` only if the D2-r2 criteria pass at the entry's
  own `n_ctx`. Coder-3B was catalogued at 4096 (withdrawn 2026-10-25), while
  D2-r2 measured 2048.
- The package carrying the manifest change must pass `validate-console.sh all`
  in the default configuration (no knob).
- The same package must pass H9 via the LAN API, and the log must show the
  layers on D3D12 for the chosen models only.

**D3 result (2026-10-02, CI `1.6.0.1159`): shipped.**

- **Coder-3B at its catalogue `n_ctx` 4096**
  (`bench/results/2026-10-02-d3-coder-ctx4096.csv`): decode 1.60×, prefill
  1.28–1.35×, peak +150 / +126 MiB. PASS.
- **Default configuration, no knob:**
  - `validate-console.sh all` ALL PASS;
  - H9 via the LAN API (`2026-10-02-d3-default-h9.jsonl`): Coder-3B 6/8,
    LFM2.5-1.2B 6/8, LFM2.5-350M 4/8, the same as the CPU.
- **Placement**, on a clean log with one request per model: LFM2.5-350M
  loaded on the CPU, LFM2.5-1.2B and Coder-3B on D3D12 (660 / 1834 MiB in
  `D3D12_Weights`).
- **Override:** with `gguf_gpu_layers.txt` set to `0`, LFM2.5-1.2B loaded on
  the CPU.

### FA — Flash Attention on the GPU path (#310)

**Defect.** With GPU layers, llama.cpp's Flash Attention AUTO resolved to
disabled on every run (`resolve_fused_ops: Flash Attention not supported, set
to disabled` in the D2-r2 and D3 logs).

- AUTO compares each layer's device (D3D12) with the FA node's device. The FA
  node sits beside the KV cache, which stays on the CPU (`offload_kqv=false`),
  so the two never match. Upstream marks the check as wrong for no-KV-offload.
- The CPU-only path resolves AUTO to enabled. The GPU path therefore ran a
  different attention: slower, and numerically different from the CPU
  reference.
- Decode cost of a longer context (P = 948 vs 292, D2-r2 final CSV):

| Model       | CPU-only    | d3d12       |
| ----------- | ----------- | ----------- |
| Coder-3B    | +3.8 ms/tok | +9.7 ms/tok |
| LFM2.5-1.2B | +1.1 ms/tok | +3.7 ms/tok |

**Fix.** `apply_gguf_gpu_context` turns AUTO into ENABLED when layers go to
the GPU. Attention runs on the CPU either way; an explicit caller choice
stands.

**FA gate (predeclared 2026-10-02, before the run).** Default-configuration
CI package, same scripts as D2-r2 / D3. Per GPU model:

- decode standard-512 ≥ the D3 value − 2%;
- prefill ≥ 0.9× the CPU;
- peak RAM within the product peak gate (uwp-constraints §14b) and ≤ 200 MiB over the CPU;
- H9 via the LAN API ≥ the CPU;
- `validate-console.sh all` ALL PASS;
- no `Flash Attention not supported` line in the log.

Long-1k decode is reported, not gated. FAIL means revert, not a knob.

**#310 re-attribution (same run, predeclared).** From the backend counters,
take Coder-3B's CPU-side ms per decode token:

- **≥ 10 ms:** a separate D2-fused plan, with its own gate (elementwise ops on
  d3d12 with a GPU q8 quantize).
- **< 10 ms:** close #310 with the numbers.

**FA result (2026-10-02, CI `1.6.0.1163`): PASS.**
`bench/results/2026-10-02-fa-gguf-gpu.csv` and `2026-10-02-fa-default-h9.jsonl`.
The log has no `Flash Attention not supported` line.

| Criterion                    | Coder-3B (`n_ctx` 4096)              | LFM2.5-1.2B                         |
| ---------------------------- | ------------------------------------ | ----------------------------------- |
| decode standard-512 ≥ D3 −2% | **PASS** 22.63 → 26.64 (+18%)        | **PASS** 65.4 → 74.8 (+14%)         |
| decode vs CPU                | 14.04 → 26.64 (**1.90×**)            | 39.8 → 74.8 (**1.88×**)             |
| decode long-1k vs CPU        | 13.37 → 24.20 (1.81×)                | 38.2 → 68.4 (1.79×)                 |
| prefill ≥ 0.9× CPU           | **PASS** 1.65× (long-1k 1.63×)       | **PASS** 2.35× (long-1k 2.31×)      |
| peak RAM vs CPU              | **PASS** 2204 MiB, +88 (long-1k +50) | **PASS** 860 MiB, +77 (long-1k +54) |
| H9 (default configuration)   | **PASS** 6/8 = 6/8                   | **PASS** 6/8 = 6/8                  |
| `validate-console.sh all`    | **PASS**                             | **PASS**                            |

Without FA, unfused attention also set the prefill rate and the CPU compute
reserve. With FA, prefill gains 22–29% and peak RAM over the CPU halves.

**#310 re-attribution: < 10 ms, so #310 closes.**

- Backend counters (calls / wall / GPU) are logged once per run, covering
  prefill and decode together. A two-unknown linear fit uses the standard-512
  run (P = 292, 256 tokens) and the long-1k run (P = 948, 32 tokens).
- Coder-3B decode token: 37.5 ms. Of that, the backend accounts for 28.2 ms
  wall (13.7 ms of GPU time) and the CPU side for **≈ 9.3 ms**.
- The lever left is inside the backend: ~218 submissions per token cost
  ≈ 14.5 ms of wall over GPU time (sync, plus the CPU q8 quantize per
  submission). That is the D2-fused direction, a new decision with its own
  gate, not a #310 follow-up.
- Next to other hardware (effective bandwidth as a share of peak, llama.cpp
  Vulkan scoreboard): see
  [benchmarks.md](benchmarks.md#gpu-decode-in-context--known-hardware).

## Decision log

| Date       | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-10-01 | Design: ggml backend `d3d12`, matmul-only first, opt-in. D1 gates and the D2 product gate predeclared before any run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 2026-10-01 | **D1 = `D2-matmul-only`** (CI `1.6.0.1117`): round trip 49.7 µs, simulated Coder-3B token 21.16 ms with sync, in-XAML PASS; weights in DEFAULT heaps (CPU-visible heaps 0.40×). D2 gates unchanged; measure D2 in the UI process too.                                                                                                                                                                                                                                                                                                                                                                                                        |
| 2026-10-01 | D2a implementation: two buffer types (`D3D12_Host` default, `D3D12_Weights` extra) so weights skip the host buft via `supports_op`; Q4_0 / Q4_K / Q6_K kernels; D2a selftest gate predeclared.                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 2026-10-02 | **D2a = PASS** (run 3, CI `1.6.0.1125`): 12/12 correct, every decode shape ≥ 102 GB/s with the width picked by K (64 threads below K = 4096, 128 from it). Runs 1–2 failed on speed and stay recorded.                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 2026-10-02 | **D2 = FAIL** (CI `1.6.0.1138`): decode 1.59× / 1.58×, prefill 1.32× / 1.74×, `validate-console.sh all` PASS on Coder-3B / LFM2.5-1.2B; peak RAM +539 / +265 MiB over the CPU and Coder-3B H9 5/8 vs 6/8. The backend stays opt-in (`gguf_gpu_layers.txt`), default off. Tied lm_head on the CPU measured and dropped (1.2B decode 1.37×). Follow-ups #309 #310 #312 #313; 350M (0.95×) is never a candidate (#311).                                                                                                                                                                                                                         |
| 2026-10-02 | **RAM criterion for D2-r2/D3 changed by decision, before the run:** peak ≤ the product peak gate (uwp-constraints §14b), Δ ≤ 200 MiB over CPU, GPU ≤ budget. "Peak ≤ CPU" cannot pass any GPU path: the D3D12 runtime alone costs ~44 MB, and the GPU compute buffer is committed, not touched lazily. Gate A PASS (CI `1.6.0.1144`). Fix B so far: Coder-3B 2583 → 2203 MiB, 1.2B 1048 → 946 MiB.                                                                                                                                                                                                                                           |
| 2026-10-02 | **D2-r2** (CI `1.6.0.1148`): LFM2.5-1.2B **PASS** (decode 1.62×, prefill 1.81×, peak +163/+156 MiB, H9 6/8 = 6/8, validate PASS) → D3 candidate. Coder-3B **FAIL** on RAM only (+220 MiB at P ≈ 1000; decode 1.55×, H9 6/8 = 6/8) → CPU default; the lever left is lazy commit of the GPU compute buffer (#309).                                                                                                                                                                                                                                                                                                                             |
| 2026-10-02 | **Review fix before merge** (CI `1.6.0.1155`). `n_outputs_max = 1` made llama.cpp abort on any batch asking for more rows: prompt-lookup verify batches and embedding sessions with GPU layers. The cap is now 1 + draft with prompt lookup and llama.cpp's default for embeddings. On console, prompt lookup with GPU layers drafted 44 and accepted 31, and `/api/embed` with the knob passed 17 live requests. Prefill and decode keep 1, so the D2-r2 numbers stand (Coder-3B g99 rerun: 22.4 tok/s, 2203 MiB). The selftest now times a median of 5 runs, after a single sample swung 78–109 GB/s; it passes 14/14, GET_ROWS bit-exact. |
| 2026-10-02 | **D2-r2 = PASS** (CI `1.6.0.1156`): Coder-3B decode 1.60×, prefill 1.27×, peak +159/+125 MiB; LFM2.5-1.2B 1.64× / 1.82×, +163/+156 MiB. H9 6/8 = 6/8 on both, validate ALL PASS with the knob and without. Coder-3B's +220 MiB on `1.6.0.1148` was zero-column ops refused by `supports_op`, which made the scheduler copy weights to the CPU; fixed. Next: D3.                                                                                                                                                                                                                                                                              |
| 2026-10-02 | **D3 shipped** (CI `1.6.0.1159`): catalogue `gpu_layers` + `resolve_gguf_gpu_layers` (the operator file overrides; `0` forces the CPU). Qwen2.5-Coder-3B (re-measured at `n_ctx` 4096: decode 1.60×, peak +150/+126 MiB) and LFM2.5-1.2B run on d3d12 by default. Default-configuration validate ALL PASS, H9 unchanged, placement checked per model. Follow-ups #310 #313.                                                                                                                                                                                                                                                                  |
| 2026-10-02 | **FA = PASS** (CI `1.6.0.1163`): Flash Attention had been silently off on every GPU-layer run (AUTO compares layer and KV devices). Requesting it explicitly gives decode 1.90× / 1.88× (Coder-3B / LFM2.5-1.2B), prefill 1.65× / 2.35×, peak +88 / +77 MiB, H9 6/8 = 6/8, validate ALL PASS. #310 re-attribution: CPU side ≈ 9.3 ms/token < 10 → #310 closed; the remaining lever is per-submission backend overhead (≈ 14.5 ms/token).                                                                                                                                                                                                     |

## Preregistered #313 experiment — 2026-11-07

Status: **preregistered; the first attempt stopped on control logit parity**
(see the dated preflight below). This extends the existing Gate A
and product gates above; it does not revise their historical verdicts. Program:
[#395](https://github.com/gianlucamazza/xllama/issues/395).

Hypothesis: reusing each quantized weight block across several activation
columns improves long-prompt prefill without moving single-column decode or
violating the CPU-q8 numerical contract. Falsification includes a numerical
failure, loss of the declared performance margins, or a target-device resource
failure. The bjoern Xbox One X compatibility port is not this experiment.

Implementation stays opt-in and reversible in the existing backend. Keep the
current single-column GEMV dispatch; add an explicit multi-column selection and
fallback, testing Q4_0, Q4_K and Q6_K, both thread-group sizes, nonmultiple tile
counts, row/stride boundaries and invalid shapes. The accepted arithmetic
contract remains Gate A above. A changed arithmetic contract requires an ADR
before implementation, rather than relaxed tolerances after a failed trial.

Before collecting optimized results, freeze a campaign manifest containing:

- baseline and experiment source SHAs; submodule and model SHA-256s;
- HLSL/include and generated-blob SHA-256s, compiler version/binary hash, shader
  profile, entry point, all defines and flags; keep sources and generated
  artifacts separately identifiable and regenerate through existing scripts;
- CI MSVC package SHA-256/identity, device family plus observed device receipt,
  prompts, context, thread/ubatch/sampling settings and UI timing scope;
- warmup/thermal policy from `bench/README.md`, power instrumentation and all
  retry/failure rules. A sampled memory maximum is not a true peak.

Proposed decision thresholds, frozen here before any optimized measurements:
all ratios below are experiment/baseline (throughput for prefill/decode, latency
for TTFT). Freeze exact prompt files/hashes and actual tokenizer counts in the
campaign manifest; approximate lengths below are planning targets.
for each gate model (shipping LFM2.5-1.2B and historical Coder-3B, the latter
research-only and excluded from catalogue), require long-prompt prefill ratio
at least 1.10 at P approximately 512 and 1000. Require decode ratio at least
0.97 and TTFT ratio at most 1.05 at all tested prompt sizes, including the
short prompt. The full existing memory envelope and product gates still apply;
reject a true peak-working-set increase above 32 MiB against the matched
baseline. These are prospective acceptance margins, not measured gains.

Use 20 matched baseline/experiment pairs per model and prompt size after
warmup, alternating AB/BA by pair. Record every repeat individually and keep
failed/timed-out attempts and their dispositions. Stop on correctness or
resource failure; do not replace failed runs to reach a successful sample size.
Summarize the median paired ratios and a paired nonparametric percentile
bootstrap 95% interval (10,000 resamples, seed 20261107). Require the appropriate
interval bound, not merely the point estimate, to pass each margin; otherwise
report inconclusive or fail. Treat each model/prompt cell separately and require
all cells, avoiding a selectively pooled headline. This exploratory interval
does not establish broad model-quality equivalence.

Also rerun Gate A, logit parity and H9 on the exact package in the UI process.
H9 is a small regression screen, not general scientific validation. Keep host,
Series S and Series X datasets and conclusions separate. Publish negative
results and limitations through the existing raw evidence → selectors → claim
registry flow. Do not modify frozen receipts or promote code without actual
hardware evidence. No optimization or performance result is claimed by this
preregistration.

**Amendment, 2026-11-16, before the paired measurements**
([manifest](research/evidence/2026-11-16-c4-performance/README.md)): "logit
parity" above means the amended ADR 0010 control, which both models pass; no
power or thermal instrumentation is used and the memory gate applies to the
app's sampled peak; the prompt sizes are the existing bench prompts (about 300
and 1,000 device tokens, plus the short prompt); decode is a fixed 128 tokens.
Margins, pairs, ordering, bootstrap and the per-cell rule are unchanged.
`scripts/bench-paired-knob.sh` runs the pairs and
`scripts/paired-bench-summary.py` computes each cell's verdict.

### 2026-11-08 preflight — control logit failure

The preregistered candidate attempt is stopped before H9/performance acceptance.
The exact CI package passes the UI-process numerical selftest in both arms,
including enabled-arm tails. LFM's two GPU logit dumps are byte-identical and
both satisfy the frozen CPU comparator. Coder-3B's CPU versus original GPU
kernel comparison fails the maximum-error and NMSE criteria. This is a control
failure; the four-column Coder comparison was not run and its cause is unproven.
No limits or input selection were changed to obtain a pass. The implementation
remains draft/opt-in, with no default promotion or speedup claim. Raw dumps,
comparisons and package/device binding are in the
[dated execution ledger](audit/excellence/execution-2026-11-07.md#gpu-preflight--stopped-on-control-parity).

For a matched deterministic decode campaign, write `1` to
`bench_greedy.txt` before either arm. The native bench echoes `-greedy` in its
host tag; the campaign must require this echo. Removing the file preserves
normal sampler defaults.

The headless logit probe also accepts `logits_gpu_layers.txt` (default zero,
CPU control) and `logits_ubatch.txt` (default zero, engine default). Set the
former explicitly to zero or the campaign's layer count for each arm, restart,
and require the logged resolved layer count. A positive GPU request resolving
to CPU fails the probe. These diagnostic knobs do not change normal chat
routing. They reproduce the #420 control comparison on the shipping
single-column kernels; the four-column experiment stays on #414.

For the resident KV experiment, set `bench_resident_kv.txt` and
`d3d12-flash-decode.txt` to `1`. The headless bench and logit probe try
D3D12-hosted F16 KV for LFM2.5-1.2B Instruct within the decode kernel's
context limit, subject to memory admission. The logit probe accepts
`logits_ctx.txt` to match the benchmark context. Check the
`D3D12_Host KV buffer size` line and the decode phase's
`flash_decode_dispatches` to verify placement and execution independently.
The headless path retries context creation with CPU KV if the D3D12 context
fails to initialize or has no D3D12 context allocation.

With the segment and GPU quantization opt-ins, a single-column Q4_0
projection can quantize the immediately preceding Flash output to Q8_0 in
the same list. Its contiguous F32 activation must cover the entire Flash
output in the same Host buffer. Other producer sequences and partial views
follow the existing submission and packing path. The graph must already put
both operators in the same D3D12 split.

Set `d3d12-lfm2-flash-order.txt` to `1` before restarting the app to test
the single-token LFM2 graph order with resident F16 KV. The graph expands
the Q4_0 output projection before the next recurrent block expands its
state preparation. Its K and V writes still precede Flash Attention.
Use the segment and GPU quantization opt-ins to exercise the contiguous
Flash, Q8_0 and projection path. Compare the `d3d12-attn-submission` records
with dispatch timing enabled, then disable timing for the paired benchmark.

To exercise budget refusal, set `bench_resident_kv_budget_cap_mb.txt` to a
positive total budget below the measured DXGI usage plus the predicted context
and compute charge. The admission check uses the lower of this cap and the
reported DXGI budget. A refusal logs the reason and the headless request
continues with CPU KV. Remove the cap to use the reported budget on a second
request. Require completed output in both arms and Flash Attention GPU
dispatches in the uncapped resident arm.

For the preregistered UI-process gates, use an autopilot script containing
`wait_idle`, then `gpu_selftest` or `dump_logits` with a raw `text` prompt.
Give `gpu_selftest` a `"hardware": "xbox-series-s"` (or `xbox-series-x`)
declaration so its rows carry the same `host` label as the headless selftest;
without it they are labelled `xbox-unknown`.
These release the resident chat model under compute admission and retain the
XAML/compositor process. Require fresh result files, the UI-process start and
completion markers, and numerical acceptance; an autopilot completion alone is
not a numerical pass. `logits_model.txt` names an already provisioned operator
research model for the probe without catalogue promotion or a download. Remove
all diagnostic overrides after the campaign.

### 2026-11-15 control reproduction and tensor diagnosis (#420)

The Coder-3B control was run again on a Series S with CI package
1.7.0.1533, in the UI process, with the frozen prompt and `n_ubatch` 512.
Receipt, comparisons and host dumps:
[evidence directory](research/evidence/2026-11-15-coder-control-diagnosis/receipt.json).
The frozen verdict is unchanged: the control still fails.

**The failure is deterministic.** Both console dumps are byte-identical to the
2026-11-08 dumps from package 1.7.0.1482. The comparator gives the same
numbers: maximum error 0.550 against 0.5, NMSE 1.022e-3 against 1e-3, same top
token.

**Capture does not change the result.** With tensor capture on, each arm's
logits are byte-identical to the same arm with capture off.

**Where the arms part.** One record per captured node, CPU against GPU:

- In layer 0 the Q, K and V projections computed on the GPU match the CPU to
  NMSE about 1e-14 on the last token of each evaluation. With equal inputs
  those kernels match the CPU to rounding.
- The other layer-0 records on the last token stay at 1.5e-11 or better in the
  first evaluation (512 tokens). In the second evaluation (446 tokens) the
  layer-0 feed-forward output is already at 2.0e-8 and the layer output at
  9.7e-9.
- A capture of every column of layers 0 and 1 shows the first differences in a
  few prompt positions only (first evaluation). After the attention output
  projection of layer 0, 33 of 512 token positions differ (worst 3.3e-6). After
  the layer-0 feed-forward it is 84 positions (worst 1.1e-4). The other
  positions stay at rounding level.
- Layer 1 attention mixes positions, so almost every position then differs. The
  per-layer NMSE rises to about 1e-3 by layer 6 and stays near that level to
  the output. No single layer adds a jump.

**The same spread appears between CPU builds.** The model file was copied from
the console (same SHA-256) and the prompt was run on a Linux host with the
repack CPU kernels and with a build that has them disabled
(`GGML_CPU_REPACK=OFF`), both AVX2. Frozen comparator, all pairs:

| Reference   | Candidate   | Max error |     NMSE | Verdict |
| ----------- | ----------- | --------: | -------: | ------- |
| console CPU | console GPU |     0.550 | 1.022e-3 | FAIL    |
| console CPU | host repack |     0.507 |  7.42e-4 | FAIL    |
| console CPU | host plain  |     0.477 |  7.30e-4 | PASS    |
| host repack | host plain  |     0.534 |  8.50e-4 | FAIL    |
| console GPU | host plain  |     0.521 |  7.43e-4 | FAIL    |
| console GPU | host repack |     0.642 | 1.121e-3 | FAIL    |

Two of the three CPU-only pairs fail the maximum-error limit, and every pair
follows the same per-layer curve. For this model and prompt the 0.5 limit does
not separate a GPU arm from two CPU builds of the same arithmetic. The GPU
pairs are still the widest on NMSE (two of three above 1e-3; no CPU-only pair
is), so this does not clear the GPU arm.

What this establishes and what it does not:

- No sign of an indexing, lifetime or synchronisation defect: the run is
  deterministic, capture-invariant and exact at layer 0 for equal inputs.
- The first differences are isolated to single int8 values (next paragraph).
- The control verdict stays FAIL. Thresholds, prompt and inputs are unchanged.
  A different criterion for this model would need its own ADR before any new
  campaign, as the diagnostic protocol in
  [gpu-acceleration-baseline.md](research/gpu-acceleration-baseline.md#c4-control-diagnosis)
  already requires. #313 and #414 stay stopped.

**Root cause of the first differences: rounding flips in the activation
quantizer.** A quantized matmul first rounds its input to int8 (q8_K: 256-value
blocks, one scale per block). The input of the layer-0 attention output
projection is not bit-identical between the arms; it differs at NMSE about
5e-11, because the Q, K and V results feeding attention already differ in their
last bits. Quantizing each arm's input with ggml's rule and comparing the int8
values
([analysis](research/evidence/2026-11-15-coder-control-diagnosis/quantization-flip-analysis.json))
gives:

| Evaluation | Tokens | Tokens with a changed int8 | Changed int8 values | Tokens that diverge after the projection |
| ---------- | -----: | -------------------------: | ------------------: | ---------------------------------------: |
| 0          |    512 |                         33 |                  36 |                                       33 |
| 1          |    446 |                         45 |                  63 |                                       45 |

In both evaluations the two sets of tokens are identical, and every change is
by one unit. The block scale itself changes in almost every token and that
alone is harmless (median NMSE about 5e-13 where no int8 changes). So 36 int8
values out of about a million, each off by one, produce every diverging token
of the first evaluation. A second candidate, fused against two-step rounding
inside the quantizer, was tested on the same data and ruled out.

This is a property of quantized-activation matmul, not of the GPU path: any
two executions that differ in floating-point summation order can land on
opposite sides of a rounding boundary. It is the same mechanism for the two
CPU builds above. It explains where the differences start; it does not by
itself say how large the end-to-end gap may be, which is what the gate
measures.

The GPU arm of that run also logged the first console `d3d12-phase` lines
(#421). For the 958-token prefill: 433 submissions, 504 dispatches, 11427 ms
wall, 2421 ms CPU q8 quantization, 8 ms command recording, 8990 ms execute
through fence and 8933 ms GPU, with all 433 timestamp pairs valid. This is one
diagnostic run of the logit probe, not a benchmark row.

### 2026-11-15 control under ADR 0010: FAIL

The first control judged with `scripts/control-parity.py`, on a declaration
committed before its GPU arm
([evidence](research/evidence/2026-11-15-adr0010-control/README.md)): Coder-3B
Q4_K_M, package 1.7.0.1563, four new prompts of 40 to 713 tokens.

- **Part 2 fails.** The GPU arm's largest maximum error is 0.9865 against a
  CPU reference spread of 0.7201 (x1.370, limit x1.22), and one prompt's top
  token differs. Its largest NMSE is inside the spread (x0.978).
- **Part 1 finds no kernel error.** All 42 first-layer product records agree
  with the CPU to 2.9e-12 NMSE or better on the columns whose operand is the
  same (limit 1e-9). One record on the 40-token prompt has 0.725 of its
  columns comparable against a required 0.75, so part 1 fails as declared.
- The CPU-only pairs measured for the declaration all exceed the frozen
  gate's 0.5 and 1e-3 on these prompts.

#313 and #414 stay stopped. The result does not locate the cause of the wider
maximum error: part 1 covers the first layer only.

### 2026-11-15 kernel reference check: the GPU products are correct

A diagnostic after the failed control, not a control
([evidence](research/evidence/2026-11-15-gpu-kernel-reference-check/README.md)).
`scripts/check-matmul-reference.py` compares each captured weight `MUL_MAT`
with a float64 product of the dequantized weight and the arm's own q8_K
operand, so it needs no second arm and covers every token column.

- All 252 weight products of the 36 layers (40-token prompt) and the 84 of
  layers 0 to 5 (713-token prompt) match the reference on both arms: CPU arm
  2.3e-12 NMSE at worst, GPU arm 4.1e-14. The GPU arm is the closer of the two
  in every weight family.
- The backend runs `MUL_MAT` and `GET_ROWS` only, so with these products
  correct the GPU arm has no other operator of its own. The difference between
  the arms is rounding-level differences between two correct executions,
  amplified through the activation quantizer.
- The two-arm comparison of ADR 0010 part 1 loses its columns quickly: from
  layer 8 on, no token column has the same operand in both arms.
- Over thirteen prompts the GPU arm is on average 8 % further from the console
  CPU arm than a host CPU build is, wider on 9 of 13, which this sample cannot
  tell from chance. Every pair, CPU against CPU included, fails the frozen
  gate on all thirteen.

The control verdict is unchanged. What the result changes is the question:
the criterion in ADR 0010 part 2 is failing an arm whose kernels are verified
correct, on a statistic (the largest single-logit error over a few prompts)
that two CPU builds also move by tens of percent. Whether to judge part 1 by
the reference check and part 2 by a distribution over more prompts is a
decision for the owner; it is not taken here.

### 2026-11-15 control under the amended ADR 0010: PASS

ADR 0010 was amended after the diagnosis above, and a fresh control was
declared and run the same day
([evidence](research/evidence/2026-11-15-adr0010-control-2/README.md)):
Coder-3B Q4_K_M, package 1.7.0.1587, seventeen new prompts.

- **Part 1 passes.** All 252 weight products of the 36 layers (40-token
  prompt) and the 84 of layers 0 to 5 (675-token prompt) are within 4.3e-14
  NMSE of the exact reference on the GPU arm, against a declared 1e-7.
- **Part 2 passes.** Over 5,024 prompt positions the GPU arm's mean KL
  divergence from the console CPU arm is 0.989 times a host CPU build's
  (95 % upper bound 1.009, declared limit 1.25), and its top-token agreement
  is 0.24 points lower (upper bound 0.57, declared margin 1).

The correctness prerequisite of #313 is met for this model. Nothing here is
a speed result, and LFM2.5-1.2B was not put through the control.

### 2026-11-16 control on LFM2.5-1.2B: PASS

The same two-part control on `lfm25-1.2b-instruct` (QAD Q4_0), the model that
runs on the GPU by default, with the shipping single-column kernels
([evidence](research/evidence/2026-11-16-adr0010-control-lfm25-1.2b/README.md)).

- **Part 1 passes.** All 160 captured Q4_0 products (16 layers of a 41-token
  prompt, layers 0 to 5 of a 538-token prompt) are within 1.7e-14 NMSE of the
  exact reference on the GPU arm.
- **Part 2 passes against the declared floor.** Over 5,284 positions the GPU
  arm's mean KL divergence from the console CPU arm is 1.035 times that of a
  CPU build on llama.cpp's plain kernels (upper bound 1.068, limit 1.95), and
  its top-token agreement is the same within 0.17 points.
- On this model the console and host builds of the repacked kernels are a
  closer pair than either is to the plain kernels. Against that closer pair
  the GPU arm is 1.32 times as far and loses 0.68 points of top-token
  agreement, as the plain-kernel CPU build does. The floor was declared
  before the GPU arm was measured.

This is the baseline for the four-column kernel on this model.

**Rerun on 2026-11-30, after the shared submission path: PASS, byte-identical.**
The same declaration, prompts and floor on package 1.12.0.2988. Both parts
pass with the same figures, and all 48 per-position dumps have the SHA-256
recorded on 2026-11-16
([evidence](research/evidence/2026-11-30-adr0010-control-lfm25-1.2b-rerun/README.md)).

### 2026-11-16 control of the four-column kernel: PASS, identical output

The four-column prefill kernel of #414 went through the amended control on
Coder-3B and LFM2.5-1.2B
([evidence](research/evidence/2026-11-16-adr0010-control-c4/README.md)).
Both parts pass on both models, and the four-column arm's per-position logits
are byte-identical to the single-column arm's on all 16 prompts of both
models. Part 1 covers partial tiles of 1, 2 and 3 columns. The correctness
prerequisite of the #313 performance trial is met; no speed result exists.

### 2026-11-16 paired campaign of the four-column kernel: FAIL

The preregistered #313 campaign ran on the Series S with the frozen manifest
([evidence](research/evidence/2026-11-16-c4-performance/README.md)): 6 cells,
20 alternating pairs each, 240 arms, none failed.

- **Coder-3B passes every cell:** prefill 1.50 and 1.47 times, time to first
  token 0.67 to 0.68 times, decode and memory unchanged.
- **LFM2.5-1.2B fails every cell:** prefill 0.84 and 0.85 times, time to
  first token 1.18 times, decode and memory unchanged.

The preregistered rule requires every cell, so the experiment fails. The
model that runs on the GPU by default gets slower, and the kernel stays
opt-in and off. The split follows the weight type (Q4_0 on LFM2.5-1.2B,
Q4_K and Q6_K on Coder-3B); that reading was not tested, and a K-quant-only
variant would need its own preregistration.

### 2026-11-29 four-column Q4_0 rebuilt (#778, opt-in, off by default)

The cause of the slow Q4_0 tile is in the source of the #414 shader. It loads
each column's q8_0 block, converts its scale and sums it with `sum4` inside the
row loop, so every activation block is read four times per chunk, once per
weight row. The single-column kernel does that once per chunk. The K-quant
four-column shaders have the same loop order and still win, because their
weight decode, which the tile shares, costs more than their activation reads.

#778 rebuilds the Q4_0 shader with the activation work hoisted out of the row
loop. Each output still adds the same terms in the same order, so the result
should stay byte-identical to the single-column kernel. In the compiled DXIL
(dxc 1.9.2609, the release `scripts/compile-shaders.py` requires, which
reproduces the committed blobs byte for byte), the inner
loop has 56 buffer loads and 80 packed dot products, against 104 and 128 in
the #414 shader and 116 and 80 for four single-column dispatches. The Q4_K and
Q6_K four-column blobs are the measured #414 ones, unchanged.

The knob is `d3d12-prefill-columns.txt` = `4`, read once per process. It
applies only to prefill (more than one column) with Q4_0, Q4_K and Q6_K
weights; decode and the other types keep the single-column kernels. If a
four-column pipeline fails to create, the backend logs it and keeps the
single-column kernels. With the knob on, the selftest adds 36 row/column tail
cases, and `bench-d3d12-selftest.sh --require-prefill-columns` requires them.

**Status on the Series S.** The per-dispatch diagnostic passed on package
1.11.1.2759: the fixed Q4_0 tile took 0.618 and 0.554 times the single-column
time, against at most 0.65, and the default path ran 0 four-column dispatches
([evidence](research/evidence/2026-11-29-c4-q4_0-diagnostic/README.md)). Gate A
passed on package 1.11.1.2822: the selftest with the knob at `4` passed all 36
tail cases against the CPU
([evidence](research/evidence/2026-11-30-c4-tail-selftest/README.md)). The
amended ADR 0010 control passed by identity on package 1.12.0.3230 (built from
#1001's `797d211b`): all 16 per-position dumps of LFM2.5-1.2B are byte-identical
to the single-column GPU arm of the 2026-11-30 rerun, with 186 four-column
dispatches in every run
([evidence](research/evidence/2026-12-01-adr0010-control-c4-q4_0/README.md)).
The unchanged #313 campaign is NOT_RUN; its
[manifest](research/evidence/2026-12-03-e3-c4-q4_0-campaign/README.md) is
frozen. The kernel stays off by default until it passes.

### 2027-01-02 eight-column Q4_0 kernel ported (#778, opt-in, not measured)

[knyazz/xllama](https://github.com/knyazz/xllama) extends the Q4_0 tile to
eight columns on its `xbox-dev` branch. The fork has no measurement of it. The
base variant is ported here as a shader of its own,
`shaders/ggml_d3d12_mmv_q4_0_c8.hlsl`, so the four-column source and its blobs,
which the evidence above pins by hash, are unchanged. The fork's striped
reduction, its stream and packed activation layouts and its sixteen-column
tile are not ported.

The kernel differs from the four-column one in three ways. It loads a 64-bit
run with one `Load3` where `ld32` and `xld32` take up to four `Load`s. It
biases each weight nibble to a signed byte, so the packed dot gives
`sum((nibble - 8) * q8)` without the separate `8 * sum(q8)` term; both forms
are exact in `int32`. And the eight columns share one barrier per level of the
reduction tree. Each output still adds the same terms in the same order, so
the result should stay byte-identical to the single-column kernel. On the
host that is tested: `d3d12_mmv_q4_0_c8_emulate` repeats the shader's loads,
dot and reduction, and a doctest case compares it bit for bit with the
single-column emulation on full tiles and on row and column tails. The same
case checks that the kernel reads no further past a buffer than the existing
kernels do, 2 bytes. The host twin is C++ written from the HLSL, not the
compiled shader: it cannot show what a GPU does with it.

In the compiled DXIL (dxc 1.9.2609), one chunk of eight columns has 32 buffer
loads and 128 packed dot products. Two four-column dispatches have 112 and
160, and eight single-column dispatches 232 and 160. These are instruction
counts, not times: the four-column kernel of #414 also had fewer of both than
the kernel it lost to.

The knob is `d3d12-prefill-columns.txt` = `8`. It is the `4` profile plus this
kernel: a Q4_0 batch of at least 8 columns takes the eight-column tile, whose
last tile may hold fewer; a shorter Q4_0 batch, Q4_K and Q6_K keep the
four-column kernels. If an eight-column pipeline fails to create, the backend
logs it and runs as with `4`, and the `prefill_columns=` log line says `4`.
With the knob at `8` the selftest runs the 36 tail cases and nine eight-column
cases; `bench-d3d12-selftest.sh --require-prefill-columns-8` requires all 45
and the log line `prefill_columns=8`. The backend logs its eight-column
dispatch count on a line of its own when it unloads.

**Status on the Series S: NOT_RUN.** The blobs have not executed on a GPU or
on WARP. Before any speed claim, in this order: the selftest with the knob at
`8` (gate A), a per-dispatch diagnostic against the four-column kernel, and the
ADR 0010 identity control. None of it starts before the frozen four-column
campaign above has run, because that campaign's arms must not change under it.
The kernel stays off by default.

### Attributable request counters (#421)

A GGUF run with GPU layers logs one `[xllama] d3d12-phase` line after the
prompt prefill and one after decode. Each line counts backend activity
between the two points only (`ggml_d3d12_take_stats` in
`include/xllama/ggml_d3d12.h`):

- `calls`: graph computes.
- `submissions`: command lists executed and waited for.
- `dispatches`: MUL_MAT, GET_ROWS and (with the bias knob below) the bias ADD.
- `wall_ms`: whole graph computes.
- `quant_ms`: CPU q8 activation quantization.
- `record_ms`: command-list recording.
- `exec_wait_ms`: execution through fence completion.
- `gpu_ms`: summed GPU timestamp pairs, one per submission.
- `flush_end`, `flush_input`, `flush_scratch` (#753): why each submission was
  made. A graph compute that ran ops ends with one `flush_end`; `flush_input`
  counts a split because a matmul input was written earlier in the same batch
  (the CPU must quantize it after the GPU wrote it), and `flush_scratch` one
  because the staging scratch could not hold the next op. The three add up to
  `submissions`, and `flush_end` equals `calls`.

`gpu_ms` is printed as `unavailable` unless every submission had an increasing
timestamp pair (`ts_valid`/`ts_missing`). These are CPU-side intervals around
each step plus GPU timestamps. Wall minus GPU time is not CPU compute time,
and none of these fields is a throughput result until it comes from a bound
console package. A CPU run prints no line.

One bracket takes the counters for both paths: `D3d12PhaseMeter` in
`src/bridge/llama_gpu.h`, used by `run_inference_llama` (CLI, headless bench)
and by `LlamaSession::generate` (chat UI, LAN API). A session turn therefore
logs the same two lines and returns the dispatch and submission totals in
`InferenceResult::d3d12_prefill` and `d3d12_decode`; the debug dashboard shows
them for the last chat turn. The LAN API does not put them on the wire.

The counters are process-wide. The bracket discards what was counted before
the prefill starts (the model load, a KV snapshot, an embedding), so that work
is not reported as the turn's. It relies on no other graph running on the
backend during the turn: the app holds `SessionHub::mtx` across every
`Session` call, the KV snapshot save and the startup pre-load included.

**Per-dispatch timing (opt-in).** With `LocalState\d3d12-dispatch-timing.txt`
containing `1` when the backend starts (the boot log says
`d3d12: dispatch_timing=1`), every dispatch is followed by a UAV barrier and a
GPU timestamp. After each phase line the log then carries one line per kind
of dispatch, sorted by GPU time, and a summary:

```
[xllama] d3d12-dispatch phase=prefill op=mul_mat type=q4_0 cpg=1 threads=128 cols=512+ count=48 gpu_ms=… ms_per=… weight_mib=… columns=…
[xllama] d3d12-dispatch phase=prefill summary kinds=6 timed=94 missing=0 gpu_ms=…
```

The same opt-in logs `d3d12-attn-submission` for Flash decode and
single-column attention output projections, including their activation
quantization when it runs on the GPU. Match graph and submission numbers
within a phase to check whether the operators run in the same command list.
The binding names the KV owner for Flash decode and the weight tensor for a
projection. The activation name, owning tensor, view offset, and byte count
identify the logical activation range. The quantization record says whether
it stages the input and whether it reads a producer in the same submission.

A kind is the operation, the weight type, the kernel's columns per group
(`cpg`), its thread width and a column class (`1`, `2-63`, `64-511`,
`512+`). `missing` counts completed dispatches with unavailable or non-increasing
timestamp pairs. If the adapter provides no usable timestamps, or the query heap
or readback is unavailable for a submission, every affected dispatch is counted.
The dispatch summary prints `gpu_ms=missing` when none were timed. An independently
measured submission can still contribute a layer wait share. The barriers serialise dispatches that could
overlap without them, so the per-dispatch times add up to more than an
unmodified run's GPU time: compare a run with the knob against one without
before reading absolute figures. The knob changes no result.

The same knob then emits one line per phase × layer × op, and a summary.
The layer index comes from the weight tensor name (`blk.N.…`) or, if that
has none, the graph node (`Qcur-0`, `l_out-15`). Names with no layer
(`token_embd.weight`, `output.weight`, …) go in `layer=unattributed`.
`gpu_ms` is the sum of per-dispatch GPU timestamps. `wait_ms` is
`exec_wait_ms − submission GPU time, divided by n`: the CPU-side
ExecuteCommandLists-to-fence interval for that submission, minus that
submission's GPU timestamp pair, split equally across the `n` dispatches
in the list. It is not `exec_wait_ms` minus the row's summed per-dispatch
`gpu_ms`. The remainder can come out slightly negative because the CPU
and GPU clocks are different domains. Either field prints as `missing`
when that bucket has no valid timestamps; it is never filled in from wall
time. `scripts/parse_d3d12_layer_log.py` reads the lines, and `--csv` writes
the data rows to a sidecar (`phase,layer,op,count,gpu_ms,wait_ms,…`) with
the word `missing` left as `missing`. Summary lines stay out of that file.
The bench CSV schema is unchanged. Off, the backend path is unchanged.
A Series S capture of the lines is in
[research/evidence/2026-11-18-d3d12-layer/](research/evidence/2026-11-18-d3d12-layer/README.md)
(package 1.7.0.1667, `lfm25-350m`, knob on, one run). The overhead of those
lines, and a CPU arm of the working set, are in
[research/evidence/2026-11-18-d3d12-layer-overhead/](research/evidence/2026-11-18-d3d12-layer-overhead/README.md)
(same package). On LFM2.5-1.2B and Coder-3B the shared opt-in matches the
4 % decode cost below. Dispatch timing and the layer lines are one file.
LFM2.5-350M loses more. The host working set rises when layers move to the
GPU.

Run the parser from the repository root to replay the Series S capture.

```bash
python3 scripts/parse_d3d12_layer_log.py --phase-summary \
  docs/research/evidence/2026-11-18-d3d12-layer/log-excerpt.txt
```

Each JSON observation identifies its source line. Repeated runs stay in log order.
`execute_through_fence_ms` already includes GPU execution. `fence_residual_ms`
subtracts `submission_gpu_ms` from that host interval at the precision of the log.
It requires complete submission timestamps and preserves the sign of the difference.
The optional `dispatch_profile` reports GPU time only for its `timed` dispatches
and counts the missing ones. An absent dispatch summary or unavailable timestamp
appears as `null`. Use bench prefill and decode timings for the whole inference
phases and a client clock for end-to-end request latency.

Format example, not a measurement:

```
[xllama] d3d12-layer phase=prefill layer=N op=mul_mat count=… gpu_ms=… wait_ms=… gpu_missing=… wait_missing=…
[xllama] d3d12-layer phase=prefill layer=unattributed op=get_rows count=… gpu_ms=… wait_ms=missing gpu_missing=… wait_missing=…
[xllama] d3d12-layer phase=prefill summary rows=… timed=… missing=… gpu_ms=… wait_ms=… wait_missing=…
```

Measured on the Series S (2026-11-16,
[evidence](research/evidence/2026-11-16-d3d12-dispatch-timing/README.md)):
the knob leaves prefill throughput and time to first token unchanged and costs
about 4 % of decode. Its first use located the four-column result of #470 in
the shaders: per dispatch, the four-column Q4_0 shader takes 1.25 times
(64 threads) and 1.14 times (128 threads) as long as the single-column one,
while the four-column Q4_K and Q6_K shaders take about half as long.

### Bias ADD on the GPU (opt-in, experimental)

A projection with an F32 bias is `MUL_MAT` then `ADD` (`build_qkv`,
`build_ffn`, `build_attn`). The backend ran only the `MUL_MAT`, so each bias
`ADD` went to the CPU and the scheduler cut the split there
(`ggml-backend.cpp`, a backend change ends a split): each biased projection
paid its own submission, so a model with a bias on every projection (Bielik
4.5B) paid 7 per layer.

With `LocalState\d3d12-bias-add.txt` containing `1` when the backend starts
(boot log `d3d12: bias_add=1`), `supports_op` accepts an `ADD` whose `src1`
is a 1-D F32 weight in `D3D12_Weights` added to every column of a 2-D F32
activation (`d3d12_add_supported`). llama.cpp's per-weight buffer probe asks
the same question for every `*.bias` tensor, so the biases move into
`D3D12_Weights` at load and each `ADD` joins its projection's submission.
Residual adds (two activations) stay on the CPU. The ADD pipeline is created
only when requested. If its creation fails, the backend logs the error and
keeps the other GPU operations available with `bias_add=0`.

A direct activation or preallocated output must live in `D3D12_Host`.
The backend stages activations from other CPU-visible buffers. Placement also
checks the owner of each view before graph allocation. The kernel binds three
structured F32 buffers, so a view can begin one float into an allocation.
Each strided view must fit its backing tensor and the shader's 32-bit indexing.
Output columns must occupy disjoint storage.

The kernel (`shaders/ggml_d3d12_add_bias_f32.hlsl`) is one precise fp32 add per
element, compiled with `-denorm preserve`. The D3D11.3 functional spec
(§3.1.3.1) requires fp32 add to be correctly rounded, and preserved
denormals would remove the one flush-to-zero difference (§3.1.3.2).

**Contract (#757, amended 2026-11-29 by the owner).** For every float, the
GPU result has the bits of ggml-cpu, or the bits of the DAZ+FTZ reference
(`d3d12_add_f32_daz_ftz`): a subnormal input counts as zero of the same sign,
and a subnormal sum becomes zero of the same sign. Any other difference
fails, and so does any write to the padding around the view. The selftest
row records which form held, `match=exact` or `match=ftz`. WARP is expected
to give `match=exact`.

The reason is a platform fact, not a looser tolerance. On the Series S the
GPU does not honour `fp32-denorm-mode=preserve`, which the shipped blob
carries, and flushes to zero. This was observed on integration package
1.11.1.2759 and on main 1.11.1.2766: `x[3] + bias[3] = denorm_min + denorm_min`
came back as `+0` instead of `0x00000002` (`rel_err` 6.84e-49 = 2 × denorm_min / 4095).
See [uwp-constraints.md §7a](uwp-constraints.md#7a--fp32-denormals-are-flushed-on-the-d3d12-gpu-series-s).
The reasoning is the one behind the [ADR 0010 float32 floor](adr/0010-logit-parity-reference-spread.md#amendment-2026-11-29):
a difference that float32 semantics on this device fully explain is not a
defect. The second reference is just as exact, so the check stays
bit-for-bit. A logit dump of each arm remains the model-level check. A UAV barrier separates an `ADD` from the dispatches before and after
it in a submission. Dispatch rows group by operation, weight type, kernel
parameters and column class. For `op=add`, `weight_mib` sums the bias sizes
across the timed dispatches in the row. Layer rows group by layer and
operation. The bias tensor's name helps identify the layer, and these rows
have no `weight_mib` field.

With the knob on a layer still takes 5 submissions, not 4. The CPU nodes that
remain close the splits: `ROPE` after Q and after K (`build_attn` expands
`q_cur`, `v_cur`, `k_cur` in that order, so q/k/v is `[Q] ROPE [V K] ROPE`,
two splits), the residual `ADD`, `SWIGLU` and the attention itself. The
split is `[Q] [V K] [o] [gate up] [down]`; without the knob it is
`[Q] [V] [K] [o] [gate] [up] [down]` (7). A model without biases is 5 as
well, so the knob cannot go below 5; that needs `ROPE` on the GPU or a
different node order. Measured on Series X: Bielik 421 → 301 submissions per
token (60 layers × 7 → 5, plus lm_head).

#### Series S bias ADD preregistration

The merge gate for [#503](https://github.com/gianlucamazza/xllama/issues/503)
uses the unified CI package on a verified Series S. Run `d3d12be.flag` in a
fresh process with the knob off and on. Use
`bench-d3d12-selftest.sh --require-bias-add` for the enabled run. The gate
requires a passing first `add_f32` row and `cold_scratch=1` in the fresh log.
The current row uses a 129-element bias view, starting two floats into its
buffer, and two in-place activation columns, starting one float into a padded
buffer. It compares the entire backing allocation, including the padding,
against ggml-cpu and exercises signed zero, subnormals and rounding ties.
It also checks that an activation already in `D3D12_Weights` is refused.
Record the package commit with the receipt to identify this fixture.
For each model below, compare both logit files byte for byte with the knob
absent and set to `1`, using stride 16 and ubatches 512 and 1. Require the
expected bias setting and GPU layer count in the log.

Run 20 alternating AB/BA pairs per model with `bench-paired-knob.sh` and
`--save-arm-logs`. A has the knob absent and B has it set to `1`. Use the
`long-1k` prompt, context 2048, ubatch 512, 128 generated tokens with
`--ignore-eog` and 99 GPU layers throughout. Set `bench_greedy.txt` to `1`
for both arms and require the CSV host tag to include `-greedy`. Record the
input hashes, device and MSIX identity, raw CSVs, ledger and phase logs. Keep the
pre-existing console settings and restore them after recording the evidence.

Use `paired-bench-summary.py --profile bias-add` for Qwen2.5-Coder-3B and
Qwen2.5-Coder-1.5B Q4_K_M. The 95% paired bootstrap interval must meet the
#503 margins for decode, prefill, time to first token and peak working
set. Use `--profile bias-add-control` for the catalogue LFM2.5-1.2B Instruct
GGUF. Its decode, prefill and TTFT intervals must lie within the #503
equivalence range, and each pair must have identical measured prefill and
decode submission counts. Preserve the ledger if an arm fails or a
result is inconclusive.

### ROPE on d3d12 (opt-in, step 1 of the cuts below)

With `LocalState\d3d12-rope.txt` containing `1` when the backend starts (boot
log `d3d12: rope=1`), `supports_op` accepts a `ROPE` that is F32, contiguous,
the same shape in and out, with one I32 position per token, no `freq_factors`,
mode NORMAL or NEOX, `ext_factor == 0` (no YaRN) and `n_offs == 0`
(`d3d12_rope_supported`) and whose input is not in a `D3D12_Weights` buffer
(that buffer has no UAV flag, and the kernel binds the input as a UAV; an input
in `D3D12_Host` is read in place, one in another host buffer is staged). It
also refuses a `ROPE` whose input or positions already sit in a buffer that is
not host-visible, because the compute path reads them through the CPU. These
rules only see tensors that have a buffer when `supports_op` runs. Activations
do not yet; the scheduler later places every input of a d3d12 node in a buffer
type that `supports_buft` accepts, copying it if needed
(`ggml_backend_sched_buffer_supported`). The only such type that is not
host-visible, `D3D12_Weights`, holds weights, which already have their buffer
when `supports_op` runs. The compute-path asserts
(`GGML_ASSERT(ggml_backend_buffer_is_host(...))`) are therefore invariants, not
a path a model reaches. Any other `ROPE` stays on the CPU. Without the file no ROPE pipeline is created,
`supports_op` refuses every `ROPE` and the root signature keeps four
parameters. With the file, a ROPE setup failure is handled in one of two ways,
and both log `d3d12: ROPE unavailable: …` and `rope=0`. If the five-parameter root
signature cannot be created, the backend falls back to the four-parameter
signature and builds every other pipeline against it, as without the file. If
only the ROPE pipeline fails, the other pipelines have already been built
against the five-parameter signature and stay on it; the fifth parameter is
then unused. Either way the other GPU operations stay available. A failure to
create the four-parameter root signature, a matmul or a `GET_ROWS` pipeline
stops the backend, with or without the file.
With the bias ADD on as well, Q, V and K then form one split: 5 → 4 submissions per layer.
The knob is independent of `d3d12-bias-add.txt`, but without the bias ADD the
bias `ADD`s still cut the split, so measure with both.

The cos/sin table is computed on the CPU with ggml-cpu's formulas
(`d3d12_rope_cache`, a copy of `rope_yarn` / `ggml_rope_cache_init` for
`ext_factor == 0`), once per distinct set of positions and rope parameters in
a graph evaluation (q and k of a layer share it), and staged in the same
buffer as the other activations. Attention runs on the CPU between layers, so
each layer's evaluation computes it again: for a 512-token ubatch that is
about 65 thousand `sinf`/`cosf` calls per layer on the CPU (their time is not
measured separately). Keeping the table across
evaluations would need a key on the position values, not on the buffer
address, which llama.cpp reuses. The kernel (`shaders/ggml_d3d12_rope_f32.hlsl`) only
multiplies and adds, with `precise` products and no fused multiply-add. GPU
`sin`/`cos`/`pow` are not required to be bit-exact against libm, which is why
the table is not computed there; other backends (Vulkan) do compute it on the
GPU and pass llama.cpp's op-level bound. A UAV barrier fences a `ROPE` from the
dispatches before and after it, as for the bias ADD; per-dispatch and
per-layer lines report it as `op=rope`.

Checks: the host test compares the cache + multiply emulation with
`ggml_rope_ext` on ggml-cpu (NMSE ≤ 1e-7, the per-op bound of
`llama.cpp/tests/test-backend-ops.cpp`); the console selftest (`d3d12be.flag`)
runs `rope_neox` and `rope_norm` rows through the backend, direct and staged
input. A row passes when its NMSE against `ggml_rope_ext` is at most 1e-7 and
the output is finite; the gate does not require bit identity. The NMSE, max
|diff| and whether the output is bit-identical go in the `error` column. The first row (`rope_neox`, decode q) runs before any
matmul, with the staging buffer unallocated: the log line `rope cold_scratch=1`
marks it, and `bench-d3d12-selftest.sh --require-rope` fails without it. (A
`ROPE` always stages its cos/sin table, so the buffer exists before the first
dispatch; this row is the test of that claim on the console.) End-to-end parity stays a logit dump per arm
(ADR 0010). Series S console self-test at `d599486` (2026-11-24), correctness
and bit-identity only (no speed claim):
`bench/results/d3d12-selftest-d599486-rope-20261124.csv` (ROPE knob on,
`--require-rope`, GATE=PASS 34/34, all ten `rope_*` rows bit-identical).

Measured on Series X (Game designation, `long-1k`, `--gpu-layers 99`; Series S
not measured): submissions per decoded token with both knobs are Bielik 241,
Coder-3B 146, Coder-1.5B 114. The Coder models are one above "4 per layer plus `lm_head`"
because their tied `token_embd` also runs the input lookup on the GPU (4 × L +
2; Bielik has a separate `output.weight`, 4 × L + 1). With ROPE off Coder-1.5B
takes 142 (5 × 28 + 2), so ROPE removes exactly one submission per layer and
adds two dispatches per layer (Q and K): 282 → 338 dispatches per token. With
neither knob file Coder-1.5B takes 170 (6 × 28 + 2). The Series X comparisons
reported in #511 (operator-declared; `logits.flag`, every 16th prompt position
of `long-1k`, ubatch 512 and 1, all three models, A = bias ADD on, B = bias ADD
and ROPE on) matched logits byte for byte between the arms.

#### Series S projection and bias ADD segment

The opt-in projection/bias segment in #1211 was qualified on Series S for
Qwen2.5-Coder-1.5B Q4_K_M. The
[console and WARP receipts](../bench/results/2026-12-11-d3d12-add-series-s/README.md)
record the model trace, byte comparisons, paired timing and client
disconnect recovery. The segment switch remains opt-in.

#### Series S RMS_NORM and broadcast MUL segment

The opt-in RMS_NORM/MUL segment in #1215 passes the Series S numerical
and disconnect gates on Qwen2.5-Coder-1.5B Q4_K_M. The
[console receipts](../bench/results/2026-12-11-d3d12-rms-series-s/README.md)
record the decode regression with CPU activation quantization and the
additional input flushes. The segment remains disabled by default.

#### Series S direct prefill Q8 activation quantization

The [Series S receipts](../bench/results/2026-12-11-d3d12-resident-q8-series-s/README.md)
for #1217 record fewer input flushes for the direct RMS_NORM/MUL
activation, the matched prefill timing and the client disconnect tests.
The path uses the existing opt-ins.

#### Series S direct decode Q8_K activation quantization

The [Series S receipts](../bench/results/2026-12-11-d3d12-resident-q8-decode-series-s/README.md)
for #1219 record single-column logit parity, fewer decode input flushes,
paired timings and recovery from plain and tool-proposal disconnects.
The path uses the existing opt-ins.

#### Series S resident split SwiGLU

The [Series S receipts](../bench/results/2026-12-12-d3d12-swiglu-series-s/README.md)
for #1221 record ADR 0010 qualification, split SwiGLU dispatches,
paired timings and recovery from plain and tool-proposal disconnects.
The dedicated SwiGLU switch remains opt-in.

#### Series S ROPE preregistration (proposal)

Nothing here is agreed yet. The thresholds below reuse the bias ADD ones and
are a proposal for the maintainer to confirm or change before any Series S run
counts. The Series X results above are not evidence for them.

Same device, package and setup as the bias ADD preregistration above, with the
bias ADD knob (`d3d12-bias-add.txt` = `1`) set in both arms, so the only
difference is ROPE. Run `bench-d3d12-selftest.sh --require-rope` in a fresh
process with `d3d12-rope.txt` = `1`: all ten `rope_*` rows pass and the log has
`rope cold_scratch=1`. Compare logit files byte for byte with the ROPE knob
absent and set to `1`, stride 16, ubatches 512 and 1, for Qwen2.5-Coder-3B and
Qwen2.5-Coder-1.5B Q4_K_M, requiring the expected bias setting and GPU layer
count in the log.

Run 20 alternating AB/BA pairs per model with `bench-paired-knob.sh
--knob d3d12-rope.txt --value 1` and `--save-arm-logs`, A = ROPE absent,
B = ROPE on, with the `long-1k` prompt, context 2048, ubatch 512, 128
generated tokens with `--ignore-eog`, 99 GPU layers and greedy sampling, as for
the bias ADD. Both arms' boot logs must show `bias_add=1`, and `rope=0` in A,
`rope=1` in B (`--expect-a`, `--expect-b`). `paired-bench-summary.py
--profile rope` applies the bias ADD margins (decode lower bound ≥ 1.03, prefill lower bound ≥ 0.97, TTFT upper
bound ≤ 1.03, peak working set delta ≤ 32 MiB) and additionally requires, in
every pair, fewer measured decode submissions and no more measured prefill
submissions in B than in A. A speed-up that comes with equal submission counts
is not the ROPE effect and fails the profile.

There is no control model in this proposal. A control needs a model whose
placement the knob leaves unchanged, and none has been identified; the host
rules test cannot say whether LFM2.5's `ROPE` nodes are accepted. Naming one
needs a node dump first.

### Remaining cuts and the order to remove them (proposal)

A split ends at every node the backend refuses (`ggml-backend.cpp`). The node
dump of one layer (`llama-eval-callback`, host, `Q4_K_M`) gives the CPU nodes
that still close a split with the bias knob on:

| Cut               | Node                                                                    | Splits it costs per layer       |
| ----------------- | ----------------------------------------------------------------------- | ------------------------------- |
| after `[Q]`       | `ROPE` on Q                                                             | 1 (Q is separated from `[V K]`) |
| after `[V K]`     | `ROPE` on K, then `SET_ROWS` and `FLASH_ATTN_EXT` (KV cache on the CPU) | the attention boundary          |
| after `[o]`       | residual `ADD`, `RMS_NORM`, `MUL`                                       | 1                               |
| after `[gate up]` | `SWIGLU`                                                                | 1                               |
| after `[down]`    | residual `ADD`                                                          | 1, joins the next layer's norm  |

Order of work, cheapest first:

1. **`ROPE` on d3d12** (opt-in, section above). Q, V and K form one split:
   5 → 4 per layer (301 → 241 submissions per token on Bielik-4.5B). This is
   the smallest step and the template for the next ones.
2. **Elementwise ops (`RMS_NORM`+`MUL`, residual `ADD`, `SWIGLU`).** With
   these and `ROPE` the only CPU stretch in a layer is attention, so a layer is one split: `[o … down, next qkv]`, 1 per layer.
   This is the D2-fused direction named under "#310 re-attribution", a new
   decision with its own gate, and it needs a GPU q8 quantize (the CPU
   quantize costs time per submission, see `quant_ms`). The arithmetic
   contract for that quantizer is [ADR 0017](adr/0017-gpu-q8-activation-quantization.md). The host
   twin is `include/xllama/d3d12_q8_quant.h` (#1015). The kernel,
   `shaders/ggml_d3d12_quantize_q8.hlsl` (q8_0 and q8_K blobs), is checked byte
   for byte against the twin on WARP by `tests/windows/d3d12-quant`.
   `d3d12-gpu-quant.txt` = `1` turns it on, read once per process (log line
   `gpu_quant=1`; both pipelines or neither). A prefill matmul input (more than
   one column) is then quantized by a dispatch in the same submission instead
   of the CPU; decode keeps the CPU quantize, because on Series S one quantize
   dispatch adds 36–49 µs (q8_0) or about 11 µs (q8_K) to a decode submission,
   more than the CPU quantize it replaces, while a 512-column batch takes
   65–114 µs against 0.4–3 ms on the CPU
   ([selftest receipts](../bench/results/2026-12-01-d3d12-gpu-quant-selftest/README.md)).
   The dispatch is followed by one UAV
   barrier before the matmuls that read it; an input outside the backend's host
   buffer is first copied into the staging buffer. With the segment switch
   enabled, a fused RMS_NORM/MUL result in the backend's host buffer can feed
   the quantizer in the same submission. This also applies to single-column
   Q8_K activations when the direct producer is the fused pair. A UAV barrier
   orders the fused write before the quantizer reads it. CPU packing, staging
   and other producers keep their existing input flush. `quant_ms` measures CPU
   activation packing, the dispatch totals include the GPU quantizer, and
   `bench-d3d12-selftest.sh --require-gpu-quant` requires three selftest rows
   (q8_0, q8_K, q8_K staged) whose q8 bytes equal the twin. Off by default
   until a Series S selftest and a paired run pass.
3. **Attention and KV cache on the GPU.** The only way below 1 per layer. It conflicts
   with the RAM budget (`offload_kqv=false` is why FA AUTO needed the fix
   above) and is not proposed here.

A reordered graph (expanding Q, V, K before `ROPE`) would give the same 5 → 4
for every backend, but it changes llama.cpp's node order, so it would live in
`patches/`, not in this backend. The bias-free Bielik-7B is predicted to be at
5 per layer already (not measured).

Evidence for the cut analysis (node dumps, emulator reproducing 7/5 and 6/5)
is in #503.

Two fork implementations exercise different parts of the proposed elementwise
work. Chorss covers both Q8_0 and Q8_K activation packing and includes a
self-test-only RMS norm cost probe. Christopher Bearman's small-op path packs
Q8_K and dispatches RMS norm as a graph node. A comparison needs identical
input bytes from ggml-cpu, the full packed blocks (including scales and sums),
and a device graph that writes a reused activation before its next consumer.
Also run a small-op-only submission with cold scratch. These cases distinguish
arithmetic differences from buffer reuse or binding failures. Compare
per-phase submissions and wall time after numerical parity passes.
[Chorss quantizer](https://github.com/Chorss/xllama/blob/d67a8fa93758cd55ee0a4632d18b8ef943e34e95/shaders/ggml_d3d12_quantize_q8.hlsl)
· [Bearman kernels](https://github.com/christopherbearman/xllama/blob/c9e7e6c7a9735de693a3452a0d4837a083b9eb29/shaders/ggml_d3d12_ew.hlsl)
· [Branch inventory, licenses and integration decisions in #742](https://github.com/gianlucamazza/xllama/pull/742)
· [Per-commit verdicts, 2026-12-01](community-forks.md#per-commit-verdicts-2026-12-01-589-590)
