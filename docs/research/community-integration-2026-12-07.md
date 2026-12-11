# Community integration assessment, 2026-12-07

A dated desk review of what the public forks added after the [2026-12-01 per-commit verdicts](../community-forks.md#per-commit-verdicts-2026-12-01-589-590), and what the smallest verifiable next steps are. Compared against upstream [e07c1c2](https://github.com/gianlucamazza/xllama/commit/e07c1c249ff024c58b8a566b740e9a2fe4837f28). Only Git objects, upstream documents and upstream issues were read. Nothing from a fork was built or run (`NOT_RUN`), and the `llama.cpp` submodule was not checked out, so statements about the pin's RPC sources are the forks' claims. This page proposes; it changes no verdict owned by an issue, an ADR or the [MoE plan of record](../superpowers/plans/2026-11-24-moe-engineering-program.md). Fork verdicts stay in [community-forks.md](../community-forks.md).

Labels: **VERIFIED** was read in a diff, file or issue. **CLAIM** is contributor text or a stored fork receipt, not reproduced. **HYPOTHESIS** is this review's reading. A missing measurement is N/D.

## Fork state

| Fork                                                                            | Tip reviewed                                            | Since 2026-12-01                                                                                                        |
| ------------------------------------------------------------------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| [Chorss](https://github.com/Chorss/xllama)                                      | `main` `e07c1c2`                                        | `main` equals upstream. The `feat/d3d12-*` branches are no longer advertised; the pinned `d67a8fa` stays the reference. |
| [christopherbearman](https://github.com/christopherbearman/xllama)              | `main` `96d31a7`                                        | Unchanged.                                                                                                              |
| [bjoern2088](https://github.com/bjoern2088/xllama)                              | `jarvis-fast` `6b55903`                                 | Unchanged.                                                                                                              |
| [Sco-a](https://github.com/Sco-a/xllama)                                        | `feat/ones-gpu-vision-cols2` `097a19e`, debug `b760224` | 86 commits after `6db2f2d9`, plus 10 on `debug/norm-weight-path`. See [Sco-a](#sco-a-fused-norm-and-split-ownership).   |
| [vetax-by](https://github.com/vetax-by/xllama)                                  | `build/operand-default-e2e-8dc06205` `1bd75f3`          | Diagnostic commits after `9b15591` on the build and probe branches. See [vetax-by](#vetax-by-operand-diagnostics).      |
| [raze-raptor](https://github.com/raze-raptor/xllama)                            | four `claude/*` branches on `e07c1c2`                   | New fork, created 2026-12-06. See [raze-raptor](#raze-raptor-rpc-research-and-lan-token).                               |
| [ChristopheCONIGLIO/xAIstudio](https://github.com/ChristopheCONIGLIO/xAIstudio) | `main` `a3ba18d`                                        | New derived fork, 125 ahead of `d2edbcc`. A product and UI fork; its `src/bridge` changes port upstream's own features. |

The `LICENSE` blob is byte-identical to upstream's MIT file on Sco-a, vetax-by, raze-raptor, christopherbearman, bjoern2088 and xAIstudio. An import is MIT to MIT with credit in [CONTRIBUTORS.md](../../CONTRIBUTORS.md).

## Sco-a: fused norm and split ownership

The delta adds RMSNorm+MUL fusion (`4397d649`), ADD+RMSNorm fusion (`fb868044`), split-K and GQA flash attention, a KV device heap (`patches/0011-kv-cache-device-buft.patch` in the fork), a GPU greedy argmax (`bdc4eb1d`), a Q6_K repack and raw-F32 (`F32X`) activation matmuls as a default on Xbox One S. It adds no `bench/results/` row, raw log or device receipt. Its figures are prose in the fork's own documents.

**Why single kernels passed and the model graph failed (VERIFIED from [`52d62269`](https://github.com/Sco-a/xllama/commit/52d622694f934138cf1a4a1d895106c2efe3436d); the mechanism is the contributor's CLAIM in that commit message).** The matcher paired nodes through `src[]` pointers and did not check that the partner node is in the D3D12 split. Ownership was inferred from buffer type.

- Norm on the CPU, MUL on D3D12: the MUL was skipped, and the fused dispatch is only emitted when the collector reaches the norm. Nothing applied the weight.
- ADD on the CPU, norm on D3D12: the CPU ADD had written the sum in place over `src[0]`. The fused shader read that input and added the residual again.
- The selftests dispatch one kernel each and never reach the split-level matcher.

The fix is two membership checks against the split's node list. The contributor's earlier theories (allocator aliasing of the broadcast output, a CPU write not visible to the GPU) did not hold, and their workarounds are still on the tip.

Residual hazards (HYPOTHESIS): the consumer checks still scan only the split's own nodes, so a consumer of the norm in another split would read a tensor that is never written. The shader's `Y` can alias `B` and `SUM` aliases `X` in one dispatch, and no test pins that as safe.

**What this means on `main`.** `main` has no fusion, so it is not exposed. `D3d12QuantCache::note_write` / `needs_flush` ([`d3d12_quant_cache.h`](../../include/xllama/d3d12_quant_cache.h)) orders writes within one submission and would not catch this: the missing or duplicated work is in another backend's split, so there is no write to note. No current test catches it either. The closest are the allocator-reuse doctest in `tests/test_ggml_d3d12.cpp` and `tests/windows/d3d12-graph-ownership`.

**Arithmetic.** The fork's fused norm is a tolerance contract: 128 strided float32 partial sums, then `rsqrt`, with the product in one expression. ggml-cpu accumulates in order and uses `1/sqrtf`. Parity against ggml-cpu is N/D. That differs from the byte identity of [ADR 0017](../adr/0017-gpu-q8-activation-quantization.md), which covers q8 quantization only.

**Proposed disposition.** RESEARCH-INPUT for [#753](https://github.com/gianlucamazza/xllama/issues/753): the rule "pair only nodes this split dispatches", the single-shader layout with a dual write of the sum, and the `bcast_inplace` selftest signature. NOT-TAKEN: buffer type as an ownership proxy, a blanket UAV barrier in place of write tracking, `F32X` as a default, the raw-pointer PSO cache, and the earlier verdicts on Pithos and the global AVX2 removal. Split-K flash attention and the KV device heap are RESEARCH-INPUT for [#754](https://github.com/gianlucamazza/xllama/issues/754). GPU argmax has no owner issue and no measured gain; this review proposes none.

## vetax-by: operand diagnostics

`main` holds only the portable foundation of [#668](https://github.com/gianlucamazza/xllama/pull/668): [`moe_expert_cache.h`](../../include/xllama/moe_expert_cache.h) and [`moe_streaming.h`](../../include/xllama/moe_streaming.h), with their tests. There is no loader or `MUL_MAT_ID` patch under `patches/`, no Windows reader, no session path and no D3D12 `MUL_MAT_ID`.

The commits after `9b15591` are diagnostics (VERIFIED):

- `61f94b88`: `io_known` / `io_consumer` timing hooks in the CPU `MUL_MAT_ID` path, and `selected_cpu_dot`, so both arms run the same `vec_dot` on the held lease.
- `1b88fd5b`: captures survive llama graph reuse.
- `15d4a47f`, `f9d120fd`: a `CreateFile2` sharing probe run from a replaced `build-linux.yml`. Its result is not stored (N/D).
- `1401ef41`, `1bd75f35`: an operand intervention harness that carries about 16k lines of patched llama.cpp files.

The L34/L2 drift it investigates compares the CPU with the hybrid GPU selected-expert path, not streamed with resident. The contributor reports a 13-ULP difference on one row with identical inputs and no located cause (CLAIM). Streamed-versus-resident logits are N/D.

Every I/O figure on either side is **logical**: bytes returned by a buffered reader. Physical SSD bytes and latency are N/D, and the share of the application limit taken by the OS file cache is unmeasured.

**Proposed disposition.** The Reader, cache and lease are INTEGRATED (#668). The native provider and the acquire-on-thread-0, release-after-barrier shape are the reference for a clean `patches/` entry under [#480](https://github.com/gianlucamazza/xllama/issues/480). `selected_cpu_dot` and the route-before-acquire hook are RESEARCH-INPUT as test and trace ideas. The operand harness, worker reuse and the GPU bridge are RESEARCH-INPUT only. NOT-TAKEN: vendored llama.cpp postimages, the signing lanes and the workflow replacement.

## raze-raptor: RPC research and LAN token

Eleven of the fork's branches hold only commits authored by the upstream maintainer or by agent sessions, dated before the fork existed (VERIFIED by author and date; that each is squashed into `main` was not proven). The new work is four `claude/*` branches on `e07c1c2`:

| Branch                            | Content (VERIFIED)                                                                                                                                                                                             | Evidence                                          |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `claude/serene-galileo-m7dzdj`    | Six pages under `docs/research/distributed/`, three llama.cpp patches in `patches/experimental/` that the build does not apply, RPC simulation and fault-probe scripts, a placement model with 7 Python tests. | Host JSON receipts marked `"simulated": true`.    |
| `claude/admiring-edison-ckizad`   | LAN API bearer token (`api_auth.h`, `api_auth.cpp`, `uwp/api-server.cpp`) with `tests/test_api_auth.cpp`; a Python "appliance" gateway; a 142-task evaluation.                                                 | One host smoke bundle. UWP side not compiled.     |
| `claude/practical-babbage-zl46xq` | Research and scripts for a third-party Tiger Lake node, with an AVX-512 VNNI kernel patch.                                                                                                                     | None. Its README says nothing ran on the machine. |
| `claude/sleepy-hypatia-c4hr78`    | A long-context note and a KV memory calculator.                                                                                                                                                                | Calculator tables only.                           |

The design stays inside llama.cpp's RPC backend and adds no protocol or engine, which agrees with [ADR 0013](../adr/0013-upstream-rpc-and-placement.md). Its patches add a worker memory budget, a sticky failed dispatcher, socket deadlines and `llama_decode` returning an error on a lost worker. Its stated limits: a process-wide failure counter, zeroed outputs on failure, an unbounded Windows `connect`, and a server loop with no stop handle.

Differences from the program's sequence:

- [ADR 0012](../adr/0012-distributed-scope-and-coordinator.md) and [#687](https://github.com/gianlucamazza/xllama/issues/687) put DC-1 ([#688](https://github.com/gianlucamazza/xllama/issues/688)) first. The fork designs a multi-node stage directly.
- [#690](https://github.com/gianlucamazza/xllama/issues/690) says no pin update. The fork carries llama.cpp patches.
- [ADR 0014](../adr/0014-distributed-transport-and-failure.md) contains a crashing RPC client in a disposable process. The fork recovers in process.
- [#691](https://github.com/gianlucamazza/xllama/issues/691) asks for teacher-forced logit rows with frozen hashes. The fork uses `llama-perplexity` KLD.

The pages also name a personal homelab and carry a private-LAN example address, which an import would have to remove. Every figure is host-only; all console values are N/D.

**Proposed disposition.** The RPC inventory at the current pin is RESEARCH-INPUT for #690, to be re-run by upstream. The budget and recovery patches are RESEARCH-INPUT and, if they hold, candidates for llama.cpp under [ADR 0011](../adr/0011-standard-first-and-upstream-first.md). The placement script overlaps `scripts/model-distributed-inference.py` and belongs merged into it. The bearer token is RESEARCH-INPUT for [#968](https://github.com/gianlucamazza/xllama/issues/968). The Tiger Lake material is NOT-TAKEN (third-party hardware, nothing measured).

## Overlap

| Area                 | Implementations                                                   | Proposed resolution                                                     |
| -------------------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Small ops and norm   | Chorss (bit-exact), Bearman (tolerance), Sco-a (tolerance, fused) | One implementation under #753, after the arithmetic contract is chosen. |
| GPU q8 quantize      | Chorss identity, Bearman ±1                                       | Decided by ADR 0017: identity.                                          |
| Flash attention      | Bearman `99581b3`, Sco-a by address and split-K                   | One bounded shape under #754, after #753.                               |
| Multi-column prefill | `main` `_c4`, Bearman 8-column tile, Sco-a `cols2` and GEMM       | Run the frozen E3 campaign before adding a variant.                     |
| Expert cache         | vetax-by `ua50`, `main` #668                                      | `main`: it has the tests and the 32-byte alignment.                     |
| Placement model      | raze-raptor script, `main` `model-distributed-inference.py`       | Merge into the `main` script.                                           |
| RPC failure handling | raze-raptor in-process recovery, ADR 0014 disposable process      | An ADR decision.                                                        |

## Proposed sequence

Each row is independently verifiable. Thresholds already owned by an issue or a frozen manifest are linked, not restated.

| #    | Task                                                                                                                  | Depends on       | Acceptance                                                                                                                                                                            |
| ---- | --------------------------------------------------------------------------------------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0-1 | Run the frozen [E3 campaign](evidence/2026-12-03-e3-c4-q4_0-campaign/) for #778. No code.                             | A console slot   | The manifest's margins and its Coder-3B identity control.                                                                                                                             |
| P0-2 | A fusion planner as a pure function in a WinRT-free header, with a host doctest.                                      | —                | On a `ggml_gallocr` graph where `add->data == a->data`: no pairing when the partner node, or any consumer of the norm or the sum, is outside the split.                               |
| P0-3 | WARP arms on the #753 segment fixture that force RMS_NORM, then ADD, onto ggml-cpu while the neighbour stays claimed. | P0-2, #1144      | Output equals the all-CPU arm. The failures to detect: `attn_norm == rms_norm(x)`, and a norm of `a + 2b`.                                                                            |
| P0-4 | Decide the norm arithmetic contract.                                                                                  | —                | An ADR names the reference function, the build flags, and identity or a stated tolerance with the DAZ/FTZ wording of #757.                                                            |
| P0-5 | RMS_NORM+MUL behind the segment knob (#753 E2).                                                                       | P0-2, P0-3, P0-4 | #753's preregistered E2 criteria, with a Series S receipt under `bench/results/` and a knob-off run that is byte-identical.                                                           |
| P1-1 | MoE M2.2 (#480): a `patches/` hook that routes external `MUL_MAT_ID` through `MoeExpertCache`.                        | —                | Streamed equals resident, byte for byte, on fixture GGUFs at 2 and N slots with 1 and 2 threads. A short read, an I/O error and a file identity change refuse with no published slot. |
| P1-2 | Reproduce the RPC loopback run at the current pin (#690) with #691's frozen logit rows.                               | —                | Run from a clean checkout; parity against the single-node rows.                                                                                                                       |
| P1-3 | LAN bearer token (#968).                                                                                              | —                | Host tests pass and `build-uwp` compiles it.                                                                                                                                          |
| P2-1 | Flash attention for one F16-KV shape (#754).                                                                          | P0-5             | #754's criteria: host emulation equal to ggml-cpu, memory accounting, ADR 0010.                                                                                                       |
| P2-2 | Q8_0 `GET_ROWS` (Sco-a `a832813`).                                                                                    | —                | A bit-for-bit doctest, as for the Q6_K case.                                                                                                                                          |
| P2-3 | Bring the #778 body in line with the document ([below](#document-drift-found)).                                       | —                | The issue and the document give the same gate states.                                                                                                                                 |

Hardware acceptance for a promoted GPU change is a Series S run of the CI MSVC package: knob off byte-identical, the selftest receipt stored, then a paired AB/BA campaign reporting prefill, decode, TTFT, peak memory, and submissions and dispatches per token. A MoE run adds hit rate by request and by byte, logical bytes, and physical bytes and latency from an unbuffered reader or device counters. Series X has no project console ([#422](https://github.com/gianlucamazza/xllama/issues/422)); until an external operator runs the [acceptance protocol](../console-validation-runbook.md#independent-series-x-acceptance-374), it is N/D.

## Proposed ADR changes

- **A new ADR, or an extension of ADR 0017, for elementwise and fused operators.** Ownership is by node and split membership, never by buffer type. The [proposed RMS_NORM arithmetic contract](../adr/0019-d3d12-rms-norm-arithmetic.md) covers P0-4.
- **ADR 0013.** Record the pin under review; `docs/upstream.md` reviewed RPC at `d812350`.
- **ADR 0014.** Decide between in-process client recovery and the disposable process.
- **[ADR 0015](../adr/0015-distributed-experts-and-ssd.md).** Define logical and physical I/O, and require physical figures for an SSD claim.

## Document drift found

The body of #778 still lists Gate A on the restored kernels as "to be repeated" and the amended ADR 0010 control as `NOT_RUN`. [gguf-gpu-decode.md](../gguf-gpu-decode.md) records both as passed, on packages 1.11.1.2822 and 1.12.0.3230, with only the paired campaign `NOT_RUN`. The issue body is the stale side.
