# xllama Roadmap

## Current product state

The Developer Mode source version is **1.18.0.0**. For the latest published package,
see [GitHub Releases](https://github.com/gianlucamazza/xllama/releases/latest). The package uses the
`GianlucaMazza.xllama` identity. It supports Xbox Series S and Series X.
The project measures on Series S, with independent Series X results scoped
in the [positioning guide](docs/positioning.md#series-x).
See the [release notes](docs/releases/v1.18.0.md),
[installation guide](docs/install-release.md), and [changelog](CHANGELOG.md)
for released and unreleased changes.

xllama targets local inference for games and AI assistants. The app provides
a gamepad UI and an opt-in LAN integration surface. The
[model matrix](docs/model-matrix.md) tracks catalogue status, and the
[benchmark summary](docs/benchmarks.md) holds measured performance.

## Current follow-up priorities

1. **Engineering consolidation and the next release.** The release notes describe
   changes from 1.13.0 through 1.18.0:
   [1.13](docs/releases/v1.13.0.md), [1.14](docs/releases/v1.14.0.md),
   [1.15](docs/releases/v1.15.0.md), [1.16](docs/releases/v1.16.0.md), [1.16.1](docs/releases/v1.16.1.md), [1.17](docs/releases/v1.17.0.md) and [1.18](docs/releases/v1.18.0.md). Keep the
   reproducibility, runtime and client validation work in
   [#395](https://github.com/gianlucamazza/xllama/issues/395). The
   [repeated context-shift measurements](bench/results/2026-12-30-hybrid-shifts-series-s/README.md)
   for [#725](https://github.com/gianlucamazza/xllama/issues/725) are complete.
   Open follow-ups include the speech-to-text console gates
   ([#1140](https://github.com/gianlucamazza/xllama/issues/1140)–[#1143](https://github.com/gianlucamazza/xllama/issues/1143))
   and dictation's muted-headset message
   ([#1139](https://github.com/gianlucamazza/xllama/issues/1139)), the D3D12
   segment ([#753](https://github.com/gianlucamazza/xllama/issues/753)) and
   four-column prefill campaign
   ([#778](https://github.com/gianlucamazza/xllama/issues/778)), and the
   unreachable upstream runtime repositories
   ([#646](https://github.com/gianlucamazza/xllama/issues/646)).
2. **Agent clients on the LAN API.** Done in 1.11: the tool path reasons only
   when the model does ([#659](https://github.com/gianlucamazza/xllama/pull/659)),
   a request can switch reasoning with `reasoning_effort`,
   `chat_template_kwargs.enable_thinking` or Ollama `think`
   ([#670](https://github.com/gianlucamazza/xllama/pull/670)), `lfm25-8b-a1b`
   opens at `n_ctx` 8192 ([#660](https://github.com/gianlucamazza/xllama/pull/660)),
   native Ollama `/api/chat`, `/api/generate` and `/api/ps` are served while
   the console app keeps its model
   ([#663](https://github.com/gianlucamazza/xllama/pull/663),
   [#666](https://github.com/gianlucamazza/xllama/pull/666)),
   `/api/catalog` lists the downloadable catalogue
   ([#662](https://github.com/gianlucamazza/xllama/pull/662)), and a replayed
   LFM tool call renders before its result
   ([#669](https://github.com/gianlucamazza/xllama/pull/669), issue
   [#664](https://github.com/gianlucamazza/xllama/issues/664)). Still open:
   multi-step agent runs measured on Series S at the larger context (in
   progress). Routes and residency rules are in the
   [LAN API reference](docs/api-endpoint.md).
3. **Editions.** Both editions are published. The reduced edition has been
   on the [Microsoft Store for Xbox](https://apps.microsoft.com/detail/9MVMXZJ6QTKP) since 2026-12-03 (version 1.12),
   and the Developer Mode (sideload) edition stays the full one;
   [editions.md](docs/editions.md) compares the two. Store follow-ups:
   [#971](https://github.com/gianlucamazza/xllama/issues/971) and
   [#1047](https://github.com/gianlucamazza/xllama/issues/1047) to
   [#1051](https://github.com/gianlucamazza/xllama/issues/1051). The
   [Store edition rules](docs/store-edition.md) hold the licence review, and the
   [release plan](docs/release-readiness.md) the App versus Game measurements.
   The research release still needs
   physical power and thermal evidence before a publication-grade Series S
   baseline, and matched device evidence before cross-platform claims.
   See the [research package](paper/README.md) and
   [benchmark protocol](bench/README.md).
4. **Catalogue and platform exploration.** Follow the
   [model candidates tracker](https://github.com/gianlucamazza/xllama/issues/1262),
   the [model matrix](docs/model-matrix.md), and the
   [new model types tracker](https://github.com/gianlucamazza/xllama/issues/562).
   Keep each candidate behind host smoke and console qualification. The
   llama.cpp v0.8.0 pin shipped in 1.13.0, and
   [#522](https://github.com/gianlucamazza/xllama/issues/522) is closed. The next pin is
   proposed in [#1157](https://github.com/gianlucamazza/xllama/issues/1157):
   the desk check is done, and nothing is bumped without the owner's approval. The owner approved a
   post-M0 evaluation. Selecting a revision and running the full-catalogue
   regression need a separate PR. M1 also requires its own approval and
   either a landed pin bump or an explicit deferral.
5. **Vendor lifecycle.** Follow
   [#85](https://github.com/gianlucamazza/xllama/issues/85) and the
   [vendor lifecycle plan](docs/vendor-lifecycle-plan.md) for the patched
   runtime rebuild, package qualification, and retirement gates. Track upstream
   source availability and verified mirrors in
   [#646](https://github.com/gianlucamazza/xllama/issues/646). Keep
   [DirectML routing](docs/uwp-constraints.md#5-directml-works-on-gpu-headless-but-loses-to-cpu-on-small-models)
   policy changes tied to the measured workload and the product decision.
   Widening the on-device training filter is no longer blocked by the runtime
   for dense attention (the engine's gradient reaches every block on v0.8.0,
   checked in CI); it waits on the same check for the hybrid models the app
   trains and on a quality measurement. See the
   [training architecture](docs/training-architecture.md).

## Hardware-aware performance engineering

[Program #694](https://github.com/gianlucamazza/xllama/issues/694) coordinates the [performance report and host measurements](docs/research/gpu-acceleration-report.md), [hardware matrix](docs/research/gpu-acceleration-baseline.md), [technology decisions](docs/phase15-re-opt.md), and [benchmark methodology](bench/README.md). The numbered phases below organize evidence; each owner retains its approval and numerical gates. The report holds the program's [benchmark coverage](docs/research/gpu-acceleration-report.md#benchmark-coverage).

| Phase                     | Prerequisite / owner                                                                                                                                 | Deliverable and acceptance                                                                                                                                                                                                                                                                                 |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0. Discovery and baseline | Fixed source, model, package, OS, designation and device receipt. #395, #421, #422, #686.                                                            | Trace the timed intervals end to end. Reproduce archived baselines and classify evidence by host, operator/device, replay and hypothesis. Preserve null, refused and failed runs.                                                                                                                          |
| 1. Runtime efficiency     | Attributable phase trace, CPU reference and fail-closed measurements. #421, #703, #882.                                                              | Separate model open and prefill. Account for timed and untimed GPU work. Evaluate one dispatch/barrier/residency change per paired campaign with numerical, cleanup and reset checks.                                                                                                                      |
| 2. Memory and storage     | Session admission and current per-process budgets. #479 → #480 → #481; proposed research #536.                                                       | Test simultaneous requests, model swap, context growth, cancellation, allocation refusal and a subsequent successful session. Keep Reader/cache bounded; require native resident/streamed logits before target-device acceptance. Use A2/B512 fixed-trace controls, then separate CPU and GPU device runs. |
| 3. Modern inference       | Exact pin/patch review, tokenizer and architecture support, sufficient admitted memory. #522–#526, #589, #590.                                       | Rank changes per workload. Compare source/reference logits, generation, draft acceptance, quality and resource cost. Include open chat and repetitive code in decoding decisions. Reject an optimization on a failed declared cell.                                                                        |
| 4. Adaptive execution     | Measured profiles, deterministic defaults, manual precedence and a bounded search. [#704](https://github.com/gianlucamazza/xllama/issues/704), #422. | Compare threads, ubatch, layers and supported KV types on representative and hold-out prompts. Version results by device/driver/designation, package, model and budget. Exercise expired/unsupported profile and memory-pressure fallback.                                                                 |
| 5. Distributed research   | [#687](https://github.com/gianlucamazza/xllama/issues/687) and #688–#691.                                                                            | Compare independent replicas first. Then assess link costs, partition capacity, numerical equivalence and node loss on an opt-in testbed. Report single-request latency, throughput at concurrency and largest admitted model separately.                                                                  |
| 6. Consolidation          | Candidate tests, exact Linux/Windows build status, independent review and target-device receipts. #395, #421, #422.                                  | Archive matched A/A noise and A/B effect, publish missing counters, restore defaults, and qualify each SKU. Keep fork credit and local patch exit conditions. Maintainer review governs any merge, release or promotion.                                                                                   |

## Xbox GPU acceleration program

The GGUF D3D12 work is tracked by the issues named in each row. GPU M1–M6 below are qualification stages, not GitHub milestones: an issue sits in the release milestone it targets, or in `backlog`. [#694](https://github.com/gianlucamazza/xllama/issues/694) coordinates the program with #395. Ship decisions apply to an identified model, quantization, context, package, designation and device. The ONNX path continues to use ORT and DirectML.

| Stage                                   | Technical owner and first dependency                                                                                                                                                                                                                                                                                                                                                                                                          | Evidence needed for the decision                                                                                                                                                                                                                                                               |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| M1 · GPU runtime foundations (P0)       | Fence and resource ownership is done ([#714](https://github.com/gianlucamazza/xllama/issues/714), closed; [design record](docs/superpowers/plans/2026-11-30-d3d12-submission-protocol.md)). Open: [#421](https://github.com/gianlucamazza/xllama/issues/421) for capability and timing attribution, [#882](https://github.com/gianlucamazza/xllama/issues/882) and [#941](https://github.com/gianlucamazza/xllama/issues/941).                | Distinguish accepted markers, live rejected signals and device removal. Exercise an exact Windows queue, then the package on each console. Keep every submitted resource live until completion or confirmed removal. Record actual adapter features, submission counts and timestamp coverage. |
| M2 · GPU graph residency (P0)           | [#753](https://github.com/gianlucamazza/xllama/issues/753) owns the first measured contiguous segment. [#589](https://github.com/gianlucamazza/xllama/issues/589) and [#590](https://github.com/gianlucamazza/xllama/issues/590) own community provenance ([verdicts](docs/community-forks.md#per-commit-verdicts-2026-12-01-589-590)). The GPU q8 quantize follows the accepted [ADR 0017](docs/adr/0017-gpu-q8-activation-quantization.md). | Use the [operator coverage matrix](docs/gguf-gpu-decode.md#ggml-operator-coverage) to choose an observed boundary. Prove cache ownership across strided views and overlapping writes, CPU/GPU parity, and the change in submissions with the same token trajectory.                            |
| M3 · RDNA 2 kernel optimization (P0/P1) | #421, with a qualifying M1 trace and reference kernel. Prefill GEMM is [#778](https://github.com/gianlucamazza/xllama/issues/778), the largest measured gap ([December 1 checkpoint](docs/research/gpu-acceleration-report.md#time-budget-per-token-from-committed-receipts)).                                                                                                                                                                | Evaluate quantized GEMV and prefill GEMM separately. Record per-format/shape dispatch, scratch and bandwidth. The single-column control and the unsuccessful four-column LFM cells remain in the [paired campaign](docs/research/evidence/2026-11-16-c4-performance/README.md).                |
| M4 · GPU attention and memory (P1)      | [#754](https://github.com/gianlucamazza/xllama/issues/754) uses M1/M2, #589 and memory admission.                                                                                                                                                                                                                                                                                                                                             | One opt-in LFM2.5 GQA shape with F16 KV at context 2048 passed the [Series S qualification](docs/research/gpu-acceleration-report.md#reconciliation). The Series X run for this configuration remains open. Q8 KV, sliding windows and other attention shapes require separate qualification.  |
| M5 · GPU out-of-core MoE                | [Out-of-core plan](https://github.com/gianlucamazza/xllama/issues/536) and #479 → #480 → [#481](https://github.com/gianlucamazza/xllama/issues/481).                                                                                                                                                                                                                                                                                          | Portable leases, native CPU integration and streamed logits precede integrated Xbox CPU acceptance. GPU expert compute needs its own MUL_MAT_ID dispatch, residency, eviction, byte and timing evidence. The CPU track proceeds independently of GPU staging.                                  |
| M6 · Xbox GPU production readiness      | [#422](https://github.com/gianlucamazza/xllama/issues/422) and [#704](https://github.com/gianlucamazza/xllama/issues/704) after numerical and memory gates.                                                                                                                                                                                                                                                                                   | Bind the signed package and device receipt, test UI/LAN cancellation, model switch and recovery, then perform matched cold/warm S and X trials. Keep Windows and external Series X observations identifiable. Record the CPU, GPU or hybrid route qualified by each cell.                      |

The [hardware matrix](docs/research/gpu-acceleration-baseline.md) distinguishes nominal silicon figures from UWP observations. The [benchmark protocol](bench/README.md) and [ADR 0010](docs/adr/0010-logit-parity-reference-spread.md) define the paired and teacher-forced gates. Freeze the comparison before collecting a candidate arm. Stop on incomplete captures, non-finite output, memory refusal, or a failed preregistered cell and retain the raw outcome.

## Optional SSD MoE contribution

The [MoE engineering program](docs/superpowers/plans/2026-11-24-moe-engineering-program.md)
owns sequence and gates. M0 is the approved execution slice. M2 remains the
contributor-led track in [#479](https://github.com/gianlucamazza/xllama/issues/479)
through [#481](https://github.com/gianlucamazza/xllama/issues/481). The
[readiness report](docs/research/moe-upstream-readiness.md) holds the
revision-specific evidence and prerequisites. The portable Reader, cache and lease
candidate for #479 merged in
[#668](https://github.com/gianlucamazza/xllama/pull/668). The
native CPU path of [#480](https://github.com/gianlucamazza/xllama/issues/480)
passed
[full-checkpoint 8B parity on the host](docs/research/evidence/2026-12-22-moe-8b-host-parity/README.md) and
[24B parity on the host](docs/research/evidence/2026-12-28-moe-24b-host-parity/README.md).
The [four-worker follow-up](docs/research/evidence/2026-12-30-moe-four-worker-parity/README.md)
checks both cache profiles per checkpoint. The optional provider can check a
[process memory projection](docs/architecture.md#streamed-cpu-memory-admission)
from supplied estimates. The [Series S CPU smoke](docs/research/moe-upstream-readiness.md#m25-reader-evidence)
passed at both cache sizes with live quota checks. The [two-turn probe](docs/research/evidence/2026-12-31-moe-turns-series-s/README.md)
completed after Stop between turns. The [8B prefix comparison](docs/research/evidence/2026-12-31-moe-prefix-series-s/README.md)
located the first different choice from Linux at step 90 of the second turn.
The [Linux kernel controls](docs/research/evidence/2026-12-31-moe-layers-series-s/README.md)
reproduced the Series S expert selections on prefill and both greedy sequences.
The [8B decode probe](docs/research/evidence/2026-12-31-moe-decode-series-s/README.md)
isolated a router rounding difference and verified a fresh open after
two injected graph aborts. The [late decode follow-up](docs/research/evidence/2026-12-31-moe-decode-series-s/late.md)
reproduced both turns on a diagnostic Linux build, including full output
rows. Broader CPU parity remains open.
Windows covered last-owner drain and host tests cover
[idle handoff](docs/adr/0020-streamed-session-ownership.md#implemented-subset).
Interactive cancellation, worker shutdown and pressure recovery remain open in #481. The [resident GPU operator](docs/research/evidence/2026-12-30-moe-gpu-series-s/README.md) passed its isolated checks. Streamed GPU acceptance is separate. Catalogue admission keeps
its own gate in [#273](https://github.com/gianlucamazza/xllama/issues/273).
The out-of-core plan in [#536](https://github.com/gianlucamazza/xllama/issues/536)
is proposed research. Candidate architectures for the streamed CPU research path are
qualified one at a time: Qwen3 and Qwen3-Coder 30B low-bit GGUF
([#720](https://github.com/gianlucamazza/xllama/issues/720)), DeepSeek-V2-Lite
expert layout and MLA cache
([#721](https://github.com/gianlucamazza/xllama/issues/721)), and the Xbox
storage paths for multi-file models
([#722](https://github.com/gianlucamazza/xllama/issues/722)).

## Definition of done

Runtime changes require host tests, the relevant Windows CI builds, and
on-console validation for hardware-specific behavior. Store measured evidence
under `bench/results/` and update the owning document listed in the
[documentation index](docs/README.md). Merge through the
[main branch ruleset](docs/adr/0002-main-branch-governance.md).

The [historical roadmap](https://github.com/gianlucamazza/xllama/blob/0432640904fcace3d7649455f29dded87a814153/ROADMAP.md)
preserves earlier phase checklists and decisions.
