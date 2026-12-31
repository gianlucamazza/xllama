# MoE upstream readiness — maintainer preparation, 2026-11-16

Status: **8B resident CPU reference recorded; independent console reproduction of the fork's CPU stage done on a project Series S (2026-11-16); full-checkpoint 8B and 24B parity passed on the host. Upstream console and GPU acceptance remain pending**. Trackers: [#479](https://github.com/gianlucamazza/xllama/issues/479), [#480](https://github.com/gianlucamazza/xllama/issues/480), [#481](https://github.com/gianlucamazza/xllama/issues/481). The proposed PR boundaries are in [#482](https://github.com/gianlucamazza/xllama/pull/482).

## Current stage and documentation ownership

Preparation is published for review in [PR #483](https://github.com/gianlucamazza/xllama/pull/483).
The planning and preparation PRs are separate from all four implementation PRs.
Completed preparation below describes work actually checked; it is not a merge,
release or device-acceptance claim.

| Work item                                               | Current state                                                                                                                                                                                                                                          | Next gate                                                                                                                            |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| Source review, cache harness and comparison-tool checks | Verified preparation; published for review                                                                                                                                                                                                             | Review/merge preparation independently of runtime changes                                                                            |
| Numerical campaign and CPU input analysis               | 8B passed on the host, 48 of 48 pairs ([evidence](evidence/2026-12-22-moe-8b-host-parity/README.md)); 24B passed on the host, 48 of 48 pairs ([evidence](evidence/2026-12-28-moe-24b-host-parity/README.md))                                           | Console, Windows and GPU stages (#481)                                                                                               |
| PR 1 / #479: cache contribution                         | Portable candidate merged in [#668](https://github.com/gianlucamazza/xllama/pull/668) (`934ddcee`); #479 open for acceptance                                                                                                                           | [M2.1](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track) acceptance |
| PR 2 / #480: native CPU integration                     | Optional `patches/moe` CPU expert-stream buffer, `MoeExpertStream` provider and fixture parity merged in [#1265](https://github.com/gianlucamazza/xllama/pull/1265) and [#1271](https://github.com/gianlucamazza/xllama/pull/1271) (M2.2), default OFF | Live memory estimates, SessionHub and console integration in #481                                                                    |
| Independent fork console reproduction                   | Done for the CPU stage, 2026-11-16: A2 and B512 match the fork's report ([evidence](evidence/2026-11-16-moe-24b-console/README.md))                                                                                                                    | Repeat on the upstream PR 3 package; the run used a test build of the fork's patch route                                             |
| PR 3 / #481 CPU stage: upstream console acceptance      | [Headless CPU smoke](#m25-reader-evidence) passed on Series S. Interactive integration pending                                                                                                                                                         | Complete native integration, Windows build and package-bound console lifecycle checks                                                |
| PR 4 / #481 GPU stage: selected-expert correctness      | [Resident operator](evidence/2026-12-30-moe-gpu-series-s/README.md) passed on Series S. Streamed graph pending                                                                                                                                         | Console identity/dispatch, primitive/model numerical proof and resource closure before benchmarks                                    |

The [roadmap](../../ROADMAP.md#optional-ssd-moe-contribution)
links this state instead of duplicating measurements. The original
[SSD assessment and its dated addendum](../ssd-inference-assessment.md#6-contribution-update-2026-11-16)
separate historical conclusions from the newer contribution. Numerical inputs and
missing bindings remain owned by the prepared campaign; test receipts retain the
source revision actually checked.

When a stage changes, update this table, its tracker (#479/#480/#481), and the
corresponding roadmap summary in the same implementation PR. Complete a runtime
stage only after its implementation has merged and its stated validation gates
are evidenced. Retain original failed/pending records; add dated outcomes rather
than rewriting them. Update `docs/model-matrix.md` only if catalogue admission is
actually proposed, using its existing product gates.

The [four-worker campaign](evidence/2026-12-30-moe-four-worker-parity/README.md) repeats the full-checkpoint comparisons with both batch and decode set to four threads. The linked report also records the separate cache sanitizer checks.

## Supported scope of the optional CPU path

The Linux `linux-moe` harness streams routed matrices for CPU `MUL_MAT_ID`. Shared and non-routed weights stay resident. The [provider](../../src/bridge/moe_expert_stream.cpp) requires a single GGUF, a known routing layout and contiguous expert-major F32, Q4_K or Q6_K slices. It rejects split files, unrecognized architectures, unrouted expert tensors and unsupported types or packing. The [optional process projection](../architecture.md#streamed-cpu-memory-admission) checks caller-supplied bounds before cache allocation. The historical parity captures supplied no process projection. Neither a cache budget nor host parity establishes console fit.

The captures exercise prefill and teacher-forced decode in a fresh context per case. They offer no tool calls, cross-turn KV or recurrent state reuse, snapshot restore, LoRA adapters, training, GPU controls or expert offload. There is no streamed session in SessionHub, the LAN API or the shipping UWP package. A read failure or cancellation fails that decode. Recovery tests use a fresh context. The harness has no automatic fallback to resident execution.

## Maintainer handoff and component gates (2026-11-27)

Base `7c2e26692cad5e46a86cde2a0135c3210482ff62`, llama.cpp `d81235049384534c167caea52b85a694f6103d14`. Stan (Vetax) accepted a maintainer draft in [#479](https://github.com/gianlucamazza/xllama/issues/479#issuecomment-7223908633) and [Discussion #435](https://github.com/gianlucamazza/xllama/discussions/435#discussioncomment-19956887). No competing upstream PR was found. The November 24 clean-room rule still applies. This candidate independently implements the published Reader/cache/lease contract using xLlama's existing routed roles and ggml's pinned layout functions. The historical contributor revision below identifies the design provenance. No fork source, patch or extracted header was imported, inspected by the implementer or executed for this candidate. The handoff settles authorship of the draft. Contract acceptance and merge remain maintainer decisions. The table records branch evidence only; each milestone's gate and acceptance live in the [plan of record](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track).

| Component                                          | Branch implementation and evidence                                                                                                                                                          | Plan milestone                                                                                                                  |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Reader, slice identity and layout                  | One immutable reader/file per cache, copied tensor table, validated dense packed expert extent. In-memory reader tests.                                                                     | [M2.1, M2.5](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track) |
| Cache, budget and lease                            | Deterministic pinned-entry exclusion, fixed arena, synchronous destination, move-only lifetime. Host failure injection.                                                                     | [M2.1](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track)       |
| Native provider and GGUF loader                    | Upstream has role and checkpoint helpers. Product allocation has no streaming provider.                                                                                                     | [M2.2](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track)       |
| CPU MUL_MAT_ID and workers                         | Portable tests exercise read ownership only. Existing ggml owns router IDs, weighting, bias, shared tensors and accumulation.                                                               | [M2.2](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track)       |
| Observability                                      | Request and byte hits, logical Reader bytes and evictions. No device I/O or peak-memory measurement.                                                                                        | [M2.2](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track)       |
| Real 8B and 24B parity                             | 8B passed on the host ([evidence](evidence/2026-12-22-moe-8b-host-parity/README.md)). 24B passed on the host on 2026-12-28 ([evidence](evidence/2026-12-28-moe-24b-host-parity/README.md)). | [M2.3, M2.4](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track) |
| Windows I/O, admission, session and CPU activation | Historical fork packages only. Held-file identity, overlap completion, total live allocations, SessionHub/writer ownership and stop/drain await native integration.                         | [M2.5](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track)       |
| GPU                                                | Prior matched run reported divergent expert ordering despite equal biases. Primitive checks did not establish graph parity.                                                                 | [M2.6](../superpowers/plans/2026-11-24-moe-engineering-program.md#m2--streamed-expert-foundation-existing-parallel-track)       |

The original host tests on `63ff1db` used Debian x86-64, GCC 14.2, the Debug CPU build, AVX2 and doctest 2.4.11. The registered tests cover the final shared lease during eviction, move/reset, detached cache owner, LRU, mixed quantizations, overflow, exact and one-byte-short budgets, failed/cancelled reads and recovery. The isolated allocation test rejects each construction allocation in turn and forbids allocations during hits and eviction. Removing the pinned-slot exclusion in a temporary sensitivity control fails the held-lease test. The focused GCC ASan/UBSan run used leak detection disabled; leak-enabled execution failed at LeakSanitizer shutdown under tracing. Windows I/O, native worker barriers and numerical parity are NOT_RUN for this portable change.

The registered one-slot test repeats [Vetax's paused-worker check](https://github.com/gianlucamazza/xllama/pull/668#issuecomment-7227442517). A worker borrows a pointer from a coordinator-held lease and pauses before its last read. The coordinator releases an alias and requests a different expert. The test checks the Reader call count, the final byte, and the slot address on reuse after the join and final release. A temporary build allowing eviction of a pinned slot made a second Reader call and changed the worker's final byte from 31 to 63. Native dispatch, cancellation and post-dispatch failure remain separate #480 tests.

Total model parameters describe checkpoint scale. Routed parameters selected per token describe compute. Resident weights include shared and non-routed tensors. The measured working set also includes cached experts, KV/recurrent state, scratch, I/O and runtime allocations. PR 1 bounds only its own requested storage.

### Host CPU buffer mapping

The pinned [GGML CPU mapper](https://github.com/ggml-org/llama.cpp/blob/d81235049384534c167caea52b85a694f6103d14/ggml/src/ggml-backend.cpp#L2670) requires a 32-byte-aligned base for each mapped slice. `MoeExpertCache` queries the CPU buffer type for that alignment, reserves the leading padding and aligned slot strides in `required_bytes`, and keeps the original allocation alive through the last lease. The Linux regression holds two slots with a 33-byte capacity, wraps both payloads with `ggml_backend_cpu_buffer_from_ptr` and checks their lengths and addresses. At `e2abab1` one address was 16 bytes off alignment. Run `build/linux-test/tests/xllama-tests --test-case='moe_expert_cache:*'` and `build/linux-test/tests/test-admission-allocation` to check the mapping and allocation-refusal paths. The model loader and native `MUL_MAT_ID` still require provider dispatch and worker-drain verification under [#480](https://github.com/gianlucamazza/xllama/issues/480).

The native operator fixture writes a small GGUF containing one routed tensor behind a preceding payload. It reparses the header on the same open file and compares 144 single-slot outputs against the resident `MUL_MAT_ID` graph, using F32, Q4_K and Q6_K, broadcast and per-slot activations, and one or two requested compute threads. Each selected value must equal the corresponding resident value. Changing the logical expert to its successor in a disposable build made all 144 comparisons fail. Reproduce with `build/linux-test/tests/xllama-tests --test-case='*MUL_MAT_ID*'`. The fixture supplies the IDs and remaps each acquired slice to slot zero. Model routing, native cache ownership on terminal paths, and full-checkpoint logits still require the integrated loader.

## Source-to-review map

All contributor references below refer to `vetax-by/xllama` at `61bf63ad541510a03a36993e60ec204f98bc0b3e`, not a moving branch. Its preparation base is xLlama `4db51522c850e62d0bb24234dfeb48e55f4017d7`; the reviewed upstream base is `87d5a4635abca01a3b484e1488a2a9d043de9be2`. Both pin llama.cpp `d81235049384534c167caea52b85a694f6103d14`.

| Existing source                                                                                        | What it already implements                                                                                 | Maintainer review / remaining proof                                                                                    |
| ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `ua50/patch/runtime-llama.patch`: `src/ua50/expert_cache.h`                                            | Synchronous Reader, fixed owned arena, LRU, move-only leases, pinned-entry exclusion, extent/budget checks | Independent cache harness now exercises eight groups; source extraction remains outside the product                    |
| `ua50/patch/cache-ab-llama.patch`                                                                      | Request/byte accounting, timing and trace additions                                                        | Cache accounting checked for mixed Q4_K/Q6_K payloads; trace replay and timing correctness not covered by this harness |
| `runtime-llama.patch`: `native_provider.{h,cpp}`, `ggml-ua50.h`                                        | Metadata-only ggml buffers and one active expert lease                                                     | Requires native buffer/allocator tests; not equivalent to the portable cache test                                      |
| `runtime-llama.patch`: loader, model and CPU changes                                                   | Provider installation before allocation, routed tensor deferral, worker acquire/release barriers           | Generated native GGUF fixtures and worker/failure tests must enter with PR 2                                           |
| `src/platform/ua50/staged_reader_core.h`, `windows_held_reader.{h,cpp}`                                | Staging and stop/identity/terminal-I/O ownership                                                           | Portable fake-boundary and actual Windows cancellation tests remain separate PR 3 gates                                |
| `include/xllama/cpu_expert_session.h`, application/controller patches                                  | Session ownership, admission, invalidation and teardown                                                    | Needs SessionHub regression and real upstream package lifecycle evidence                                               |
| `cpu-pilot-root.patch`, `first-answer-root.patch`, `finished-answer-root.patch`, `cache-ab-root.patch` | Model pin, exact prompt/template, bounded CPU and cache profiles                                           | Inputs resolved below; no package was installed or activated in this preparation                                       |
| GPU native/root patches and identity successor                                                         | Selected Q4_K/Q6_K bridge, identity and proof stages                                                       | Console device/dispatch, primitive/model numerical correctness and fence closure remain pending                        |

The published `ua50/PROVENANCE.json` explicitly excludes the author's private tests and verification copies. We can reuse published source, but cannot claim to have replayed an unpublished author suite. The independent review harness is our own narrow check, not a replacement for native integration tests.

## Checks completed here

- All seventeen patch sizes and SHA-256 values matched the published `PATCH-LOCK.json`. This verifies local source integrity, not patch applicability to every product revision.
- Eight independent cache contract groups passed with ASan and UBSan instrumentation. The harness compiles against the extracted, unmodified contributor cache, including its cache-accounting patch, and the pinned ggml packed layouts.
- A deliberate removal of the short-read refusal was detected: the harness exited 1 at `short_read`. No contributor source was changed.
- The existing numerical comparator/tensor/control-parity suite passed: 36 tests. Synthetic equal rows passed the strict diagnostic; a changed row failed even though top-token/top-10 still matched.
- The first sanitizer execution failed because LeakSanitizer cannot operate under the runtime's tracing. The successful run used `ASAN_OPTIONS=detect_leaks=0`; no leak-free claim is made.

The [review harness and reproduction recipe](../../bench/moe-streaming/README.md), [prepared campaign](../../bench/moe-streaming/parity-preparation.json) and [machine-readable receipt](evidence/2026-11-16-moe-preparation/receipt.json) keep these checks reproducible. This work does not add native provider code to xLlama or alter its shipping build.

## Offline cache-policy replay (2026-11-29)

`scripts/replay-moe-cache.py` first verifies both archived 24B arms with LRU, including every per-frame hit and miss record, and then replays their shared route through LFU/decay, ARC, W-TinyLFU, role-partitioned LRU and Belady on slot and byte budgets. This is an offline bound on one workload. The two arms share one prompt and route, so there is no held-out set, and no runtime policy or speed claim follows. At the recorded 512 slots, LRU hits 35.1 % of requests and the exact oracle 56.9 %. Above that size the leading deployable policy changes with the budget; none leads at every one. Rows, bounds and limits: [policy evidence](evidence/2026-11-29-moe-cache-policies/README.md). The v2 route schema it converts to is in the [review harness](../../bench/moe-streaming/README.md#route-trace-v2). The decision stays with [M3](../superpowers/plans/2026-11-24-moe-engineering-program.md#m3--adaptive-expert-cache-and-io-research-p2).

## CPU console inputs resolved from source

| Input                | Source-derived value / qualification                                                                                                                                               |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model                | `LFM2.5-24B-A2B-Q4_K_M.gguf`; exact size/hash are bound in the prepared campaign from `cpu-pilot-root.patch`                                                                       |
| Model folder         | Application LocalFolder `models/lfm25-24b-a2b-q4-k-m/`                                                                                                                             |
| Cache profiles       | `ua50-cpu-lfm24-cache-a2-v1` and `ua50-cpu-lfm24-cache-b512-v1`, each with its source-defined flag, persistent claim, stop, output and trace leaves                                |
| CPU envelope         | One worker, CPU-only/nonfused path, context 512, at most 384 generated samples; prompt must be at most 128 tokens and fit together with generation                                 |
| Prompt and template  | Russian greeting in `first-answer-root.patch`; same exact template/BOS rules retained by the cache profiles; greeting bytes included in the prepared campaign                      |
| Cache procedure      | A normal complete A2 result/trace precedes B512's fresh admission; never delete one-shot claims to force another run                                                               |
| Current public build | Run `43825061482` succeeded at contributor commit `61bf63ad…`; this is the newer seventeen-patch generation successor, not proof that its console prerequisites have been accepted |
| Signing template     | The published template binds a historical identity artifact, not the latest generation artifact. Do not reuse its package hash/version as a current install selection              |

Sources: [pinned preparation recipe](https://github.com/vetax-by/xllama/blob/61bf63ad541510a03a36993e60ec204f98bc0b3e/ua50/README.md), [native/application patches](https://github.com/vetax-by/xllama/tree/61bf63ad541510a03a36993e60ec204f98bc0b3e/ua50/patch), [signing template](https://github.com/vetax-by/xllama/blob/61bf63ad541510a03a36993e60ec204f98bc0b3e/ua50/signing/input-template.json). Stan's later [Discussion report](https://github.com/gianlucamazza/xllama/discussions/435#discussioncomment-19652093) adds bounded CPU observations; retain its revision/measurement scope rather than relabeling historical metadata.

## Remaining prerequisites

1. **Independent console reproduction:** done for the CPU stage on 2026-11-16. Instead of the fork's signed artifact, the seventeen patches (byte-identical to `PATCH-LOCK.json`) were built by this repository's CI at tag `evidence/2026-11-16-moe-24b-console` and installed in place, keeping LocalState. Both cache profiles completed with identical tokens and figures matching the fork's report ([evidence](evidence/2026-11-16-moe-24b-console/README.md)). Acceptance of the upstream PR 3 package remains a separate gate. A second checkpoint, LFM2.5-8B-A1B Q4_K_M, ran the same profiles once the pin carried its shape tuple and cache ceiling ([evidence](evidence/2026-11-16-moe-8b-console/README.md)).
2. **Real model parity:** the [separate 8B declaration](../../bench/moe-streaming/parity-preparation-8b.json) binds a complete, verified checkpoint and a resident CPU reference for all four prompts. It freezes the rendered IDs, the resident-derived continuation and the full-row hashes. The [original 24B preparation](../../bench/moe-streaming/parity-preparation.json) stays unbound. The separate frozen declaration below contains its resident reference.
3. **Campaign finalization:** done for 8B on 2026-12-22 with a [declaration for the v0.8.0 pin](../../bench/moe-streaming/parity-preparation-8b-v080.json), bound to the upstream candidate ([evidence](evidence/2026-12-22-moe-8b-host-parity/README.md)). Done for 24B on 2026-12-28 with [its own declaration](../../bench/moe-streaming/parity-preparation-24b-v080.json), frozen from a resident export and committed before the streamed runs ([evidence](evidence/2026-12-28-moe-24b-host-parity/README.md)). The declaration files keep the `PREPARED_NOT_EXECUTABLE` status they had when they were frozen. The project-console reproduction is separate evidence.
4. **Upstream contribution:** the portable candidate described above merged in #668. The optional native provider and loader merged in #1265 with follow-up #1271. Product activation remains gated by #481.
5. **GPU:** no claim of console GPU execution, correctness, fit or speed follows from these CPU/cache/tool checks.

These are artifact, environment and implementation prerequisites, not a request for Stan to repeat information already in the repository. Record new test results on their actual source/package revision and keep fork reproduction separate from upstream acceptance.

## Contributor handoff — 2026-12-28

The latest [24B CPU report](https://github.com/gianlucamazza/xllama/issues/480#issuecomment-8146114411)
from vetax-by is **contributor-reported**, not an independent replay. The
two-send LFM2.5-24B-A2B Q4_K_M Linux comparison with a file-backed full CPU
control and 511 streamed slots reports exact prefill logits and ordered routes
on its tested inputs. It does not replace the four-case, two-cache,
teacher-forced M2.4 declaration or establish memory or throughput.
The [first-declaration procedure](../../bench/moe-streaming/README.md#preparing-the-first-verifier-compatible-24b-declaration)
reuses the existing exporter, sealer and verifier; a synthetic harness check
is not a real checkpoint result.

**M2.4 / #480, done on the host (2026-12-28):** the project ran the declared
campaign itself: resident export, declaration committed before the streamed
runs, both cache profiles, 48 of 48 pairs equal
([evidence](evidence/2026-12-28-moe-24b-host-parity/README.md)). The
contributor's two-send report stays separate evidence. A replay by the
contributor against the committed declaration would be an independent
confirmation, not a gate. If a simultaneous resident/streamed run or a
different file-backed reference is needed, give that protocol its own name
and declaration before evaluation. No acceptance or catalogue flag follows
until the relevant gates have passed.

**M2.5 integration order.** Resolve the [proposed SessionHub ownership contract](../adr/0020-streamed-session-ownership.md) before changing the hub. Measure replacement under the hub lock separately from application shutdown. The integrated path needs live usage and quota, context-specific allocation bounds, a fresh check for each cache profile and explicit refusal on pressure. Test writer exclusion, cancellation and terminal drain before enabling a developer-only package. The [contributor's long-chat observations](https://github.com/gianlucamazza/xllama/issues/481#issuecomment-8199006555) leave recurrent prefix reuse and incomplete reasoning in saved history open. Treat them as separate follow-ups.

### M2.5 Reader evidence

The [isolated Windows tests](../../bench/moe-streaming/windows-reader/README.md)
in [#1300](https://github.com/gianlucamazza/xllama/pull/1300) exercised the
contributor's adapter with real Windows handles. A disk file covered sharing
and release. An overlapped pipe covered a short transfer, Stop during pending
I/O and delayed observation of completion. The
[Series S receipts](evidence/2026-12-30-moe-reader-series-s/README.md)
from [#1301](https://github.com/gianlucamazza/xllama/pull/1301) cover file
identity, offset reads, Stop before submission, drain, renewal and reopen in
an isolated Developer Mode package. Pending disk cancellation on Xbox remains
untested.

The [held-file provider](https://github.com/gianlucamazza/xllama/pull/1305)
and [manual CPU probe](https://github.com/gianlucamazza/xllama/pull/1306)
subsequently ran the [full-file CPU smoke](evidence/2026-12-30-moe-cpu-series-s/README.md)
with both cache profiles on Series S. The probe checked the first three
greedy IDs and live app usage in a fresh process for each configuration.

The [Series S two-turn receipts](evidence/2026-12-31-moe-turns-series-s/README.md)
cover active slot reservation, Stop during a staged read attempt and reuse
after drain. Both models completed both turns at both cache sizes. No native
abort was observed. The [8B trace and replay](evidence/2026-12-31-moe-prefix-series-s/README.md)
found the first different greedy choice at turn 2, step 90. The Xbox logits
were identical across cache sizes with and without the intervening Stop.
Linux logits already differed on the first row. The [layer trace and Linux controls](evidence/2026-12-31-moe-layers-series-s/README.md)
located the first measured difference at block 0's Q4_K input projection.
Separate tiled AVX2 arithmetic and disabling LLAMAFILE on Linux reproduced
the ordered prefill routes, first output row and greedy IDs on this fixture.
The [8B decode and recovery controls](evidence/2026-12-31-moe-decode-series-s/README.md)
isolated the step 10 output difference to a selected router probability.
Widening the Linux exponential moved the first mismatch to step 58
but changed the greedy choice at turn 2 step 83. Keep it diagnostic.
The [late decode comparison](evidence/2026-12-31-moe-decode-series-s/late.md)
located the first attention difference in block 10. Widening both exponential
and trigonometric calls reproduced the complete Xbox vocabulary rows on the
two-turn 8B fixture in resident and streamed Linux controls. This is diagnostic only.
The probe also retired an active graph after injected Stop and low quota
in prefill and decode and completed a fresh job in the same process. Interactive cancellation
and a real pressure event remain untested.

The [worker drain follow-up](https://github.com/gianlucamazza/xllama/issues/481#issuecomment-8258008012)
verified release after external owners dropped a pending reader on Windows.
Series S verified ordinary offsets and reopen on the same source tree.
The [idle handoff](../adr/0020-streamed-session-ownership.md#implemented-subset)
has host coverage with a test session. The manual CPU path also checks
[remaining allocations](../architecture.md#streamed-cpu-memory-admission)
against fresh usage and quota before loading weights and context.

**P0 — M2.5 / #481.** Resolve the
[open Reader review points](https://github.com/gianlucamazza/xllama/issues/481#issuecomment-8164203123),
including delayed disk completion on device and the interactive turn covered by
Stop. Check immutable file, slice and lease contracts before import. Keep UI,
policy and GPU changes separate. The interactive CPU path still needs its own
package identity and [Series S acceptance](https://github.com/gianlucamazza/xllama/pull/692).
Record logical Reader bytes separately from physical I/O, sample process
memory and headroom, and verify normal completion before checking process exit.

### M2.6 and later work

The [Series S operator receipts](evidence/2026-12-30-moe-gpu-series-s/README.md)
cover the Q4_K and Q6_K resident decode subset in the manual package. M2.6
still needs CPU lifecycle acceptance, streamed lease retirement, route and
full-logit parity before a performance comparison.

**P0 — M2.6.** The [Series S router diagnostic](https://github.com/vetax-by/xllama/issues/3#issuecomment-8146094809)
reports an 11-coordinate swap in the L34 router input that flips the fourth
expert in both directions. It is a bounded intervention on that token, not
a proof of the earlier L21 mechanism or whole-model CPU/hybrid parity.
Request exact diagnostic package and input witnesses; retain untouched
controls and the hybrid-release continuity failure. Test the narrow
input/weight/output boundary and full graph only after the clean Reader and
CPU source path are separated. GPU enablement remains gated on #421/#422.

The existing [M3 tracker](https://github.com/gianlucamazza/xllama/issues/834)
owns held-out native route traces and measured cache-policy changes. Do not
reuse these two sends as independent held-out workloads or infer a new
default from the 511-slot report.
