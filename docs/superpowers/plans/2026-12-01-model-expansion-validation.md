# Model expansion and validation: campaign additions

**Status.** Proposal. This plan authorizes no merge, console run, weight download, pin bump, release or default change. It is not a plan of record; the [MoE engineering program](2026-11-24-moe-engineering-program.md) remains the only one.

**Origin.** An external proposal of 25 November 2026 for an evidence-gated model expansion program was reconciled item by item against `main`. Most of it was already covered by the screening funnel and validation ladder, the MoE program and open issues. This page keeps only the items that were new and useful. It was re-checked against `main` at `ebaa84f4` (1 December 2026, after v1.12.0.0). Items that `main` has since settled are listed under [Settled since the proposal](#settled-since-the-proposal) and are not proposed again.

**Scope.** Series S in Developer Mode, one resident session. Any thresholds, counts or weights a campaign adopts from this page are declared and frozen by the owner before the first measurement. This page adds no performance figure and no catalogue id.

## What this plan does not redo

The qualification path stays the [screening funnel](../../phase16-model-scouting.md#screening-funnel-t0--desk-zero-downloads) (F0–F5) and the [validation ladder](../../phase16-model-scouting.md#validation-ladder) (T0–T5). This plan adds no second ladder.

The resident MoE gate stays as written in [model-matrix.md §I1](../../model-matrix.md#i1-moe-post-h2-fail) and is tracked on [#273](https://github.com/gianlucamazza/xllama/issues/273). It is not extended to other roles by default.

Already tracked, and not restated here:

- Text candidates: [#519](https://github.com/gianlucamazza/xllama/issues/519), [#520](https://github.com/gianlucamazza/xllama/issues/520), [#521](https://github.com/gianlucamazza/xllama/issues/521), the pin bump [#522](https://github.com/gianlucamazza/xllama/issues/522), the umbrella [#523](https://github.com/gianlucamazza/xllama/issues/523), and the Granite-4.0-H small sizes on [#957](https://github.com/gianlucamazza/xllama/issues/957).
- Streamed experts and further MoE architectures: [#479](https://github.com/gianlucamazza/xllama/issues/479), [#480](https://github.com/gianlucamazza/xllama/issues/480), [#481](https://github.com/gianlucamazza/xllama/issues/481), [#524](https://github.com/gianlucamazza/xllama/issues/524), [#526](https://github.com/gianlucamazza/xllama/issues/526) and the MoE program. GPU expert kernels: [#421](https://github.com/gianlucamazza/xllama/issues/421).
- Other model types: [#555](https://github.com/gianlucamazza/xllama/issues/555)–[#561](https://github.com/gianlucamazza/xllama/issues/561), indexed by [#562](https://github.com/gianlucamazza/xllama/issues/562). Ultra-low-bit and SSM watches: [model-matrix.md §I](../../model-matrix.md#i-arch-watch).
- llama.cpp pin moves: each catalogue model is judged against its own measured noise floor with `scripts/compare-pin-logits.py` (owner decision 1 December 2026, [#967](https://github.com/gianlucamazza/xllama/pull/967)); the gate is written in the [MoE engineering program](2026-11-24-moe-engineering-program.md), and the v0.8.0 qualification is [#741](https://github.com/gianlucamazza/xllama/pull/741).
- The December architecture scan: [#960](https://github.com/gianlucamazza/xllama/issues/960).
- Harnesses: `scripts/bench-xbox-ort.sh`, `eval-xbox-models.sh`, `validate-console.sh`, `validate-api.sh`, `compare-logits.py`, `bench-paired-knob.sh`, `paired-bench-summary.py` and `verify-moe-parity.py`. Comparison policy: [`bench/benchmark-summary.json`](../../../bench/benchmark-summary.json).
- H9 stays the frozen quality bar ([bench/README.md](../../../bench/README.md)). New runs write a new output path and never overwrite a historical file.

`lfm25-8b-a1b` is catalogued and measured but does not ship, by design ([model-matrix.md §A3](../../model-matrix.md#a3-catalogued-measured-not-shipping)). A documentation pass neither removes nor promotes it.

## Settled since the proposal

- **Granite-4.0-H-Tiny.** The catalogue decision was taken on [#525](https://github.com/gianlucamazza/xllama/issues/525) (closed 1 December 2026). `granite40-h-tiny` entered the catalogue in [#966](https://github.com/gianlucamazza/xllama/pull/966) after both console checks passed; see [model-matrix.md §A1](../../model-matrix.md#a1-console-validated-models-series-s) and [§I1](../../model-matrix.md#i1-moe-post-h2-fail).
- **#273 issue state.** #273 is open again as the standing resident MoE gate, and `docs/model-matrix.md` says so. No documentation change is needed.
- **Image generation next to chat.** [#548](https://github.com/gianlucamazza/xllama/issues/548) is closed.
- **Paired measurement.** `bench-paired-knob.sh` and `paired-bench-summary.py` now give preregistered margins, alternating order, a failure ledger and a `--report` mode without a verdict ([paired A/B campaigns](../../../bench/README.md#xbox-series-s--paired-ab-campaigns)). §4 builds on that harness instead of proposing a weaker one.

## 1. Documentation gap: ONNX external data

[uwp-constraints.md §8](../../uwp-constraints.md#8-appcontainer-filesystem-walk-weakly_canonical) describes both paths: Fix A merges external data into one self-contained `model.onnx` under the protobuf single-file ceiling, and Fix B, the patched ORT DLL, loads an un-mergeable `.onnx.data`. Fix B unblocks loading only; fp16 inference can still exceed the GPU budget (§7).

Satellite text still reads as if a merge were always required:

- `docs/model-selection.md`, the constraint table row "External data files" and the "Constraints:" paragraph of the add-your-own section. The later paragraph on external data above the ceiling already describes Fix B.
- `docs/phase16-model-scouting.md` F1 ("ONNX only: merged `model.onnx`").
- `docs/uwp-constraints.md` §5 calls the protobuf ceiling a binding limit without pointing at Fix B.

A follow-up docs change aligns that wording with §8. It changes no runtime behaviour. It is kept out of this pull request so each change stays one change.

## 2. Status dimensions and verdicts

F0–F5 and T0–T5 remain the procedure. In campaign notes and matrix rows, record status along separate dimensions rather than one promotional label:

| Dimension    | Values                              |
| ------------ | ----------------------------------- |
| Desk         | `desk`, `blocked`, `rejected`       |
| Execution    | `host-pass`, `console-pass`         |
| Product      | `experimental`, `product-qualified` |
| Distribution | `released`                          |

Host success is not console success. A catalogue id is not a shipping default. A shipping default is not a release-note claim until T5.

Each gate records one verdict with a reason: `PASS`, `FAIL`, `BLOCKED`, `INCONCLUSIVE`, `NOT RUN` or `NOT APPLICABLE`. Hard gates are not averaged. An inconclusive comparison gets a follow-up batch registered in advance; prompts and thresholds are not retuned after the outcome is seen.

## 3. Mapping, not a new ladder

A campaign declaration that wants a G0–G7 checklist maps it onto the existing path:

| Checklist          | Existing path                                                             | Added here                                                              |
| ------------------ | ------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| G0 discovery       | F0–F5                                                                     | None                                                                    |
| G1 capability      | F2, F3, the T1 architecture line                                          | None                                                                    |
| G2 host smoke      | T1, T2                                                                    | None                                                                    |
| G3 numerical       | T2 ORT/DML logit parity; #480 and `verify-moe-parity.py` for streamed MoE | Tolerances per backend, written before the run                          |
| G4 console bench   | T3; #273 for a resident MoE                                               | None                                                                    |
| G5 product quality | T4 (H9)                                                                   | The extended suite in §5, as a proposal                                 |
| G6 lifecycle       | T5 `validate-console.sh all`                                              | `validate-api.sh` as its own step and the protocol in §6, as a proposal |
| G7 release         | T5                                                                        | The receipt contract in §8                                              |

## 4. Fair comparison (proposal)

The historical T3 contract and its files are unchanged.

An extended comparison between models uses its own frozen declaration:

- The design (alternating A/B order or a stated randomisation), the pair count and the margins are frozen before the first measurement, following the discipline of the [paired A/B campaigns](../../../bench/README.md#xbox-series-s--paired-ab-campaigns). Without preregistered margins, the result is an estimate, not a verdict. `bench-paired-knob.sh` and `paired-bench-summary.py` (including `--report`) accept only arms that share one model id, so they do not analyse a model-versus-model comparison. Such a campaign either declares its own analysis before the run or waits for a tooling change in its own pull request; this plan adds no tooling.
- When tokenizers differ, tok/s is not the only speed figure. Also record time to a useful answer and characters per second. For a reasoning model, record hidden thinking tokens and end-to-end latency separately from the visible answer.
- A reduced context sweep: the product context is the baseline, and longer cells run only where the artefact and the peak gate allow them. Prompt and output lengths follow the role, cold and warm. Cells the role does not use are dropped.
- A memory checklist, with no new tools: file bytes, measured peak working set, GPU budget and usage when the path is GPU, KV or recurrent state, and, on the streamed path, logical reader bytes. A physical I/O figure is recorded only when it is measured. CPU and GPU budgets are not added up as one pool. SSD traffic is not inferred from logical reads; see the [24B console evidence](../../research/evidence/2026-11-16-moe-24b-console/README.md).

For streamed-MoE research only, a campaign may declare intermediate decode waypoints on a named workload. They are observations, not admission criteria. They do not reopen #273 and do not grade the existing 8B and 24B capacity receipts.

## 5. Extended quality suite (proposal)

H9 stays the admission quality bar unless the owner accepts a different bar before a run.

The proposal is a versioned, held-out Italian and English suite: JSON extraction against a schema, grounded QA, translation, instruction following, refusal when the context has no answer, arithmetic, multi-turn chat, and coding scored by sandboxed tests with no network access. Its size, dataset versions, holdout and scorer are frozen before any run. Results go to a new output path, failed tasks are published, and nothing is tuned on the test set. Every dataset's licence and source must be stated.

It does not replace the per-candidate H9 row on #519, #520, #521 or #957.

## 6. Lifecycle and stress (proposal)

T5 runs `validate-console.sh all`; it does not run the LAN API validator. A campaign runs `validate-api.sh` as a separate step and can add, on a LocalState manifest override:

- Cancel, model switch, context overflow and restore, where the product already claims support.
- A declared number of load, generate and unload cycles, including cancel.
- A repeated-session soak of declared length, with the resting working set recorded before and after.
- Failure injections already in release scope (bad hash, interrupted download, invalid manifest, short read), using the existing scripts.

One operator per campaign, coordinated as in the [console validation runbook](../../console-validation-runbook.md). Manifest overrides are backed up and restored on every exit path. Free disk is checked first. No personal model is deleted without the owner's authorisation.

## 7. Embedding retrieval and throughput

[model-matrix.md §G](../../model-matrix.md#g-embedding-api-catalogue-host-and-series-s-validated) records the gap: `embed-bge-m3` and `embed-nomic-v2-moe` passed the Series S contract check only, and throughput and retrieval quality are not yet measured.

This is a measurement campaign on catalogued models. It is not a new catalogue slot and does not reopen the historical embedding workstream ([#242](https://github.com/gianlucamazza/xllama/issues/242), closed). Rerank and classify stay on [#558](https://github.com/gianlucamazza/xllama/issues/558).

Proposed metrics, frozen before the run: Recall@k, nDCG@k, MRR, vectors per second, multilingual and query/document formats, and batch, order and pooling checks against the current contract. Peak working set is measured on Series S, not inferred.

## 8. Campaign receipt contract

No new framework. Each campaign lands in `bench/results/YYYY-MM-DD-<campaign>/`, as the recent Granite and release receipt folders already do, and contains:

- A declaration written before the run: hypothesis, gates, peer, exclusions, and any thresholds the owner accepted.
- The exact checkpoint (repository, revision, filename, bytes, SHA-256), licence, llama.cpp pin, patches, package, console, and App or Game designation.
- Raw CSV, JSONL and logs, the paired comparison, a verdict per gate, the restore receipt and `SHA256SUMS`.
- Every missing row, by model and scenario.

Large raw logits stay out of git unless an existing policy already admits that artefact. Credentials never appear in commands or logs.

## 9. Ranking and success (proposal)

Hard gates decide admission. A weighted score (quality, latency, memory, lifecycle and storage, each normalised to the declared peer) may only rank options that already qualify. The weights are frozen before measurement. Two candidates are kept only when they win distinct roles.

The program succeeds on evidence coverage, reasoned rejects and qualified admits, not on a set number of new models.

## 10. Source scout (not activated)

A periodic desk pass over publisher model cards and Hugging Face trees (licence, revision, quantisation, total and active parameters, operators, exact bytes) can be compared against [model-matrix.md §F](../../model-matrix.md#f-survey-rejected--deferred-desk-2026-07-27) and §I. A candidate enters the queue only with a new useful fact, then passes F0–F5, then joins #523, #524, #562 or its own issue. #960 is the current instance of such a scan. This page turns on no monitor and creates no issue.

## Order

1. The §1 wording fix, as its own docs change.
2. §5 and §7 can be prepared on the host. They do not take Series S time booked for the candidates on #519–#521 or #957.
3. §2, §4, §6 and §8 are adopted, if at all, as the declaration of the next accepted console campaign. This page schedules none.
4. #519–#522, #957, #479–#481 and the later MoE milestones stay on their own issues and approvals. Nothing here moves ahead of a pin bump or a streamed default.
