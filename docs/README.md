# docs/

Technical notes and design decisions for xllama.

## Start with a task

- **Install on Xbox.** [Compare editions](editions.md), then
  [sideload Developer Mode](install-release.md) or follow the Store link in the comparison.
  [Choose a model on first launch](using-the-app.md#first-launch--choose-a-model).
- **Check a model.** Start with the [model matrix](model-matrix.md).
  Check the [bundled catalogue](../uwp/models/manifest.json) for its ID,
  [scouting](phase16-model-scouting.md#f0--dedup) for earlier decisions and
  [streaming candidates](research/moe-streaming-candidates.md) for experimental MoE results.
- **Connect a LAN client.** [Check the connection](api-endpoint.md#check-the-connection)
  before choosing a client. Review [request concurrency](api-endpoint.md#concurrency)
  when sharing the console with the chat UI.
- **Verify a change.** Follow [Contributing](../CONTRIBUTING.md) and the
  [test instructions](../AGENTS.md#testing). Find the contract in
  [architecture](architecture.md) and the device steps in the
  [console runbook](console-validation-runbook.md).

## Documentation principles

1. **One fact, one home (SSOT).** Every current fact has a single authoritative
   document. Other pages may explain a decision or quote a headline, but must
   **link** instead of maintaining a second table.
2. **Code wins over stale prose.** If a behaviour and a doc disagree, fix the
   doc in the same PR (or immediately after). CI gates numbers where automated
   (`generate-benchmark-summary.py --check`); narrative SSOT is human-owned.
3. **User vs operator vs engineer.** End-user steps live in `using-the-app.md` /
   `install-release.md`. Operator console harnesses live in runbooks. Structure
   and contracts live in `architecture.md` + domain SSOTs.
4. **Generated artefacts are not hand-edited.** Benchmark tables/charts come
   from raw evidence + policy; do not reflow them by hand.
5. **English only** for docs, code comments, and commit messages (project
   convention).

The active consolidation program is [Engineering excellence execution — 2026-11-07](audit/excellence/execution-2026-11-07.md). Its dated discovery receipt does not replace the owners below. The [November standards review](audit/excellence/standards-2026-11-27/README.md) applies [proposed ADR 0011](adr/0011-standard-first-and-upstream-first.md) to one release. The [28 November architecture review](audit/excellence/architecture-2026-11-28/README.md) records the storage, compute-admission and personalization fixes with their Series S tests. The [28 November engineering consolidation](audit/excellence/consolidation-2026-11-28/README.md) is a dated checkpoint of release gates and backlog that points each finding to its owner. The [hardware-aware performance report](research/gpu-acceleration-report.md) links the critical path, measured opportunities, host replay and open device gates in [#694](https://github.com/gianlucamazza/xllama/issues/694).

## Documentation ownership

| Concern                                                                                  | Authoritative home                                                                                                                                                                                                                                        |
| ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Product intent (console inference; MIT reuse; chat = demo; honest limits)                | [positioning.md](./positioning.md)                                                                                                                                                                                                                        |
| Store vs Developer Mode editions (user-visible feature split)                            | [editions.md](./editions.md)                                                                                                                                                                                                                              |
| Reuse of inference code in a game (core vs UWP split, caveats a studio owns)             | [reuse-in-a-game.md](./reuse-in-a-game.md)                                                                                                                                                                                                                |
| System structure (modules, backends, KV, routing, provisioning, LAN, training surface)   | [architecture.md](./architecture.md)                                                                                                                                                                                                                      |
| Public C++ header API reference (no tok/s, no catalogue status)                          | [sdk/](./sdk/) (numbers stay in [benchmarks.md](./benchmarks.md) / [model-matrix.md](./model-matrix.md))                                                                                                                                                  |
| Training pillar (RE, capability matrix, lanes A/B/C, hybrid loop, Phase 11 in-app arc)   | [training-architecture.md](./training-architecture.md)                                                                                                                                                                                                    |
| FloppyLM (not an xllama engine; closed here 2026-10-01)                                  | [floppylm.md](./floppylm.md)                                                                                                                                                                                                                              |
| Community forks (what was taken, what was not, and why)                                  | [community-forks.md](./community-forks.md)                                                                                                                                                                                                                |
| Training ops (job JSON, host PEFT, device train CLI, pull samples)                       | [`../training/README.md`](../training/README.md)                                                                                                                                                                                                          |
| Console API/writer/KV validation outcomes                                                | [`../bench/results/2026-09-28-console-api-validation.json`](../bench/results/2026-09-28-console-api-validation.json), linked from model inventory/runbooks                                                                                                |
| Sideload warnings (Developer Mode, certificate, LAN, model licences)                     | [before-you-sideload.md](./before-you-sideload.md)                                                                                                                                                                                                        |
| Narrative design decisions (why Xbox, dual backend, session owner)                       | [design-decisions.md](./design-decisions.md); accepted ADRs stay in [adr/](./adr/)                                                                                                                                                                        |
| Upstream PRs and closed ONNX Runtime issues                                              | [upstream.md](./upstream.md)                                                                                                                                                                                                                              |
| Demo capture provenance                                                                  | [screenshots/README.md](./screenshots/README.md)                                                                                                                                                                                                          |
| Accepted structural decisions                                                            | [adr/](./adr/), linked from architecture; accepted decisions remain immutable                                                                                                                                                                             |
| Raw performance evidence                                                                 | [`../bench/results/`](../bench/results/)                                                                                                                                                                                                                  |
| Comparison policy                                                                        | [`../bench/benchmark-summary.json`](../bench/benchmark-summary.json)                                                                                                                                                                                      |
| Generated performance summary                                                            | [benchmarks.md](./benchmarks.md) + [benchmarks-charts.html](./benchmarks-charts.html)                                                                                                                                                                     |
| Series S and xllama vs known hardware (effective bandwidth, published llama.cpp numbers) | [benchmarks.md § GPU decode in context](./benchmarks.md#gpu-decode-in-context--known-hardware)                                                                                                                                                            |
| Bench methodology / CSV schema                                                           | [`../bench/README.md`](../bench/README.md)                                                                                                                                                                                                                |
| Model catalogue + backend selection                                                      | [model-selection.md](./model-selection.md) (narrative) + [`../uwp/models/manifest.json`](../uwp/models/manifest.json) (data)                                                                                                                              |
| Full model inventory (tested / shipping / rejected, roles, H9, coding)                   | [model-matrix.md](./model-matrix.md) (status SSOT; numbers still link to benchmarks.md)                                                                                                                                                                   |
| UWP/AppContainer constraints (§1–§15)                                                    | [uwp-constraints.md](./uwp-constraints.md)                                                                                                                                                                                                                |
| Series S / Series X capability facts (owner); retail citation in the GPU baseline        | [uwp-constraints.md §15](./uwp-constraints.md#15-hardware-capability-matrix) + [discovery runbook](./console-validation-runbook.md#capability-discovery-package)                                                                                          |
| Speech probe receipt (`asr-result.json` keys and marker)                                 | [architecture.md § Speech probe receipt](./architecture.md#speech-probe-receipt-asrflag)                                                                                                                                                                  |
| SSD-streamed inference assessment (diskbw probe + verdict)                               | [ssd-inference-assessment.md](./ssd-inference-assessment.md)                                                                                                                                                                                              |
| Historical SSD MoE proposal (PR boundaries)                                              | [2026-11-16-ssd-moe-upstream.md](superpowers/plans/2026-11-16-ssd-moe-upstream.md)                                                                                                                                                                        |
| MoE streaming candidate desk evidence (filters and exclusions)                           | [research/moe-streaming-candidates.md](research/moe-streaming-candidates.md)                                                                                                                                                                              |
| Historical MoE architecture proposal (architecture table and ladder)                     | [2026-11-16-moe-streaming-all-models.md](superpowers/plans/2026-11-16-moe-streaming-all-models.md)                                                                                                                                                        |
| MoE plan of record: evidence-gated program (sequence, gates, milestones; M0 accepted)    | [superpowers/plans/2026-11-24-moe-engineering-program.md](superpowers/plans/2026-11-24-moe-engineering-program.md)                                                                                                                                        |
| Runtime NuGet pins                                                                       | [recommended-config.md](./recommended-config.md) (narrative) + [`../uwp/packages.config`](../uwp/packages.config) (data)                                                                                                                                  |
| Patched-DLL lifecycle                                                                    | [vendor-lifecycle-plan.md](./vendor-lifecycle-plan.md)                                                                                                                                                                                                    |
| LAN HTTP protocol                                                                        | [api-endpoint.md](./api-endpoint.md)                                                                                                                                                                                                                      |
| App gamepad UI (demo shell: chat, settings, personalize, images)                         | [using-the-app.md](./using-the-app.md)                                                                                                                                                                                                                    |
| Version / current product state                                                          | [`../CHANGELOG.md`](../CHANGELOG.md), unreleased entries in [`../changelog.d/`](../changelog.d/README.md), + [`../ROADMAP.md`](../ROADMAP.md)                                                                                                             |
| User-facing app release notes                                                            | [releases/](./releases/) (one file per cut; numbers still link to [benchmarks.md](./benchmarks.md))                                                                                                                                                       |
| Package identity / install & migration path                                              | [install-release.md](./install-release.md) (user) + `AGENTS.md` Versioning (dev)                                                                                                                                                                          |
| Store edition rules (dual SKU, model licences, packaging, generative-AI notes)           | [store-edition.md](./store-edition.md)                                                                                                                                                                                                                    |
| Store release plan and App vs Game measurements (historical)                             | [release-readiness.md](./release-readiness.md)                                                                                                                                                                                                            |
| Privacy policy (end-user draft)                                                          | [privacy.md](./privacy.md)                                                                                                                                                                                                                                |
| Demo / screenshot capture and presentation edit                                          | [`../demo/demo-showcase-script.json`](../demo/demo-showcase-script.json) + [`../scripts/capture-demo-video.sh`](../scripts/capture-demo-video.sh) + [`../scripts/edit-demo-video.sh`](../scripts/edit-demo-video.sh) + [`./screenshots/`](./screenshots/) |
| Phase 16 model-scouting campaign (funnel, ladder, workstream cards, verdicts)            | [phase16-model-scouting.md](./phase16-model-scouting.md)                                                                                                                                                                                                  |
| GPU acceleration audit, profiling coverage and staged backlog                            | [research/gpu-acceleration-baseline.md](research/gpu-acceleration-baseline.md) + [working report](research/gpu-acceleration-report.md)                                                                                                                    |
| Distributed inference research (OOC-6), proposed decisions and experiment gates          | [research/distributed/](research/distributed/README.md)                                                                                                                                                                                                   |
| Community integration assessment: fork delta after 2026-12-01 and proposed sequence      | [research/community-integration-2026-12-07.md](research/community-integration-2026-12-07.md)                                                                                                                                                              |
| Pithos differential audit: source comparison, opportunity matrix, proposed experiments   | [research/pithos-differential-audit-2026-12-07.md](research/pithos-differential-audit-2026-12-07.md)                                                                                                                                                      |
| Vision input scouting: mtmd runtime, candidate VLMs and fork designs (desk review)       | [research/vision-input-scouting-2026-12-09.md](research/vision-input-scouting-2026-12-09.md)                                                                                                                                                              |
| MoE contribution stages, source review, checks and numerical preparation                 | [research/moe-upstream-readiness.md](research/moe-upstream-readiness.md)                                                                                                                                                                                  |
| GGUF GPU decode design (architecture, cost model, D1–D3/FA gates, controls and verdicts) | [gguf-gpu-decode.md](./gguf-gpu-decode.md)                                                                                                                                                                                                                |
| Shape speed gate for a Series S–shaped SLM (random-weight GGUFs, predeclared gates)      | [shape-gate-plan.md](./shape-gate-plan.md)                                                                                                                                                                                                                |
| Citable research package and claim provenance                                            | [`../paper/`](../paper/) + [`../CITATION.cff`](../CITATION.cff)                                                                                                                                                                                           |
| Agent / contributor quick map                                                            | [`../AGENTS.md`](../AGENTS.md)                                                                                                                                                                                                                            |

The benchmark flow is intentionally one-way:

```text
raw CSV/JSONL evidence → comparison selectors → generated Markdown + dashboard
```

Run `python3 scripts/generate-benchmark-summary.py` after changing evidence or
selectors. CI runs it with `--check` and rejects drift. Research notes and dated
reports preserve interpretation and history; they are not current metric stores.

## Document index (paths only)

The ownership table above is the SSOT for _where facts live_. Below is only a
path checklist for discovery — descriptions are not repeated.

**Structure / product:** [positioning.md](./positioning.md) ·
[editions.md](./editions.md) ·
[reuse-in-a-game.md](./reuse-in-a-game.md) ·
[architecture.md](./architecture.md) ·
[host-tests.md](./architecture/host-tests.md) ·
[design-decisions.md](./design-decisions.md) ·
[upstream.md](./upstream.md) ·
[training-architecture.md](./training-architecture.md) ·
[floppylm.md](./floppylm.md) (not an xllama engine; closed here 2026-10-01) ·
[using-the-app.md](./using-the-app.md) · [api-endpoint.md](./api-endpoint.md)
(by topic: [chat](./api-chat.md), [models](./api-models.md), [embeddings](./api-embeddings.md),
[images and audio](./api-media.md), [clients](./api-clients.md)) ·
[model-selection.md](./model-selection.md) ·
[recommended-config.md](./recommended-config.md) · [sdk/](./sdk/)

**Constraints / vendor:** [uwp-constraints.md](./uwp-constraints.md) ·
[vendor-lifecycle-plan.md](./vendor-lifecycle-plan.md) ·
[fp16-extdata-runbook.md](./fp16-extdata-runbook.md) ·
[dml-rmsnorm-fix-runbook.md](./dml-rmsnorm-fix-runbook.md) ·
[dml-metacommands-runbook.md](./dml-metacommands-runbook.md)

**Ops / install:** [install-release.md](./install-release.md) ·
[before-you-sideload.md](./before-you-sideload.md) ·
[device-portal.md](./device-portal.md) · [windows-dev-vm.md](./windows-dev-vm.md) ·
[crossbuild-console.md](./crossbuild-console.md) (Windows host MSVC, or Linux → Xbox via uwp-crossbuild + openappx) ·
[console-validation-runbook.md](./console-validation-runbook.md) ·
[store-edition.md](./store-edition.md) ·
[release-readiness.md](./release-readiness.md) (historical) · [privacy.md](./privacy.md) ·
[releases/v1.18.0.md](./releases/v1.18.0.md) ·
[releases/v1.17.0.md](./releases/v1.17.0.md) ·
[releases/v1.16.1.md](./releases/v1.16.1.md) ·
[releases/v1.16.0.md](./releases/v1.16.0.md) ·
[releases/v1.15.0.md](./releases/v1.15.0.md) ·
[releases/v1.14.0.md](./releases/v1.14.0.md) ·
[releases/v1.13.0.md](./releases/v1.13.0.md) ·
[releases/v1.12.0.md](./releases/v1.12.0.md) ·
[releases/v1.11.1.md](./releases/v1.11.1.md) ·
[releases/v1.11.0.md](./releases/v1.11.0.md) ·
[releases/v1.10.0.md](./releases/v1.10.0.md) ·
[releases/v1.9.0.md](./releases/v1.9.0.md) ·
[releases/v1.8.1.md](./releases/v1.8.1.md) ·
[releases/v1.8.0.md](./releases/v1.8.0.md) ·
[releases/v1.7.0.md](./releases/v1.7.0.md) ·
[../training/README.md](../training/README.md) ·
[../bench/README.md](../bench/README.md)

**Evidence / history:** [benchmarks.md](./benchmarks.md) ·
[model-matrix.md](./model-matrix.md) ·
[phase7-hypotheses.md](./phase7-hypotheses.md) ·
[phase15-re-opt.md](./phase15-re-opt.md) (RE + optimization campaign) ·
[phase16-model-scouting.md](./phase16-model-scouting.md) (model-scouting campaign) ·
[technical-report.md](./technical-report.md) (frozen July 2026 snapshot) ·
[phase1-runbook.md](./phase1-runbook.md) (compat redirect) ·
[../CHANGELOG.md](../CHANGELOG.md) · [../ROADMAP.md](../ROADMAP.md) ·
[../diffusion/README.md](../diffusion/README.md)

**Audits:** [2026-09-30 excellence audit](audit/excellence/README.md) (dated findings and evidence, not a replacement for current contracts) ·
[audit/excellence/](audit/excellence/) (every dated audit directory).

**Plans and evidence:** [superpowers/plans/](superpowers/plans/) (implementation
plans; only the MoE program above is a plan of record) ·
[2026-11-19-tool-budget-architecture.md](superpowers/plans/2026-11-19-tool-budget-architecture.md) ·
[2026-11-28-architecture-review.md](superpowers/plans/2026-11-28-architecture-review.md) ·
[2026-11-30-d3d12-submission-protocol.md](superpowers/plans/2026-11-30-d3d12-submission-protocol.md) ·
[2026-12-01-model-expansion-validation.md](superpowers/plans/2026-12-01-model-expansion-validation.md) (proposal: campaign verdicts, receipts, extended quality) ·
[research/evidence/](research/evidence/) (dated console and host evidence bundles).

**Research:** [Distributed computing and multi-Xbox inference](research/distributed/README.md) · [`../paper/`](../paper/) (current citable report, provenance and release runbook) ·
[technical-report.md](technical-report.md) (frozen July 2026 historical snapshot) ·
[floppylm.md](./floppylm.md) (not an xllama engine; closed here 2026-10-01)

### Acceptable headline vs SSOT

| Kind of content                       | Allowed outside SSOT                                                                                                                              | Forbidden                                                                                                                                                     |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Product intent (console + reuse)      | One-liners that link [positioning.md](./positioning.md) and [reuse-in-a-game.md](./reuse-in-a-game.md)                                            | Claiming Microsoft affiliation / a game-runtime kit; inventing tok/s                                                                                          |
| Role / status one-liners              | Yes (e.g. README “recommended chat is LFM2.5-350M”)                                                                                               | Second full catalogue or perf table                                                                                                                           |
| Exact tok/s, peak RAM, speedups       | [benchmarks.md](./benchmarks.md) (generated) + raw `bench/results/`; README may quote a short Series S headline table that links here             | A second full perf table, or README / UI figures without a link to benchmarks.md                                                                              |
| Download / catalogue size             | Sum of `approx_bytes` in `uwp/models/manifest.json`                                                                                               | Invented MB that drift from the manifest                                                                                                                      |
| Hardware ceilings (GPU budget, etc.)  | [uwp-constraints.md](./uwp-constraints.md); bandwidth and compute peaks in `bench/hardware-peaks.json` (§14d)                                     | Parallel ceilings elsewhere                                                                                                                                   |
| NuGet version pins                    | `uwp/packages.config` + recommended-config / vendor-lifecycle                                                                                     | Parallel version tables                                                                                                                                       |
| Repo file tree                        | AGENTS.md (agents)                                                                                                                                | Full second tree in README                                                                                                                                    |
| Active priorities                     | [ROADMAP.md](../ROADMAP.md)                                                                                                                       | Repeating issue checklists or benchmark results                                                                                                               |
| Phase 15 RE / optimization campaign   | [phase15-re-opt.md](./phase15-re-opt.md) (W2 default OFF; W3 M6 PASS → #228)                                                                      | Second workstream narrative in README                                                                                                                         |
| Phase 16 model scouting               | [phase16-model-scouting.md](./phase16-model-scouting.md) (funnel, ladder, WS-A…WS-G cards)                                                        | Second candidate table elsewhere; shipped status outside model-matrix.md                                                                                      |
| FloppyLM status / limits              | [floppylm.md](./floppylm.md)                                                                                                                      | Inventing tok/s or quality scores; treating PR #301 as merged or as live work; resuming a FloppyLM backend here; rewriting lanes A/B/C as if FloppyLM shipped |
| Linux→Xbox package without Windows VM | [crossbuild-console.md](./crossbuild-console.md) (crossbuild launch observed 2026-08-08, uwp-crossbuild ≥ 0.5.1; product/measured path = CI MSVC) | Restating crossbuild launch status outside that SSOT, or claiming crossbuild bench/product parity (unproven: ORT/GenAI, first boot, uptime)                   |

### Coherence check (automated)

```bash
python3 scripts/check-coherence.py   # code ↔ catalogue ↔ pins ↔ docs ↔ benchmarks
python3 scripts/generate-benchmark-summary.py --check
```

Both gates run in CI on every PR (`build-linux.yml`).

`check-coherence.py` fails closed on drift (no default model, Store column and editions Store list vs manifest `store: true`, recommended model and measured catalogue figures, routing threshold,
NuGet pins, API routes, personalize paths, stale download sizes, H9 / Phase 10
evidence, a tok/s or peak-RAM figure beside a catalogue model in any current
document that differs from the generated row, broken doc links, links to a heading
that no longer exists, docs not reachable from this index, `bench/results/`
entries that break the [results layout](../bench/README.md#results-layout),
tok/s figures or release versions written in this file). Spot matrix below is
the **2026-07-25** baseline (post perf campaign + identity migration; the
original 2026-07-24 matrix seeded the script):

Spot-checked against code + evidence. The table names each fact and its home;
the value is only in that home:

| Fact                                    | SSOT                                                      | Status                                       |
| --------------------------------------- | --------------------------------------------------------- | -------------------------------------------- |
| Recommended chat model                  | `uwp/models/manifest.json` `recommended`                  | OK                                           |
| `token_threshold`                       | `routing_policy.h`                                        | OK                                           |
| GPU allowlist `-v2` only                | `dml_text_model_ok`                                       | OK                                           |
| NuGet pins (GenAI, ORT, DirectML)       | `packages.config`                                         | OK                                           |
| Decode table                            | `generate-benchmark-summary.py --check`                   | OK                                           |
| Package identity `GianlucaMazza.xllama` | `uwp/AppxManifest.xml`; migration in `install-release.md` | OK (in-place from 1.5.x; breaking vs ≤1.4.x) |
| One resident Session (GUI+API)          | `include/xllama/session_hub.h`                            | OK (PR #161/#164)                            |
| H9 scores                               | `2026-09-30-h9-rescore.jsonl` (#243 scorer)               | OK                                           |
| Lane B peak working set and wall time   | `phase10-console-devtrain-result.json`                    | OK                                           |
| Catalogue download sizes                | `manifest.json` `approx_bytes`                            | OK                                           |
