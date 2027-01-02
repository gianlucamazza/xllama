# Community forks

What the public forks of xllama contain, what was taken, and why the rest was
not. Reviewed on 2026-10-14 against `main` (llama.cpp `d812350`). Each verdict
names its evidence and what would reopen it. Two independent agent reviews
(Codex, Grok) challenged the first draft; their corrections are folded in below.
vetax-by and EgbertJiang were reviewed on 2026-11-15 against `main` `289b51b`
by reading their diffs; nothing from either fork was built or run.
The [2026-11-28 review](#pinned-branch-review-2026-11-28) covers every advertised public branch and records the current dispositions. All 19 fork repositories declare the MIT licence. The [2026-11-29 addendum](#inventory-addendum-2026-11-29) adds a 20th, Sco-a. The [2026-12-14 addendum](#inventory-addendum-2026-12-14) counts 23 direct forks and one fork of a fork. The [2026-12-20 addendum](#inventory-addendum-2026-12-20) records that Sco-a left the fork network. The [2027-01-02 addendum](#inventory-addendum-2027-01-02) adds five forks, among them knyazz and HaYanJongSeong.

| Fork                                                                                        | Taken                                                                                                                                                                                                                | Not taken                                                                                                        |
| ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| [SamirCharleston](#samircharleston-vision-spike)                                            | llama.cpp warnings on every load (credited in the commit)                                                                                                                                                            | batch cap, repack opt-out, mmap revival, vision code                                                             |
| [bjoern2088](#bjoern2088-xbox-one-x)                                                        | hybrid-cache prefix snapshots (rebuilt in-tree, 2026-11-23)                                                                                                                                                          | Xbox One X port, models bundled in the MSIX                                                                      |
| [http-hadi](#http-hadi-d3d12f)                                                              | evidence for [#273], [#274], [#275] and the [#313] design                                                                                                                                                            | the vendored D3D12F backend                                                                                      |
| miguelenes                                                                                  | already in `main` (#261, `4100bc2`)                                                                                                                                                                                  | —                                                                                                                |
| nyzxor, hjotha, mr-wfj                                                                      | —                                                                                                                                                                                                                    | no original default-branch change                                                                                |
| [maxmorrison74](#maxmorrison74-xllama-on-steroids)                                          | optional debug dashboard idea (rebuilt in-tree)                                                                                                                                                                      | rebrand, background, soundtrack, footer credit                                                                   |
| [Chorss](#november-21-contributor-updates)                                                  | opt-in F32 bias ADD on D3D12 ([#504](https://github.com/gianlucamazza/xllama/pull/504)); RoPE ([#511](https://github.com/gianlucamazza/xllama/pull/511)); GGUF thread knob (rebuilt in-tree, 2026-11-23)             | —                                                                                                                |
| [vetax-by](#vetax-by-demand-loaded-moe-experts)                                             | SSD evidence and the attributed portable Reader/cache/lease foundation ([#668](https://github.com/gianlucamazza/xllama/pull/668)); the held-file Reader ([#1305](https://github.com/gianlucamazza/xllama/pull/1305)) | fork-native loading and qualification patches                                                                    |
| [EgbertJiang](#egbertjiang-xbox-one-s)                                                      | Gemma 4 chat template (rebuilt in-tree, credited)                                                                                                                                                                    | Xbox One S port, `/chat` page, second model root                                                                 |
| [christopherbearman](#2026-11-23-d3d12-mmv-for-iq3_xxs-iq4_xs-q5_k)                         | D3D12 MMV for IQ3_XXS, IQ4_XS, Q5_K (rebuilt in-tree, 2026-11-23); LCM scheduler (rebuilt in-tree, 2026-11-23)                                                                                                       | browser chat UI                                                                                                  |
| [xdrury-du](#xdrury-du-xbox-one-x)                                                          | —                                                                                                                                                                                                                    | Xbox One X port, Ministral 3 3B profile, One X GPU probe                                                         |
| [Sco-a](#sco-a-xbox-one-s-d3d12-ops-and-vision)                                             | —                                                                                                                                                                                                                    | Xbox One S port, global AVX2 removal, `lfm25-vl-1.6b` catalogue entry (D3D12 ops and vision are RESEARCH)        |
| [raze-raptor](#raze-raptor-segment-kernels-two-of-them-already-ported)                      | quant-cache invalidation on write ([#1207](https://github.com/gianlucamazza/xllama/pull/1207)); Q8_0 D3D12 matmul ([#1208](https://github.com/gianlucamazza/xllama/pull/1208))                                       | fork-native RPC worker, homelab evidence tree (kernels and RPC are RESEARCH)                                     |
| [ChristopheCONIGLIO/xAIstudio](#christopheconiglioxaistudio-100)                            | download stall lead ([#1192](https://github.com/gianlucamazza/xllama/issues/1192), written fresh)                                                                                                                    | product and UI fork, branding, studio surface                                                                    |
| [johnsonzachary247-commits](#johnsonzachary247-commits-a-new-fork-with-one-original-branch) | pinned-size download case for [#1192](https://github.com/gianlucamazza/xllama/issues/1192) (written fresh)                                                                                                           | Nyx companion overlay and persona                                                                                |
| [Edd13Mora](#edd13moraxaistudio-xbox-one-build-of-a-derived-product)                        | —                                                                                                                                                                                                                    | Xbox One build of xAIstudio                                                                                      |
| [knyazz](#knyazz-series-s-experiments-on-three-models)                                      | —                                                                                                                                                                                                                    | the `xbox-dev` branch, its llama.cpp patches, `/api/ui/input` (kernels, snapshots and expert cache are RESEARCH) |
| [HaYanJongSeong](#hayanjongseong-a-kv_q8-catalogue-field)                                   | — (proposed: accept with changes)                                                                                                                                                                                    | —                                                                                                                |

## Pinned branch review, 2026-11-28

At upstream [e2abab1](https://github.com/gianlucamazza/xllama/commit/e2abab1f4510ca8cc96fa47f378bc00f7b4bc7e8), GitHub returned 19 public direct forks. Querying the fork collection of each of the 19 returned an empty list. Their 108 advertised branch names resolve to 93 distinct commits. GitHub reports MIT for each repository. The inventory includes renamed repositories such as `hjotha/xllama-1` and the Xbox One, Matrix and Steroids forks. [Fork collection](https://api.github.com/repos/gianlucamazza/xllama/forks?per_page=100) · [Branch inventory and review decisions (TSV)](audit/excellence/fork-branches-2026-11-28.tsv)

Fifteen branch tips are ancestors of the baseline. Fifty-seven have a common ancestor and commits unique by ancestry. The remaining 36 are http-hadi's orphan `ci-logs-*` trees. Ahead, behind and merge base are empty for those trees. Their pinned links open the actual files. The other rows link the merge-base diff or the upstream ancestor. Each row records the fork's last push, branch tip and commit date, changed path count, files under `tests/`, files under `bench/results/` or `docs/research/evidence/`, any upstream PR with the same head and the proposed disposition for adopting that branch or reviewing its evidence. For an orphan they count paths in the stored tree. Fork software execution and hardware replay are `NOT_RUN`. Source comparisons, digest checks and the historical CSV schema validation below are `VERIFIED`.

### Contributions already present in upstream history

For these seven branches the entire change from the merge base to the fork tip matches the named upstream commit's change from its first parent. Paths, old and new modes, and both object IDs match for **every** changed entry. This also verifies whitespace and binary changes. The file-count column covers the full delta. The qualification attached to an upstream PR still applies to that PR's own package and device.

| Fork and change                                   | Fork tip   | Upstream commit                                                    | Files |
| ------------------------------------------------- | ---------- | ------------------------------------------------------------------ | ----: |
| Chorss, Series X App designation                  | `1e68fcd3` | [ef16eccd, #476](https://github.com/gianlucamazza/xllama/pull/476) |     1 |
| Chorss, optional F32 bias ADD                     | `6ed22c41` | [31af4f05, #504](https://github.com/gianlucamazza/xllama/pull/504) |    13 |
| Chorss, optional F32 RoPE and receipts            | `de912137` | [d98220f1, #511](https://github.com/gianlucamazza/xllama/pull/511) |    16 |
| EidonLabsInc, operator-declared Series X campaign | `04a5a5cb` | [1a2450f8, #491](https://github.com/gianlucamazza/xllama/pull/491) |    78 |
| tayhill1, KV benchmark settings                   | `67d413ba` | [02102431, #489](https://github.com/gianlucamazza/xllama/pull/489) |     6 |
| duranlisandro, streaming chat                     | `6add2a55` | [45b12c9f, #348](https://github.com/gianlucamazza/xllama/pull/348) |    15 |
| duranlisandro, run-scoped console logs            | `83862564` | [ba698714, #358](https://github.com/gianlucamazza/xllama/pull/358) |     9 |

`individual_stable_patch_matches` in the TSV compares individual non-merge commits against the baseline's history with `git patch-id --stable`. For example, Vetax's history includes `4db51522`, whose patch matches upstream `53a9493f` (#419). A missing match leaves semantic equivalence open. The independently implemented thread knob, debug dashboard and hybrid prefix snapshots have separate implementation credits. Historical PR head refs also identify upstream topics that survive in forks. Six forks still advertise the same FloppyLM topic at `ba0ebced`, the head of closed, unmerged upstream #301. [PR #419](https://github.com/gianlucamazza/xllama/pull/419) · [PR #301](https://github.com/gianlucamazza/xllama/pull/301) · [Contributor credits](../CONTRIBUTORS.md)

### Decisions that affect the engineering queue

- **Chorss — RESEARCH.** The remaining `feat/d3d12-perf` candidates include GPU q8 activation quantization, SwiGLU, FMA edge cases and per-op CPU timing. Qualify the counters first, then compare one opt-in candidate at a time against the current CPU reference, device limits and paired timings. The RoPE tip in the table is already integrated. [Pinned perf tip](https://github.com/Chorss/xllama/commit/d67a8fa93758cd55ee0a4632d18b8ef943e34e95) · [#590](https://github.com/gianlucamazza/xllama/issues/590)
- **Christopher Bearman — RESEARCH.** Evaluate the GPU small-op path with both the overlapping-write invalidation of quantized inputs and the guard for submissions with no activation buffer. Review flash attention independently. Previously credited MMV types and LCM are already represented. The browser UI, key-handling endpoints and queue policy change the LAN service contract and require separate decisions. [Code range](https://github.com/christopherbearman/xllama/compare/bbf0104b7caa9096c48d014c3b983d0f98d29dce...c9e7e6c7a9735de693a3452a0d4837a083b9eb29) · [#589](https://github.com/gianlucamazza/xllama/issues/589)
- **Stan / vetax-by — RESEARCH.** The default tip documents a bounded L34/L2 drift investigation. A separate worker-reuse branch retains selected diagnostic bindings across graph reuse. The Windows `CreateFile2` probe distinguishes a flushed open writer from a closed writer. The build and signing refs identify specific candidates. Keep the existing portable Reader credit in #668 and test the native CPU and Windows paths under their own gates. [Arithmetic report](https://github.com/vetax-by/xllama/blob/9b155911ca7e1364b659c8386eca9714d5bda8c5/docs/bounded-diagnostics.md) · [Worker reuse](https://github.com/vetax-by/xllama/commit/1b88fd5b644726b415a1fb660f06870b8b41cbcc) · [Windows probe](https://github.com/vetax-by/xllama/blob/f9d120fda170cee8839a9480e670c61dfe817e0b/.github/workflows/build-linux.yml) · [Acceptance sequence](research/moe-upstream-readiness.md)
- **weiting-tw — ACCEPT WITH CHANGES as historical evidence.** All 23 payloads in the contributor's SHA-256 manifest match the stored Git bytes. Its device receipt records Series X and package `1.7.0.1495`. The `provenance.json` MSIX digest matches the upstream release asset. None of the 24 files, including the manifest, has a blob ID already present under `bench/results/` on the baseline. Keep the externally reported rows and device receipt together. The nine reported weight digests match the tagged catalogue. The prompt matches its declared harness base. The upstream CSV validator accepted the inference CSVs (schema v2). The contributor explicitly marks full console/API validation, benchmark sidecars and power/thermal capture as unrun. Preserve operator-declared labels and per-row generation lengths. Qualify any subset against the open #422 comparison protocol before publication, and preserve EidonLabsInc's separately attributed campaign. [Pinned campaign](https://github.com/weiting-tw/xllama/tree/d42e60157d56ca2a663a70b1255ab4ffc41ce84f/bench/results/2026-11-15-series-x) · [Official asset digests](https://api.github.com/repos/gianlucamazza/xllama/releases/tags/v1.7.0.0) · [Tagged catalogue](https://github.com/gianlucamazza/xllama/blob/8dbb8889f79842d2692289c91972df501cfc676d/uwp/models/manifest.json) · [Series X protocol](console-validation-runbook.md#independent-series-x-acceptance-374) · [#422](https://github.com/gianlucamazza/xllama/issues/422)

To reproduce an exact-squash check, fetch the pinned baseline, fork tip and named squash into one Git object store. Set `baseline` to the upstream SHA above and `fork_tip` and `squash` to the full IDs in the TSV row. The final comparison must exit 0. This reads Git objects without checking out or executing the fork.

```bash
set -eu
evidence_dir=$(mktemp -d)
trap 'rm -r "$evidence_dir"' EXIT
merge_base=$(git merge-base "$baseline" "$fork_tip")
git diff --no-renames --raw --abbrev=40 -z "$merge_base" "$fork_tip" >"$evidence_dir/fork"
git diff --no-renames --raw --abbrev=40 -z "$squash^1" "$squash" >"$evidence_dir/main"
cmp "$evidence_dir/fork" "$evidence_dir/main"
```

## 2026-11-23: interactive GGUF thread knob

- **Chorss.** Opt-in LocalState `gguf_n_threads.txt` for interactive GGUF
  sessions (rebuilt in-tree, 2026-11-23).

## 2026-11-23: LCM scheduler

- **Christopher Bearman.** Opt-in LCM diffusion scheduler (rebuilt in-tree,
  2026-11-23).

## 2026-11-23: D3D12 MMV for IQ3_XXS, IQ4_XS, Q5_K

- **Christopher Bearman.** Extra D3D12 MMV weight types (rebuilt in-tree,
  2026-11-23).

## November 21 contributor updates

- **Chorss.** The initial fork review on 2026-11-21 inspected
  [`fe16c71`](https://github.com/Chorss/xllama/commit/fe16c71f9cf196d8130d9440e031e0c0c1e466a8)
  against upstream `20418229`. The fork at that revision included opt-in
  F32 projection bias ADD on D3D12. Chorss reported paired decode
  measurements and logit parity on Series X from a build of `b81b676`.
  Upstream checked the updated implementation on Series S before merging
  it as [`31af4f0`](https://github.com/gianlucamazza/xllama/commit/31af4f05f35ae079623375c02ae9fe1cb326a5eb).
  The [Series S acceptance record in PR #504](https://github.com/gianlucamazza/xllama/pull/504)
  covers the console self-tests, bit-for-bit logit parity and the paired
  campaign proposed in [#503](https://github.com/gianlucamazza/xllama/issues/503).
- **Christopher Bearman.** The [pinned diff](https://github.com/gianlucamazza/xllama/compare/20418229eb7f0bfc9761524be062aba131700336...christopherbearman:bbf0104b7caa9096c48d014c3b983d0f98d29dce)
  spans 25 commits ahead of upstream `20418229`. It adds quantized D3D12
  shaders, a browser chat UI and an LCM diffusion scheduler. The
  [contributor's notes](https://github.com/christopherbearman/xllama/blob/bbf0104b7caa9096c48d014c3b983d0f98d29dce/FORK-NOTES.md)
  describe the Series X results and request queuing. This review covered
  the source diff only. Upstream's LAN admission contract still applies to
  upstream builds.
- **vetax-by.** The [SSD MoE integration plan](superpowers/plans/2026-11-16-ssd-moe-upstream.md)
  tracks Stan's contribution at `61bf63a`. His console report covers a
  bounded CPU completion. The plan tracks full-checkpoint numerical parity
  and console GPU correctness separately.

## 2026-11-23: hybrid prefix snapshots

- **bjoern2088.** Hybrid-cache prefix snapshots for LFM2 API prefill reuse
  (rebuilt in-tree, 2026-11-23).

## SamirCharleston: vision-spike

Branch `vision-spike`, 18 commits on a July base, by Samir Charleston.

**Taken: llama.cpp warnings on CPU-only loads** ([#345]). `main` installed a llama log
callback only on the d3d12 path, after GPU init, so a CPU load's warnings went
to llama's default stderr logger, which UWP never shows. `install_llama_log`
(`src/bridge/llama_gpu.h`) now sets one non-throwing callback once, before the
first load on every path (session, `run_inference`, device train). It is set
exactly once because `llama_log_set` writes process-global llama and ggml state
without a lock.

**Not taken: `n_batch`/`n_ubatch` capped at `min(n_ctx, 512)` when unset.**

- The pin already defaults `n_ubatch` to 512, and chat's compute reserve is
  sized by it, so the cap buys chat nothing.
- It would cost two things:
  - Embeddings set `n_ubatch = n_batch` and truncate input to `n_batch`
    (`src/bridge/session_llama.cpp`), so `embed-bge-m3` would drop from 2048 to 512
    input tokens.
  - llama.cpp clamps an explicit `n_ubatch` to `n_batch`, so the cap would
    silently disable the `--ubatch` and `bench_ubatch.txt` knob above 512
    ([#172]).
- Qwen2.5-Coder 1.5B already passes on the console
  ([model-matrix.md](model-matrix.md)). The 3B console load is a historical
  receipt (benchmark; model under a non-commercial research licence); that
  model is not in the catalogue.
- Reopen if a console load fails at context creation on `main`.

**Not taken: `use_extra_bufts = false`.** It turns off llama.cpp's CPU repack
buffers, which gave the measured GGUF prefill and load gains
([benchmarks.md](benchmarks.md), PR #155). The fork's premise of a ~1.3 GB
second buffer is wrong: repacked weights replace the CPU weight buffer. Without
mmap there is one real transient cost. The repack buffer type is not host
memory, so the loader stages each repacked tensor in its own read buffer before
repacking it (`llama-model-loader.cpp`, one tensor at a time). That is the
largest tensor, not a model copy. Reopen with a measured load peak that this
staging pushes past the budget; the fix would then be bounded staging, not
disabling repack.

**Not taken: AppContainer mmap revival.**

- It was measured with no load or peak benefit, and reverted
  ([benchmarks.md](benchmarks.md), [uwp-constraints.md](uwp-constraints.md) §1).
- Since repack (#155) the case is weaker still: repacked weights cannot live in
  the mapping, so the mapping and the repack buffer would both be held.
- Reopen with a specific new hypothesis and a measurement on today's load path.

**Not taken as code: vision.**

- The branch adds a MobileNetV2 DirectML probe, a SmolVLM-256M caption probe
  through llama.cpp mtmd, `/v1/vision/caption`, and image context in chat.
- [ROADMAP.md](../ROADMAP.md) closed the vision workstream (H16.7) at a desk
  review. The reason was the surface budget: five new C++ surfaces against at
  most one. It was not a measured capability failure, and this branch is that
  ledger again.
- SmolVLM-256M is a desk data point for [#275]. Reopen through a single new
  input path with console numbers, not a larger demo.

## bjoern2088: Xbox One X

19 commits, by bjoern2088:

- `/arch:SSE2` in place of AVX2;
- the d3d12 shaders rebuilt as `cs_5_1` DXBC through fxc;
- `dot4add_i8packed` replaced by a scalar multiply-add.

No result on an Xbox One was published. See [positioning.md](positioning.md)
for the project's current console targets.
Taken into the shipping build, these flags
would cost Series S its AVX2 CPU kernels and the SM 6.4 packed dot used by
the measured GPU decode; a separate SKU would not, but it would be a second
build to validate and maintain for a console the project does not target.
Reopen if Xbox One becomes a goal, as a separate build lane.

## http-hadi: D3D12F

Branch `feat/d3d12-full` and its release branches vendor
`koza-coder/llama.cpp-directx12` v0.2.7:

- MIT, about 15k lines;
- nearly every ggml op, including `MUL_MAT_ID`, SSM and flash attention;
- a selector between it and `main`'s backend;
- shaders baked in CI on WARP, the software rasterizer.

The `ci-logs-*` branches are that CI's output: correctness and op coverage on
WARP, including a 1-bit 27B model, MoE and hybrid architectures. There is no
tok/s from a console. One model's perplexity differs from the CPU by 1.19%.
Upstream has already moved one release on.

**Not taken: the backend.** It would mean 15k lines of vendored code with only
emulator evidence, a second GPU path beside the measured one, and shader
baking that relies on WARP posing as an AMD GPU.

**Used as design input for [#313].** Its tiled matmul dequantizes each weight
once into groupshared memory, which is the fix #313 needs: today's prefill
re-reads weights per column. It computes in float after dequantizing, though,
while `main` ships int8 dot products held to rel ≤ 1e-5 against the CPU's q8
path (Gate A in [gguf-gpu-decode.md](gguf-gpu-decode.md)). Both reviews
recommended a multi-column int8 kernel in `main`'s own shaders, with these
conditions:

- same Gate A;
- one column keeps the current GEMV, so decode does not move;
- a prefill margin declared per model before measuring;
- measured in the UI process.

Its MoE and SSM kernels are evidence for [#273] and [#275], not a plan.

## maxmorrison74: xllama-on-steroids

Fork [xllama-on-steroids](https://github.com/maxmorrison74/xllama-on-steroids)
and closed PR [#351](https://github.com/gianlucamazza/xllama/pull/351), by
Max Morrison. The useful idea was an on-console view of the resident model,
LAN activity, and inference statistics. That view is rebuilt in-tree as an
**opt-in debug dashboard** (default off; chat UI unchanged when off; real
readings only). Credit: `CHANGELOG.md`, `CONTRIBUTORS.md`.

**Not taken:** the "Xllama on Steroids" rebrand (DisplayName, AppxManifest
identity, version, workflow artifact names, README), the packaged background
image, the soundtrack, or the footer signature. Process-wide compute admission
from the same fork is a separate PR and is not required here.

## vetax-by: demand-loaded MoE experts

Branch `codex/ua50-ssd-moe` at `bfbd0f8`, 22 commits by vetax-by on 2026-11-14
and 2026-11-15. It is based on `4db5152`, the source of package 1.7.0.1495, and
keeps the llama.cpp pin `d812350`. Against `main` `289b51b` it is 23 ahead and
12 behind.

The fork runs a routed MoE checkpoint whose weight file is larger than the
application's memory:

- A provider is installed before tensor loading. Shared tensors stay resident;
  the routed expert matrices are read on demand into a bounded cache (2 to 512
  slots).
- The CPU `MUL_MAT_ID` path takes an expert slice from that cache and holds it
  until the worker threads finish.
- Reads are overlapped Windows reads from a file held open for the whole
  session, with a SHA-256 of that held file (BCrypt) before and after.
- A `CpuExpertSession` sits in front of the ordinary factory in
  `Session::create`, and `SessionHub` remembers a failed expert load so that it
  is not retried automatically.
- Headless developer modes, selected by flag files in LocalState, run one fixed
  prompt and write a private result file.

The change is carried as twelve ordered patches under `ua50/patch/`, locked by
`ua50/PATCH-LOCK.json`. Five of them patch llama.cpp: the model loader,
`llama-model.cpp`, `llama.cpp`, `ggml-alloc.c`, the ggml CPU backend, and a new
`src/ua50/` directory. The fork's workflow checks out upstream `4db5152`
separately and applies the patches there. The branch itself is not a build
tree: `include/xllama/cpu_expert_session.h` includes
`ua50/owned_expert_load.h`, which exists only after the llama.cpp patches are
applied. The fork's tests and fakes are not published, and `tests/` is
unchanged.

**Evidence the fork publishes** (`docs/ua50-ssd-moe.md` in the fork):

- Five manual Windows runs that compiled, linked and packaged, each linked from
  that document.
- One bounded generation on "a developer console"; the console family is not
  named. The model was LFM2.5-24B-A2B Q4 on the CPU with one thread, a context
  of at most 512 tokens, at most 384 sampled tokens and a two-slot cache. The
  run produced a closed thinking section and a final text, then tore down
  normally.
- No tok/s, no peak working set, no raw log and no comparison with a resident
  load. The cache A/B profiles were built and not run.

The fork states its own limits: 4K to 8K context and 5 tok/s are goals, and it
calls none of them demonstrated.

**Not taken: the runtime.**

- [#273] reopens only for a GGUF that runs on the current llama.cpp with no
  fork. This is a port inside llama.cpp's loader and CPU backend, to be carried
  across every pin bump.
- [ssd-inference-assessment.md](ssd-inference-assessment.md) §5 waits for an
  upstream streaming engine (llama.cpp PR #25294 or a successor). A private
  port does not meet that condition.
- No number exists to hold against the gate: peak working set, decode against
  the dense peer and TTFT are all unmeasured.
- The expert path buffers tokens until the turn ends, so it does not stream. It
  refuses tools, KV reuse, LoRA and GPU layers. That is a second session type
  beside the one resident session, with less than the product path offers.
- `same_load` compares the `cpu_experts` pointer, so two equal opt-ins held in
  different objects count as different loads.

**Not taken: the signing lane.** `cpu-pilot-signing.yml` signs an update copy
and a recovery copy of the fork's packages with a certificate generated on the
hosted runner. Those packages are built from upstream sources at version
1.7.0.0 and are not upstream releases; the fork's README says so.

**Kept as a data point.** This is the first report of a model larger than RAM
completing a turn on a console through explicit expert streaming. It is a
third-party summary without raw data, so it changes no verdict in [#273] or in
the SSD assessment.

**Noted, no action.** The fork adds LFM2.5 A2B to the always-thinking families.
`main` matches `a1b` only (`model_is_thinking`, `src/bridge/chat_prompt.cpp`).
No A2B model is in the catalogue, so nothing is wrong today.

Reopen with tok/s and peak working set from a named console, with raw logs, at
the product `n_ctx`, against the dense peer in [#273]. A merged upstream
streaming engine reopens it independently.

## EgbertJiang: Xbox One S

Branch `codex/xbox-one-s-compat` at `1e72e2d`: one commit, authored as "Codex"
on 2026-11-08, on the v1.6.0.0 base `a13d237` with that base's llama.cpp pin
`b29c606`. It is 125 commits behind `main`. Most of its 29,948 added lines are
seven generated shader headers.

The commit backports upstream's d3d12 ggml backend to the older pin; the fork
names upstream `c7e7160` as its source. It then changes four things for a
console without AVX2 and Shader Model 6.4:

- `dot4add_i8packed` becomes four scalar signed-byte products
  (`shaders/ggml_d3d12_common.hlsli`).
- The shaders are compiled as `cs_5_1` DXBC with fxc at `/Od`, run through
  Wine. The script checks the bytecode version and writes the real container
  type into each header. [bjoern2088](#bjoern2088-xbox-one-x)'s headers did not
  agree with their own build script; these do.
- A `-CpuTarget AVX|Baseline` build option replaces the fixed `/arch:AVX2` in
  the app and in ggml. The default stays AVX2.
- Every D3D12 buffer is allocated 256 bytes larger. The comment says a One S
  probe "lost the final logical DWORD" without the extra space.

The same commit carries unrelated product changes: a browser chat page served
at `/chat`, a service sidebar in the console UI, a `models-root.txt` file that
points the app at a second model directory, and a Gemma 4 chat template.

**Evidence the fork publishes** (its `docs/gguf-gpu-decode.md` and
`patches/xbox-one-s/benchmark-summary.csv`). Package 1.6.0.1063 ran on an
Xbox One S. All 14 backend selftests passed with a maximum relative error of
about 2.61e-7. With a context of 512, 6 threads, `ubatch` 64 and 64 generated
tokens:

| Model                | CPU tok/s | GPU hybrid tok/s | GPU layers requested |
| -------------------- | --------: | ---------------: | -------------------: |
| LFM2.5-1.2B Q4_K_M   |     11.88 |            17.83 |                   99 |
| LFM2.5-350M Q4_K_M   |     29.43 |            34.61 |                    1 |
| Qwen 3.5 0.8B Q4_K_M |      9.94 |            10.09 |                   99 |

These are the fork's numbers, not upstream measurements:

- Each placement was run once. The Qwen CPU figure comes from an earlier build.
- The device logs are private, and the CSV rows keep a hard-coded Series S host
  label.
- The package is a Linux cross-build. The fork says that Windows MSBuild and
  the Linux CLI were not validated for this port. Upstream measures only the CI
  MSVC package ([crossbuild-console.md](crossbuild-console.md)).

**Not taken: the port.** The verdict is the one given for
[bjoern2088](#bjoern2088-xbox-one-x). The product targets Series S, and the
scalar dot and the `cs_5_1` shaders would replace kernels that the Series S
numbers depend on. The fork does supply what that review said was missing, a
result from an Xbox One. Reopen as a separate build lane if Xbox One becomes a
goal.

**Not taken: the unrelated product changes.** The `/chat` page adds a LAN
surface over the non-streaming route. The sidebar is a UI redesign. A second
model root is a product decision, not a compatibility fix. Each would need its
own PR against current `main`.

**Taken: the Gemma 4 chat template.** `chat_format_for` gave every Gemma id
the Gemma 3 format, including the catalogue's `gemma4-e2b`. In the Gemma 4
vocabulary `<start_of_turn>` is seven text tokens and `<|turn>` is one special
token, so the model received no turn structure. `main` now selects `<|turn>` and
`<turn|>` with a dedicated system turn for Gemma 4 ids, matching the
`chat_template.jinja` of `google/gemma-4-E2B-it`. The fix is rebuilt in-tree
with its own tests. Credit: `CHANGELOG.md`, `CONTRIBUTORS.md`.

**Leads for `main`.** None is imported here; each needs its own check and PR.

- **`EnsureModelAsync` returned nothing (fixed).** In `uwp/MainPage.cpp` the
  function was declared `fire_and_forget` and contained no `co_await` or
  `co_return`, so it was an ordinary function that ran off its end, which is
  undefined behaviour. The fork reported a trap under Clang after model
  provisioning and added `co_return`; `main` now does the same.
- **`base64 -w0` is GNU-only.** `scripts/deploy.sh` and other scripts use it.
  The fork pipes plain `base64` through `tr -d '\r\n'` so that deployment works
  from macOS.
- **Buffer tail.** `main` pads weight tensors by 16 bytes
  (`weights_alloc_size`, `src/bridge/ggml_d3d12_buffers.cpp`) and the Series S
  selftests pass. Check this first if a selftest loses a tail element on new
  hardware, Series X included ([#374]).

[#172]: https://github.com/gianlucamazza/xllama/issues/172
[#273]: https://github.com/gianlucamazza/xllama/issues/273
[#274]: https://github.com/gianlucamazza/xllama/issues/274
[#275]: https://github.com/gianlucamazza/xllama/issues/275
[#313]: https://github.com/gianlucamazza/xllama/issues/313
[#345]: https://github.com/gianlucamazza/xllama/pull/345
[#374]: https://github.com/gianlucamazza/xllama/issues/374
[#479]: https://github.com/gianlucamazza/xllama/issues/479
[#481]: https://github.com/gianlucamazza/xllama/issues/481

## 2026-11-07 pinned re-review: bjoern2088

Compared upstream `ea40b28deb5c9601863dd5b99709360b1bdee5bf` with
`bjoern2088/main` at `43cbd38b70301fe6308db35af9be657f07624725`.
Merge base: `ebc6a6eb18269576a78d9e3c78d678c509673de0`.
`git rev-list --left-right --count` reports 57 upstream-only and 19 fork-only
commits. These are ancestry counts, not a count of applicable improvements.
No branch was imported or merged. No Xbox, D3D12, compiler or performance
execution was performed during this review.

### Exclusive commits (newest first)

| Commit    | Scope                                                                    |
| --------- | ------------------------------------------------------------------------ |
| `43cbd38` | SM5.1-compatible reduction; 1D groupshared array, manual reduction steps |
| `5ef051b` | fxc trivial-shader CI diagnostic                                         |
| `780c53e` | fxc-compatible load helpers and sign extension                           |
| `935e50b` | Find fxc.exe in SDK                                                      |
| `47e7064` | Use fxc for DXBC targets                                                 |
| `7ab471d` | CI cs_5_1 DXBC rebuild                                                   |
| `6cf2224` | Shader script cs_5_1 DXBC rebuild                                        |
| `5cce1c0` | Earlier CI cs_6_0 rebuild                                                |
| `8e451ef` | Earlier script cs_6_0 rebuild                                            |
| `279b0f2` | q6_k t128 generated header                                               |
| `28271c6` | q6_k t64 generated header                                                |
| `ffddd3f` | q4_k t128 generated header                                               |
| `c69a347` | q4_k t64 generated header                                                |
| `9c50a4e` | q4_0 t128 generated header                                               |
| `538a1d8` | q4_0 t64 generated header                                                |
| `3a93777` | get_rows_q6_k generated header                                           |
| `184b515` | Common shader scalar dot and compatibility changes                       |
| `10b1b5f` | xllama UWP AVX2 to SSE2                                                  |
| `4512fab` | ggml UWP AVX2 to SSE2                                                    |

### Technical verdict

The fork is an Xbox One X compatibility experiment. It adds no multi-column
weight reuse and no new quantization format. The existing upstream Q4_0/Q4_K/Q6_K
kernels already use CPU-quantized q8 activations. `SV_GroupID.y` still selects one
activation column; #313 is open and remains an independent optimization.

The diff from the merge base touches 12 files: two UWP vcxproj files, the package
build action, shader compiler script, common HLSL include, and seven generated
headers. It replaces both UWP `/arch:AVX2` options with `/arch:SSE2`, replaces
`dot4add_i8packed` by four signed scalar products, flattens the groupshared
reduction array, manually enumerates the reduction steps, and double-loads
aligned words in `ld32`/`xld32` even when the requested address is aligned.
Those changes target compatibility, with potential Series S regressions that
have not been measured here. They must not replace the shipping Series S lane.

The seven checked-in headers all say `AUTO-GENERATED by compile_sm60.sh`,
`cs_6_0`, and `bytes DXIL`. No `compile_sm60.sh` is tracked in that fork.
Parsing the DXBC container chunk table of every header confirms a `DXIL` chunk
in all seven blobs. Meanwhile the fork's current gpugemv shader compile script
(replaced here by `scripts/compile-shaders.py`) and CI action generate cs_5_1
through fxc.
Therefore checked-in blobs and current regeneration instructions do not describe
one reproducible shader build. The leading `DXBC` container magic alone does
not distinguish legacy shader bytecode from a DXIL container. An import would
require an explicit shader profile/backend identity and fresh artifact receipts.

The present script also labels fxc output as `DXIL` and retains `_dxil` names.
The CI discovers the newest installed fxc instead of pinning/recording a known
compiler identity. A successful fxc compilation is a build result; it is not
proof of console pipeline creation, numerical correctness, or speed.

No new benchmark/result files differ from the merge base. Existing Series S
receipts cannot validate a different ISA, shader model, compiler or Xbox One X.
The prior decision in this document remains: no automatic import; reopen Xbox
One only as a separately scoped build lane if it becomes a product goal.

### Isolated experiment gates

For #313, extend upstream's existing shaders and selftest instead of importing
this compatibility branch. Preserve current one-column GEMV for decode; add a
selectable tiled multi-column int8 path with an explicit fallback. The owning
contract remains `docs/gguf-gpu-decode.md`; this review does not redefine its
historical gate outcomes.

Before any console comparison, require host emulation vs ggml q8 dot for all
three types, 64/128 threads, columns 1/7/512, boundary rows, strides and invalid
shape rejection. Run the existing console selftest with the declared Gate A
(rel <= 1e-5; GET_ROWS bitwise); rerun H9 on the gate models and shipping UI
process. Predeclare per-model prefill gain, acceptable decode noninferiority,
TTFT and memory budgets before collecting any optimized result. Include short
prompts so tiling overhead cannot disappear behind long-prompt averages.

Record source include hashes, generated blob hashes, compiler version/binary
hash, complete compile flags, entry point, profile, macro definitions, upstream
and experiment SHAs, model hashes, package identity/hash, device family, timing
scope, warmup, all raw repeats and failed/excluded runs. Compare randomized or
alternating matched baseline/experiment arms with confidence intervals. Keep
Series S, Series X and host analyses separate. Publish a negative or inconclusive
result as such. Hardware absence blocks promotion and the stable release gate;
it does not justify extrapolating host results.

## Live public fork inventory, 2026-11-07

The GitHub REST fork collection returned 10 public forks (all represented below). Branches were enumerated and comparisons pinned against upstream `ea40b28deb5c9601863dd5b99709360b1bdee5bf`. Ahead/behind are ancestry counts; squash-merged equivalents can remain ahead. Comparisons inspect commit subjects and changed-file scope; they do not imply full code or hardware validation.

| Fork / branch                                                                           | SHA                                        | Ahead / behind |
| --------------------------------------------------------------------------------------- | ------------------------------------------ | -------------- |
| `weiting-tw/xllama` / `ccr-dc7c3963-oookvu`                                             | `c48a6aca6c733db6512afcd5f5018c5e13233509` | 1 / 9          |
| `weiting-tw/xllama` / `main`                                                            | `da1aec40b84207b494f954c01ca5449783be90b8` | 0 / 9          |
| `maxmorrison74/xllama-on-steroids` / `codex/process-compute-admission-macos-build`      | `02ae793efed85b1de7bc0e880aebb966355eaeb2` | 1 / 34         |
| `maxmorrison74/xllama-on-steroids` / `codex/xllama-on-steroids-branding`                | `b8aad358b1b3f6a790a921a2c3aba38d7b664d57` | 17 / 34        |
| `maxmorrison74/xllama-on-steroids` / `dependabot/submodules/version-updates-dd6c1a1710` | `ab41616326a785ef41445cc7c0a47b920989992c` | 1 / 34         |
| `maxmorrison74/xllama-on-steroids` / `feat/floppylm-training`                           | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 71         |
| `maxmorrison74/xllama-on-steroids` / `feat/moe-xbox-smoke-probe`                        | `5cba82fc1c69d39b6f4331fc43d8c0460b4f7fd9` | 22 / 34        |
| `maxmorrison74/xllama-on-steroids` / `main`                                             | `574b492b4a158442bfe13e8100ab87286036af8a` | 2 / 34         |
| `t91012696-glitch/xllama` / `feat/floppylm-training`                                    | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 71         |
| `t91012696-glitch/xllama` / `main`                                                      | `d6593de281b5b0b0bfbd249ed153512772dc162c` | 1 / 34         |
| `duranlisandro/xllama_matrix` / `build/head-20261016`                                   | `5271350761f75da6953a1644ea12f72e2bdd334f` | 0 / 34         |
| `duranlisandro/xllama_matrix` / `fix/347-run-scoped-logs`                               | `8386256442fa7bdf299f608fc42253693ee3fc96` | 2 / 29         |
| `duranlisandro/xllama_matrix` / `main`                                                  | `5271350761f75da6953a1644ea12f72e2bdd334f` | 0 / 34         |
| `duranlisandro/xllama_matrix` / `pr/sse-chat-streaming`                                 | `6add2a55b18e0a28724c6bc88047a9350ebd177d` | 12 / 34        |
| `http-hadi/xllama` / `feat/d3d12-full`                                                  | `750c20bc3df2637c7a11443c4a4cc038d7125373` | 8 / 57         |
| `http-hadi/xllama` / `feat/floppylm-training`                                           | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 71         |
| `http-hadi/xllama` / `gpu-for-all`                                                      | `3aecc96d9a1dd2af58de15e82cdfd30a7c49ae12` | 3 / 57         |
| `http-hadi/xllama` / `gpu-only-fix`                                                     | `0bded61bb152c252718e2e6d4f056ab716caeff8` | 18 / 57        |
| `http-hadi/xllama` / `main`                                                             | `ebc6a6eb18269576a78d9e3c78d678c509673de0` | 0 / 57         |
| `http-hadi/xllama` / `package/d3d12f`                                                   | `0bded61bb152c252718e2e6d4f056ab716caeff8` | 18 / 57        |
| `http-hadi/xllama` / `probe/no16`                                                       | `750c20bc3df2637c7a11443c4a4cc038d7125373` | 8 / 57         |
| `http-hadi/xllama` / `probe/warp`                                                       | `33f4ce87651b0d060b2e75e37065a79e87380a2f` | 2 / 57         |
| `http-hadi/xllama` / `release/d3d12f`                                                   | `750c20bc3df2637c7a11443c4a4cc038d7125373` | 8 / 57         |
| `bjoern2088/xllama` / `main`                                                            | `43cbd38b70301fe6308db35af9be657f07624725` | 19 / 57        |
| `hjotha/xllama-1` / `feat/floppylm-training`                                            | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 71         |
| `hjotha/xllama-1` / `main`                                                              | `83cac358f0cf0a314220a28cb37eaac1509c245c` | 0 / 65         |
| `SamirCharleston/xllama` / `main`                                                       | `4bad1d58d3c38dbab3d484e1dab5a611cc20c58e` | 0 / 99         |
| `SamirCharleston/xllama` / `vision-spike`                                               | `c104faed1ff83d8efbf15908ad644d32d764f67c` | 18 / 99        |
| `mr-wfj/xllama` / `main`                                                                | `4bad1d58d3c38dbab3d484e1dab5a611cc20c58e` | 0 / 99         |
| `nyzxor/xllama` / `main`                                                                | `1b3ecbc4f1b1cc71aa9063bd2b8dd7fa9356ba7d` | 0 / 659        |

- **weiting-tw/xllama:** Laya host feasibility spike; compare against upstream decision-model spike before any new issue/import. Host-only feasibility does not establish console support.
- **maxmorrison74/xllama-on-steroids:** Branding/UI changes remain out of scope; compute-admission idea already rebuilt upstream. MoE/layer-streaming prototype and claimed Series X resource receipts need separate validation; no inference acceptance inferred.
- **t91012696-glitch/xllama:** Exclusive main change hard-codes build_revision to 2000 instead of github.run_number; reject for upstream because it breaks per-build unique version stamping. Training branch matches upstream feature branch pin.
- **duranlisandro/xllama_matrix:** Run-scoped logs and SSE work were already handled upstream; ancestry-exclusivity is not missing functionality after squash merges. Compare semantic deltas before opening duplicates.
- **http-hadi/xllama:** D3D12F remains separate vendored backend with WARP/CI evidence; no console throughput established. Use tiled kernel ideas only after own q8 Gate A experiment.
- **bjoern2088/xllama:** Compatibility-only Xbox One X experiment; not imported. Detailed pinned review above.
- **hjotha/xllama-1:** Main has no exclusive commits; training branch matches upstream feature branch pin.
- **SamirCharleston/xllama:** Existing vision-spike decision unchanged; load warnings already rebuilt upstream. No automatic import of context cap, repack or mmap changes.
- **mr-wfj/xllama:** No exclusive commits; no action.
- **nyzxor/xllama:** No exclusive commits; no action.

http-hadi also has 36 `ci-logs-*` branches. Their tips were enumerated in the branch listing; these are diagnostic output lanes, not separate product candidates. No shader or console claim is inferred from their names.

The maxmorrison74 `feat/moe-xbox-smoke-probe` branch (`5cba82fc1c69d39b6f4331fc43d8c0460b4f7fd9`) adds `bench/results/20261102T103941Z-series-x-streaming/`. Read-only inspection of `run.json` and `device-os-info.json` finds a declared Xbox Series X resource-probe run, package `GianlucaMazza.xllama_1.6.1.12_x64__pj67f1fcj4n14`, OS-info Platform `Xbox Series X`, and an explicit caveat that raw CSVs were hard-coded `xbox-series-s`. These are third-party fork receipts for RAM ceiling and disk bandwidth; they are not a test of upstream main, inference correctness, model load, console/API gates, or release candidate. Keep the raw labels and caveat intact. Request exact source/package hashes and rerun the upstream acceptance protocol before satisfying #374 or changing upstream hardware wording.

## Inventory addendum, 2026-11-15

The fork collection now returns 12 public forks. Two are new since the
inventory above. Comparisons are pinned against upstream
`289b51ba1147d8575de5245e81866955b7910ac0`.

| Fork / branch                                    | SHA                                        | Ahead / behind |
| ------------------------------------------------ | ------------------------------------------ | -------------- |
| `vetax-by/xllama` / `codex/ua50-ssd-moe`         | `bfbd0f8436ae4dffb5e08c6c72f92dbbe6230877` | 23 / 12        |
| `vetax-by/xllama` / `main`                       | `289b51ba1147d8575de5245e81866955b7910ac0` | 0 / 0          |
| `EgbertJiang/xllama` / `codex/xbox-one-s-compat` | `1e72e2da6fafecc2ef8a5a7a3e23f52746430150` | 1 / 125        |
| `EgbertJiang/xllama` / `main`                    | `24a622cdd19931270555ba9fc128b648f9998414` | 0 / 25         |

- **vetax-by/xllama:** demand-loaded MoE experts on the CPU; not imported.
  One of its 23 commits is upstream's own `4db5152`, counted as ahead because
  `main` holds it as a squash. Review [above](#vetax-by-demand-loaded-moe-experts).
- **EgbertJiang/xllama:** Xbox One S compatibility experiment; not imported.
  Review [above](#egbertjiang-xbox-one-s).

The ten forks listed on 2026-11-07 have no new commits. Their behind counts
grew with `main`; their ahead counts and verdicts are unchanged.

## Second pass, 2026-11-15

A later check on the same day, against `main` `e12cf3d`. The collection
returns 13 public forks. Two things changed; every other fork is at the
commit recorded above.

### EidonLabsInc: first Series X runs (PR #448)

`EidonLabsInc/xllama` `main` at `08baa0c`, one commit, opened as
[#448](https://github.com/gianlucamazza/xllama/pull/448) after
[Discussion #434](https://github.com/gianlucamazza/xllama/discussions/434).
It adds two CSVs and no code: LAN-API runs of package
1.7.0.1495 on a Series X, for `lfm25-350m` and `lfm25-1.2b-instruct`.

This is the first inference data from a Series X and the most useful fork
contribution so far. It is not accepted evidence yet:

- The rows are labelled `xbox-series-x`. `bench/README.md` requires
  `xbox-series-x-declared` for an operator-declared device.
- No Device Portal or OS receipt accompanies the rows, which the
  [acceptance protocol](console-validation-runbook.md#independent-series-x-acceptance-374)
  requires before they count as Series X evidence.
- Two of the three SHA-256 values in the PR text are 66 and 85 hex digits
  long, so they are not valid digests.
- The canonical file leaves the rate columns empty (the runs are end-to-end
  timings, which the contributor correctly keeps out of `decode_tok_s`), and
  its `run_index` 1 to 3 repeats across batches. It must stay out of the
  summary selectors.
- The runs before and after the app was marked as a Game package differ.
  The PR calls this a correlation; the cause is not established.

Not checked here: the raw records behind the CSVs, and anything on a Series X.
Later the same day the owner accepted Series X as supported on the strength of
these runs. The rows were imported with the `xbox-series-x-declared` label;
the receipt and digests are still missing, so they remain a declaration and
not a project measurement ([positioning.md](positioning.md#series-x)).

### vetax-by: five more commits, verdict unchanged

`codex/ua50-ssd-moe` moved from `bfbd0f8` to `385a4f5` (28 ahead, 26 behind).
The new commits add a synchronous selected-expert GPU bridge inside the CPU
graph and an adapter-identity probe, as three more patches (fifteen in
total), plus signing-recipe changes. The fork still patches llama.cpp,
reports no tok/s or peak memory, adds no tests and describes itself as
compile and package only. None of the conditions for reopening it is met.

### vetax-by: first Series S CPU results, 2026-11-16

The branch head is now `61bf63a` (one more commit: a configurable
single-turn CPU/hybrid generation API, Windows build only). In
[Discussion #435](https://github.com/gianlucamazza/xllama/discussions/435)
the author reports the first console runs of the streamed-expert path: a
24B/A2B Q4_K_M MoE on a Series S, CPU only, one worker, the nonfused path
and a 512-token context. The figures are the author's summary; no raw logs
are in this repository.

- A full single turn ends on the model's own EOS/EOT with a normal teardown;
  repeated runs of one configuration give identical outputs and routes.
- A 512-slot expert cache hits about 35 % of acquisitions (a 2-slot cache:
  none) and cuts logical reads from about 213 to 138 GB. Time to the first
  token falls from about 70 to 49 s; about 1.0 s per later token.
- Highest sampled application memory about 2.01 GiB against the 5 GiB limit
  (sampled, not a proven peak).
- No full-checkpoint resident-versus-streamed logit comparison yet; the GPU
  expert path is built but has not run on a console.
- Console testing is paused: Developer Mode sign-in fails with `0x80004005` on the
  author's Series S.

Against the reopen conditions above: the console is now named, but the rate
(about 1 tok/s) comes from a deliberately constrained configuration at a
non-product `n_ctx`, the memory figure is sampled, and the raw logs are not
published. The [#273] verdict and the SSD assessment are unchanged. It is a
capacity result, a model larger than the app memory limit completing a turn,
not a speed result against the dense peer. The maintainer reply agrees
to start from the provider/cache foundation (#479) and to reproduce the CPU
path on a project console.

**Reproduced on a project console, same day.** The seventeen patches, built
by this repository's CI and installed in place on a project Series S, gave
the same turn with both cache profiles: identical tokens, 67.6 / 48.5 s to the
first token, 0.72 / 1.00 tok/s, 0 / 39330 hits of 112176 requests
([evidence](research/evidence/2026-11-16-moe-24b-console/README.md)). The
author's figures stand; the #273 verdict is still unchanged, for the reasons
above.

## Inventory addendum, 2026-11-26

The fork collection returns 18 public forks. Comparisons are pinned against
upstream `8f95f9ccd9ba2abec0569ba4f7726428d0a87eb0`. The table lists every
branch with commits ahead of it. http-hadi's `ci-logs-*` branches are left
out, as on 2026-11-07. mr-wfj and nyzxor have no commits ahead.

| Fork / branch                                                                           | SHA                                        | Ahead / behind |
| --------------------------------------------------------------------------------------- | ------------------------------------------ | -------------- |
| `christopherbearman/xllama` / `main`                                                    | `96d31a78bd31ef3b0edbeebc8a2adad8b4df7321` | 37 / 42        |
| `UMEBOSHIISAN/xllama` / `cursor/decision-models-spike-8b6e`                             | `61751c1d505443802df2144f784dac9bff0e8692` | 4 / 159        |
| `UMEBOSHIISAN/xllama` / `diag/c4-dispatch-timing`                                       | `89be43d48852f8823db52e549c5c4d04437dc5df` | 12 / 65        |
| `UMEBOSHIISAN/xllama` / `feat/d3d12-dispatch-layer`                                     | `83cd7a755928e900e4b9388dbaa71f18d8ed8450` | 1 / 53         |
| `UMEBOSHIISAN/xllama` / `feat/d3d12-multicolumn-prefill`                                | `773a284d3e697565d7edcf5b2eeb1b869d8e531f` | 10 / 75        |
| `UMEBOSHIISAN/xllama` / `feat/d3d12-phase-counters`                                     | `9a96551df722255eb930e81781d9e6354c9702b4` | 6 / 105        |
| `UMEBOSHIISAN/xllama` / `feat/floppylm-training`                                        | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 200        |
| `UMEBOSHIISAN/xllama` / `fix/idle-loading-bar-animation`                                | `46c939520c8ba37b146b85034fe9dac20ec8c00f` | 1 / 96         |
| `xdrury-du/xllama-xbox-one` / `codex/ministral3-one-x`                                  | `591209cfac93b203d18ff2ac98be54d6d174b4b7` | 3 / 51         |
| `xdrury-du/xllama-xbox-one` / `codex/ministral-one-x-experiments`                       | `1591b43c153d9fec1d1e1223d2bb9147b984d8de` | 16 / 51        |
| `xdrury-du/xllama-xbox-one` / `codex/one-x-gpu-probe`                                   | `dd840091fe4472e1875367dcd15a55b7cd23b5b8` | 4 / 51         |
| `xdrury-du/xllama-xbox-one` / `codex/xbox-one-cpu-baseline`                             | `af4e5ba762c676526c9461153f85adc9f931486b` | 2 / 51         |
| `tayhill1/xllama` / `fix/kv-benchmark-settings`                                         | `67d413ba5160fad7519173a8b1ca3d731c66df27` | 1 / 53         |
| `Chorss/xllama` / `chore/claude-harness`                                                | `8c095c44f215b2e0ef200cba9621875d3f89668d` | 1 / 35         |
| `Chorss/xllama` / `cursor/decision-models-spike-8b6e`                                   | `61751c1d505443802df2144f784dac9bff0e8692` | 4 / 159        |
| `Chorss/xllama` / `docs/series-x-app-designation`                                       | `1e68fcd343b6ee6a34c750ff369cb873a099d310` | 5 / 55         |
| `Chorss/xllama` / `feat/d3d12-bias-add-gpu`                                             | `6ed22c41f99566ba1fa3006539b0f0340e7dcbee` | 8 / 42         |
| `Chorss/xllama` / `feat/d3d12-multicolumn-prefill`                                      | `773a284d3e697565d7edcf5b2eeb1b869d8e531f` | 10 / 75        |
| `Chorss/xllama` / `feat/d3d12-perf`                                                     | `d67a8fa93758cd55ee0a4632d18b8ef943e34e95` | 29 / 35        |
| `Chorss/xllama` / `feat/d3d12-phase-counters`                                           | `9a96551df722255eb930e81781d9e6354c9702b4` | 6 / 105        |
| `Chorss/xllama` / `feat/d3d12-rope-gpu`                                                 | `de912137c74b26251046791f772ed55f9da17f3c` | 16 / 28        |
| `Chorss/xllama` / `feat/floppylm-training`                                              | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 200        |
| `Chorss/xllama` / `feat/session-threads-knob`                                           | `825c3a5ff588bd76dc3d875977797a19b64734fe` | 1 / 65         |
| `Chorss/xllama` / `fix/idle-loading-bar-animation`                                      | `46c939520c8ba37b146b85034fe9dac20ec8c00f` | 1 / 96         |
| `EidonLabsInc/xllama` / `main`                                                          | `04a5a5cb76ae3367206847daccb2c4387906ed1a` | 9 / 51         |
| `vetax-by/xllama` / `codex/ua50-ssd-moe`                                                | `9b155911ca7e1364b659c8386eca9714d5bda8c5` | 56 / 111       |
| `EgbertJiang/xllama` / `codex/xbox-one-s-compat`                                        | `1e72e2da6fafecc2ef8a5a7a3e23f52746430150` | 1 / 224        |
| `weiting-tw/xllama` / `ccr-dc7c3963-oookvu`                                             | `c48a6aca6c733db6512afcd5f5018c5e13233509` | 1 / 138        |
| `weiting-tw/xllama` / `seriesx-validation`                                              | `d42e60157d56ca2a663a70b1255ab4ffc41ce84f` | 2 / 72         |
| `maxmorrison74/xllama-on-steroids` / `codex/process-compute-admission-macos-build`      | `02ae793efed85b1de7bc0e880aebb966355eaeb2` | 1 / 163        |
| `maxmorrison74/xllama-on-steroids` / `codex/xllama-on-steroids-branding`                | `b8aad358b1b3f6a790a921a2c3aba38d7b664d57` | 17 / 163       |
| `maxmorrison74/xllama-on-steroids` / `dependabot/submodules/version-updates-dd6c1a1710` | `ab41616326a785ef41445cc7c0a47b920989992c` | 1 / 163        |
| `maxmorrison74/xllama-on-steroids` / `feat/floppylm-training`                           | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 200        |
| `maxmorrison74/xllama-on-steroids` / `feat/moe-xbox-smoke-probe`                        | `5cba82fc1c69d39b6f4331fc43d8c0460b4f7fd9` | 22 / 163       |
| `maxmorrison74/xllama-on-steroids` / `main`                                             | `574b492b4a158442bfe13e8100ab87286036af8a` | 2 / 163        |
| `t91012696-glitch/xllama` / `feat/floppylm-training`                                    | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 200        |
| `t91012696-glitch/xllama` / `main`                                                      | `d6593de281b5b0b0bfbd249ed153512772dc162c` | 1 / 163        |
| `duranlisandro/xllama_matrix` / `fix/347-run-scoped-logs`                               | `8386256442fa7bdf299f608fc42253693ee3fc96` | 2 / 158        |
| `duranlisandro/xllama_matrix` / `pr/sse-chat-streaming`                                 | `6add2a55b18e0a28724c6bc88047a9350ebd177d` | 12 / 163       |
| `http-hadi/xllama` / `feat/d3d12-full`                                                  | `750c20bc3df2637c7a11443c4a4cc038d7125373` | 8 / 186        |
| `http-hadi/xllama` / `feat/floppylm-training`                                           | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 200        |
| `http-hadi/xllama` / `gpu-for-all`                                                      | `3aecc96d9a1dd2af58de15e82cdfd30a7c49ae12` | 3 / 186        |
| `http-hadi/xllama` / `gpu-only-fix`                                                     | `0bded61bb152c252718e2e6d4f056ab716caeff8` | 18 / 186       |
| `http-hadi/xllama` / `package/d3d12f`                                                   | `0bded61bb152c252718e2e6d4f056ab716caeff8` | 18 / 186       |
| `http-hadi/xllama` / `probe/no16`                                                       | `750c20bc3df2637c7a11443c4a4cc038d7125373` | 8 / 186        |
| `http-hadi/xllama` / `probe/warp`                                                       | `33f4ce87651b0d060b2e75e37065a79e87380a2f` | 2 / 186        |
| `http-hadi/xllama` / `release/d3d12f`                                                   | `750c20bc3df2637c7a11443c4a4cc038d7125373` | 8 / 186        |
| `bjoern2088/xllama` / `jarvis-fast`                                                     | `6b559031911ee88fddc8e9614787de8f5baa1db5` | 22 / 186       |
| `bjoern2088/xllama` / `jarvis-snapshot`                                                 | `77b4701c32afbc396100bf70f1bf98685c69130a` | 20 / 186       |
| `bjoern2088/xllama` / `main`                                                            | `43cbd38b70301fe6308db35af9be657f07624725` | 19 / 186       |
| `hjotha/xllama-1` / `feat/floppylm-training`                                            | `ba0ebcedb385aca2e9646cec65b3a11fc7b6db89` | 8 / 200        |
| `SamirCharleston/xllama` / `vision-spike`                                               | `c104faed1ff83d8efbf15908ad644d32d764f67c` | 18 / 228       |

What changed since the passes above:

- **christopherbearman:** `main` moved from `bbf0104` to `96d31a7`.
  The 11 code commits `99581b3`..`c9e7e6c` (2026-11-24 and 2026-11-25) are
  under review in [#589](https://github.com/gianlucamazza/xllama/issues/589).
  One of them, `d330574`, surfaced the LAN API bug filed as
  [#591](https://github.com/gianlucamazza/xllama/issues/591). `96d31a7`
  (2026-11-26) is docs and catalogue rows only.
- **Chorss:** `feat/d3d12-rope-gpu` and `feat/d3d12-perf` moved on
  2026-11-24 and are under review in
  [#590](https://github.com/gianlucamazza/xllama/issues/590). Its
  `feat/d3d12-phase-counters` and `feat/d3d12-multicolumn-prefill` hold
  only upstream's own commits.
- **UMEBOSHIISAN:** a fork created on 2026-11-20. Every branch ahead holds
  only upstream's own commits (D3D12 diagnostic and prefill experiments,
  shared with Chorss) or the `cursor/decision-models-spike-8b6e` spike. There is
  no third-party code.
- **xdrury-du:** a new fork, renamed `xllama-xbox-one`. See
  [below](#xdrury-du-xbox-one-x).
- **tayhill1** and **EidonLabsInc:** their branches ahead were merged as
  [#489](https://github.com/gianlucamazza/xllama/pull/489) and
  [#491](https://github.com/gianlucamazza/xllama/pull/491). They count as
  ahead because `main` holds them as squashes.
- **weiting-tw:** `seriesx-validation` (2026-11-15) adds an independent
  Series X campaign under `bench/results/2026-11-15-series-x/` with a
  device receipt, plus a Git Bash fix for the console harness. It was never
  opened as a pull request, and nothing from it is imported. It would count
  only through the
  [Series X acceptance protocol](console-validation-runbook.md#independent-series-x-acceptance-374).
- **vetax-by:** `codex/ua50-ssd-moe` is at `9b15591`, 56 ahead. It is
  tracked by the
  [MoE engineering program](superpowers/plans/2026-11-24-moe-engineering-program.md)
  and [#479]–[#481], not here.

The other forks are at the commits recorded above, and their verdicts are
unchanged.

### xdrury-du: Xbox One X

Fork [xllama-xbox-one](https://github.com/xdrury-du/xllama-xbox-one), last
pushed 2026-11-20. It has four `codex/*` branches:

- `codex/xbox-one-cpu-baseline`: AVX CPU inference profile for the One X.
- `codex/ministral3-one-x`
  ([`591209c`](https://github.com/xdrury-du/xllama-xbox-one/commit/591209cfac93b203d18ff2ac98be54d6d174b4b7)):
  a separate `manifest.xbox-one.json` with Gemma 3 270M and Ministral 3 3B
  Instruct 2512 Q4_K_M (text only, 2 147 023 008 bytes, `n_ctx` 1024).
- `codex/one-x-gpu-probe`
  ([`dd84009`](https://github.com/xdrury-du/xllama-xbox-one/commit/dd840091fe4472e1875367dcd15a55b7cd23b5b8)):
  a `/v1/diagnostics/gpu` route. It creates a feature level 11_0 D3D12
  device, rejects a software adapter, runs one FXC-compiled `cs_5_0` FP32
  64×64 mat-vec and compares every element with a CPU reference. Its own
  [notes](https://github.com/xdrury-du/xllama-xbox-one/blob/codex/one-x-gpu-probe/docs/xbox-one-gpu-probe.md)
  say a pass does not validate inference shaders, numerics or speed.
- `codex/ministral-one-x-experiments`: 16 commits of follow-up experiments.

Console validation of the One X build is marked pending in the fork. No
result from an Xbox One is published. Not taken, for the same reason as
[bjoern2088](#bjoern2088-xbox-one-x) and
[EgbertJiang](#egbertjiang-xbox-one-s): the project does not target Xbox
One. Reopen if Xbox One becomes a goal, as a separate build lane.

## Distributed research inventory, 2026-11-27

The [distributed program](research/distributed/README.md) enumerated the repository's [public direct forks](https://api.github.com/repos/gianlucamazza/xllama/forks?per_page=100) and their branch lists: 19 forks, 108 branch entries at inspection. The following heads were compared with [bc53c3d](https://github.com/gianlucamazza/xllama/commit/bc53c3d6dfb202db6a14d780643db6f9f262f8ea). This is a desk review of named branches, commit metadata, comparison files and existing qualification records. It did not execute fork binaries or establish the contents of every commit in every fork.

| Fork head                                                                                                                   | Relevance to a distributed experiment                                                                                                                                                                                               |
| --------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [vetax-by, 9b15591](https://github.com/vetax-by/xllama/commit/9b155911ca7e1364b659c8386eca9714d5bda8c5)                     | Local bounded SSD MoE and arithmetic diagnostics on its experiment branch. Reuse the existing Reader/parity/console contribution sequence; the word “worker” on a local branch is insufficient evidence of remote expert execution. |
| [christopherbearman, 96d31a7](https://github.com/christopherbearman/xllama/commit/96d31a78bd31ef3b0edbeebc8a2adad8b4df7321) | Series X and local D3D12/kernel, client and recurrent-state experience. Review under [#589](https://github.com/gianlucamazza/xllama/issues/589) for per-node controls. A browser frontend does not shard a graph.                   |
| [Chorss, de91213](https://github.com/Chorss/xllama/commit/de912137c74b26251046791f772ed55f9da17f3c)                         | Per-op timing, RoPE and self-test receipts can help attribute actual worker execution. [#590](https://github.com/gianlucamazza/xllama/issues/590) owns that review.                                                                 |
| [bjoern2088, 6b55903](https://github.com/bjoern2088/xllama/commit/6b559031911ee88fddc8e9614787de8f5baa1db5)                 | Prefix snapshot/continuation cases can inform local session-affinity and recovery controls. A local snapshot does not establish portable KV migration.                                                                              |
| [weiting-tw, d42e601](https://github.com/weiting-tw/xllama/commit/d42e60157d56ca2a663a70b1255ab4ffc41ce84f)                 | Independent single-node Series X receipt and a comparison methodology for the heterogeneous reference.                                                                                                                              |
| [Tommy90Four, 16a58a9](https://github.com/Tommy90Four/xllama/commit/16a58a995ded56bc40e38a9e2234c490681d41b5)               | Default head was an ancestor of the review base, with zero commits ahead.                                                                                                                                                           |

No reviewed head supplied a demonstrated multi-Xbox inference implementation. A discoverable branch with reproducible networked receipts would reopen this search. Existing contributors retain credit and their own issue owners.

## Inventory addendum, 2026-11-29

Compared against upstream [b4a0217](https://github.com/gianlucamazza/xllama/commit/b4a0217e204046181cd8c84126cc37402de486d9). Every branch tip of the 19 forks in the [2026-11-28 TSV](audit/excellence/fork-branches-2026-11-28.tsv) is unchanged, so those dispositions stand. One new fork appeared after that review. It was found by a repository search for forks named `xllama`, not through the fork collection, so a renamed fork created after 2026-11-28 could still be missing. Only Git objects were read; nothing from the fork was built or run (`NOT_RUN`).

| Fork / branch                                 | SHA                                        | Ahead / behind |
| --------------------------------------------- | ------------------------------------------ | -------------- |
| `Sco-a/xllama` / `main`                       | `5e39191a74ad28416cf52699e073af1493184611` | 12 / 22        |
| `Sco-a/xllama` / `feat/ones-gpu-vision-cols2` | `182d740ad10a12f0c909c8c286f3e7afe181d57b` | 42 / 22        |

### Sco-a: Xbox One S, D3D12 ops and vision

Created 2026-11-28 from [44a18cc](https://github.com/gianlucamazza/xllama/commit/44a18cc120) (#769). `main` is an ancestor of `feat/ones-gpu-vision-cols2`. No upstream PR. The `LICENSE` file is unchanged (MIT). The branch changes 78 paths, 53 of them under `shaders/`, and adds no `tests/` file, no `bench/results/` row and no device receipt. [Code range](https://github.com/Sco-a/xllama/compare/44a18cc120...e3b15908473a05a14db7d14110815382c54a4765)

- **Xbox One S port.** Compute shaders are compiled as DXBC `cs_5_1` with native `fxc /Od` from a new PowerShell build step, because the commits report `/O2` miscompiles. `/arch:AVX2` is removed from `uwp/ggml-uwp.vcxproj` and `uwp/llama-common-uwp.vcxproj` for every target, not behind a One S profile.
- **D3D12 op coverage.** RMSNorm for any hidden size, SiLU, ADD, MUL, SSM_CONV, softmax, SWIGLU, a tiled Q4_K GEMM, `cols2` and F32X matmul variants for Q4_0 and Q4_K, and an opt-in flash attention prefill path. `src/bridge/ggml_d3d12.cpp` grows by about 1,300 lines.
- **Vision.** `llama.cpp/tools/mtmd` is compiled into the UWP project, with `src/bridge/vision_session.cpp`, an API route and a catalogue entry `lfm25-vl-1.6b` with its mmproj, optionally bundled into the MSIX.
- **Package.** `Identity` `Version` moves to `1.11.2.0`.

**Update, 2026-11-29 15:34 UTC.** The branch moved from `e3b1590` to `182d740` (11 commits, [range](https://github.com/Sco-a/xllama/compare/e3b15908473a05a14db7d14110815382c54a4765...182d740ad10a12f0c909c8c286f3e7afe181d57b)); the table above is the new tip. Against 44a18cc it now changes 138 paths, 59 under `shaders/`. The new commits add:

- **A second inference engine, "Pithos".** A separate D3D12 forward pass in C under `src/bridge/pithos/` with its own `fxc` kernels in `shaders/pithos/`, Q4_K_M/Q6_K weight uploads and a kernel selftest.
- **SmolVLM** chat template and vision phase timings, and a **TV view** in the UWP app.
- **Tests:** Python parity, state and bench harnesses (`tests/pithos_parity.py`, `pithos_state.py`, `pithos_bench.py`), not `test_*` modules CI runs, plus edits to existing doctest files. Still no `bench/results/` row and no device receipt; `/arch:AVX2` is still removed for every target and `Identity` `Version` is still `1.11.2.0`.

**Verdict — not taken; flash attention, softmax, GEMM and mtmd vision are RESEARCH.** The global AVX2 removal would change the Series S and Series X CPU baseline, and the catalogue entry skips host smoke and console bench ([Measured is not shipped](../AGENTS.md#invariants)). The op work overlaps [#589](https://github.com/gianlucamazza/xllama/issues/589) and [#590](https://github.com/gianlucamazza/xllama/issues/590): qualify one opt-in op at a time against the CPU reference and paired timings, with the same selftest receipts. What would reopen it: host tests for the new op paths and a Series S receipt with the knobs off showing no change. The Pithos engine is a second backend beside llama.cpp and ORT GenAI, so it would also need its own case against the [one sampler chain per backend and single-home invariants](../AGENTS.md#invariants) before any review.

## Per-commit verdicts, 2026-12-01 (#589, #590)

Compared against upstream [1a57481](https://github.com/gianlucamazza/xllama/commit/1a5748137c71265a2932e4c85d39c6206445a214). Only Git objects were read; nothing from a fork was built or run (`NOT_RUN`). All three forks keep the upstream MIT `LICENSE`, so any import is MIT to MIT with contributor credit. Verdicts: INTEGRATED, EQUIVALENT-IN-MAIN, RESEARCH-INPUT (with the owning issue) or NOT-TAKEN (with the reason). No code is imported by these verdicts: an import goes through the owning issue's gates with a Series S receipt. The [December 1 checkpoint](research/gpu-acceleration-report.md#operator-and-kernel-priorities) uses them to rank the GPU work.

### christopherbearman `bbf0104..c9e7e6c` (#589)

The 11 commits [`bbf0104..c9e7e6c`](https://github.com/christopherbearman/xllama/compare/bbf0104b7caa9096c48d014c3b983d0f98d29dce...c9e7e6c7a9735de693a3452a0d4837a083b9eb29) change 17 paths (+2,545/−136). The range adds 343 lines to `tests/test_ggml_d3d12.cpp` and 49 to `tests/test_session.cpp`. It adds no `bench/results/` row and no device receipt. The CHANGELOG figures for a Series X op profile ("61% of a 6,300-token prefill") come with no stored log. Shaders are compiled in the fork's CI by its own shader script with whatever `dxc.exe` the Windows SDK provides, not checked-in DXIL from a pinned compiler. Both GPU paths are **on by default** with an opt-out file (`d3d12-fa-off.txt`, `d3d12-ew-off.txt`), where upstream uses opt-in knobs that are off by default.

| Commit    | What it does (from the diff)                                                                                                                                                                                                                                                                                                                                                                                                                                               | On `main`                                                                                                                                                                                                                                                         | Verdict                                                                                                                                                                                                                                                                                                                                                                                            |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `99581b3` | `FLASH_ATTN_EXT` kernel (`shaders/ggml_d3d12_fa.hlsl`, 249 lines) for F16 and Q8_0 KV. It reads Q/K/V/mask/sinks in place from `D3D12_Host` buffers, with GQA, softcap and an F16 mask; `max_bias` must be 0. A host emulation `d3d12_fa_emulate` is tested against ggml-cpu. On first use, two fixed cases are compared against the emulation and attention stays on the CPU if they fail. Also adds `patches/0002-cpu-concat-row-threads.patch` (threaded CPU `CONCAT`). | No FA on D3D12. No CONCAT patch (`patches/` has no 0002).                                                                                                                                                                                                         | **RESEARCH-INPUT for #754.** The first-use check, the emulation and the support predicate are the reference implementation for the bounded configuration. Default-on and the in-place UMA reads of a CPU-resident KV would need the #754 memory and residency gates. CONCAT patch: NOT-TAKEN in this review. It is a ggml-cpu change with no receipt; reopen with a paired CPU profile under #421. |
| `edb1c57` | MSVC fix: reads `op_params` through a `float*`.                                                                                                                                                                                                                                                                                                                                                                                                                            | n/a                                                                                                                                                                                                                                                               | Folds into `99581b3`.                                                                                                                                                                                                                                                                                                                                                                              |
| `5d797e1` | `shaders/ggml_d3d12_ew.hlsl`: ADD, MUL (broadcast), RMS_NORM, SILU, SWIGLU (split, fused, swapped) and an F32 to `q8_K` quantizer (`CSQuantQ8K`), so matmul chains stay on the GPU. Adds UAV barriers for overlapping dispatches. Host emulations for each op. On first use, `ew_check` compares the small ops at `rel_err < 1e-4`. The quantizer may differ by **±1 per quant and 1e-5 relative in `d`** ("GPU division may differ by an ulp").                           | Main has only the opt-in F32 bias ADD (#504) and RoPE (#511). There is no RMS_NORM, MUL, SILU, SWIGLU or GPU quantize.                                                                                                                                            | **RESEARCH-INPUT for #753.** It is not bit-identical by construction: `-127.0/mx` and `1.0/iscale` use HLSL division, which D3D12 does not round correctly. The host test pins only the emulation, not the GPU, to ggml. It quantizes only `q8_K`, so Q4_0/Q8_0 weights still take the CPU quantize. Compare it with Chorss's `6d8ad64` (below) under the arithmetic-contract decision.            |
| `4096f95` | Renames an identifier that collides with the Windows `small` macro.                                                                                                                                                                                                                                                                                                                                                                                                        | n/a                                                                                                                                                                                                                                                               | Folds into `5d797e1`.                                                                                                                                                                                                                                                                                                                                                                              |
| `65065b9` | `signal_and_wait` gains a 60 s spin timeout. A failed or hung submission logs its first 48 ops. The `d3d12-ew-ops.txt` allowlist narrows the small ops by name.                                                                                                                                                                                                                                                                                                            | **EQUIVALENT-IN-MAIN** for the timeout: `include/xllama/d3d12_submission.h` reports a submission still unknown after `kSubmissionWaitLimit` (5 s) as `pending`, and the backend logs the device-removed reason once (#825, #877, #887, #891).                     | Timeout **NOT-TAKEN** (superseded). The op-list log line is a useful diagnostic for #753 and could be added to the pending path. The allowlist belongs to `5d797e1`.                                                                                                                                                                                                                               |
| `d2d4308` | Drops a cached `q8_K` copy when a later write in the same submission overlaps its source span.                                                                                                                                                                                                                                                                                                                                                                             | **EQUIVALENT-IN-MAIN** through #766 (`a280b4f4`, 2026-11-29). `D3d12QuantCache::note_write` / `needs_flush` (`include/xllama/d3d12_quant_cache.h`) test owner identity _and_ byte overlap and flush before reuse, with host tests in `tests/test_ggml_d3d12.cpp`. | EQUIVALENT-IN-MAIN. Main flushes the whole cache where the fork erases one entry. The #589 first-pass analysis stands. #766 already references #589.                                                                                                                                                                                                                                               |
| `94ab149` | Recurrent-state checkpoint for hybrid models.                                                                                                                                                                                                                                                                                                                                                                                                                              | Superseded by #554 (`capture_prefix_snapshot`).                                                                                                                                                                                                                   | NOT-TAKEN (superseded), as in the #589 first pass.                                                                                                                                                                                                                                                                                                                                                 |
| `6a9774b` | Browser UI: a code reply never counts as a repeat.                                                                                                                                                                                                                                                                                                                                                                                                                         | Not applicable (browser UI).                                                                                                                                                                                                                                      | NOT-TAKEN: LAN/UI contract, outside this review.                                                                                                                                                                                                                                                                                                                                                   |
| `d330574` | A failed checkpoint allocation skips the checkpoint. The API names the real failure.                                                                                                                                                                                                                                                                                                                                                                                       | Checkpoint half: #554 already catches it. API half: #591.                                                                                                                                                                                                         | Checkpoint NOT-TAKEN (superseded). API: #591.                                                                                                                                                                                                                                                                                                                                                      |
| `942e454` | `_set_se_translator` in `uwp/api-server.cpp` turns SEH (access violation) into `std::runtime_error` and logs `ggml_d3d12_crumb()`, the last backend stage. Also lands a split-K FA pass and its emulation, unused because `split_len` is never set.                                                                                                                                                                                                                        | No SEH translation and no breadcrumb.                                                                                                                                                                                                                             | Breadcrumb/SEH: **NOT-TAKEN.** Continuing a request after an access violation hides memory corruption. Main's direction is crash dumps (`deploy.sh list-dumps`) and removal-reason logging. Split-K: **RESEARCH-INPUT for #754** (long-context decode).                                                                                                                                            |
| `c9e7e6c` | Guards `g.xq` being null on a submission of small ops only.                                                                                                                                                                                                                                                                                                                                                                                                                | **EQUIVALENT-IN-MAIN** since #504 (`31af4f05`): `xq_va = g.xq ? g.xq->GetGPUVirtualAddress() : 0`.                                                                                                                                                                | EQUIVALENT-IN-MAIN.                                                                                                                                                                                                                                                                                                                                                                                |

Outside the range: [`d5d611e`](https://github.com/christopherbearman/xllama/commit/d5d611e2) (2026-11-20, ancestor of `bbf0104`) adds tiled prefill kernels `shaders/ggml_d3d12_mmt_{q4_k,q5_k,q6_k,iq3_xxs,iq4_xs}.hlsl`. Each loads a weight block once for 8 columns (`ggml_d3d12_tile.hlsli`) and is **on by default** (`d3d12-tile-off.txt`). The same commit adds `kv_q8` catalogue rows for Qwen3.5. Main has the opt-in four-column `_c4` kernels for Q4_0, Q4_K and Q6_K (#414, #779) and `kv_q8` only as a bench knob (#582). **RESEARCH-INPUT for #778.** It is prior art for amortizing weight loads, and the activation-reload question in #778 applies to it too. The `kv_q8` catalogue default is NOT-TAKEN until a model-matrix ladder exists.

With this table, the execution owners for #589 are #753 (small ops, GPU quantize, cache invalidation) and #754 (FA, split-K).

### Chorss `feat/d3d12-perf` and `feat/d3d12-rope-gpu` (#590)

`feat/d3d12-rope-gpu` at [`de91213`](https://github.com/Chorss/xllama/commit/de912137c74b26251046791f772ed55f9da17f3c) is an exact squash match of upstream `d98220f1` (#511), Series S selftest receipts included (`bench/results/d3d12-selftest-d599486-*.csv`): **INTEGRATED**. `feat/d3d12-perf` at [`d67a8fa`](https://github.com/Chorss/xllama/commit/d67a8fa93758cd55ee0a4632d18b8ef943e34e95) is 29 ahead. Fourteen of those commits (`d54bf31`..`2ace040`) are the pre-merge RoPE history shared with `de91213`, so they are already INTEGRATED via #511. The other 15 are below. They add host tests (`tests/test_ggml_d3d12.cpp`, `test_cpu_tuning.cpp`, `test_bench_run_status.py`, `test_paired_bench_summary.py`) and checked-in DXIL from a pinned `dxc 1.9.2609`. They add **no `bench/results/` row**: the console timings in the commit messages (for example 35.2 µs integer vs 19.4 µs double FMA chain) are not backed by a stored receipt. Every knob is off by default.

| Commit                                           | What it does                                                                                                                                                                                                                                                                                                                                                     | On `main`                                                                                           | Verdict                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `6d8ad64`                                        | Opt-in GPU activation quantize (`d3d12-gpu-quant.txt`, `shaders/ggml_d3d12_quantize_q8.hlsl`) for `q8_0` and `q8_K`. A matmul whose input came from the same submission no longer ends that submission. On the console, the selftest compares a two-matmul chain with and without the knob for bit identity and for 1 vs 2 submissions.                          | Main quantizes on the CPU (`from_float`, `ggml_d3d12.cpp`) and flushes before a GPU-produced input. | **RESEARCH-INPUT for #753.** It is the arithmetic-contract candidate (see the note below).                                                                                                                                                                                                                                                                                  |
| `621985e`                                        | `q8_K` kernel moved to one 32-thread group per block, with an order-independent first-index max tree. Adds a `quant_q8_K_bytes` selftest row (ties, subnormals, zero block, NaN, inf) and a CPU fallback above 65,535 groups.                                                                                                                                    | none                                                                                                | RESEARCH-INPUT for #753 (same row as `6d8ad64`).                                                                                                                                                                                                                                                                                                                            |
| `8f9f298`, `b3380a1`, `de5e65e`                  | Opt-in SWIGLU (`d3d12-swiglu.txt`), bit-identical to the AVX2+FMA `ggml_vec_swiglu_f32`. It emulates a correctly rounded fp32 FMA with a 96-bit integer, uses an integer `div_rn` (`shaders/ggml_d3d12_fp32_rn.hlsli`) and `-denorm preserve`. Restricted to separate gate/up, not swapped, `ne0 % 8 == 0`. Includes docs, selftest gate flags and review fixes. | none                                                                                                | **RESEARCH-INPUT for #753** (step 2 of "Remaining cuts"). The host test skips when ggml-cpu is not the AVX2+FMA build.                                                                                                                                                                                                                                                      |
| `7153069`                                        | SWIGLU FMA from doubles when `DoublePrecisionFloatShaderOps` is set (`fma_f64`, same bits), integer fallback otherwise.                                                                                                                                                                                                                                          | none                                                                                                | RESEARCH-INPUT for #753. It adds a capability-dependent second blob, and each blob needs its own receipt.                                                                                                                                                                                                                                                                   |
| `3fdc333`, `7d538a9`, `16537e1`, `5a37075`       | `fma_f64` host twin, tie fixes, probe edge inputs.                                                                                                                                                                                                                                                                                                               | none                                                                                                | Fold into `7153069`.                                                                                                                                                                                                                                                                                                                                                        |
| `12b16b7`, `6ba36bf`, `19f9ae7`                  | RMS_NORM cost probes (`d3d12-rmsnorm-probe.txt`): a bit-exact double sum in ggml-cpu order, then unrolled and floor variants, plus FMA cost probes. The author marks them "fork-only, not for upstream".                                                                                                                                                         | none                                                                                                | **NOT-TAKEN as code**, at the author's request. RESEARCH-INPUT for #753 as the measured cost of a bit-exact RMS_NORM (≈67 ns/element serial on the console, per the commit message; no receipt).                                                                                                                                                                            |
| `3505237`                                        | CPU knobs for a d3d12 run: `decode_threads.txt`, `decode_poll.txt`, `cpu-relax-pause.txt` (`patches/0002-msvc-cpu-relax.patch`), `cpu-timing.txt`. Adds `include/xllama/cpu_tuning.h` with tests.                                                                                                                                                                | Main has only `gguf_n_threads.txt` (#515).                                                          | Pause patch: **separate finding.** At the current pin, `ggml_thread_cpu_relax` (`llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:520–539`) tests `__x86_64__`, which MSVC never defines, so MSVC spin loops compile to an empty relax. Recorded as an [upstream candidate](upstream.md#candidates-not-yet-filed). Threads, poll and timing: RESEARCH-INPUT for #421.                 |
| `d67a8fa`, `3505237` (decode-pool priority knob) | `decode_prio.txt` (0..2) sets `ggml_sched_priority` of a separate decode pool. `ggml_threadpool_new` also raises the **calling** thread's priority, which the fork restores afterwards. `patches/0003-cpu-op-timing.patch` adds per-op ggml-cpu timing.                                                                                                          | No priority knob. Per-phase D3D12 totals: #752 and #833.                                            | **Priority knob NOT-TAKEN.** There is no receipt of a gain. It changes OS scheduling for a thread that the UWP UI or LAN server shares, and it adds a second pool beside the single session thread knob. It would reopen with a paired Series S decode receipt under #421/#422 showing a gain and no UI/API latency regression. Per-op CPU timing: RESEARCH-INPUT for #421. |

**Arithmetic note for [ADR 0017](adr/0017-gpu-q8-activation-quantization.md) (`6d8ad64`/`621985e` vs `5d797e1`).** The CPU reference on the console is the MSVC `/arch:AVX2` ggml-cpu build. Its `q8_0` path is the AVX2 `quantize_row_q8_0` (`ggml-cpu/arch/x86/quants.c:302`), not `_ref`. `q8_K` is `quantize_row_q8_K_ref` on x86 (`quants.c:505`). Chorss's kernels reproduce the AVX2 `q8_0` path step by step:

- the `_mm256_max_ps` reduction tree with its NaN semantics;
- `d = amax/127` and `id = 127/amax` (AVX2 uses `127/max`, not `_ref`'s `1/d`), both through the integer, correctly rounded `div_rn`;
- `precise` products (no contraction);
- `round()` = ties-to-even, matching `_MM_ROUND_NEAREST`;
- the `cvtps_epi32` INT_MIN rule plus the saturating `clamp(-128,127)`;
- `d` converted to fp16 by an explicit integer round-to-nearest-even (`f16_rn`), which matches `_mm_cvtps_ph(…, 0)`. `ggml-cpu-impl.h:45–53` defines `__F16C__` under MSVC AVX2.

For `q8_K` they reproduce the strict-`>` first-index max and `iscale = -127/max` via `div_rn`. `nearest_int` is reproduced with the same `+12582912` bit trick. `MIN(127,·)`, the int16 `bsums`, and `d = 1/iscale` via `div_rn` follow. A zero block writes zero `bsums`, where `_ref` leaves them unwritten, so the host test compares 260 of 292 bytes there. That makes it **bit-identical by design, verified on the host only**.

ADR 0017 takes two caveats from this:

1. Exactness depends on `-denorm preserve`. Main's #757 contract records that the Series S GPU flushes subnormals despite `fp32-denorm-mode=preserve` (`src/bridge/ggml_d3d12*.cpp`, the DAZ+FTZ reference). Blocks whose maximum is subnormal can therefore differ, and the contract must state either exact or "exact or DAZ/FTZ-equivalent" as #757 does. No Series S receipt for the `quant_*` rows is stored.
2. The reference depends on build flags. Removing `/arch:AVX2` (as Sco-a does) switches the CPU to `quantize_row_q8_0_ref` (`id = 1/d`, `roundf` ties away from zero). The ADR should name the reference function and build, not "ggml-cpu".

Bearman's `CSQuantQ8K` is a tolerance contract (±1 quant, 1e-5 relative `d`), not an identity contract.

### Sco-a `feat/ones-gpu-vision-cols2`, update

Since the [2026-11-29 entry](#sco-a-xbox-one-s-d3d12-ops-and-vision), which reviewed `182d740`, the branch has moved to [`ab06176`](https://github.com/Sco-a/xllama/commit/ab061765) (pushed 2026-12-01). It is 143 ahead and 164 behind `main` `1a57481`, changes 167 paths (73 under `shaders/`), and adds +2,991/−94 lines to `src/bridge/ggml_d3d12.cpp`. The verdict above stands. Each RESEARCH theme now has an owner. The branch has since moved to [`6db2f2d9`](https://github.com/Sco-a/xllama/commit/6db2f2d99b059e184825b58a03ddf91add71376e); its 10 commits after `ab06176` are not GPU work (Ministral reasoning split and `reasoning_effort` levels, a forced end of thinking when the budget is spent, the Mistral template and default system prompt, docs and formatting) and change no theme below:

Themes of the new commits, with the issue each could inform:

| Theme                                                  | Commits / files                                                                                                                           | Could inform                      | Note                                                                                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| FA by tensor VA                                        | `1a76d4e`, `e3b1590`, `8e23516`, `f378c4a`; `shaders/ggml_d3d12_flash_attn_f16.hlsl`                                                      | **#754**                          | Strided zero-copy FA binds Q/K/V/mask by VA with production strides. Ordering against pending ROPE/SET_ROWS relies on the UAV barrier. F16 KV, `dk=64`, GQA 32/8, `n_kv ≤ 8192`, opt-in `d3d12-flash-attn.txt`. Commit message: the earlier host-packing version gave wrong tokens (packed before queued writes), a hazard case for #754's test list. Compare with christopherbearman `99581b3`.  |
| KV on GPU                                              | `d3d12-kv-ops.txt`; `ggml_d3d12_set_rows_f32_f16.hlsl`, `copy_strided{,3d}_f32.hlsl`                                                      | #754                              | SET_ROWS F32→F16 and CPY/CONT on the GPU: resident-KV writes.                                                                                                                                                                                                                                                                                                                                     |
| Softmax                                                | `0baa7a0`, `68b7062`; `softmax_f32.hlsl`                                                                                                  | #754 (unfused attention fallback) | Two-stage `[loop]` reduction. The commit records that fxc `/O2` miscompiles the strided tree on GCN2, plus a WAR race fix. `n_kv ≤ 2048`, no ALiBi or sinks.                                                                                                                                                                                                                                      |
| Elementwise and RMSNorm                                | `1183858`, `441c520`, `5cd62ec`, `baa7aec`, `ca7ade7`; `rmsnorm/silu/add/mul/swiglu/ssm_conv_f32.hlsl`                                    | **#753**                          | A third implementation of the step-2 cuts, beside Chorss and Bearman, with no bit-identity claim. `5cd62ec` lets the scheduler claim elementwise ops before buffer allocation, which bears on #753's ownership checks.                                                                                                                                                                            |
| F32X matmuls                                           | `f371948`, `e4631e9`; `mmv_q4_{0,k}_f32x`, `gemm_q4_{0,k}_f32x`                                                                           | #753 (contract)                   | Raw F32 activations with **no q8 quantize**. That is a different arithmetic contract from ggml-cpu and must be decided by the ADR before any comparison.                                                                                                                                                                                                                                          |
| cols2                                                  | `86a93b3`; `mmv_{q4_0,q4_k,q6_k}_cols2.hlsl`                                                                                              | **#778**                          | Two columns per weight read; X is read twice. Not compiled by default. Prior art beside #414 `_c4`.                                                                                                                                                                                                                                                                                               |
| Tiled and float4-LDS GEMM                              | `baa7aec` (`gemm_q4_k`, 64×64, K_TILE 32, LDS stride 33), `6caf4c4` / `9c10b46` (`gemm_q8_0_v2`, `gemm_f32_attn_v2`, `d3d12-gemm-v2.txt`) | #778 (prefill)                    | GCN2 `ds_read_b128` tuning. Only `q8_0` and F32 attention use v2.                                                                                                                                                                                                                                                                                                                                 |
| get_rows q8_0                                          | `a832813`; `get_rows_q8_0.hlsl`                                                                                                           | #753 (tied embeddings)            | Ships with a doctest, "GET_ROWS emulation equals ggml's Q8_0 dequantizer bit for bit", in the same style as main's Q6_K test (#309). The smallest importable unit.                                                                                                                                                                                                                                |
| IM2COL, UPSCALE, LayerNorm, GELU, F16/Q8_0 vision GEMM | `2f419057`, `5e52356`, `bd6ec45`, `1acaf79`, `62d9d19`, `63fb39b`, `6cd531c`, `d40570f`                                                   | out of scope                      | Vision encoder (mtmd/CLIP, SmolVLM, LFM2.5-VL). No vision owner in the GPU milestone.                                                                                                                                                                                                                                                                                                             |
| Vision session, patches, templates                     | `src/bridge/vision_session.cpp`, `patches/0008-mtmd-embed-dedup.patch`, `0010-lfm2-embed-dedup.patch`, SmolVLM/Mistral templates          | out of scope                      | Product and catalogue decisions. Model ladder.                                                                                                                                                                                                                                                                                                                                                    |
| Pithos engine                                          | `be9dc85` … `6a62ffa`; `src/bridge/pithos/`, `shaders/pithos/`                                                                            | out of scope                      | A second backend. Verdict already recorded (one sampler chain per backend, single home).                                                                                                                                                                                                                                                                                                          |
| Xbox One S build                                       | `556824a`, `6102e29`, `bc4e6ee`, `07d7d5a`, `5e39191`, `ca0aadc`, `935daba`; `scripts/compile-gpugemv-fxc.{sh,ps1}`                       | out of scope                      | Every shader is DXBC `cs_5_1` via fxc, `/Od` by default with `/O2 /Gfp` under `FXC_O2_SAFE`. The commits record fxc optimizer crashes or miscompiles on unrolled strided reductions. `/arch:AVX2` is still removed for every target in `uwp/ggml-uwp.vcxproj` and `uwp/llama-common-uwp.vcxproj`, which changes the Series S/X CPU reference (see #590 note). `Identity` `Version` is `1.11.2.0`. |

Evidence present: one new doctest case (GET_ROWS Q8_0) and `tests/test_startup_progress.cpp`. Python harnesses `tests/pithos_{parity,state,bench}.py` that CI does not run. Selftest rows for UPSCALE and the vision Q8_0/F16 matmuls (`run_upscale_case`, `9041a16`, `57efd3c`, `02bf10d`). Console log excerpts are pasted into `docs/all-gpu-inference.md` (build `1.11.2.116`, SmolVLM-256M: `graph splits = 1`, encoder 1,271 ms, prefill 3,684 ms; Pithos 44.8 tok/s). That page does not name the device, though the commits target the Xbox One S GCN2. There is still **no `bench/results/` row, no raw log and no device receipt**. No parity numbers against ggml-cpu are given for FA, softmax or the F32X paths, only the answer text (" Red square.").

## Inventory addendum, 2026-12-07

Compared against upstream [e07c1c2](https://github.com/gianlucamazza/xllama/commit/e07c1c249ff024c58b8a566b740e9a2fe4837f28). Only Git objects were read; nothing from a fork was built or run (`NOT_RUN`). The dispositions below are proposals; the detail, the labels and the proposed sequence are in the [2026-12-07 assessment](research/community-integration-2026-12-07.md).

| Fork / branch                                       | SHA                                        | Ahead / behind |
| --------------------------------------------------- | ------------------------------------------ | -------------- |
| `Sco-a/xllama` / `feat/ones-gpu-vision-cols2`       | `097a19ef2188355ad2b935f18b537a98644d92c9` | 239 / 297      |
| `Sco-a/xllama` / `debug/norm-weight-path`           | `b76022405cc2496b8ba1490657e191c8e092d276` | 249 / 297      |
| `vetax-by/xllama` / `build/operand-default-e2e-…`   | `1bd75f35451554e9f151528a7e5fa125401a3ad4` | 60 / 521       |
| `raze-raptor/xllama` / `claude/serene-galileo-…`    | `9a06d6580aa3f98518ddb62962a5b34b27f46e6e` | 3 / 0          |
| `raze-raptor/xllama` / `claude/admiring-edison-…`   | `60bab50d805f1581854e9235300aaf025442d0e8` | 8 / 0          |
| `raze-raptor/xllama` / `claude/practical-babbage-…` | `66dd24885c81a643a464728bbfa8004ad607dc9d` | 3 / 0          |
| `raze-raptor/xllama` / `claude/sleepy-hypatia-…`    | `79899b013e05acc231c2a90ff126f06fd0cd384f` | 1 / 0          |
| `ChristopheCONIGLIO/xAIstudio` / `main`             | `a3ba18df` (2026-12-07)                    | 125 / 108      |

- **Chorss, christopherbearman, bjoern2088.** Chorss `main` equals upstream and its `feat/d3d12-*` branches are no longer advertised. The other two are at the tips already reviewed. The verdicts stand.
- **Sco-a — RESEARCH-INPUT for #753 and #754; fork-native paths NOT-TAKEN.** The fork fused ADD, RMSNorm and MUL and then fixed a wrong-output bug in [`52d62269`](https://github.com/Sco-a/xllama/commit/52d622694f934138cf1a4a1d895106c2efe3436d): the matcher paired nodes that another backend's split runs. `main` has no fusion and no test for that case. The rule to carry into #753 is to pair only nodes the split dispatches.
- **vetax-by — RESEARCH-INPUT; the #668 credit is unchanged.** The new commits are diagnostics for a CPU-versus-hybrid drift whose cause is not located. Streamed-versus-resident parity is still N/D, and the published I/O figures are logical bytes.
- **raze-raptor — RESEARCH-INPUT for #690 and #968.** A new fork. Its RPC work stays inside llama.cpp's RPC backend, with host receipts marked simulated and no console result. Eleven other branches hold upstream-authored commits.
- **ChristopheCONIGLIO/xAIstudio — no action.** A product and UI fork that keeps the upstream credit; its `src/bridge` changes port upstream's reasoning budget and speech fallback.

## Inventory addendum, 2026-12-08

Compared against upstream [7040c87](https://github.com/gianlucamazza/xllama/commit/7040c873). Only Git objects were read; nothing from a fork was built or run (`NOT_RUN`). The dispositions below are proposals. Every branch of the 15 forks not named here is at the tip in the [2026-11-28 TSV](audit/excellence/fork-branches-2026-11-28.tsv), and a repository search by name found no new fork. vetax-by, christopherbearman, Chorss and [Pithos](research/pithos-differential-audit-2026-12-07.md) (`efd93fb`) are at the tips already reviewed, so their verdicts stand. The `LICENSE` blob is byte-identical to upstream's MIT file on all four tips in the table.

| Fork / branch                                       | SHA                                        | Ahead / behind |
| --------------------------------------------------- | ------------------------------------------ | -------------- |
| `Sco-a/xllama` / `perf/mmv-rows8`                   | `e857e9c1702d64dc017e4a7f07427c152d1e43f4` | 317 / 332      |
| `ChristopheCONIGLIO/xAIstudio` / `main`             | `bcbd9861776af118c09c960606509620be0d091b` | 151 / 143      |
| `bjoern2088/xllama` / `jarvis-bigmodel`             | `e0caca2932ddde6981fe146e574d1ee063e6a31c` | 26 / 631       |
| `raze-raptor/xllama` / `claude/practical-babbage-…` | `7b1c68ae89c4f84ed5d4495641f5223464cb7f6f` | 5 / 35         |

### Sco-a: the fork becomes "Pithos on Xbox"

`perf/mmv-rows8` is new. It contains `feat/ones-gpu-vision-cols2` (`097a19e`) and adds 78 commits ([range](https://github.com/Sco-a/xllama/compare/097a19ef2188355ad2b935f18b537a98644d92c9...e857e9c1702d64dc017e4a7f07427c152d1e43f4)). Against that tip it changes 158 paths, +7,402/−125,561.

- **Direction.** The README now leads with "a fork that adopts the Pithos frontend and keeps part of the xllama D3D12 backend, adapted for Ministral 3 on the Xbox One S rather than general inference". The package identity is `Pithos.Xbox`, still at `Version` `1.11.2.0`. The commits remove ONNX Runtime, DirectML, the diffusion tree and the training tree, so llama.cpp is the only backend. The app reads a `models.tsv` catalogue beside `uwp/models/manifest.json`, and the LAN API serves the Pithos chat frontend (`uwp/web/`).
- **D3D12.** [`f24e978a`](https://github.com/Sco-a/xllama/commit/f24e978a) binds a GPU-produced broadcast operand in place when its byte range cannot overlap the output, where the fork used to end the submission to stage it on the CPU. Its message reports 39 flushes fewer per run, with no stored log. Nine kernel micro-optimizations were committed as A/B trials and six were reverted (row group of 8, double-buffered and vectorized weight loads, a K-tile prefetch, `float4` LDS reads). The three kept are vectorized Q4_K F32X activation loads (`17b8a167`), hoisted GEMM lane indices (`acd66b15`) and interleaved GEMM columns against LDS bank conflicts (`8cba873c`). No commit gives a figure for either outcome.
- **Evidence.** No `bench/results/` row, raw log or device receipt was added. Under `tests/` the range mostly deletes (16 paths, +133/−1,476) and adds `test_model_catalog.cpp` and `test_models_tsv.py`. `/arch:AVX2` is still absent from `uwp/ggml-uwp.vcxproj`.

**Verdict — NOT-TAKEN as a branch; RESEARCH-INPUT per theme, as before.** The fork is no longer a candidate for a merge: it has dropped a backend `main` ships, and its `ggml_d3d12.cpp` is one 357 KB file where `main` has nine files with an owner per area. A theme that is taken is written again on `main` under its owner issue, with credit.

- `f24e978a` is RESEARCH-INPUT for [#753](https://github.com/gianlucamazza/xllama/issues/753): a disjoint, a partly overlapping and an exactly overlapping operand are cases for its write-ordering tests. The fork decides overlap from host addresses of a `D3D12_Host` buffer only.
- `e51ac13f` (a log line for the flush reason) is EQUIVALENT-IN-MAIN: #1138 counts `flush_end`, `flush_input` and `flush_scratch`.
- The reverted trials are recorded as the contributor's negative results without numbers. They are no evidence for or against the same ideas on a Series S.
- `models.tsv` is NOT-TAKEN: a second catalogue format beside the signed manifest. `9e47821c` ("no model inside the MSIX") agrees with `main`.
- The themes of the [2026-12-07 addendum](#inventory-addendum-2026-12-07) keep their owners: fusion and the split-membership rule for #753, flash attention and the KV device heap for [#754](https://github.com/gianlucamazza/xllama/issues/754).

### ChristopheCONIGLIO/xAIstudio: 1.0.0

`main` moved from `a3ba18d` by 26 commits, all dated 2026-12-07. They publish release v1.0.0 with a public site and install guide, add an inline thinking selector, resolve the prompt and reasoning identity of an imported GGUF from the manifest, retry incomplete downloads, and set a 32K context for the default Qwen entry in the fork's manifest. The README says "Tested on Series X"; the repository holds no device receipt, raw log or `bench/results/` row for that run or for the 32K context (CLAIM).

Against upstream the fork changes 21 files under `include/xllama/` and `src/bridge/` (+920/−109). Most of that is upstream's own reasoning budget, reasoning control and speech-to-text work, carried to a base (`d2edbcc`) that predates it. The product code is in `uwp/`: a browser studio, a workflow runner, an embedded JavaScript engine (`uwp/lab-js-engine.c`) and an MCP surface (`uwp/studio-mcp.inc`). The LAN API has no token there either, and the fork discovers and imports models from Hugging Face outside the trusted catalogue of [`api_pull_policy.h`](../include/xllama/api_pull_policy.h).

**Verdict — no code taken.** It is the first derived product, and it shows where a downstream had to patch the core. That is an input for [ADR 0018](adr/0018-sdk-stability-tiers.md), and its scripting surface on an open LAN port is a further reason for [#968](https://github.com/gianlucamazza/xllama/issues/968). Its Series X statement does not count toward [#422](https://github.com/gianlucamazza/xllama/issues/422) until an operator runs the [acceptance protocol](console-validation-runbook.md#independent-series-x-acceptance-374).

### bjoern2088 `jarvis-bigmodel`

A new branch, four commits after `jarvis-fast` (`6b55903`), dated 2026-12-08. It downloads the LFM2.5-8B-A1B GGUF in CI, packages it as `DeploymentContent`, and makes `src/bridge/path_utils.cpp` return `InstalledPath` when that directory holds a GGUF, so the model is read in place and never copied to LocalState. It also drops the llama.cpp bench lane from the fork's workflow. No receipt. On 2026-12-09 the branch moved to `45da1c20`, two commits that switch the packaged model to Qwen3-4B Q4_K_M; the model is still inside the MSIX.

**Verdict — NOT-TAKEN.** `main` ships no model in the MSIX, and `check-coherence.py` and the MSIX inventory refuse one. What reopens it as a question: a measured need for a model that LocalState cannot hold, which belongs to the storage limits in [uwp-constraints.md](uwp-constraints.md) and to the MoE program, not to packaging.

### raze-raptor `claude/practical-babbage-zl46xq`

Two more commits (`ce4c4ec9`, `7b1c68ae`): notes, a tool-calling evaluation and result files under `bastion/` for a third-party Tiger Lake machine and cloud hosts. The verdict of 2026-12-07 stands: NOT-TAKEN, third-party hardware. The fork's other three `claude/*` branches are unchanged, so the RESEARCH-INPUT dispositions for [#690](https://github.com/gianlucamazza/xllama/issues/690) and #968 stand.

## Inventory addendum, 2026-12-14

Compared against upstream [223d02d](https://github.com/gianlucamazza/xllama/commit/223d02d00cade21e34a5e00d307ad9287c9eceb0). Only Git objects were read; nothing from a fork was built or run (`NOT_RUN`). The dispositions below are proposals. GitHub now counts 24 forks: 23 direct forks and one fork of a fork, `Edd13Mora/xAIstudio`, found by listing the forks of every direct fork; the other 22 have none. Every branch of the forks not named here is at a tip already reviewed. Two branches carry a new tip that needs no verdict: ChristopheCONIGLIO's `work/xai-studio-*` branches are ancestors of the fork's own `main`, and vetax-by's `sign/operand-diagnostics-v3-7ce27624` adds one signing commit on top of the reviewed `build/operand-diagnostics-v3`.

| Fork / branch                                          | SHA                                        | Ahead / behind |
| ------------------------------------------------------ | ------------------------------------------ | -------------- |
| `johnsonzachary247-commits/xllama` / `nyx-wrapper`     | `f34804f2c0cef1dae4eadc4266e1b65325c7a4df` | 6 / 0          |
| `Edd13Mora/xAIstudio` / `main`                         | `7ae04ad1a20be47dcab87d146a13139b3e7a0566` | 153 / 207      |
| `raze-raptor/xllama` / `feat/d3d12-segment-kernels`    | `b6857c886e8c391f34cf7a2001f40322b1ef8519` | 3 / 48         |
| `raze-raptor/xllama` / `xboxai/upstream-merge-2026-1…` | `612c5fc74b3b1a85752827665a3aa731b5c39168` | 83 / 48        |
| `raze-raptor/xllama` / `research/upstream-performan…`  | `a066e43b3e071747572b334baf1e0b93f51d426c` | 1 / 99         |
| `Sco-a/xllama` / `perf/mmv-rows8`                      | `35e66f7dd27827cfc166f57b227d38a745427dae` | 320 / 396      |
| `Sco-a/xllama` / `perf/gpu-decode-prefill`             | `a266088db1f9b7ba5fe4566cd86951af3a7b2981` | 485 / 396      |
| `bjoern2088/xllama` / `jarvis-bigmodel`                | `540b0e60f7f31e9c161c0943de6f2bfdb4334d88` | 32 / 695       |

### raze-raptor: segment kernels, two of them already ported

`feat/d3d12-segment-kernels` (`f071cd41`, `49a4c1c5`, `b6857c88`) puts RMS_NORM, ADD/MUL with row broadcast, SwiGLU/GEGLU, SET_ROWS F32→F16, split-KV flash attention for up to 32 query tokens and a Q8_0 matmul behind the existing segment knob of [#1144](https://github.com/gianlucamazza/xllama/pull/1144). In segment mode a range check replaces the fixed ADD, ROPE and quantize barriers, and an input written earlier in the batch is quantized on the GPU instead of forcing a flush. The branch adds no file under `tests/`; its message says the WARP gate and a native run were not done. Its shader headers come from an older SDK dxc, not the pinned compiler.

**Two parts are already on `main`, as ports with a `Co-authored-by` trailer**, not clean-room rewrites:

- [#1207](https://github.com/gianlucamazza/xllama/pull/1207) (`03e84aa5`) carries `D3d12QuantCache::invalidate()` and its `note_write` wiring from `f071cd41` ("ported verbatim apart from an expanded comment"), and turns the fork's `track()` into `d3d12_barrier_ranges.h`.
- [#1208](https://github.com/gianlucamazza/xllama/pull/1208) (`094596a8`) carries the Q8_0 MMV kernel and the 16-byte load helpers from `f071cd41` and `b6857c88`. It adds host emulation and tests, and fixes two defects of the branch: Q8_0 went to the GPU with the knob off, and the emulation had no Q8_0 case.

Upstream wrote its own RMS_NORM and MUL ([#1215](https://github.com/gianlucamazza/xllama/pull/1215)), SwiGLU ([#1220](https://github.com/gianlucamazza/xllama/pull/1220), [#1221](https://github.com/gianlucamazza/xllama/pull/1221)), bounded decode flash attention ([#1231](https://github.com/gianlucamazza/xllama/pull/1231), [#1232](https://github.com/gianlucamazza/xllama/pull/1232)) and resident Flash KV ([#1239](https://github.com/gianlucamazza/xllama/pull/1239)–[#1242](https://github.com/gianlucamazza/xllama/pull/1242)).

**Evidence.** Every speed figure for these kernels was taken through the fork's RPC worker (llama-server on a PC, the console as a UWP worker), not in native xllama. The campaign logs under `docs/research/distributed/evidence/2026-12-11-campaign/` hold harness summary lines with a warm-up, three runs and the median, but no model hash, build SHA, package version or device identifier, and no `bench/results/` row or receipt. The greedy-parity logs it cites are empty, and `correct-seg.log` records the tool-call check as false where a commit message says the outputs match (VERIFIED). The divergence steps and the per-token budget are commit-message CLAIMs.

`xboxai/upstream-merge-2026-12-11` merges upstream `8457e8a5` and adds 83 commits, 606 files and most of the bytes as evidence: a UWP ggml RPC worker on the console, failover, IQ3_S and IQ2_S kernels with a per-(token, expert) `MUL_MAT_ID` expansion for LFM2.5-8B-A1B, a 35B expert routing trace with an LRU simulation, SSD read rates during decode, sigmoid and BF16/F16→Q8_0 requantization. A list of upstream candidates (`e77dc1cc`) mostly targets llama.cpp. The evidence names a homelab and its private addresses, which an import would have to remove. `research/upstream-performance-2026-12-10` is one page summarising upstream's own PRs; the page itself calls it a handover, not reproduced evidence.

**Verdict.**

- TAKEN: `invalidate()` and the barrier ranges (#1207), and the Q8_0 MMV with its 16-byte loads (#1208), both credited in [CONTRIBUTORS.md](../CONTRIBUTORS.md).
- RESEARCH-INPUT for [#753](https://github.com/gianlucamazza/xllama/issues/753): GEGLU, which `main` does not have yet, and the chain quantize.
- RESEARCH-INPUT for [#754](https://github.com/gianlucamazza/xllama/issues/754): split-KV flash attention up to 32 query tokens and SET_ROWS F16, as prior art only.
- RESEARCH-INPUT for [#481](https://github.com/gianlucamazza/xllama/issues/481) (and [#480](https://github.com/gianlucamazza/xllama/issues/480) for the SSD and expert-cache figures): the IQ3_S/IQ2_S kernels, the `MUL_MAT_ID` expansion, the routing trace and the read rates.
- RESEARCH-INPUT for [#690](https://github.com/gianlucamazza/xllama/issues/690): `-ctxcp 0` over RPC and the graph-cache cap.
- NOT-TAKEN: the fork-native worker, under [ADR 0014](adr/0014-distributed-transport-and-failure.md); sigmoid and requantization, which have no owner issue and no file-backed parity; the evidence tree as it stands.

### Sco-a: `perf/gpu-decode-prefill`

`perf/mmv-rows8` moved by three housekeeping commits, one of which fails the MSIX build if a model is inside it. `perf/gpu-decode-prefill` forks from that tip and adds 165 commits (260 paths, +5,536/−3,436):

- **Removals.** It deletes the diffusion flow and its tests.
- **CI and catalogue.** It pins CI actions by SHA and makes the Ministral GGUF the catalogue fallback.
- **Sampler.** It adds a llama.cpp patch that applies repetition penalties sparsely (`2ec81f7d`).
- **D3D12.** About thirty kernel variants, each behind a knob and measured one at a time. Most were reverted. Kept:
  - q8 scratch grown ahead to its previous peak (`0453c3ad`);
  - flash attention that skips PV work for dead query rows (`0edd49c4`);
  - PV accumulators remapped per output (`82a72a90`);
  - a decode-only GQA flash-attention shader (`0d486df0`);
  - support checks that accept the device KV heap (`b3f78bfb`, which ships off).

**Evidence.** For the first time the fork stores device rows: about 140 `r7-*` and `vpsy2-*` files under `bench/results/` with ABAB runs and selftest counts, summarised in `docs/research/evidence/one-s-ministral-performance.md`. The hardware label is operator-declared (Xbox One S). Six of the greedy-output JSONs are empty, so the "bit-identical" statement rests on the selftests and the greedy text (VERIFIED). The DXIL `cs_6_0` and wave-intrinsic trials were reverted: on the One S, DXIL was no faster than FXC, and the driver rejected the wave version (CLAIM).

**Verdict — NOT-TAKEN as a branch, unchanged. RESEARCH-INPUT per theme:**

- [#753](https://github.com/gianlucamazza/xllama/issues/753), the RAW/WAR/WAW range tracking of `fed01df0`. It held greedy identity three times but gained 0.45 %, and was reverted (`45f7a92a`) for race risk. It is prior art for the disjoint, partly overlapping and exactly overlapping cases.
- #753, the knob defaults. `55c1a8f3` and `cedd9603` show a knob that defaulted on when its file was absent: one hung the selftest, the other made an A/B measure nothing. An experimental knob defaults off, and the active variant is logged.
- [#754](https://github.com/gianlucamazza/xllama/issues/754), the dead-row guard and its interaction with tail tiles (`82a72a90`), the GQA decode shader and the KV-heap support checks: test cases for N not a multiple of 16, N = 1 and tail tiles.

The rejected trials are negative results for One S with FXC, and are no evidence for or against a Series S. The removals, the `models.tsv` fallback and the Pithos documents stay NOT-TAKEN. `main` pins actions by tag; pinning by SHA is a separate CI decision. The sparse-penalty patch has no number on a Series S, so it stays a sampler idea with no owner.

### johnsonzachary247-commits: a new fork with one original branch

Created 2026-12-13, MIT. `main` equals upstream `223d02d`. Fifteen of its sixteen branches are mirrors of upstream branches at the same tips, with upstream-authored commits. The one original branch is `nyx-wrapper`, six commits in `uwp/`: a "Nyx" companion overlay with a persona chat, spoken replies through `MediaPlayer`, and spoken input through the Whisper dictation with an automatic turn loop (`uwp/mainpage-nyx.cpp`, +388), plus a downloader fix.

**Verdict.**

- NOT-TAKEN: the companion overlay and its persona. It is a product surface with a fixed persona prompt, which the app does not ship.
- RESEARCH-INPUT for [#1192](https://github.com/gianlucamazza/xllama/issues/1192): `54069f41`. It reports that the whisper-base download froze twice at its full size because the CDN kept the connection open after the last byte (CLAIM), and it stops reading once the pinned size has arrived and lets the SHA-256 check decide. Open [#1206](https://github.com/gianlucamazza/xllama/pull/1206) cuts a 60 s stall and retries. On its own that would turn this case into three stalled attempts and a failure instead of a hang. The case to cover is a body that has delivered every pinned byte and never ends.

### Edd13Mora/xAIstudio: Xbox One build of a derived product

A fork of [ChristopheCONIGLIO/xAIstudio](#christopheconiglioxaistudio-100), created 2026-12-12, MIT. Two commits on its parent:

- `5ba1c830` makes the C++ architecture a property that defaults to `/arch:AVX` for Xbox One (Jaguar has no AVX2 or FMA), gives the package its own identity, and makes a 0.8B model the starter.
- `7ae04ad1` publishes the package to an orphan `pkg` branch.

**Verdict — NOT-TAKEN**, like the other Xbox One ports: the default changes the Series S/X CPU reference.

### Carried from #1193

Two Sco-a fixes on `perf/mmv-rows8` were checked against `main` in the unmerged 2026-12-09 pass ([#1193](https://github.com/gianlucamazza/xllama/pull/1193)); neither bug reaches `main`. [`4737b443`](https://github.com/Sco-a/xllama/commit/4737b4439) holds a split closing tag inside a reasoning block, which `ThinkingStreamSplitter::push` in `src/bridge/thinking_split.cpp` already does. [`41e9cd8e`](https://github.com/Sco-a/xllama/commit/41e9cd8e6) relaxes a "C6 sidecar" snapshot check that exists only in the fork.

### bjoern2088 `jarvis-bigmodel`

Four more commits on 2026-12-09 bundle Qwen3-4B and Qwen2.5-7B, both Q4_0, in the package. The model is still inside the MSIX, so the verdict of 2026-12-08 stands.

## Inventory addendum, 2026-12-20

Compared against upstream [60fe416](https://github.com/gianlucamazza/xllama/commit/60fe416f). Only Git objects and committed files were read; nothing from a fork was built or run (`NOT_RUN`). The dispositions below are proposals. GitHub counts 23 forks: 22 direct forks and `Edd13Mora/xAIstudio`, a fork of a fork. Of those, only `johnsonzachary247-commits/xllama` was pushed after the [2026-12-14 addendum](#inventory-addendum-2026-12-14); every other branch is at a tip already reviewed.

`Sco-a/xllama` is no longer in the fork list. The old name now redirects to `Sco-a/ministral-xbox`, which the API reports as a repository that is not a fork (`fork: false`, created 2026-12-17, MIT). Its branches keep the tips reviewed before (`perf/mmv-rows8` at `35e66f7`, `perf/gpu-decode-prefill` at `a266088`). A second standalone repository, `Sco-a/visionpsy2-xbox` (created 2026-12-13, MIT), carries the vision product. Neither shows up when forks are listed, so a fork pass also lists the contributor's own repositories. Because neither repository shares the fork network, GitHub's compare API cannot give ahead/behind counts against upstream. The table counts commits since the tip reviewed last.

| Repository / branch                                | SHA                                        | Since the reviewed tip       |
| -------------------------------------------------- | ------------------------------------------ | ---------------------------- |
| `Sco-a/ministral-xbox` / `main`                    | `f250e53aa4257808a62b3702537c4f508712a8ec` | 49 after `a266088`           |
| `Sco-a/visionpsy2-xbox` / `perf/draft-spec`        | `f68ab2c2176a69aaab04d24c350fee6c4b6f6d02` | 3 after its `main` `2a363b0` |
| `johnsonzachary247-commits/xllama` / `nyx-wrapper` | `ec419ea719f61ca1b5cfdef6eb474087ddb6e79e` | 24 after `f34804f`           |

The `main` of `visionpsy2-xbox` up to `2a363b0` (the vision product with its GDN and SSM work) is not reviewed in this pass. On 2026-12-21 it moved to [`4f7c5557`](https://github.com/Sco-a/visionpsy2-xbox/commit/4f7c5557d9a6), and those two commits were read on 2026-12-22 (VERIFIED in the diff, `NOT_RUN`):

- [`d901f00b`](https://github.com/Sco-a/visionpsy2-xbox/commit/d901f00ba9) replaces the Ministral Reasoning system prompt with one that asks for `<think>` tags, and makes F32X the default on Shader Model 5.1 with the knob still overriding it. Both are the changes already described for `perf/draft-spec` and `abb68e6d` below.
- `4f7c5557` updates two GitHub Actions.

Neither changes a verdict below: NOT-TAKEN. The F32X default applies to Shader Model 5.1 only, and the Series S receipts report 6.4 ([baseline](research/gpu-acceleration-baseline.md)). The prompt is the fork's own persona.

### Sco-a: ministral-xbox

The 49 commits are dated 2026-12-17 and 2026-12-18.

- **Product.** The identity becomes `Pithos.Xllama`, the training tree is removed, and the documentation is rewritten for a Ministral 3 product on the Xbox One S.
- **LAN API.** The fork hardens its API. An empty key now fails closed (`bc8408f2`), and the Bearer check answers `401` before the body is read (`afc2ed9e`). [`43c16fad`](https://github.com/Sco-a/ministral-xbox/commit/43c16fad) refuses, with `403` from the request head, a `Host` header that names a DNS name. Only an absent `Host`, an IP literal, `localhost`, a single-label name and `*.local` pass, so a DNS-rebinding page on an ordinary DNS name cannot reach the console. Single-label and `.local` names stay trusted: a page served under one, on a network whose resolver the attacker controls, still passes. The check is a pure helper in `api_policy.h` with host tests.
- **D3D12 port.** [`c283fff9`](https://github.com/Sco-a/ministral-xbox/commit/c283fff9) ports the vision product's backend stack in one commit (`ggml_d3d12.cpp` +1,782/−978). It includes an async submit ring (default on), tile-128 Q4_K GEMM, GET_ROWS for Q4_K and for F32 rows from the KV heap, a fast Q8_0 GEMM and SIGMOID.
- **GET_ROWS from the KV heap.** [`705f2e7d`](https://github.com/Sco-a/ministral-xbox/commit/705f2e7d) turns that path from opt-out into opt-in (`d3d12-getrows-kv.txt`). It also skips its selftest case unless the knob is set. The message says the case `get_rows_kv:2048:1024:6` did not finish within the 1,200 s console timeout (CLAIM: no log is committed). The path reads the recurrent cache state (`cache_r`/`cache_s`) on the GPU, and it is opt-out in the vision product it came from. The commit contains the hang and does not find its cause.
- **F32X default.** [`abb68e6d`](https://github.com/Sco-a/ministral-xbox/commit/abb68e6d) makes the F32X GEMM the default on Shader Model 5.1. Its message says the 78–92 tok/s receipt had run with `d3d12-f32x.txt` set. A fresh LocalState fell back to the per-column MMV and measured 14.78 tok/s prefill, and setting the knob brought it back to 72.79. This restores the earlier figure; it is not a new speed-up.
- **Archived arms.** [`f250e53a`](https://github.com/Sco-a/ministral-xbox/commit/f250e53a) adds a table to `docs/research/one-s-hardware-ceiling.md`. It lists seven arms, each measured and left off:
  - wave-intrinsics GEMM: the driver refused the PSO, so it never ran;
  - persistent MMV: −1.1 % on k/v against a +3 % gate;
  - FA decode v2: 22 % slower;
  - MMV in-graph: never engaged in the LM graph;
  - FA decode v3: −1.2 % against a +5 % gate;
  - GEMM with b128 LDS: 68–115 % slower;
  - graph double-buffering (below).

  Each arm names its CSV under `bench/results/`. The table names speculative decoding and weight reduction as the directions not yet tried.

- **Double-buffering.** [`b7162b39`](https://github.com/Sco-a/ministral-xbox/commit/b7162b39) submits graph N+1 before waiting on the fence of N (`d3d12-double-buffer.txt`, which requires the async ring). The six CSVs of [`005424b4`](https://github.com/Sco-a/ministral-xbox/commit/005424b4) and [`e70d7a74`](https://github.com/Sco-a/ministral-xbox/commit/e70d7a74) give three off/on pairs, and their rows match the commit message (VERIFIED):

  | Pair | Decode off / on (tok/s) | Prefill off / on (tok/s) |
  | ---- | ----------------------- | ------------------------ |
  | 1    | 6.59 / 6.81             | 72.33 / 72.80            |
  | 2    | 6.64 / 6.74             | 72.57 / 72.91            |
  | 3    | 6.81 / 6.70             | 72.64 / 72.68            |

  The decode medians are 6.64 and 6.74 (+1.5 %), and pair 3 is slower with the knob on. Working set (2,649 MB), GPU memory (2,073 MB) and TTFT (about 29.3 s on a 2,131-token prompt) do not move. The runs used Ministral 3 3B Reasoning Q4_K_M, context 4096, six threads and 16 generated tokens. The host column reads `xbox-unknown-u256-g99-noeog`; the One S is the repository's own statement.

**Verdict — NOT-TAKEN as a repository, unchanged. RESEARCH-INPUT per theme:**

- [#753](https://github.com/gianlucamazza/xllama/issues/753) and [#754](https://github.com/gianlucamazza/xllama/issues/754): the KV-heap GET_ROWS hang is a negative case. `main` has GET_ROWS on weights only (the Q6_K embedding of [#309](https://github.com/gianlucamazza/xllama/issues/309), `ggml_d3d12.h`). It has no path that reads the KV heap, so there is nothing to disable. A future one needs a bounded selftest, a stated owner and lifetime for the recurrent-state buffer, and the fence rules of [#714](https://github.com/gianlucamazza/xllama/issues/714) before it runs on a console.
- #753, knob defaults: `abb68e6d` is a third case after `55c1a8f3` and `cedd9603`. A receipt has to record which knob files were set, or a fresh LocalState measures a different path.
- GPU-first program ([GPU acceleration report](research/gpu-acceleration-report.md)): the seven archived arms and double-buffering are negative results for the One S with FXC. They count neither for nor against the same ideas on a Series S. Before any of them is tried again on a Series S, there has to be a reason specific to that GPU.
- LAN API: `43c16fad` is prior art for a `Host` check. `main` refuses disallowed browser origins (`api-origins.txt`, [#968](https://github.com/gianlucamazza/xllama/issues/968)) and has an optional token. It has no `Host` check. A rebinding page is same-origin, so its GET requests carry no `Origin`. [#1273](https://github.com/gianlucamazza/xllama/issues/1273) owns that gap.

### Sco-a: visionpsy2-xbox `perf/draft-spec`

[`f68ab2c2`](https://github.com/Sco-a/visionpsy2-xbox/commit/f68ab2c2) adds speculative decoding with a draft model (22 files, opt-in through `draft-model.txt` and `draft-k.txt`). The two commits before it add think tags to the Ministral system prompt and the F32X default above. Read in the diff (VERIFIED):

- A second, smaller model runs in its own CPU-only context and proposes `k` tokens greedily: 4 by default, at most 8. `k` is capped by the tokens left in `n_predict` and by `n_batch`, so a round cannot overshoot the budget.
- The draft's first token is compared with the main model's next token before any more is drafted. On a mismatch the main token is committed and nothing speculative is decoded.
- The main model verifies the draft in one batched decode and keeps the longest matching prefix. The bonus token after that prefix is then decoded as a separate single-token step, so a full round costs `k` draft decodes, one `k`-token verify and one more main decode.
- It runs under greedy sampling only. It turns off with a grammar or a forced reasoning token. The main and draft models must map every token id to the same piece, and both are charged into one memory admission that fails closed.
- When the main cache refuses to rewind its tail, generation ends with `RewindFailure`, the same rule `main` applies to prompt lookup. Hybrid and recurrent models therefore cannot use it. A draft cache that refuses to rewind only turns drafting off.
- Counters: `n_drafted` is not incremented when the first draft token is rejected, and `n_accepted` adds the whole accepted prefix even when EOG or a stop sequence ends emission inside it. An acceptance rate computed from these counters reads high.
- There is a host test for the accept/rollback helper, a Session test for greedy byte identity, and an A/B script in the fork (`bench-draft-spec.sh`). No device row or receipt was added.

**Verdict — NOT-TAKEN; RESEARCH-INPUT with no owner.** [#210](https://github.com/gianlucamazza/xllama/issues/210) shipped draft-free prompt lookup and is closed. A draft model is a second resident model, and the one-resident-session invariant ([AGENTS.md](../AGENTS.md#invariants), `SessionHub`) says two models do not fit the console budget, so taking it would first need a decision record. What would reopen it: corrected counters, and a paired Series S comparison of draft model, prompt lookup and plain decode on the same main model, prompt and context, including the draft's memory.

### johnsonzachary247-commits: `nyx-wrapper` becomes Roxy

Twenty-four commits on 2026-12-19 and 2026-12-20, by "Roxie". The companion is renamed Roxy and gets the following:

- a WebView 3D renderer with an animation library and custom GLB upload;
- a Kokoro voice frontend;
- LAN routes for hot updates and a chunked model upload;
- Whisper base and LFM2.5-1.2B bundled in the MSIX (`ca27ae8c`, `7acee83c`).

Under `include/xllama/` it adds six `nyx_*` headers.

[`ac01edfe`](https://github.com/johnsonzachary247-commits/xllama/commit/ac01edfe) releases the dictation compute permit in the worker before posting the result to the UI. In the fork, `FinishDictation` sends the transcript straight into `StartInference`, which needs the same permit, so every spoken turn failed with "Busy right now". On `main`, `FinishDictation` writes into the prompt box and never sends (`uwp/mainpage-dictation.cpp`), so the bug does not reach `main`.

**Verdict.**

- NOT-TAKEN: models inside the MSIX (`main` ships none, and `check-coherence.py` and the MSIX inventory refuse one), the persona overlay and renderer, and LAN routes that write models or code onto the console.
- RESEARCH-INPUT for any future voice turn that sends without a press: the dictation permit has to be released before the UI callback starts inference.

## Inventory addendum, 2027-01-02

Compared against upstream [42b4aa9](https://github.com/gianlucamazza/xllama/commit/42b4aa9d). Only Git objects and committed files were read; nothing from a fork was built or run (`NOT_RUN`). The dispositions below are proposals. The fork collection returns 26 direct forks, all MIT, and GitHub counts 28: `ChristopheCONIGLIO/xAIstudio` reports two forks of its own, of which this pass identified only `Edd13Mora/xAIstudio`. `Chorss/xllama` is not in the collection returned today. Five forks were created after the [2026-12-20 addendum](#inventory-addendum-2026-12-20): yahyatoubali (no commit of its own), HaYanJongSeong, jesus97059-star, rutantan and knyazz. Two older forks moved: vetax-by and johnsonzachary247-commits. Every other fork has the push date it had on 2026-12-20.

| Fork / branch                                       | SHA                                        | Ahead / behind   |
| --------------------------------------------------- | ------------------------------------------ | ---------------- |
| `knyazz/xllama` / `xbox-ai` (default)               | `e4bfe72b88b5d8ffba9c85fb215aeb6e9e21448b` | 71 / 44          |
| `knyazz/xllama` / `xbox-dev`                        | `dc7618359603e240812e4b73d002a531571e129c` | 85 / 44          |
| `HaYanJongSeong/xllama` / `main`                    | `d96101a4ef18f4d44f67dd2d18f479f45187e6f5` | 1 / 53           |
| `rutantan/xllama` / `feat/chat-profiles`            | `7b0f8c80`                                 | 4 / 43           |
| `jesus97059-star/xllama` / `adi-worker`             | `98c50f74`                                 | 4 / 48           |
| `vetax-by/xllama` / `reader/held-stream-04b0499f`   | `4e7e71ba970cb810f0d9f3ba54c57a5515e184f5` | 1 / 53           |
| `vetax-by/xllama` / `feat/uwp-held-reader-00347d3e` | `de8ddc49`                                 | 1 / 53           |
| `vetax-by/xllama` / `build/streaming-chat-1.16.0.8` | `f9d54c2f`                                 | orphan           |
| `johnsonzachary247-commits/xllama` / `nyx-wrapper`  | `0eea0bf4`                                 | 5 after ec419ea7 |

The remaining new branch names of rutantan and jesus97059-star (`chore/llama-pin-v1.1.1`, `feat/gdk-pc-core`, `bench/llama-v111-base`) hold upstream-authored commits only.

### knyazz: Series S experiments on three models

The repository was created on 2026-12-30; its commits are dated from 2026-12-19. `main` is upstream `c7d33a19` (v1.17.0, #1296), which is also the merge base of both branches, because `c5f5a447` merges that release. `xbox-ai` is the default branch and ends at the README commit. `xbox-dev` contains it and adds 14 commits of 2026-12-30 and 2026-12-31. Against the merge base, `xbox-dev` changes 139 paths (+63,422/−3,187); without `shaders/generated/` that is 97 paths, +9,689/−285. [Code range](https://github.com/knyazz/xllama/compare/c7d33a19...dc7618359603e240812e4b73d002a531571e129c)

This pass read the commit subjects, the changed paths and the fork's own documents. It did not review the kernels or the patches line by line, so every theme below names what the fork says it does (CLAIM unless marked).

- **Models.** The README names three profiles, each with a caveat of its own: Gemma 4 E2B Q4_0 ("start with 16K. At 32K the model sometimes missed a fact in the middle of the prompt"), Dory 2.0 4B Q4_K_M (16K for routine work) and Inkling 2 Mini UD-IQ1_S (start with 2K; the 4K profile "can take several minutes to process a new prompt"). `uwp/models/manifest.json` is unchanged: the profiles need separately provisioned files and catalogue entries (VERIFIED).
- **llama.cpp patches.** `patches/0011-inkling2-loop.patch` (2,329 lines) adds the Inkling 2 loop architecture and Dory 2 support to the graph, the KV cache and the CPU kernels. `patches/0010-cpu-gqa-prefill.patch` (643 lines) adds a grouped F16 CPU flash attention. Two of the three models therefore do not load on the pinned llama.cpp without the fork's patch (VERIFIED from the patch list).
- **D3D12 prefill.** Eight- and sixteen-column Q4_0 tiles (`d3d12-prefill-columns.txt`, with five reduction and packing variants under `d3d12-c8-reduce.txt`), joint and striped four-column kernels for Q4_K and Q6_K, and a packed GPU q8 quantizer.
- **D3D12 attention.** A flash-attention prefill shader, MQA variants that skip fully masked 16 by 32 tiles (`d3d12-gemma-skip-masked.txt`, seven modes), split-K decode shaders, and a 24-head variant for Dory. All are knob files, off when absent (per `docs/gguf-gpu-decode.md` in the fork).
- **Prefix reuse.** Bounded recurrent checkpoints for Dory that survive an edit, and aligned prefix snapshots for Inkling under a per-model memory budget (`session_llama.cpp` +722, `tests/test_prefix_snapshot.cpp` +95).
- **MoE.** Inkling streams selected experts from the SSD into a bounded cache, 2,560 MiB in the chat session, with grouped and overlapped reads and a lookahead (`moe_expert_stream.cpp`, `moe_expert_cache.h`, new `moe_lookahead.h`). It builds on the Reader and cache of #668.
- **Gated Delta Net.** Row-local state updates and skipped padded rows for Dory prefill.
- **Threads.** Prompt threads set apart from decode threads.
- **Product.** A Russian on-screen keyboard, four Qwen3 reply modes, Gemma reasoning modes with a numbered-record lookup, and a LAN route `POST /api/ui/input` that fills the prompt box on the TV for the user to send.

**Evidence.** The branch adds no `bench/results/` row, no directory under `docs/research/evidence/`, no raw log and no device receipt (VERIFIED). Host tests change in twelve files, among them `test_d3d12_flash_reference.cpp` (+148), `test_ggml_d3d12.cpp` (+131) and `test_session_spec.cpp` (+127). The README states the status itself: build 4079 ([`eaef5676`](https://github.com/knyazz/xllama/commit/eaef5676f41b88c60c3e477e7f455a77252d8a15)) is "the Series S reference for these experiments", the OpenCode trials "used selected tasks and client-side checks", and the 4080 candidate "passed host checks and still need[s] a Windows package and console validation". That statement was written at `e4bfe72b`; the 14 later commits of `xbox-dev` have no stated console status.

**Verdict — NOT-TAKEN as a branch; RESEARCH-INPUT per theme.** Like [Chorss](#chorss-featd3d12-perf-and-featd3d12-rope-gpu-590), it works on the Series S itself and keeps every experiment behind a knob that is off when absent, which makes its kernels directly relevant prior art. Unlike Chorss's RoPE branch, which came with Series S selftest receipts, it has no file-backed comparison, and every owner issue asks for one.

- [#778](https://github.com/gianlucamazza/xllama/issues/778): the eight- and sixteen-column Q4_0 tiles and the joint K-quant kernels. `main` has the four-column `_c4` kernels; #778 asks whether a kernel that reads each activation block once is a gain, which is the question these variants answer differently five times.
- [#754](https://github.com/gianlucamazza/xllama/issues/754): flash-attention prefill, the masked-tile skip and split-K decode. The fork's own 32K result for Gemma (a missed record with either attention variant) is a negative case to reproduce before a long-context claim.
- [#753](https://github.com/gianlucamazza/xllama/issues/753): the packed q8 quantizer, under the arithmetic contract of [ADR 0017](adr/0017-gpu-q8-activation-quantization.md).
- [#480](https://github.com/gianlucamazza/xllama/issues/480), [#481](https://github.com/gianlucamazza/xllama/issues/481) and [#834](https://github.com/gianlucamazza/xllama/issues/834): the expert cache sizes, read grouping and lookahead. #834 requires held-out route traces before any cache policy changes, so these are candidates for that comparison, not a policy.
- Prefix checkpoints: `main` already rebuilt recurrent-state capture (`capture_prefix_snapshot`, #554). What is new here is reuse across an edit and a per-model budget; it needs an owner issue.
- Prefill and decode threads, and the Gated Delta Net changes: #421, as CPU work with a paired Series S profile.
- NOT-TAKEN: patches `0010` and `0011`. [#273] reopens only for a GGUF that runs on the current llama.cpp with no fork, and a 2,329-line architecture patch would be carried across every pin bump, starting with the open [#1289](https://github.com/gianlucamazza/xllama/pull/1289). Dory and Inkling profiles wait for upstream llama.cpp support and then for the [validation ladder](architecture.md#model-validation-ladder-best-practice).
- NOT-TAKEN in this review: `/api/ui/input` and the keyboard. The route lets a LAN client write into the console UI, which is a LAN contract decision for [api-endpoint.md](api-endpoint.md); the keyboard is a UI feature that would need its own pull request.

What would reopen a theme: one knob at a time on a CI package of `main`, with the knob files recorded, paired Series S rows under `bench/results/` and the selftest receipts, as for #1207 and #1208.

### HaYanJongSeong: a `kv_q8` catalogue field

One commit, [`d96101a4`](https://github.com/HaYanJongSeong/xllama/commit/d96101a4ef18f4d44f67dd2d18f479f45187e6f5), on upstream `4a498164`: four files, 12 lines added, none removed. A manifest entry may carry `"kv_q8": true`. `parse_entry` rejects a non-boolean value, `ManifestEntry` and `CatalogueLoad` carry the flag, and `resolve_session_params` copies it into `SessionParams::kv_q8`, which already exists (#171, #582), already takes part in the hub reuse rule and already falls back to an F16 cache when the q8 context cannot be created. No entry sets it. The commit applies to `main` `42b4aa9` without conflict (VERIFIED with `git cherry-pick -n`; not built).

It adds no test and no documentation. Its message says the flag halves the KV bytes "so a denser quant at a 64K window can fit" the Series S limit (CLAIM, no measurement).

**Verdict — ACCEPT WITH CHANGES (proposed).** The [2026-12-01 review](#christopherbearman-bbf0104c9e7e6c-589) declined `kv_q8` catalogue rows "until a model-matrix ladder exists". That was about entries that turn it on; this is the field alone, default off, and it is what a ladder run would need. Before it merges it needs host tests for the parser and for `resolve_session_params`, the field in the manifest documentation, and the author's credit. An entry that sets it still goes through the ladder with paired prefill, decode, peak memory and a quality check against the F16 cache.

### vetax-by: the held-file Reader, already ported

`reader/held-stream-04b0499f` ([`4e7e71ba`](https://github.com/vetax-by/xllama/commit/4e7e71ba970cb810f0d9f3ba54c57a5515e184f5), 14 files, +1,360/−25) is one commit on upstream `4a498164` with host tests and a Windows harness. `main` carries it as [#1305](https://github.com/gianlucamazza/xllama/pull/1305) (`e16fc789`, `Co-authored-by` trailer) after the probe of [#1301](https://github.com/gianlucamazza/xllama/pull/1301), and the Series S results are in [the 2026-12-30 evidence](research/evidence/2026-12-30-moe-reader-series-s/README.md). **TAKEN.** `feat/uwp-held-reader-00347d3e` is the earlier, smaller form of the same work.

The other new branches are packaging: `build/streaming-reader-*` and `build/streaming-chat-1.16.0.5` to `.8` are orphan commits holding a recipe (`recipe/FULL.patch`, up to 11,147 lines, a build script and a workflow), and the `sign/*` branches sign those packages. The latest, of 2027-01-01, is titled "Verify streaming chat execution profiles and package x64 revision 8". The recipe patches were not read in this pass. **RESEARCH-INPUT for #480 and #481**, as before; the signing lane stays NOT-TAKEN.

### rutantan, jesus97059-star, johnsonzachary247-commits

Commit subjects and changed paths only.

- **rutantan `feat/chat-profiles`** (36 files, +1,689/−29): chat profiles for the pad chat and a chat page served by the LAN API, with host tests (`test_chat_profile.cpp`, `test_web_chat.cpp`), and the package version set to 1.17.1. No verdict yet. A browser chat page is the LAN surface declined for EgbertJiang and christopherbearman; the profiles touch the rule against Settings magic for system prompts ([AGENTS.md](../AGENTS.md)). It needs a read of the diff.
- **jesus97059-star `adi-worker`** (42 files, +3,540/−3, mostly a new `adi/` tree): a remote matmul worker and client, whole layers on the worker, and a 3-bit 30B model shared between the console and a PC. No verdict yet. It belongs to the [distributed program](research/distributed/README.md) and [ADR 0014](adr/0014-distributed-transport-and-failure.md), like raze-raptor's worker.
- **johnsonzachary247-commits `nyx-wrapper`**: five more commits (a model library, bulk LAN upload, a character carousel). The verdict of 2026-12-20 stands: NOT-TAKEN.
