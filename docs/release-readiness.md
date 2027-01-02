# Release readiness

**This document is historical.** It records the plan that led to the Store
edition, its checklists and the App and Game measurements. The rules in force,
the model licences and the Store packaging steps are in
[store-edition.md](store-edition.md). What each edition offers is in
[editions.md](editions.md). Section numbers stay as they were, because other
pages and code comments cite them.

**Status (2026-08-26):** Phase 0 discovery + Phase 1 **engineering foundation**
landed, **five screenshots** captured (§9), **D1 App vs Game measured**
(§6 — Store route is App only; UWP games are no longer accepted), and **reduced-SKU console smoke PASS** (§10 —
CI run `32963270335`, catalogue signature verification + download + GGUF chat +
`set_api` reject). Dev evidence is recorded per release; the current record is the newest dated
`bench/results/*-series-s-release/` directory.
The 2026-08-26 capture `bench/results/phase17-console-2026-08-26.csv` (3
warm-state repetitions) is historical. Methodology and the missing external
power evidence are documented in `bench/README.md`. The catalogue verifier uses the pinned `release-v1` RSA
public key; CI signs reduced-SKU bundles with the private key held in
`XLLAMA_CATALOGUE_PRIVATE_KEY`.

Before tagging a release: if perf-relevant PRs (decode loop, prefill or a
sampler chain) merged since the last remeasure, run
`scripts/bench-headline-remeasure.sh` on the release package. See
[bench/README.md § Release headline remeasure](../bench/README.md#release-headline-remeasure).

Supported on Series S and Series X. The project measures on Series S. Repairs and Series X results contributed by Eidon Labs Inc (Joshua Henne and Aletheia).

Developer Mode packages are test-signed (`CN=xllama-dev`). Store SKU
identity is injected at build time from the `store` GitHub Environment
(§9); the committed Store manifest has placeholders only. Privacy URL:
<https://gianlucamazza.github.io/xllama/privacy.html>.

**Audience:** hobbyist local-LLM users with an Xbox Series S in Developer Mode.
Contributors keep the Developer Mode sideload path.

**Related:** product intent in [positioning.md](positioning.md);
`docs/api-endpoint.md` (LAN: research SKU only);
`docs/install-release.md` (Developer Mode only today).

---

## 1. Baseline (what ships today)

**Historical.** Current edition facts: [editions.md](editions.md).

| Area               | Current                                           | Reduced SKU                                             |
| ------------------ | ------------------------------------------------- | ------------------------------------------------------- |
| Distribution       | Device Portal sideload + CI / GitHub Release      | Not distributed; CI artifact only (`workflow_dispatch`) |
| Signing            | `Publisher="CN=xllama-dev"`, self-signed test PFX | Unsigned CI artifact; Partner Center signs a submission |
| Package identity   | `GianlucaMazza.xllama`                            | Injected at build time from `store` environment secrets |
| LAN API            | Opt-in, unauthenticated                           | **Absent**                                              |
| USB models         | `removableStorage` + `E:\xllama\models`           | Prefer **absent**                                       |
| Content / AI       | No age gate, no generative-AI disclaimer          | Age note + first-run disclosure                         |
| Privacy            | HTTPS GitHub Pages (`privacy.html`)               | Same URL                                                |
| Docs product claim | “Developer Mode only”                             | Dual path only after a public cut                       |

Manifest capabilities today (`uwp/AppxManifest.xml`): `internetClient`,
`privateNetworkClientServer`, `removableStorage`. Reduced-SKU target:
**`internetClient` only** (unless review forces another justified capability).

---

## 2. Product decisions (D1–D4)

**Historical.** Current edition facts: [editions.md](editions.md).

### D1 — Game vs App designation

The rule is in [store-edition.md D1](store-edition.md#d1--game-vs-app-designation).
The gate below is the one the plan set before measuring.

**Gate (Phase 0 spike):** on a Series S, with the shipping default chat model
(`lfm25-350m`), run the same short decode bench under **App** and **Game**.
Record tok/s + peak working set. Procedure: §6 below. The headless bench
starts and ends within about ten seconds of launch, before the system caps an
App's CPU, so it cannot show the App slowdown: measure App in the UI process
(LAN API) more than 20 seconds after launch. On a Series X the App
designation then runs much slower ([#457](https://github.com/gianlucamazza/xllama/issues/457),
[uwp-constraints.md §5](uwp-constraints.md)).

- If App mode is unusable for the intended product → do not ship a Store
  package; keep the public path on Developer Mode.
- If App mode is “good enough” for hobbyist default chat → document the delta
  and avoid advertising Game-only numbers as if they were App.

### D2 — Dual-track SKU

Moved to [store-edition.md](store-edition.md#d2--dual-track-sku).

### D3 — Reduced-SKU surface cuts

Moved to [store-edition.md](store-edition.md#d3--reduced-sku-surface-cuts).

### D4 — Generative AI bar (minimum)

Moved to [store-edition.md](store-edition.md#d4--generative-ai-bar-minimum).

---

## 3. Phases (summary)

| Phase                            | Goal                                                  | Exit                                      |
| -------------------------------- | ----------------------------------------------------- | ----------------------------------------- |
| **0 Discovery**                  | Go/no-go, this doc, App vs Game spike, licence matrix | Written go or stop                        |
| **1 Reduced SKU code**           | `XLLAMA_STORE_SKU`, capabilities, CI variant          | Installable reduced MSIX smoke on console |
| **2 Compliance pack**            | Privacy URL, age notes, screenshots, NOTICE           | Public description complete               |
| **3 Public Developer Mode path** | GitHub Release + sideload remain the install path     | Hobbyist Developer Mode install works     |

---

## 4. Model licence matrix (catalogue)

Moved to [store-edition.md](store-edition.md#model-licence-matrix-catalogue).

---

## 5. Gap checklist

### Account / process

- [x] Privacy policy URL:
      <https://gianlucamazza.github.io/xllama/privacy.html>
- [x] Support contact published (GitHub Issues)
- [x] Age / generative-AI notes drafted (§11)

### Engineering

- [x] `XLLAMA_STORE_SKU` / `XllamaStoreSku=true` strips LAN / USB / headless flags
- [x] `uwp/AppxManifest.store.xml` (`internetClient` only); Identity Name,
      Publisher and PublisherDisplayName are placeholders; the `store_sku`
      lane injects them from the `store` environment secrets (fail closed)
- [x] `build-uwp.ps1 -StoreSku` (+ `/p:XllamaStoreSku=true`)
- [x] CI reduced-SKU lane via `workflow_dispatch` `store_sku=true` → artifact
      `xllama-appx-store` (no VM; not on every PR)
- [x] Configure the repository secret `XLLAMA_CATALOGUE_PRIVATE_KEY` with the
      offline RSA private key whose public half is compiled into
      `uwp/model-downloader.cpp`; the reduced-SKU workflow signs the bundled
      catalogue before packaging and fails closed when the secret is absent.
      Verified in CI run `32963270335` and by the reduced-SKU console smoke on
      2026-08-26.
- [x] Store SKU catalogue filter: `store: true` on App-budget CPU chat only
      (`lfm25-230m`, `lfm25-350m`); image and over-budget entries dropped;
      signed catalogue still required; no smollm2 fallback.
- [x] `install-latest-build.sh --store` (Linux → Device Portal)
- [x] First-run generative-AI disclaimer (`LocalState\disclaimer.accepted`)
- [x] Store SKU basic content filter on by default (`content_filter.h`,
      packaged `content-filter.txt`); opt-out is Settings + age confirmation
      (`LocalState\mature-content.opt-in`). Developer Mode leaves it off.
- [x] Privacy draft [`privacy.md`](./privacy.md)
- [x] NOTICE / runtime attributions draft (`NOTICE` at repo root; MSIX copies under `licenses/`)
- [x] App vs Game spike results filed under `bench/results/`
      (`store-app-vs-game-2026-08-21.csv`, CI `1.5.5.922`, `lfm25-350m`)
- [x] Console smoke of reduced SKU (chat + model download) —
      `validate-console.sh store` PASS 2026-08-26 on CI run `32963270335`
      (package revision `959`, Game). Install start-app downloaded
      `lfm25-350m` from the built-in model list; gate: GGUF chat with a saved
      title + `set_api` rejected (`LAN API not available in Store SKU`). Dev
      SKU restored after.

### Public description

- [x] Screenshots (5, 1920×1080, `docs/screenshots/store/`, 2026-07-30)
- [x] EN title / description / features (§9; no trailer yet)
- [x] “Not affiliated with or endorsed by Microsoft” (description + first-run disclaimer)
- [x] Hardware: supported on Series S and Series X; measured on Series S
      (§9 additional requirements)
- [x] Category / metadata decision from D1: **App only** (UWP games are no
      longer accepted in the Xbox Store). App runs default CPU chat only;
      the App and Game memory figures are in
      [uwp-constraints.md](uwp-constraints.md) §14c. See §6.
- [x] In-app report path (Settings → GitHub Issues catalogue-report form)

### Go/no-go

- [x] **Go** only if: App-vs-Game acceptable, core catalogue licences OK,
      generative-AI bar accepted (or text-only fallback). Outcome: go. The
      reduced edition went live on the Microsoft Store for Xbox on
      2026-12-03 (1.12); [editions.md](editions.md) has the current split.
- [ ] **Stop / pivot** to “public Developer Mode only” if App mode is unusable
      for the intended product, or model/AI policy blocks a public cut.

---

## 6. Spike procedure — App vs Game resources

**Superseded for current weights.** The 2026-08-21 App vs Game spike used
`lfm25-350m` **Q4_K_M**. The Store catalogue now ships QAD Q4_0. The 320 MiB App
peak is that August Q4_K_M measurement
([`bench/results/store-app-vs-game-2026-08-21.csv`](../bench/results/store-app-vs-game-2026-08-21.csv)).
App-designation peak memory for the QAD Q4_0 builds is not measured. Current
edition facts: [editions.md](editions.md).

**Goal:** quantify whether a public **App** designation can run the default
hobbyist path.

**Prerequisites:** Series S in Developer Mode (the project has no Series X), current
shipping MSIX, the recommended chat model already provisioned (`lfm25-350m`), Device
Portal access.

1. Install / upgrade to current unified package (`install-release.md`).
2. Dev Home → xllama tile → **View details** → set **App type = App**.
3. Cold-start app, load `lfm25-350m`, run a fixed prompt (same as a known bench
   row, e.g. short decode from `bench/README.md` methodology).
4. Capture: decode tok/s, prefill tok/s if available, `peak_working_set_mb` (log
   or headless bench if still available on dev SKU), GPU budget if logged.
5. Switch **App type = Game**, reboot/relaunch if needed, repeat **identical**
   prompt.
6. Write CSV under `bench/results/store-app-vs-game-<date>.csv` with columns:
   `designation,model,prefill_tps,decode_tps,peak_ws_mb,notes`.
7. Paste a one-line verdict into this section when done.

**Verdict (2026-08-21, CI `1.5.5.922`, `lfm25-350m` Q4_K_M, t6, `standard-512`,
3 recorded runs):** App **runs the default CPU chat**, ~8% slower on
long generations (decode **86.6–87.0** vs Game **94.7** tok/s at n_gen ≥ 150;
peak **320 MiB** both). It is **not** a substitute for Game: its GPU budget and available memory are a
fraction of Game's ([uwp-constraints.md](uwp-constraints.md) §14c). Balanced /
quality / coding / DML / diffusion do not fit App. A Store package can only
use the **App** resource envelope (UWP games are no longer accepted); do not quote Game benches as App. CSV:
`bench/results/store-app-vs-game-2026-08-21.csv`.

Historical note: GPU budget **3801 MB** and published benchmarks are **Game**
numbers (`uwp-constraints.md` §5). The App-mode numbers from that spike live
in that CSV.

**Remeasure (2026-11-18, package 1.7.0.1667, `lfm25-350m`, UI process with
`api.flag`).** The 2026-08-21 verdict above stays. This run asks only whether,
more than 20 seconds after launch, default CPU chat on a Series S stays near
Game. Same body both arms: `bench/prompts/standard-512.txt`, `temperature` 0,
`max_tokens` 128, `seed` 42. `[resources]` was `app_memory_limit_mb` 1024 on
the App arm and 5120 on the Game arm. The first request went out 25 seconds
after that line was observed (host clock about 29 seconds after the console
stamp). One warmup was dropped. Both arms prefilled 277 tokens and stopped at
103 (end of generation), and the completion text matched, so the lengths
match. The llama session path logs prefill time and a decode checkpoint at 64
tokens. It does not log a full-generation decode rate, process peak, GPU
budget, or ramceil, so those columns are `missing`. `decode_tps` in the CSV is
that 64-token checkpoint, not the 2026-08-21 full-generation rate.

| Arm        | Prefill tok/s | 64-token decode tok/s |
| ---------- | ------------- | --------------------- |
| App run 2  | 266.68        | 27.55                 |
| App run 3  | 264.84        | 27.85                 |
| Game run 2 | 378.05        | 97.56                 |
| Game run 3 | 378.78        | 97.86                 |

Mean of the two recorded runs: App prefill is 70 % of Game (265.76 / 378.42).
The 64-token decode checkpoint is 28 % of Game (27.70 / 97.71). Working set at
context creation was 336 MB (App) and 337 MB (Game). That reading is current
working set, not a peak, and it does not separate the arms. Default CPU chat
after the launch window does not stay near Game speed. GPU budget was not
logged on this CPU path, so the App-only Store route above is unchanged.
CSV: `bench/results/store-app-vs-game-2026-11-18.csv`. Not in
`bench/benchmark-summary.json`.

---

## 7. Risks (short)

| Risk                                 | Mitigation                                                            |
| ------------------------------------ | --------------------------------------------------------------------- |
| Review rejects open image gen        | v1 text-only; SD stays Dev / later update                             |
| App mode too slow / OOM              | No Store package, or a reduced App-mode cut with App-labelled figures |
| LFM / Gemma / Llama licence friction | Curated catalogue; default LFM+Qwen+Smol                              |
| Dual identity confuses users         | Clear README: reduced vs Developer Mode packages                      |
| Research pace vs public freeze       | Reduced SKU thin; `main` stays Developer Mode                         |

---

## 8. Not planned for the first release

- Full ID@Xbox Live services
- Authenticated LAN API on the reduced SKU
- Desktop as primary (optional later if `Windows.Desktop` stays)
- Monetisation
- Claiming Microsoft affiliation or “first LLM on Xbox”

---

## 9. No Windows VM — CI is the only UWP builder

The build, signing, identity and listing text moved to
[store-edition.md](store-edition.md#build-and-sign-the-package).

**Smoke (2026-07-29, branch `research/h2-ram-ceiling`):** run
[30446583341](https://github.com/gianlucamazza/xllama/actions/runs/30446583341)
— `store` + unified + llamacpp all green; artifact `xllama-appx-store`
downloaded on Linux as `xllama_1.5.1.771_x64.msix` (~19 MB) + `xllama-test.cer`.

## 10. Next steps (no VM)

1. **Console smoke — PASS 2026-08-26.** Reduced SKU CI
   [32963270335](https://github.com/gianlucamazza/xllama/actions/runs/32963270335)
   (`xllama_1.5.5.959_x64.msix`), App type **Game**. The log accepted the
   pinned RSA catalogue key and downloaded `lfm25-350m`. Repeat:
   ```bash
   source ~/.config/xllama/xbox-env
   ./scripts/install-latest-build.sh main --store   # beside the Dev SKU; prints XLLAMA_APP_ID
   export XLLAMA_APP_ID=<printed identity name>
   ./scripts/deploy.sh stop-app
   ./scripts/validate-console.sh store              # chat + catalogue download + set_api reject
   ```
   That 2026-08-26 run predates the Store identity: the reduced SKU then
   replaced the Dev SKU. It now installs beside it. `--bench` is rejected.
2. NOTICE / attributions: already drafted at repo root; re-verify on the
   shipping build.

## 11. Age and generative-AI notes

Moved to [store-edition.md](store-edition.md#age-and-generative-ai-notes).
