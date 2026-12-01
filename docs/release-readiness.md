# Release readiness

> **Single source of truth for the dual-SKU policy, the catalogue licence matrix, and the App vs Game resource gate.**
> Product code and Developer Mode install docs stay on the
> research path. Numbers and platform constraints still live in
> `uwp-constraints.md` / `benchmarks.md`.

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

Supported on Series S and Series X. The project measures on Series S; Series X figures were measured by Joshua Henne (Eidon Labs Inc.), xllama contributor.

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

### D1 — Game vs App designation

Benchmark and GPU-budget figures assume **Game** OS resources
(`uwp-constraints.md` §5 / App vs Game lever): **3801 MB** GPU budget, full
Game scheduling. In Developer Mode the designation is set in Dev Home (tile → View
details → App type) and can reset on reinstall.

A Store package cannot request Game status. Microsoft's Xbox apps FAQ states
that "UWP based games are no longer accepted in the Xbox Store"
(<https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/frequently-asked-questions>).
The only Store route for this UWP package is **App**.

| Designation                      | Implication                                                         |
| -------------------------------- | ------------------------------------------------------------------- |
| **Game** (current measured path) | Developer Mode perf claims; set in Dev Home, not as Store metadata  |
| **App** (shared resources)       | Likely starves large models / diffusion; **must measure before go** |

**Gate (Phase 0 spike):** on a Series S, with the shipping default chat model
(`lfm25-350m`), run the same short decode bench under **App** and **Game**.
Record tok/s + peak working set. Procedure: §6 below. The headless bench
starts and ends within about ten seconds of launch, before the system caps an
App's CPU, so it cannot show the App slowdown: measure App in the UI process
(LAN API) more than 20 seconds after launch. On a Series X that gives about
40 % of the Game speed ([#457](https://github.com/gianlucamazza/xllama/issues/457),
[uwp-constraints.md §5](uwp-constraints.md)).

- If App mode is unusable for the intended product → do not ship a Store
  package; keep the public path on Developer Mode.
- If App mode is “good enough” for hobbyist default chat → document the delta
  and avoid advertising Game-only numbers as if they were App.

### D2 — Dual-track SKU

| SKU                              | Channel                                           | Surfaces                                                            |
| -------------------------------- | ------------------------------------------------- | ------------------------------------------------------------------- |
| **dev** (default today)          | Developer Mode sideload                           | LAN API, bench flags, USB path, full catalogue                      |
| **reduced** (`XLLAMA_STORE_SKU`) | Not published; CI artifact for console smoke only | No LAN, no bench/USB research paths; curated catalogue; disclaimers |

Compile-time flag: `XLLAMA_STORE_SKU`. Dev package identity
(`GianlucaMazza.xllama` / `CN=xllama-dev`) must **not** be broken for existing
Developer Mode installs. The Store SKU uses a distinct identity injected at
build time (§9); it does not replace a Developer Mode install.

### D3 — Reduced-SKU surface cuts

| Feature                                | Reduced SKU action                                            |
| -------------------------------------- | ------------------------------------------------------------- |
| LAN OpenAI endpoint                    | Remove (code + capability + Settings)                         |
| Headless `bench.flag` / operator flags | Remove or strip                                               |
| USB model path + `removableStorage`    | Remove                                                        |
| On-device training (Lane B)            | Allowed behind advanced UI if privacy-local; optional v1 cut  |
| In-app model download                  | Keep (`internetClient` + licence matrix)                      |
| Catalogue                              | Signed full catalogue, then `store: true` filter (App budget) |
| Stable Diffusion                       | Absent from the Store catalogue (image entries filtered out)  |
| Patched ORT/GenAI in-package           | Keep; pin lifecycle stays in `vendor-lifecycle-plan.md`       |

The Store SKU still loads the **signed** bundled catalogue (RSA `release-v1`,
no LocalState override). After verification it keeps only entries with
`store: true` that are not image models and do not request GPU offload
(`filter_store_catalogue` in `catalogue.h`). The allowlist is `lfm25-230m`
and `lfm25-350m`. The default is `lfm25-350m` (`kStoreDefaultChatModelId`):
LFM2.5-350M from Liquid AI, fetched from Hugging Face on first launch after
the Before you start notice. No GGUF is in the MSIX. Default weight file:
`LFM2.5-350M-QAD-Q4_0.gguf`, `approx_bytes` **219312832**
(`uwp/models/manifest.json` line of that field). Threshold:
`kStoreAppPeakBudgetMiB` = **512 MiB** — App envelope 1024 MB minus
`kSessionMemoryMarginMb` (192) minus ~320 MiB UI/process headroom, which is
the measured App peak of `lfm25-350m`
(`bench/results/store-app-vs-game-2026-08-21.csv`). `lfm25-230m` is a
Game-envelope desk estimate, not an App measurement; keep it as the floor
pending an App console smoke and drop it if that peak is above 512 MiB.
Models without an App peak at or below that number stay off the list
(230m excepted).
`gemma3-270m` and
`gemma4-e2b` stay off because there is no in-app acceptance of the Gemma
Prohibited Use Policy. `llama32-3b` stays off because there is no in-app
Llama 3.2 AUP acceptance, no “Built with Llama” attribution, and no licence
file in the catalogue entry or the MSIX. `qwen25-coder-0.5b` stays off
(Apache LICENSE/NOTICE not in the MSIX; no App peak). Developer Mode still
sees every catalogue entry.

**TODO(legal):** LFM Open License v1.0 §5 (commercial / revenue restriction)
for `lfm25-230m` and `lfm25-350m`, the Store allowlist. Confirm Partner
Center and Store listing copy before a public cut. Catalogue matrix: §4.

### D4 — Generative AI bar (minimum)

1. Honest **age note** (open chat + image gen ≠ Everyone).
2. **First-run disclosure:** local AI; may be wrong or inappropriate; not
   affiliated with Microsoft.
3. **Diffuse opt-in** + short NSFW risk note (or ship text-only first).
4. No false claims (e.g. "first LLM on Xbox").
5. **Privacy policy** URL (what stays on device; outbound = model downloads only
   unless opt-in telemetry is added later — default off).
6. **Support:** GitHub Issues and/or email.
7. **Basic content filter (policy 11.11.3):** on by default in the Store SKU.
   A packaged phrase list, not a classifier. The user can turn it off in
   Settings only after confirming they are 18 or older. The choice is
   `LocalState\mature-content.opt-in`. A blocked reply names Settings →
   Report inappropriate generated content. Developer Mode does not turn the
   filter on.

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

Authoritative download layout: `uwp/models/manifest.json`. Narrative redistribution
notes: `model-selection.md` (LFM / Qwen / Gemma). This table is the **catalogue
allowlist draft** — not legal advice; re-verify before shipping.

| Catalogue id                 | Family                 | Typical licence (upstream)                                                                                                                                                                                                                                               | Hosting today                                      | Reduced SKU draft                                          |
| ---------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------- | ---------------------------------------------------------- |
| `lfm25-230m`                 | Liquid LFM2.5          | LFM Open License v1.0 (LICENSE next to weights; commercial use limited by entity revenue — see upstream §5)                                                                                                                                                              | HF LiquidAI + LICENSE (QAD Q4_0)                   | **Allow** floor tier if same                               |
| `lfm25-350m`                 | Liquid LFM2.5          | LFM Open License v1.0 (LICENSE next to weights; commercial use limited by entity revenue — see upstream §5)                                                                                                                                                              | HF LiquidAI + LICENSE (QAD Q4_0)                   | **Allow** default chat within the LFM §5 revenue threshold |
| `lfm25-1.2b-instruct`        | Liquid LFM2.5          | LFM Open License                                                                                                                                                                                                                                                         | HF LiquidAI + LICENSE (QAD Q4_0)                   | **Allow** if same                                          |
| `lfm2-2.6b`                  | Liquid LFM2            | LFM Open License                                                                                                                                                                                                                                                         | HF LiquidAI + LICENSE                              | **Allow** if same                                          |
| `lfm25-1.2b-thinking`        | Liquid LFM2.5          | LFM Open License                                                                                                                                                                                                                                                         | HF LiquidAI + LICENSE                              | **Allow** (advanced)                                       |
| `granite42-3b`               | Granite 4.2            | Apache-2.0 (IBM's GGUF, `ibm-granite` org on HF)                                                                                                                                                                                                                         |
| `qwen35-0.8b`                | Qwen                   | Apache-2.0 (unsloth GGUF)                                                                                                                                                                                                                                                | `models-v1` (licence + NOTICE copies on models-v1) | **Allow**                                                  |
| `qwen3-1.7b`                 | Qwen                   | Apache-2.0                                                                                                                                                                                                                                                               | HF unsloth                                         | **Allow**                                                  |
| `qwen25-coder-0.5b` / `1.5b` | Qwen2.5-Coder          | Apache-2.0                                                                                                                                                                                                                                                               | HF unsloth                                         | **Allow** (`1.5b` is the coding option)                    |
| `qwen25-coder-3b`            | Qwen2.5-Coder          | [Qwen Research License (non-commercial)](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE)                                                                                                                                                        | not catalogued (receipts only)                     | **Exclude** — not downloadable                             |
| `smollm2-360m-cpu-int4`      | SmolLM2                | Apache-2.0 (HuggingFaceTB lineage — confirm pin)                                                                                                                                                                                                                         | `models-v1` (licence + NOTICE copies on models-v1) | **Allow**                                                  |
| `smollm2-360m-dml-fp16-v2`   | SmolLM2                | same                                                                                                                                                                                                                                                                     | `models-v1` (licence + NOTICE copies on models-v1) | **Allow** (GPU text)                                       |
| `smollm2-1.7b-cpu-int4`      | SmolLM2                | same                                                                                                                                                                                                                                                                     | `models-v1` (licence + NOTICE copies on models-v1) | **Allow** / size check                                     |
| `gemma3-270m`                | Gemma                  | Gemma Terms of Use (not Apache)                                                                                                                                                                                                                                          | HF only (no models-v1 mirror)                      | **Review** before shipping; may exclude v1                 |
| `gemma4-e2b`                 | Gemma                  | Gemma Terms                                                                                                                                                                                                                                                              | HF only                                            | **Review** / likely advanced-only or exclude               |
| `llama32-3b`                 | Llama 3.2              | Meta Llama Community License                                                                                                                                                                                                                                             | HF only (do not mirror without review)             | **Review** / likely exclude v1                             |
| `sd-turbo-fp16`              | Stable Diffusion Turbo | Stability AI Community License (2024-07-05): redistribution needs a copy of the licence, a "Notice" file and "Powered by Stability AI"; commercial use needs registration and ends above US$1M annual revenue. Registered with Stability AI under the Community License. | `models-v1` (licence + NOTICE copies on models-v1) | **Highest risk** — text-only v1 if review hostile          |

**Rules of thumb for the public catalogue**

1. Prefer **Apache-2.0 + LFM-with-LICENSE-file** defaults.
2. Do **not** re-host Gemma/Llama on `models-v1` without explicit licence OK.
3. Ship **LFM 350M + SmolLM2 + Apache Qwen** as the safe core. `qwen25-coder-3b`
   is not in the catalogue (Qwen Research License, non-commercial; receipts only).
   Treat Gemma/Llama/SD as optional advanced or Dev-only until counsel/policy
   pass.
4. In-app download must remain **allowlisted** (manifest), fail-closed.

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
- [x] “Not affiliated with Microsoft” (description + first-run disclaimer)
- [x] Hardware: supported on Series S and Series X; measured on Series S
      (§9 additional requirements)
- [x] Category / metadata decision from D1: **App only** (UWP games are no
      longer accepted in the Xbox Store). App runs default CPU chat only;
      the App and Game memory figures are in
      [uwp-constraints.md](uwp-constraints.md) §14c. See §6.
- [x] In-app report path (Settings → GitHub Issues catalogue-report form)

### Go/no-go

- [ ] **Go** only if: App-vs-Game acceptable, core catalogue licences OK,
      generative-AI bar accepted (or text-only fallback).
- [ ] **Stop / pivot** to “public Developer Mode only” if App mode is unusable
      for the intended product, or model/AI policy blocks a public cut.

---

## 6. Spike procedure — App vs Game resources

**Goal:** quantify whether a public **App** designation can run the default
hobbyist path.

**Prerequisites:** Series S in Developer Mode (the project has no Series X), current
shipping MSIX, default chat model already provisioned (`lfm25-350m`), Device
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

Local packaging still needs Windows (see `windows-dev-vm.md`), but the
**supported reduced-SKU path does not**: use GitHub Actions `windows-2022`
from Linux.

### Build reduced SKU (from Linux) — verified

```bash
# On any branch that contains the reduced-SKU code:
gh workflow run build-uwp.yml -f store_sku=true --ref "$(git branch --show-current)"
gh run watch   # wait for success

# Artifact name: xllama-appx-store
gh run list --workflow build-uwp --limit 5
gh run download <run-id> -n xllama-appx-store
```

PR/push builds keep **only** the usual `xllama-appx` + `xllama-appx-llamacpp`
lanes (no extra cost). The **`store` job** runs only when `workflow_dispatch`
sets `store_sku=true` (composite action `.github/actions/build-uwp-package`).

**Smoke (2026-07-29, branch `research/h2-ram-ceiling`):** run
[30446583341](https://github.com/gianlucamazza/xllama/actions/runs/30446583341)
— `store` + unified + llamacpp all green; artifact `xllama-appx-store`
downloaded on Linux as `xllama_1.5.1.771_x64.msix` (~19 MB) + `xllama-test.cer`.

### Install on Xbox Series S in Developer Mode (from Linux)

A Store-identity package does **not** replace the Developer Mode install
(distinct Identity Name / Publisher). Sideloading the unsigned CI artifact
needs a publisher cert that matches the injected identity (owner). The
historical same-identity Store SKU did replace Dev; that path is gone.

```bash
source ~/.config/xllama/xbox-env
./scripts/install-latest-build.sh --store          # this branch
./scripts/install-latest-build.sh main --store     # explicit branch
# --bench is rejected on --store (headless flags compiled out)
```

### Optional local Windows (not required)

```powershell
.\scripts\build-uwp.ps1 -Configuration Release -Platform x64 `
  -Backend unified -PatchedGenAI -PatchedOrt -StoreSku
```

MSBuild: `/p:XllamaStoreSku=true` → `XLLAMA_STORE_SKU=1` + `AppxManifest.store.xml`.

### Store package identity (build-time injection)

The committed `uwp/AppxManifest.store.xml` does not contain a publisher
identity. Name, Publisher and PublisherDisplayName are placeholders
(`__XLLAMA_STORE_IDENTITY_NAME__`, `__XLLAMA_STORE_PUBLISHER__`,
`__XLLAMA_STORE_PUBLISHER_DISPLAY_NAME__`). `scripts/inject-store-identity.py`
replaces them from the process environment. Values travel via env (or a file
the script reads as env), never on argv of a visible command, and are not
logged. `python3 scripts/inject-store-identity.py --check` fails CI if a real
Publisher CN or Identity Name is committed.

DisplayName / tile title is **xllama** (no extra words). Store
`TargetDeviceFamily` is **Windows.Xbox** only; the Developer Mode manifest
still lists Windows.Desktop. A PC Store listing is a separate product
decision.

Create a GitHub Actions Environment named `store` and add these secrets.
Values come from Partner Center → the product → **Product identity**. Do not
put the values in the repo, in logs, or in a pull request.

| Secret name                           | Source (Partner Center → Product identity) |
| ------------------------------------- | ------------------------------------------ |
| `XLLAMA_STORE_IDENTITY_NAME`          | Package / Identity name                    |
| `XLLAMA_STORE_PUBLISHER`              | Publisher (`CN=…`)                         |
| `XLLAMA_STORE_PUBLISHER_DISPLAY_NAME` | Publisher display name                     |

The `store` job in `.github/workflows/build-uwp.yml` selects that environment
and maps the secrets into those variable names on the inject/build step only
(not the whole job). If any is missing, the lane fails closed and does **not**
produce a package with the Developer Mode test identity. A local `-StoreSku`
build uses the same variables and writes an injected copy (`--output`); it
does not rewrite `uwp/AppxManifest.store.xml`. There is no `--store` local
build flag.

A `store-compile` job on pull requests and pushes compiles the Store SKU
against the committed placeholder manifest. It does not use the `store`
environment, identity secrets, injection, or produce an MSIX.

Store packages keep the Identity Version revision (fourth part) at **0**.
Developer Mode CI still stamps `AppxManifest.xml` with the workflow run
number. The store_sku CI artifact is **unsigned**: the test cert subject
cannot sign a different Publisher. Partner Center signs a Store submission.

Local sideload smoke of that unsigned MSIX (not a Store submission): create a
temporary self-signed certificate whose Subject matches the injected
Publisher, sign the MSIX with it, sideload, then delete the cert. Do not
commit the cert or put Publisher values in this file.

What changes under the reduced SKU:

| Surface                             | Dev SKU           | Reduced SKU                         |
| ----------------------------------- | ----------------- | ----------------------------------- |
| LAN API + Settings                  | yes               | compiled out                        |
| Settings Personalize + LAN samples  | yes               | omitted (inert in the Store SKU)    |
| Headless flags (`bench.flag`, …)    | yes               | compiled out                        |
| USB model path + `removableStorage` | yes               | compiled out                        |
| First-run AI disclaimer             | yes (both)        | yes                                 |
| Publisher CN                        | `xllama-dev` test | injected at build time; unsigned CI |
| Identity Version revision           | CI run number     | **0** (Store requirement)           |
| CI artifact                         | `xllama-appx`     | `xllama-appx-store` (dispatch only) |

### Privacy policy

Source of record: [`privacy.md`](./privacy.md). Public URL (GitHub Pages from
`docs/` on `main`; Jekyll renders this file):

<https://gianlucamazza.github.io/xllama/privacy.html>

### Public description draft (EN)

Limits below are measured Game-envelope Series S figures in `bench/results`, for Developer Mode. An App-mode Store listing must use separately labelled App-mode figures — do not quote Game-mode tok/s as App. Do not claim "first LLM on Xbox". Supported on Series S and Series X. The project measures on Series S; Series X figures were measured by Joshua Henne (Eidon Labs Inc.), xllama contributor.

| Field                  | Draft                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Product name           | xllama                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Short description      | Local generative AI on Xbox Series S and Series X (measured on Series S): chat and optional image generation run on the console. Not affiliated with Microsoft. Models download on demand.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Description            | xllama runs language models and optional image generation locally on the console. Supported on Series S and Series X. The project measures on Series S; Series X figures were measured by Joshua Henne (Eidon Labs Inc.), xllama contributor. The app only goes online to download a model you don't have yet. Generated text and images can be inaccurate, biased, or inappropriate. This project is **not affiliated with Microsoft**. First launch downloads the default chat model from an allowlisted catalogue. Keep free storage: a few hundred MB for the default (LFM2.5-350M); several GB for larger models or image generation. Chat is gamepad-driven. Report inappropriate generated content from Settings. Performance figures below are the **Game** resource envelope on Series S in Developer Mode (do not use them for an App-mode Store listing): default chat about **101.6 tokens/s median** decode (101.5–101.8 across three runs) and about **311 MiB** peak working set (LFM2.5-350M QAD Q4_0, CPU; capture 2026-09-30). Larger models are slower and heavier. Research-grade hobby project. No account, no analytics, no in-app purchases. |
| Product features       | Local language models on the console. Gamepad chat UI. On-demand catalogue download. Optional local image generation. First-run generative-AI disclosure. Report inappropriate content from Settings. Not affiliated with Microsoft.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Category / genre       | **App** (D1: UWP games are no longer accepted in the Xbox Store. App memory figures in [uwp-constraints.md](uwp-constraints.md) §14c. Default CPU chat runs on App; 1.2B+/DML/diffusion do not.)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Age rating             | Expect **not Everyone**. Open generative text + optional images. Text-only v1 is the fallback if image gen fails review. See §11.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Hardware               | Supported on Series S and Series X (measured on Series S). Additional: free storage for model downloads (hundreds of MB default; several GB for larger catalogue / image gen). Gamepad.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Search terms (≤7)      | local LLM; local AI; chatbot; generative AI; image generation; hobby; console AI                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Screenshots            | **5 captured** 2026-10-12 on 1.6.0.1202 with the LAN API off, as in the reduced SKU (`docs/screenshots/store/`, 1920×1080) via `scripts/capture-store-screenshots.sh`. Trailer: **none** for v1 (optional).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Support                | GitHub Issues: https://github.com/gianlucamazza/xllama/issues                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Privacy                | https://gianlucamazza.github.io/xllama/privacy.html                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Notes for a public cut | Reduced SKU (`XLLAMA_STORE_SKU`): no LAN, no USB, no headless flags; capability `internetClient` only. First-run disclaimer. Most models download from Hugging Face; a few converted builds from `models-v1`. Generative AI is local; the report path is Settings → GitHub Issues. Use the **App** resource envelope only; label App-mode figures separately from Game-mode / Developer Mode figures. No Xbox network / ID@Xbox (no multiplayer). No login. First launch needs network for the default model download. Package identity is injected at build time from the `store` environment (secret names in this file); the CI MSIX is unsigned.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |

## 10. Next steps (no VM)

1. **Console smoke — PASS 2026-08-26.** Reduced SKU CI
   [32963270335](https://github.com/gianlucamazza/xllama/actions/runs/32963270335)
   (`xllama_1.5.5.959_x64.msix`), App type **Game**. The log accepted the
   pinned RSA catalogue key and downloaded `lfm25-350m`. Repeat:
   ```bash
   source ~/.config/xllama/xbox-env
   ./scripts/install-latest-build.sh main --store   # uninstalls Dev SKU; wipes LocalState
   # Confirm Dev Home App type is still Game (reinstall can reset it).
   ./scripts/deploy.sh stop-app
   ./scripts/validate-console.sh store              # chat + catalogue download + set_api reject
   ./scripts/install-latest-build.sh main --provision  # restore Dev SKU
   ```
   Same identity as Dev: do not leave the reduced SKU installed. `--bench` is rejected.
2. NOTICE / attributions: already drafted at repo root; re-verify on the
   shipping build.

## 11. Age and generative-AI notes

These are product facts for an honest age note. They do **not** replace a
live questionnaire if one is ever required.

**Expected outcome:** not Everyone. Open-ended generative text, and optional
image generation, are not a children’s product (`privacy.md`). Typical digital
ratings land **Teen / PEGI 12–16** or higher once “users can generate
unrestricted content” is declared. If image gen is rejected, cut SD-Turbo
from v1 (D3 fallback) and treat the package as text-only.

### Interactive elements

| Topic                           | Answer                   | Why                                                                                 |
| ------------------------------- | ------------------------ | ----------------------------------------------------------------------------------- |
| Users interact with the product | Yes                      | Gamepad chat / Settings / catalogue                                                 |
| Users interact with each other  | **No**                   | Local only; no Xbox network, no accounts                                            |
| Users share location            | No                       | No location API                                                                     |
| Digital goods / IAP             | No                       | No purchases                                                                        |
| Personal info collected         | No (beyond device-local) | No account; see privacy URL                                                         |
| Unrestricted internet           | **Partial**              | `internetClient` for catalogue downloads only; no general web browser               |
| User-generated content online   | **No**                   | Generated output stays on the device; other users cannot view it in an online state |
| Live generative AI              | **Yes**                  | Local LLMs + optional image models respond to user prompts                          |

### Content (app assets vs generated)

App **assets** (UI, screenshots, icons): no violence, sexual content, profanity,
substances, or gambling.

**Generated** output is unconstrained: models can emit violence, sexual content,
strong language, or other disallowed _online_ UGC. Declare that honestly. Do
not claim a content filter we do not ship.

| Public v1 shape                              | Extra note                                                                                                      |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Text + optional images (current reduced SKU) | Highest image-gen / report-path risk. Keep the report path. Be ready to disable image gen if review rejects it. |
| Text-only fallback                           | Same generative-text answers; image-related questions **No**. D3 already allows this.                           |

We have neither an opt-in filter nor a sign-in gate, which is another reason
any assigned rating must already cover unrestricted generation.
