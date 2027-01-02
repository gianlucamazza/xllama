# Store edition: rules, licences and packaging

The rules the Microsoft Store edition (`XLLAMA_STORE_SKU`, the "reduced SKU")
follows, the licence of each catalogue model, and how the Store package is built
and signed. What a user sees in each edition is in [editions.md](editions.md).
The earlier plan, its checklists and the App and Game measurements are in
[release-readiness.md](release-readiness.md). The D1–D4 numbers come from that
plan; code comments use them.

## Product rules (D1–D4)

### D1 — Game vs App designation

Benchmark and GPU-budget figures assume **Game** OS resources
(`uwp-constraints.md` §5 / App vs Game lever): **3801 MB** GPU budget, full
Game scheduling. In Developer Mode the designation is set in Dev Home (tile → View
details → App type) and can reset on reinstall.

A Store package cannot request Game status. Microsoft's Xbox apps FAQ states
that "UWP based games are no longer accepted in the Xbox Store"
(<https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/frequently-asked-questions>).
The only Store route for this UWP package is **App**. The `expandedResources`
restricted capability does not change that: Xbox certification rejects it
(`uwp-constraints.md` §5 (continued)).

| Designation                      | Implication                                                         |
| -------------------------------- | ------------------------------------------------------------------- |
| **Game** (current measured path) | Developer Mode perf claims; set in Dev Home, not as Store metadata  |
| **App** (shared resources)       | Likely starves large models / diffusion; **must measure before go** |

### D2 — Dual-track SKU

| SKU                              | Channel                                           | Surfaces                                                            |
| -------------------------------- | ------------------------------------------------- | ------------------------------------------------------------------- |
| **dev** (default today)          | Developer Mode sideload                           | LAN API, bench flags, USB path, full catalogue                      |
| **reduced** (`XLLAMA_STORE_SKU`) | Microsoft Store for Xbox, since 2026-12-03 (1.12) | No LAN, no bench/USB research paths; curated catalogue; disclaimers |

Compile-time flag: `XLLAMA_STORE_SKU`. Dev package identity
(`GianlucaMazza.xllama` / `CN=xllama-dev`) must **not** be broken for existing
Developer Mode installs. The Store SKU uses a distinct identity injected at
build time ([package identity](#store-package-identity-build-time-injection)); it does not replace a Developer Mode install.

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
and `lfm25-350m`. No model is a default: after the Before you start notice
the app opens **Choose a model**, with `lfm25-350m` (the catalogue's
`recommended` entry, LFM2.5-350M from Liquid AI) preselected, and downloads
from Hugging Face only the model the user picks. No model is in the MSIX
(`check-coherence.py`, `scripts/msix_sbom.py`). Recommended weight file:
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
`gemma3-270m` stays off because there is no in-app acceptance of the Gemma
Prohibited Use Policy. `gemma4-e2b` is Apache-2.0 and stays off on memory: its
Developer Mode peak is over 2 GB. `llama32-3b` stays off because there is no in-app
Llama 3.2 AUP acceptance, no “Built with Llama” attribution, and no licence
file in the catalogue entry or the MSIX. `qwen25-coder-0.5b` stays off
(Apache LICENSE/NOTICE not in the MSIX; no App peak). Developer Mode still
sees every catalogue entry.

**TODO(legal):** LFM Open License v1.0 §5 (commercial / revenue restriction)
for `lfm25-230m` and `lfm25-350m`, the Store allowlist. Confirm Partner
Center and Store listing copy before a public cut. Catalogue matrix: [below](#model-licence-matrix-catalogue).

### D4 — Generative AI bar (minimum)

1. Honest **age note** (open chat + image gen ≠ Everyone).
2. **First-run disclosure:** local AI; may be wrong or inappropriate; not
   affiliated with or endorsed by Microsoft.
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

## Model licence matrix (catalogue)

Authoritative download layout: `uwp/models/manifest.json`. Narrative redistribution
notes: `model-selection.md` (LFM / Qwen / Gemma). This table is the **catalogue
allowlist draft** — not legal advice; re-verify before shipping.
Each Hugging Face entry was compared with its model card on 2027-01-02; the
`models-v1` copies are recorded in [`LICENSES/SOURCES.md`](../LICENSES/SOURCES.md).

| Catalogue id                              | Family                 | Typical licence (upstream)                                                                                                                                                                                                                                               | Hosting today                                      | Reduced SKU draft                                          |
| ----------------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------- | ---------------------------------------------------------- |
| `lfm25-230m`                              | Liquid LFM2.5          | LFM Open License v1.0 (LICENSE next to weights; commercial use limited by entity revenue — see upstream §5)                                                                                                                                                              | HF LiquidAI + LICENSE (QAD Q4_0)                   | **Allow** floor tier if same                               |
| `lfm25-350m`                              | Liquid LFM2.5          | LFM Open License v1.0 (LICENSE next to weights; commercial use limited by entity revenue — see upstream §5)                                                                                                                                                              | HF LiquidAI + LICENSE (QAD Q4_0)                   | **Allow** default chat within the LFM §5 revenue threshold |
| `lfm25-1.2b-instruct`                     | Liquid LFM2.5          | LFM Open License                                                                                                                                                                                                                                                         | HF LiquidAI + LICENSE (QAD Q4_0)                   | **Allow** if same                                          |
| `lfm2-2.6b`                               | Liquid LFM2            | LFM Open License                                                                                                                                                                                                                                                         | HF LiquidAI + LICENSE                              | **Allow** if same                                          |
| `granite42-3b`                            | Granite 4.2            | Apache-2.0 (IBM's GGUF, `ibm-granite` org on HF)                                                                                                                                                                                                                         | HF ibm-granite                                     | Not in the Store catalogue                                 |
| `qwen35-0.8b`                             | Qwen                   | Apache-2.0 (unsloth GGUF)                                                                                                                                                                                                                                                | `models-v1` (licence + NOTICE copies on models-v1) | **Allow**                                                  |
| `qwen3-1.7b`                              | Qwen                   | Apache-2.0                                                                                                                                                                                                                                                               | HF unsloth                                         | **Allow**                                                  |
| `qwen25-coder-0.5b` / `qwen25-coder-1.5b` | Qwen2.5-Coder          | Apache-2.0                                                                                                                                                                                                                                                               | HF unsloth                                         | **Allow** (`1.5b` is the coding option)                    |
| `qwen25-coder-3b`                         | Qwen2.5-Coder          | [Qwen Research License (non-commercial)](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE)                                                                                                                                                        | not catalogued (receipts only)                     | **Exclude** — not downloadable                             |
| `smollm2-360m-cpu-int4`                   | SmolLM2                | Apache-2.0 (HuggingFaceTB lineage — confirm pin)                                                                                                                                                                                                                         | `models-v1` (licence + NOTICE copies on models-v1) | **Allow**                                                  |
| `smollm2-360m-dml-fp16-v2`                | SmolLM2                | same                                                                                                                                                                                                                                                                     | `models-v1` (licence + NOTICE copies on models-v1) | **Allow** (GPU text)                                       |
| `smollm2-1.7b-cpu-int4`                   | SmolLM2                | same                                                                                                                                                                                                                                                                     | `models-v1` (licence + NOTICE copies on models-v1) | **Allow** / size check                                     |
| `gemma3-270m`                             | Gemma                  | Gemma Terms of Use (not Apache)                                                                                                                                                                                                                                          | HF only (no models-v1 mirror)                      | **Review** before shipping; may exclude v1                 |
| `gemma4-e2b`                              | Gemma                  | Apache-2.0 (Google's model card links the [Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license))                                                                                                                                                      | HF only                                            | **Review** / likely advanced-only or exclude               |
| `llama32-3b`                              | Llama 3.2              | Meta Llama Community License                                                                                                                                                                                                                                             | HF only (do not mirror without review)             | **Review** / likely exclude v1                             |
| `sd-turbo-fp16`                           | Stable Diffusion Turbo | Stability AI Community License (2024-07-05): redistribution needs a copy of the licence, a "Notice" file and "Powered by Stability AI"; commercial use needs registration and ends above US$1M annual revenue. Registered with Stability AI under the Community License. | `models-v1` (licence + NOTICE copies on models-v1) | **Highest risk** — text-only v1 if review hostile          |
| `lfm3-1.7b`                               | Liquid LFM3            | LFM Open License v1.0 (LICENSE next to weights; same §5 revenue limit)                                                                                                                                                                                                   | HF LiquidAI + LICENSE (QAD Q4_0)                   | Not in the Store catalogue                                 |
| `lfm25-8b-a1b`                            | Liquid LFM2.5          | LFM Open License v1.0 (same §5 revenue limit). The unsloth repo has no LICENSE file; its card links [Liquid's](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/main/LICENSE), and the download does not include it                                                    | HF unsloth                                         | Not in the Store catalogue                                 |
| `granite40-h-tiny`                        | Granite 4.0            | Apache-2.0 (IBM's GGUF, `ibm-granite` org on HF)                                                                                                                                                                                                                         | HF ibm-granite                                     | Not in the Store catalogue                                 |
| `embed-bge-m3`                            | BGE                    | MIT (card of `BAAI/bge-m3` and of the GGUF)                                                                                                                                                                                                                              | HF gpustack                                        | Not in the Store catalogue                                 |
| `embed-nomic-v2-moe`                      | Nomic Embed            | Apache-2.0                                                                                                                                                                                                                                                               | HF ggml-org                                        | Not in the Store catalogue                                 |
| `embed-gemma2`                            | EmbeddingGemma 2       | Apache-2.0                                                                                                                                                                                                                                                               | HF ggml-org                                        | Not in the Store catalogue                                 |
| `whisper-base-cpu-fp32`                   | Whisper                | Apache-2.0                                                                                                                                                                                                                                                               | `models-v1` (licence + NOTICE copies on models-v1) | Not in the Store catalogue                                 |
| `whisper-small-dml-fp16`                  | Whisper                | Apache-2.0                                                                                                                                                                                                                                                               | `models-v1` (licence + NOTICE copies on models-v1) | Not in the Store catalogue                                 |
| `rerank-bge-v2-m3`                        | BGE                    | Apache-2.0                                                                                                                                                                                                                                                               | `models-v1` (licence + NOTICE copies on models-v1) | Not in the Store catalogue                                 |

**Rules of thumb for the public catalogue**

1. Prefer **Apache-2.0 + LFM-with-LICENSE-file** defaults.
2. Do **not** re-host Gemma/Llama on `models-v1` without explicit licence OK.
3. Ship **LFM 350M + SmolLM2 + Apache Qwen** as the safe core. `qwen25-coder-3b`
   is not in the catalogue (Qwen Research License, non-commercial; receipts only).
   Treat Gemma/Llama/SD as optional advanced or Dev-only until counsel/policy
   pass.
4. In-app download must remain **allowlisted** (manifest), fail-closed.

## Build and sign the package

Local packaging still needs Windows (see `windows-dev-vm.md`), but the
**supported reduced-SKU path does not**: use GitHub Actions `windows-2022`
from Linux.

### Build reduced SKU (from Linux)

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

### Install on Xbox Series S in Developer Mode (from Linux)

A Store-identity package does **not** replace the Developer Mode install
(distinct Identity Name / Publisher). `install-latest-build.sh --store` signs
the unsigned CI artifact with a throwaway certificate whose subject is the
injected Publisher (needs `osslsigncode`), trusts that certificate on the
console, deletes the key, and removes only an earlier install of the Store
family: the Developer Mode package and its LocalState stay. A fresh Store
install takes the **App** designation. Check it in Dev Home: tile → **View
details** → **App type**. The Store build does not write the `[resources]` log
line. Later `deploy.sh` and
`validate-console.sh` calls reach the Store package with `XLLAMA_APP_ID`,
which the script prints.

```bash
source ~/.config/xllama/xbox-env
./scripts/install-latest-build.sh --store          # this branch
./scripts/install-latest-build.sh main --store     # explicit branch
# --bench and --provision are rejected on --store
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

This table is the **Store listing** draft (App-mode only). Do not put LAN API,
image generation, Game-envelope memory (5 GB / 5120 MB), or Game decode
figures in the listing fields. Game-envelope numbers stay in
[the App and Game comparison](release-readiness.md#6-spike-procedure--app-vs-game-resources) and
`docs/benchmarks.md`. Do not claim "first LLM on Xbox". Supported on Series S
and Series X (measured on Series S).

| Field                  | Draft                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Product name           | xllama                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Short description      | Local language-model chat on Xbox Series S and Series X (measured on Series S). Models download on demand. Not affiliated with or endorsed by Microsoft.                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Description            | xllama runs language models locally on the console. Supported on Series S and Series X. The app goes online to download the models you choose from Hugging Face; the report link opens a public GitHub page. Generated text can be inaccurate, biased, or inappropriate. Independent project, not affiliated with or endorsed by Microsoft. No model comes with the app; the first launch lets you choose one from an allowlisted catalogue and downloads only that. Chat is gamepad-driven. Report inappropriate generated content from Settings. Research-grade hobby project. No account, no analytics, no in-app purchases. |
| Product features       | Local language models on the console. Gamepad chat UI. On-demand catalogue download. First-run generative-AI disclosure. Report inappropriate content from Settings. Not affiliated with or endorsed by Microsoft.                                                                                                                                                                                                                                                                                                                                                                                                              |
| Category / genre       | **App** (D1: UWP games are no longer accepted in the Xbox Store. App memory figures in [uwp-constraints.md](uwp-constraints.md) §14c. Default CPU chat runs on App; 1.2B+/DML/diffusion do not.)                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Age rating             | Expect **not Everyone**. Open generative text. See [below](#age-and-generative-ai-notes).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Hardware               | Supported on Series S and Series X (measured on Series S). Additional: free storage for the models the user chooses to download. Gamepad.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Search terms (≤7)      | local LLM; local AI; chatbot; generative AI; hobby; console AI                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Screenshots            | **5 captured** 2026-10-12 on 1.6.0.1202 as in the reduced SKU (`docs/screenshots/store/`, 1920×1080) via `scripts/capture-store-screenshots.sh`. Trailer: **none** for v1 (optional).                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Support                | GitHub Issues: https://github.com/gianlucamazza/xllama/issues                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Privacy                | https://gianlucamazza.github.io/xllama/privacy.html                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Notes for a public cut | Reduced SKU (`XLLAMA_STORE_SKU`): capability `internetClient` only. First-run disclaimer, then a model choice; only the model the user picks downloads from Hugging Face. Generative text is local; the report path is Settings → GitHub Issues. Use the **App** resource envelope only. No Xbox network services (no multiplayer). No login. First launch needs network for the default model download. Package identity is injected at build time from the `store` environment (secret names in this file); the CI MSIX is unsigned.                                                                                          |

## Age and generative-AI notes

These are product facts for an honest age note. They do **not** replace a
live questionnaire if one is ever required.

**Expected outcome:** not Everyone. Open-ended generative text is not a
children’s product (`privacy.md`). Typical digital
ratings land **Teen / PEGI 12–16** or higher once “users can generate
unrestricted content” is declared. The Store edition is text-only: image entries
are filtered out of its catalogue (D3).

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
| Live generative AI              | **Yes**                  | Local LLMs respond to user prompts                                                  |

### Content (app assets vs generated)

App **assets** (UI, screenshots, icons): no violence, sexual content, profanity,
substances, or gambling.

**Generated** output is open-ended: models can emit violence, sexual content,
strong language, or other disallowed _online_ UGC. Declare that honestly. The
Store edition ships a basic phrase filter, on by default (D4, item 7). It is a
word list, not a classifier, so do not describe it as preventing such output.
A user who confirms they are 18 or older can turn it off, and there is no
sign-in gate. Any assigned rating must already cover unrestricted generation.
