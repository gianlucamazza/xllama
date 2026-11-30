# Contributing to xllama

Thanks for helping. This is a research project targeting **Xbox Series S
consoles (Developer Mode)**. Supported on Series S and Series X. The project measures on Series S; the Series X runs come from an independent tester. Most constraints come from the UWP/AppContainer sandbox, so read
[`AGENTS.md`](AGENTS.md) (conventions + repo map) and
[`docs/uwp-constraints.md`](docs/uwp-constraints.md) first.

## Workflow

1. Branch off `main` (`feat/…`, `fix/…`, `docs/…`, `chore/…`) and open a PR —
   CI builds run on PRs (feature branches don't build on direct push).
2. Keep PRs focused; put orthogonal infra changes in their own PR.
3. Fill in the PR template's "How verified" section.

## Before you push

```bash
cmake --preset linux-test
cmake --build build/linux-test -j"$(nproc)"
ctest --test-dir build/linux-test --output-on-failure
# Formatting gates (C/C++, Markdown, shell) with the pinned tool versions;
# CI runs the same script with --check --all:
scripts/format.sh
# If you touched bench CSVs or summary policy:
python3 scripts/generate-benchmark-summary.py --check
# Cross-check code / catalogue / pins / docs (no console needed; CI enforces it):
python3 scripts/check-coherence.py
```

## Conventions

- **C++17**, RAII, `unique_ptr`; concise, no over-engineering. English for code,
  comments, and commits.
- **Formatting** is enforced for both C++ and Markdown, with the formatter
  version pinned in [`.github/tool-versions.conf`](.github/tool-versions.conf):
  `.clang-format` + `clang-format==22.1.5`, and
  `.prettierrc` + `prettier@3.9.6` over every tracked `*.md` and `*.markdown`
  (`.prettierignore` keeps `llama.cpp/` and `vendor/` out). `proseWrap` is
  `preserve`, so prettier normalises structure and leaves your prose line
  breaks alone. Regenerating `docs/benchmarks.md` is a two-step: run
  `generate-benchmark-summary.py`, then prettier.
- **Commits**: conventional prefixes (`feat`, `fix`, `docs`, `ci`, `chore`, …).

## Documentation

Project docs follow a **single source of truth** map — see
[`docs/README.md`](docs/README.md) (principles + ownership table).

| If you change…                         | Update…                                                |
| -------------------------------------- | ------------------------------------------------------ |
| Module boundaries / data flow          | `docs/architecture.md`                                 |
| Training contracts / lanes / Phase 11  | `docs/training-architecture.md` + `training/README.md` |
| User-facing UI steps                   | `docs/using-the-app.md`                                |
| LAN routes                             | `docs/api-endpoint.md`                                 |
| Benchmarks / CSV schema                | `bench/README.md` + regen summary if needed            |
| Release behaviour                      | `CHANGELOG.md` (and `ROADMAP.md` if a phase closes)    |
| Session ownership / runtime invariants | `docs/architecture.md` + `docs/api-endpoint.md`        |
| Package identity / install path        | `docs/install-release.md` + `AGENTS.md` (Versioning)   |
| Repo layout for agents                 | `AGENTS.md`                                            |

Do **not** hand-edit generated tables in `docs/benchmarks.md` (run
`generate-benchmark-summary.py`). Prefer linking to the SSOT over copying
numbers into a second file.

Adding or moving a document:

- Give the fact one owner: a new concern gets a row in the ownership table of
  `docs/README.md`, and other pages link it. A new file under `docs/` must be
  reachable from that index.
- A dated document (audit, plan, evidence bundle, release note) is a record of
  that date. Correct a current fact in its owning doc, not in the record.
- Link a section by its heading (`file.md#heading`). Renaming a heading means
  updating the links to it; `check-coherence.py` fails on one that is left.
- New evidence under `bench/results/` follows
  [bench/README.md → Results layout](bench/README.md#results-layout).

Public C++ headers under `include/xllama/` should state what they own in a short
file comment (English). Prefer pure helpers testable on Linux over UWP-only
logic when the behaviour is not WinRT-specific.

## Platform notes

- **UWP code compiles only on the Windows CI** (`build-uwp`) — you usually can't
  build `uwp/` locally on Linux. Say so in the PR if you couldn't.
- **Inference backends**: the shipping Xbox artifact is unified (ORT GenAI +
  llama.cpp); Linux uses llama.cpp. UWP ORT code remains under
  `#ifdef XLLAMA_USE_ORT`; keep both unified dispatch and Linux builds working.
- **Adding a model**: usually just a `uwp/models/manifest.json` entry — check the
  size/RAM/per-file limits in [`docs/uwp-constraints.md`](docs/uwp-constraints.md)
  (selection order in [`docs/model-selection.md`](docs/model-selection.md))
  and the design limits below.
- **Publishing ORT model assets**: every asset must pass the logit-parity gate
  before `gh release upload` — runbook in
  [`docs/model-selection.md`](docs/model-selection.md#publishing-ort-model-assets-models-v1--logit-parity-gate).

## Model catalogue design limits

The in-app model list (`uwp/models/manifest.json`) is a curated allowlist of
**model weights**, not a store, shop, or marketplace.

- **Weights only (data).** Catalogue entries are model weights. Never add
  third-party executables, apps, or plugins.
- **No commerce.** No payments, purchase links, or affiliate links.
- **Pinned allowlist.** Every downloadable entry is chosen by the maintainers and
  carries a `sha256` pin.
- **No public third-party index.** The project doesn't host a public model list
  that others can add to.
- **Personal override.** Entries you add in `LocalState\manifest.json` are
  merged into the list for your own use on a console you own. This is not a
  way to distribute models (Developer Mode build only; the Store build ignores
  it, and `/api/pull` never downloads override entries).

The full limits, and how to add your own entry, are in
[`docs/model-selection.md`](docs/model-selection.md).

## Reporting issues

Use the issue templates. Include the MSIX version (or git SHA) and, for console
bugs, the `xllama.log` from Device Portal → LocalState.

### Issue hygiene

- Every issue has one type label (`bug`, `enhancement`, `measurement`, `design`,
  `documentation`, `ci`, `tracking`), a milestone (a release, or `backlog`) and
  testable acceptance criteria.
- A new measurement or design idea without a planned console slot is a comment
  on its umbrella issue, not a new issue: hardware and GPU
  [#694](https://github.com/gianlucamazza/xllama/issues/694), MoE
  [#524](https://github.com/gianlucamazza/xllama/issues/524), catalogue
  [#523](https://github.com/gianlucamazza/xllama/issues/523), model types
  [#562](https://github.com/gianlucamazza/xllama/issues/562), multi-device
  [#687](https://github.com/gianlucamazza/xllama/issues/687). Open a new issue
  when the work has an owner, acceptance criteria and a target milestone.
- An issue closes only through a merged PR whose acceptance was checked, an
  exact duplicate, or a verified supersession. The closing comment states the
  evidence. A PR uses a closing keyword only when it meets the whole
  acceptance.
