# AGENTS.md

Agent guide for xllama. Human overview is [README.md](README.md). Facts have
one home — [docs/README.md](docs/README.md) — so link those documents instead
of copying tables, tok/s figures, or constraint numbers into a second place.

## Project overview

xllama runs local chat, SD-Turbo diffusion, and on-device training on
Xbox Series S and Series X (Developer Mode; measured on Series S) and a Linux host CLI.
The shared core is C++17 under
`include/xllama/` (WinRT-free, host-testable) and `src/bridge/`. Two front
ends call it: `xllama-cli` on Linux, and the C++/WinRT UWP app in `uwp/`.

The unified UWP build dispatches GGUF to llama.cpp and ONNX models to
ONNX Runtime GenAI. Linux defaults to llama.cpp. The optional
[`linux-ort` preset](CMakePresets.json) enables the CPU GenAI backend
with `XLLAMA_ENABLE_ORT`. Shared ORT code uses `XLLAMA_USE_ORT` and the
RAII handles in `include/xllama/ort_raii.h`.

`llama.cpp/` is a git submodule. Do not commit edits inside it. AppContainer
fixes and backports of upstream fixes belong in `patches/` and are applied by
`scripts/apply-llama-patches.sh`, for the Linux build as well as UWP.

## Where to start

- **App or API behaviour.** Check [runtime dispatch](docs/architecture.md#inference-backends-and-runtime-dispatch)
  and the [LAN API](docs/api-endpoint.md) before changing a shared session.
- **Model support.** Follow the [validation ladder](docs/architecture.md#model-validation-ladder-best-practice).
  For streamed experts, start with the [checkpoint decision](docs/research/moe-streaming-candidates.md#how-to-check-a-model).
- **Release work.** Check [versioning](#versioning) and the release PR for frozen paths.
  Use the [PR checklist](#pull-request-guidelines) for verification and required jobs.

## Setup

Linux host toolchain (Ubuntu packages match CI):

```bash
git submodule update --init --recursive
./scripts/apply-llama-patches.sh   # CMake configure refuses an unpatched pin
sudo apt-get install -y cmake build-essential libcurl4-openssl-dev
```

CMake 3.22 or newer. Presets live in `CMakePresets.json`. Linux CI checks the
floor with CMake 3.22.0: it lists every preset, configures `linux-test`
(doctest through FetchContent), and configures and builds `linux-debug`.

Formatter pins, same versions CI installs. Their home is
[`.github/tool-versions.conf`](.github/tool-versions.conf) (Python in
`.python-version`); `check-coherence.py` fails if this file disagrees:

```bash
pip3 install --user 'clang-format==22.1.5'
npm install -g 'prettier@3.9.6'
# shellcheck v0.11.0 — apt on Ubuntu 22.04 is older and misses findings
```

UWP packaging needs a Windows host with the UWP workload (SDK 22621). See
[docs/windows-dev-vm.md](docs/windows-dev-vm.md).

Optional, for the Windows branches of `src/bridge/` (D3D12 probes, platform
code): a local xwin splat of the MSVC CRT + Windows SDK lets
`scripts/check-win-syntax.sh` run a `clang-cl /Zs` syntax check before the
`build-uwp` round trip. The one-time `xwin splat` command is in the script
header; accepting the Microsoft licence is the developer's call, and nothing
from the splat is committed. It also needs the `llama.cpp` submodule checkout
(`LLAMA_CPP_DIR` points a worktree at another checkout of the same pin). It is not a build: no `uwp/`, MSVC
stays the reference. It also covers the harnesses under `tests/windows/`. `scripts/check-win-link.sh` then links,
with `clang-cl` and `lld-link`, the harnesses that need only the bridge sources, so an unresolved symbol shows up
locally; the harnesses that link ggml or llama.cpp, and every run on WARP, stay CI's (`d3d12-warp.yml`). CI runs both on pull requests
that touch those sources (`win-syntax.yml`, not a required check). `cmake -DXLLAMA_TARGET=uwp`
is a deliberate fatal error that points at `scripts/build-uwp.ps1`; CI checks
that message.

Console deploy reads `XBOX_IP`, `XBOX_USER`, and `XBOX_PASS` from
`~/.config/xllama/xbox-env`. That file stays outside the repo.

## Development workflow

Day-to-day work is the Linux test preset. It is Debug, tests on, probes on.

The xllama library and CLI build with `-Wall -Wextra`. The `linux-test` preset,
which required Linux CI uses, also sets `XLLAMA_WARNINGS_AS_ERRORS=ON`.
Upstream llama.cpp and ggml headers are system includes and do not count.

The ORT GenAI backend also builds on Linux (CPU), as the unified package does:

```bash
python3 scripts/fetch-ort-genai.py build/ort-genai --model build/ort-model
cmake --preset linux-ort
cmake --build build/linux-ort -j"$(nproc)"
XLLAMA_TEST_ORT_MODEL="$PWD/build/ort-model" ctest --preset linux-ort
```

A new `src/bridge/*.cpp` goes into both `CMakeLists.txt` and
`uwp/xllama.vcxproj`. The `check-bridge-sources` CTest fails when one misses it;
Linux-only exclusions are listed in `scripts/check-bridge-sources.py`.

```bash
cmake --preset linux-test
cmake --build build/linux-test -j"$(nproc)"
./build/linux-test/bin/xllama-cli --help
```

Release binary (what README smoke uses):

```bash
cmake --preset linux-release
cmake --build build/linux-release -j"$(nproc)"
./build/linux-release/bin/xllama-cli --help
```

Other presets: `linux-debug` (no tests), `linux-asan` (Debug + ASan + tests).
`XLLAMA_ENABLE_UBSAN` is a separate cache option; the asan preset does not
turn it on. `XLLAMA_NATIVE_OPT=ON` tunes ggml for the build machine;
default is portable AVX2.

A second checkout for a branch is a git worktree. `git worktree add` alone
leaves `llama.cpp/` empty there, so use the script, which also patches the
submodule, configures `linux-test` and wires in ccache when it is installed:

```bash
scripts/new-worktree.sh fix/my-change      # ~/.cache/xllama-wt/fix-my-change
scripts/prune-worktrees.sh                 # which worktrees are already in main
scripts/prune-worktrees.sh --apply         # remove those, and their branches
```

`prune-worktrees.sh` keeps anything locked, dirty, unmerged or with an open
pull request. Check the worktree's distance from `origin/main` before reading
code in it: a stale one looks like current code.

Where to put a change:

- Behaviour both the CLI and the UWP app need: a WinRT-free header in
  `include/xllama/` plus the `.cpp` in `src/bridge/`, then a
  `tests/test_*.cpp` registered in `tests/CMakeLists.txt`.
- UWP-only UI, LAN server, or headless flags: `uwp/`. You cannot compile
  that tree with the Linux preset. Say so in the PR.
- A new catalogue model is a `uwp/models/manifest.json` entry after the
  ladder in [docs/architecture.md](docs/architecture.md) (host smoke, then
  console bench, then manifest). `n_ctx` and `role` are session knobs, not a
  second backend. No Settings magic for system prompts.
- Training job JSON goes in `training/jobs/` and must pass
  `xllama-cli --validate-train-job`.

## Testing

Host suite is one doctest binary, `xllama-tests` (doctest v2.4.11, fetched by
CMake). Which file covers what is the Unit test map in
[docs/architecture.md](docs/architecture.md); register a new `test_*.cpp`
there too. No doc keeps a case count: CI prints the case and assertion totals
and does not pin them.

```bash
ctest --test-dir build/linux-test --output-on-failure
```

One doctest case (wildcard, from the build directory's test binary):

```bash
./build/linux-test/tests/xllama-tests --test-case='*prompt_budget*'
```

SDK usage examples: a block fenced ` ```cpp example ` under `docs/sdk/`
compiles and links against `xllama` in the linux-test build
(`scripts/sdk-doc-examples.py`), and an error names the Markdown line. Write
it complete, as a reader would copy it: a whole program with `int main`, or
statements that declare every variable they use. Plain ` ```cpp ` blocks
are reference listings, which `check-coherence.py` compares with the headers.

ASan + UBSan (xllama, llama-common, llama and ggml CPU): the commands are
[`.github/workflows/sanitizers.yml`](.github/workflows/sanitizers.yml). Its fixture has F32 weights only, so quantized ggml kernels are not exercised.

Python checks that CI runs outside ctest:

```bash
python3 scripts/check-coherence.py
python3 scripts/generate-benchmark-summary.py --check
python3 scripts/build-research-package.py --check
python3 scripts/check-release-metadata.py
# After the linux-test build, reuse the smoke's verified GGUF for the
# model-backed Session and run_inference failure/recovery cases, as in
# required Linux CI.
python3 scripts/run-cpu-smoke.py --build-dir build/linux-test --model build/cpu-smoke/model.gguf
XLLAMA_TEST_DECODE_FAULT_MODEL="$PWD/build/cpu-smoke/model.gguf" \
  ctest --test-dir build/linux-test --output-on-failure --no-tests=error
python3 scripts/run-python-tests.py --stdlib
```

The Python test modules are listed once, in `tests/python-tests.txt`: one
module per line, sorted, followed by the groups it runs in. A group is one CI
step, and CI runs the same command (`scripts/run-python-tests.py <group>`).
`--groups` prints the group names and `--list <group>` its modules. A new
module is one new line in that file; no workflow and no other list changes.

`tests/test_doc_layout.py` (the heading-anchor and `bench/results/` layout
checks) runs inside ctest, as `check-doc-layout`.

`check-coherence.py` fails on a `tests/test_*.py` that is in no group and not
in ctest, on a group no workflow runs, and on a workflow that names test
modules itself.

Three groups need packages CI installs for them (pinned in
`.github/tool-versions.conf`; the `@requires` lines of the list name them), so
`--stdlib` leaves them out:

```bash
python3 scripts/run-python-tests.py numeric        # numpy, pyyaml (gguf-py)
python3 scripts/run-python-tests.py onnx-tools     # numpy, onnx
python3 scripts/run-python-tests.py readme-charts  # matplotlib, numpy
```

`tests/test_diffusion_export.py` runs its export checks only when
`diffusion/requirements.txt` is installed; CI runs the contract part.

After the CLI exists, CI validates every `training/jobs/*.json`:

```bash
./build/linux-test/bin/xllama-cli --validate-train-job training/jobs/<job>.json
```

New tests: `TEST_CASE` in `tests/test_<header>.cpp`, include the header under
test, link nothing beyond `xllama` (already on the target). Register the file
in `tests/CMakeLists.txt`. Prefer a pure helper on Linux over a WinRT-only
branch when the behaviour is not sandbox-specific.

Console and LAN gates need a deployed package and `xbox-env`. They are not
part of the Linux CI job. Procedure:
[docs/console-validation-runbook.md](docs/console-validation-runbook.md).

```bash
source ~/.config/xllama/xbox-env
# gates: routing|settings|gguf|longchat|longchat-repeat <out>|kvsnap|coderpaste|thinkcut|thinkdone|genroom|taesd|dictation|micdictation|store|cleanup|all
# (all excludes store, a separate SKU, the longchat-repeat campaign, dictation, which needs a recorded clip, and micdictation, which needs a microphone; cleanup removes the gates' temporary chats)
./scripts/validate-console.sh <gate|all>
# modes: serve|rate|serve-stale|rate-stale|lora-rt|device-train|inapp-train|inapp-train-cancel|all
./scripts/validate-console-training.sh <mode>
./scripts/validate-api.sh <spike|discovery|chat|stream|admission|disconnect|budget|tools|framing|embed|transcribe|pull|delete|prefs|train|token|settings-token|compat|all>
```

## Code style

- English for code, comments, filenames, docs, and commit messages.
- C++17. RAII and `std::unique_ptr`. Concise; no speculative abstraction.
- Public types live in namespace `xllama`.
- Match the SPDX header on the neighbouring file
  (`// Copyright (c) 2024 Gianluca Mazza` / `SPDX-License-Identifier: MIT`).
- `.clang-format`: LLVM, 4-space indent, column 100, pointers and references
  on the left, attached braces, sorted includes. Format with
  **clang-format 22.1.5** only — a newer clang-format will fail CI.
- Markdown: **prettier 3.9.6**, `.prettierrc` (`proseWrap: preserve`). It
  formats every tracked `*.md` / `*.markdown` except paths in
  `.prettierignore` (`llama.cpp/`, `vendor/`, `paper/generated/`, build
  trees).
- Shell: `shellcheck scripts/*.sh` at v0.11.0.

`scripts/format.sh` applies all three with the pinned versions and refuses a
clang-format or ShellCheck of another version, so a newer one on `PATH` cannot
reformat the tree. CI runs the same script.

```bash
scripts/format.sh            # format what you changed against origin/main
scripts/format.sh --check    # check it, change nothing
scripts/format.sh --check --all   # what CI runs
```

Regenerating `docs/benchmarks.md` is two steps: run
`python3 scripts/generate-benchmark-summary.py`, then prettier. Do not
hand-edit that file or `docs/benchmarks-charts.html`.

## Repository map

```
include/xllama/     WinRT-free headers. One concern per header.
  diffusion/        CLIP tokenizer, Euler scheduler, PNG writer (host-testable)
src/bridge/         Shared .cpp for Linux and UWP (inference, session, training, probes)
src/main.cpp        Linux CLI entry point (argument parsing in src/bridge/cli.cpp)
uwp/                C++/WinRT app, LAN API, headless flags, AppxManifest, vcxproj
  models/manifest.json   Catalogue data
  packages.config        NuGet pins
training/           Job JSON, host PEFT, datasets
tests/              doctest (test_*.cpp) and unittest modules (python-tests.txt lists them)
scripts/            Deploy, bench, validate, crossbuild, coherence
docs/               SSOT map is docs/README.md
shaders/            HLSL and generated DXIL for the GPU probes and the d3d12 backend (targets.json; scripts/compile-shaders.py)
bench/              Raw results and comparison policy
demo/               Video capture scripts and Lantern Gate PC demo (lantern-gate/)
patches/            llama.cpp and vendor patches applied at UWP build time
diffusion/          SD-Turbo → ONNX host toolchain (not inside the MSIX)
paper/              Citable research package
llama.cpp/          Submodule. Do not edit in place.
vendor/             Patched ORT / GenAI DLL hashes; md4c source (vendor/*/SHA256SUMS)
LICENSES/           Upstream licence texts (models-v1 + MSIX runtime notices; SOURCES.md)
cmake/              CMake helpers
```

Load-bearing headers agents usually touch:

| Header                               | Role                                                                                         |
| ------------------------------------ | -------------------------------------------------------------------------------------------- |
| `session.h` / `session_hub.h`        | `Session` API; the one process-wide resident session                                         |
| `session_spec.h`                     | Catalogue → `SessionParams`; hub reuse rule (ADR 0007)                                       |
| `prefix_snapshot.h`                  | Hybrid-cache prefix plan: keep, rewind, restore or clear                                     |
| `context_shift.h`                    | #169 context-shift admission predicate                                                       |
| `platform.h` / `path_utils.h`        | Threads, logging, LocalState and model path resolution                                       |
| `compute_admission.h`                | Process-wide RAII permit for resource-heavy GUI and API jobs                                 |
| `session_preload.h`                  | Session pre-load: skip log and retry when the permit frees                                   |
| `api_connection.h`                   | Bounded LAN slots and HTTP 200/503 mapping for a compute admit                               |
| `api_port.h`                         | LAN API default port and bind range; scripts read it too                                     |
| `lan_address_display.h`              | Console LAN URL: own line until the Address button; hide on Tick or blur                     |
| `api_auth.h`                         | Optional LAN API token: `api-token.txt`, open discovery routes, Bearer check, 401            |
| `api_route.h`                        | LAN API route table: method and path to handler                                              |
| `api_discovery.h`                    | `/health` capabilities, `/v1/models` and `/api/catalog` fields                               |
| `api_ollama.h`                       | Native Ollama `/api/chat` and `/api/generate` checked and translated into the chat request   |
| `api_delete.h`                       | DELETE /api/delete (trained); list and remove LocalState `models\` downloads                 |
| `session_residency.h`                | Who holds the resident session; what an Ollama `keep_alive` may do (the app keeps its model) |
| `sse.h`                              | SSE and chunked framing; one terminal write per stream (error, `[DONE]`)                     |
| `debug_dashboard.h`                  | Optional debug dashboard snapshot (real readings)                                            |
| `inference_params.h` / `inference.h` | Params, result, `run_inference`                                                              |
| `inference_progress.h`               | Prefill/decode progress logs and stall watchdog                                              |
| `abort_reason.h`                     | Why a run was aborted and its log text; abort or failure                                     |
| `routing_policy.h`                   | ORT CPU-vs-DML routing and prompt budget                                                     |
| `model_file_plan.h`                  | Per-file catalogue fetch plan; `files[].role`; GPU marker heal                               |
| `prompt_budget.h`                    | `fit_prompt` and `fit_tool_transcript`                                                       |
| `memory_admission.h`                 | Pre-load GGUF memory admission (weights + KV + compute)                                      |
| `tool_budget.h`                      | Tool-proposal `prompt too long` text, `code`, and `param`                                    |
| `sampling.h`                         | Sampler defaults shared by CLI, bench, GUI, API                                              |
| `model_sampling.h`                   | Per-model catalogue sampling; global < model < user < request                                |
| `chat_prompt.h`                      | `ChatFormat` and stop sequences                                                              |
| `thinking_split.h`                   | `<think>` reasoning vs content, batch and streamed                                           |
| `reasoning_control.h`                | `decide_reasoning`: per-request reasoning on or off where the template allows it             |
| `reasoning_budget.h`                 | #680 reasoning budget: room inside `max_tokens`, injected close, decode-loop meter           |
| `embedding.h`                        | Embedding params and pooling trim                                                            |
| `api_pull_policy.h`                  | Trusted catalogue pulls and API pull admission                                               |
| `withdrawn_models.h`                 | Catalogue ids that must not be downloadable                                                  |
| `model_write.h`                      | Shared writer ownership before model mutation                                                |
| `api_policy.h`                       | Classifies a tool proposal (no executor); `response_format`, numeric and `num_ctx` checks    |
| `api_host.h`                         | LAN API Host check against DNS rebinding: addresses, local names, `api-hosts.txt`            |
| `response_format.h`                  | JSON response formats (#1169): schema to llama.cpp grammar, reasoning off, ONNX refusal      |
| `training.h` / `device_train.h`      | Job validation and Lane B device train                                                       |
| `personalize.h`                      | In-app personalize helpers                                                                   |
| `trained_model.h`                    | Trained models apart from downloads: `trained\<id>`, provenance, origin                      |
| `app_settings.h`                     | settings.json model: parse, format, ranges the dialog uses                                   |
| `json_utils.h`                       | JSON escape / parse (header-only)                                                            |
| `local_knob.h`                       | LocalState knob/input files: read, write, strict int parse; probe receipt + `.done` marker   |
| `receipt_format.h`                   | Receipt bodies of the WinRT-only probes (bench-kv, mic, diffuse, asr)                        |
| `content_filter.h`                   | Basic Store SKU output filter (phrase list) and mature-content opt-in knob                   |
| `diffusion/request.h`                | Image request contract: steps and seed on every surface                                      |
| `stability_attribution.h`            | Image-dialog Stability §IV.a credit predicate                                                |
| `catalog_trust.h`                    | UWP-only catalogue signature types                                                           |
| `d3d12_queue_probe.h`                | `d3d12queues.flag`: queue sequence table, receipt, six-receipt classification (#941)         |

Sampler chains are not headers under `include/`: `src/bridge/sampler_chain.h`
(llama.cpp) and `src/bridge/ort_sampling.h` (ORT). Decode loops are
`src/bridge/decode_loop.h` and `decode_loop_ort.h`.

## Build and deployment

Linux CI is `.github/workflows/build-linux.yml` on every pull request and on
pushes to `main` (feature-branch pushes do not build). It formats, shellchecks, runs the
Python gates above, configures `linux-test`, builds, validates training jobs,
and runs ctest. It always runs in full. For a pull request that changes only
documentation or recorded evidence (the allow-list in
`scripts/ci-change-scope.py`), the UWP package build and the CodeQL analysis
are skipped; pushes to `main` always run them.

The same workflow has a second job, `build (linux-ort)`: the `linux-ort`
preset with the fetched ORT GenAI SDK, and ctest with `XLLAMA_TEST_ORT_MODEL`
set. It fails if a `session_ort` case runs without assertions, so the ORT cases
cannot pass by skipping. It skips documentation-only pull requests (same
allow-list) and is an additional check, not a required one: see
[ADR 0002](docs/adr/0002-main-branch-governance.md) for why.

The Windows WARP harnesses under `tests/windows/` run in one workflow,
`.github/workflows/d3d12-warp.yml`, one job per harness. A pull request starts
only the jobs whose own paths it touches: the `changes` job applies the
`[section]` filters through `scripts/ci-change-scope.py --filters`, and
`tests/test_ci_change_scope.py` checks that the trigger's `paths` are their
union. A new harness is a job and a section there, not a new workflow. None of
these jobs is a required check.

UWP CI is `.github/workflows/build-uwp.yml` on `windows-2022`:

| Artifact               | What it is                                                |
| ---------------------- | --------------------------------------------------------- |
| `xllama-appx`          | Shipping package: unified + patched GenAI + patched ORT   |
| `xllama-appx-llamacpp` | Bench-only llama.cpp lane, not the pad chat build         |
| `xllama-appx-store`    | Store SKU, only `workflow_dispatch` with `store_sku=true` |

That CI MSVC package is the usual shipping and measurement path on Series S.
v1.16.0 shipped a Linux `scripts/crossbuild-uwp.sh` package instead, after it
passed every release gate; it has no build attestation. See
[docs/crossbuild-console.md](docs/crossbuild-console.md).

Local UWP package:

```powershell
.\scripts\build-uwp.ps1 -Configuration Release -Platform x64
```

`-ForceNewCert` only regenerates the test signing certificate.

Deploy and logs (Device Portal):

```bash
source ~/.config/xllama/xbox-env
./scripts/deploy.sh path/to/xllama_*.msix
./scripts/deploy.sh get-log
./scripts/install-latest-build.sh          # fresh install; uninstalls and wipes LocalState
```

No model ships in the MSIX and none is a default: `check-coherence.py` and the
MSIX inventory (`scripts/msix_sbom.py`) refuse model files in the package. After
the first-run notice the app opens **Choose a model**; the catalogue's
`recommended` entry (`lfm25-350m`, `model_recommendation.h`) is preselected,
and nothing downloads until the user picks one.
Vendor DLL lifecycle: [docs/vendor-lifecycle-plan.md](docs/vendor-lifecycle-plan.md).
Poll with `scripts/check-vendor-nuget-status.sh`.

`DirectML.dll`, `onnxruntime.dll`, and `onnxruntime-genai.dll` need
`<DeploymentContent>true</DeploymentContent>` or the MSIX omits them. ORT
catalogue models are prepared by hand, not in CI. An entry whose manifest
`files[]` lists `.onnx.data` ships external data
(`scripts/split_onnx_external_data.py`); every other entry is merged
(`scripts/merge_onnx_external_data.py`), and
`scripts/package-catalogue-ort-model.sh` refuses the other layout. See [docs/fp16-extdata-runbook.md](docs/fp16-extdata-runbook.md)
and [docs/uwp-constraints.md](docs/uwp-constraints.md).

## Versioning

`Major.Minor.Build` in `uwp/AppxManifest.xml` (`Identity` `Version`) is the
semantic version. Bump it by hand on a release; the same pull request runs
`scripts/changelog.py --release <version>`, which moves the fragments of
`changelog.d/` into `CHANGELOG.md`.
CI stamps the fourth component (revision) to `github.run_number` via
`build-uwp.ps1 -BuildRevision`, so each CI package is a unique in-place
update. Local builds leave `.0`. The GenAI rebuild lane runs inside a
`build-uwp.yml` dispatch (`-f genai_lane=true`), so its package takes that
run's number too and needs no revision of its own (#938).

While a release is being validated, the merger lists the files frozen until
the tag in the body of the release-prep pull request ("Frozen until the tag").
Read that list before editing shared files such as `CHANGELOG.md`,
`ROADMAP.md` or `docs/README.md`; it is lifted when the tag is announced.

Current identity is `GianlucaMazza.xllama`. **1.5.0.0** changed the identity
name from `VenereLabs.xllama`, so there is no in-place update across that
boundary (new app, fresh LocalState). `scripts/deploy.sh` keeps
`APP_ID_LEGACY` for the transition. User-facing steps:
[docs/install-release.md](docs/install-release.md).

## Pull request guidelines

Issues follow [CONTRIBUTING.md → Issue hygiene](CONTRIBUTING.md#issue-hygiene):
type, milestone and acceptance criteria; ideas without a console slot go on
their umbrella issue.

Branch from `main` as `feat/…`, `fix/…`, `docs/…`, `chore/…`, or `ci/…`.
Commit subjects use those conventional prefixes, or `perf`, `bench`, `test` or
`refactor`. The squash commit takes the PR title, so the title needs the
prefix too; `.github/workflows/pr-title.yml` checks it. Keep a PR to one change;
put unrelated infra in its own PR.

`main` only changes through a squash-merged PR. Ruleset
[ADR 0002](docs/adr/0002-main-branch-governance.md) requires `build (linux)`,
both `build (…)` UWP variants, `analyze (c-cpp)` and `readme charts` green on
an up-to-date head. Renaming one of those jobs means updating the ruleset in
the same PR. `readme charts` fails when the README charts or the model matrix
are not the generator's output: a PR that changes the catalogue, the benchmark
rows or policy, or `readme.release_ref` runs
`python3 scripts/generate-readme-charts.py` (matplotlib and numpy at the pinned
versions) and prettier in the same PR.

Fill `.github/pull_request_template.md`: **What & why** and **How verified**.
Before pushing, run the Linux test build, ctest, and the formatters that
touch your files. If you changed evidence or summary policy, run
`generate-benchmark-summary.py --check`. If you changed code, catalogue,
pins, or docs that `check-coherence.py` watches, run that script.

UWP edits compile on `build-uwp` only. For Windows-only code in `src/bridge/`, run
`scripts/check-win-syntax.sh` and `scripts/check-win-link.sh` first when a splat is available. Note in the PR when you could not
build them locally.

If you change a contract, update the owning doc in the same PR
([docs/README.md](docs/README.md) ownership table):

| Change                                            | Update                                                                                             |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| MoE milestone, sequence or gate                   | `docs/superpowers/plans/2026-11-24-moe-engineering-program.md` (plan of record)                    |
| SSD MoE contribution stage or acceptance evidence | `docs/research/moe-upstream-readiness.md` (evidence), `ROADMAP.md` (summary), #479–#481 (tracking) |
| Product intent / public positioning               | `docs/positioning.md` and `docs/reuse-in-a-game.md`                                                |
| Module boundaries, data flow, routing             | `docs/architecture.md`                                                                             |
| Session ownership, runtime invariants             | `docs/architecture.md` and `docs/api-endpoint.md`                                                  |
| Training lanes or Phase 11                        | `docs/training-architecture.md` and `training/README.md`                                           |
| User-facing UI steps                              | `docs/using-the-app.md`                                                                            |
| LAN routes                                        | `docs/api-endpoint.md`                                                                             |
| Bench CSV schema or numbers                       | `bench/README.md`, then regenerate `docs/benchmarks.md`                                            |
| Release behaviour                                 | a fragment in `changelog.d/` (and `ROADMAP.md` when a phase closes)                                |
| Package identity                                  | `docs/install-release.md` and this file's Versioning section                                       |
| Repo layout agents rely on                        | this file                                                                                          |

## Security

- Never commit `.env`, `.pfx`, or `.cer`. They are gitignored. Test certs
  stay on the build machine.
- Xbox credentials stay in `~/.config/xllama/xbox-env`.
- The LAN API is opt-in and off unless `api.flag` is present. Protocol:
  [docs/api-endpoint.md](docs/api-endpoint.md).
- The API has no tool executor. A `tools` or `functions` schema is a
  client-side proposal: the response may contain `tool_calls`, and this
  process does not run them ([ADR 0004](docs/adr/0004-tool-proposals.md)).
- Catalogue signing uses the `XLLAMA_CATALOGUE_PRIVATE_KEY` CI secret. Do
  not copy key material into the tree.

## Debugging

- Linux: `./build/linux-test/bin/xllama-cli --help`. Training jobs fail
  closed with `--validate-train-job`. GPU probes (`--gpubw`, `--gpugemv`, `--gpustep`)
  report `d3d12_ran=false` on Linux; that is expected. `--gpu-layers` falls
  back to the CPU there (no D3D12 device).
- Console log: `./scripts/deploy.sh get-log` reads `LocalState\xllama.log`.
  Crash dumps: `./scripts/deploy.sh list-dumps`. Portal details:
  [docs/device-portal.md](docs/device-portal.md).
- Headless flags (`bench.flag`, `train.flag`, `diffuse.flag`, …) replace the
  UI process. The registry is in
  [docs/architecture.md](docs/architecture.md). The LAN server does not listen
  while one of those flags is active, because that process exits first.
  `api.flag` is the server itself.
- MSIX uninstall wipes LocalState. Re-provision models
  (`scripts/provision-models.sh` or `install-latest-build.sh --provision`).
- New text benchmarks require an explicit hardware declaration (`--hardware` or
  `XLLAMA_BENCH_HARDWARE`); `-declared` labels are operator statements, not
  detected hardware. Series X XAB currently accepts text only. See
  `bench/README.md` for migration and device-receipt requirements.
- A Linux tok/s number is not a Series S result. Numbers ship only from
  `bench/results/` through `generate-benchmark-summary.py` into
  `docs/benchmarks.md`.

## Invariants

Break these and both front ends drift:

- **One resident session.** `SessionHub` owns the loaded model for GUI and
  API. Two models do not fit the console budget.
- **One budget home.** `prompt_budget.h` decides in tokens: `fit_prompt` for
  plain chat, `fit_tool_transcript` for a tool proposal. A chars-per-token
  estimate may bound work; it must not decide what the user receives.
- **One sampler chain per backend.** CLI, bench, GUI, and API share
  `sampler_chain.h` or `ort_sampling.h`.
- **Single home.** A decision both surfaces make lives in one
  `include/xllama/` header.
- **Measured is not shipped.** Host smoke, then a console bench, then a
  manifest entry. Status lives in `docs/model-matrix.md`.

Platform limits (no `mmap`, no `dlopen`, no registry, no arbitrary paths,
GPU budget, per-file cap) are only in
[docs/uwp-constraints.md](docs/uwp-constraints.md). Link a section number;
do not restate the ceilings.
