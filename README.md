# xllama

xllama is a free, MIT-licensed open-source project for running local language models on Xbox Series X|S in Developer Mode. The main way to use it today is an app you sideload onto the console: chat, an OpenAI-compatible API on your local network, and image generation. Inference runs on the console. Once a model is on the console, the app only goes online to download a model you don't have yet. The first launch needs an internet connection.

[![build-uwp](https://github.com/gianlucamazza/xllama/actions/workflows/build-uwp.yml/badge.svg)](https://github.com/gianlucamazza/xllama/actions/workflows/build-uwp.yml)
[![build-linux](https://github.com/gianlucamazza/xllama/actions/workflows/build-linux.yml/badge.svg)](https://github.com/gianlucamazza/xllama/actions/workflows/build-linux.yml)
[![CodeQL](https://github.com/gianlucamazza/xllama/actions/workflows/codeql.yml/badge.svg)](https://github.com/gianlucamazza/xllama/actions/workflows/codeql.yml)
[![Release](https://img.shields.io/github/v/release/gianlucamazza/xllama?filter=v*&label=release)](https://github.com/gianlucamazza/xllama/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
<!-- XLLAMA_DOI_START -->

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22118437.svg)](https://doi.org/10.5281/zenodo.22118437)
<!-- XLLAMA_DOI_END -->

Supported on Series S and Series X. The project's own figures are measured on a Series S; the Series X figures below were measured by Joshua Henne (Eidon Labs Inc.), xllama contributor, and are labelled as such ([details](docs/positioning.md#series-x)).
On a Series S, the default model LFM2.5-350M generates text at **98.3 tok/s** (decode speed, llama.cpp on CPU, 6 threads, median of 3 runs; [benchmarks](docs/benchmarks.md)).

On a Series X, measured by Joshua Henne (Eidon Labs Inc.), xllama contributor (xllama 1.7.0.1495, [discussion #434](https://github.com/gianlucamazza/xllama/discussions/434); raw runs in [`series-x-end-to-end-2026-11-13.csv`](bench/results/series-x-end-to-end-2026-11-13.csv)), not by the project:

- LFM2.5-350M, about **95.7 tok/s** over the local-network API end to end, averaged over ten 1024-token generations, after the app was set as a Game. Before that change, batches averaged about 35.4 to 38.8 tok/s.
- LFM2.5-1.2B-Instruct (QAD Q4_0, CPU forced), about **37.1 tok/s** over the local-network API end to end, the average of three runs.

xllama is an independent project, not affiliated with or endorsed by Microsoft.

xllama is MIT-licensed, so a studio could reuse its inference code in its own game. That path isn't built or tested: today xllama runs on the console as a Developer Mode app.

## Before you sideload

- **Developer Mode only.** You activate it with your own Partner Center developer account and accept Microsoft's [Developer Mode terms](https://learn.microsoft.com/en-us/legal/windows/agreements/xbox-one-developer-mode-activation). To play retail games or use retail apps, switch the console back to Retail Mode.
- **Sideload only from this repository's [Releases](https://github.com/gianlucamazza/xllama/releases)** and check the SHA-256. The package is signed with a test certificate.
- **The LAN API is off by default and has no authentication.** Turn it on only on a network you trust.
- **Models come from third parties,** each under its own licence, and are downloaded separately.
- Full notes: [docs/before-you-sideload.md](docs/before-you-sideload.md).

## Quick start

You only need a terminal for the checksum step ([full guide](docs/install-release.md)). Read [before you sideload](docs/before-you-sideload.md) first.

1. Activate **Developer Mode** with Microsoft's [Xbox Dev Mode](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/devkit-activation) app from the Microsoft Store and your own Partner Center app developer account. **Xbox Dev Mode** is the Store app; **Developer Mode** is the console mode you switch into. After the switch, the console opens **Dev Home**.
2. In Dev Home, open the **Home** tab → **Remote Access** → **Remote Access Settings**, enable **Xbox Device Portal**, set a username and password under **Authentication**, then open the URL listed under **Remote Access** in a browser (it has the form `https://<console-ip>:11443`). Accept the console's self-signed TLS certificate on first visit.
3. From the [latest app release](https://github.com/gianlucamazza/xllama/releases/latest), download `SHA256SUMS` and every file it names, into the same folder. On v1.12.0.0 that is `xllama_1.12.0.2849_x64.msix`, `xllama_1.12.0.2849_x64.msix.spdx.json`, `xllama-test.cer`, `Microsoft.VCLibs.x64.14.00.appx` and `release-validation.json`. Later tags may add or rename files; trust the `SHA256SUMS` on the release you open.
4. Verify them: `sha256sum -c SHA256SUMS` (macOS: `shasum -a 256 -c SHA256SUMS`). Every line must print `OK`. If a named file is missing, the check fails.
5. In Device Portal → **My games & apps**, add the verified MSIX and, when the dialog asks, `Microsoft.VCLibs.x64.14.00.appx` as its framework dependency. Offer `xllama-test.cer` if the dialog has a certificate field (see the full guide if the package is refused as untrusted).
6. Launch xllama from Dev Home. On first launch a **Before you start** dialog appears; after you accept it, the app downloads the default chat model LFM2.5-350M (~219 MB). The package contains no model. After sideload, check **App type** on the tile (View details) and set it to **Game** ([why](docs/install-release.md#troubleshooting)). When you finish, return to Dev Home.

> The browser steps follow Microsoft's documentation but have not yet been walked end to end on a console. If something doesn't match, [open an issue](https://github.com/gianlucamazza/xllama/issues).

Other ways in:

- **Command-line sideload:** `./scripts/deploy.sh`, see [sideload from the command line](docs/install-release.md#install-from-the-command-line).
- **Build the app from source:** [docs/crossbuild-console.md](docs/crossbuild-console.md).
- **Linux CLI (no console needed):**

  ```bash
  git submodule update --init --recursive && ./scripts/apply-llama-patches.sh
  cmake --preset linux-release && cmake --build build/linux-release -j
  ./build/linux-release/bin/xllama-cli -m <model.gguf> -p "hi"   # --help lists the options
  ```

## Demo

<img src="docs/media/xllama-app-home.png" alt="xllama chat view in Developer Mode, ready for a prompt, with lfm25-350m in the header and the LAN API panel visible (address redacted)." width="720">

The current app on the console, Developer Mode. The LAN API address is redacted.

<img src="https://raw.githubusercontent.com/gianlucamazza/xllama/main/docs/media/xllama-chat-multiturn.gif" alt="A multi-turn chat in xllama on the console: a question about the capital of France, two follow-up turns about a landmark and its Italian name, then the Settings dialog with the model picker. The LAN API address and the footer figures are redacted." width="720">

A short multi-turn chat and the Settings dialog, Developer Mode; not a speed claim. Video: [`xllama-chat-multiturn.mp4`](docs/media/xllama-chat-multiturn.mp4).

Older recordings and their capture notes: [docs/screenshots](docs/screenshots/README.md).

## What you can do

- **Chat** — multi-turn pad UI with the default LFM2.5-350M model, plus other [catalogue models](docs/model-matrix.md) you download ([which one to choose](docs/using-the-app.md#model-tiers-chat-coding-thinking)).
- **LAN API** — OpenAI-compatible and native Ollama chat (`/api/chat`, `/api/generate`, `/api/ps`) on your local network, with per-request reasoning control, embeddings, image generation, and a catalogue you can list and download from (`/api/catalog`, `/api/pull`). Tool calling on `/v1/chat/completions` (streamed `tool_calls` too) and `/api/chat`, on GGUF models whose chat template supports tools (`/v1/models` lists `capabilities.tools`); your client runs the tools, xllama does not. One request at a time, and a 2048-token context on most models. **Off by default and has no authentication.** See [docs/api-endpoint.md](docs/api-endpoint.md).
- **Image generation** — SD-Turbo on the console. **Powered by Stability AI.**
- **Benchmarks** — headless tok/s and platform probes on the console, with every figure traceable to a committed run. See [the charts below](#models-and-performance-series-s), [docs/benchmarks.md](docs/benchmarks.md) and [bench/README.md](bench/README.md).
- **Experimental fine-tuning** — on-device last-block fine-tune, host PEFT on a workstation, and serving a merged GGUF. The in-app _Train on my feedback_ flow is not yet walked end to end on a console.

## Models and performance (Series S)

Every figure below is generated from committed runs in [`bench/results/`](bench/results/) by `scripts/generate-readme-charts.py`; CI fails if the README falls out of date. Hugging Face collection: [xllama: GGUF models run on Xbox Series S](https://huggingface.co/collections/gianlucamazza/xllama-gguf-models-run-on-xbox-series-s-6aca0b32275cbe99dbf02d89).

<img src="https://raw.githubusercontent.com/gianlucamazza/xllama/main/docs/media/bench-decode.svg" alt="Bar chart: median decode and prefill tokens per second for each catalogue model on an Xbox Series S, coloured by backend, with the decode min-max of the recorded repeats." width="820">

<img src="https://raw.githubusercontent.com/gianlucamazza/xllama/main/docs/media/bench-speed-memory.svg" alt="Scatter chart: median decode tokens per second against peak RAM in MiB for each catalogue model on an Xbox Series S." width="720">

<img src="https://raw.githubusercontent.com/gianlucamazza/xllama/main/docs/media/bench-memory-context.svg" alt="Chart: peak working set in MiB against context length for the committed context sweeps on an Xbox Series S, with the app memory limit from the run notes and one refused load marked." width="720">

Each chart states its source files, run dates and builds; not a speed claim beyond these runs. LFM2.5-1.2B is the default GPU model on llama.cpp d3d12. The v1.12.0 remeasure run notes do not state whether the app was designated as a Game.

<!-- BEGIN GENERATED README MATRIX -->
<!-- Generated by scripts/generate-readme-charts.py; do not edit by hand. -->
<!-- prettier-ignore-start -->
| Model | Use | Weights | Download | Context | Decode tok/s | Peak RAM MiB | Tool calls on device | Measured |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| LFM2.5 230M `lfm25-230m` | chat (floor) | QAD GGUF Q4_0 | 149 MB | 2048 (app default) | 127.0 (llama.cpp CPU) | 234 | not measured | [2026-11-30](bench/results/2026-11-30-v1120-remeasure/lfm25-230m-qad-q40-cpu-t6-eog.csv) |
| LFM2.5 350M `lfm25-350m` | chat | QAD GGUF Q4_0 | 219 MB | 2048 (app default) | 98.3 (llama.cpp CPU) | 311 | not measured | [2026-11-30](bench/results/2026-11-30-v1120-remeasure/lfm25-350m-qad-q40-cpu-t6-eog.csv) |
| Gemma 3 270M `gemma3-270m` | chat | GGUF Q4_K_M | 253 MB | 2048 (app default) | 79.9 (llama.cpp CPU) | 366 | not measured | [2026-10-11](bench/results/2026-10-11-remeasure-1163/gemma3-270m-q4km-cpu-t6.csv) |
| SmolLM2 360M `smollm2-360m-cpu-int4` | chat | ONNX int4 | 421 MB | set by the ONNX export | 74.8 (ONNX CPU) | 708 | not measured | [2026-07-25](bench/results/t6-shipped-confirm.csv) |
| Qwen3.5 0.8B `qwen35-0.8b` | chat | GGUF Q4_K_M | 533 MB | 2048 (app default) | 34.3 (llama.cpp CPU) | 715 | not measured | [2026-11-15](bench/results/2026-11-15-remeasure-1533/qwen35-0.8b-q4km-cpu-t6.csv) |
| LFM2.5 1.2B Instruct `lfm25-1.2b-instruct` | chat (balanced) | QAD GGUF Q4_0 | 696 MB | 2048 (app default) | 74.4 (llama.cpp d3d12 GPU)<br>39.8 (llama.cpp CPU) | 861 (llama.cpp d3d12 GPU)<br>786 (llama.cpp CPU) | probed ([run](bench/results/2026-11-27-lfm2-tool-parser-backports/README.md)) | [2026-11-30](bench/results/2026-11-30-v1120-remeasure/lfm25-1.2b-qad-q40-d3d12-g99-eog.csv)<br>[2026-11-30](bench/results/2026-11-30-v1120-remeasure/lfm25-1.2b-qad-q40-cpu-t6-eog.csv) |
| SmolLM2 360M `smollm2-360m-dml-fp16-v2` | chat | ONNX fp16 | 729 MB | set by the ONNX export | 41.2 (ONNX DirectML GPU) | 1206 | not measured | [2026-10-11](bench/results/2026-10-11-remeasure-1163/smollm2-360m-dml-fp16-v2.csv) |
| Qwen3 1.7B `qwen3-1.7b` | chat | GGUF Q4_K_M | 1107 MB | 2048 (app default) | 21.8 (llama.cpp CPU) | 1398 | not measured | [2026-07-27](bench/results/phase14-console.csv) |
| SmolLM2 1.7B `smollm2-1.7b-cpu-int4` | chat | ONNX int4 | 1478 MB | set by the ONNX export | 21.0 (ONNX CPU) | 2324 | not measured | [2026-11-15](bench/results/2026-11-15-remeasure-1533/smollm2-1.7b-cpu-int4.csv) |
| Llama 3.2 3B `llama32-3b` | chat (1.54 GB, advanced) | GGUF Q3_K_S | 1543 MB | 2048 (app default) | 14.1 (llama.cpp CPU) | 1827 | not measured | [2026-10-11](bench/results/2026-10-11-remeasure-1163/llama32-3b-q3ks-cpu-t6.csv) |
| LFM2 2.6B `lfm2-2.6b` | chat (quality) | GGUF Q4_K_M | 1564 MB | 2048 (app default) | 18.1 (llama.cpp CPU) | 1629 | not measured | [2026-11-30](bench/results/2026-11-30-v1120-remeasure/lfm2-2.6b-q4km-cpu-t6-eog.csv) |
| Gemma 4 E2B `gemma4-e2b` | chat (2.45 GB, advanced) | GGUF Q3_K_S | 2446 MB | 2048 (app default) | 15.3 (llama.cpp CPU) | 2731 | not measured | [2026-11-15](bench/results/2026-11-15-remeasure-1533/gemma4-e2b-q3ks-cpu-t6.csv) |
| Phi-4 mini `phi4-mini` | chat | GGUF Q4_K_M | 2492 MB | 4096 | 11.2 (llama.cpp CPU) | 2765 | not measured | [2026-09-29](bench/results/2026-09-30-catalogue-gates.csv) |
| Granite 4.0 H Tiny ¹ `granite40-h-tiny` | chat (3.06 GB, experimental) | GGUF Q3_K_S | 3062 MB | 2048 | 21.7 (llama.cpp CPU) | 3100 | not measured | [2026-11-24](bench/results/2026-11-24-granite40-h-tiny/t3-series-s.csv) |
| LFM2.5 8B-A1B `lfm25-8b-a1b` | chat (3.57 GB, experimental) | GGUF UD-IQ3_S | 3571 MB | 8192 | 14.5 (llama.cpp CPU) | 3553 | probed ([run](bench/results/2026-11-27-lfm2-tool-parser-backports/README.md)) | [2026-07-30](bench/results/phase15-moe-console.csv) |
| Qwen2.5 Coder 0.5B `qwen25-coder-0.5b` | coding (fast) | GGUF Q4_K_M | 398 MB | 4096 | 62.4 (llama.cpp CPU) | 533 | not measured | [2026-07-27](bench/results/phase14-console.csv) |
| Qwen2.5 Coder 1.5B `qwen25-coder-1.5b` | coding | GGUF Q4_K_M | 986 MB | 4096 | 26.1 (llama.cpp CPU) | 1176 | not measured | [2026-11-30](bench/results/2026-11-30-v1120-remeasure/qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog.csv) |
| LFM2.5 1.2B Thinking `lfm25-1.2b-thinking` | thinking | GGUF Q4_K_M | 731 MB | 2048 (app default) | 36.7 (llama.cpp CPU) | 811 | not measured | [2026-07-27](bench/results/phase14-console.csv) |

Xbox Series S, Developer Mode. Throughput and memory: the rows [`bench/benchmark-summary.json`](bench/benchmark-summary.json) selects, median of the recorded repeats; dates link to the CSV. Different dates, builds and bench protocols are not a paired comparison. Not a speed claim beyond these runs. Context: the catalogue value the app opens; every chat GGUF is also capped at its trained context. Tool calls: every GGUF whose chat template renders tools reports `capabilities.tools` in `/v1/models`; "probed" means a committed on-device tool-call run exists. Embedding, image and speech models: [model-matrix.md](docs/model-matrix.md).

¹ In the catalogue on `main`, not in the latest release package yet.
<!-- prettier-ignore-end -->
<!-- END GENERATED README MATRIX -->

Full matrix with prefill and long-prompt columns: [docs/benchmarks.md](docs/benchmarks.md#model-matrix). Which model to pick: [model tiers](docs/using-the-app.md#model-tiers-chat-coding-thinking).

## LAN API

**Off by default and has no authentication.** Turn it on only on a network you trust. Protocol: [docs/api-endpoint.md](docs/api-endpoint.md).

Turn it on in **Settings → LAN API** (default port 11434); the panel on the main screen shows the base URL. The endpoint answers only while xllama is in the foreground on the console ([why](docs/api-endpoint.md#enabling-and-controlling-it)).

```bash
curl -s http://<console-ip>:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm25-350m","messages":[{"role":"user","content":"hi"}]}'
```

<img src="docs/media/xllama-lan-api.gif" alt="A terminal on the local network calling the xllama LAN API with curl and receiving a reply. The host is passed in $XLR_BASE_URL, not typed." width="720">

Each chat model carries its own sampling defaults (listed per model in `/v1/models`), so a request sets only what it wants to change, for that request only. The layers and an example are in [Discovery](docs/api-endpoint.md#discovery-health-and-v1models).

## How it works

Shared C++17 core, WinRT-free and host-testable, with two front ends (Linux CLI and the UWP app).
Two runtimes, dispatched per model: GGUF through llama.cpp, on the CPU or on xllama's own `d3d12` GPU backend ([GGUF GPU decode](docs/gguf-gpu-decode.md)); some catalogue models in ONNX format, on DirectML or the CPU.
One resident session in the process — two models do not fit the console budget.
UWP/AppContainer limits apply (no mmap, no dlopen, no registry, no arbitrary paths); measured ceilings live in the constraints doc.

[Architecture](docs/architecture.md) · [Design decisions](docs/design-decisions.md) · [UWP constraints](docs/uwp-constraints.md) · [Reuse in a game](docs/reuse-in-a-game.md)

## Documentation

| Group    | Topic                | Docs                                                                  |
| -------- | -------------------- | --------------------------------------------------------------------- |
| Use      | Sideload a release   | [install-release.md](docs/install-release.md)                         |
| Use      | Before you sideload  | [before-you-sideload.md](docs/before-you-sideload.md)                 |
| Use      | Using the app        | [using-the-app.md](docs/using-the-app.md)                             |
| Use      | LAN API              | [api-endpoint.md](docs/api-endpoint.md)                               |
| Use      | Choose a model       | [model tiers](docs/using-the-app.md#model-tiers-chat-coding-thinking) |
| Use      | Model catalogue      | [model-matrix.md](docs/model-matrix.md)                               |
| Use      | Privacy and security | [privacy.md](docs/privacy.md) · [SECURITY.md](SECURITY.md)            |
| Use      | Release notes        | [v1.12.0](docs/releases/v1.12.0.md) · [CHANGELOG.md](CHANGELOG.md)    |
| Build    | Architecture         | [architecture.md](docs/architecture.md)                               |
| Build    | Build from source    | [crossbuild-console.md](docs/crossbuild-console.md)                   |
| Build    | Platform limits      | [uwp-constraints.md](docs/uwp-constraints.md)                         |
| Research | Benchmarks           | [benchmarks.md](docs/benchmarks.md)                                   |
| Research | Positioning          | [positioning.md](docs/positioning.md)                                 |
| Research | Roadmap              | [ROADMAP.md](ROADMAP.md)                                              |
| Research | Reuse in a game      | [reuse-in-a-game.md](docs/reuse-in-a-game.md)                         |
| Research | Research package     | [paper/](paper/) · [technical-report.md](docs/technical-report.md)    |

Index: [docs/README.md](docs/README.md)

## Upstream contributions

Running xllama on an Xbox Series S in Developer Mode surfaced problems in the
open-source ONNX Runtime projects. These are the pull requests Gianluca Mazza
opened against them. Both repositories have returned 404 since about
17 November 2026 ([#646](https://github.com/gianlucamazza/xllama/issues/646)),
so the links below do not open and each status is the one GitHub showed
before that date:

| Project           | Pull request                                                      | What it does                                                                                      | Status              |
| ----------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------- |
| onnxruntime-genai | [#2280](https://github.com/microsoft/onnxruntime-genai/pull/2280) | Falls back to the system D3D12 runtime when the Agility SDK device factory cannot create a device | Merged, 13 Jul 2026 |
| onnxruntime-genai | [#2300](https://github.com/microsoft/onnxruntime-genai/pull/2300) | Lets a model opt out of DirectML graph capture through a provider option                          | Merged, 20 Jul 2026 |
| onnxruntime-genai | [#2316](https://github.com/microsoft/onnxruntime-genai/pull/2316) | Adds tests and documentation for the #2300 opt-out                                                | Open                |
| onnxruntime       | [#29732](https://github.com/microsoft/onnxruntime/pull/29732)     | Reduces the Windows `ReadFileIntoBuffer` chunk size to 16 MB (AppContainer error 1450)            | Open                |

xllama ships builds of these libraries with its own patches until an official
package includes the fixes it needs; see [License](#license) and
[`patches/`](patches/README.md). Closed upstream issues are listed in
[docs/upstream.md](docs/upstream.md).

## Contributing

UWP packaging, compact models, benchmark methodology, and non-Windows
developer documentation are the usual places to help. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Support

[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-db61a2?logo=github)](https://github.com/sponsors/gianlucamazza)

xllama is free and MIT-licensed. If it's useful to you, you can support its
development on [GitHub Sponsors](https://github.com/sponsors/gianlucamazza) —
funds go to development time, Xbox Developer Mode costs, and model/storage budgets
for testing.

## Citation

The versioned research report is archived on Zenodo. The concept DOI
10.5281/zenodo.22118437 always resolves to the latest version; to cite 1.0.6 specifically:

```bibtex
@software{xllama_research_1_0,
  author  = {Mazza, Gianluca},
  title   = {Consumer Game Consoles as Local AI Compute},
  version = {1.0.6},
  doi     = {10.5281/zenodo.22119126},
  url     = {https://github.com/gianlucamazza/xllama}
}
```

The DOI badge and version DOI are synchronized from `release.toml`.

## Acknowledgements, licence and trademarks

- [`llama.cpp`](https://github.com/ggml-org/llama.cpp) — Georgi Gerganov
- [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) — Microsoft
- The Xbox Developer Mode community
- Andrei David's `llama2.c` port to Xbox 360

<a id="license"></a>

xllama is MIT-licensed; see [LICENSE](LICENSE). The `llama.cpp` submodule is
under MIT and xllama applies its own UWP patches to it at build time
([`patches/`](patches/README.md)).

The `onnxruntime.dll` and `onnxruntime-genai.dll` that xllama ships are
patched by xllama and are not official builds. They are built from the
open-source ONNX Runtime (1.24.4) and ONNX Runtime GenAI (0.14.1) sources with
the patches in [`patches/`](patches/README.md), and pinned by SHA-256 in
[`vendor/`](vendor/). Both projects are under the MIT License, Copyright (c)
Microsoft Corporation. Their licence texts and third-party notices are in
[LICENSES/](LICENSES/) and [NOTICE](NOTICE).

xllama is an independent open-source project by Gianluca Mazza. It is not affiliated with, endorsed, sponsored or approved by Microsoft. Xbox, Xbox Series S and Xbox Series X are trademarks of the Microsoft group of companies. Llama is a trademark of Meta; xllama is not affiliated with Meta, or with the Ollama project or Ollama Inc. Other product names are trademarks of their respective owners and are used only to describe compatibility.
