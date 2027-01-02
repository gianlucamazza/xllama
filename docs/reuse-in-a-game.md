# Reuse in a game

xllama is MIT-licensed, so a studio could reuse its inference code in its own
game. The repository builds a [PC smoke](#gdk-pc-smoke) and a small
[PC demo scene](#playable-scene) on the same core. Use in a console game isn't
built or tested: on the console, xllama runs as an app.

This note is the technical picture of that path. Product intent and honest
limits live in [positioning.md](positioning.md). Public headers are summarised
in [sdk/overview.md](sdk/overview.md).

xllama is an independent project, not affiliated with or endorsed by Microsoft.

## The core

The reusable core is a C++17 static library. On Linux it is the CMake target
`xllama` (`src/bridge/` plus public headers in `include/xllama/`). The UWP app
compiles those same bridge sources into the packaged app
(`uwp/xllama.vcxproj`); `cmake -DXLLAMA_TARGET=uwp` is a deliberate fatal
error and points at `scripts/build-uwp.ps1`.

The headers are WinRT-free and host-testable. Two front ends call the core
today: `xllama-cli` on Linux, and the C++/WinRT app under `uwp/`.

The [GDK PC smoke](#gdk-pc-smoke) is a separate build of the same core.

## Portable core versus UWP / Developer Mode

### Portable (the core)

Public types live in `include/xllama/`. Implementations live in `src/bridge/`.
That is the inference session (`Session` / `SessionHub`), parameter and result
types, routing and prompt-budget helpers, sampling defaults, chat-prompt
formatting, embedding helpers, KV snapshot helpers, HTTP framing and SSE
helpers used by the LAN protocol, native Ollama request translation
(`api_ollama.h`), model residency (`session_residency.h`), per-request
reasoning control (`reasoning_control.h`), tool-proposal classification (the
process does not execute tools), diffusion CLIP / Euler / PNG helpers, and
training-job structs.

Linux CMake builds llama.cpp only (`XLLAMA_USE_LLAMA`). UWP ORT GenAI +
DirectML code stays under `#ifdef XLLAMA_USE_ORT` in
`src/bridge/inference.cpp`. Path and log helpers in
`src/bridge/path_utils.cpp` and `src/bridge/platform.cpp` call
`ApplicationData` only when `XLLAMA_UWP` is set.

### UWP- or Developer-Mode-specific (`uwp/`)

These are not the portable core:

- Pad UI (`MainPage.cpp`, XAML)
- LAN API **server** (`api-server.cpp`, WinRT `StreamSocketListener`). Framing
  helpers in the core are not a listener.
- Model downloader (`model-downloader.cpp`, WinRT `HttpClient`)
- LocalState knobs (flag files such as `api.flag`, `bench.flag`, `train.flag`,
  `diffuse.flag`, `gguf_gpu_layers.txt`, `model.txt`)
- `ApplicationData` paths (`LocalFolder` / LocalState)
- Chat history, headless flag dispatch in `App.cpp`, catalogue
  `uwp/models/manifest.json`, AppxManifest / MSIX packaging

`include/xllama/catalog_trust.h` is compiled only with `XLLAMA_UWP` and is
used by the downloader.

## GDK PC smoke

The experimental `gdk-pc` CMake target builds the static core and a Windows
x64 console executable with the public [Microsoft.GDK.PC](https://www.nuget.org/packages/Microsoft.GDK.PC/2510.5.6322)
package. The executable starts the Gaming Runtime, opens a local GGUF through
`Session::create`, generates on CPU and releases the session before shutdown.
It exits with a failure if initialization, model loading or decoding fails.
The local test identity in `MicrosoftGame.config` is for unpackaged development.

On Windows, use an x64 Visual Studio 2022 Developer PowerShell with the desktop
C++ workload, Windows SDK, CMake, NuGet CLI and Git for Windows. Put Git's
`bin` directory first on PATH so the patch checks use Git Bash. Install Gaming
Services for the runtime test. From the repository root run

```powershell
$env:Path = "$env:ProgramFiles\Git\bin;$env:Path"
git submodule update --init --recursive
bash scripts/apply-llama-patches.sh
nuget install Microsoft.GDK.PC -Version 2510.5.6322 -OutputDirectory build/gdk-sdk
$kit = Resolve-Path build/gdk-sdk/Microsoft.GDK.PC.2510.5.6322/native/251005/GRDK/GameKit
cmake -S . -B build/gdk-pc -G "Visual Studio 17 2022" -A x64 -DXLLAMA_TARGET=gdk-pc "-DXLLAMA_GDK_GAMEKIT=$kit"
cmake --build build/gdk-pc --config Release --target xllama-gdk-smoke --parallel
.\build\gdk-pc\Release\xllama-gdk-smoke.exe C:\models\stories260K.gguf
```

Substitute any small local causal GGUF for the example path. Keep the generated
configuration and logos next to the executable. For a cross-build on Linux,
extract the same NuGet archive and configure a fresh Ninja build with
`--toolchain cmake/xwin-clang-cl.cmake -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF`,
`-DXLLAMA_TARGET=gdk-pc` and `-DXLLAMA_GDK_GAMEKIT` pointing at the extracted
`native/251005/GRDK/GameKit`. The toolchain uses the existing
[xwin setup](../scripts/check-win-syntax.sh).

For a repeatable native check with Python 3.12, run
`python tests/gdk-pc/validate.py build/gdk-pc/Release/xllama-gdk-smoke.exe C:\models\stories260K.gguf`.
It prints the platform and model digest, checks usage and missing-file errors,
and runs two fresh processes per mode. The [Windows CI job](../.github/workflows/gdk-pc.yml)
uses the verified synthetic CPU fixture with `--core-only`. Only the default
validation command also requires Gaming Services.

## Playable scene

The separate [Lantern Gate target](../demo/lantern-gate/README.md) uses
the same GDK PC configuration. Supply a local instruction GGUF with
`--model` to enable the worker below. Without a model the scene uses authored
replies. The quest is independent of model output.

## Asynchronous dialogue

The experimental [Dialogue](../include/xllama/dialogue.h) worker owns one
conversation. Pass the process's existing `SessionHub`, a `SessionParams` with
a local instruction GGUF path, and a positive reply limit. The hub must outlive
the worker. The worker takes the hub lock for the whole turn and reports a
busy session as a failure. The frame loop never takes that lock.

1. Call `start(system, user)` with current world facts and player input.
   Zero means busy. Save the returned turn ID otherwise.
2. Call `poll()` each frame. Append streaming bytes to a temporary buffer
   and render complete UTF-8 sequences. The bounded preview may stop updating
   if the consumer falls behind. Replace it with the full text on `Completed`.
3. Call `cancel(id)` to interrupt. Discard previews on `Cancelled` or `Failed`.
   Consume the terminal update before starting another turn. Only successful
   replies enter history. Each request uses a full prompt fitted to the
   resident tokenizer and context.
4. On replay, cancel the current turn, call `reset_history()` and keep polling
   until the terminal update is consumed. The next request begins with an
   empty conversation on the same resident model.
5. Destroy the worker before shutting down the runtime. Destruction requests
   cancellation and joins the thread. An in-progress model load must return
   before shutdown can finish.

Run `xllama-gdk-smoke.exe --dialogue path-to-instruction.gguf` to interrupt
a streamed reply and verify the next turn. Use a model that streams long
enough to interrupt. For the diagnostic without Gaming Services, put
`--core-only` before `--dialogue`. Linux tests accept an optional local
instruction GGUF via `XLLAMA_TEST_DIALOGUE_MODEL`.

## Validation scope

The clang-cl cross-build linked against `xgameruntime.lib`. Under Wine,
`xllama-gdk-smoke.exe --core-only model.gguf` exercised CPU generation with
`stories260K.gguf`. This explicit diagnostic skips runtime initialization.
The same diagnostic with `--dialogue` and LFM2.5-350M Q4_0 cancelled the
first streamed reply and completed the next turn. This checks recovery,
without assessing dialogue quality or frame times.
The default invocation reported `E_GAMERUNTIME_DLL_NOT_FOUND` under Wine.
Native Windows execution with Gaming Services remains unverified.

## What has not been done

The smoke covers neither GDKX on Xbox nor a game engine. There is no packaged
engine library, published game integration, GPU validation or ORT build in
this target.

See the [native validation and NPC demo plan](superpowers/plans/2026-12-28-gdk-pc-npc.md) for the next steps.

## Caveats a studio owns

The MIT licence covers xllama's own code. It does not cover models, DirectML,
or ONNX Runtime. A studio that copies inference code still owns the rest:

- **Model licences.** Catalogue models are third-party. LFM Open License
  commercial use is only under US$10M revenue. Stability AI Community License
  needs registration and a US$1M cap. Gemma Terms and the Meta Llama licence
  also apply to those families. Check `LICENSES/` and
  [model-selection.md](model-selection.md) for the exact text; this note does
  not restate it.
- **DirectML / ONNX Runtime notices** in `LICENSES/`. The UWP app ships
  patched `DirectML.dll`, `onnxruntime.dll`, and `onnxruntime-genai.dll`.
  Their licences and third-party notices travel with those binaries.
- **The game's own memory and GPU budget.** The 1024 MB and 5120 MB figures in
  [uwp-constraints.md](uwp-constraints.md) are UWP App/Game caps, not game
  budgets. There are no in-game measurements.
- **Microsoft's certification and content rules for generative AI.** Untested.
  This project has not walked that process.

Fine-tuning is experimental: host PEFT runs on a workstation, and the in-app
training flow is not walked end to end on a console.
