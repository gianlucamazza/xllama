# Positioning

Compare [Store and Developer Mode](editions.md) before choosing a build.
The comparison describes `main`. Check the version notes for features
available in your installed build. Get the reduced edition from the
[Microsoft Store](https://apps.microsoft.com/detail/9MVMXZJ6QTKP) or the
[latest published Developer Mode package](https://github.com/gianlucamazza/xllama/releases/latest).
The [historical release plan](release-readiness.md) records the packaging decisions.

For implementation details, see [architecture](architecture.md),
[benchmarks](benchmarks.md), the [LAN protocol](api-endpoint.md) and
[reuse of the inference core in a game](reuse-in-a-game.md).

## Thesis

xllama is a local inference stack that runs on Xbox Series X|S consoles in
Developer Mode. Supported on Series S and Series X. The project measures on
Series S. Repairs and Series X results contributed by Eidon Labs Inc (Joshua Henne and Aletheia). It has four
parts, described in [architecture.md](architecture.md): the C++ core library,
the LAN server, the Developer Mode app, and the research report.

The direction is game prototypes (character dialogue, agents) and on-console
assistants, in Developer Mode.

Two roles:

1. **In-house inference on the console.** Chat, LAN API generation, and image
   generation run on the console. Fine-tuning is experimental: host PEFT runs
   on a workstation, and the in-app training flow is not walked end to end on
   a console.
2. **MIT-licensed inference code** a studio could reuse in its own published
   game. xllama is MIT-licensed, so a studio could reuse its inference code in
   its own game. That path isn't built or tested: today xllama runs on the
   console as a Developer Mode app.

The gamepad chat UI is a **demo / showcase shell** so the stack can be
exercised without a game runtime. It is not the product thesis.

## What exists today

- Dual-backend inference: `*.gguf` through llama.cpp; everything else through
  ONNX Runtime GenAI + DirectML. One resident session
  (`SessionHub` — never 2× model in RAM).
- Opt-in OpenAI-compatible and native Ollama **LAN endpoint** (`/api/chat`,
  `/api/generate`, `/api/ps`, `/api/catalog`, per-request reasoning control)
  — the current integration probe for a PC or tool on the same network. Default OFF. Developer Mode / LAN research
  only. Not a public inbound service.
- Headless benches (tok/s, memory, disk, GPU probes).
- SD-Turbo diffusion on the console. Experimental training lanes: on-device
  last-block fine-tune and host PEFT on a workstation; the in-app flow is not
  walked end to end on a console.

## Series X

Repairs and Series X results contributed by Eidon Labs Inc (Joshua Henne and Aletheia).
Series X is supported; the published figures are measured on a Series S.

Series X is supported from 2026-11-15, by the owner's decision, on this
evidence: Eidon Labs Inc ran package 1.7.0.1495 on a Series X in
Developer Mode and generated text with `lfm25-350m` and `lfm25-1.2b-instruct`
through the LAN API
([field report](https://github.com/gianlucamazza/xllama/discussions/434),
raw runs in `bench/results/series-x-2026-11-13.csv` and
`series-x-end-to-end-2026-11-13.csv`).

What that covers and what it does not:

- **Covered (package 1.7.0.1495):** sideload, model
  download, CPU text generation and the LAN API, for those two models.
- **Later report from the same tester (package 1.7.0.1626, discussion
  #434):** they also ran the GGUF GPU path, image generation, and on-device
  training on their Series X. Raw files they contributed sit in
  `bench/results/2026-11-16-series-x-422/`. That is still their work, not a
  project re-measure.
- **Not project measurements.** The device is operator-declared (rows are
  labelled `xbox-series-x-declared`) and there is no device receipt from the
  project. The project owns no Series X. The project's own published figures
  are Series S figures.
- **App designation.** They reported that with
  the App designation the app runs at full speed for about ten seconds after
  launch and then runs much slower: the system
  caps an App's CPU. The remedy on the Developer Mode sideload is the Game
  designation, which the sideload guide asks for
  ([#457](https://github.com/gianlucamazza/xllama/issues/457)). The Store
  edition runs under the App designation. Series S App versus Game
  measurements are in [release-readiness.md](release-readiness.md)
  §6 and `bench/results/store-app-vs-game-2026-11-18.csv`. Those Series S
  figures are not compared with the Series X observation above. The
  Store vs Developer Mode split is in [editions.md](editions.md).

## Honest limits

- **Developer Mode sideload.** The full edition is sideloaded onto a
  console in Developer Mode. The reduced edition on the Microsoft Store for
  Xbox has fewer features; the split is in [editions.md](editions.md).
- **Not affiliated with Microsoft or Ollama.** Independent research. Microsoft-published
  runtimes (UWP, DirectML, ORT) are used as any third party would.
- **Not a Microsoft game-runtime integration.** xllama is MIT-licensed, so a
  studio could reuse its inference code in its own game. That path isn't
  built or tested: today xllama runs on the console as a Developer Mode app or as the reduced
  Store app.
  The [public GDK PC smoke](reuse-in-a-game.md#gdk-pc-smoke) is a Windows
  build experiment. Xbox GDKX and integration in a published game remain
  untested. There is no packaged engine library or ID@Xbox affiliation.
- **LAN is a probe, not a product contract.** Unauthenticated,
  foreground-only, single-slot. See [api-endpoint.md](api-endpoint.md).
- **Numbers are measured.** Published tok/s come from `bench/results/` via
  [benchmarks.md](benchmarks.md). Host timings are not Series S results. Do
  not invent throughput.

## Direction

Prove local inference on the console as an in-house inference device.
The next integration surface is the LAN endpoint, not a richer chat app.
Reuse of the MIT-licensed inference core in a published game is a path a
studio could take; it is not built or tested here.
