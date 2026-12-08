# Positioning

What xllama is for, and what it does not claim. Structure lives in
[architecture.md](architecture.md); numbers in [benchmarks.md](benchmarks.md);
Release status in [release-readiness.md](release-readiness.md); LAN protocol in
[api-endpoint.md](api-endpoint.md). Reuse of the inference core in a game is
[reuse-in-a-game.md](reuse-in-a-game.md).

## Thesis

xllama is a local inference stack that runs on Xbox Series X|S consoles in
Developer Mode. Supported on Series S and Series X. The project measures on
Series S; Series X figures were measured by Joshua Henne (Eidon Labs Inc.), xllama contributor. It has four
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

Series X is supported from 2026-11-15, by the owner's decision, on this
evidence: Joshua Henne (Eidon Labs Inc.), xllama contributor, ran package 1.7.0.1495 on a Series X in
Developer Mode and generated text with `lfm25-350m` and `lfm25-1.2b-instruct`
through the LAN API
([field report](https://github.com/gianlucamazza/xllama/discussions/434),
raw runs in `bench/results/series-x-2026-11-13.csv` and
`series-x-end-to-end-2026-11-13.csv`).

What that covers and what it does not:

- **Covered (measured by Joshua Henne (Eidon Labs Inc.), xllama contributor, package 1.7.0.1495):** sideload, model
  download, CPU text generation and the LAN API, for those two models. 143
  timed runs and a one-hour run with no failed generation.
- **Later report from the same tester (package 1.7.0.1626, discussion
  #434):** they also ran the GGUF GPU path, image generation, and on-device
  training on their Series X. Raw files they contributed sit in
  `bench/results/2026-11-16-series-x-422/`. That is still their work, not a
  project re-measure.
- **Not project measurements.** The device is operator-declared (rows are
  labelled `xbox-series-x-declared`) and there is no device receipt from the
  project. The project owns no Series X. The project's own published figures
  are Series S figures. The Series X figures in the README were measured by
  Joshua Henne (Eidon Labs Inc.), xllama contributor (discussion #434)
  and are labelled as theirs.
- **Game designation (their observation).** The tester reported that, after
  the app was set as a Game, LFM2.5-350M averaged about 95.7 tok/s over the
  LAN API end to end (ten 1024-token generations). Before that change, their
  batches averaged about 35.4 to 38.8 tok/s. Those are different measures from
  the project's Series S benches; they are not compared here.
- **App designation (measured by Joshua Henne (Eidon Labs Inc.), xllama contributor).** They reported that with
  the App designation the app runs at full speed for about ten seconds after
  launch and then at about 40 % of the Game speed (their figure): the system
  caps an App's CPU. The remedy on the Developer Mode sideload is the Game
  designation, which the sideload guide asks for
  ([#457](https://github.com/gianlucamazza/xllama/issues/457)). The Store
  edition in preparation would run under the App designation. Series S App versus Game
  measurements are in [release-readiness.md](release-readiness.md)
  §6 and `bench/results/store-app-vs-game-2026-11-18.csv`. Those Series S
  figures are not compared with the Series X observation above. The
  Store vs Developer Mode split is in [editions.md](editions.md).

## Honest limits

- **Developer Mode sideload.** The published edition is sideloaded onto a
  console in Developer Mode. A reduced Store edition is in preparation and
  not published; the feature split is in [editions.md](editions.md).
- **Not Microsoft-affiliated.** Independent research. Microsoft-published
  runtimes (UWP, DirectML, ORT) are used as any third party would.
- **Not a Microsoft game-runtime integration.** xllama is MIT-licensed, so a
  studio could reuse its inference code in its own game. That path isn't
  built or tested: today xllama runs on the console as a Developer Mode app.
  Nobody has built the core with Microsoft's GDK or run it inside a published
  game. There is no packaged library and no engine integration. No ID@Xbox. Do
  not claim otherwise.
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
