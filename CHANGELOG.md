# Changelog

All notable changes to xllama are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

- **Train on my feedback uses only the replies rated on the pad, unless you opt in (#929).** `POST /v1/preferences` wrote into the same `samples.jsonl` as the pad, and a training run took every line. The LAN API has no authentication and a LAN sample is whatever its sender wrote, including the correction text a model is trained on. Each line now records its origin (`gui` or `lan`); the in-app job sets `gui_samples_only` and the corpus builder skips the rest. **Also train on samples sent over the LAN API** in Settings (`train_on_lan_samples`, off by default, not changeable over the LAN) brings them back. A line with no origin, saved before this change, counts as a LAN sample, so samples rated earlier stop counting until that switch is on; Settings says how many are left out. `GET /v1/training/status` gains `samples.gui`, `samples.lan` and `lan_samples_used`, and `usable_samples` is now what the next run would take. `format_preference_sample_jsonl` takes the origin, `count_usable_preference_samples` is replaced by `count_preference_samples`, and `device_train_build_corpus` takes `gui_samples_only`. The `validate-api.sh prefs` probe posts a `dislike`, which no run uses; it used to leave a `like` behind on every run.
- **Train on my feedback shows what it is doing.** The screen had one line and an indeterminate bar for the whole run. The bar now fills, and the status bar names the phase (preparing, measuring the model, training, checking what it remembers, saving) with epoch, batch, loss, time elapsed and, after the first epoch, time left. Cancel says `Stopping after this epoch`, and a cancelled run ends as `Training cancelled. Nothing was changed.` instead of a red failure. A run the retention gate refused says so in plain words and is not shown as an error. The prompt box and the Like / Dislike / Correct buttons are off during a run, so a sample can no longer be added while it trains. `GET /v1/training/status` gains `progress.fraction`, `progress.elapsed_s`, `outcome` and `outcome_message`; `progress.stage` can now be `retention_base` or `retention_check`. `format_train_progress_json` takes a progress snapshot. The console gate `inapp-train` now requires the `published` outcome and waits for the published model to load, and `inapp-train-cancel` checks a run stopped mid-training. After a published run the model load ends on the outcome sentence instead of a bare `Ready`. Seen on Series S with MSIX 1.12.0.3100 and 1.12.0.3111 (`docs/research/evidence/2026-11-30-inapp-train-progress-gui`).
- **`scripts/check-win-link.sh` links the Windows harnesses on Linux.** `check-win-syntax.sh` only parses, and a helper moved to a source file one harness does not link reached CI as an unresolved symbol. The new script links, with `clang-cl` and `lld-link` against the xwin splat, the four harnesses that need only the bridge sources; `win-syntax.yml` runs it. The harnesses that link ggml or llama.cpp, and every run on WARP, stay CI's.
- **One fit-or-release rule for every model that loads per use (ADR 0016).** `include/xllama/transient_job.h` replaces `diffusion/residency.h`: a transient job (an image now, a transcription next) releases the resident chat model first only when the working set plus that model's measured headroom would exceed the app limit. The headroom moves from a constant in code to the catalogue, `headroom_mb` on the entry (3250 for `sd-turbo-fp16`, 650 for `whisper-base-cpu-fp32`, +636 MiB measured on Series S); an entry without one always releases, and the catalogue test requires it on every image and transcription entry. Whisper base therefore runs next to every catalogue chat model without unloading it. The image model id has one home, `diffusion::kDiffusionModel`.
- **The speech core enforces its own rules (#911).** Only `audio::prepare_asr_input` can make an `AsrInput`, and it refuses audio over 30 s (`kAsrMaxSeconds`) instead of letting the feature extractor drop the tail. `Transcriber::transcribe(input, language, hint)` builds the forced prompt itself, keeps only the hint's last 223 tokens (Whisper's previous-text window, as in the reference decoder), and reports an unknown language or a special token in the hint as a typed `RequestError` that a caller can also check before loading a model. The `asr.flag` probe reports a clip over 30 s and records the hint instead of the prompt.
- **Discovery reports a model's bare name and its maker ([#961](https://github.com/gianlucamazza/xllama/issues/961)).** `/v1/models` and `/api/catalog` add two optional fields beside `display`: `model_name` ("LFM2.5 8B-A1B", without the packaging details `display` carries) and `maker` ("Liquid AI"). Both come from the catalogue and are absent for a model outside it. A client that tells a model its own name can use them without parsing `display`. The app itself does not use them.
- **The GenAI rebuild lane applies upstream #2300 after #2280 ([#855](https://github.com/gianlucamazza/xllama/issues/855)).** `patches/onnxruntime-genai-2300-dml-graph-capture-opt-out.patch` adds the DML provider option `"enable_graph_capture": "0"` and a non-empty DML KV placeholder for decoders without `past_present_share_buffer`. The Whisper DML export needs both, and NuGet 0.14.1 has neither. `vendor_source.prepare` takes an ordered patch list and refuses a partially patched checkout. The ORT lane is unchanged. The shipping GenAI DLL moves to that build: a new `vendor-dlls-v2` release (GenAI 0.14.1 + #2280 + #2300, sha256 `711a9538…`, beside the unchanged ORT pin) replaces the #2280-only `vendor-dlls-v1` pin, which stays published and untouched. `scripts/download-vendor-pin.sh` holds the release tag in one place. Whisper on DirectML (#884) now runs from `main`.
- **The training engine reports every stage, and a cancelled run says so.** `on_progress` fired only per optimizer batch; it now also fires when each stage starts, with the time since the job began, and the retention gate has its own stages (`retention_base`, `retention_check`), which `result.json` lists in `stages` when the gate is on. `TrainingResult::aborted`, and `aborted` in `result.json`, are set when the abort flag stopped the run. `personalize.h` gains `train_progress_fraction`, `format_train_status` and `format_train_outcome` (published, retention rejected, cancelled, publish failed, failed), host-tested, for the GUI and the LAN status to share. The app does not use them yet.
- **The console training gates cover the retention gate and the in-app flow.** `validate-console-training.sh device-train` sets `max_retention_loss_increase` to the in-app limit (1.5) and fails without the two retention readings in `result.json`. The new `inapp-train` mode drives **Train on my feedback** through autopilot (`rate`, `start_train`, `train_status`) on the one sample it rates, checks the published `personalized` model, then removes it and puts back the user's `samples.jsonl` and LocalState `manifest.json`. It refuses to start when a personalized model is already published. Both pass on Series S (2026-11-30, one run each): `device-train` on MSIX 1.12.0.2988 and `inapp-train` on 1.12.0.3073, the first build where the engine removes its working copy and the publication outcome is logged.
- **Speech-to-text ignores background noise and keeps short words (#916).** The speech check now counts a 20 ms frame only when it stands 10 dB above the clip's own background, so stationary noise at −45 or −35 dBFS no longer reaches Whisper (it wrote `[Musica]`), and the minimum of speech drops from 0.25 s to 0.1 s so a spoken "sì" is kept. Decoding applies Whisper's reference suppressions (non-speech symbols, task tokens, timestamps), which ORT GenAI does not.
- **The retention gate is measured on Series S.** The headless marker job with the gate at 1.5 passes on MSIX 1.12.0.2988 with the host readings (1.680 to 2.424, a rise of 0.744), in 491 s with a 1202 MiB peak working set; one run. `bench/results/phase10-devtrain.csv` gains the row, and its 2026-07-20 console row is marked superseded for throughput in `docs/training-architecture.md`, because its `train_tok_s` does not agree with its epoch time. The in-app flow trained through the gate on the console but did not publish its model, so its console gate has not passed.
- **On-device training no longer leaves its working copy of the base model on disk.** The engine writes `train-base-f32.gguf`, as large as the model (744 MB for SmolLM2-360M), into the job's output folder and never removed it, after a success or a failure. It is now removed as soon as the model is in memory, so it is also gone during the export, and on every failure path, including a prepare that stopped half-written. Found on a Series S: a headless run left 1.5 GB behind and the next in-app run failed in prepare on a full disk.
- **A headless console driver leaves the app as it found it.** A flag-driven run (`bench-d3d12-selftest.sh`, `bench-d3d12-fault.sh`, the GPU and disk probes, `bench-ramceil.sh`, `bench-xbox-ort.sh`, `bench-xbox-kv.sh`) replaces the app's UI process with one that exits, so the console was left on Dev Home and a LAN client of the app that had been running got no answer. `scripts/console-app-state.sh` records, before the driver stops anything, whether the app was running and whether its LAN API was on; on exit, after a success, a failure or a timeout, it starts the app again and waits for `/health` when the API was on. `deploy.sh is-running` is new. A driver that succeeded but could not restore the app exits 1.
- **A personalized model that trained but was not published is reported.** When **Train on my feedback** finished and the publish step failed, only the status bar said so: `xllama.log` had no line, and the autopilot `start_train` op returned ok because it reads `result.done`, which is the training outcome. The log now has `personalize: published` or `personalize: publish failed: <reason>`, and `start_train` fails with `trained, publish failed`. Found on a Series S whose disk was too full for the publish copy.
- **The SDK examples in `docs/sdk/` are compiled.** A block fenced ` ```cpp example ` is built and linked against the `xllama` target in the linux-test build, so an example that names a removed field or function fails CI at its Markdown line. The Quick Start and the session and routing examples are marked, and now declare every variable they use.
- **The D3D12 capability capture no longer creates queues on the backend's device ([#933](https://github.com/gianlucamazza/xllama/issues/933)).** `--capabilities` ended every selftest run under the Game designation with a hung device: the capture created a temporary COPY queue on the device the backend was using, the create returned `E_OUTOFMEMORY`, and the device was then lost. #841 had only moved the capture after the numerical cases. Creating a queue is not a query, so the capture now reads the backend's own DIRECT queue and creates nothing. The receipt is schema 3 and has no `compute_queue` or `copy_queue`; recorded schema 2 receipts stay verifiable. No chat, bench or LAN path ever created those queues.
- **The benchmark page states where each figure comes from.** On top of the d3d12 series, `docs/benchmarks-charts.html` no longer says it shows "every text model xllama has run": the intro, the configurations card (rows measured on the newest date, oldest date) and the KV-reuse card (which run, which date) are generated. The Gemma cards are generated from the selected rows and the catalogue manifest (download size in MiB) instead of hand-written sizes and a "Console ✓" chip. Each summary row names its `catalogue` entry, the generator refuses one whose GGUF is not the measured quant, and rows outside the catalogue say so. No measurement changed.
- **A headless probe records why the platform refuses a COPY command queue (#941).** `d3d12queues.flag` runs one named sequence of D3D12 command-queue creations and releases per launch, on a device of its own, with no GGML backend and no model: `copy-only`, `copy-first`, `default-order` (the old capability capture's order), `compute-held`, `third-direct` and `third-compute`. Each step records the `CreateCommandQueue` result, `GetDeviceRemovedReason` and the DXGI local budget and usage in `d3d12queues-result.json`. `scripts/bench-d3d12-queues.sh` runs the six sequences and `scripts/verify-d3d12-queues.py` classifies the receipts as `H1_type`, `H2_count`, `H3_order`, `H4_memory_or_other`, `copy_available` or `inconclusive`. The hypotheses and the decision rule are preregistered in [gguf-gpu-decode.md](docs/gguf-gpu-decode.md#console-queue-probe-d3d12queuesflag); no console run is recorded yet. The probe is absent from the Store SKU.
- **Whisper transcripts have no leading space, and the speech-to-text contract is aligned with the code (#555, ADR 0016).** `asr::Transcriber` trims the text's outer whitespace (Whisper's first token carries a space, so every transcript began with one); the `linux-ort` real-model test checks it. The planned `POST /v1/audio/transcriptions` contract now matches the core and the catalogue: `language` is required (no auto-detection and no console speech-language setting yet) and takes the 99 Whisper codes, not "ISO 639-1"; `prompt` holds no special tokens and only its last 223 tokens are used, as in Whisper's reference decoder; a model with another role is 400 like chat, 404 only when not downloaded; the example uses the catalogue id `whisper-base-cpu-fp32`. ADR 0016 and model-matrix G2 give the catalogue asset's peak (666 MiB, merged weights, #893) instead of the external-data export's 551 MiB, and say that the DirectML measurement used a GenAI DLL `main` does not ship (#855). Follow-ups: #911, #912, #913.
- **DeepSeek-R1 chat format (#903).** Models whose name says `deepseek-r1` (the R1 distills, such as DeepSeek-R1-Distill-Qwen-1.5B) get DeepSeek's own template instead of falling back to ChatML. The template uses `<｜User｜>` / `<｜Assistant｜>`, ends assistant turns with `<｜end▁of▁sentence｜>` and opens `<think>` in the generation prompt. A system text is merged into the first user turn, as the model card asks. They count as reasoning models: the `<think>` block is split off the reply. The model itself is not in the catalogue; it is on the ladder in #903.
- **A training job with `n_ctx_train` that is not a multiple of 256 is refused at validation.** llama.cpp rounds the context up to a multiple of 256, and the epoch loop then read past the dataset built for the smaller window: a `partial_ft` job with `n_ctx_train: 64` aborted in `ggml_opt_dataset_get_batch_host`. The validator accepted 64 to 4096; it now accepts multiples of 256 from 256 to 4096.
- **On-device training can refuse a model that drifted from its base.** A `partial_ft` job takes `max_retention_loss_increase` (nats per token, 0 = off). The base model answers six fixed prompts before training; the engine reads the loss on that text before the first epoch and after the last, and a rise above the limit fails the job with no `merged.gguf`. `result.json` gains `retention_loss_base` and `retention_loss_trained`. **Train on my feedback** always sets the limit (1.5), so a run above it no longer replaces the `personalized` model; before this, any run that finished was published. The limit sits between the in-app recipe and the same jobs at ten times the learning rate in four host runs on SmolLM2-360M; the gate is not measured on a console yet. `build_personalize_job` no longer has its own `n_ctx_train` floor of 32: the job validator's range of 64 to 4096 is the only one.
- **Whisper transcribes correctly on DirectML (#884).** Three reviewed model rewrites make the GenAI 0.14.1 Whisper DML export run on Series S. `scripts/dml_mha_rewrite.py` gives cross-attention 3D key/value, because the DML EP's MultiHeadAttention reads a 4D key as past and fails session creation. It also gives self-attention an explicit causal bias, because the DML EP ignores `unidirectional=1` and ran the prefill non-causally. `scripts/fp32_logits.py` makes the decoder emit fp32 logits, because GenAI misreads fp16 logits with an odd vocabulary on DML (#898). Transcripts match the CPU export word for word (WER 6.62 %), but DML is slower (median RTF 0.152 against 0.094), so whisper-base stays on CPU (ADR 0016). Italian WER on whisper-base is 26.8 % (#555).
- **A chat after a D3D12 failure runs on the CPU instead of failing every turn (#714).** When a GPU submission fails or times out, the d3d12 backend switches itself off for the process. A model loaded with GPU layers then refused every request with `reload the model on CPU`, and nothing reloaded it: the session hub found the resident session identical to the request and returned it again. The hub now treats a session whose backend is disabled as not reusable, releases it, and loads the model again, which places it on the CPU. The GUI and the LAN API share the rule (`reusable_load`, ADR 0007). While the stalled GPU work is still outstanding its buffers stay allocated; what that costs the reload in memory is not measured yet (#882).
- **Whisper base is in the catalogue as a speech-to-text model (#555, ADR 0016).** `whisper-base-cpu-fp32` (Apache-2.0, 379 MiB) is published on `models-v1` with its LICENSE and NOTICE. Its role `transcription` keeps it out of the chat picker, the chat routes (400 on `/v1/chat/completions`) and the chat fields of `/v1/models` and `/api/catalog`: `role_is_chat()` in `routing_policy.h` is now the one check for all of them. The `build (linux-ort)` CI job downloads it and checks the transcription of a LibriSpeech clip (`tests/fixtures/asr`, CC BY 4.0) word for word. `merge_onnx_external_data.py` merges every graph of an export (Whisper has an encoder and a decoder), `package-catalogue-ort-model.sh` stages any GenAI export, and onnx is pinned for their test. The `/v1/audio/transcriptions` route is still planned.
- **Shared speech-to-text core (#555, ADR 0016).** `include/xllama/audio_pcm.h` reads a WAV (untrusted input checked chunk by chunk), converts it to 16 kHz mono with a windowed-sinc resampler, and checks its energy so silence never reaches Whisper. `include/xllama/asr.h` holds `asr::Transcriber`, which accepts only that prepared audio, decodes only the generated tokens (a vocabulary hint no longer leads the text) and refuses special tokens in a hint. The `asr.flag` probe uses both: inputs `asr_language.txt` and `asr_hint.txt` replace `asr_prompt.txt` (`probe-asr.sh --language`, `--hint`), and each run records `convert_ms`, which the scorer adds to the RTF wall time.
- **A split GGUF opens from its first shard.** A model directory holding `<prefix>-NNNNN-of-MMMMM.gguf` files loaded whichever `*.gguf` the file system listed first, and llama.cpp loads a split set only from shard 1, so the load could fail on one run and work on the next. `first_gguf_in_dir` now ranks a whole file or shard 1 first, then a later shard, then an adapter-looking name, with ties broken by name (#883, part of #722).
- **The llama.cpp text bench tokenises its templated prompt with special tokens (#862).** A `bench.flag` run rendered the prompt with the chat template and then tokenised the markers as plain text, so the measured prompt was not the one a chat sends. Rows recorded after this change carry `-proto2` in `host`; `scripts/generate-benchmark-summary.py` refuses a selector whose rows span both protocols ([bench protocol](bench/README.md#bench-protocol), #872).
- **The bench CSV records D3D12 dispatches and submissions per phase ([#833](https://github.com/gianlucamazza/xllama/issues/833)).** Four columns are appended: `d3d12_prefill_dispatches`, `d3d12_prefill_submissions`, `d3d12_decode_dispatches` and `d3d12_decode_submissions`. They carry the counters that were only logged as `d3d12-phase` lines, so a submission count can be paired with the tok/s of the same row. The cells are empty, never 0, when D3D12 did not run. `validate-benchmark.py` accepts the new schema (v4) and the three older ones. `bench-xbox-ort.sh` refuses a 22-field row from an older package.
- **A model switched during a LAN request is still pre-loaded.** The background pre-load found the compute permit busy, did nothing and logged nothing, so the status said Ready and the first Run paid the whole model load. The pre-load now logs the skip to `xllama.log` and runs when the request releases the permit, with no user action (#850).
- **The log says why a generation was aborted (#826).** A request the LAN API ended because its client left showed llama.cpp's `failed to compute graph, compute status: 1` and `failed to decode, ret = 2`, followed by `backend aborted batch`, which read as a backend failure. The xllama line is now `session generate: aborted (client disconnected)`, `aborted (user stop)` for Stop in the app, or `aborted (stall watchdog): …`, and `error_msg` carries the same text. An abort status that nobody requested, and a compute failure, keep a failure line with the status (`backend failure (llama_decode rc=-3: ggml status FAILED, …)`). `validate-api.sh disconnect` requires the disconnect line.
Entries for the next release are in [`changelog.d/`](changelog.d/README.md), one file per change.

## [1.12.0]

User-facing notes: [docs/releases/v1.12.0.md](docs/releases/v1.12.0.md).

- **Gemma 4 E2B keeps its reasoning apart from the answer (#671).** `gemma4-e2b` is rendered with the checkpoint's own chat template, and its thought channel goes to `reasoning_content` in buffered and streamed replies, in usage accounting and in the tool-transcript fallback, instead of appearing in the answer. Reasoning control applies to the verified E2B catalogue entry or its exact file name; other Gemma templates keep their own capability (#747).
- **A failed chat turn says why and gives the message back.** The status line showed a bare `! Error` and the reason sat cut off in the dimmed footer. It now gives an actionable line, for example `Message too long for this model — shorten it, or lower Max new tokens in Settings`, wraps up to three lines, and puts the unanswered message back in the prompt box so it can be edited and sent without retyping it or recording it twice (#836).
- **Settings and Image stay open on an invalid port or seed.** Save checked the LAN API port only after the dialog had closed and applied the other changes, and a bad image seed closed the dialog and lost the prompt. Both dialogs now refuse the value in place with a red message under the field and keep focus on it, and the message clears as soon as the value is valid (#837).
- **Text fields put the caret at the end when they get pad focus,** so typed text is appended instead of inserted before the existing value (#847).
- **History works with the pad.** A on a row opens the chat, and X deletes that one chat after the usual confirmation; the per-row ✕ button could not be reached with the D-pad (#848).
- **Run retries a failed chat-model setup.** A failed first-launch download, USB copy or missing model left no way out except restarting the app. The status now ends with `Press Run to try again.`, Run stays enabled, and pressing it runs the model setup again without touching the prompt (#835).
- **The LAN API panel clears its red error once a later request succeeds.** An old failure stayed on the home screen for ten minutes as if it were current; the failure count keeps the history (#849).
- **Switching models no longer freezes the app while the LAN API or a model load holds the session.** The old model is released on its own thread instead of waiting for the session lock on the UI thread (#828).
- On Xbox the TV-safe inset is applied once. The page margin was added on top of the shell's own safe area, so about a fifth of the width went to borders; chat text gets about 10% more width and two more lines (#832).
- Buffered `/api/embed`, `/api/embeddings` and `/v1/embeddings` replies, including their errors, release the session and the compute slot before the response is sent, as chat replies do since #727 (#745).
- **GGML D3D12 keeps its resources alive until the GPU has finished with them (#714).** Weight transfers and graph operands are retained until same-queue retirement or a confirmed device removal. A rejected signal or a five-second stall disables further backend work, and the affected load, LoRA, decode or encode result is rejected instead of returning stale data (#767, #770). Recovery on the console under memory pressure is still unmeasured.
- The D3D12 selftest builds its quantized weights in bounded chunks, so it completes under the App designation's memory limit, and a removed device logs its `GetDeviceRemovedReason` once (#825). A fresh selftest is bound to its declared Xbox SKU, and its throughput floors apply only under Game (#761, #802).

- The D3D12 bias ADD selftest accepts, per float, the ggml-cpu result or its DAZ+FTZ form, and records which one held (`match=exact` or `match=ftz`). The Series S GPU flushes fp32 subnormals to zero despite `fp32-denorm-mode=preserve`, so the #757 case with `denorm_min` inputs failed there. Any other difference, and any write to the view padding, still fails (#757).
- **Headless Whisper ASR probe (`asr.flag`, #555).** `run_asr_probe` loads a GenAI-format Whisper export (built by the `onnxruntime-genai` 0.14.1 model builder) from `LocalState\models\<asr_model.txt>`, transcribes `asr-clip<N>.wav` from memory through `OgaLoadAudiosFromBuffers` and writes `asr-result.json`: load time, per-run process and generate times, transcript, working-set and GPU peaks. `scripts/probe-asr.sh` uploads the export and clips, runs it and scores the result with `scripts/score-asr-probe.py` (RTF from the host WAV durations, WER against optional references). It is a measurement probe for card H16.6a, not a product surface: no catalogue entry, no UI.
- **GGML D3D12 declines a device below shader model 6.4 before creating any pipeline ([#796](https://github.com/gianlucamazza/xllama/issues/796)).** Every kernel is `cs_6_4` and uses `dot4add_i8packed`, but only cache-coherent UMA was checked, so a lower device was selected and failed at pipeline creation. The device is now declined with `d3d12: backend unavailable: adapter shader model <m> is below 6.4`, and GGUF runs on the CPU as for a non-UMA device. The query starts at 6.9 and steps down while the runtime answers `E_INVALIDARG`, so an older runtime is not mistaken for an older device. The gpugemv dot4 probe uses the same check (`d3d12_shader_model.h`).
- The D3D12 selftest captures device capabilities after its numerical cases. The capture creates temporary COMPUTE and COPY queues on the backend's device; on the Series S a failed COPY creation was followed by a removed device, which failed every case of a run. Each queue in the receipt (schema 2) now records the device-removed reason read right after it.
- **Saves are flushed through the rename, so a power loss cannot undo a completed save.** Chat history, personalized model publication, KV snapshots, model rollback and generated images used to be replaced with a rename whose directory update could still be cached when the save reported success. On Windows the replace is now a write-through `MoveFileExW` that never falls back to copy and delete; on Linux the parent directory is flushed after the rename. A failed flush is reported as a failed save. A model rollback no longer deletes the current file before moving the previous one into place.
- `bench/configs/settings-modern.json` now holds only the settings it changes: routing Auto and the TAESD decoder. Copying it no longer pins the four sampling values as your own, so each model keeps its catalogue sampling. `xllama-cli --help` prints its defaults from the same constants the engine uses.
- The console scripts honour `WDP_PORT` for the Device Portal. `scripts/wdp-curl-auth.sh` builds the URL in `wdp_base_url` (default port 11443), and `check-coherence.py` fails when a script writes the port itself.
- LAN harnesses honour `API_PORT` for the console URL: `eval-xbox-models.sh`, `measure-nctx-sweep.sh`, `measure-diffusion-coexistence.sh`, `measure-api-ttfb.py` (default `--port`) and the private-evidence `console_test.py` used to build it with 11434. The default port (`kDefaultApiPort`, now in `include/xllama/api_port.h`) and the client-gone recovery limit (`kClientGoneRecoveryLimit`, 30 s, in `include/xllama/sse.h`) are read from the headers by `scripts/lan_api_defaults.py`, and `check-coherence.py` fails when the Store manifest Identity differs from `AppxManifest.xml`.
- Developer knob, off by default: `d3d12-prefill-columns.txt` = `4` brings back the four-column D3D12 prefill kernels with a rebuilt Q4_0 shader that reads each activation block once (#778). On the Series S it passes the per-dispatch diagnostic and the 36 tail cases of the selftest; the throughput campaign is not run, and the default path is unchanged.
- GGML D3D12 waits for pending writes through overlapping mapped tensors before reusing a quantized activation. The bias selftest checks both projections, the in-place write and a fresh graph after a CPU edit ([#753](https://github.com/gianlucamazza/xllama/issues/753)).
- **One malformed catalogue entry no longer hides the whole catalogue.** A field of the wrong type in `manifest.json` (or its LocalState override) made the WinRT parser throw, so the console listed no models at all. The catalogue is now parsed in the portable core (`catalogue.h`): an entry that breaks the schema, such as a string `n_ctx`, a negative or fractional count or a string `lora_scale`, is skipped with a `[catalogue] skip <name>: <reason>` log line and the other entries still load. A file that cannot be parsed, from a syntax error or a number beyond the range of a double, still loads no entries, and now logs `[catalogue] skip catalogue: cannot be parsed: <reason>` instead of failing silently. The shipped manifest is parsed field by field in the host tests, and UTF-8 conversion now replaces invalid input with U+FFFD on every platform.
- **A wrong-typed chat field is refused before compute admission (#665).** `model`, `max_tokens`, `max_completion_tokens`, the sampling numbers, `options.num_ctx` and `stop` with the wrong JSON type used to wait behind inference and then fail as a generic `malformed request body`. They now get HTTP 400 naming the field before admission. A `stop` that is a number, or an array holding non-strings, is refused instead of ignored. A `null` value counts as absent, so `"max_tokens": null` takes the default reply limit.
- LAN chat replies are built in the portable core (`api_chat_wire.h`) instead of WinRT `JsonObject`, and host-tested on both wires. Counts, timestamps and durations are written as JSON integers, and every chunk of one OpenAI stream carries the same `created`, as OpenAI does. The fields and their meaning are unchanged.
- `/v1/chat/completions` accepts `"stream": null` as `false`, as the OpenAI API does; it was refused with `'stream' must be boolean`. The remaining chat request fields (`stream`, `stream_options`, `response_format` and the refused OpenAI generation fields) are now read in the host-tested core, so the chat route no longer parses the body with WinRT.
- **A stop sequence that ends inside a token now stops the reply.** Both backends only matched a stop at the end of the text after each token, so a client stop such as `" bl"` never fired on a model that emits `" blue"` as one token, and a stop followed by more text in the same piece was missed. The decode loops and the LAN stream filter now match a stop anywhere in the new text and end the reply where it begins. Found by the new ORT session test on Linux.
- The Linux build compiles C++17 on every compiler. CMake now pins the standard (required, no GNU extensions), as the UWP projects already do; before, GCC 16's gnu++20 default deprecated `std::filesystem::u8path` and the `linux-test` preset failed with `-Werror`.
- **A chat that could not be deleted stays in the history (#746).** Delete and Clear all dropped a conversation from the list even when its file could not be removed, reported success, and the chat came back on the next launch. The list now shows only what was really removed. A conversation still on disk stays listed with its KV snapshot, and the status bar says the deletion failed. When the file was removed but the history index could not be updated, the status says the update is pending and the next launch finishes it (#749).

## [1.11.1]

User-facing notes: [docs/releases/v1.11.1.md](docs/releases/v1.11.1.md).

- **Chat can reply with existing and newly personalized short-context GGUFs (#762).** The console and LAN API fit the reply to the context declared by the trained model. Existing personalizations work without retraining.
- OpenAI chat rejects unsupported choice counts, log probabilities and presence/frequency penalties before compute admission. The HTTP 400 response names the field (#665). OpenAI and Ollama generation also reject explicit reasoning-token budgets pending #680.
- **A long chat on a hybrid model continues as if it had started fresh after a context shift (#723).** LFM2, LFM2.5 and Granite-4.0-H keep part of their history in a recurrent state that trimming the attention cache does not erase. After a shift, the evicted turns could still steer the reply. The session now rebuilds that state from the surviving tokens. It restores a prefix checkpoint when one covers the pinned prompt, and otherwise starts from the beginning. Attention-only models still shift in place.
  - The rebuild costs prefill time once per shift. On Series S with `lfm25-350m`, the turn that shifted took 3.1 s of prefill instead of about 0.3 s ([#724 receipt](https://github.com/gianlucamazza/xllama/pull/724#issuecomment-7237991766)). Repeated shifts are measured in #725.
  - On the Granite-4.0-H Q3_K_S checkpoint, the shifted and the fresh session now give the same continuation on the same 42 surviving tokens (#713).
- **An interrupted save no longer corrupts a chat (#726).** Conversations and the chat index were rewritten in place and write errors were ignored, so a suspend or a full disk during a save could leave invalid JSON and lose the conversation already stored. Saves now write a sibling file, check every write and the close, and replace the old file only on success. On restart the index is reconciled with the conversations on disk (#732).
- **A damaged chat index no longer stops every later save (#726).** An index that could be read but held invalid JSON or entries made every save fail until the file was removed by hand. It is now rebuilt from the conversation files, which remain the record. A conversation that cannot be decoded during recovery keeps its marker and previous index entry without blocking other saves. Chat and personalization files are also flushed to storage before they replace the old file, so a power loss cannot leave an empty file in their place (#781).
- **Publishing a personalized model keeps your other local catalogue entries (#731).** Publishing replaced LocalState `manifest.json` with a document holding only the `personalized` entry. The other overrides are now kept, the write is checked, and an interrupted publication can be rolled back on restart (#732).
- **A finished LAN reply no longer keeps the console busy (#727).** A non-streamed reply held the compute permit and the session lock until the client had received the whole body, so a slow client kept the app and other requests at busy after generation had ended. Both are now released once generation and parsing finish; the connection keeps its own slot until delivery ends (#733).
- **A model update checks the space it really needs (#728).** The free-space check counted the download, but the old model's backup and the new file can coexist during replacement. The plan now counts that peak before the first request (#734).
- **A USB import is Ready only when the copied files match the catalogue (#729).** An import could be marked complete without checking the files, so an incomplete or truncated folder failed only when it loaded. The source is now checked against the catalogue's file list, including nested files, before the copy, and each copied file must have its catalogue size and, where the catalogue pins one, its SHA-256. A missing or mismatched file is named and the import stays unavailable until a retry succeeds (#735, #782).
- **An image is returned only when it was written completely (#730).** A failed close could leave a truncated PNG that the API still returned with HTTP 200. The PNG is now published only after flush, close and a length check, and a failure is reported as the job's error (#736).
- **Memory admission counts what a new context really allocates.** Opening an embedding context next to a resident model charged the model's device weights twice, and large size sums could wrap and admit an impossible allocation (#698). When a q8_0 KV allocation fails, the default-precision retry is admitted against the same limits before it allocates (#711).
- **Smaller fixes.**
  - Restoring a hybrid KV snapshot no longer holds two copies of the recurrent checkpoint at once (#717).
  - Prompt lookup reuses the token history in place instead of copying it on every attempt (#712).
  - Bench `load_ms` now measures only the model-open call; earlier rows also included the first evaluated batch (#708).
  - A D3D12 profile with unavailable timestamp queries now counts the untimed dispatches instead of looking complete (#716).
- GGUF session admission now includes CPU-mapped D3D12 compute buffers in the GPU memory estimate. Loads and new contexts that exceed the local GPU budget are refused before allocation.

## [1.11.0]

User-facing notes: [docs/releases/v1.11.0.md](docs/releases/v1.11.0.md).

- **A replayed tool call renders before its result on LFM templates that drop `tool_calls` (#664).** Some LFM2/LFM2.5 chat templates print an assistant message's `content` and never its `tool_calls`: llama.cpp's `LFM2.5-Instruct.jinja` and `LFM2-8B-A1B.jinja`, and the catalogue's `lfm2-2.6b` GGUF. A tool transcript sent back to `/v1/chat/completions` therefore showed the tool result with no call before it. For those templates xllama now writes the call into the assistant turn in the model's own syntax, `<|tool_call_start|>[get_weather(city='Rome', days=1)]<|tool_call_end|>`, as the LFM2.5 GGUF templates that do render calls write it, and the LFM2 parser reads it back to the same call. Arguments that are not a JSON object are HTTP 400 on those templates. Templates that render `tool_calls` themselves, including the `lfm25-*` catalogue GGUFs, are unchanged.
- **A decode failure is reported as one (#678).** A non-zero `llama_decode` return was dropped: the loop kept the token, and the Session, the CLI and the LAN API reported success, so a client could get a truncated reply marked complete, and a failed speculative check could retry on half-updated state. Prefill, generation, speculative verification and replacement now carry the return and the reason they ended. On failure the outstanding work is drained, resident cells, history, sampler and snapshots are cleared, and the KV epoch advances. A buffered reply is HTTP 500, an OpenAI stream ends with an error event and `[DONE]`, and a native Ollama stream ends with an error line and no `done:true`.
- **The app keeps a failed or cut-off reply visibly incomplete (#679).** A failed continuation was retried with no tokens decoded, so a real engine failure could vanish into a second request, and visible text was saved as a complete reply that could be rated. A continuation whose precondition fails before generation now replays the full prompt once; an engine error reaches the screen even on the first step; a partial reply keeps its text but is not offered for feedback or KV reuse; and a late Cancel no longer relabels a fatal decode as voluntary.
- **A stream error is one terminal write (#677).** The error, `[DONE]` (OpenAI) and the chunk terminator now leave in a single write after the keepalive stops, so a heartbeat can no longer land between a native Ollama error line and the end of the stream.
- **Package provenance can be checked (#637).** Every main build of the unified MSIX now carries a GitHub artifact attestation, and main builds no longer cancel each other, so each one is attested. `docs/install-release.md` shows `gh attestation verify` for a release package.
- **Smaller fixes.** A catalogue LoRA path is joined with the platform's separator (#627). A compute or connection permit whose bookkeeping allocation fails is released exactly once instead of twice (#629).
- **A tool proposal reasons only when the model does (#655).** Every tool request rendered its template with `enable_thinking` on, so a model that `/v1/models` reports as `reasoning: false`, and that plain chat answers without reasoning, still reasoned on every tool turn. On a Series S, qwen3-4b spent 10611 of 10913 generated tokens reasoning over 21 agent tasks, and 14 replies came back empty with `finish_reason` `length`. The tool path now takes the same decision as plain chat and `/v1/models` (`model_is_thinking`, `include/xllama/chat_prompt.h`): Qwen3, MiniCPM5 and SmolLM3 models that do not think get their template's empty think block; thinking models keep reasoning; templates without a thinking switch render as before.
- **LFM2.5 8B-A1B opens with an 8192-token context (#649).** The catalogue gave it the default 2048, and an agent prompt with a few tools (1700–1900 tokens) left no room for the reply. On Series S the 8192 window peaks at 3647 MB against the 4864 MB ceiling, because only six of its 24 layers hold KV (`bench/results/2026-11-27-lfm25-8b-nctx/`). A long prompt still costs its prefill, about 60 tokens/s.

- **Reasoning can be switched per request (#648).** A thinking model always reasoned and a hybrid one never did, so an agent prompt near `n_ctx` on a model that reasons spent the reply budget on reasoning (`finish_reason` `length`, empty `content`), and a client had no way to ask for less. A chat request may now send OpenAI `reasoning_effort` (`"none"` off; `"low"`, `"medium"`, `"high"` on, the level itself not modelled) or `chat_template_kwargs.enable_thinking`, and Ollama `think` maps onto them. One decision (`decide_reasoning`, `include/xllama/reasoning_control.h`) gives the effective value, which plain chat renders as the template's thinking or no-think path and a tool proposal passes as `enable_thinking`. It switches where the template has both paths (Qwen3 and Qwen3.5 hybrids, MiniCPM5, SmolLM3); a value that would turn off a thinking-only model (LFM2.5 Thinking, `lfm25-8b-a1b`) or turn on a model without reasoning is 400 `reasoning_control_unsupported`, as are an unknown value, a conflicting pair and any other `chat_template_kwargs` key, all before compute admission. Each `/v1/models` entry reports `capabilities.reasoning_control` and `/health` lists `reasoning_control`. `validate-api.sh chat` checks both sides on a console. The `api` contract stays 1.
- **Ollama `keep_alive`, `/api/ps`, and a reduced context per request; the console app keeps its model.** An Ollama client could not preload, expire or unload the model it used, or see what was resident. `/api/chat` and `/api/generate` now honour `keep_alive` and `GET /api/ps` lists the resident model, under one rule (`include/xllama/session_residency.h`): the session hub records whether the console app or the LAN API loaded or last used the model, and only a model the API loaded, and the GUI has not used since, takes a finite lease or `keep_alive: 0`. A GUI turn or preload on that model cancels its lease (a GUI model selection releases the session, as before); `keep_alive: 0` on the console app's model is HTTP 409 `model is in use by the console app`, and `/api/ps` shows the `owner`. Unlike Ollama, an omitted `keep_alive` never expires: the model stays resident, as before. `options.num_ctx` (native, and an xllama extension on `/v1/chat/completions`) loads a chat model with a smaller context, from 32 to its catalogue `n_ctx`, checked before compute admission; a different context reloads the model, so clients that alternate contexts reload each other. Without an explicit limit a reduced context gets half its size as the reply limit. The embedding routes share the `num_ctx` check, so their out-of-range message now reads `options.num_ctx must be between 32 and <n_ctx>`. `/health` lists `ollama_keep_alive` and `chat_context`. The `api` contract stays 1.
- **Native Ollama `/api/chat` and `/api/generate`.** An Ollama client could list models (`/api/tags`), pull and embed, but had to switch to the OpenAI route to chat. The LAN API now serves both native routes on GGUF models: NDJSON streaming by default, one JSON object with `stream: false`, Ollama's final counts and durations, reasoning as `thinking`, and tool proposals whose arguments are objects, with a tool result replayable without `tools`. The native body is translated into the same chat request `/v1/chat/completions` serves (`include/xllama/api_ollama.h`), so the template, budget, sampling and stops stay one path. Everything is checked before compute admission: an option xllama cannot apply, `format`, `images`, `raw` and the other unsupported fields are HTTP 400, never ignored. `think` maps onto per-request reasoning control (#648). An ONNX model is 400 on these routes and stays on `/v1/chat/completions`. `/health` lists `ollama_chat`, and each `/v1/models` entry reports `capabilities.ollama_chat`. `validate-api.sh compat` checks the routes on a console. The `api` contract stays 1.
- **Chat accepts the `developer` role and text-part content.** Current OpenAI SDKs send the system prompt as role `developer` and may send content as an array of `{type:"text",text}` parts. Plain chat read only a string `content` and ignored `developer`, so the instructions were dropped and an array body failed as `malformed request body`. `/v1/chat/completions` now reads `developer` as a system message on plain chat and tool proposals, and plain chat joins text parts as the tool path already did. An image or other non-text part is HTTP 400 `unsupported message content`, and so is a message without a string `role`. Both paths share one parser (`include/xllama/tool_request.h`); the `api` contract stays 1.
- **`xllama-cli` refuses malformed numbers.** `atoi`/`atof` turned `64typo` into 64 and `abc` into 0, so a typo ran with a value nobody chose. Numeric options now need the whole text to parse, and a bad one exits before dispatch, naming the option. The sampling options take the LAN API's bounds (`--temp` 0–2, `--top-p` 0–1, `--top-k` ≥ 0, `--repetition-penalty` 0–2): `--temp -1` and `--top-k -1` are refused; use `--temp 0` for greedy and `--top-k 0` for no cutoff. The `--seed` help now says `-1` is random, as it always was.
- **`validate-console.sh` leaves the console's settings and app as it found them (#645).** The `settings` gate seeded its own `settings.json` and saved test values (system prompt, sampling overrides, `kv_reuse`, `diffuse_taesd_vae`, model), and the other gates' `set_model` / `set_sampling` ops saved theirs, without keeping the user's file. Every run also ended with the app closed, so the LAN API stayed down until someone relaunched it.
  - Before the first gate, the script saves the user's `settings.json`, or notes that there was none. On exit (pass, fail or interrupt) it puts the file back, or deletes the gates' copy, after a verified stop. A restore that fails fails the run and keeps the copy. Gates inside `all` see each other's settings as before.
  - When the app was running before the first gate, the script relaunches it on exit. `cleanup` does neither.
  - `tests/test_console_settings_restore.py` covers both against a stubbed Device Portal.
- **LFM2.5 1.2B Instruct and 8B-A1B use their model cards' sampling values.** The 1.2B gets temperature 0.1, top_k 50 and repetition penalty 1.05; the 8B gets 0.2, 80 and 1.05. They come from Liquid AI's cards and apply wherever the user or the request does not set a value. A paired eval on Series S found no regression and no measured gain against the global defaults (`bench/results/2026-11-27-lfm25-card-sampling/`). On the console, the Temperature these two models start from changes from 0.8 to the card's value unless the user had set one.
- **A model's sampling defaults live in the catalogue.** Sampling defaults were global, the same for every model, so a client that wanted a model card's values had to keep its own table, and the console app and each client disagreed.
  - A catalogue entry may carry a `sampling` object (`temperature`, `top_p`, `top_k`, `repetition_penalty`). The layers apply in one order: global defaults, then the model, then the user, then the request (`include/xllama/model_sampling.h`).
  - A LAN API chat request that omits a field gets the model's value. `/v1/models` reports each chat model's `sampling` with a `source` per field, and `/health` lists the `model_sampling` capability.
  - No entry sets values yet, so replies are unchanged. A model gets values only after a measured console run.
- **Settings keeps only the sampling values you chose.** settings.json stored all four sampling values whatever the user did, so the app could not tell a chosen value from an untouched default, and a model's own values could never apply.
  - An unset value follows the model's catalogue values, then the global default, the same order the LAN API uses (`include/xllama/model_sampling.h`). The file records `"schema": 2`.
  - The Settings dialog shows each value's source (default, model's value, your value) and a **Use the model's sampling values** button. Picking another model updates the values you did not set.
  - An older settings.json keeps any value you had changed. A value equal to the old default is read as unset, so it follows the model.
- **LFM2/LFM2.5 tool calls: two upstream parser fixes backported (#610).** `patches/0006` (llama.cpp #31937): a pythonic call with a raw newline or tab inside a string argument no longer fails to parse. `patches/0007` (llama.cpp #32164, adapted): with `tool_choice` `auto`, a call to a tool the request did not declare comes back as that call instead of being forced onto a declared tool or returned as text; `required` and a named choice still only produce calls to offered tools. `/health` `runtime.patches` lists both.
- **Chat refuses a `response_format` it cannot honour.** An explicit `json_object` or `json_schema` was ignored, so a client asking for structured output got free text with 200. It is now HTTP 400 `unsupported_response_format` (`error.param` `response_format`), before compute admission. `null`, `{"type":"text"}` and an absent field are plain chat as before. `/health` lists `"response_formats":["text"]` so a client can check first; the `api` contract stays 1.
- **`GET /api/catalog` lists the models a client can download (#658).** `/v1/models` lists only what is installed, so a client that wanted to suggest a download kept its own copy of the catalogue, and that copy drifted (ids, display names, `n_ctx`, `sampling`). The new route returns the package's trusted catalogue, the list `/api/pull` downloads from, without withdrawn ids or diffusion assets. Each entry has `id`, `display`, `kind`, `role`, `n_ctx`, `size_bytes`, `installed`, `pullable`, `sampling` (chat models, with a `source` per field) and the `reasoning` and `embedding` capabilities. `pullable` is the check `/api/pull` makes, Store signature rule included. `/v1/models` is unchanged and still means servable. `/health` lists the `catalog` capability; the `api` contract stays 1.
- **Streamed chat honours `stream_options.include_usage`.** OpenAI SDKs ask for usage this way; xllama always put it on the finish chunk. With `include_usage: true` every chunk carries `"usage": null` and a last chunk with `"choices": []` carries the totals; `false` leaves usage out. Without the option the layout is unchanged. Other `stream_options` keys are ignored; a non-boolean `include_usage`, or `stream_options` without `stream: true`, is HTTP 400 with `error.param` `stream_options`, checked before compute admission like `response_format`.

## [1.10.0]

User-facing notes: [docs/releases/v1.10.0.md](docs/releases/v1.10.0.md).

- **HellaSwag scoring checked against an independent implementation (#608).** `bench/results/2026-11-27-hellaswag-anchor/` scores the first 2000 validation tasks of `LFM2.5-350M` and compares arms item by item (McNemar). `scripts/hellaswag_token_mean.py` applies `llama-perplexity`'s rule with transformers: the mean log-probability per token past the prefix the four endings share. On the same text and weights it reaches the same outcome as `llama-perplexity` on 1995 of 2000 items (42.25 % against 42.10 %, p = 0.37). With the same implementation, lm-eval's prompts score 0.90 points higher (p = 0.04), most of the 1.05-point gap between the two setups. The catalogue QAD Q4_0 scores like BF16 (−0.30, p = 0.70). A dataset in a standard spec can now be the first `lines` lines of a published file, cut by `--fetch` before the sha256 check. The standard campaign's README now names the metric correctly: per token, not summed.
- **A new conversation with the same long prefix reuses it on hybrid models (#601).** LFM2 and Granite-4.0-H kept one prefix checkpoint, a few tokens before the end of the last prefill. A prompt that shared only part of the prefix cleared the cache and prefilled from scratch: a new conversation with the same system prompt and tools, a client changing its tools, a re-rendered turn that diverged early. Over 114 API requests of an agent run, `cached_tokens` was 0 on every one.
  - A long prefill now also captures checkpoints on a grid: every 512 tokens to 2048, then doubling. The grid is aligned to the 512 ubatch, so the prefill computes the same thing.
  - The planner restores the longest checkpoint the new prompt shares.
  - Grid checkpoints are held within 32 MiB together. Every point fits on LFM2, at a few hundred KiB each; none fits on Granite-4.0-H-Tiny, at 55 MiB, which keeps only the head, as before.
  - The KV file trailer still carries one checkpoint, the longest, so the format is unchanged.
- **`deploy.sh` does not reinstall a version that is already installed (#603).** Installing in place a package version that is already installed leaves the LAN API port dropping every connection while the app logs `api: listening`. On Series S one such install is enough, whether the app was stopped first or not. Restarting the app does not help; a newer revision does. `deploy.sh <package.msix>` now reads Name and Version from the package's manifest. When that version is already registered it skips the install and says why. `--force-reinstall` installs it anyway, and reproduces the fault. The runbook and `docs/api-endpoint.md` troubleshooting describe the symptom and the fix.
- **The LAN API accepts `top_k` and `repetition_penalty` on chat requests (#609).** A client could not apply a model card's sampling settings: only `temperature`, `top_p` and `seed` were read, and a `top_k` was dropped silently. Both are validated before the model loads, like the other numbers (`top_k` a whole number ≥ 0, `repetition_penalty` 0–2, `repeat_penalty` accepted as llama.cpp's spelling), and reach the sampler on llama.cpp and ORT GenAI alike. One table (`include/xllama/api_sampling.h`) is what a request is checked against and what `/health` now reports as `sampling`, so a client sends only the fields the build accepts. An absent field keeps the defaults in `sampling.h`.
- **`/health` names the llama.cpp pin and its patches (#611).** A client debugging tool calls or reasoning could not tell which upstream fixes the build it talked to carried. `/health` gains `runtime`: `llama_cpp` (the llama.cpp commit; not llama.cpp's build number, which reads 1 in CI's shallow submodule checkout) and `patches` (`include/xllama/llama_patches.h`, which a test keeps equal to `patches/0*.patch`). A new key, so the contract version stays 1. The per-model chat format the issue also proposed is left out: on this pin llama.cpp names every tool template's parser `peg-native` (LFM2.5, Llama 3.2, Hermes 3 alike), and the specialized template it recognises is only logged.
- **A streamed tool proposal notices a client that leaves (#594).** `tools` with `stream: true` wrote the SSE head only after generation and parsing, so nothing watched the socket during a long agent-turn prefill, and a client that left still held the session and the compute permit. The stream now opens once the request checks pass, before generation, and gets the same keepalive and abort as plain chat (#581). Request errors (bad JSON, unknown model, a template that fails to render, a prompt too long) are still HTTP JSON. A failure in generation or parsing is now an `{"error":…}` SSE event, as on plain chat, instead of an HTTP `500`. `validate-api.sh disconnect` checks both kinds of stream.
- **The Linux crossbuild compiles the app again.** Since #260, `uwp/ggml-uwp.vcxproj` and `uwp/llama-common-uwp.vcxproj` generated `ggml-version.h` and `build-info.cpp` with an inline `<Target>`/`<Exec>` and a `Path::Combine` property function. uwp-crossbuild refuses both, so `scripts/crossbuild-uwp.sh` stopped before compiling.
  - The two actions now live in `uwp/generated-sources.targets` and write to a fixed `uwp\generated\`. MSBuild still runs them, and `crossbuild-uwp.sh` runs the same cmake scripts before `build-project`.
  - `uwp/native_capture.cpp` includes `windows.graphics.directx.direct3d11.interop.h` and `xllama.vcxproj` links `bcrypt.lib`, by their real file names, which a case-sensitive file system needs.
  - It needs uwp-crossbuild ≥ 0.5.4: one SDK version with that SDK's own UCRT, and per-source `ClCompile` metadata. `crossbuild-uwp.sh` checks for that, and `docs/crossbuild-console.md` covers it. CI MSVC stays the shipping and measurement path.
- **First standard-benchmark results, published as informational (#597).** `docs/benchmarks.md` gains a generated section from `bench/results/2026-11-26-standard/`: HellaSwag, WinoGrande, ARC and MMLU on the host for `lfm25-350m` and `lfm25-1.2b-instruct`, and the IFEval/GSM8K subsets on Series S for `lfm25-1.2b-instruct` (82/100 and 80/100), and the same subsets on host `llama-server` (85/100 and 83/100): host and console agree within stderr. `generate-benchmark-summary.py` refuses a missing or duplicate task, a GGUF hash that differs from `benchmark-summary.json`, and a partial generative run. H9 stays the only promotion gate, and `check-coherence.py` pins that.

## [1.9.0]

User-facing notes: [docs/releases/v1.9.0.md](docs/releases/v1.9.0.md).

- **A LAN API failure is no longer reported as a malformed request (#591).** Chat, embeddings, preferences and images answered every exception that escaped the handler with `400 malformed request body`, out of memory included, and logged nothing. Only a Json accessor failure (a field of the wrong type, a missing key) is still a 400. Out of memory is `503` `out of memory`, anything else `500`, and every case is logged as `[xllama] api: <route> failed (…)` with the HRESULT or `what()`. The mapping lives in `api_failure.h`. Reported downstream by christopherbearman (`d330574`).
- **Standard benchmarks on the host (#597).** `scripts/eval-host-standard.py` scores a GGUF on HellaSwag, WinoGrande, ARC and MMLU through `llama-perplexity`, over datasets pinned by revision and SHA256 in `bench/eval/standard-datasets.json`, and appends JSONL rows with accuracy and stderr. `scripts/eval-standard-generative.py` scores frozen 100-item IFEval and GSM8K subsets through any OpenAI-compatible endpoint, so the same subset runs on host `llama-server` and on the console LAN API. The numbers are informational: H9 stays the promotion gate, and the loglikelihood tasks cannot run on the console because the LAN API returns no logprobs.
- **Long-prompt prefill knobs measured on Series S (#582).** 36 paired A/B runs (`bench/results/2026-11-26-prefill-knobs/`): the shipped configuration (auto flash attention, which this pin resolves to on for the CPU, `n_ubatch` 512, f16 KV) is within 3 % of the fastest arm. Flash attention off costs 31–54 %, q8_0 KV 51–76 % (it saves 44–420 MiB), `n_ubatch` 256 3–5 %; 1024 gains 0.5–2.9 % for 43–73 MiB. Defaults are unchanged. To measure it: `bench-xbox-ort.sh --flash-attn 0|1` (`bench_flash_attn.txt`, host tag `-fa0/-fa1`), `bench-paired-knob.sh --a-arg/--b-arg` and `--retries`, `paired-bench-summary.py --report`, and llama.cpp's flash attention resolution now reaches `xllama.log`.

- **A streamed client that leaves during prefill releases the session (#581).** Nothing was written while a long prompt prefilled, so a disconnect went unnoticed until the first token, minutes later on Series S, with the session and the compute permit held for nobody. A stream silent for 5 s now gets an SSE comment (`: keepalive`); its failed write aborts the prefill (#580). `validate-api.sh disconnect` checks it.

- **Stop and the stall watchdog end a GGUF prefill inside its batch (#580).** An abort was only seen between `n_batch` chunks (up to 2048 tokens, about 90 s for a 3B model on Series S), and a stuck `llama_decode` could not be ended at all. While a prefill runs, llama.cpp's abort callback now reads the turn's abort flag and the watchdog, and ggml-cpu checks it between graph nodes. The partial KV is dropped as after any failed prefill, the KV epoch is renewed, and the error reads `aborted during prefill`. D3D12-offloaded layers stop at the next ubatch.

- **GGUF `n_ctx` is bounded by the model, not by 8192 (#570).** The fixed `kMaxSessionNCtx` clamp applied to every backend. A GGUF session now opens at its requested `n_ctx`, capped at the trained context in the GGUF header (`<arch>.context_length`), and the memory admission decides whether that KV fits. ORT GenAI sessions, which have no admission, keep the 8192 cap, and so does a GGUF load whose dry run failed. The LAN API and the chat UI budget prompts against the context the session opened with (`Session::context_length()`), not the requested one. A KV snapshot larger than the 192 MB snapshot pool is refused before the state is copied; before, it was copied in RAM, written, and pruned. Catalogue `n_ctx` values are unchanged.

- **Session memory admission counts the KV.** A GGUF session is admitted before any weight is read: llama.cpp's no_alloc dry run sizes weights, context (KV and recurrent state at the requested `n_ctx`) and compute buffers, and a session that would not fit the app's memory limit (or a GPU split over the GPU budget) fails with an `insufficient memory: …` breakdown instead of inside an allocation. The API answers it with `400`. This replaces the embedding-only weights × 1.12 estimate and its fixed 3584 MB gate.

- **Context shift evicts whole turns.** A long chat past `n_ctx` dropped a raw token count after the system prompt, which could cut a message or a chat-template marker in half. The shift now ends right after the format's turn terminator (`GenerateParams::turn_close`, set by the chat UI from `ChatFormat::turn_close`); with no boundary that frees enough room it fails fast and the full-prompt retry drops whole turns. A host recall probe found no evicted-turn fact surviving in LFM2.5 or Granite-4.0-H recurrent state.

- **Hybrid conversations restored from disk keep their prefix checkpoint.** The `LocalState\kv\<id>.kv` snapshot now ends with an optional `xllama-ckpt` trailer holding the partial-state checkpoint. After switching back to a conversation, an edited reply re-prefills only the tail instead of the whole history. Files without the trailer still load, and older builds ignore it.

- **Hybrid prefix reuse keeps a partial checkpoint instead of a full copy.** LFM2 and Granite-4.0-H sessions copied the whole context state (`llama_state_get_data`, attention KV included) after every prefill. They now keep a partial-state checkpoint (`llama_state_seq_*_ext`, `PARTIAL_ONLY`, as llama-server's context checkpoints): 160 KiB for LFM2.5-1.2B, independent of `n_ctx`. A restore truncates the still-resident attention KV to the checkpoint, and an exact regenerate now restores too, with output identical to a cold run, instead of re-prefilling the whole prompt. A context shift drops the checkpoint.

- **The chat UI no longer continues on another conversation's KV.** A LAN API request on the same model rewrote the resident KV without changing `hub.generation`, so the GUI's next turn appended its message to the API conversation, and a conversation switch could save the API's KV into the GUI's snapshot file. `Session::kv_epoch()` now identifies the resident KV: a continuation (`GenerateParams::expected_kv_epoch`) on a rewritten KV is refused before anything is touched and the turn re-prefills its own context; the snapshot save checks the same epoch. A full prompt past `n_ctx` is refused before the KV rewind, so it no longer destroys the resident conversation, and the GUI shows the same "prompt too long" message as the API instead of generating a silently shortened reply. One wording for every surface lives in `prompt_budget.h`.

- **Hybrid prefix snapshots may start a few tokens before the prompt end.** On a long hybrid/recurrent full-prompt prefill the session captures the head, then prefills the tail, so a later prompt that diverges only in those last tokens can restore instead of prefilling from scratch. Exact regenerate of the same prompt still Clears and prefills the whole prompt so the last token reseeds logits. The opt-out knob and non-hybrid rewind are unchanged. On host (LFM2.5-1.2B, CPU) the head/tail split produces the same greedy output as `hybrid-prefix-snapshots=0`; an opt-in `XLLAMA_TEST_MODEL` case guards it. Watchdog prompt progress stays absolute across the split.

- **Host tests run without the stall watchdog.** `xllama-tests` now has its own `tests/test_main.cpp`, which sets `XLLAMA_INFER_STALL_TIMEOUT_S=0` unless the caller exported a value. A model-backed opt-in case in a Debug or ASan build could outlast the 180 s product watchdog, fail as "stalled" and leave `inference-stall.txt` in the working directory.

- **SmolLM3-3B chat renderer.** Added `ChatFormatKind::SmolLM3` with a frozen /no_think metadata header and host goldens; no catalogue entry.

- **`tool_choice` `required` or a named function always starts with the call (#563).** The template grammar allowed free text before the call marker, so a model could fill `max_tokens` with prose ("Ho controllato la directory…") and return no call. `patches/0005` makes a required choice admit only reasoning, then calls, as llama.cpp's Gemma 4 parser already does, for LFM2 and every autoparsed template (ADR 0005 amendment).

- **OLMoE-1B-7B-0125-Instruct chat renderer.** Added `ChatFormatKind::Olmoe` with host goldens; no catalogue entry.

- **A NaN in a recurrent state no longer sticks.** `patches/0004-recurrent-state-fill-zero.patch` backports upstream llama.cpp #31913: clearing a recurrent state multiplied it by 0, which keeps a NaN, instead of writing 0. Affects LFM2 and Granite-4.0-H sessions; a single bad value would otherwise poison every later token of the conversation.

- **Context shift no longer aborts on models without RoPE.** Granite-4.0-H (`rope.scaling.finetuned=false`, so no layer uses RoPE) hit `GGML_ASSERT(buffer)` in llama.cpp's K-shift when a #169 context shift ran. `patches/0003-kv-cache-k-shift-unallocated-input.patch` backports the upstream guard (`3e4dfa8f39f9`). `scripts/apply-uwp-patches.sh` is now `scripts/apply-llama-patches.sh` and applies to the Linux build too: CMake configure refuses an unpatched pin, so host tests run the llama.cpp source the console ships.
- **Prompt budget uses the loaded session's `n_ctx`.** The LAN chat handler and the GUI turn worker sized `fit_prompt` (and the API reply limit) from a per-process manifest cache, while the session was loaded from a fresh catalogue read. After a `LocalState\manifest.json` override changed `n_ctx` without a restart, the two disagreed. Both now use the `n_ctx` the resident session was loaded with. The GUI also no longer drops history turns by a chars-per-token estimate before the worker: the whole conversation reaches `fit_prompt`, which decides in tokens; the estimate now only sizes routing (`routing_prompt_tokens`, role-aware) and predicts a KV-reuse overflow. A turn whose text is denser than 5 chars/token (URLs, code in a prose session) keeps history that would have fit.
- **Granite template wins over a `llama`/`phi` substring.** `chat_format_for` picked Llama-3 for a Granite file named e.g. `granite-4.0-h-tiny-ollama-Q4_K_M.gguf` because the `llama` check ran first. Granite now takes precedence; plain Llama and Phi files are unchanged.
- **GGUF thread knob bounded.** `gguf_n_threads.txt` above 512 (`GGML_MAX_N_THREADS`, where ggml-cpu's fixed thread arrays end) now keeps auto-detect instead of reaching llama.cpp. Values from 1 to 512 still pass through uncapped.

- **settings.json has one model.** `include/xllama/app_settings.h` parses and writes `LocalState\settings.json`, and the Settings dialog takes its slider ranges from it. Before, a mistyped number threw out of page start-up, an unknown key holding text with spaces or a nested object desynchronised the reader, nothing was range-checked, and the writer rounded temperature, top-p and repetition penalty to two decimals. Now an invalid field falls back to its own default (logged), unknown keys are ignored, malformed JSON gives the defaults, and floats round-trip. The dialog's port and seed fields reject partial numbers such as `12abc`.

- **One image-request contract.** `include/xllama/diffusion/request.h` sets steps and seed for the Image dialog, `/v1/images/generations`, autopilot `generate_image` and the pipeline that reads `diffuse-*.txt`. Before, the pipeline accepted seeds only up to 1e9 and silently used 42 for a larger one, while the dialog accepted any uint32 and the API up to `INT_MAX`, so a typed seed did not reproduce. Autopilot cast JSON numbers to int unclamped. Seeds are now any uint32 end to end, and `diffuse-result.csv` prints them unsigned.

- **One home for LocalState operator files.** Knob, input and job-status files (`gguf_gpu_layers.txt`, `d3d12-*.txt`, `diffuse-*.txt`, `prompt.txt`, `model.txt`, `api-port.txt`, `usb_model_root.txt`, `training\\result.done`, …) and the `XLLAMA_DECODE_PROGRESS_*` / `XLLAMA_INFER_STALL_TIMEOUT_S` env vars go through `include/xllama/local_knob.h` on every surface, replacing nine copies with different trim rules. Integer knobs are a whole decimal number with optional whitespace, otherwise the documented fallback: before, `atoi` turned `auto` in `gguf_gpu_layers.txt` into `0` (all layers on the CPU) and an empty env var into a disabled watchdog. Text is read as UTF-8 with CRLF normalised, so `model.txt` and `usb_model_root.txt` no longer depend on the console's ANSI codepage. Settings now shows the API port the server actually binds (`configured_api_port`), and a failed LocalState write for `/v1/images/generations` returns 500 instead of running the previous request.
- **Device Portal helper keeps the caller's EXIT/INT/TERM trap.** `scripts/wdp-curl-auth.sh` (#528) mangled a trap set before `wdp_setup_curl_auth`, so at exit the chained body failed to parse: `install-latest-build.sh` left `/tmp/xllama-install-$$` behind and exited with status 2 after a good install. The helper now lets the shell unquote `trap -p` output.
- **Images no longer fail next to a large resident chat model.** With `lfm25-8b-a1b` loaded, `/v1/images/generations` and the Image dialog failed with `bad allocation` in the UNet load (500 / "Image generation failed") on Series S. `include/xllama/diffusion/residency.h` releases the resident session before the pipeline only when the working set plus the measured headroom would exceed the app's memory limit, so small models stay resident and keep fast chat. Measurement and receipts: `bench/results/2026-11-25-diffusion-coexistence/` (`scripts/measure-diffusion-coexistence.sh`).

- **Reasoning is returned, not dropped (#564).** A thinking model's `<think>` block now comes back as `message.reasoning_content` (JSON), `delta.reasoning_content` (SSE) and beside a tool proposal's `tool_calls`. Before, JSON and tool replies discarded it and SSE streamed the raw tags inside `content`. One splitter (`thinking_split.h`) serves every API path and the GUI. `/health` reports `capabilities.reasoning_content: true`.
- **Cached prompt tokens (#595).** Chat replies' `usage` carries `prompt_tokens_details.cached_tokens`: the prompt tokens the KV prefix reuse did not prefill (`n_prompt - n_p_eval`), on JSON, SSE and tool proposal paths. A GGUF session reuses a matching prefix on every path; ONNX sessions report `0`. `/health` reports `capabilities.cached_tokens: true`.
- **Reasoning token count (#585).** Chat replies' `usage` carries `completion_tokens_details.reasoning_tokens` on JSON, SSE and tool proposal paths, counted per generated token from the same split. A client can tell a reply that spent its `max_tokens` reasoning from an answer that was cut off. `/health` reports `capabilities.reasoning_tokens: true`.

- **LAN API discovery.** `GET /health` adds the package `version`, a contract version `api` and the build's route `capabilities` (#565). `/v1/models` entries add `display`, `kind`, `role`, `n_ctx` and per-model `capabilities` (`tools` from the GGUF chat template, `reasoning`, `embedding`), so clients stop mirroring `manifest.json` (#566).

- **D3D12 shared-activation cache keyed by tensor identity.** Hardening of the d3d12 shared-activation cache: lookups use tensor owner, data pointer, column stride, type and row size, not address alone. Latent hazard; no known failure on main.

## [1.8.1]

User-facing notes: [docs/releases/v1.8.1.md](docs/releases/v1.8.1.md).

- **Device Portal credentials off argv.** Console scripts pass `XBOX_USER`/`XBOX_PASS` to curl through a 0600 `-K` config file instead of `-u` on the command line.

- **Opt-in GPU ROPE for d3d12 GGUF layers.** With
  `LocalState\d3d12-rope.txt` set to `1`, plain F32 NORMAL/NEOX `ROPE` (no
  `freq_factors`, no YaRN) runs on the d3d12 backend, so q/k/v of a layer form
  one split with the bias ADD knob on (5 → 4 submissions per layer). The
  cos/sin table is computed on the CPU. The Series X comparisons reported in
  #511 (operator-declared, Series X) matched logits bit for bit for the three
  models and two ubatch sizes tried. Series S self-test at `d599486`
  (correctness and bit-identity only, no speed claim):
  [`d3d12-selftest-d599486-rope-20261124.csv`](bench/results/d3d12-selftest-d599486-rope-20261124.csv)
  (`--require-rope`, GATE=PASS 34/34, all ten `rope_*` rows bit-identical).
  Details: [GGUF GPU decode](docs/gguf-gpu-decode.md).

- **Granite 4.x chat renderer (#525).** `chat_format_for` selects
  `<|start_of_role|>…<|end_of_role|>…<|end_of_text|>` for ids and filenames
  whose basename contains `granite`, shared with #521 (Granite 4.2-3B). Host
  T1 and Series S T3 receipts are under
  `bench/results/2026-11-24-granite40-h-tiny/`. Not a catalogue entry. The
  #273 row is [model-matrix.md](docs/model-matrix.md) §I1.

- **D3D12 MMV for IQ3_XXS, IQ4_XS, Q5_K.** The ggml `d3d12` backend accepts
  those weight types for MUL_MAT once the matching compute pipelines are
  present (same q8 activation path and selftest contract as Q4_0 / Q4_K /
  Q6_K). A failed Q5_K / IQ4_XS / IQ3_XXS pipeline creation leaves that type
  on the CPU and does not take down the backend. IQ4_XS / IQ3_XXS decode
  kernels keep the codebook/grid in groupshared. The 3×256 IQ3_XXS selftest
  row is a 98-byte unaligned-row correctness case and is excluded from the
  decode speed gate. IQ4_XS decode uses the common ≥100 GB/s packed floor.
  IQ3_XXS decode uses a measured 55 GB/s packed floor (receipt
  `bench/results/d3d12-selftest-151804d-20261124.csv`, about 11% below the
  2048×2048 row; not a product speed claim). Catalogue Q4_0 / Q6_K models
  are unchanged. See
  [GGUF GPU decode](docs/gguf-gpu-decode.md).

- **Hybrid-cache prefix snapshots.** GGUF sessions already reuse a supported
  KV prefix and fall back to a full prefill when a hybrid cache (LFM2) refuses
  a tail rewind. After each successful prefill the session now keeps an
  in-memory prefix state (logits + memory) for hybrid/recurrent models, and
  restores it when the next full prompt is a strict extension of that saved
  prefix, so API and multi-turn turns re-prefill only the suffix. An exact
  regenerate Clears and re-prefills so greedy output matches a cold run.
  `LocalState\hybrid-prefix-snapshots.txt` = `0` opts out. Non-hybrid #170a
  rewind is unchanged. Idea from bjoern2088, rebuilt in-tree. See
  [session.md](docs/sdk/session.md) and
  [architecture.md](docs/architecture.md#kv-cache-reuse-both-backends).

- **Opt-in GGUF thread count for interactive sessions.**
  `LocalState\gguf_n_threads.txt`, when present and positive, sets llama.cpp
  threads for GUI and LAN API GGUF chat through the shared session resolver.
  Absent, 0, or an invalid value keeps auto-detect. GPU-layer knobs and
  d3d12 placement are unchanged. Headless bench still uses `bench_threads.txt`.
  Idea from Chorss, rebuilt in-tree.

- **Opt-in LCM diffusion scheduler.** `LocalState\diffuse-lcm.txt` set to `1`
  uses the Latent Consistency Model step table instead of Euler. Absent, the
  SD-Turbo Euler path is unchanged. See
  [using-the-app.md](docs/using-the-app.md).

## [1.8.0]

User-facing notes: [docs/releases/v1.8.0.md](docs/releases/v1.8.0.md).

- **Opt-in GPU bias ADD for d3d12 GGUF layers (#504, contributed by Chorss).** With
  `LocalState\d3d12-bias-add.txt` set to `1`, the F32 bias ADD after a
  projection runs on the d3d12 backend, so it no longer ends the GPU split.
  This affects models with biases, such as Qwen2.5 and Bielik. The default stays off. See
  [GGUF GPU decode](docs/gguf-gpu-decode.md).

- **SSE for LAN tool proposals.** Requests with `stream: true` receive the
  parsed assistant output and indexed tool calls as SSE, followed by the
  finish reason and usage. The tool path emits its first event after parsing
  the complete generation.

- **Actionable tool-proposal errors (#497).** LAN API overflow returns
  `context_length_exceeded` with token usage and an optional field when the
  budget failure is attributable to tools or messages. An ONNX tool proposal
  returns `tools_unsupported_for_model` and suggests a tool-capable GGUF or plain
  chat. Generation uses the grammar and stop tokens from the selected transcript
  after trimming.

- **Series S App cap after the launch window (#457).** On package 1.7.0.1667
  the default CPU chat (`lfm25-350m`) was measured in the UI process with the
  LAN API, the request starting more than 20 seconds after launch. Both
  designations generated the same 103 tokens. After that window, App is slower
  than Game on prefill and on the logged decode checkpoint. The 2026-08-21
  headless result and the Game-metadata verdict are unchanged
  ([release-readiness.md](docs/release-readiness.md) §6,
  `bench/results/store-app-vs-game-2026-11-18.csv`).

- **Series X App designation explained (#457).** Joshua Henne (Eidon Labs Inc.), xllama contributor, found
  that with the App designation the app runs at full speed for about ten
  seconds after launch, then at about 40 % of the Game speed, and that fewer
  threads make it slower. It is a CPU cap of the App designation; the remedy
  is the Game designation. The headless bench cannot show it, so the release
  gate's App measurement now uses the UI process more than 20 seconds after
  launch.

- **Per-layer D3D12 dispatch attribution (#421).** The same opt-in
  (`d3d12-dispatch-timing.txt` = `1`) now tags every timed dispatch with a
  layer index from the weight or graph-node name, and logs one
  `d3d12-layer` line per phase × layer × op. `gpu_ms` is the GPU timestamp
  sum; `wait_ms` is `exec_wait_ms − submission GPU time, divided by n`.
  That remainder can come out slightly negative because the CPU and GPU
  clocks are different domains. Missing timestamps print as `missing`.
  Nodes with no layer go in `unattributed`. Off, the backend path is
  unchanged. `scripts/parse_d3d12_layer_log.py --csv` writes those rows to
  a sidecar, one row per data line, and refuses to overwrite the log it
  read. A missing timestamp stays the word `missing`. The bench CSV
  schema is unchanged. One Series S run of package 1.7.0.1667
  (`lfm25-350m`, knob on) produced the lines for layers 0–15 and
  `unattributed`, with no timestamp left missing
  ([evidence](docs/research/evidence/2026-11-18-d3d12-layer/README.md)).
  On the same package the shared opt-in (dispatch timing and layer lines
  are one file) costs about the same as that per-dispatch knob: prefill
  unchanged and about 4 % of decode on
  LFM2.5-1.2B and Coder-3B. LFM2.5-350M loses about 6 % of decode and about
  3 % of prefill, and that prefill cell is wider. Peak memory on the GPU
  arms is unchanged. A paired CPU arm shows the host working set rising
  when layers move to the GPU (42 MB, 50 MB and 122 MB). Diagnostic only
  ([evidence](docs/research/evidence/2026-11-18-d3d12-layer-overhead/README.md)).

- **Per-dispatch GPU timing (#421).** With `d3d12-dispatch-timing.txt` = `1`
  in LocalState, the d3d12 backend times every dispatch and logs, after each
  prefill and decode phase line, the GPU time per kind of dispatch (operation,
  weight type, kernel variant, thread width, column class). Off by default;
  the barriers it adds serialise dispatches, so it is a diagnostic, not a
  benchmark setting. Measured on the Series S, it leaves prefill unchanged and
  costs about 4 % of decode; its first use showed that the four-column kernel
  of #414 lost on LFM2.5-1.2B in its Q4_0 shader (1.14 to 1.25 times slower
  per dispatch) while its K-quant shaders took half the time.

- **GPU correctness controls (ADR 0010, #420) and the four-column kernel
  (#313, #414).**
  - ADR 0010 was accepted, run once, found to fail an arm whose kernels are
    correct, and amended. A GPU control now checks every weight product
    against a float64 reference built from the model file and the arm's own
    quantized operand (`control-parity.py reference`, q8_K and q8_0 operands),
    and compares the output distribution over thousands of prompt positions
    with what a second CPU build shows (`control-parity.py distribution`).
    `--dump-logits-stride N`, or `logits_stride.txt` on the console, dumps
    those positions; the tensor capture gains `matmul_inputs=<node>`.
    `check-matmul-reference.py` runs the reference check on its own.
  - On the Series S both gate models pass with the shipping kernels:
    Coder-3B (all 36 layers within 4.3e-14 NMSE, KL-divergence ratio 0.989
    against a second CPU build) and LFM2.5-1.2B (all 16 layers within
    1.7e-14, ratio 1.035 against llama.cpp's plain CPU kernels). The first
    control, under the original text, failed and stays recorded as failed.
  - The four-column prefill kernel passes the same control, with output
    byte-identical to the single-column kernel's, and Gate A (50/50). Its
    preregistered paired performance campaign (6 cells, 240 runs) failed:
    prefill 1.50 times on Coder-3B and 0.84 times on LFM2.5-1.2B, the model
    that runs on the GPU by default, with decode and memory unchanged. The
    kernel is not promoted: the draft (#414) is closed without merge and its
    branch is kept.
  - Evidence: `docs/research/evidence/2026-11-15-*` and `2026-11-16-*`.

- **Paired bench campaigns.** `scripts/bench-paired-knob.sh` runs matched
  A/B bench pairs that differ by one LocalState knob, alternating the order,
  checking from the app log that each arm ran the intended code path, and
  never replacing a failed arm. `scripts/paired-bench-summary.py` gives each
  cell's verdict with a paired bootstrap interval against preregistered
  margins. The first use is the #313 campaign of the four-column kernel.

- **Startup log:** a `[resources]` line states whether the title has the
  expanded (Game) resources, how many exclusive cores it was given, the
  logical core count and the app memory limit. It is there to explain runs
  like the 2.4 times slower App-designation runs seen on a Series X (#457).

- **LFM2.5 figures remeasured on 1.7.0.** `lfm25-230m` is 127.1 tok/s decode
  (237 MiB peak) and `lfm25-350m` is 97.9 tok/s on package 1.7.0.1563, each a
  median of three runs of exactly 512 generated tokens. The previous 132.4 and
  101.6 tok/s came from the 1.6.0 package and from runs that stopped after 33
  to 273 tokens, where decode is faster; the one earlier 512-token run of the
  230M was 128.5. The summary, README and model matrix use the new rows.

- **Scripts:** the deploy, bench and validation scripts no longer call
  `base64 -w0`, a GNU-only flag that fails on macOS. They strip the line
  breaks with `tr` instead; the encoded value is the same.

- **Series X is supported.** Accepted by the owner on 2026-11-15 from runs
  of package 1.7.0.1495 on a Series X, measured by Joshua Henne (Eidon Labs
  Inc.), xllama contributor: text generation with `lfm25-350m` and
  `lfm25-1.2b-instruct` through the LAN API (143 timed runs, imported as
  `bench/results/series-x-2026-11-13.csv` and
  `series-x-end-to-end-2026-11-13.csv` with the `xbox-series-x-declared`
  label). Image generation, training
  and the GPU path have not been run on a Series X, and every published
  figure remains a Series S figure. With the App designation the tester's
  runs were about 2.4 times slower than with the Game designation; the cause
  is not known. The public wording changes from "Not yet tested on Series X"
  to "Supported on Series S and Series X", with the scope in
  `docs/positioning.md`.

- **Model download:** a download now checks the free space on the LocalState
  volume before the first request and fails at once with both numbers ("needs
  N MB, M MB available") when the files would not fit. A write error deletes
  the partial `.part` file, which used to stay behind and hold the space the
  next attempt needed. The same message reaches the UI status and the
  `/api/pull` error record.

- **Storage diagnostics:** the boot log states the capacity and free space of
  the volume that holds LocalState (`[storage] LocalState volume=...`). On the
  console that volume is not the one the Dev Home storage allocation sizes.

- **Model download:** the downloader no longer writes model bodies to the
  system HTTP cache while it streams them to LocalState. On a Series S, a
  2.45 GB download failed repeatedly with "There is not enough space on the
  disk" after 0.6 to 1.45 GB, with more free space than that reported.

- **Gemma 4 chat template:** `gemma4-e2b` and other Gemma 4 ids now get the
  Gemma 4 turn tokens (`<|turn>`, `<turn|>`) and a dedicated system turn. They
  were rendered with the Gemma 3 template, whose `<start_of_turn>` and
  `<end_of_turn>` markers are plain text in the Gemma 4 vocabulary, so the
  model saw no turn structure and could write the marker back as text. Chat
  UI, LAN API, CLI and device training share the one format. Gemma 3 ids are
  unchanged. Found in a community fork (EgbertJiang/xllama). The Series S
  prefill, decode and peak figures for `gemma4-e2b` were remeasured with this
  template on 2026-11-15. Its H9 rerun is 6/8, the same total as before on
  a different set of tasks (`constrained_summary` now passes, `json_extraction`
  now fails on a Markdown fence); see `docs/model-matrix.md`.

- **Startup model check:** `EnsureModelAsync` now ends with `co_return`. It
  was declared as a coroutine and contained no coroutine statement, so it was
  an ordinary function that returned no value (undefined behaviour). The MSVC
  package was not seen to fail; a community fork (EgbertJiang/xllama) reported
  a trap in a Clang cross-build after model provisioning.

## [1.7.0] - 2026-11-10

User-facing notes: [docs/releases/v1.7.0.md](docs/releases/v1.7.0.md).
Released as `v1.7.0.0` from CI package 1.7.0.1495, which completed Series S
acceptance; receipts and limitations are linked from the notes. Host-side
validation tooling merged after the candidate (#423 strict numerical parity
comparisons, #424 attributable ORT profile reports) and the #425 GPU
acceleration baseline are in the tag; they do not change package inputs.

- **GPU validation:** the standard backend selftest exits nonzero when its
  gate fails and rejects empty, non-finite or negative measurements. Native
  matmul and get-rows error oracles reject non-finite values instead of
  allowing NaNs to disappear in a maximum reduction.

- **API validation:** parse the complete training-status response before
  applying the bounded display preview in the HTTP framing gate. Longer
  progress payloads no longer cause a false failure; missing or invalid
  counters still fail closed.

- **Console tooling:** reject Device Portal file-upload failures consistently
  in deploy, benchmark and validation scripts, including HTTP 200 rejection
  payloads and transport errors previously mistaken for empty-body success.

- **Diffusion:** add a separate fixed deployment profile for first-party
  exports. Reshape targets must be proven constant and free of literal zeros
  before normalization for DirectML; retain the dynamic export for host parity.
- **Diffusion export:** preserve the checkpoint's native CLIP vocabulary and
  merges alongside the unified tokenizer metadata, so first-party exports
  remain self-contained for the console tokenizer with Transformers 5.

- **Host training:** the CPU recipe uses an isolated Python 3.12 environment
  synchronized from a hash-locked dependency graph. System-package inheritance
  and an unpinned Torch fallback are rejected. Operator setup and qualification
  scope are documented in [training/README.md](training/README.md).

- **Docs:** Current prose uses Microsoft's term Developer Mode in place of
  "Dev Mode". Peak working-set receipts that were written in MB now use MiB;
  the digits are unchanged. Historical changelog entries, code, and app strings
  are left as they are.

- **Fixed:** `lfm25-1.2b-thinking` downloads again. LiquidAI reconverted the GGUF on
  2026-10-29, so `resolve/main` no longer matched the catalogue's SHA-256. The
  entry now points at the revision holding the measured file; the bytes are unchanged.

- **Fixed:** A tool proposal on `/v1/chat/completions` no longer returns a thinking
  model's `<think>` reasoning in `content`, matching plain chat. A reply cut off
  mid-thought has empty `content` and `finish_reason` `length`.

- **`scripts/quantize.sh` takes an optional `--imatrix FILE`,** passed through to
  `llama-quantize` for self-converted GGUFs. Calls without the flag keep the same
  arguments, and no catalogue entry changes.

- **Fixed:** Replaying a tool call through `/v1/chat/completions` no longer
  returns a false `400` `model chat template does not render tools`. The check
  counted the tool's name in transcript fields the template may not print: `name`
  on a `tool` message, or the assistant's calls on templates without a `tool_calls`
  branch (LFM2-2.6B, the catalogue's LFM2.5-1.2B-Thinking file). It now compares
  the prompt rendered with and without `tools`. Phi-4-mini is still refused.

- **Catalogue sidecar edits no longer re-download verified weights, and GPU
  routing ignores a still-downloading DML tree.** Fetch planning is per file
  (`classify_file_pin`): a missing LICENSE/NOTICE is fetched in the background
  after the chat model is marked ready. GPU routing requires every expected
  catalogue file, a LocalState `.complete` marker, and an idle writer;
  otherwise it stays on CPU and logs the reason. A GPU folder that has every
  filename but no marker is hashed again (Ok weights are skipped) so the
  marker can be published; a sidecar-only write does not publish `.complete`
  over unhashed weights. New conversations stay on CPU while any write —
  including that hash pass — holds the gate, and the choice sticks for the
  conversation. Background provisioning now catches and logs exceptions
  instead of letting them terminate the process.

- **Fixed:** After an in-place upgrade, adding or changing a licence or notice
  row in the catalogue no longer makes already-verified weight files look
  stale. Which pins count as weights comes from `files[].role` (`weight` /
  `data`, or `licence` / `notice` / `sidecar`); when `role` is omitted the
  documented filename default in `model_file_plan.h` applies. Missing licence
  or notice files download on their own. Routing classifies those weight pins
  by size only and also requires the LocalState `.complete` marker, which
  attests every pin was hashed at download or promotion; otherwise it stays
  on the CPU model or reports not-ready, and it does not load a partial
  download.

- **GUI and LAN API share compute admission** (proposed [ADR 0008](docs/adr/0008-process-compute-admission.md),
  audit F08). A process-wide RAII permit serializes chat, embeddings, diffusion,
  device training, startup pre-load and post-pull model loading. API requests
  receive the existing busy response while the slot is occupied (streaming pulls
  emit an error event); a streamed chat reply keeps the permit until the last
  SSE event, including when the client disconnects mid-stream. The LAN listener
  dispatches each connection off `ConnectionReceived` so a second LAN request
  can observe 503 while the first is still streaming. Startup pre-load retains
  its bounded first-request wait for the API and the first GUI send.

- **Image dialog:** a static "Powered by Stability AI" caption at the bottom
  of the dialog's settings when the image model is Stability-licensed (today:
  SD-Turbo, the only image model). The helper checks a licence string first
  (the catalogue has no licence field yet, so it is unused today), otherwise
  the `sd-turbo` model-id family. The line is a licence credit, not a
  partnership or endorsement claim.

- **Qwen2.5-Coder-3B withdrawn from the catalogue.** The 3B Instruct weights
  are under the
  [Qwen Research License (non-commercial)](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE)
  and are no longer downloadable in-app or via `/api/pull`
  (`api_pull_model_allowed` rejects `qwen25-coder-3b`; LoadModelManifest
  drops the id from LocalState overrides). Its benchmark results stay in the
  docs, labelled as measured on a model under a non-commercial research
  licence. **Qwen2.5-Coder-1.5B-Instruct** (Apache-2.0) is now the coding
  option and runs on the CPU. LFM2.5-1.2B is now the only GGUF model on the
  GPU by default.

- **Docs:** Series S / Series X wording swept across docs, templates and the
  social card: "Tested and measured on Series S. Not yet tested on Series X."
  (README first screen in #365; release-readiness texts in #366).

- **README first screen** rewritten for public launch: Developer Mode warning,
  "Tested and measured on Series S. Not yet tested on Series X.", LAN API
  marked off by default with no authentication, SSE streaming note, receipt
  links for every benchmark figure, the unreceipted 10 GB RAM and
  chars-per-token figures removed, and the Microsoft / Meta disclaimer.

- **Docs: install from a GitHub Release in the browser.**
  `docs/install-release.md` now starts with Device Portal steps that need
  no repo checkout or `xbox-env` file. The `deploy.sh` path remains as
  the command-line install. The browser steps follow Microsoft's
  documentation and have not yet been walked end to end on a console.
- Public docs no longer include a Partner Center reservation or Store ID.

- **Docs:** "Store catalogue" wording replaced with "signed model catalogue" /
  "built-in model list"; `/api/pull` described as a download from the built-in
  model list (endpoint unchanged); new _Model catalogue design limits_ section
  in CONTRIBUTING; licence and no-selling note in model-selection and
  using-the-app.

- **Licence copies for re-hosted `models-v1` builds.** SmolLM2, Qwen3.5-0.8B,
  and SD-Turbo now download a pinned upstream licence file next to the weights,
  plus a NOTICE sidecar (SD-Turbo's is the §IV.a line and the ONNX fp16
  derivative note). TAESD's MIT file travels with the optional VAE overlay.
  Texts live in `LICENSES/`; the matching `models-v1` assets are uploaded
  before merge.

- **Optional debug dashboard** (default off). A Settings toggle and/or
  `LocalState\debug-dashboard.flag` shows real resident-model, LAN, and
  inference readings above the prompt. Missing sources render as
  `unavailable`; the chat UI is unchanged while the view is off. Aggregation
  lives in `include/xllama/debug_dashboard.h` (host-tested). Original idea by
  [@maxmorrison74](https://github.com/maxmorrison74) (xllama-on-steroids fork);
  rebuilt in-tree without the rebrand, background, soundtrack, or footer credit.

- **`diskbw` compiles on macOS.** The buffered cache-drop hint used
  `posix_fadvise(POSIX_FADV_DONTNEED)`, which Darwin does not provide.
  Hosts without that feature (including macOS) now leave the page cache
  untouched, matching the existing Win32 no-op. Linux and UWP behaviour
  is unchanged. Thanks [@maxmorrison74](https://github.com/maxmorrison74).
- **`POST /v1/chat/completions` streams with `stream: true`.** Token pieces travel as
  `chat.completion.chunk` events over chunked `text/event-stream` (assistant role first,
  finish chunk with `usage`, then `data: [DONE]`). The text is raw: post-processing needs
  the whole reply, so it stays on the non-streaming path. A client disconnect aborts the
  generation, a failure after the head becomes an SSE error event, and stop sequences
  are withheld from the stream instead of reaching the client first.
- **GUI and LAN API load a model the same way** (audit F03, [ADR 0007](docs/adr/0007-session-spec.md)).
  The API ignored the catalogue `lora`, and the hub reused a session by model id,
  so the first surface to load a LoRA model decided whether its adapter applied.
  `session_spec.h` is now the one resolver (context, backend, GPU layers, adapter)
  for GUI, chat, embeddings and pull; the hub reuses the resident session only
  for the same load, and a pull of the resident model reloads it.
- **The LAN API frames requests exactly** (audit F02, [ADR 0006](docs/adr/0006-http-framing.md)).
  A negative `Content-Length` or a body shorter than declared used to return 200
  (and append a preference sample); a stalled body held a thread with no answer.
  Parsing moved to `include/xllama/http_framing.h` (host-tested): one decimal
  length, 413 above 8 MiB instead of a clamp, 400 for a short body, 408 past
  10 s for the head or 15 s for the body.
- **Tool proposals follow the template's grammar** ([ADR 0005](docs/adr/0005-tool-proposal-grammar.md)).
  The grammar `common/chat` already derives from the template's parser is now
  applied as llama-server does: lazy for `auto`, full for `required` or a named
  function, checked one token at a time with a full-vocabulary pass only on a
  rejection. `lfm25-1.2b-instruct` stops at the end of its call instead of
  narrating past it (which the parser rejected); speculative drafting is off
  while a grammar is active.

- **Generation numbers are validated before the model loads** (audit F01).
  `max_tokens` `-1`, `1.5` and `2147483647` used to return 200 (the negative one
  an empty reply), and an `INT_MAX` reply overflowed the shared budget
  arithmetic (UBSan). Token counts must be whole and below `n_ctx`; `temperature`,
  `top_p` and `seed` have ranges; image `steps`/`seed` clamp on the number before
  converting it. `budget_fits` is now the one 64-bit admission test for both
  trimmers, and `resolve_max_length` saturates instead of overflowing.
- **`usage.prompt_tokens` is the prompt's length** (#335). It reported the
  tokens prefilled, so a repeated prompt on a session that reused its KV prefix
  said `1`. `InferenceResult::n_prompt` carries the length; `n_p_eval` keeps
  meaning prefill work for tok/s.

- **The console shows what the LAN API is doing.** While the endpoint is on,
  a panel in the main header shows the base URL with the console's IP, the
  request being served (endpoint, model, elapsed), request and `busy` counts,
  the last request's time and tokens, and the last failure for 10 minutes.
  Before, an agent could drive the console for hours while the screen said
  "Ready" and named the chat model, not the one the API had loaded. A pad turn
  that waits for a LAN request now says so instead of stalling silently, and
  Settings → LAN API shows the full base URL. Text for the 10-foot view is
  larger (status 18pt, metrics 16pt) and the toolbar uses Segoe MDL2 icons
  instead of `[S]`/`[=]`/`[*]`. Counters: `include/xllama/api_activity.h`
  (header-only, host-tested).
- **History rows fit the dialog.** The 580 px list was wider than a
  ContentDialog's content area, so a long title wrapped and pushed its delete
  button past the edge. Rows are now a fixed-width grid (title on one line,
  then "N messages • date"), with the delete button always aligned; "1 msgs"
  became "1 message". Generation metrics sit on their own row above the
  toolbar instead of being truncated next to it.
- **Unknown models get `404`, not `500`.** A chat or embeddings request naming
  a model that is not on the console used to fail with `500` "session create
  failed" and an internal LocalState path; it now returns `404` "model '<id>'
  is not on this console; see GET /v1/models" without attempting a load.

- **Inference hangs are diagnosable and self-healing.** After the 2026-10-11
  LFM2-2.6B CPU re-measure hung with the log stuck at `prompt tokens: 298`,
  both backends now log `prefill starting` / `prefill done` (tokens + ms) and
  a periodic decode progress line (every 64 tokens or 15 s by default). An
  optional in-app watchdog aborts if a prefill chunk or decode token makes no
  progress for 180 s (comfortably above a normal run; 0 disables). Config:
  `--decode-progress-every`, `--decode-progress-ms`, `--infer-stall-timeout`,
  `XLLAMA_DECODE_PROGRESS_EVERY`, `XLLAMA_DECODE_PROGRESS_MS`,
  `XLLAMA_INFER_STALL_TIMEOUT_S`, and the matching `bench_*.txt` files.
  `bench-xbox-ort.sh` records a hung/timeout/stall row (`host` suffix
  `-timeout` / `-stall` / `-hung`) and exits non-zero instead of writing 2 of
  3 rows and returning OK. Harness wait: `--timeout` /
  `XLLAMA_BENCH_TIMEOUT_S` (default 300).

- **Docs: Series S remeasure on 1.6.0.1163**. Five published comparison rows
  now come from `bench/results/2026-10-11-remeasure-1163/` (3 recorded runs,
  median). New data points, not reproductions of the July rows. July figures
  stay as dated history in `docs/benchmarks.md`.

- **LAN chat accepts a client-side tool proposal** ([ADR 0004](docs/adr/0004-tool-proposals.md)).
  A non-empty `tools` or legacy `functions` schema is rendered with the GGUF
  Jinja template and may come back as `tool_calls`. xllama does not execute
  the tool. `tool_choice: none` and `tools: []` stay on the plain chat path.
  An ONNX model, a GGUF with no chat template, or a template that does not
  render the schema (phi4-mini) is a 400. The prompt budget
  for this path is `fit_tool_transcript`. `scripts/validate-api.sh tools` checks the contract on
  the console.

- **Docs: GPU decode in context**. A new section in `docs/benchmarks.md` sets
  the Series S and xllama beside known hardware (RX 6600, Steam Deck, Iris Xe
  and others, from the llama.cpp Vulkan scoreboard), measured as effective
  bandwidth over peak.
  - Decode: our kernels reach 63% of peak, end to end 23%; RDNA2 cards with
    llama.cpp Vulkan reach 74–86%.
  - Prefill: ~3–4% of the int8 peak (#313).

- **GGUF GPU path keeps Flash Attention** (#310). With GPU layers,
  llama.cpp's AUTO check disabled FA, because the KV cache stays on the CPU,
  so attention ran unfused, unlike on the CPU-only path. `apply_gguf_gpu_context`
  now requests FA explicitly. The q8-KV fallback restores the requested mode
  instead of AUTO.
  - Series S (CI 1.6.0.1163), default configuration:
    - Coder-3B decodes 26.6 tok/s (was 22.6), 1.90× the CPU;
    - LFM2.5-1.2B decodes 74.8 tok/s (was 65.4), 1.88×;
    - prefill is 1.65× / 2.35× the CPU, and peak RAM sits +88 / +77 MB over it;
    - H9 6/8 on both, and `validate-console.sh all` passes.

- **GGUF GPU decode D3: on by default for Qwen2.5-Coder-3B and LFM2.5-1.2B**
  (#228).
  - A catalogue entry can set `gpu_layers`; both models now run their
    matmuls on the d3d12 backend, and their display names say GPU.
    `resolve_gguf_gpu_layers` is the one decision point for the GUI and the
    LAN API; the operator file `gguf_gpu_layers.txt` still overrides it (`0`
    forces the CPU).
  - Series S (CI 1.6.0.1159):
    - Coder-3B at its catalogue `n_ctx` 4096 decodes 1.60×, peak +150 MB;
    - default-configuration `validate-console.sh all` passes;
    - H9 is unchanged.
  - Other GGUF models stay on the CPU.

- **GGUF GPU decode D2-r2 = PASS** (#228). Series S, CI 1.6.0.1156, opt-in
  backend `d3d12`, every layer on the GPU:
  - Coder-3B: decode 1.60×, prefill 1.27×, peak +159 / +125 MB;
  - LFM2.5-1.2B: decode 1.64×, prefill 1.82×, peak +163 / +156 MB;
  - H9 6/8 = 6/8 on both, and `validate-console.sh all` passes with the knob
    and without it.
  - A fix found on the way: zero-size ops (ubatches without output rows) are
    now no-ops on the backend. Before, the scheduler copied weights to the
    CPU, which timed out `validate genroom` and pushed Coder-3B to +220 MB.
  - The default stays CPU until the D3 per-model decision.

- **d3d12 GGUF layers: lower peak RAM** (#309).
  - A tied Q6_K `token_embd` now lives once, in `D3D12_Weights`: `GET_ROWS`
    runs on the GPU and placement goes through `tensor_buft_overrides`.
  - The GPU compute reserve is sized for one logits row (`n_outputs_max`).
  - Every GGUF load logs its working set per stage (`[xllama] ws …`).
  - Series S (CI 1.6.0.1148): peak with all layers on the GPU drops on
    Coder-3B from 2583 to 2203 MB (CPU 2044), and on LFM2.5-1.2B from 1048 to
    946 MB (CPU 783).
  - For D2-r2 and D3 the RAM criterion is now a product one, decided before
    the run: peak ≤ 3584 MB and ≤ 200 MB over the CPU run.
  - The output cap follows what the context requests: 1 row for
    prefill/decode, 1 + draft with prompt lookup, llama.cpp's default for
    embeddings. A blanket cap of 1 aborted those batches; an independent
    review caught it before merge.
  - The selftest times a median of 5 runs and covers GET_ROWS.

- **d3d12 GGUF layers: q8 activations** (#312). The backend now quantizes each
  matmul input on the CPU with ggml's own `from_float` (q8_0 / q8_K), exactly
  as the CPU backend does, and the kernels sum integers (`dot4add_i8packed`,
  cs_6_4). Gate A on Series S (CI 1.6.0.1144): the selftest is within ≤ 2.9e-7
  of the CPU backend, decode shapes run at 109–164 GB/s, and H9 is 6/8 = 6/8
  on Coder-3B and LFM2.5-1.2B (D2: Coder-3B 5/8).

- **GGUF GPU decode D2b: opt-in d3d12 layers** (#228). `src/bridge/llama_gpu.h`
  applies a GPU-layer request in one place for the bench, the CLI
  (`--gpu-layers`), GUI sessions and the LAN API
  (`LocalState\gguf_gpu_layers.txt`, default off). KV and attention stay on
  the CPU. The device's host buffer type holds the CPU compute buffer, and
  persistent CPU threadpools serve the split graph. Bench knobs:
  `--gpu-layers` and `--ignore-eog` (exactly `n_predict` tokens).
  - Series S (CI 1.6.0.1138): decode **1.59×** on Coder-3B and **1.58×** on
    LFM2.5-1.2B; prefill 1.32× / 1.74×; `validate-console.sh all` PASS.
  - The predeclared D2 gate **fails** on peak RAM (+539 / +265 MB) and on
    Coder-3B H9 (5/8 vs 6/8), so GGUF decode stays on the CPU by default.
- Fix: dropped a loader patch that wrote repacked CPU tensors in chunks.
  ggml's repack buffer requires whole-tensor writes, so the app aborted when
  switching to a GGUF model with a repacked tensor over 8 MiB (development
  packages only, never released).
- `scripts/check-win-syntax.sh` now defines `XLLAMA_USE_LLAMA` and adds the
  llama.cpp include dirs. The GGUF bridge files used to pass without being
  compiled.

- **GGUF GPU decode D2a: ggml backend `d3d12`** (#228). A GPU-type ggml device
  registered at runtime (`include/xllama/ggml_d3d12.h`,
  `src/bridge/ggml_d3d12.cpp`): MUL_MAT with Q4_0 / Q4_K / Q6_K weights in a
  DEFAULT-heap buffer, activations in a CPU-visible default buffer, everything
  else on the CPU. Kernels `shaders/ggml_d3d12_mmv_*.hlsl`; host tests emulate
  them against ggml's dequantizers; console selftest `d3d12be.flag`
  (`scripts/bench-d3d12-selftest.sh`). Series S: **D2a PASS** on the third run
  (CI package 1.6.0.1125) — 12/12 correct, every decode shape ≥ 102 GB/s with
  the kernel width picked by K; runs 1–2 failed the speed gate and stay
  recorded. Wired into sessions by D2b (entry above).

- **GGUF GPU decode design + probe D1** (#228). Design SSOT
  [`docs/gguf-gpu-decode.md`](docs/gguf-gpu-decode.md): a ggml backend `d3d12`
  owned by xllama (matmul-only first, opt-in), cost model and predeclared D1/D2
  gates. New `gpustep.flag` / `gpustep-inproc.flag` probe (round trip,
  simulated token per model, heap bandwidth, in-XAML run),
  `scripts/bench-gpustep.sh`, `xllama-cli --gpustep` / `--gpustep-verdict`.
  D3D12 plumbing shared in `src/bridge/d3d12_compute.{h,cpp}`. Series S (CI
  package 1.6.0.1117): **D1 = `D2-matmul-only`** — round trip 49.7 µs,
  simulated Coder-3B token 21.16 ms with a CPU sync per split, in-XAML PASS,
  weights belong in DEFAULT heaps. CSV `bench/results/phase15-gpustep-d1.csv`.
  No backend, no tok/s claim. `bench-gpugemv.sh` now deletes a stale `.done`
  before the run.

- **H6.3 multi-row Q4_K GEMV density probe — K3** (#228). New `rows`
  (cs_6_0) and `dot4` (cs_6_4, q8 activations) kernels in `gpugemv.flag`:
  4 rows × 64 threads per group, X in registers, no LDS transpose. Series S
  CI package 1.6.0.1113: `rows` median **143.06 GB/s packed**, `dot4` 136.94,
  G1 PASS 3/3; `wave32` reproduces H6.2 at 25.12. Measure-only: no Session
  GPU backend, no tok/s claim. CSV `bench/results/phase15-gpugemv-h63.csv`.

- **FloppyLM experiment (docs only).** Extreme-compression Tiny GPT
  (`floppy_4mb` class) is not an xllama engine. SSOT
  [`docs/floppylm.md`](docs/floppylm.md); checklist in `ROADMAP.md`.
  [PR #301](https://github.com/gianlucamazza/xllama/pull/301) closed without
  merge on 2026-10-01; this repository keeps no FloppyLM engine. No quality
  or speed claim.
- **llama.cpp `b29c606` → `7fe450e`** (#295, upstream 0.5.0). Host: greedy
  output and final-prefill logits of QAD `lfm25-350m` and `lfm25-1.2b-instruct`
  are bit-identical to the old pin; 264/264 doctest cases. Series S (CI package
  1.6.0.1088): `gguf`, `longchat` and `kvsnap` gates PASS; 1.2B decode 40.03
  vs 40.07 and prefill 109.4 vs 109.6 tok/s on 1.6.0.1072 (sequential A/B, same
  config; `bench/results/2026-09-30-llama-7fe450e.csv`). No headline change.
  The pin adds the `hrm_text` arch (DFM Mimir), which the arch-watch (#275)
  evaluates separately.
- **WS-F microphone PASS** (#241). With an Xbox Wireless headset attached,
  `scripts/probe-mic.sh` captured real audio inside the AppContainer (3 s,
  48 kHz stereo, RMS 0.019). The ASR surface is unblocked; no model ships yet.
  Evidence `bench/results/2026-09-30-mic.json`, `docs/uwp-constraints.md` §10d.
- **Series S catalogue gates** (2026-09-30, CI package 1.6.0.1072,
  `bench/results/2026-09-30-catalogue-gates*`). Bars were fixed before the run.
  - **Phi-4-mini** (`phi4-mini`, #268) joins the catalogue:
    [unsloth/Phi-4-mini-instruct-GGUF](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF)
    Q4_K_M (MIT, ~2.49 GB, HF only), Phi-3 template. H9 6/8 against
    `llama32-3b`'s 5/8, 11.2 tok/s decode, 2765 MB peak.
  - **LFM2.5 QAD Q4_0** (#270): `lfm25-230m` (132.4 tok/s, 236 MB, H9 1/8),
    `lfm25-350m` (101.6 tok/s, 311 MB, H9 4/8) and `lfm25-1.2b-instruct`
    (40.0 tok/s, 783 MB, H9 6/8) now pin Liquid
    [QAD Q4_0](https://www.liquid.ai/blog/qad), with no H9 regression and
    lower peak. `lfm2-2.6b` is unchanged (no QAD published).
- **H9 `grounded_qa` scorer fix** (#243). The task now rejects distributive
  readings ("each", "ciascuno", "per core", …). One full Series S re-run
  (`bench/results/2026-09-30-h9-rescore.jsonl`) is the new H9 source. Only
  `lfm25-230m` Q4_K_M changed (2/8 → 1/8), which ties its QAD Q4_0 and
  returns the 230M to QAD.
  - **Rejected, measured**: MiniCPM5-1B (#267, H9 3/8 against a 6/8 bar) and
    Gemma-3-1B (#269, dominated by `lfm25-1.2b-instruct`) were catalogued for
    the trial and removed again. Neither id ships.
- **Positioning** (#280). Public docs lead with the local-inference stack
  (games + assistants). Chat UI is the demo shell. Honest limits:
  [docs/positioning.md](docs/positioning.md).
- **Main branch governance** (#264, ADR 0002). Ruleset: PR required, four CI
  checks strict, squash-only merges.

## [1.6.0.0] - 2026-09-28

Local embeddings and catalogue-backed Ollama pulls, with one resident session
and shared GUI/API model-write ownership. The unified CI MSVC package is the
Dev Mode release path; upgrades from the current identity preserve LocalState.

- Update llama.cpp to `b29c606` and repair the AppContainer patch and MSVC source
  inventory for the updated dependency.

- Add GGUF embedding inference through the shared resident session and opt-in LAN API:
  Ollama `/api/embed`, legacy `/api/embeddings`, and OpenAI `/v1/embeddings` with float
  or base64 vectors. BGE-M3 Q8_0 and Nomic v2 MoE Q8_0 passed the host 3584 MiB
  memory gate and are catalogued; Qwen3-Embedding-4B Q4_K_M measured 4411 MiB and is
  not catalogued. Series S protocol/memory validation now passes; see the
  [catalogue status and evidence](docs/model-matrix.md#g-embedding-api-catalogue-host-and-series-s-validated). Dedicated embedding throughput and retrieval-quality benchmarks remain open.
- Add catalogue-only Ollama `POST /api/pull` with NDJSON download progress, SHA-256
  verification, serialized pulls, and a load into the shared resident session on success.
- Serialize GUI/API network writes, USB import and rollback with the accepted
  [ADR 0001](docs/adr/0001-model-download-writer.md) atomic RAII permit. Rejected
  writers leave files/markers untouched; preserve adapters and release before
  completion callbacks. Settings and autopilot share model provisioning policy.
- Validate divergent hybrid KV restoration against a cold reference; retain safe
  full-prefill when tail rewind is unsupported and control append-only reuse
  separately. Source-matched console and LAN suites pass; the main CI package
  1.5.6.1041 also passes the shipping API/embedding smoke. These pre-release results are bound to their recorded source/package;
  the exact tagged package gate is recorded in the GitHub release notes.
  Microsoft Store publication remains separate.
- Keep embedding batches serial on the single-slot llama.cpp context; preserve model
  pooling metadata and return normalized vectors with optional dimensions. Fix truncation
  direction for LAST pooling (keep suffix not prefix), add EOS token append when GGUF
  requests it, reject invalid Matryoshka dimensions before inference, and filter embedding
  models from chat UI and POST /v1/chat/completions (400). Ollama library name aliases
  (`bge-m3`, `nomic-embed-text-v2-moe`, `qwen3-embedding:4b`) map to catalogue ids.

- **Research package and XAB baseline.** Added a citable Series S Dev Mode
  report with claim-level provenance, generated evidence tables/figures and a
  release runbook. Added `scripts/run-xab.sh` to compose text, KV, H9 and
  diffusion harnesses. Historical measurements without thermal/power sidecars
  remain explicitly non-production evidence.
- **Demo presentation edit.** Added a reproducible 30-fps hard-cut presentation
  edit for concise README walkthroughs. The raw Device Portal recording and
  its measured capture rate remain the only performance evidence.
- **Catalogue signing and reproducibility evidence.** Store CI now signs the
  bundled model catalogue with the GitHub Actions-held RSA key and the Store
  verifier imports the pinned CNG public-key blob explicitly. The Xbox Series S
  Dev capture in `bench/results/phase17-console-2026-08-26.csv` records three
  post-warm-up runs with model hash, context, TTFT, throughput and peak memory;
  external power and thermal-equilibrium evidence remain separate gates.
- **CI benchmark validation fix.** Closed the CSV-validation loop in
  `build-linux.yml` so the shell `for`/`if` block is syntactically complete and
  all v2 benchmark rows are validated in Linux CI.

## [1.5.6.0] - 2026-08-22

Phase 16 catalogue win plus the pin and probes that landed with it, plus the
SDK transition (SessionHub factory, probe optionals, RoutingPolicy configurability,
Doxygen docs). Product ship path remains **CI MSVC**. Suite is still **10**
console gates.

**Upgrading from 1.5.x is a normal in-place update** (same package identity
`GianlucaMazza.xllama`).

### SDK

- **Modular SDK documentation.** Replaced the monolithic 594-line `docs/SDK.md`
  with 11 focused `.md` files under `docs/sdk/` (`overview`, `session`,
  `inference`, `routing`, `training`, `chat`, `kvstore`, `path`, `platform`,
  `sampling`, `misc`) — 742 lines total, each covering a single public-header
  group.

- **SessionHub factory pattern.** `SessionHub` now has an explicit constructor
  (`SessionHub::ensure_locked` / `reset_locked`) while keeping the
  backward-compatible `session_hub()` singleton. Callers that need explicit
  lifecycle can construct directly; the rest keeps working unchanged.

- **Probe optionals.** `CMakeLists.txt` now gates all probe sources under
  `option(XLLAMA_BUILD_PROBES "Build benchmarking probes" ON)`. CLI `--membw`,
  `--diskbw`, `--ramceil`, `--gpubw`, `--gpugemv` and the headless `.flag`
  files are absent when built with `-DXLLAMA_BUILD_PROBES=OFF`.

- **RoutingPolicy configurability.** All five routing gates (`dml_text_model_ok`,
  `decide`, `allow_kind`, `reuse_kv_kind`, `reuse_kv_model`) are now
  `std::function` callbacks on `RoutingPolicy`, with member wrappers dispatching
  through them. `default_policy()` returns a fully-configurable instance. Free
  functions (`dml_text_model_ok()`, `decide_routing()`, etc.) wrap the
  lazy-static default for backward compat.

- **Doxygen comments.** All 34 public headers in `include/xllama/` now carry
  `///` Doxygen documentation on every struct, class, method, and field.
  `InferenceParams` / `InferenceResult` fields rewritten to fix duplicate
  `abort_flag` declaration and add `///` on every member.

### Added

- **H6.2 wave32 Q4_K GEMV density probe** (`gpugemv.flag`,
  `shaders/gpugemv_q4k_wave32.hlsl`). Measure-only, not a Session GPU backend.
  Series S CI MSVC `1.5.5.922`: G1 PASS, `wave32` median **25.4 GB/s packed**
  (retimed naive 1.96). **K2 park** — G2 stays 40. CSV
  `bench/results/phase15-gpugemv-h62.csv`.
- **Store D1 App vs Game spike** on Series S (`lfm25-350m`, same package).
  App GPU budget **691 vs 3801 MB**; long-gen decode ~87 vs ~95 tok/s; peak
  320 MB both. Listing should request **Game** metadata. CSV
  `bench/results/store-app-vs-game-2026-08-21.csv`.
- **`validate-console.sh store`** — Store SKU smoke (catalogue download + GGUF
  chat + `set_api` reject). Not one of the 10 Dev Mode hardware gates. **PASS**
  2026-08-21 on CI Store SKU `1.5.5.928` (Game); Dev SKU restored after.
- **Store Phase 2 pack:** EN listing copy, age notes, and operator
  steps (`docs/release-readiness.md`); GitHub Pages privacy URL
  `https://gianlucamazza.github.io/xllama/privacy.html`; Settings link + Issues
  template to report inappropriate generated content (Store policy 11.16).
  The Partner Center reservation and Store ID were removed from public docs. Dev Mode identity unchanged. Public description and age / generative-AI notes in `docs/release-readiness.md` §9/§11.
- **`include/xllama/json_utils.h`** — header-only JSON string helpers:
  `json_escape()` (canonical) and `json_read_string()` with full `\uXXXX`
  decode (including surrogate pairs → UTF-8). Replaces 7 duplicated
  implementations across the tree.
- **`src/bridge/decode_loop_ort.h`** — consolidated ORT GenAI decode loop.
  Mirrors the structure of `src/bridge/decode_loop.h` (llama path).
- **`src/bridge/ort_common.h`** — shared ORT setup helpers (SEH translator,
  log callback registration).
- **CI ASan lane** (`build-linux.yml` job `asan`): workflow_dispatch-only.
  Builds with the `linux-asan` CMake preset (Debug + ASan + UBSan) and runs
  the full test suite under sanitizers.
- **`tests/test_json_utils.cpp`** — 11 test cases covering json_escape
  (quotes, backslash, control chars → `\uXXXX`, mixed content),
  json_read_string (all escapes, `\uXXXX`, surrogate pairs, lone surrogates,
  unterminated strings, unknown escapes lenient), and round-trip
  (escape → read_string → original).
- **`include/xllama/cancel_policy.h`** — `CancelTarget` enum +
  `cancel_target()` precedence function (image > training > text). The generic
  "a job is running" flag is set by all three, so the specific flags are the
  only ones that identify the job. Exhaustively tested on the host
  (`tests/test_cancel_policy.cpp`, all eight combinations of the three flags).
- **Autopilot op `mark`** — a rendez-vous for screenshot capture. The app writes
  a label to `LocalState\autopilot-mark.txt` and blocks; the host polls for the
  file, takes its Device Portal screenshot, and deletes the file to release the
  script.
- **Autopilot op `show_pane`, and a guard against the crash designing it
  exposed.** Settings, History and the image viewer are all `ContentDialog`s and
  none was reachable from the autopilot. The guard is product code: nothing
  checked whether a dialog was already open, and a second one throws inside a
  `fire_and_forget`, whose `unhandled_exception()` calls `std::terminate()`.
  `AutopilotAction` gained a dedicated `label` field. Ops 15 → 17.

### Fixed

- **json_escape triplicated across 7 TUs with divergent behavior.** Consolidated
  into `include/xllama/json_utils.h` (single canonical implementation, full
  `\uXXXX` control-char escaping). All callers now use `xllama::json_escape`.
  The training job parser (`src/bridge/training.cpp`) was also upgraded to
  decode `\uXXXX` (including surrogate pairs → UTF-8) via the new
  `json_read_string` helper — previously `\u0041` was passed through verbatim
  as `u0041`, a correctness gap for non-ASCII dataset paths/names.
  `device_train.cpp`'s `result.json` writer (which passed control chars raw,
  producing invalid JSON) is now fixed. Full round-trip tested
  (`tests/test_json_utils.cpp`, 11 cases).

- **ORT stateless path silently ignored stop_sequences.**
  `run_inference_ort` (inference.cpp) never checked `params.stop_sequences`,
  while `OrtSession::run_decode` did. Both paths now share the consolidated
  `decode_loop_ort.h` loop which applies stop sequences after each iteration
  (same semantics as llama.cpp: the stop-triggering token IS counted).

- **ORT decode loop duplicated** between `run_inference_ort` (inference.cpp)
  and `OrtSession::run_decode` (session.cpp) — the exact pattern the project
  had already fixed on the llama side. Extracted into
  `src/bridge/decode_loop_ort.h` (header-only, same structure as
  `decode_loop.h` for llama).

- **SEH translator and OgaSetLogCallback duplicated** between inference.cpp
  and session.cpp. Extracted into `src/bridge/ort_common.h`
  (`install_se_translator()`, `register_oga_logging()`).

- **The B button no longer drops out of the app.** On Xbox an unhandled
  `BackRequested` is the shell's cue to suspend and return to Home, and the
  handler only marked the event handled while an inference was running — so a
  B press on an idle chat closed xllama with no warning. Completed turns are
  already on disk, so this cost the typed-but-unsent prompt, the KV cache and a
  full model reload, not the conversation. Every `BackRequested` is now
  handled: B cancels a running reply and otherwise does nothing; leaving the
  app stays on the Xbox (Guide) button (`uwp/MainPage.cpp`,
  `docs/uwp-constraints.md` §10e, `docs/using-the-app.md`).

## [1.5.5.0] - 2026-08-20

Phase 16 catalogue win plus the pin and probes that landed with it. Product
ship path remains **CI MSVC**. Suite is still **10** console gates.

**Upgrading from 1.5.x is a normal in-place update** (same package identity
`GianlucaMazza.xllama`).

### Added

- **Phase 16 model-scouting campaign** (`docs/phase16-model-scouting.md`) and
  its first shipped result: catalogue entry **`lfm25-230m`** (LFM2.5-230M
  Q4_K_M, direct from LiquidAI so the LFM Open License travels with the
  weights). Console-measured on Series S at **119.2 tok/s decode / 241 MB peak
  / H9 2/8** — it becomes the **floor** tier, displacing `gemma3-270m` at
  1.55× its decode and 127 MB less peak, at one H9 task below it. The
  first-launch default stays `lfm25-350m`, which is slower and heavier but
  scores 4/8: the default trades throughput for capability deliberately.
  Evidence `bench/results/phase16-gguf.csv`, `bench/results/phase7-h9.jsonl`.
- **`gemma3-270m` H9 measured for the first time (3/8).** Its `model-matrix`
  §A1 cell had carried `—` since the model was catalogued, which is what made
  the floor-tier comparison uncomputable until now.
- **MiniCPM5 chat renderer** (`model_is_minicpm5`: template `<s>` BOS +
  no-think prefill). Host T1 passes both halves; T3 console bench was not
  booked this campaign, so `minicpm5-1b` is **not** in the catalogue.
- **`diskbw` NVMe probe** (`diskbw.flag` / `scripts/bench-diskbw.sh`). Series S
  unbuffered read ~2.0 GB/s sequential / 1.55–1.76 GB/s random 2 MiB. SSD
  streaming is real, narrow, and not a product path
  (`docs/ssd-inference-assessment.md`).
- **WS-F microphone probe** (`mic.flag` / `scripts/probe-mic.sh`).
  `AudioGraph` opens under AppContainer; `AccessDenied` did not fire; no
  headset was attached (`DeviceNotAvailable`). Not a verdict — #241 stays
  open. `docs/uwp-constraints.md` §10d.
- **Markdown formatting is gated in CI**, pinned to `prettier@3.9.6` alongside
  the existing `clang-format==22.1.5`, over every tracked `*.md`
  (`.prettierrc`, `.prettierignore`). The repo had no Markdown formatter and
  had drifted; the whole corpus was formatted once in the same change.

### Changed

- **`llama.cpp` pin `6d5a910` → `0865990` (b10333, #244)** with UWP glue
  (`llama-kv-cache-msa.cpp`, `llama_model_params.load_mode`, sampler
  `n_vocab` on penalties). Phase 16 WS-B had closed without a bump — both
  desk `arch:not-in-pin` flags were refuted at the GGUF header — and this
  Dependabot bump is independent of that kill.
- **H5 BitNet/low-bit survey closed NO-GO** (2026-08-10). The pin carries the
  `bitnet` arch; no sub-4B model trained at ≤2 bits publishes weights.
- **Phase 16 WS-E (embeddings) closed** — S-gate FAIL, no named consumer.
  Capability exists in the pin (`nomic-bert`); the product has no surface.
  Tracked as #242.

### Fixed

- **Documentation drift found by the Phase 16 audit**: `model-matrix` §D
  claimed `H2 open` while §A3 of the same file recorded H2 FAIL; its "Last
  updated" stamp predated its own newest content; §G still listed a shipped
  MSIX as an open gap; `benchmarks.md` cited a stale `llama.cpp` pin;
  `recommended-config.md` enumerated a four-gate console suite that has been
  ten gates since v1.5.4.0; and the Phase 16 campaign doc had wrongly listed
  H5 (BitNet) as closed when it is an open desk survey.
- **`deploy.sh` stop/start** actually stop and start; an unreachable console
  and a missing CSRF token now fail instead of claiming success.
- **Wine 11.15**: `ensure-cppwinrt-pin.sh` prefers the native cppwinrt at the
  pin. `quantize.sh` pointed at a tree we never build.
- **CI**: `check-coherence.py` asks git which Markdown we own; shellcheck is
  pinned; the clang-cl ggml patch is versioned instead of carried untracked.
