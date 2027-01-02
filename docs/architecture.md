# Architecture

Current component and data-flow map for xllama. This is the **SSOT for how the
system is put together** (module boundaries, backend dispatch, provisioning). It
complements the frozen [technical-report.md](technical-report.md) (a v1.0 narrative
snapshot), the perf SSOT [benchmarks.md](benchmarks.md), and the AppContainer
constraints SSOT [uwp-constraints.md](uwp-constraints.md) — those own the numbers
and the sandbox limits; this file owns the structure.

## Find a contract

- **Product behaviour** → [UWP front end](#uwp-front-end-summary),
  [LAN endpoint](#lan-http-endpoint-openai-compat) and [build variants](#build-variants-and-versioning).
- **Inference engine** → [runtime dispatch](#inference-backends-and-runtime-dispatch),
  [KV reuse](#kv-cache-reuse-both-backends), [session admission](#session-memory-admission)
  and [streamed CPU admission](#streamed-cpu-memory-admission).
- **Experimental results** → [probes](#probe-suite-bandwidth-heap-disk-gpu),
  [logit parity](#logit-parity-harness) and [model validation](#model-validation-ladder-best-practice).
- **Changing a contract** → [invariants](#invariants), [host tests](#unit-test-map-host-suite)
  and [headless flags](#uwp-headless-flag-registry).

## Two pillars, two targets, one core

xllama has two **platform pillars** that share C++ contracts but do not share
execution loops:

| Pillar                     | Role                              | Hot path                                                             |
| -------------------------- | --------------------------------- | -------------------------------------------------------------------- |
| **Inference**              | Chat, diffusion, LAN API, benches | `Session` / `run_inference` (forward-only)                           |
| **Training** (exploration) | Produce adapters / merged GGUF    | `TrainingJob` → host PEFT or bounded ggml-opt partial FT → artefacts |

Training never runs inside `generate()`. Inference never runs backward. Artefacts
flow **training → disk → inference load** (same GGUF path as catalogue models).

The shared core is platform-agnostic C++17; front-ends are thin:

- **Core library** (`src/bridge/`, headers in `include/xllama/`) — Linux + UWP.
  The [Lantern Gate demo](../demo/lantern-gate/README.md) keeps the portable
  quest and input rules under `demo/lantern-gate/`. Its Win32 front end renders
  authored replies or streamed local GGUF text through Direct2D and DirectWrite.
  The scene polls `Dialogue` with a turn ID, discards late updates and owns
  quest state independently of the generated text.
  The experimental [GDK PC smoke](reuse-in-a-game.md#gdk-pc-smoke) links the same core into a Windows test executable.
  No WinRT in the headers.
- **Host front-ends** — `xllama-cli` (inference + `--validate-train-job` /
  `--train-job`), doctest suite, `training/host/` PEFT runner.
- **UWP app** (`uwp/`) — inference UI and headless bench/diffuse/membw/train
  drivers. The llamacpp/unified variants compile the ggml-opt partial-FT
  engine (Lane B, gates PASS); it is not part of the chat hot path.

Header modules (`include/xllama/`), all WinRT-free so they are host-testable:

| Header                             | Owns                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `session_spec.h`                   | `resolve_session_params`, `same_load`, `reusable_load` — one catalogue→session resolver for GUI, API and pull; the hub reuses only the same load (ADR 0007)                                                                                                                                                                                                                                                                                                                                           |
| `session.h` / `inference_params.h` | `Session`/`SessionParams`, `InferenceParams/Result` (`echo_stdout`, the `resolve_max_length` #130 ladder), `Backend` enum                                                                                                                                                                                                                                                                                                                                                                             |
| `dialogue.h`                       | Experimental [asynchronous NPC dialogue](reuse-in-a-game.md#asynchronous-dialogue) on one resident session                                                                                                                                                                                                                                                                                                                                                                                            |
| `session_hub.h`                    | `SessionHub` — the ONE process-wide resident-Session owner (GUI + LAN API); locking + `generation` contract                                                                                                                                                                                                                                                                                                                                                                                           |
| `session_residency.h`              | Who holds the resident session (GUI or API) and what an Ollama `keep_alive` may do to it: the console app's session never expires or unloads                                                                                                                                                                                                                                                                                                                                                          |
| `transient_job.h`                  | Fit-or-release for a job that loads per use (image, transcription, rerank): release the resident session only when the catalogue `headroom_mb` does not fit (#548, ADR 0016)                                                                                                                                                                                                                                                                                                                          |
| `compute_admission.h`              | Process-wide RAII lease for resource-heavy jobs across UI and LAN API; acquire before `session_hub().mtx` (ADR 0008)                                                                                                                                                                                                                                                                                                                                                                                  |
| `session_preload.h`                | Background pre-load of the resident session: admission, skip log lines, retry when the permit is released (#850) or another pre-load ends (#878)                                                                                                                                                                                                                                                                                                                                                      |
| `api_connection.h`                 | Bounded LAN in-flight slots and the HTTP 200/503 mapping for a compute admit (ADR 0008)                                                                                                                                                                                                                                                                                                                                                                                                               |
| `api_port.h`                       | LAN API default port and the console bind range; `scripts/lan_api_defaults.py` reads it for the harnesses                                                                                                                                                                                                                                                                                                                                                                                             |
| `api_failure.h`                    | HTTP status for an exception that escapes a LAN API route: 400 only for a Json accessor failure, 503 out of memory, else 500 (#591)                                                                                                                                                                                                                                                                                                                                                                   |
| `api_activity.h`                   | `ApiActivity` — live LAN API traffic view for the console UI: in-flight request and busy rejections, one mutex                                                                                                                                                                                                                                                                                                                                                                                        |
| `api_discovery.h`                  | `/health` capabilities, `response_formats` and `runtime`; `/v1/models` per-model fields; `/api/catalog` entries (`catalog_lists_entry`)                                                                                                                                                                                                                                                                                                                                                               |
| `api_ollama.h`                     | Native Ollama `/api/chat` and `/api/generate`: checks and translates the body into the OpenAI chat request before compute admission; `ollama_chat_model`                                                                                                                                                                                                                                                                                                                                              |
| `api_sampling.h`                   | `kApiSamplingFields` — the sampling fields a chat request may set: validation, copy into the params, and the `/health` `sampling` list (#609)                                                                                                                                                                                                                                                                                                                                                         |
| `sse.h`                            | SSE and chunked framing for streamed chat; `ChatWire` and `chat_terminal_frames` (one terminal write: error, `[DONE]` on OpenAI, final chunk); keepalive comments                                                                                                                                                                                                                                                                                                                                     |
| `llama_patches.h`                  | `kLlamaPatches` — the llama.cpp patches every build applies; `/health` `runtime.patches` reports them                                                                                                                                                                                                                                                                                                                                                                                                 |
| `debug_dashboard.h`                | Optional debug dashboard snapshot: compose real hub / LAN / inference readings; missing sources stay `unavailable`                                                                                                                                                                                                                                                                                                                                                                                    |
| `sampling.h`                       | `SamplingConfig`, shared defaults; CLI/bench and GUI/API init from it (#125)                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `model_sampling.h`                 | Per-model sampling (catalogue `sampling`) and the layer order: global < model < user < request                                                                                                                                                                                                                                                                                                                                                                                                        |
| `training.h` / `training_params.h` | `TrainingJob`/`TrainingResult`, stages, device gates, job JSON                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `device_train.h`                   | Lane B engine API: `run_device_train_job`, progress callbacks, filters                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `personalize.h`                    | Phase 11 helpers: last-block filter, job builder, sample count, manifest JSON                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `preference_capture.h`             | Preference JSONL format + append (Like/Dislike/Correct + API)                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `chat_prompt.h`                    | `ChatFormat`, `chat_format_for`, `apply_stop_sequences`                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `reasoning_budget.h`               | #680 reasoning budget: value and room rules, the injected close, `ReasoningBudgetMeter` (driven by `decode_loop.h`); which models take one and the GUI's `chat_reasoning_budget` are in `reasoning_control.h`                                                                                                                                                                                                                                                                                         |
| `reasoning_control.h`              | `decide_reasoning` — per-request reasoning (`reasoning_effort`, `enable_thinking`, Ollama `think`) against what the template allows (#648)                                                                                                                                                                                                                                                                                                                                                            |
| `thinking_split.h`                 | `split_thinking` and `ThinkingStreamSplitter` — `<think>` reasoning vs content, batch and streamed                                                                                                                                                                                                                                                                                                                                                                                                    |
| `stop_sequence_filter.h`           | Withholds a partial stop sequence from a streamed reply; stream-side counterpart of `apply_stop_sequences`                                                                                                                                                                                                                                                                                                                                                                                            |
| `tool_request.h`                   | `parse_plain_chat` and the tool-transcript parser: roles (`developer` as system), text-part content, legacy `functions`                                                                                                                                                                                                                                                                                                                                                                               |
| `tool_transcript.h`                | OpenAI tool-proposal transcript types, WinRT- and llama-free                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `tool_template.h`                  | Renders and parses a tool-proposal turn through the GGUF chat template; the only file that includes llama.cpp `common/chat.h`                                                                                                                                                                                                                                                                                                                                                                         |
| `train_render.h`                   | Renders tool-calling training samples through the GGUF's own template and tokenizer (`xllama-cli --render-train-samples`): the prompt a proposal sends, the assistant turn after it, and the token ids a loss mask splits exactly                                                                                                                                                                                                                                                                     |
| `routing_policy.h`                 | `decide_routing`, `gpu_ready_for_routing`, `kv_reuse_supported_for_model`, prompt budget                                                                                                                                                                                                                                                                                                                                                                                                              |
| `rerank.h`                         | Rerank params/results, the cross-encoder pair layout llama-server uses (`build_rerank_pair`) and its truncation, result order (#558)                                                                                                                                                                                                                                                                                                                                                                  |
| `api_rerank.h`                     | `POST /v1/rerank` request fields, refusals and reply (#558)                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `embedding.h`                      | Embedding params/results, pooling-aware trim, normalization and float32 base64                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `api_pull_policy.h`                | Trusted catalogue pull admission and API-only pull gate                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `withdrawn_models.h`               | Catalogue ids that must not be downloadable; the manifest loader and `api_pull_model_allowed` drop them                                                                                                                                                                                                                                                                                                                                                                                               |
| `model_write.h`                    | Shared atomic RAII writer permit; guarded marker publication and stale-base cleanup                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `atomic_file.h`                    | Durable replace for chat history, personalization publication, KV snapshots, model rollback and PNG output: sibling `.tmp`, device flush, then `MoveFileExW(REPLACE_EXISTING \| WRITE_THROUGH)` on Windows or `rename` plus a parent-directory `fsync` on POSIX. `ReplaceStatus` names the failed step and keeps errno / `GetLastError`. A Windows delete has no write-through flag; [uwp-constraints.md §10](uwp-constraints.md#10-win32-apis-available-in-winapi_partition_app-xbox-developer-mode) |
| `model_provision.h`                | `dir_satisfies_expected_files`, `normalize_model_path`                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `model_file_plan.h`                | Per-file catalogue pin check; `files[].role`; `weight_pins_verified`; `gpu_tree_ready_for_routing`; `first_unsatisfied_pin` (USB import)                                                                                                                                                                                                                                                                                                                                                              |
| `moe_expert_cache.h`               | Portable Reader, byte budget, read-only leases. One coordinator thread acquires and releases; workers only read. Storage outlives the cache until the last lease is released.                                                                                                                                                                                                                                                                                                                         |
| `moe_expert_stream.h`              | Optional CPU expert streaming (#480, `XLLAMA_ENABLE_MOE_STREAMING` with `patches/moe/`): routed expert tensors go to the ggml CPU expert-stream buffer type, the loader leaves them in the file, and CPU `MUL_MAT_ID` leases one expert at a time from `moe_expert_cache.h`. See [streamed CPU memory admission](#streamed-cpu-memory-admission). Read failures fail the decode.                                                                                                                      |
| `moe_streaming.h`                  | Optional SSD expert streaming: routed tensor roles per architecture, checkpoint pins admitted only from the bundled catalogue (plan: `docs/superpowers/plans/2026-11-16-moe-streaming-all-models.md`)                                                                                                                                                                                                                                                                                                 |
| `manifest_merge.h`                 | `merge_manifest_entries` (per-entry catalogue override)                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `membw.h`                          | `measure_membw` (STREAM-style bandwidth probe)                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `grammar_spec.h`                   | `GrammarSpec` — a tool template's grammar and triggers for one generate (ADR 0005)                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `inference.h`                      | `run_inference`, `write_bench_csv` — the public inference entry point                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `inference_progress.h`             | Prefill-done + decode-progress logs and the stall watchdog (`XLLAMA_INFER_STALL_TIMEOUT_S`, default 180 s)                                                                                                                                                                                                                                                                                                                                                                                            |
| `http_framing.h`                   | `parse_http_head` — exact LAN API request framing and deadlines (ADR 0006); the JSON, NDJSON and CORS-preflight reply heads                                                                                                                                                                                                                                                                                                                                                                           |
| `api_route.h`                      | `resolve_api_route` — the LAN API route table: method and path to handler; `uwp/api-server.cpp` holds no path literal                                                                                                                                                                                                                                                                                                                                                                                 |
| `prompt_budget.h`                  | `fit_prompt` for plain chat, `fit_tool_transcript` for a tool proposal — both exact, both on the resident tokenizer                                                                                                                                                                                                                                                                                                                                                                                   |
| `context_shift.h`                  | #169 / #723 context-shift admission, in-place vs hybrid/recurrent rebuild mode, and turn-aligned eviction                                                                                                                                                                                                                                                                                                                                                                                             |
| `memory_admission.h`               | Pre-load GGUF memory admission: weights, KV and compute buffers from llama.cpp's dry run against the app limit and GPU budget                                                                                                                                                                                                                                                                                                                                                                         |
| `tool_budget.h`                    | Tool-proposal overflow 400 with the baseline and tool token contribution, plus a field when one component exceeds the budget                                                                                                                                                                                                                                                                                                                                                                          |
| `autopilot.h`                      | `AutopilotAction`, `validate_autopilot_script` — console gate contract (WinRT-free)                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `json_utils.h`                     | `json_escape`, `json_read_string` with `\uXXXX` decode (surrogate pairs) — canonical JSON helpers                                                                                                                                                                                                                                                                                                                                                                                                     |
| `asr.h`                            | Whisper `Transcriber` on prepared audio only; request check, forced prompt and hint window (#555, #911); reference temperature fallback on a failed decode (#1093)                                                                                                                                                                                                                                                                                                                                    |
| `audio_pcm.h`                      | Speech input audio: WAV parse (untrusted upload), downmix, resample to 16 kHz, energy check and trim for Whisper; the only maker of `AsrInput`, 30 s cap (#555, #911)                                                                                                                                                                                                                                                                                                                                 |
| `mic_select.h`                     | Which microphone speech input records from: the system default unless a device is pinned; a missing pinned device falls back and says so (speech-to-text P3)                                                                                                                                                                                                                                                                                                                                          |
| `dictation.h`                      | GUI dictation decisions: setup state (no default language or model), transcription models and their label, insertion at the caret, outcome and status lines, consent refusal, autopilot clip name (ADR 0016 §7)                                                                                                                                                                                                                                                                                       |
| `local_knob.h`                     | LocalState knob, input and job-status files: read, write, strict integer parse; probe receipts (`write_local_receipt`: body, then the `.done` marker)                                                                                                                                                                                                                                                                                                                                                 |
| `receipt_format.h`                 | Receipt bodies of the WinRT-only probes (bench-kv CSV, mic JSON, diffuse CSV, asr JSON) as pure formatters                                                                                                                                                                                                                                                                                                                                                                                            |
| `content_filter.h`                 | Basic Store SKU generated-content filter (packaged phrase list, not a classifier) and the mature-content opt-in knob                                                                                                                                                                                                                                                                                                                                                                                  |
| `app_settings.h`                   | settings.json model: parse, format, and the ranges the Settings dialog uses                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `benchmark_identity.h`             | `declared_benchmark_host` — an operator hardware declaration becomes a `-declared` label, never detection                                                                                                                                                                                                                                                                                                                                                                                             |
| `cancel_policy.h`                  | `CancelTarget` + `cancel_target()` — which running job a cancel request targets                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `stability_attribution.h`          | Image-dialog §IV.a credit: `kStabilityAttribution`, `show_stability_attribution` (licence, else `sd-turbo` id family)                                                                                                                                                                                                                                                                                                                                                                                 |
| `kv_store.h`                       | `KvStore` — on-disk KV snapshot pool (3 files / 192 MB, LRU, fingerprinted)                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `logit_dump.h`                     | Logit-parity harness: portable float32 dump + JSON sidecar, shared by both backends                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `tensor_capture.h`                 | #420 opt-in prefill tensor capture: name-pattern spec, byte budget, `.f32` records + manifest; ADR 0010 first-layer `MUL_MAT` operands                                                                                                                                                                                                                                                                                                                                                                |
| `ramceil.h`                        | `probe_ram_ceiling` — heap ceiling probe (commits in steps, records platform counters)                                                                                                                                                                                                                                                                                                                                                                                                                |
| `diskbw.h`                         | `measure_diskbw` — NVMe/disk bandwidth probe (sequential + random patterns)                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `d3d12_capabilities.h`             | The device and queue capability receipt (feature level, shader model, binding tiers, UMA, wave ops, budget, the backend queue's creation and timestamp results) and its JSON form; read on demand from the backend's device                                                                                                                                                                                                                                                                           |
| `d3d12_dyn.h`                      | Dynamic d3d12.dll entry-point resolve (PE hygiene for AppContainer)                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `speculative.h`                    | `prompt_lookup_draft` — Phase 15 W2 draft-free prompt lookup (pure, host-testable)                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `prefix_snapshot.h`                | `plan_prefix_snapshot` — hybrid-cache prefix restore (longest shared checkpoint, #601) vs #170a rewind vs full prefill; checkpoint grid and budget (pure, host-testable)                                                                                                                                                                                                                                                                                                                              |
| `gpubw.h`                          | Phase 15 W3: GPU STREAM probe helpers + kill gate (#211)                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `gpugemv.h`                        | Phase 15 H6.1–H6.3: Q4_K GEMV density probe, naive/wave32/rows/dot4 kernels (#228)                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `gpustep.h`                        | GGUF GPU decode probe D1: model shapes, cost model, D1 gates and ladder ([gguf-gpu-decode.md](gguf-gpu-decode.md))                                                                                                                                                                                                                                                                                                                                                                                    |
| `ggml_d3d12.h`                     | ggml backend `d3d12`: registration, `supports_op` rules, q8 activations, kernel emulation, selftest, opt-in dispatch/layer timing ([gguf-gpu-decode.md](gguf-gpu-decode.md))                                                                                                                                                                                                                                                                                                                          |
| `d3d12_quant_cache.h`              | Identity-keyed cache of CPU-quantized activations shared by matmuls in one d3d12 graph submission                                                                                                                                                                                                                                                                                                                                                                                                     |
| `d3d12_q8_quant.h`                 | Host twin of GPU q8 activation quantization (ADR 0017 E1): integer `div_rn` / `f16_rn`, q8_0 AVX2 amax tree, q8_K 32-lane max tree. Host only; no kernel, knob or backend path ([#753](https://github.com/gianlucamazza/xllama/issues/753))                                                                                                                                                                                                                                                           |
| `d3d12_submission.h`               | D3D12 submission protocol without D3D12 types: `Submission` (the one place that decides complete, removed or pending after `ExecuteCommandLists`), `WaitPolicy`, `kSubmissionWaitLimit` (5 s), the marker a queue must accept, and the probe campaign slot                                                                                                                                                                                                                                            |
| `d3d12_fault_probe.h`              | Console fault probe (`d3d12fault.flag`, #714): the flag reader (optional weight size, #882), receipt of one stalled d3d12 `MUL_MAT` submission with memory at each stage, its JSON, and the pass rule `d3d12_fault_probe_passes` ([gguf-gpu-decode.md](gguf-gpu-decode.md#console-fault-probe-d3d12faultflag))                                                                                                                                                                                        |
| `d3d12_queue_probe.h`              | Console queue probe (`d3d12queues.flag`, #941): the five campaigns' sequence tables (queues; backend-like state before COPY; the backend's init through one stage, `kD3d12InitStages`; that init, then the capture's COMPUTE create and release; the selftest, then COMPUTE and DIRECT queues kept or released, repeated), one receipt, its JSON, the flag, and each campaign's classifier ([gguf-gpu-decode.md](gguf-gpu-decode.md#console-queue-probe-d3d12queuesflag))                             |
| `cli.h`                            | `parse_cli_args` — Linux command-line parsing                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `platform.h`                       | `log_output`, `detect_threads(_llama)`, `peak_working_set_mb`, `gpu_mem_info`                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `path_utils.h`                     | `resolve_model_path`, `first_gguf_in_dir` / `pick_gguf` (one model per directory, #722), `model_uses_llama_backend`                                                                                                                                                                                                                                                                                                                                                                                   |
| `utf8_utils.h`                     | `utf8_to_wstring`, `wstring_to_utf8` (Windows/UWP)                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `api_policy.h`                     | `classify_api_tools` — a tool proposal is text in the response; the process does not execute tools. Also `response_format` support, numeric and token-limit checks, and `options.num_ctx` bounds                                                                                                                                                                                                                                                                                                      |
| `capture_probe.h`                  | GraphicsCapture availability probe (metadata only; never starts a capture)                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `catalog_trust.h`                  | Catalogue signature types used by the UWP downloader                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `ort_raii.h`                       | RAII `unique_ptr` for `Oga*` types (ORT GenAI C API, UWP path)                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `llama_raii.h`                     | RAII `unique_ptr` for `llama_*` types (llama.cpp, Linux + UWP)                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `llama_batch.h`                    | Fills a `llama_batch_ext` for `llama_process`: positions and output rows of sequence 0                                                                                                                                                                                                                                                                                                                                                                                                                |
| `diffusion/png_writer.h`           | PNG writer for diffusion output                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `diffusion/half.h`                 | Half-precision float utilities                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `diffusion/euler_scheduler.h`      | Euler scheduler (header-only, golden-vector unit-tested)                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `diffusion/lcm_scheduler.h`        | Opt-in LCM scheduler (header-only; unused until `diffuse-lcm.txt` = 1)                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `diffusion/clip_tokenizer.h`       | CLIP BPE tokenizer for diffusion                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `diffusion/request.h`              | Image request contract (steps, seed) shared by the dialog, the LAN API, autopilot and the pipeline                                                                                                                                                                                                                                                                                                                                                                                                    |

Bridge sources of note under `src/bridge/`: `session.cpp` (public factory),
`session_llama.cpp` and `session_ort.cpp` (one per backend), `inference.cpp`,
`training.cpp`, `device_train.cpp`, `personalize.cpp`, `preference_capture.cpp`,
`sampler_chain.h` / `ort_sampling.h` (one sampler chain per backend),
`decode_loop.h` (one prefill and one generation loop, shared by
`run_inference_llama` and `LlamaSession::generate`; prefill/decode progress
and the stall watchdog live in `inference_progress.h`),
`llama_gpu.h` (the one place an `n_gpu_layers` request becomes llama.cpp
params for the d3d12 backend, plus persistent CPU threadpools for split graphs;
used by both of the above),
`prompt_tokenize.h` (how `run_inference_llama` tokenises its prompt: template
markers are special tokens only for a request built by `apply_chat_template`,
`chat_prompt.h`; the CLI `--chat` path and the headless text bench both use it),
`decode_loop_ort.h` (consolidated ORT GenAI decode loop — replaces duplicated
loops in `run_inference_ort` and `OrtSession::run_decode`; stop sequences now
applied to the stateless path),
`ort_common.h` (shared ORT setup: SEH translator + `OgaSetLogCallback`),
`chat_prompt.cpp` (`ChatFormat`, `chat_format_for`, `apply_stop_sequences`),
`bench.cpp` (bench CSV writer with `run_index` for per-run variance),
`embedding.cpp` (pooling-aware trim, vector normalization and base64),
`platform.cpp` (`log_output` — writes `xllama.log` in UWP),
`path_utils.cpp` (`resolve_model_path` — LocalState + InstalledPath fallback),
`utf8_utils.cpp` (utf8 ↔ wstring),
`cli.cpp` (CLI argument parsing),
`prompt_budget.cpp` (`fit_prompt` and `fit_tool_transcript`),
`tool_budget.cpp` (tool-proposal overflow 400 text),
`tool_request.cpp`, `tool_template.cpp`, `tool_transcript.cpp` (client-side tool proposals, [ADR 0004](adr/0004-tool-proposals.md)),
`autopilot.cpp` (`ApRun` driver),
`kv_store.cpp` (KV snapshot pool with LRU eviction),
`membw.cpp` (STREAM-style CPU bandwidth probe),
`diskbw.cpp` (NVMe disk bandwidth probe),
`ramceil.cpp` (heap ceiling probe),
`gpubw.cpp` (GPU STREAM probe D3D12 driver),
`gpugemv.cpp` (Q4_K GEMV density probe D3D12 driver),
`gpustep.cpp` (GGUF GPU decode probe D1 driver),
`d3d12_compute.cpp` (shared D3D12 device, buffers, root signature and fence
helpers for the GPU probes and the d3d12 backend; `CommandContext` creates the
queue, allocator, list and fence that the probes and the backend's `Gpu` both
derive from; Windows-only, empty on Linux),
`dxgi_video_memory.h` (the one DXGI adapter lookup and local video-memory
query, used by `gpu_mem_info`, the backend's device memory, the capability
receipt and the probes; Windows-only),
the ggml backend `d3d12` (Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS MUL_MAT with q8
activations and Q6_K GET_ROWS on D3D12, plus two opt-in ops behind LocalState
knobs: F32 bias ADD (`d3d12-bias-add.txt`) and plain F32 ROPE (`d3d12-rope.txt`,
CPU-computed cos/sin table; llama builds only, Windows-only, empty on Linux) in
`ggml_d3d12_init.cpp` (`init_gpu` and its stages, the `Gpu` singleton, the
supplied device), `ggml_d3d12_buffers.cpp` (`D3D12_Host` and `D3D12_Weights`
buffers and buffer types), `ggml_d3d12_graph.cpp` (backend interface and graph
compute), `ggml_d3d12_device.cpp` (device, registry, public entry points) and
`ggml_d3d12_selftest.cpp` (selftest cases and runners, device capabilities),
which share `ggml_d3d12_gpu.h` (`struct Gpu`, its fields grouped as `init`, `options`,
`pipelines`, `timing`, `scratch`, `lifetime` and `stats`; the PSO table and the helpers more
than one of them uses, in `xllama::d3d12_detail`),
`ggml_d3d12_rules.cpp` (the backend's pure placement rules: which ops, types
and shapes it takes), `ggml_d3d12_emulation.cpp` (host emulation of the MMV and
GET_ROWS shaders), `ggml_d3d12_report.cpp` (selftest CSV, dispatch, layer and
phase log lines, knob parsing) and `ggml_d3d12_stub.cpp` (the backend's entry
points where there is no D3D12); these four build on Linux too, in llama builds
([stage 3 split](superpowers/plans/2026-12-01-d3d12-stage3-split.md)),
`ggml_d3d12_transfer.h` (the backend's weight-transfer, fence and
graph-binding code as templates over a backend description, so the Linux test
instantiates the same code against a queue double),
`ggml_d3d12_internal.h` (Windows-only seam for a caller that owns the device:
`ggml_d3d12_set_device` hands the backend a device and optionally a queue
before first use, and `ggml_d3d12_snapshot` / `ggml_d3d12_pinned` report what
it holds; used by the WARP harnesses, not part of `include/xllama/`).

## Inference backends and runtime dispatch

Two text backends, selected by build variant **and** per model at runtime:

- **ORT GenAI / DirectML** (`XLLAMA_USE_ORT`) — `OrtSession` in `src/bridge/session_ort.cpp`.
  Runs ONNX GenAI models (`kind: "ort-genai"`); CPU int4 decode + DirectML fp16
  prefill, with per-conversation EP routing. GPU text routing is allowed only
  for parity-validated DML assets (`dml_text_model_ok`, #91 postmortem: broken
  DML RMSNorm kernel, fixed by the `-v2` decomposed graph); any other
  `gpu_model` forces CPU in every mode. Diffusion stays on GPU.
- **llama.cpp / GGUF** (`XLLAMA_USE_LLAMA`) — `LlamaSession` in
  `src/bridge/session_llama.cpp`. Runs `.gguf` models (`kind: "gguf"`) on the CPU by
  default, with KV-cache reuse. The UWP build compiles ggml with
  `GGML_USE_CPU_REPACK` (PR #155 — it was silently dead code before; enabling
  the repacked-weight GEMM raised GGUF prefill ~62% on Q4_K).
  - **GPU layers:** xllama's own ggml backend `d3d12`
    (`ggml_d3d12.h/.cpp`) can run the weight matmuls (Q4_0 / Q4_K / Q6_K /
    Q5_K / IQ4_XS / IQ3_XXS) and a tied Q6_K embedding lookup on the GPU.
  - Activations are quantized to q8 on the CPU exactly as the CPU backend does,
    so numerics match. `d3d12_q8_quant.h` is the host twin of that arithmetic
    for the E1 step of ADR 0017 (byte identity with AVX2 `quantize_row_q8_0`
    and `quantize_row_q8_K_ref`). It is host-only: no kernel, knob, default or
    backend path.
  - KV, attention (Flash Attention, as on the CPU-only path) and every other op
    stay on the CPU.
  - One place turns the layer request into llama.cpp params:
    `src/bridge/llama_gpu.h` (`apply_gguf_gpu_layers`, `apply_gguf_gpu_context`),
    used by both `run_inference_llama` and `LlamaSession`.
  - On per catalogue entry (`gpu_layers` in `uwp/models/manifest.json`,
    resolved by `resolve_gguf_gpu_layers`). `LocalState\gguf_gpu_layers.txt`
    overrides it for the GUI and LAN API (`0` forces the CPU);
    `bench_gpu_layers.txt` (bench) and `--gpu-layers` (CLI) set it directly
    and default to the CPU.
  - Design, gates and per-model verdict:
    [gguf-gpu-decode.md](gguf-gpu-decode.md).

`build-uwp.ps1 -Backend ort|llamacpp|unified` picks the variant. `ort` and
`llamacpp` compile a single backend; CI builds `llamacpp` (bench lane) and the
shipping **`unified`** build, which links both and dispatches **per model at runtime**:
`Backend::Auto` (`session.h`) resolves via `model_uses_llama_backend()` — a `.gguf`
suffix / on-disk GGUF layout routes to llama.cpp, everything else to ORT GenAI
(`session.cpp`, `inference.cpp`). So llama.cpp is both the host A/B benchmarking
lane and a **shipping** text backend for the GGUF catalogue entries (LFM2.5,
Qwen3.5, Gemma).

Both backends **stream**: `GenerateParams::on_token` (a
`std::function<void(std::string_view)>` — the view is only valid inside the
call, copy before returning) fires per detokenized piece
inside the decode loop. The UI worker does not dispatch per token — it appends
under a mutex and a 40 ms `DispatcherTimer` (`FlushTokenBuffer`) drains the buffer
to the screen. Because the app streams, the latency that matters is
**time-to-first-token**, not total turn time; `InferenceResult::t_p_eval_ms`
carries it and `StartInference` surfaces it (`§5d`, #139). The LAN endpoint below
is the one path that does **not** stream — it returns a completed response.

## Chat templates (`ChatFormat`)

Prompt formatting is data-driven, not hard-coded. `chat_format_for(model_id)`
(`src/bridge/chat_prompt.cpp`) returns a `ChatFormat` describing the template.
Detection uses the **basename only** (never path segments — a cache dir named
`xllama` must not select Llama-3). Families:

| Kind        | Markers                                                           | System style                 | Typical catalogue                                 |
| ----------- | ----------------------------------------------------------------- | ---------------------------- | ------------------------------------------------- |
| **ChatML**  | `<\|im_start\|>` … `<\|im_end\|>`                                 | Dedicated system turn        | SmolLM2, LFM, Qwen2.5-Coder, Qwen3                |
| **Gemma**   | `<start_of_turn>` … `<end_of_turn>`                               | Merge system into first user | `gemma3-270m`, `gemma4-e2b`                       |
| **Llama-3** | header / `eot` tokens                                             | Dedicated system turn        | `llama32-3b`                                      |
| **Phi-3**   | `<\|user\|>` … `<\|end\|>`                                        | Dedicated system turn        | Phi GGUFs (campaign / override)                   |
| **Granite** | `<\|start_of_role\|>` … `<\|end_of_role\|>` … `<\|end_of_text\|>` | Dedicated system turn        | Granite 4.x (#525 / #521); not a catalogue id yet |

**Qwen3 vs Qwen2.5 (no-think prefill).** Qwen3.x with `enable_thinking=false`
expects an empty `<think>\n\n</think>` block after the assistant header.
`qwen_no_think_gen_suffix` applies that **only** when `model_is_qwen3` and not
`model_is_thinking` (basename `qwen3` / `qwen-3` — catalogue `qwen35-0.8b`,
`qwen3-1.7b`). It must **not** apply to Qwen2.5-Coder or to LFM Thinking:
those either are plain ChatML or emit real CoT (stripped at display time).

**Per-request reasoning (#648).** `chat_format_for(model, thinking)` renders
the reasoning mode for Qwen3 / Qwen3.5, MiniCPM5, SmolLM3, Granite 4.2, LFM3 and the catalogue Gemma 4 E2B IT checkpoint; the one-argument form is the model's default, `model_is_thinking`. LFM3 is the one switchable model that reasons by default: its template defaults `enable_thinking` to true (#522).
`decide_reasoning` (`include/xllama/reasoning_control.h`) is the one decision
for a request: the default, or the request's switch where
`model_supports_reasoning_control` allows it. The LAN API passes that value to
plain chat and as a tool template's `enable_thinking`; the GUI can call the
same function. With thinking on, Qwen3.5 and MiniCPM5 open `<think>` in the
prompt, so `ChatFormat::reasoning_prefill` is split and counted with the reply. Gemma 4 E2B enables its thought channel from the system turn. The pinned GGUF has SHA-256 `80d155f647d3a896669b1d1605b494b97ee9dbd1dcafd27957394134c280d270`, with embedded Jinja SHA-256 `241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7`. An opt-in Linux run with `XLLAMA_TEST_GEMMA4_GGUF=/path/to/gemma-4-E2B-it-Q3_K_S.gguf build/linux-test/tests/xllama-tests --test-case='*Gemma 4 E2B*'` compares against that template and exercises the real checkpoint. The package-bound LAN check on Series S uses `REASONING_MODEL=gemma4-e2b scripts/validate-api.sh chat` ([#671](https://github.com/gianlucamazza/xllama/issues/671)).

**Reasoning budget (#680).** `include/xllama/reasoning_budget.h` is the one
rule for capping reasoning: the value and room checks (the budget counts
inside the reply limit and must be below it), the injected close (one line, Qwen3's wording, then `</think>`), and
`ReasoningBudgetMeter`, the state machine the llama.cpp decode loop drives on
text pieces. `decode_loop` asks the meter before each sample; when it is due,
the loop commits the close tokens itself (accepted into the sampler chain and
the grammar, counted against `n_predict`) and samples the answer from there.
Drafting waits until the block is done. Implemented in xllama's loop rather
than llama.cpp's `common_reasoning_budget` sampler: the loop already owns the
grammar check, speculative commits and the session's KV record, and the
meter is host-testable without a model. Which models take a budget
(`model_supports_reasoning_budget`: `<think>` tags, by default or on request)
and the GUI's per-turn choice (`chat_reasoning_budget`) live in
`reasoning_control.h`, beside the reasoning switch they depend on, so
`reasoning_budget.cpp` links on its own wherever the decode loop is built. The LAN API reads
`reasoning_budget_tokens` in `decide_reasoning`; the GUI's Settings value goes
through `chat_reasoning_budget`; the CLI has `--reasoning-budget`. ONNX
Runtime sessions refuse a budget (`kOrtReasoningBudgetError`).

**Thinking models.** Basename contains `thinking` → `strip_thinking_content` on
the `ChatFormat`. After each turn, UI and LAN call `postprocess_output`, which
runs `strip_thinking_blocks` so history and screen keep the final answer only.
Streaming may briefly show raw CoT until the turn finishes and the paragraph is
replaced — no second Settings path, no n_predict special-case in policy.

`render_prompt` / `render_delta` build the full prompt or the KV-reuse delta;
`apply_stop_sequences` is the one shared stop matcher used by both the ORT and
llama.cpp decode loops, and `StopSequenceFilter` mirrors it for streamed LAN
replies. A stop matches anywhere in the generated text, including inside a token
piece, and the reply ends where the stop begins.

## KV-cache reuse (both backends)

Multi-turn latency is cut by appending only the new turn's delta instead of
re-prefilling the whole conversation:

- **ORT GenAI** — persistent generator (turn-2 prefill speedup; figures in
  [benchmarks.md](benchmarks.md)).
- **llama.cpp** — persistent `llama_context` in `LlamaSession`; `reuse_kv` /
  `reset_kv` clear or continue the KV cache (`llama_memory_clear`, position
  continuation). Measured ratios by model: [benchmarks.md](benchmarks.md).

Reuse is gated by `kv_reuse_supported_for_model()` (`routing_policy.h`), which
excludes the DirectML EP (continuous decoding is CPU-only, verified — the reuse
turn produces zero cached tokens on DML). It is **not** gated by backend — GGUF
KV-reuse is on.

### KV snapshot pool (`KvStore`)

Leaving a conversation writes its KV to `LocalState\kv\<id>.kv` and the first
turn back restores it. A matching token prefix costs a delta prefill instead of
the history. If re-rendered history diverges inside the saved tail, a hybrid
recurrent cache can refuse the rewind. For an in-session API or multi-turn
full prompt, `LlamaSession` then restores the longest prefix checkpoint
(`prefix_snapshot.h`) that is a strict prefix of the new prompt and whose
attention cells are still resident, so only the suffix prefills. A checkpoint
is partial state (`llama_state_seq_*_ext` with `PARTIAL_ONLY`, as
llama-server's context checkpoints): only the recurrent cells, 160 KiB for
LFM2.5-1.2B and 55 MiB for Granite-4.0-H-Tiny, independent of `n_ctx`. A
restore puts that state back and truncates the attention KV to it. A long
prefill captures them in two kinds (#601):

- **Head.** One sits a few tokens before the prompt end, so a later turn that
  diverges only in that tail, an exact regenerate included, still restores.
  Checkpoint plus tail is the cold head/tail computation, so the output
  matches a cold run. Only the latest head is kept.
- **Grid.** Others sit on a grid: every 512 tokens to 2048, then doubling
  (`prefix_checkpoint_positions`). The grid is a multiple of the 512 ubatch,
  so splitting the prefill there leaves the ubatches unchanged. A new
  conversation with the same system prompt and tools, or a re-rendered turn
  that diverges early, restores the longest grid point it shares. Grid
  checkpoints are held while they fit in 32 MiB together
  (`kPrefixCheckpointGridBytes`). The memory admission does not count them:
  on LFM2 every point fits, and on Granite-4.0-H-Tiny none does and only the
  head is held. `LocalState\hybrid-prefix-snapshots.txt` = `0` opts out. The disk
  snapshot of a hybrid conversation also carries its longest prefix checkpoint, as an
  optional `xllama-ckpt` trailer after the state (older readers stop before it;
  upstream persists checkpoints the same way, llama.cpp #26004), so after a load a
  turn that diverges inside the tail, such as an edited reply, restores the head
  instead of prefilling the whole history. A missing or malformed trailer only
  means no checkpoint. Restore releases the serialized sequence buffer before reading
  the optional checkpoint and transfers that allocation to the session. If the
  sequence buffer cannot fit, the current KV stays intact. If only the
  optional checkpoint cannot fit, a later branch can prefill from the beginning.
  [Host allocation counts](../bench/results/2026-11-27-hybrid-kv-restore-host.json) cover the restore staging buffers.
  The pool is managed by `KvStore` (`include/xllama/kv_store.h`):

- **Fingerprinted** (model, n_ctx, KV quant, LoRA) — stale snapshots are
  harmless by construction (they fall back to a normal prefill).
- **Atomic writes** in 8 MB chunks (§9 AppContainer bound).
- **Pool cap**: 3 files / 192 MB total, LRU eviction.
- A snapshot is ~12 KiB per resident token (~24 MB at the default `n_ctx`
  2048), so the 3-file cap binds before the byte cap at that size.
- **The cap is per snapshot too.** Size follows resident tokens, not `n_ctx`, and
  `save_state` refuses a state over 192 MB before copying it (logged as
  `KV snapshot not saved`; the next return prefills). Dense GGUF chat models
  reach that before their catalogue window: `llama32-3b` (112 KiB per token,
  measured) after about 1750 tokens, and, from their published configs,
  `qwen3-1.7b` (about 112 KiB, n_ctx 2048) after about 1750 and `granite42-3b`
  (80 KiB from its GGUF: 40 layers, 8 KV heads of 64, n_ctx 4096) after about 2450. `qwen25-coder-1.5b`
  (28 KiB, measured, n_ctx 8192) reaches it after about 7000. LFM2 hybrids and `qwen25-coder-0.5b` fit their
  whole window. The pool stays at or below the reader's
  `kKvStateMaxBytes` (512 MB). `tests/test_kv_store.cpp` pins both relations. Whether those models keep the limit is open in [#822](https://github.com/gianlucamazza/xllama/issues/822).

A conversation that is stripped to empty (thinking model truncated to no answer)
takes no KV snapshot (#170b).

On Xbox, `gguf_resident_flash_kv.txt=1` requests D3D12-hosted F16 KV for the
qualified LFM2.5 chat shape. The request forms part of the shared session's load
identity. The load plan sizes the preferred context before loading weights.
Lazy context creation checks the current budget again and verifies the
allocated D3D12 context bytes. A refused or unavailable resident context
falls back to a newly admitted CPU KV context. The same hub owns the context
through cancellation, prefix reuse and model switches.

### Cancel policy (`cancel_policy.h`)

The UI has one Cancel affordance and three jobs that can be running behind it —
text inference, image generation, and on-device training — each stopped by a
different mechanism. `cancel_target(image_running, training_running, text_running)`
returns the correct `CancelTarget` (precedence: image > training > text). The
decision is pure policy over three booleans, exhaustively tested on the host.

The **process** keeps one resident session at a time: since PR #161/#164 it
lives in `xllama::session_hub()` (`include/xllama/session_hub.h`), the single
owner shared by the chat UI and the LAN API — "avoid 2× model in RAM" (the CPU
and DML working sets, ~1.3 GB and ~2.9 GB, do not coexist in the budget) is now
a process-wide invariant instead of a per-surface convention the API silently
violated. `EnsureSession` swaps the resident model through the hub under its
mutex. Who owns the resident KV is `Session::kv_epoch()`: it changes on every
KV change that is not a continuation (an API full prompt on the same model, a
reload, an embedding, a disk-snapshot load), so the GUI's next delta passes the
epoch it left as `expected_kv_epoch` and a rewritten KV refuses the continuation
instead of appending to another conversation; the turn then re-prefills its own
context, cheaply through the #170a diff. The same check gates the #170b disk
save. `hub.generation` still counts resident-session swaps. The routing token-count no longer loads a model
at all: it uses the exact count only when the CPU session is already resident,
else the role's chars-per-token estimate, both clamped to the context ceiling
by `routing_prompt_tokens` (the old shape loaded the CPU model on the UI thread just to tokenize, then could
destroy it for DirectML — the historical "two model loads" cost recorded in
§5d). When a model becomes Ready the session is **pre-loaded** in a detached
worker (`PreloadSessionAsync`), so the first send pays prefill+decode only.
A pre-load that finds the compute permit busy (a LAN request is running, or an
image) does not load and does not wait: `run_session_preload`
(`include/xllama/session_preload.h`) logs
`session preload skipped: model '<id>': compute permit busy, retrying when it is released`
and registers one callback with `ComputeJobAdmission::on_next_release`. The
permit runs it on the releasing thread when the holder lets go; the callback
only queues `PreloadSessionAsync` on the UI thread, which pre-loads the model
selected by then and logs `session preload done`. Nothing polls. If another job
takes the permit first, the pre-load defers again, once per release (#850).
A pre-load that finds **another pre-load running** (the user picked a new
model while the last one was still loading) does not load either: it logs
`session preload skipped: model '<id>': another preload is running, retrying when it ends`
and leaves its callback in the hub's `PreloadFollowUp`. The running pre-load
calls it when it gives the claim back, whether it loaded, failed or deferred, so
the model selected by then is pre-loaded. Only the latest such callback is kept,
and claim, queue and release share one mutex, so the callback is never lost
(#878).

Resource-heavy jobs also share one process-wide compute permit, implemented by
`include/xllama/compute_admission.h` and proposed in
[ADR 0008](adr/0008-process-compute-admission.md). Chat, embeddings, diffusion,
device training, startup pre-load, and post-pull model loading acquire it before
touching the SessionHub. An API request that finds the permit held by another
admitted job waits for it, up to `kApiBusyWaitMs`, in one of
`kApiBusyMaxWaiters` waiter slots (`api_connection.h`, ADR 0008 amendment,
#1168), before any response head is written; past the budget or the cap it
returns 503 `busy` with `Retry-After` (streaming pulls emit their existing busy
error record). While the startup pre-load is active the request keeps the
pre-load wait instead, never both. GUI admission does not wait. A streamed
`/v1/chat/completions` reply keeps the permit until the last SSE event. The
listener must not serve the socket inside `ConnectionReceived`: that callback
returns before the next accept is raised, so an in-line streamed reply hid the
permit from every later LAN request. Each connection is a bounded thread-pool
work item (`api_connection.h`, at most `kApiMaxInFlightConnections`); a client
drop mid-SSE aborts generate and the stack permit releases. The first GUI send
uses the same bounded wait so it does not fail busy during preload. The permit
is RAII-owned and may cross worker and UI callback boundaries; `SessionHub::mtx`
continues to protect resident-session identity and use.

**Residency.** `SessionHub::residency` (`include/xllama/session_residency.h`)
records who loaded or last used the session. `ensure_locked` takes the asking
surface (`SessionOwner`, default `Gui`, so a caller that does not say is the
safe case), `EnsureSession` marks its same-load fast path with `use_locked`,
and `reset_locked` releases it. A session is the API's only while the API
loaded it and the GUI has not used it since; any GUI turn, preload or model
selection makes it the console app's for good. `keep_alive_action` decides what
a native Ollama `keep_alive` does from that owner: a finite lease and an unload
apply only to an API-owned session, `keep_alive: 0` on the console app's is a
409, and an omitted value never expires (unlike Ollama). The lease's deadline
lives in `residency` under the hub mutex; the LAN server's timer
(`uwp/api-server.cpp`) carries a `(generation, id)` snapshot, takes the compute
permit and the hub mutex like any job (permit, then hub, then its own timer
mutex), and releases the session only if the snapshot is still the current,
API-owned lease and its time is up. A reload, a renewal, a cancel or a GUI use
makes an older snapshot stale. Protocol: [Model residency](api-models.md#model-residency-keep_alive-apips).

## Routing (`routing_policy.h`)

`decide_routing()` picks the execution path per conversation and is **sticky** —
decided on the first turn, when the app cannot yet know whether the conversation
will continue, and never revisited (the KV cache is per-EP). Decode-heavy chat
stays on **CPU int4** (fastest decode); a long first-turn prompt can switch to
**DML fp16**, which wins long-prompt prefill and therefore first-turn TTFT
(in-app DML turns run at the warm regime since the load warm-up + pre-load,
§5e — "cold-process" now describes bench figures only). This
does **not** mean the GPU is faster overall: DirectML cannot reuse a KV cache
(`kv_reuse_supported_for_model` returns false for it) while the CPU can, so from
the second turn the CPU wins at every reachable length — see `uwp-constraints.md
§5d`. The threshold (`token_threshold`) is calibrated on a misattributed
variable (§5c); the re-derivation concluded a single prompt-length threshold is
the wrong shape for the decision, so 1550 is left as-is with its rationale
corrected. Routing is **ORT-only**: GGUF models are not routed per
conversation. Their GPU layers come from the catalogue entry and the
`gguf_gpu_layers.txt` override (see Inference backends), not from this policy.
`gpu_available` is `gpu_ready_for_routing(expected_verified, write_in_progress)`:
`expected_verified` is a size-only `weight_pins_verified` of the **weight and
data** pins **and** a LocalState `.complete` marker. The marker attests that
every pin was hashed at download or promotion. Licence and notice pins do not
participate — `files[].role` decides, with the documented filename default in
`model_file_plan.h` when `role` is omitted. The process-wide writer must be
idle (any write, not only this model). A write includes the up-front hash
pass before any HTTP — `begin()` has already dropped the marker — so new
conversations route to CPU for that whole interval. The choice is sticky per
conversation (the KV cache is per-EP); GPU returns only in a new conversation
after the writer is idle. A partial weight tree, a missing marker, or an
in-flight download is CPU-only, with a log line from `gpu_route_fallback_log`
only when Auto would have picked the GPU (or GpuOnly). Tunable prefill batching for the llama.cpp path is exposed via
`SessionParams.n_batch` / `n_ubatch` (`xllama-cli --batch/--ubatch`) — see
`benchmarks.md` for the (flat) sweep.

Sampling has one code path per backend, both fed by `SamplingConfig` and its
defaults in `sampling.h`. The **llama.cpp** chain is assembled in exactly one
place, `src/bridge/sampler_chain.h` (`add_sampler_stages`, #125); the **ORT
GenAI** search params in one place, `src/bridge/ort_sampling.h`
(`apply_ort_sampling`, #141) — including the greedy guard (temperature 0 pins the
argmax and skips the repetition penalty). #125 unified only the llama.cpp side;
the ORT params stayed hand-duplicated across `run_inference_ort` and
`OrtSession::make_params` and drifted on that guard until #141 gave them a shared
builder too. Now neither backend's two surfaces (CLI/bench vs GUI/API) can diverge
by construction.

**Which values** that config holds has one home too, `model_sampling.h`
(`resolve_sampling`). The layers apply in one order on every surface:

```
global (sampling.h)  <  model (catalogue "sampling")  <  user (Settings)  <  request (LAN API)
```

A model's recommended values (its card or its publisher's generation config)
sit in its catalogue entry as an optional `"sampling"` object with any of
`temperature`, `top_p`, `top_k` and `repetition_penalty`. llama.cpp does not
read sampling defaults from a GGUF, so the catalogue, which already pins every
file, is where they live; a client does not keep its own copy. Each value must
lie in the range a request may give (`kApiSamplingFields`), or the entry is
refused. The seed is never a model default. A layer that leaves a field unset
inherits it from the layer below, and the request layer
(`apply_api_sampling`) applies last. Values go into an entry only after the
ladder below: a measured run on the console, not a card alone.

The **prefill and generation loops** followed the same route, later and for the
same reason (`src/bridge/decode_loop.h`: `prefill_chunked`,
`prompt_too_long_message`, `decode_loop`). `run_inference_llama` and
`LlamaSession::generate` kept hand-maintained copies until 2026-07-30, and the
copies had drifted twice over: #193 — a prompt past the logical batch aborting the
process — had to be fixed in both, and the stop-sequence token count differed, so
`n_eval` and the `decode_tok_s` derived from it disagreed by one between the two
paths for the same generation. Each caller keeps only what is genuinely its own:
`LlamaSession` the #170a prefix diff, the #169 context shift and `m_kv_tokens`
(fed by an `on_accepted` callback so the record stays in step with the KV cells);
`run_inference` its context lifetime and the CLI's stdout echo.

**The rule these three share**: a decision that both surfaces must make the same
way lives in exactly one header. Copying it is not a style question — every copy
in this codebase has eventually disagreed with the other, and always silently.

### The autopilot script contract

`include/xllama/autopilot.h` applies the same rule to a different axis. The
driver (`MainPageController::ApRun`) can only exist on UWP — it dispatches to
XAML on the UI thread — but _what a valid script is_ needs neither XAML nor a
console, so it lives in a WinRT-free header with `validate_autopilot_script` and
is covered by `tests/test_autopilot.cpp`. That matters because all ten console
gates are written in this language: a rule that is wrong here is wrong for all
of them, and until the split there was nothing to test it with short of
deploying to hardware and watching what broke.

The split also fixes _when_ the checks run. They used to sit inside each branch
of the dispatch chain, so a bad op name or an out-of-range value in action 7 was
found only after actions 0–6 had already applied — leaving the console
half-scripted, with a failure that reads like a product failure rather than a
typo. Everything decidable without the device is now decided before the first
action runs; the driver keeps only what genuinely depends on runtime state
(whether a chat file exists, whether a port binds, whether the UI is busy).

The dictation ops drive the same members a press does, so a console gate
tests the pad's code rather than a copy of it. `set_dictation` stores what
the setup dialog would. `dictate_wav` runs the transcription from a LocalState
WAV. `dictate_hold` and `dictate_discard` use the live microphone: X down and
up through `OnDictationKeyDown` / `OnDictationKeyUp`, and Dictate then B
through `OnDictateClick` and `OnCancelClick`. `hold_ms` is required and
bounded (200–25000 ms, under the recorder's 30 s cap, so a hold ends on its
release). All four are refused in the Store SKU, whose package declares no
microphone.

`scripts/check-coherence.py` reads the op table out of `autopilot.cpp` and
asserts it against `ApRun`'s branches in both directions: an op the validator
accepts with no branch would fail at run time after passing validation, and a
branch for an op the validator rejects is unreachable code that looks supported.

Ops (`kOps` in `src/bridge/autopilot.cpp` is the list): `send`, `new_chat`,
`load_chat`, `set_model`, `set_api`, `api_token` (`make` or `remove`, the
Settings token buttons, #1195), `set_routing`, `set_sampling`,
`set_kv_reuse`, `set_taesd`, `set_system_prompt`, `wait_idle`,
`generate_image`, `mark`, `show_pane`, `rate`, `start_train`, `train_status`,
`gpu_selftest`, `dump_logits`, `dump_dashboard`, `focus`, `press`, `wait`,
`quit`. `set_model` returns once the selected model is ready **and** the
session pre-load that its selection started has settled (loaded, failed, or
deferred to a compute permit someone else holds; `PreloadOutcomes` in
`session_preload.h`). The pre-load holds the compute permit for the whole
load, so an action that takes the permit without waiting (`generate_image`,
`gpu_selftest`, `dump_logits`) right after a model switch used to fail busy
(#1123). The bottom-bar and timing ops:

| Op      | Syntax                              | What it does                                                                                                                                                                           |
| ------- | ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `focus` | `{"op":"focus","target":"address"}` | `Focus(FocusState::Keyboard)` on the real bar button, so the D-pad focus visual shows. Fails if the button is disabled or refuses focus.                                               |
| `press` | `{"op":"press","target":"address"}` | `ButtonAutomationPeer::Invoke()` on the real bar button, which raises its own `Click`, the handler a pad **A** runs. Fails if the button is disabled.                                  |
| `wait`  | `{"op":"wait","seconds":35}`        | Plain sleep, 1–120 s (`kAutopilotMaxWaitSeconds`), so a UI timer such as the 30 s address reveal can fire with no input. `wait_idle` is different: it parks until no job holds the UI. |

`target` is one of `settings`, `new`, `history`, `image`, `address`,
`dictate`, `run`, `cancel` (`autopilot_bar_target_known`; `image`, `address`
and `dictate` do not exist in the Store SKU). Anything else fails validation with
`action N <op>: unknown target '<name>'`. After `focus`, `press`, `wait`, and
before every `mark`, the driver logs the address UI as one
`[autopilot] address ...` line (`format_lan_address_ui_state` in
`lan_address_display.h`): `revealed`, the visible `label`, the Narrator `name`,
`enabled`, `url_present` (the URL line is visible and non-empty; the URL itself
is never logged), the `focused` bar target, the `bar` order, and whether
Cancel's right edge is inside the window (`cancel_right`, `window`,
`cancel_visible`, effective pixels).

## Model catalogue, provisioning, and quant auto-upgrade

The catalogue is `uwp/models/manifest.json` (bundled base) merged with an optional
reinstall-free `LocalState\manifest.json` override, per entry, by
`merge_manifest_entries` (`manifest_merge.h`): a same-`name` entry replaces the base
one, a new name is appended, unmentioned entries stay.

### Catalogue session policy (`n_ctx`, `role`)

Optional per-entry fields used at **session open** (not only download). Helpers
live next to the prompt budget in `routing_policy.h` so the routing ceiling and
`kDefaultNCtx` cannot drift independently (#171 / #133 class):

| Field       | Contract                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`n_ctx`** | `0`/omit → `kDefaultNCtx` (2048). Else at least 512 (`resolve_n_ctx`). Bounded per backend (`catalogue_n_ctx`): ORT GenAI keeps the fixed **8192** cap (no memory admission), GGUF opens at most at the model's trained context (`bound_gguf_n_ctx`, GGUF `<arch>.context_length`) and the session memory admission decides whether that KV fits (#570). Applied in `EnsureSession` and the LAN chat handler when opening the hub session. Of the coding entries, `qwen25-coder-1.5b` uses **8192** and `qwen25-coder-0.5b` **4096**. |
| **`role`**  | `""` (default chat) or **`"coding"`**. Effects only: (1) the UI routing estimate uses `kEstimatedCharsPerTokenCoding` (3.5) instead of prose 5.0; (2) LAN `POST /v1/chat/completions` with **empty** `system` fills `kCodingSystemPrompt` instead of `kDefaultSystemPrompt`.                                                                                                                                                                                                                                                          |

**Explicit non-effects (do not re-introduce):**

- Settings system-prompt text is **never** rewritten when the model or role
  changes. The box is user-owned; magic string-equality swaps are debt.
- `role` does **not** select a backend, a template, or a sampler. Backend stays
  `kind` + `Backend::Auto`; template stays `chat_format_for(model_id)`.
- There is **no** third “coding” pillar or FIM path. Coding chat is the same
  GGUF/`Session`/`ChatFormat` stack as general chat.

### Context budget

The budget is enforced in tokens, where the tokenizer lives, by two functions
in `prompt_budget.h`. Plain chat uses `fit_prompt`, called by the turn worker
after `EnsureSession`, with `Session::count_tokens` of the model that will
generate. A tool proposal uses `fit_tool_transcript` and the same counter.
Both reserve the requested reply plus one decode slot, with a reply floor of
`min(250, n_ctx / 2)` using the loaded context. A personalized GGUF can declare
a trained context smaller than the catalogue minimum. There the GUI uses the
LAN's half-context reply default when Settings holds the stock value, and fits
the full prompt on every turn. The GGUF session can reuse its resident prefix
from the fitted prompt. Other Settings values and explicit LAN limits keep their
requested sizes. Plain chat drops the oldest turns and
never drops the trailing user message. A proposal also never drops the tool
schema or the final user or tool message, and it drops an assistant message
that carries `tool_calls` together with the tool results that follow it.
`fits = false` when that protected tail still does not fit (the session then
reports `prompt too long` with the numbers).

A chars-per-token estimate cannot do this job. Measured on console: prose came out
4.6 real chars/token against the 5.0 constant and dense C++ 2.5 against 3.5, and
because the generation loop clamps `n_predict` to what the context has left
(#173), every token of undershoot is taken **off the reply**, silently. One
sample per workload is not a bound, and a "safer" constant only trades a truncated
answer for history dropped that would have fit.

So the estimate keeps exactly one job: **routing**. `decide_routing` needs a token
count before a model — hence a tokenizer — has been chosen, and its ceiling has to
stay coherent with `token_threshold` (#133). `BuildPromptPlan` therefore passes
the **whole** conversation to the worker and drops nothing; routing sees
`routing_prompt_tokens(count, n_ctx)`, the count clamped to
`max_prompt_tokens_for_n_ctx(n_ctx)`, because that is what `fit_prompt` will
prefill. The same estimate, on message text only, predicts whether a backend
that cannot shift its context would overflow on a KV-reuse attempt, and so
whether to try one. Getting either estimate wrong costs a routing decision or a
fail-fast retry, never an answer: which turns the model sees is decided once,
by `fit_prompt`, in tokens. A GUI delta gets one full-prompt retry only when
the session explicitly refuses continuation before generation (changed resident
state, incompatible ORT generator, or insufficient context) and cancellation
has not been requested. A load, prefill or decode failure reaches the UI even
if the engine has completed zero decode steps.

**The two ceilings are separate on purpose.**
`max_prompt_tokens_for_n_ctx(n_ctx)` → `n_ctx − 250`, floor 256, with the shipping
context keeping the historical `kMaxPromptTokens` (1800) so the #171 pin cannot
drift by arithmetic. It is a **context** bound and takes no `n_predict`: the
reply's room belongs to `fit_prompt` or `fit_tool_transcript`, exactly and later. Charging the reply's
reserve to this ceiling is not a shortcut, it is a feature killer — at the shipping
`n_predict` of 512 the ceiling becomes 1536, _below_ `token_threshold` (1550), so
`decide_routing` can never see a long turn and auto GPU routing dies on every
default install. That is #133 a third time; `tests/test_routing_policy.cpp` now
pins the reachability in real tokens, and the `routing` console gate runs at the
shipping `n_predict` rather than a convenient one.

Both surfaces enforce the same budget with the same primitive: the chat UI in its
turn worker, and `POST /v1/chat/completions` before it generates (a client whose
final message alone cannot fit gets a `400`, not a `500` from the generator).

**Known gap, tracked.** The routing decision itself still runs on the UI thread
_before_ a session exists, so on a cold first turn with `routing = auto` it counts
with the estimate rather than a tokenizer — a heuristic deciding behaviour, which
the rule above forbids. It affects only that mode (the shipping default is
CPU-only) and the fix is mechanical: decide in the turn worker, after
`EnsureSession`, where the exact count exists by construction. Deliberately not
bundled into the phase14 release branch — it rewrites the hottest UI path and wants
its own PR with the `routing` console gate as the acceptance test.

The prefill itself is chunked at `llama_n_batch` (`LlamaSession::generate`,
`run_inference`): an oversized logical batch is not an error return from
`llama_decode` but a `GGML_ASSERT` abort, and `n_batch` defaults to
`min(n_ctx, 2048)` — well below the coding ceilings (4096 and 8192 tokens).

Inventory / ship status of models: [model-matrix.md](model-matrix.md). Ops for
adding entries: [model-selection.md](model-selection.md).

`EnsureModelNamedAsync` (`uwp/MainPage.cpp`) provisions a model through the chain
LocalState → bundled InstalledPath → USB → **catalogue download** (from the entry's
`hf_base_url` — GitHub `models-v1` Release for most, Hugging Face for >2 GB GGUFs).

**Quant auto-upgrade** (v1.1.7.0). The provisioned-check is expected-aware:
`IsModelProvisioned(name, expected_files)` (`uwp/model-downloader.cpp`) delegates to
the pure `dir_satisfies_expected_files` (`model_provision.h`), which requires the
manifest's current `files[].filename` to be present (separator/case-insensitive)
rather than accepting _any_ `.gguf`. In expected mode the `.complete` marker is not
a fast-path on its own (a stale-quant dir can carry a valid old marker). That
presence check decides whether the tree is catalogue-complete; it does **not**
decide what to download. The download decision is `classify_file_pin`
(`model_file_plan.h`): **Ok** (keep), **Refetch** (HTTP), or **Unverified**
(keep the bytes, do not publish `.complete`). The UWP downloader hashes when
the pin has a SHA-256 (retries `kHashVerifyRetries` times with
`kHashVerifyRetryPauseS` seconds if the read fails); a size-only listing used
by `EnsureModelNamedAsync` does not hash. Installed-model verification
(`weight_pins_verified`) ignores licence/notice pins: `files[].role` is the
source of truth, and an omitted role uses the documented filename default.
If `only_sidecars_missing` is true (weights match by size, sidecars absent)
the chat model is marked ready immediately and a background write follows. That write records
`had_marker = IsComplete(dir)` on entry: sidecars only when the marker was
already published; otherwise every catalogue file so weights are hashed and
`complete()` runs only if every pin is Ok. A background GPU provision
(`!set_app_ready`) with no marker skips Check 1 and the sidecar path
(`skip_provision_early_exits`) and runs `DownloadAsync(entry->files)` —
hashes, skips Ok weights, publishes the marker; no weight refetch when pins
match. `EnsureGpuModelIfNeeded` returns early only when names are present
**and** the LocalState GPU dir has `.complete` (`gpu_needs_provision`). A
stale quant (old `.gguf`, new name in the manifest) is still a weight fetch.
The downloader acquires the shared writer permit before invalidating
`.complete`. After every pin is Ok and files are promoted, it removes stale
non-expected `*.gguf`, preserves `adapter.gguf` and rollback generations,
then publishes the marker. `writer.complete` is given the full catalogue
filename set (via `publish_files`) even when only sidecars were fetched. An
Unverified pin skips the marker and returns `done(false)`; the next GPU
ensure retries because the marker is still missing. `EnsureModelNamedAsync`
and the API do not prune outside that permit. When there is no catalogue
entry the check falls back to the historical loose behavior. A USB import
copies under the same permit and publishes `.complete` only when
`first_unsatisfied_pin` is empty for the copied LocalState files: present,
the catalogue size, and the pinned SHA-256 when there is one (Unverified
refuses too). The pure
predicates have host doctest coverage (`tests/test_model_provision.cpp`,
`tests/test_model_file_plan.cpp`).

### Shared model-write ownership

[ADR 0001](adr/0001-model-download-writer.md) defines the accepted writer policy.
`ModelDownloader::WriterGate()` is process-wide; network provisioning, USB import
and public rollback acquire its movable atomic RAII permit before mutation.
Acquisition is non-blocking and rejection changes no model files or markers.
Completion releases before callbacks that may chain CPU/GPU provisioning.
The API-only pull gate spans download plus load; SessionHub remains the separate
inference/residency lock. Settings and autopilot use `SelectModel` to reset
residency and start asynchronous provisioning. The GUI keeps generation disabled
until readiness; autopilot waits for readiness or a reported error.
Runtime contracts: [LAN API](api-endpoint.md).

### Session memory admission

A GGUF session is admitted before any weight is read (`memory_admission.h`,
`Session::estimate_memory`). `create_llama` builds the model and context
parameters once (`make_context_params`, shared with `ensure_ctx`) and runs
llama.cpp's no_alloc dry run on them. `llama_get_memory_breakdown` then gives
weights, context (the real per-layer KV and recurrent state, so `n_ctx` and a
hybrid's layout count) and compute buffers per buffer type. CPU buffer types
count as host memory. The D3D12 backend uses a cache-coherent integrated GPU.
Both `D3D12_Weights` and the CPU-mapped `D3D12_Host` compute buffers count
against the app limit and the GPU budget: on UMA, `D3D12_MEMORY_POOL_L0` is
the DXGI local memory segment
([D3D12 memory pools](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_memory_pool)).
Byte counts accumulate by category, then round up to MiB. An unrepresentable
estimate refuses the load. The sum plus the working set and
`kSessionMemoryMarginMb` must fit `app_memory_limit_mb()`; otherwise
`Session::create` fails with an `insufficient memory: …` message
(weights / context / compute / limit) instead of failing inside an allocation.
The API answers that refusal with `400`. An embedding context, which batches the
whole input, is admitted again for its own context and compute buffers. Already
resident weights are present in the measured usage on both UMA budgets. If a
quantized KV context fails, the session checks the default-KV configuration
against the current budgets before allocating it. If an alternate context cannot
be sized, a known budget or a context beyond the unmeasured cap requires a
refusal. The session can retry after memory becomes available. Every
load logs the estimate beside the `ws after model load / after context` lines,
which is the console calibration of the margin. Not `common/fit.h`: it drops
non-host CPU buffers (CPU_REPACK) and swaps the process-wide llama logger.

The GGUF session generation log reports prefill tokens and time, generated
tokens, time to the first token inside the engine, decode time, active context
size and the process working-set peak in MiB. Compare working-set peaks across
fresh processes. After creating a GPU context, the session also logs the actual
context and compute buffer sizes for `D3D12_Host` and samples DXGI local usage and
budget. The DXGI reading describes the instant after allocation. An unavailable
reading is marked explicitly.

The admission is the GGUF context's memory bound, so `n_ctx` has no fixed
maximum on that backend (#570). `plan_llama_load` reads the model's trained
context from the GGUF header and caps the request there (`bound_gguf_n_ctx`).
Above that cap llama.cpp only warns, and the model runs past what it was trained
on. A session that no admission checked keeps the 8192 cap
(`bound_unadmitted_n_ctx`). That covers every ORT GenAI session, and a GGUF load
whose dry run failed. After the load, `Session::context_length()` is the
context. The LAN chat handler and the GUI turn worker budget `fit_prompt` and
the reply limit against it, not against the requested `n_ctx`. Catalogue
`n_ctx` values change only with console evidence ("measured is not shipped").

The one-shot path (`run_inference_llama`: the Linux CLI, `bench.flag`, the
probes) follows the same three rules through the same helpers. It caps the
request at the trained context (`bound_gguf_n_ctx`), it bounds the tokens to
generate by the room left in the context (`generation_room`, which
`LlamaSession::generate` uses too), and it runs the admission
(`estimate_session_memory`, `admit_memory`). On this path the admission is
reported, not enforced (#1071): the verdict goes to
`InferenceResult::memory_admission` and to a log line,
`[xllama] admission (reported, not enforced): would admit` or
`would refuse: <reason>`, and the run continues. The GUI and the LAN API are
where a load that does not fit is refused. A benchmark or probe run stays
reproducible, and its log says what the app would have answered.

### Streamed CPU memory admission

The headless CPU probe takes a [StreamedJob](../include/xllama/streamed_job.h)
before opening the reader. It acquires compute and writer permits without
waiting, then tries the hub lock and checks preload and selection. Under
that lock it reserves the empty slot and detaches the old model. The worker
destroys the old model outside the lock. Ordinary loads fail while the slot
is reserved, including during terminal I/O and context teardown. The
[worker handoff](adr/0020-streamed-session-ownership.md#implemented-subset)
can also retain a verified, terminal stream between jobs in host tests.
Ordinary loads cannot borrow it. Interactive activation remains pending.

The optional provider can open a verified, seekable file with
`MoeExpertStream::open_held`. The trusted caller binds the offset reader to
that file and excludes writers. The stream retains both owners, checks the
declared length and tensor extents, and rewinds the same file for GGUF
metadata and `load_held_model`. Offset reads must leave the stdio cursor
alone. Use the stream's CPU overrides with mapping, lazy loading and extra
buffers disabled. Check all bindings before decode. Release the context and
model before the stream. Windows refuses path-based opens and requires a
projection with staging. The [manual CPU probe](../bench/moe-streaming/windows-reader/README.md#cpu-inference-smoke) opts in. The shipping UWP packages omit this provider.

The optional provider accepts a pre-open snapshot in
`MoeExpertStreamOptions::memory`. Sizes are **bytes**. The caller supplies
disjoint upper bounds for resident weights including alignment and copies,
KV and recurrent state, workspace, output, runtime and transient metadata,
I/O staging and reserve. Include only growth beyond the process usage sampled
before opening the stream. Direct synchronous reads into the cache require
zero staging. Every other field must be positive.

`MoeExpertStream::open` parses the GGUF metadata first. It rejects a resident
weight estimate below the non-routed tensor payload. That payload is a lower
bound, so the caller still has to account for actual allocation sizes.
The provider adds the cache allocation from `MoeExpertCache::required_bytes`
exactly once. File-backed expert payloads stay out of the sum. Checked addition
rejects overflow. Before allocating the cache arena, the total including current
usage and reserve must fit both the declared process budget and the app quota.
The independent cache ceiling still applies. Equality is allowed.

An absent snapshot leaves `plan().projected_bytes` empty for the host parity
harness. A projection applies only to that open and slot count. It neither
reserves memory nor observes later pressure. The manual Windows probe
resamples usage and quota before loading weights and again before creating
the context. `MoeStreamMemory::fits_remaining` subtracts current usage and
reserve from the lower limit, then checks the remaining growth. The cache
and staging are already allocated. The second check also excludes weights.
Both retain the full metadata allowance for transient setup. During execution
the probe checks the reserve on each abort poll. The bounds are specific
to the fixed probe settings. Interactive configurations still require their
own validated bounds and fresh measurements on every open and reuse.
See the [integration gates](research/moe-upstream-readiness.md#supported-scope-of-the-optional-cpu-path).

### Embedding residency

`Session::embed` uses the existing llama.cpp backend and single resident slot.
Embedding requests reset chat KV; a model swap evicts the previous session.
Batches run serially and non-causal inputs use one physical microbatch bounded
by both context and logical batch. ORT sessions report unsupported embeddings.
The API keeps embedding catalogue entries out of chat model selection; it neither
adds task prefixes nor stores vectors. Clients own retrieval/index storage.
[API limits](api-embeddings.md#embeddings-apiembed-apiembeddings-v1embeddings) and
[catalogue status](model-matrix.md#g-embedding-api-catalogue-host-and-series-s-validated) own
the protocol and measured inventory.

## CPU memory-bandwidth micro-bench (`membw`)

Decode is a bandwidth-bound M=1 GEMV, so `measure_membw` (`src/bridge/membw.cpp`,
STREAM-style read/copy/triad over a 256 MB buffer, single- and multi-thread) pins
the sustained DRAM ceiling that bounds it. Exposed as `xllama-cli --membw` (host)
and the headless `membw.flag` mode on Xbox (`uwp/App.cpp` → `inference-bridge.cpp`,
writes `membw-result.csv`). Console result substantiates the "~13 GB/s effective
GEMV" figure (read 12.35 GB/s @1t; `benchmarks.md`).

## Probe suite (bandwidth, heap, disk, GPU)

A family of micro-bench probes that pin the platform's physical ceilings:

| Probe             | Header         | What it measures                                                                                                      | Console exposure             |
| ----------------- | -------------- | --------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| **CPU membw**     | `membw.h`      | STREAM read/copy/triad over 256 MB (DRAM ceiling)                                                                     | `--membw` / `membw.flag`     |
| **Disk bw**       | `diskbw.h`     | NVMe sequential + random read (4 GiB file, 8 MiB / 2 MiB blocks)                                                      | `--diskbw` / `diskbw.flag`   |
| **RAM ceil**      | `ramceil.h`    | Heap commit ceiling (steps of 128 MB, page-fault in, record counters)                                                 | `--ramceil` / `ramceil.flag` |
| **GPU STREAM**    | `gpubw.h`      | D3D12 compute-shader STREAM read over ~1 GiB VRAM (kill gate 100 GB/s)                                                | `gpubw.flag` / `--gpubw`     |
| **GPU GEMV**      | `gpugemv.h`    | Q4_K GEMV density, naive/wave32/rows/dot4 (G1 + G2 density ≥ 40 GB/s)                                                 | `gpugemv.flag` / `--gpugemv` |
| **GPU step**      | `gpustep.h`    | GGUF GPU decode D1: round trip, simulated token per model, heap BW                                                    | `gpustep.flag` / `--gpustep` |
| **d3d12 backend** | `ggml_d3d12.h` | Selftest: MUL_MAT vs CPU q8 vec_dot (rel ≤ 1e-5), GET_ROWS and ADD exact, ROPE NMSE ≤ 1e-7, decode GB/s (median of 5) | `d3d12be.flag`               |

The Linux CLI builds these benchmark commands by default. Configuring with
`-DXLLAMA_BUILD_PROBES=OFF` omits them from `--help` and reports the disabled
build option when a probe is requested.

All probes share the same design: pure helpers (pattern fill, checksum, CSV
serialization) are host-testable on Linux; the D3D12/Windows path returns
`d3d12_ran=false` on non-Windows. Results are CSV-serialised with self-contained
schemas (not the model-bench schema) and written to `bench/results/`.

The GPU STREAM, GEMV and GPU step probes share one in-flight campaign slot. A campaign owns its command allocator, list, pipeline, descriptors, queries and GPU buffers. If the queue rejects its fence signal or an accepted marker is still pending after five seconds, the probe returns a failed measurement and keeps that owner. A later request to any of these probes checks the same fence before allocating a campaign. It retries a rejected marker once on its original queue and releases the old resources after confirmed completion or device removal. An idle process can retain one unresolved campaign until exit. The [WARP debug-layer fixture](../tests/windows/probe-ownership/ownership.cpp) gates a live queue through timeout and recovery. [Host fault tests](../tests/test_d3d12_submission.cpp) also cover rejected queue signals.

GPU step discards partial timings on a failed submission and reports one failed caps row. A retained recording can include all the weights for one simulated model. Coder3B, the largest, has 1,922,979,840 bytes of modeled weights. Rounding its simulated Q4_K rows brings the requested weight buffer payload to 1,923,186,816 bytes. A weight fill also retains a 64 MiB upload tile. A dispatch retains its scratch buffers, descriptors and command objects. Xbox physical residency and the headroom for a fresh request require on-device measurement. [Model byte tests](../tests/test_gpustep.cpp)

The opt-in `gpustep-inproc.flag` worker releases its app compute permit when it returns from writing the receipt. The probe slot can still retain the failed recording. Other GUI or API compute can acquire the permit under its usual admission checks during that interval. The next STREAM, GEMV or GPU step probe must retire the old recording before it can allocate a new campaign. The GGML backend decides completion with the same `d3d12c::Submission` (`include/xllama/d3d12_submission.h`) and keeps its own retained set: a failed or timed-out submission disables the backend for the process, and the buffers it bound stay owned until the fence, or a removed device, settles it ([#714](https://github.com/gianlucamazza/xllama/issues/714)).

The **kill gates** are predeclared in the headers (not in docs) so that scripts
and code stay in sync: `gpubw.h:kGpubwKillReadGbs` (100 GB/s),
`gpugemv.h:kGpugemvKillPackedGbs` (8 GB/s = K1 kill, 40 GB/s = K2 gate),
`gpustep.h` (`kGpustepRtGateUs` 100 µs, `kGpustepStepGateMs` 40 ms).

### Speech probe receipt (`asr.flag`)

The Whisper probe (`uwp/asr-probe.cpp`, driven by `scripts/probe-asr.sh`) reads
`asr_model.txt` (required), `asr_language.txt` (default `en`), `asr_hint.txt`
and `asr_runs.txt` (1..8, default 4) from LocalState, and writes
`asr-result.json` plus `asr-result.json.done`. The body is
`format_asr_probe_json` in `include/xllama/receipt_format.h`;
`tests/test_receipt_format.cpp` pins its exact bytes, so a renamed or added
key fails that test and is recorded here in the same change.

| Key                   | Value                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------ |
| `model`               | the `models\` folder the probe loaded (`probe-asr.sh --out` relabels it with the model id)             |
| `language`            | Whisper language code                                                                                  |
| `hint`                | the vocabulary hint, empty when none; **`prompt` before #952** (same value)                            |
| `runs_per_clip`       | runs per clip; run 0 is a warm-up                                                                      |
| `app_memory_limit_mb` | the process memory limit                                                                               |
| `before_load`         | memory snapshot: `peak_ws_mb`, `working_set_mb`, `gpu_current_mb`, `gpu_budget_mb`; absent if not read |
| `after_load`          | same snapshot after the model load; absent if the load did not finish                                  |
| `load_ms`             | model load time; `-1.0` when the load did not finish                                                   |
| `clips`               | per clip: `file`, `bytes`, `source_seconds`, `active_seconds`, `has_speech`, `runs`, `text`            |
| `clips[].runs`        | per run: `run_index`, `convert_ms`, `process_ms`, `generate_ms`, `tokens` (forced prompt excluded)     |
| `final`               | memory snapshot at the end; absent if not read                                                         |
| `status`              | `ok` or `error:<message>`                                                                              |

Keys appear in this order; a failure at any step still writes valid JSON with
the keys reached so far and the error in `status`. The marker holds the
`status` value and a line feed (`ok\n`). Results recorded before #952 carry
`prompt` and are not rewritten.

## Logit-parity harness

`logit_dump.h` / `test_logit_parity.cpp` — a portable harness for verifying that
both backends (llama.cpp and ORT GenAI) produce identical logits for the same
prompt. Writes:

- `<path>` — raw float32 little-endian, `vocab_size` values (last token)
- `<path>.json` — `{ model, prompt, backend, vocab_size, greedy, top1_id, top1_piece }`

Autopilot's `gpu_selftest` and `dump_logits` actions run these diagnostics in
the existing XAML process, after compute admission and releasing the resident
chat session. `dump_logits` requires a nonempty raw `text` prompt.
`gpu_selftest` takes an optional `hardware` (`xbox-series-s` or
`xbox-series-x`): the operator declaration that `d3d12be.flag` carries for the
headless selftest, so the rows of both paths get the same `host` label. Without
it the rows are labelled `xbox-unknown`; any other value, or `hardware` on
another op, fails validation before the first action runs. Their
completion logs establish execution only; acceptance still requires checking
every fresh CSV row or comparing the fresh distributions. `logits_model.txt`
can name an already provisioned operator research model without adding it to
the catalogue or downloading it. Remove it to use the normal selected model.

On console, `logits_gpu_layers.txt` selects GGUF GPU layers for this diagnostic
(default zero, CPU); `logits_ubatch.txt` selects its physical prefill chunk
(default zero, engine default). The resolved GPU layer count is logged. A
positive request that falls back to CPU fails the probe. Record the selected
prefill experiment and actual dispatch counts alongside the dump. These knobs
do not change chat routing. Operator benches can use `bench_greedy.txt=1` to
hold the decode trajectory fixed; their host tag echoes `-greedy`.

### Mandatory Linux CPU numerical smoke

The required Linux job generates a first-party synthetic one-layer Llama GGUF at test time with `scripts/cpu-smoke-fixture.py`, which owns the seed, the shape and the expected SHA-256, and uses the GGUF writer of the checked-out llama.cpp pin. It needs no model download and nothing is cached. Run the same gate after building the test preset:

```bash
python3 scripts/run-cpu-smoke.py --build-dir build/linux-test --model build/cpu-smoke/model.gguf
```

`tests/cpu_smoke.cpp` runs prefill and four incremental decode rows through the shared decode loop on one resident context, then three turns through the public Session API (first turn, continuation, full-prompt reset). `scripts/run-cpu-smoke.py` compares every row with the reviewed float64 reference `tests/golden/cpu-smoke.json` (produced by `scripts/reference-cpu-smoke.py`), using the tolerances and counts defined in that script. Changes to reference rows, tokens or tolerances require review. This covers the Linux dense CPU path: GPU qualification uses ADR 0010, streaming MoE its own parity gate, and console performance device receipts.

### Device training cycle in CI

The same job generates a second first-party GGUF, `scripts/train-fixture.py`
(two-block f32 Llama, byte-fallback SPM vocabulary plus the ChatML control
tokens, pinned SHA-256), and runs the opt-in `run_device_train_job` cases of
`tests/test_device_train.cpp` on it with `XLLAMA_TEST_TRAIN_MODEL` and
`XLLAMA_TEST_TRAIN_LAST_BLOCK=1`. They train, export, reload the export in a
Session and generate; check that every tensor outside `param_filter` keeps its
bytes and every selected one changed and stayed finite; check the retention
gate's readings and refusal; and check that a stop during the last epoch
exports nothing. An LFM2 twin (`--arch lfm2`, `XLLAMA_TEST_TRAIN_HYBRID_MODEL`)
checks that the engine refuses a hybrid model instead of aborting. The fixtures
are not language models: these cases check mechanics, not quality.

```bash
python3 scripts/train-fixture.py build/train-fixture/model.gguf
python3 scripts/train-fixture.py --arch lfm2 build/train-fixture/lfm2.gguf
XLLAMA_TEST_TRAIN_MODEL="$PWD/build/train-fixture/model.gguf" XLLAMA_TEST_TRAIN_LAST_BLOCK=1 \
  XLLAMA_TEST_TRAIN_HYBRID_MODEL="$PWD/build/train-fixture/lfm2.gguf" \
  ./build/linux-test/tests/xllama-tests --test-case='run_device_train_job*'
```

### Intermediate tensor capture (#420)

`tensor_capture.h` / `test_tensor_capture.cpp`; the ggml eval callback is
`src/bridge/tensor_capture_eval.h`, shared by the CLI and the Windows WARP
model harness. When a logit-parity run fails,
this capture shows where in the graph the error grows. It is off by default.
On the llama.cpp path, `--capture-tensors <dir> --capture-spec <spec>` (CLI) or
a `tensor-capture.txt` spec file (console `logits.flag`/`dump_logits`, records in
`LocalState\tensor-capture`, emptied first) installs a scheduler eval callback
during the prompt prefill only. The spec is
`patterns[;mode=last|full][;max_mb=N][;matmul_inputs=NAME]`;
a trailing `*` matches a prefix, e.g. `l_out-*,result_norm,result_output`.
`last` keeps the final token slice of each activation. Each matched node
becomes one `NNNNNN.f32` record plus a `manifest.jsonl` line. Nodes that cannot
be copied (non-f32/f16, non-contiguous, empty or over budget) are listed as
skipped. A bad spec, unwritable directory, write failure or zero records
fails the run, and the ORT path rejects the option.

A capture run decodes the prompt one physical ubatch per call, reproducing
llama.cpp's internal split (position 0 onward, output only for the final
token), so each graph evaluation is delimited explicitly. Graph names repeat
inside one evaluation (`Qcur-N` names several nodes); records are matched by
evaluation, name and occurrence. Capture also adds a synchronisation point at
each matched node. Before trusting a
capture-on run, compare its logits against a capture-off run of the same arm.
`scripts/compare-tensors.py <ref> <cand> [--floor <alt>]` then walks the records
in graph order and reports the first divergent one. Its thresholds are
diagnostic and do not replace the frozen `compare-logits.py` gate.

`matmul_inputs=NAME` is the capture for part 1 of
[ADR 0010](adr/0010-logit-parity-reference-spread.md). From the start of each
evaluation until the node called `NAME` completes (`l_out-0` covers the first
layer), every `MUL_MAT` whose first operand is a model weight is recorded
whole, named after the weight, together with its activation operand. Operands
shared by several products are written once.

`scripts/control-parity.py` is the ADR 0010 comparison, in two modes. Both
read a declaration file (model, limits, margin, prompt hashes) that has no
defaults and is committed before the GPU arm is measured; its sha256 is part
of every verdict.

- `kernel <cpu_capture> <gpu_capture>` compares those first-layer products
  on the token columns where both arms fed the same operand: bit-identical
  floats or, for K-quant weights, equal int8 values under ggml's `q8_K` rule.
  Columns with a different operand are counted, not judged.
- `spread --cpu-console D --cpu-host D --gpu D` takes the largest maximum
  error and NMSE between the two CPU references over the declared prompts as
  the reference spread, and passes the GPU arm when it stays within the
  declared margin times that spread, with the same top token and the declared
  top-k overlap on every prompt.

Neither mode changes `compare-logits.py`, its defaults or a recorded verdict.

The ADR was amended on 2026-11-15, and controls declared since then use two
further modes with declaration schema v2:

- `reference --model M.gguf <capture>...` judges every weight product of one
  arm against a float64 reference built from the model file and the arm's own
  q8_K operand, for every declared capture, up to its declared last layer.
- `distribution --cpu-console D --cpu-host D --gpu D` reads per-position
  logit dumps (`--dump-logits-stride N`, or `logits_stride.txt` on the
  console, which write `<dump>.positions.bin` and `.json`). It compares the
  GPU arm's mean KL divergence from the console CPU arm, and its top-token
  agreement, with a host CPU build's, by a bootstrap over prompts.

A schema v3 declaration (ADR 0010 amendment of 2026-11-29) adds
`distribution.kld_floor`, an absolute KL bound derived from float32
precision. `distribution` judges against it when the two CPU references agree
bit for bit (spread 0), and against the declared multiple of the spread
otherwise. v2 declarations are judged as before. Schema v4 is a v3 WARP
fixture declaration that also names its fixture, GPU layer count and
dispatches per call (`tests/windows/d3d12-model/declaration-segment.json`).
Schema v5 (`declaration-segment-gate.json`) adds a reported knob-off baseline
and the knob-on gate against the knob-off arm; see
[gguf-gpu-decode.md](gguf-gpu-decode.md#windows-warp-full-model-logit-control).

`kernel` and `spread` remain so the first control's verdict can be reproduced.

`scripts/check-matmul-reference.py <model.gguf> <capture>...` is a diagnostic
on the same captures. It checks each weight product of one arm against a
float64 reference built from the model file and that arm's own q8_K operand,
so it covers every token column and every captured layer without a second
arm. It needs numpy and the submodule's `gguf-py`, and supports K-quant
weights (q8_K operands) and Q4_0, Q5_0 and Q8_0 weights (q8_0 operands), and is the arithmetic behind the `reference` mode, usable without a declaration.

The binary format matches `numpy.fromfile(dtype=np.float32)`. Dumps from both
backends are compared by `scripts/compare-logits.py`. This is the gate for
publishing ORT model assets: every asset must pass the logit-parity gate before
`gh release upload` (runbook in `docs/model-selection.md#publishing-ort-model-assets-models-v1--logit-parity-gate`).

## Diffusion pipeline

The first-party dynamic export is the host reference. An experimental separate
fixed deployment profile (`diffusion/prepare_console_profile.py`) proves
nonzero Reshape targets before normalization for DirectML. Profile sidecars
state the supported native input shapes even when dynamic annotations are
retained to limit fusion. Qualification and known failed variants are described
in [diffusion/README.md](../diffusion/README.md); no profile is promoted from a
CPU pass alone.

A from-scratch C++ pipeline (`uwp/diffuse.cpp`, `diffusion/`): CLIP BPE tokenizer
(`diffusion/clip_tokenizer.h`) + Euler scheduler (header-only, golden-vector
unit-tested, `diffusion/euler_scheduler.h`) driving **three sequential** ORT
DirectML sessions (text encoder → UNet → VAE decoder), created→run→destroyed per
stage to fit the console GPU budget (`uwp-constraints.md` §5/§7). Plain ORT
DirectML coexists with the XAML compositor in-process (unlike ORT GenAI's DML
init — §7). Optional TAESD tiny VAE shortens the decode stage. PNG output via
`diffusion/png_writer.h`; half-precision floats via `diffusion/half.h`. Triggered
from the Image dialog or the headless `diffuse.flag`. `LocalState\diffuse-lcm.txt`
set to `1` swaps in the LCM scheduler (`diffusion/lcm_scheduler.h`); absent, the
Euler path is unchanged.

## LAN HTTP endpoint (OpenAI-compat)

Optional, **default OFF**: a `StreamSocketListener` in `uwp/api-server.cpp`
exposes the process-wide `session_hub()` Session (shared with the chat UI —
see the session-ownership section above) plus thin UI-parity routes on the
LAN. Settings owns the live start/stop/rebind lifecycle; `App::OnLaunched`
restores it when the persistent `LocalState\api.flag` is present. The flag is
not consumed and the server coexists with the live chat UI. Port 11434
(override `api-port.txt`); `ConnectionReceived` only queues a work item so a
second LAN request can observe 503 while a streamed reply holds the compute
permit. A compute request waits up to `kApiBusyWaitMs` for a permit another
job holds, including a running **chat-UI turn**, then answers 503 `busy` with
`Retry-After`; during the session pre-load it keeps the pre-load wait (≤15 s).
Chat and images then take the hub mutex with `try_lock` → HTTP 503 `busy`,
with `Retry-After`, when it is held (`acquire_hub_or_busy`). Stopping
the endpoint does not free the Session (it is hub-owned).
Preferences and training status are file I/O only (no inference lock).

Chat runs on the hub-owned Session, over OpenAI `/v1/chat/completions` and
native Ollama `/api/chat` and `/api/generate` (`api_ollama.h` translates the
native body into the same chat request, so template, budget, sampling and stops
stay one path). `/api/ps` reports the resident model and an Ollama
`keep_alive` acts only on a model the API loaded (`session_residency.h`; the
console app keeps its model). `/api/catalog` lists the downloadable catalogue;
embeddings, Ollama-compatible pull, preferences, training status and images
complete the surface. A request with
a tool schema is a client-side proposal: the GGUF template renders it and the
response may carry `tool_calls`. The process does not run the tool
([ADR 0004](adr/0004-tool-proposals.md)). The route list and the contract
live in [api-endpoint.md](api-endpoint.md) (the owner of LAN routes);
validation is `scripts/validate-api.sh
spike|discovery|chat|stream|admission|disconnect|budget|tools|framing|embed|pull|delete|prefs|train|token|settings-token|compat|all`
(`all` skips `disconnect`, `delete` and `compat`). Capability
`privateNetworkClientServer` covers LAN inbound; no public inbound.

## Build variants and versioning

CI (`build-uwp.yml`) produces `xllama-appx` (**unified**: ORT + llama.cpp +
hash-pinned **PatchedGenAI #2280** + **PatchedOrt** extdata DLLs from
`vendor-dlls-v2`) and `xllama-appx-llamacpp` (llama.cpp only). The MSIX version is
`Major.Minor.Build` from `uwp/AppxManifest.xml` (bumped per release) with the
**Revision auto-stamped from the CI run number** (`build-uwp.ps1 -BuildRevision`),
so in-place console updates never collide on identity. Exception: **1.5.0.0
changed the package identity itself** (`VenereLabs.xllama` →
`GianlucaMazza.xllama`, PR #163) — across that boundary there is no in-place
update: it installs as a new app and LocalState does not carry over (see
`install-release.md`). No chat model is a default: the first launch opens
**Choose a model** with the catalogue's `recommended` entry (**`lfm25-350m`**)
preselected (`model_recommendation.h`), and nothing downloads until the user
picks one.

On Linux, the `linux-ort` preset builds the same unified composition on the CPU:
llama.cpp plus the upstream ONNX Runtime and ORT GenAI releases that
`uwp/packages.config` pins, fetched and hash-checked by
`scripts/fetch-ort-genai.py`. CI job `build (linux-ort)` runs the host suite
there, including `test_session_ort.cpp` on the catalogue's
`smollm2-360m-cpu-int4`. DirectML and the patched vendor DLLs stay UWP-only.

## Training pillar (exploration)

First-class subsystem for **learning adapters and producing loadable weights**.
**SSOT (RE inventory, capability matrix, hybrid loop):**
[training-architecture.md](training-architecture.md). Platform facts:
[uwp-constraints.md](uwp-constraints.md) §13. Ops: [`training/README.md`](../training/README.md).

```
┌─────────────────────────┐     artefacts      ┌──────────────────────────┐
│ TrainingJob (A or B)    │ ─────────────────► │ Inference Session        │
│ host PEFT / partial FT  │                    │ Lane C serve             │
└─────────────────────────┘                    └──────────────────────────┘
 Lane B = last-block ggml-opt partial FT; host + console gates PASS (available)
```

### Contracts (C++)

- `TrainingJob` / capability table — `training_params.h` / `training.h`
- `training_capabilities()` / `xllama-cli --training-capabilities` (RE matrix)
- `validate_training_job` accepts `device=device` only when the bounded Lane B
  engine is compiled (`XLLAMA_DEVICE_TRAIN`)
- CLI: `--validate-train-job`; `--train-job` dispatches host PEFT or the
  in-process partial-FT engine by method

### Capability headline (see SSOT for full RE)

| Lane                    | Status today                                                               |
| ----------------------- | -------------------------------------------------------------------------- |
| **A Host PEFT + merge** | **Available** (marker job PASS)                                            |
| **B Device partial FT** | **Available** in llamacpp/unified builds; host + console marker gates PASS |
| **C Serve merged GGUF** | **Available**; runtime LoRA via `SessionParams.lora_path` / CLI `--lora`   |

### Personalization status (Phases 8–11)

| Phase   | What shipped (headline only)                                   |
| ------- | -------------------------------------------------------------- |
| **8–9** | Host PEFT, runtime LoRA, preference UI, operator pull loop     |
| **10**  | Lane B on-device `partial_ft` available (marker gates PASS)    |
| **11**  | In-app train + publish `personalized`; LAN prefs/status/images |

**Do not expand the Phase 11 flow here** — code map, preflight, and diagram live
in [training-architecture.md §11](training-architecture.md). Pad steps:
[using-the-app.md](using-the-app.md). Headless harness remains `train.flag` /
`validate-console-training.sh device-train`.

FloppyLM is not an xllama training lane and not a rewrite of A/B/C.
[PR #301](https://github.com/gianlucamazza/xllama/pull/301) closed without
merge on 2026-10-01; this tree has no FloppyLM engine. Status:
[floppylm.md](floppylm.md).

## Inference surfaces: in scope vs deferred

The shipping inference surfaces are **multi-turn generate** (demo chat UI +
optional LAN OpenAI-compat) on a **single resident session**. Chat is the
showcase shell, not the product thesis — [positioning.md](positioning.md).
The following are **not** implemented and must not be half-added:

| Surface                                          | Status          | Why deferred / rule                                                                                                                                                             |
| ------------------------------------------------ | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Chat instruct (all catalogue text models)        | **In scope**    | One `ChatFormat` + `Session::generate`                                                                                                                                          |
| Coding **chat** (`role: coding`, larger `n_ctx`) | **In scope**    | Same path; catalogue policy only                                                                                                                                                |
| Thinking models (basename `thinking` or `a1b`)   | **In scope**    | ChatML; `strip_thinking_content` → `postprocess_output` drops `<think>…</think>` for display/persist (KV still saw full stream). Catalogue: `lfm25-8b-a1b` (detected by family) |
| Prompt-lookup speculative (#210, k=2)            | **In (opt-in)** | Same `decode_loop` / `Session`; **default OFF** after console M3 1.04× FAIL gate. Not a second backend. Campaign: [phase15-re-opt.md](phase15-re-opt.md)                        |
| FIM / fill-in-middle / IDE completion            | **Out**         | Second prompt surface (`render_fim` + completions route); not wired                                                                                                             |
| Tool-calling / agent loops                       | **Out**         | Schema + multi-step orchestration above `Session`                                                                                                                               |

Two consequences of "the history is stripped, the KV is not", both deliberate:

- **No KV snapshot (#170b) for thinking models.** On return, the rendered prompt
  (stripped) diverges from the resident tokens (full CoT) inside the first
  assistant turn, so the #170a prefix diff collapses — on LFM's hybrid cache, to a
  full re-prefill. `SaveKvSnapshotAsync` returns early instead of writing tens of MB
  to buy nothing. In-conversation delta reuse is unaffected: there the KV is the
  truth and `render_delta` only closes the turn.
- **An answer can postprocess to empty** when the reasoning block is truncated
  (`n_predict` exhausted). The UI substitutes an explicit "reasoning only" turn:
  before, the message was dropped silently, leaving the raw CoT orphaned on screen
  and a user turn with no reply in the saved history.

**Gate to catalogue:** measure on host Release → console headless bench → only
then a `manifest.json` entry with a **complete** product path (template, load,
session policy, and for thinking: postprocess). Measured ≠ shipped without that.

## Model validation ladder (best practice)

For a support question, look up the exact model and quantization in the
[model matrix](model-matrix.md) and check the [catalogue](../uwp/models/manifest.json).
For an experimental MoE, follow the [streaming evidence](research/moe-streaming-candidates.md#how-to-check-a-model).
Record the device, backend and execution path alongside the result.
A successful host load alone leaves console validation open.

```text
host Release smoke (quality + peak)
    → console headless bench (tok/s, peak, n_ctx)
        → phase*.csv under bench/results/
            → optional row in bench/benchmark-summary.json
                → generate-benchmark-summary.py
                    → docs/benchmarks.md (numbers SSOT)
    → if product-complete: uwp/models/manifest.json
        → docs/model-matrix.md (status SSOT)
```

- **Do not** invent a second performance table in README or model-selection.
- **Do not** catalogue on host-only evidence for Series S claims.
- **Do not** special-case Settings when a catalogue field already owns the
  policy (`n_ctx`, `role`).
- **Do not** let a heuristic decide product behaviour. A chars-per-token estimate
  may _bound work_ (what the UI renders, what routing counts before a tokenizer
  exists); only an exact measurement may _decide_ what the user gets. Every #133
  recurrence — three so far — was an estimate promoted from bound to decision.
- **Do not** restate a number a generated file already owns unless a gate checks
  the copies agree. `check-coherence.py` now pins the `model-matrix.md` metrics
  rows against `phase14-console.csv`; that is the price of the second copy.

## Unit test map (host suite)

One doctest binary, `xllama-tests`, built from `tests/test_*.cpp`. CI prints
the case and assertion totals (`Verify the test-suite size`); this page does
not keep a second copy. Headers without a dedicated file are header-only RAII wrappers or UWP-only types
(`llama_raii.h`, `ort_raii.h`, `d3d12_dyn.h`, `catalog_trust.h`).

| Test file                          | Under test                                                                                                                                                            |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_api_activity.cpp`            | `api_activity.h`                                                                                                                                                      |
| `test_api_discovery.cpp`           | `api_discovery.h` (`/health`, `/v1/models` and `/api/catalog` shapes)                                                                                                 |
| `cpu_smoke.cpp`                    | `session.h`, `decode_loop.h` (native CPU GGUF numerics; run by `scripts/run-cpu-smoke.py`, not ctest)                                                                 |
| `test_api_sampling.cpp`            | `api_sampling.h` (field ranges, `repeat_penalty` spelling, model values, negative seed)                                                                               |
| `test_catalogue.cpp`               | `catalogue.h` parse of the shipped manifest, malformed entries, signed envelope, Store SKU `store` filter                                                             |
| `test_model_recommendation.cpp`    | `model_recommendation.h`: the recommended chat entry, download size and measured-speed label (Store omits tok/s)                                                      |
| `test_content_filter.cpp`          | `content_filter.h` phrase list, word-boundary match, Store default-on, LocalState opt-in                                                                              |
| `test_llama_patches.cpp`           | `llama_patches.h` (the list equals `patches/0*.patch`, in order)                                                                                                      |
| `test_api_ollama.cpp`              | `api_ollama.h` (native Ollama request translation, refusals, `think`, tool replay, `keep_alive`, `num_ctx`, `ollama_chat_model`)                                      |
| `test_api_chat_wire.cpp`           | `api_chat_wire.h` (OpenAI completion and chunk bodies, native Ollama objects, usage, error object)                                                                    |
| `test_api_request_fields.cpp`      | `api_request_fields.h` (LAN generation fields: model, reply limit, `num_ctx`, sampling, `stop`, type errors)                                                          |
| `test_reasoning_budget.cpp`        | `reasoning_budget.h` (#680 meter: counting, injection point, split close tag, budget 0; value and room rules; request decision; GUI helper)                           |
| `test_reasoning_control.cpp`       | `reasoning_control.h` (#648 policy table, `reasoning_effort` / `enable_thinking` parsing, plain-chat and tool renders of the effective decision)                      |
| `test_response_format.cpp`         | `response_format.h` (#1169): schema to grammar and its errors, reasoning off; opt-in a reply that parses and ends                                                     |
| `test_session_residency.cpp`       | `session_residency.h`, `session_hub.h` residency (who owns the session, `keep_alive_action`, stale leases)                                                            |
| `test_transient_job.cpp`           | `streamed_job.h` slot exclusion, idle handoff and recovery, `transient_job.h` fit-or-release (SD-Turbo and Whisper headroom, unmeasured job, host limit)              |
| `test_thinking_split.cpp`          | `thinking_split.h` (batch and stream reasoning split, spans, reasoning token count, `split_output`)                                                                   |
| `test_compute_admission.cpp`       | `compute_admission.h`                                                                                                                                                 |
| `test_session_preload.cpp`         | `session_preload.h`: pre-load admission, the skip log line and the retry on permit release                                                                            |
| `test_api_connection.cpp`          | `api_connection.h` — overlapping compute requests are 200+503; bounded busy wait, waiter cap; connection-gate bound                                                   |
| `test_admission_allocation.cpp`    | Isolated allocation-failure test for connection and compute permit ownership                                                                                          |
| `test_api_failure.cpp`             | `api_failure.h` — HRESULT and std exception classification, status per kind                                                                                           |
| `test_debug_dashboard.cpp`         | `debug_dashboard.h`                                                                                                                                                   |
| `test_api_config.cpp`              | LAN API port: default, bind range, autopilot `set_api` default (`api_port.h`)                                                                                         |
| `test_lan_address_display.cpp`     | `lan_address_display.h` — masked vs revealed LAN URL, Hide toggle, Tick always hides, autopilot state line                                                            |
| `test_api_policy.cpp`              | `api_policy.h` numeric admission (F01)                                                                                                                                |
| `test_api_pull.cpp`                | `api_pull_policy.h`, `withdrawn_models.h`                                                                                                                             |
| `test_app_settings.cpp`            | `app_settings.h` — settings.json parse/format, per-field fallback, legacy file, round trip                                                                            |
| `test_autopilot.cpp`               | `autopilot.h`                                                                                                                                                         |
| `test_bench.cpp`                   | bench CSV (`inference.h`), `platform.h`, `benchmark_identity.h`                                                                                                       |
| `test_cancel_policy.cpp`           | `cancel_policy.h`                                                                                                                                                     |
| `test_abort_reason.cpp`            | `abort_reason.h` — abort reason to log text, and when a set flag counts as a request                                                                                  |
| `test_chat_turn_outcome.cpp`       | `chat_turn_outcome.h` — pad status line and message withdrawal when a chat turn ends                                                                                  |
| `test_capture_probe.cpp`           | `capture_probe.h`                                                                                                                                                     |
| `test_chat_history.cpp`            | `uwp/chat-history.h`                                                                                                                                                  |
| `test_chat_prompt.cpp`             | `chat_prompt.h`, `src/bridge/prompt_tokenize.h` (vocabulary-only Qwen2 file), `bench/eval/context-depth.json` prompts                                                 |
| `test_main.cpp`                    | doctest entry point; stall watchdog off unless `XLLAMA_INFER_STALL_TIMEOUT_S` is exported                                                                             |
| `test_tmpdir.cpp`                  | `tests/test_tmpdir.h`: the unique temporary directory every host test writes in (#814)                                                                                |
| `test_cli.cpp`                     | `cli.h`                                                                                                                                                               |
| `test_decode_loop.cpp`             | `decode_loop.h` via `run_inference` (opt-in model)                                                                                                                    |
| `test_decode_faults.cpp`           | GGUF decode outcomes, speculative KV alignment, and model-backed Session recovery under injected backend faults                                                       |
| `test_d3d12_weight_transfer.cpp`   | `src/bridge/ggml_d3d12_transfer.h` (the backend's transfer, fence and graph-binding code) on a queue double, real GGML scheduler                                      |
| `test_inference_progress.cpp`      | `inference_progress.h` cadence, stall policy, watchdog                                                                                                                |
| `test_asr.cpp`                     | `asr.h` languages, request check, prompt, hint, token cut, fallback rules; real run with `XLLAMA_TEST_ASR_MODEL` (hint window, runaway fallback)                      |
| `test_audio_pcm.cpp`               | `audio_pcm.h` WAV formats and malformed input, resample pass/stop band, energy check, trim, WAV round trip, 30 s cap                                                  |
| `test_mic_select.cpp`              | `mic_select.h` default, pinned, missing pinned and empty device list                                                                                                  |
| `test_dictation.cpp`               | `dictation.h`: setup state, model choice and label, caret insertion and spacing, outcomes, consent and open-failure lines, clip names                                 |
| `test_latency_stats.cpp`           | `latency_stats.h` ITL samples (first token excluded) and nearest-rank p50/p95/p99                                                                                     |
| `test_local_knob.cpp`              | `local_knob.h` LocalState file read/write, CRLF/trim normalisation, strict integer knobs, receipt and marker order                                                    |
| `test_receipt_format.cpp`          | `receipt_format.h` exact bytes of the bench-kv, mic, diffuse and asr receipts                                                                                         |
| `test_device_train.cpp`            | `device_train.h`                                                                                                                                                      |
| `test_diffusion.cpp`               | `diffusion/` (Euler golden vectors, LCM step table, LCM-off = Euler, request contract)                                                                                |
| `test_diskbw.cpp`                  | `diskbw.h`                                                                                                                                                            |
| `test_embedding.cpp`               | `embedding.h`                                                                                                                                                         |
| `test_d3d12_shader_model.cpp`      | `d3d12_shader_model.h` E_INVALIDARG step-down and the SM 6.4 device requirement (#796)                                                                                |
| `test_d3d12_submission.cpp`        | `d3d12_submission.h` rejected and accepted markers, removal sentinel, wait expiry, campaign retention and admission                                                   |
| `test_d3d12_fault_probe.cpp`       | `d3d12_fault_probe.h` flag reader and weight shape, receipt JSON, the pass rule with one case per failed condition, the non-Windows stub                              |
| `test_d3d12_q8_quant.cpp`          | `d3d12_q8_quant.h` host twin: integer div/fp16, q8_0/q8_K byte identity with ggml-cpu, real RMSNorm rows, NaN/inf, preconditions                                      |
| `test_d3d12_queue_probe.cpp`       | `d3d12_queue_probe.h` sequence and init-stage tables, flags, receipt JSON, each campaign's truth table, unreadable receipt sets, the stub                             |
| `test_ggml_d3d12.cpp`              | `d3d12_experts.h` (MUL_MAT_ID), `ggml_d3d12.h`, `src/bridge/llama_gpu.h`; optional MMV fallback; IQ3 55 GB/s measured decode floor; others 100                        |
| `test_d3d12_barrier_ranges.cpp`    | `d3d12_barrier_ranges.h` (#753 segment barrier predicates: RAW/WAR/WAW, view and xq ranges, broadcast-operand overlaps)                                               |
| `test_d3d12_fusion_ownership.cpp`  | `d3d12_fusion_ownership.h` (#753 split ownership, external consumers, and GGML allocator reuse)                                                                       |
| `test_d3d12_rms_norm.cpp`          | `d3d12_rms_norm_reference.h` (#753 CPU norm arithmetic and DAZ/FTZ reference)                                                                                         |
| `test_d3d12_flash_reference.cpp`   | #754 pinned CPU F16 KV reference, causal mask, output permutation and decode/prefill accumulation                                                                     |
| `test_gpubw.cpp`                   | `gpubw.h`                                                                                                                                                             |
| `test_gpugemv.cpp`                 | `gpugemv.h`                                                                                                                                                           |
| `test_gpustep.cpp`                 | `gpustep.h`                                                                                                                                                           |
| `test_http_framing.cpp`            | `http_framing.h`                                                                                                                                                      |
| `test_api_auth.cpp`                | `api_auth.h` LAN API token (#968): api-token.txt and fail closed, open discovery routes, Bearer check, 401 reply                                                      |
| `test_api_host.cpp`                | `api_host.h` Host names the LAN API answers to (#1273): addresses, local names, DNS names refused, malformed values, api-hosts.txt                                    |
| `test_api_origin.cpp`              | `api_origin.h` browser origins the LAN API serves (#968): default schemes, api-origins.txt entries, `*`, no Origin                                                    |
| `test_multipart.cpp`               | `multipart.h`: boundary parameter, part headers, quoted names, limits, malformed bodies                                                                               |
| `test_api_transcription.cpp`       | `api_transcription.h`: form fields, each refusal with its status, code and param, json and text replies                                                               |
| `test_api_rerank.cpp`              | `api_rerank.h`: request fields, each refusal and its param, reply order, `top_n`, `return_documents`                                                                  |
| `test_rerank.cpp`                  | `rerank.h` pair layout, truncation, order; opt-in parity on the #558 fixture (`XLLAMA_TEST_RERANK_MODEL`)                                                             |
| `test_api_route.cpp`               | `api_route.h` — every route, method mismatch, exact match, preflight                                                                                                  |
| `test_api_delete.cpp`              | `api_delete.h`: DELETE /api/delete; models\ list/size/remove (loaded, adapter base, .complete, incomplete leftover, `.removing`, shards, POSIX symlinks)              |
| `test_json_utils.cpp`              | `json_utils.h`                                                                                                                                                        |
| `test_kv_store.cpp`                | `kv_store.h`                                                                                                                                                          |
| `test_atomic_file.cpp`             | `atomic_file.h`: replace, failure stages, `durable_rename`, parent-directory flush through a test hook                                                                |
| `test_download_retry.cpp`          | `download_retry.h` (#1192): stall cut, which download faults retry and their backoff, error text                                                                      |
| `test_logit_parity.cpp`            | `logit_dump.h` (opt-in model)                                                                                                                                         |
| `test_tensor_capture.cpp`          | `tensor_capture.h`                                                                                                                                                    |
| `test_manifest_merge.cpp`          | `manifest_merge.h`, `withdrawn_models.h`                                                                                                                              |
| `test_membw.cpp`                   | `membw.h`                                                                                                                                                             |
| `test_context_admission.cpp`       | Public GGUF session, failed quantized context, default-KV admission under pressure and retry after relief (pinned CPU fixture)                                        |
| `test_memory_admission.cpp`        | `memory_admission.h` (host limit, GPU budget, refusal prefix); `Session::estimate_memory` opt-in in `test_session.cpp`                                                |
| `test_model_provision.cpp`         | `model_provision.h`                                                                                                                                                   |
| `test_model_file_plan.cpp`         | `model_file_plan.h`                                                                                                                                                   |
| `test_moe_expert_cache.cpp`        | Expert slice admission, eviction, lease lifetime, Reader failures, cancellation and counters                                                                          |
| `test_moe_expert_stream.cpp`       | Bitwise parity on generated lfm2moe GGUF data (1 and 4 threads, 1/2/all slots), failed and cancelled reads, refusals, held-file path replacement. Only in `linux-moe` |
| `test_moe_resident_operator.cpp`   | Resident CPU `MUL_MAT_ID` against scalar dots, plus GGUF-backed selected slices against resident outputs for F32, Q4_K and Q6_K                                       |
| `test_moe_streaming.cpp`           | `moe_streaming.h`                                                                                                                                                     |
| `test_model_write.cpp`             | `model_write.h`                                                                                                                                                       |
| `test_path.cpp`                    | `path_utils.h`                                                                                                                                                        |
| `test_personalize.cpp`             | `personalize.h`                                                                                                                                                       |
| `test_chat_markdown.cpp`           | `chat_markdown.h` (console chat view: md4c blocks, streaming view never shows markup mid-token, #851)                                                                 |
| `test_trained_model.cpp`           | `trained_model.h`: trained models apart from downloads — provenance.json, listing, model dir, catalogue entries, publication, removal                                 |
| `test_preference_capture.cpp`      | `preference_capture.h`                                                                                                                                                |
| `test_prefix_snapshot.cpp`         | `prefix_snapshot.h` — extension keeps; slack restore; regenerate restores; attention prefix required; longest shared checkpoint; grid and byte budget                 |
| `test_context_shift.cpp`           | `context_shift.h` — #169 / #723 shift admission, mode selection (`InPlace` / `Rebuild`), checkpoint selection, turn-aligned discard                                   |
| `test_granite_hybrid_snapshot.cpp` | #512 restore on Granite-4.0-H-Tiny (opt-in `XLLAMA_GRANITE_H_TINY`; skips in CI)                                                                                      |
| `test_prompt_budget.cpp`           | `prompt_budget.h`                                                                                                                                                     |
| `test_probe_host.cpp`              | Probe rows' `host` from the operator's declaration (#1022): `membw` body with `-t1`, the other five rows, verdict parsers                                             |
| `test_ramceil.cpp`                 | `ramceil.h`                                                                                                                                                           |
| `test_routing_policy.cpp`          | `routing_policy.h`                                                                                                                                                    |
| `test_model_sampling.cpp`          | `model_sampling.h` (layer order, catalogue `sampling` parse, bundled manifest)                                                                                        |
| `test_sampling.cpp`                | `sampling.h` (CLI/Session parity opt-in)                                                                                                                              |
| `test_state_restore_memory.cpp`    | Public hybrid KV restore with a tiny LFM2, serialized buffer lifetimes, allocation failure, retry and greedy parity                                                   |
| `test_sdk_consumer.cpp`            | Linux CMake consumer compile, link and upstream header visibility                                                                                                     |
| `test_lantern_gate.cpp`            | [Lantern Gate courtyard](../demo/lantern-gate/courtyard.h) input, collision, dialogue, cancellation, frame traces, quest progression and replay                       |
| `test_dialogue.cpp`                | `dialogue.h` turn admission, cancellation, history, shutdown, failure recovery and optional local GGUF                                                                |
| `test_session.cpp`                 | `session.h`, `session_hub.h`                                                                                                                                          |
| `test_session_spec.cpp`            | `session_spec.h`, hub reuse rule                                                                                                                                      |
| `test_session_ort.cpp`             | `OrtSession` on a real ORT GenAI CPU model (`linux-ort` build, `XLLAMA_TEST_ORT_MODEL`)                                                                               |
| `test_speculative.cpp`             | `speculative.h`                                                                                                                                                       |
| `test_sse.cpp`                     | `sse.h` framing and UTF-8 boundaries                                                                                                                                  |
| `test_stability_attribution.cpp`   | `stability_attribution.h`                                                                                                                                             |
| `test_stop_filter.cpp`             | `stop_sequence_filter.h` parity with `apply_stop_sequences`                                                                                                           |
| `test_tool_budget.cpp`             | `tool_budget.h`                                                                                                                                                       |
| `test_tool_proposal.cpp`           | `api_policy.h`, `tool_request.h`, `tool_transcript.h`, `prompt_budget.h`, `tool_template.h`, `chat_prompt.h`, `train_render.h`                                        |
| `test_training.cpp`                | `training.h` / `training_params.h`                                                                                                                                    |
| `test_utf8.cpp`                    | `utf8_utils.h` (all platforms; invalid input → U+FFFD)                                                                                                                |

## UWP headless flag registry

`uwp/App.cpp` (`HeadlessView::Run`) activates a `CoreWindow` without a swapchain
or XAML compositor, giving D3D12-clean hosts for DirectML work. The following
flags are supported:

| Flag                   | Entry point                           | Purpose                                                                                                  |
| ---------------------- | ------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `bench.flag`           | `main_loop`                           | Model benchmark (tok/s, peak, latency)                                                                   |
| `diffuse.flag`         | `run_diffuse`                         | SD-Turbo diffusion pipeline (headless)                                                                   |
| `diffuse-inproc.flag`  | `run_diffuse` in-process              | Diffusion on background MTA thread inside XAML process                                                   |
| `membw.flag`           | `run_membw`                           | CPU STREAM bandwidth probe                                                                               |
| `moe-reader.flag`      | `run_held_reader_probe`               | [Reader and CPU probes](../bench/moe-streaming/windows-reader/README.md#console) only                    |
| `diskbw.flag`          | `run_diskbw`                          | NVMe sequential + random read probe                                                                      |
| `gpubw.flag`           | `run_gpubw`                           | GPU STREAM probe (D3D12 compute shader)                                                                  |
| `gpugemv.flag`         | `run_gpugemv`                         | Q4_K GEMV density probe (D3D12 compute shader)                                                           |
| `gpustep.flag`         | `run_gpustep(false)`                  | GGUF GPU decode probe D1 ([gguf-gpu-decode.md](gguf-gpu-decode.md))                                      |
| `gpustep-inproc.flag`  | `run_gpustep(true)`                   | D1d: the same probe inside the XAML process                                                              |
| `d3d12be.flag`         | `run_d3d12_selftest`                  | d3d12 backend selftest vs the CPU (MUL_MAT, GET_ROWS, ADD, ROPE)                                         |
| `d3d12fault.flag`      | `run_d3d12_fault`                     | d3d12 fault probe: one stalled submission, then a CPU request (#714)                                     |
| `d3d12queues.flag`     | `run_d3d12_queues`                    | d3d12 queue probe: one queue, state, or init sequence per launch (#941)                                  |
| `ramceil.flag`         | `run_ramceil`                         | Heap ceiling probe (commit in steps)                                                                     |
| `mic.flag`             | `run_mic_probe`                       | Microphone probe through `MicRecorder` (`uwp/mic-capture.*`): default endpoint, then every listed device |
| `mic-consent.flag`     | `start_mic_consent_if_requested` (UI) | Normal UI launch that asks for microphone consent from the window; result in `mic-consent-result.txt`    |
| `native-capture.flag`  | capture probe                         | GraphicsCapture availability probe (`capture_probe.h`)                                                   |
| `logits.flag`          | `run_logits`                          | Logit-parity dump (float32 + JSON sidecar)                                                               |
| `asr.flag`             | `run_asr_probe`                       | Whisper probe via `audio_pcm.h` and `asr::Transcriber` (#555)                                            |
| `oprepro.flag`         | `run_oprepro`                         | Single-op CPU-vs-DML diagnostic (`repro.onnx`)                                                           |
| `train.flag`           | `run_train`                           | On-device training (Lane B partial FT)                                                                   |
| `api.flag`             | `run_server`                          | LAN API server (persistence via `LocalState\api.flag`)                                                   |
| `debug-dashboard.flag` | MainPage (persistence)                | Optional debug dashboard panel; default off; does not replace chat                                       |

## UWP front-end summary

`MainPageController` (`uwp/MainPage.cpp`) owns the chat UI surface. Key flows:

- **B button** (`BackRequested`): discards a dictation being recorded, then
  cancels a running inference; otherwise does nothing. Unhandled
  `BackRequested` suspends the app — the handler now always marks the event
  handled.
- **Gamepad**: `GamepadView` clears output; `GamepadY` focuses the prompt box;
  `GamepadX` held is push-to-talk dictation (KeyDown/KeyUp handlers on the
  page with handledEventsToo; a repeated KeyDown is ignored).
- **Dictation** (`uwp/mainpage-dictation.cpp`, ADR 0016 §7; ORT builds, not
  the Store SKU): hold X or the **Dictate** button. No default language or
  model: the first use opens "Set up dictation". Then the model download,
  the microphone consent prompt (`request_mic_consent`, `uwp/mic-capture.h`),
  `MicRecorder::open` on a worker thread, a 250 ms level/elapsed timer that
  stops at 30 s, and, under the compute permit, the shared
  `bridge::transcribe_prepared` (`uwp/inference-bridge.h`), the same run the
  LAN `/v1/audio/transcriptions` route uses. The text goes in at the prompt
  box's caret (`dictation.h`) and is never sent. Audio stays in memory.
- **Token streaming**: `m_token_buffer` drained to screen by a 40 ms
  `DispatcherTimer` (`FlushTokenBuffer`); live tok/s counter derived from
  `m_first_token_at`.
- **Smart autoscroll**: `m_at_bottom` tracked via `ScrollViewer.ViewChanged`;
  auto-scroll suppressed during manual scroll-up.
- **Feedback controls**: Like/Dislike/Correct buttons with `ContentDialog`
  correction dialog (TextBox) that rebuilds the assistant message.
- **History dialog**: `ContentDialog` with `ListView`, per-item delete, clear-all;
  leak fix via `winrt::make_weak(dlg)` (#219).
- **KV snapshot save**: `WaitKvSnapshotAsync` (#216 race fix) +
  `SaveKvSnapshotAsync` with thinking-model early-return and ORT-backend skip.
- **Catalogue model knobs**: `ApplyCatalogueModelKnobs` applies `n_predict` from
  manifest on model select (thinking models get 1024).
- **GGUF GPU layers**: `EnsureSession` and the LAN API both resolve
  `resolve_gguf_gpu_layers(entry.gpu_layers, gguf_gpu_layers_knob())`. The
  catalogue default (D3) applies unless the operator file
  `gguf_gpu_layers.txt` exists; `0` there forces the CPU. A change reloads the
  resident session.
- **GGUF threads**: `CatalogueSessionParams` also applies
  `resolve_gguf_n_threads(gguf_n_threads_knob())`. Absent
  `LocalState\gguf_n_threads.txt`, `0`, or an invalid value leaves
  `n_threads` at 0 (llama.cpp auto, capped at 6 on UWP). Threads are not
  part of `same_load` (ADR 0007), so the count is taken on the next session
  create. GPU-layer resolution is unchanged.
- **Manifest cache**: parsed once, cached; invalidated on personalized-model
  publish.
- **Debug dashboard** (opt-in, default off): Settings toggle and/or
  `LocalState\debug-dashboard.flag` show a collapsed-by-default panel of real
  hub, LAN, and inference readings composed by `debug_dashboard.h`. Chat
  controls stay in place; missing sources render as `unavailable`.
  Autopilot's `dump_dashboard` action writes the same text to
  `LocalState\debug-dashboard.txt`, whether or not the panel is shown, so a host
  check reads the strings the tests pin: the panel is taller than the screen and
  scrolls away after a turn, so a frame cannot show every row (#1040).
- **LAN API panel**: while the endpoint is on, the header keeps the on/off
  indicator visible and hides the console address until the bottom-bar
  **Address** button (eye glyph, between Image and Run; Narrator **Show
  address**) is pressed (`lan_address_display.h`). The URL is its own wrapping
  line under the indicator. The button is enabled while listening; while the
  address is shown it reads **Hide** (Narrator **Hide address**). Settings has
  a text button with the full names and the same rules. The address hides on
  Hide, when focus leaves the button, or when the reveal timer ticks.

`ChatHistory` (`uwp/chat-history.h`) persists conversations as JSON files under
`LocalState\chats\<id>.json` (`id`, `title`, `messages[]` with `role`, `content`,
`ts` (Unix seconds), `partial`, `feedback_label`). An `index.json` (sorted by
`last_modified` desc) drives the History dialog. A save stages and checks the conversation before replacing it, then stages and replaces the index. A per-chat `.pending` file lets the next index load reconcile a save interrupted between the replacements. Recovery retains the marker and the previous index entry if the conversation cannot be decoded, without blocking other saves. A readable but invalid index is rebuilt from the conversation files, which stay authoritative. Staged files are flushed to the device and replaced with a write-through rename (`atomic_file.h`), so a completed save survives a power loss. It validates index timestamps and message counts before replacement and retains only metadata while reconciling multiple conversations. Opening a missing or invalid chat leaves the active conversation and its KV state in place. `TitleFrom()` takes the first
non-empty line of the first user message (at most 60 UTF-8 bytes, including the ellipsis). IDs use
`CoCreateGuid`.

Deletion records a `.deleting` marker before removing a conversation. Recovery keeps the existing index entry when the body is still present and removes it when the body is gone. A failed index replacement leaves the marker for retry. **Clear all** keeps surviving chat entries and their KV snapshots, including an active conversation whose first save failed. The UI reports which stage is pending.

`ManifestEntry` (`uwp/model-downloader.h`) schema:

| Field         | Type          | Default       | Effect                                                                                                                                                                                                                                                                                                                                                     |
| ------------- | ------------- | ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `name`        | `wstring`     | —             | Catalogue identifier                                                                                                                                                                                                                                                                                                                                       |
| `display`     | `wstring`     | —             | User-facing name                                                                                                                                                                                                                                                                                                                                           |
| `kind`        | `wstring`     | `"ort-genai"` | `"ort-genai"` / `"diffusion"` / `"gguf"`                                                                                                                                                                                                                                                                                                                   |
| `hf_base_url` | `wstring`     | —             | Download source (GitHub Release / HF)                                                                                                                                                                                                                                                                                                                      |
| `files`       | `ModelFile[]` | —             | `{filename, remote, approx_bytes, sha256, role}`                                                                                                                                                                                                                                                                                                           |
| `lora`        | `wstring`     | —             | GGUF LoRA relative to model dir                                                                                                                                                                                                                                                                                                                            |
| `lora_scale`  | `double`      | `1.0`         | LoRA scale factor                                                                                                                                                                                                                                                                                                                                          |
| `n_ctx`       | `int`         | `0`           | `0` → `kDefaultNCtx` (2048); else ≥ 512; GGUF ≤ trained context, ORT ≤ 8192                                                                                                                                                                                                                                                                                |
| `n_predict`   | `int`         | `0`           | `0` → keep Settings value; applied on model select                                                                                                                                                                                                                                                                                                         |
| `role`        | `wstring`     | `""`          | `""` (chat), `"coding"` (coding system prompt; the window is `n_ctx`), `"embedding"`, `"transcription"` or `"rerank"` (not chat)                                                                                                                                                                                                                           |
| `gpu_layers`  | `int`         | `0`           | GGUF layers on the d3d12 backend by default (0 = CPU)                                                                                                                                                                                                                                                                                                      |
| `headroom_mb` | `int`         | `0`           | Measured working-set increase of a per-use job (image, transcription, rerank) for `transient_job.h`; `0` = unmeasured, always releases the chat model; required on `diffusion`, `transcription` and `rerank` entries                                                                                                                                       |
| `sampling`    | object        | `{}`          | Per-model sampling defaults (see below); an invalid one refuses the entry                                                                                                                                                                                                                                                                                  |
| `store`       | `bool`        | `false`       | Store SKU allowlist (`filter_store_catalogue`). Developer Mode ignores it. `true` only for App-budget CPU chat; image / GPU-offload entries are dropped even if set. Models that need an in-app licence acceptance the app does not have (Gemma Prohibited Use, Llama 3.2 AUP) stay `false`. Threshold: `kStoreAppPeakBudgetMiB` (512), see `catalogue.h`. |
| `measured`    | object        | absent        | Series S figures `{decode_tps, prefill_tps, peak_mib, source}` copied from the entry's generated row in `bench/benchmark-summary.json`; `check-coherence.py` fails when a copy drifts from the row or the row is not a Series S host. The model choice and `/api/catalog` show them before a download                                                      |
| `recommended` | `bool`        | `false`       | The one chat model the catalogue recommends (`model_recommendation.h`); it must be on the Store allowlist and carry `measured`. The first-launch choice preselects it; nothing downloads it without the user. No model ships in the MSIX (`check-coherence.py` and the MSIX inventory refuse weight files)                                                 |

`origin` and `base` are not read from any JSON: `LoadModelManifest` sets
`origin` to `catalogue` for the signed catalogue, `override` for the operator's
LocalState `manifest.json`, and `trained` for the models trained on this
console, which it appends from `LocalState\trained\<id>\provenance.json`
(`trained_model.h`, with `base` the catalogue id they were trained from).
`local_model_dir` is the one rule for where an id loads from: `trained\<id>`
for a trained model, else `models\<id>`.

`IsModelProvisioned(name, expected_files)` runs in dual mode: **expected-aware**
requires the manifest's `files[].filename` to be present (case-insensitive),
while **loose** mode (no catalogue entry) accepts any `.gguf`. GPU routing
requires a size-only `weight_pins_verified` (weight and data pins only —
`files[].role`, documented filename default when omitted) **and** a LocalState
`.complete` marker (hashes ran at download/promotion) **and** an idle
`ModelWriteGate` (`gpu_ready_for_routing`). Licence and notice rows do not
block the size check; a missing marker still keeps GPU off.
`busy()` is process-wide: any model write — including the up-front hash pass
after `begin()` drops the marker — forces CPU for **new** conversations. The
routing choice sticks for the conversation; GPU returns only after the writer
is idle, in a new conversation. HTTP fetch is `classify_file_pin` after a
real hash when the pin has one; `only_sidecars_missing` (size-only) is what
lets the selected chat model become ready without a network round-trip. The
CPU sidecar write runs first; `EnsureGpuModelIfNeeded` is chained from that
write's `on_done` so the two do not contend for the single gate.

## CLI flags (complete enumeration)

`src/main.cpp` + `src/bridge/cli.cpp`:

| Flag                              | Purpose                                                              |
| --------------------------------- | -------------------------------------------------------------------- |
| `-m, --model <path>`              | Model path (GGUF on Linux)                                           |
| `-p, --prompt <text>`             | Prompt text (repeatable with `--embed`)                              |
| `-n, --n-predict <N>`             | Max tokens to generate                                               |
| `-c, --ctx <N>`                   | Context size                                                         |
| `-t, --threads <N>`               | Thread count (0 = auto)                                              |
| `--temp <float>`                  | Sampling temperature                                                 |
| `--seed <int>`                    | RNG seed (-1 = random)                                               |
| `--top-p <float>`                 | Nucleus cutoff                                                       |
| `--top-k <N>`                     | Top-k cutoff                                                         |
| `--repetition-penalty <float>`    | Repetition penalty (last 64 tokens)                                  |
| `--greedy`                        | Deterministic argmax decode                                          |
| `--system <text>`                 | System message for `--chat`                                          |
| `--chat`                          | Wrap the prompt in the model's chat template, stop on its stop token |
| `--batch <N>`                     | Logical prefill batch (`n_batch`)                                    |
| `--ubatch <N>`                    | Physical prefill chunk (`n_ubatch`)                                  |
| `--kv-q8`                         | q8_0 KV cache + flash attention                                      |
| `--prompt-lookup`                 | Draft-free speculative decoding (GGUF)                               |
| `--gpu-layers <n>`                | GGUF layers on the d3d12 backend (no D3D12 on Linux → CPU)           |
| `--lora <path>`                   | GGUF LoRA adapter                                                    |
| `--lora-scale <f>`                | LoRA scale                                                           |
| `--embed`                         | Embedding smoke test (inputs via `-p`)                               |
| `--dimensions <N>`                | Embedding dimensions for `--embed` (0 = native)                      |
| `--dump-logits <path>`            | Write last prefill-token logits + JSON sidecar                       |
| `--dump-logits-stride <N>`        | Also dump every Nth prompt position's logits (ADR 0010 amendment)    |
| `--capture-tensors <dir>`         | #420: prefill tensor records (needs `--capture-spec`)                |
| `--capture-spec <spec>`           | Tensor name patterns plus `mode=`, `max_mb=` and `matmul_inputs=`    |
| `--membw`                         | CPU STREAM bandwidth probe                                           |
| `--diskbw`                        | Disk read-bandwidth probe                                            |
| `--ramceil`                       | Heap ceiling probe                                                   |
| `--gpubw`                         | GPU STREAM probe (`d3d12_ran=false` on Linux)                        |
| `--gpugemv`                       | Q4_K GEMV density probe (`d3d12_ran=false` on Linux)                 |
| `--gpustep`                       | GPU decode D1 cost-model projection (`d3d12_ran=false` on Linux)     |
| `--gpustep-verdict <csv>`         | Evaluate a D1 CSV against the gates, print the ladder                |
| `--validate-train-job <job.json>` | Validate a training job and exit                                     |
| `--train-job <job.json>`          | Run a training job                                                   |
| `--training-capabilities`         | Print the training capability matrix                                 |
| `-h, --help`                      | Usage                                                                |

Numeric options are parsed strictly: the whole text, base 10 for whole numbers (`parse_knob_i64`, the LocalState knob reader), and a finite value the field can hold. `--temp`, `--top-p`, `--top-k`, `--repetition-penalty` and `--seed` take the bounds a LAN API request has (`kApiSamplingFields` in `api_sampling.h`), so the CLI, the API and the catalogue refuse the same values; `--temp 0` is greedy. A bad value exits with the option name and the reason.

Machine-readable output: `SPEC_STATS` line on stderr for bench scripts.

## Shader pipeline

`shaders/` contains HLSL compute shaders and their AOT-compiled DXIL headers.
`shaders/targets.json` is the table of what is compiled: one row per header,
with the source, entry point, profile, extra dxc arguments, output header and
C symbol. `scripts/compile-shaders.py` is the only generator (dxc → binary → C
header) and takes target names, so a recorded blob is rebuilt only when its
source changed. It refuses a dxc other than the `DXC_VERSION` pinned in
`.github/tool-versions.conf` (dxc 1.9.2609), because another release emits
different bytes.

Each header carries `// Source-SHA256:`, a hash of the profile, entry point,
arguments and the source with every file it includes, taken after comments are
removed and blanks collapsed. `scripts/compile-shaders.py --check` recomputes
it without dxc and fails on a source changed without regenerating, a header
with no row, a row with no header, and a shader source no row compiles;
`scripts/check-coherence.py` runs it. A reworded comment keeps the hash. The
hash does not prove the blob is dxc's output for that source: `--rehash`
restamps a header without compiling, for a change dxc provably ignores.

Developer Mode UWP CI also runs `compile-shaders.py --check-msix` on the
signed unified and llama.cpp packages. The check compares the generated DXIL bytes with the
packaged `xllama.exe` before artifact upload. The MSVC object cache uses
preprocessed inputs to account for generated-header changes.

The table below is generated from `shaders/targets.json`
(`scripts/compile-shaders.py --docs`); the check fails when they differ.

<!-- shader-targets:begin (scripts/compile-shaders.py --docs) -->

| Target              | Source                             | dxc                                      | Header                                          | Purpose                                                                     |
| ------------------- | ---------------------------------- | ---------------------------------------- | ----------------------------------------------- | --------------------------------------------------------------------------- |
| `gpubw_stream`      | `gpubw_stream.hlsl`                | `cs_6_0`                                 | `generated/gpubw_stream_dxil.h`                 | GPU STREAM read probe (~1 GiB VRAM)                                         |
| `gpugemv_naive`     | `gpugemv_q4k.hlsl`                 | `cs_6_0`                                 | `generated/gpugemv_q4k_dxil.h`                  | Naive Q4_K GEMV probe (H6.1)                                                |
| `gpugemv_wave32`    | `gpugemv_q4k_wave32.hlsl`          | `cs_6_0`                                 | `generated/gpugemv_q4k_wave32_dxil.h`           | Wave32 Q4_K GEMV probe (H6.2)                                               |
| `gpugemv_rows`      | `gpugemv_q4k_rows.hlsl`            | `cs_6_0`                                 | `generated/gpugemv_q4k_rows_dxil.h`             | Multi-row Q4_K GEMV probe (H6.3; also the gpustep kernel)                   |
| `gpugemv_dot4`      | `gpugemv_q4k_dot4.hlsl`            | `cs_6_4`                                 | `generated/gpugemv_q4k_dot4_dxil.h`             | Multi-row Q4_K × q8 GEMV probe (H6.3)                                       |
| `mmv_q4_0_t64`      | `ggml_d3d12_mmv_q4_0.hlsl`         | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_q4_0_t64_dxil.h`      | d3d12 backend MUL_MAT, Q4_0 × q8 integer dot, 64-thread groups              |
| `mmv_q4_0_t128`     | `ggml_d3d12_mmv_q4_0.hlsl`         | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_q4_0_t128_dxil.h`     | d3d12 backend MUL_MAT, Q4_0 × q8 integer dot, 128-thread groups             |
| `mmv_q4_k_t64`      | `ggml_d3d12_mmv_q4_k.hlsl`         | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_q4_k_t64_dxil.h`      | d3d12 backend MUL_MAT, Q4_K × q8 integer dot, 64-thread groups              |
| `mmv_q4_k_t128`     | `ggml_d3d12_mmv_q4_k.hlsl`         | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_q4_k_t128_dxil.h`     | d3d12 backend MUL_MAT, Q4_K × q8 integer dot, 128-thread groups             |
| `mmv_q6_k_t64`      | `ggml_d3d12_mmv_q6_k.hlsl`         | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_q6_k_t64_dxil.h`      | d3d12 backend MUL_MAT, Q6_K × q8 integer dot, 64-thread groups              |
| `mmv_q6_k_t128`     | `ggml_d3d12_mmv_q6_k.hlsl`         | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_q6_k_t128_dxil.h`     | d3d12 backend MUL_MAT, Q6_K × q8 integer dot, 128-thread groups             |
| `mmv_q5_k_t64`      | `ggml_d3d12_mmv_q5_k.hlsl`         | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_q5_k_t64_dxil.h`      | d3d12 backend MUL_MAT, Q5_K × q8 integer dot, 64-thread groups              |
| `mmv_q5_k_t128`     | `ggml_d3d12_mmv_q5_k.hlsl`         | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_q5_k_t128_dxil.h`     | d3d12 backend MUL_MAT, Q5_K × q8 integer dot, 128-thread groups             |
| `mmv_iq4_xs_t64`    | `ggml_d3d12_mmv_iq4_xs.hlsl`       | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_iq4_xs_t64_dxil.h`    | d3d12 backend MUL_MAT, IQ4_XS × q8 integer dot, 64-thread groups            |
| `mmv_iq4_xs_t128`   | `ggml_d3d12_mmv_iq4_xs.hlsl`       | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_iq4_xs_t128_dxil.h`   | d3d12 backend MUL_MAT, IQ4_XS × q8 integer dot, 128-thread groups           |
| `mmv_iq3_xxs_t64`   | `ggml_d3d12_mmv_iq3_xxs.hlsl`      | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_iq3_xxs_t64_dxil.h`   | d3d12 backend MUL_MAT, IQ3_XXS × q8 integer dot, 64-thread groups           |
| `mmv_iq3_xxs_t128`  | `ggml_d3d12_mmv_iq3_xxs.hlsl`      | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_iq3_xxs_t128_dxil.h`  | d3d12 backend MUL_MAT, IQ3_XXS × q8 integer dot, 128-thread groups          |
| `mmv_q8_0_t64`      | `ggml_d3d12_mmv_q8_0.hlsl`         | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_q8_0_t64_dxil.h`      | d3d12 backend MUL_MAT, Q8_0 × q8_0 integer dot, 64-thread groups            |
| `mmv_q8_0_t128`     | `ggml_d3d12_mmv_q8_0.hlsl`         | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_q8_0_t128_dxil.h`     | d3d12 backend MUL_MAT, Q8_0 × q8_0 integer dot, 128-thread groups           |
| `get_rows_q6_k`     | `ggml_d3d12_get_rows_q6_k.hlsl`    | `cs_6_4`                                 | `generated/ggml_d3d12_get_rows_q6_k_dxil.h`     | d3d12 backend GET_ROWS (tied Q6_K embedding)                                |
| `add_bias_f32`      | `ggml_d3d12_add_bias_f32.hlsl`     | `cs_6_4 -denorm preserve`                | `generated/ggml_d3d12_add_bias_f32_dxil.h`      | d3d12 backend bias ADD, fp32 bit-exact with the CPU                         |
| `rms_norm_mul_f32`  | `ggml_d3d12_rms_norm_mul_f32.hlsl` | `cs_6_4 -denorm preserve`                | `generated/ggml_d3d12_rms_norm_mul_f32_dxil.h`  | D3D12 RMS_NORM + MUL arithmetic qualification shader                        |
| `rms_norm_f32`      | `ggml_d3d12_rms_norm_mul_f32.hlsl` | `cs_6_4 -D NORM_ONLY=1 -denorm preserve` | `generated/ggml_d3d12_rms_norm_f32_dxil.h`      | D3D12 standalone F32 RMS_NORM                                               |
| `broadcast_mul_f32` | `ggml_d3d12_rms_norm_mul_f32.hlsl` | `cs_6_4 -D MUL_ONLY=1 -denorm preserve`  | `generated/ggml_d3d12_broadcast_mul_f32_dxil.h` | D3D12 standalone F32 broadcast MUL                                          |
| `swiglu_f32`        | `ggml_d3d12_swiglu_f32.hlsl`       | `cs_6_4 -denorm preserve`                | `generated/ggml_d3d12_swiglu_f32_dxil.h`        | D3D12 split F32 SWIGLU arithmetic qualification shader                      |
| `rope_f32`          | `ggml_d3d12_rope_f32.hlsl`         | `cs_6_4 -denorm preserve`                | `generated/ggml_d3d12_rope_f32_dxil.h`          | d3d12 backend ROPE (opt-in, CPU cos/sin table)                              |
| `flash_decode`      | `ggml_d3d12_flash_decode.hlsl`     | `cs_6_4`                                 | `generated/ggml_d3d12_flash_decode_dxil.h`      | Single-query F16 KV grouped Flash Attention operator candidate (#754)       |
| `quantize_q8_0`     | `ggml_d3d12_quantize_q8.hlsl`      | `cs_6_4 -denorm preserve`                | `generated/ggml_d3d12_quantize_q8_0_dxil.h`     | d3d12 backend GPU q8_0 activation quantize (opt-in, ADR 0017)               |
| `quantize_q8_k`     | `ggml_d3d12_quantize_q8.hlsl`      | `cs_6_4 -D Q8_K=1 -denorm preserve`      | `generated/ggml_d3d12_quantize_q8_k_dxil.h`     | d3d12 backend GPU q8_K activation quantize (opt-in, ADR 0017)               |
| `mmv_q4_0_c4_t64`   | `ggml_d3d12_mmv_q4_0_c4.hlsl`      | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_q4_0_c4_t64_dxil.h`   | d3d12 backend four-column prefill MUL_MAT (opt-in), Q4_0, 64-thread groups  |
| `mmv_q4_0_c4_t128`  | `ggml_d3d12_mmv_q4_0_c4.hlsl`      | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_q4_0_c4_t128_dxil.h`  | d3d12 backend four-column prefill MUL_MAT (opt-in), Q4_0, 128-thread groups |
| `mmv_q4_k_c4_t64`   | `ggml_d3d12_mmv_q4_k_c4.hlsl`      | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_q4_k_c4_t64_dxil.h`   | d3d12 backend four-column prefill MUL_MAT (opt-in), Q4_K, 64-thread groups  |
| `mmv_q4_k_c4_t128`  | `ggml_d3d12_mmv_q4_k_c4.hlsl`      | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_q4_k_c4_t128_dxil.h`  | d3d12 backend four-column prefill MUL_MAT (opt-in), Q4_K, 128-thread groups |
| `mmv_q6_k_c4_t64`   | `ggml_d3d12_mmv_q6_k_c4.hlsl`      | `cs_6_4 -D NUM_THREADS=64`               | `generated/ggml_d3d12_mmv_q6_k_c4_t64_dxil.h`   | d3d12 backend four-column prefill MUL_MAT (opt-in), Q6_K, 64-thread groups  |
| `mmv_q6_k_c4_t128`  | `ggml_d3d12_mmv_q6_k_c4.hlsl`      | `cs_6_4 -D NUM_THREADS=128`              | `generated/ggml_d3d12_mmv_q6_k_c4_t128_dxil.h`  | d3d12 backend four-column prefill MUL_MAT (opt-in), Q6_K, 128-thread groups |

<!-- shader-targets:end -->

## Invariants

These four rules are load-bearing for both front ends. The sections above
are the detail; this list is the contract:

- **One resident session** — `SessionHub` owns the loaded model for GUI and
  API. Two models do not fit the console budget.
- **One budget home** — `prompt_budget.h` decides in tokens (`fit_prompt`,
  `fit_tool_transcript`). A chars-per-token estimate may bound work; it must
  not decide what the user receives.
- **One sampler chain per backend** — CLI, bench, GUI, and API share
  `sampler_chain.h` or `ort_sampling.h`.
- **Single home** — a decision both surfaces make lives in one
  `include/xllama/` header.

Why those rules exist: [design-decisions.md](design-decisions.md).

## Platform constraints

UWP/AppContainer forbids mmap, dlopen, registry access, and arbitrary paths.
The console has unified memory, a per-process GPU budget, and a per-file cap;
measured limits live in [uwp-constraints.md](uwp-constraints.md) (§1, §7,
§8). Shipping builds carry patched ORT/GenAI DLLs until upstream includes the
AppContainer fixes ([upstream.md](upstream.md)). The app is Developer Mode
only; there is no retail path yet.

## Repository map

```
include/xllama/   # WinRT-free, host-testable headers
src/bridge/       # shared implementation (Linux + UWP)
uwp/              # C++/WinRT app, LAN API, headless flags
training/         # jobs, host PEFT, datasets
shaders/          # HLSL → AOT DXIL compute shaders
tests/            # doctest suite; counts live in this file
scripts/          # deploy, bench, validate, crossbuild
docs/             # ownership map → docs/README.md
```

Agent-oriented layout, including load-bearing headers:
[`AGENTS.md`](../AGENTS.md). Doc ownership: [docs/README.md](README.md).

## See also

- Performance numbers → [benchmarks.md](benchmarks.md)
- AppContainer constraints (§1–§13) → [uwp-constraints.md](uwp-constraints.md)
- Design decisions (why Xbox, dual backend, session owner) → [design-decisions.md](design-decisions.md)
- Model catalogue / selection → [model-selection.md](model-selection.md) + `uwp/models/manifest.json`
- Inventory / ship status → [model-matrix.md](model-matrix.md)
- App UI (incl. personalize) → [using-the-app.md](using-the-app.md)
- LAN protocol → [api-endpoint.md](api-endpoint.md)
- v1.0 narrative snapshot → [technical-report.md](technical-report.md)
- **Training SSOT** → [training-architecture.md](training-architecture.md)
- Training ops → [training/README.md](../training/README.md)
- FloppyLM (not an engine in this repo) → [floppylm.md](floppylm.md)
- Upstream PRs and closed issues → [upstream.md](upstream.md)
