# Host unit test map

[Architecture](../architecture.md#unit-test-map-host-suite) ·
[Run the suite](../../AGENTS.md#testing) ·
[Build registration](../../tests/CMakeLists.txt)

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
| `test_lantern_gate.cpp`            | [Lantern Gate courtyard](../../demo/lantern-gate/courtyard.h) input, collision, dialogue, cancellation, frame traces, quest progression and replay                    |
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
