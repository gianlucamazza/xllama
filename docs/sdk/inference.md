# Inference API

## `xllama::InferenceParams`

Configuration for a single inference call. Used by the CLI, benchmarks, and `run_inference()`.

| Field                 | Default    | Description                                                       |
| --------------------- | ---------- | ----------------------------------------------------------------- |
| `model_path`          | —          | Path to model (Linux: absolute; UWP: filename in LocalFolder)     |
| `prompt`              | —          | Input text                                                        |
| `n_predict`           | 128        | Max tokens to generate                                            |
| `n_ctx`               | 2048       | Context size                                                      |
| `max_length_override` | 0          | Override max_length (0=derive, -1=saturate to n_ctx, >0=explicit) |
| `n_threads`           | 0          | Thread count (0=auto)                                             |
| `run_index`           | 0          | Bench repetition index (0=not a bench)                            |
| `n_batch`             | 0          | llama.cpp logical prefill batch (0=default 2048)                  |
| `n_ubatch`            | 0          | llama.cpp physical prefill chunk (0=default 512)                  |
| `kv_q8`               | false      | Quantize KV cache to q8_0                                         |
| `temperature`         | 0.8        | Sampling temperature                                              |
| `top_p`               | 0.9        | Top-p sampling                                                    |
| `top_k`               | 40         | Top-k sampling                                                    |
| `repetition_penalty`  | 1.1        | Repetition penalty                                                |
| `seed`                | 0xFFFFFFFF | Random seed                                                       |
| `greedy`              | false      | Deterministic argmax decode                                       |
| `system_prompt`       | ""         | System message (empty = built-in default)                         |
| `dump_logits_path`    | ""         | Dump logit vector for parity harness                              |
| `stop_sequences`      | []         | Stop strings                                                      |
| `chat_template`       | false      | Wrap prompt with chat template                                    |
| `lora_path`           | ""         | GGUF LoRA adapter path                                            |
| `lora_scale`          | 1.0f       | LoRA scale                                                        |
| `prompt_lookup`       | false      | Draft-free prompt-lookup speculative decoding                     |
| `on_status`           | —          | Callback for status changes                                       |
| `on_token`            | —          | Callback per generated token                                      |
| `echo_stdout`         | false      | Stream to stdout (interactive CLI)                                |
| `abort_flag`          | —          | Atomic flag for early termination                                 |
| `abort_reason`        | Requested  | What setting `abort_flag` means; named in the log and `error_msg` |
| `decode_log_every_n`  | 64         | Log decode progress every N tokens (0 disables)                   |
| `decode_log_every_ms` | 15000      | Log decode progress every T ms (0 disables)                       |
| `stall_timeout_s`     | 180        | Abort if prefill/decode makes no progress for S seconds (0=off)   |

Probe flags (require `XLLAMA_BUILD_PROBES=ON`): `run_membw`, `run_diskbw`, `run_gpubw`, `run_gpugemv`, `run_gpustep`, `run_ramceil`; `gpustep_verdict_csv` evaluates a D1 CSV and exits.

## `xllama::InferenceResult`

Result of an inference call.

| Field              | Type                    | Description                                                                                                                                                      |
| ------------------ | ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `success`          | bool                    | Whether generation succeeded                                                                                                                                     |
| `n_ctx`            | int                     | Context the run used, as the backend reports it (GGUF: the request capped at the trained context, raised to llama.cpp's minimum when smaller); 0 if not reported |
| `memory_admission` | optional<MemoryVerdict> | What the session's memory admission says about this load. Reported, not enforced, by `run_inference`; unset when not computed                                    |
| `t_load_ms`        | double                  | Model-open call wall time (ms)                                                                                                                                   |
| `t_p_eval_ms`      | double                  | Prefill time (ms)                                                                                                                                                |
| `t_eval_ms`        | double                  | Decode time (ms)                                                                                                                                                 |
| `t_first_token_ms` | double                  | Time to first generated token (ms)                                                                                                                               |
| `n_p_eval`         | int                     | Prefill tokens                                                                                                                                                   |
| `n_prompt`         | int                     | Prompt length in tokens, reused or not                                                                                                                           |
| `n_eval`           | int                     | Decode tokens                                                                                                                                                    |
| `ended_with_stop`  | bool                    | Stopped on a stop sequence                                                                                                                                       |
| `max_length`       | int                     | Max length actually requested                                                                                                                                    |
| `peak_ws_mb`       | size_t                  | Peak working set (MiB)                                                                                                                                           |
| `gpu_mem_mb`       | size_t                  | Per-process GPU memory (CurrentUsage)                                                                                                                            |
| `gpu_budget_mb`    | size_t                  | OS-granted GPU budget                                                                                                                                            |
| `n_drafted`        | int                     | Speculative drafts (0 if prompt_lookup off)                                                                                                                      |
| `n_spec_accepted`  | int                     | Speculative accepted                                                                                                                                             |
| `output_text`      | std::string             | Generated text                                                                                                                                                   |
| `error_msg`        | std::string             | Error description on failure                                                                                                                                     |
| `stalled`          | bool                    | Stall watchdog ended the run                                                                                                                                     |
| `abort_reason`     | AbortReason             | Requested abort that ended the run, or None                                                                                                                      |

## `xllama::run_inference()`

Synchronous inference function.

```cpp
InferenceResult run_inference(const InferenceParams& params);
```

Path semantics:

- Linux: `model_path` is an absolute filesystem path.
- UWP: `model_path` is relative to `ApplicationData::LocalFolder\models\`.

## `xllama::write_bench_csv()`

Write a benchmark CSV row to the resolved local path.

```cpp
void write_bench_csv(const InferenceParams& params, const InferenceResult& res,
                     const char* host_label = nullptr);
```

## GGUF decode outcomes

At llama.cpp pin `8642541b` (v0.8.0; the contract is unchanged since `d8123504`), `llama_decode` returns 1 when there is no KV slot, 2 on backend abort, -1 on an invalid batch, and less than -1 on a fatal backend error. Abort and fatal errors can leave processed ubatches resident. Both `Session::generate` and `run_inference` report a nonzero return as `success == false`, preserve the raw value in `decode_rc`, and set `termination` and `error_msg`. A failed speculative verification is terminal. A resident session drops its sampler, KV cells, token bookkeeping and prefix snapshots and advances its KV epoch. Retry with the full prompt.

Return 2 is `GGML_STATUS_ABORTED`: llama.cpp's abort callback returned true inside a prefill batch. llama.cpp logs it as `failed to compute graph, compute status: 1` and `failed to decode, ret = 2`, the same words as a compute failure, so the xllama line that follows is what tells the two apart (`include/xllama/abort_reason.h`, decided in `finish_decode` for both entry points):

| Outcome                                           | `error_msg`, logged after `[xllama] session generate: ` (`[xllama] ` from `run_inference`)                 | `abort_reason`     |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------ |
| The LAN client left the stream                    | `aborted (client disconnected)`                                                                            | `ClientDisconnect` |
| Stop in the app                                   | `aborted (user stop)`                                                                                      | `UserStop`         |
| `abort_flag` set by a caller that names no reason | `aborted (stop requested)`                                                                                 | `Requested`        |
| The stall watchdog fired                          | `aborted (stall watchdog): inference stalled: phase=…`                                                     | `StallWatchdog`    |
| Return 2 with no abort requested                  | `backend aborted batch without an abort request (llama_decode rc=2: ggml status ABORTED)`                  | `None`             |
| Return -3                                         | `backend failure (llama_decode rc=-3: ggml status FAILED, or a tensor transfer failed)`                    | `None`             |
| Return -2                                         | `backend failure (llama_decode rc=-2: ggml status ALLOC_FAILED, or llama.cpp could not prepare the batch)` | `None`             |

The request is read from the watchdog and the caller's flag, never from the status alone, and a compute failure keeps its failure line while a Stop is pending. The caller that owns `abort_flag` says what setting it means in `abort_reason`. An abort seen between two prefill chunks has the same message with `decode_rc == 0`. A stop between two decode steps is not an error: the result is a success with the partial reply, `error_msg` is empty, and the log carries the `aborted (…)` line before the usual summary. The ONNX Runtime session logs the same lines for a stop between tokens and for a stall.

On generation, `n_eval` counts sampled output tokens, including an emitted piece whose subsequent KV write failed. History advances only after a successful write. A textual stop retains its final token in the KV for continuation and strips the marker from the returned text. EOG consumes no output token. The effective token limit, EOG, textual stop and a caller cancellation observed between steps are distinct outcomes. A caller receiving a cancelled generation can display the partial reply and must send the full prompt to resume. A stall fails the run. A partial result on error retains text already generated.
