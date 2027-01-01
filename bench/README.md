# bench/

Benchmark suite for xllama. Results are stored as CSV files in `results/`.
Series S and Series X are supported. The project measures on Series S. Repairs and Series X results contributed by Eidon Labs Inc (Joshua Henne and Aletheia); the [Series X campaign receipts](../docs/console-validation-runbook.md#independent-series-x-acceptance-374) are on file.

## Probe list

Headless tok/s is the model bench (`bench.flag` / `xllama-cli`). The platform
probes are:

| Probe                  | Flag / CLI                   | What it measures                                |
| ---------------------- | ---------------------------- | ----------------------------------------------- |
| tok/s                  | `bench.flag`                 | Model prefill and decode throughput             |
| membw                  | `membw.flag` / `--membw`     | CPU STREAM DRAM ceiling                         |
| diskbw                 | `diskbw.flag` / `--diskbw`   | NVMe sequential and random read                 |
| ramceil                | `ramceil.flag` / `--ramceil` | Heap commit ceiling                             |
| gpubw                  | `gpubw.flag` / `--gpubw`     | D3D12 STREAM over VRAM                          |
| gpugemv                | `gpugemv.flag` / `--gpugemv` | Q4_K GEMV density                               |
| gpustep                | `gpustep.flag` / `--gpustep` | GGUF GPU decode step probe                      |
| d3d12 backend selftest | `d3d12be.flag`               | MUL_MAT, GET_ROWS, ADD, ROPE vs the CPU backend |

Headers, kill gates and schemas: [architecture.md § Probe suite](../docs/architecture.md#probe-suite-bandwidth-heap-disk-gpu).

## Single source of truth

- `results/*.csv` and `results/*.jsonl` are the immutable measured evidence.
  A selector `source` may be a top-level file or a campaign path such as
  `2026-10-11-remeasure-1163/gemma3-270m-q4km-cpu-t6.csv`.
- `benchmark-summary.json` declares which atomic run represents each comparison
  row; it contains metadata and selectors, never copied metric values.
  Its `backend_key` is the chart series (`llama`, `d3d12`, `ort`, `dml`); the
  generator refuses a `d3d12` CSV row under another key. A throughput recorded
  as `0.00` is a phase the run did not time and is published as "—", not zero.
- Its `kv_reuse` and `diffusion` entries name the CSV rows behind the KV-cache
  reuse and diffusion tables; a KV row the policy does not name is refused.
- `docs/benchmarks.md` and `docs/benchmarks-charts.html` contain generated blocks.
  Refresh them with `python3 scripts/generate-benchmark-summary.py`.
- CI runs the same command with `--check`; a result or selection-policy change
  cannot merge while either published surface is stale.

Never combine the best prefill, decode, or RAM values from different CSV rows.
Add a row to `benchmark-summary.json` when a newly measured configuration should
appear in the consolidated comparison.

A row's `catalogue` names the `uwp/models/manifest.json` entry it measured; a
GGUF entry must hold the CSV quant, and a row without one is shown as not in the
catalogue. The `spotlight` cards name a catalogue entry and a quant; their
figures, run date and download size come from that row and the manifest. Every
date, backend name and count on `docs/benchmarks-charts.html` comes from these
generated data.

When a PR changes the decode loop, prefill or a sampler chain
(`src/bridge/decode_loop*.h`, `src/bridge/inference.cpp`,
`src/bridge/session.cpp`, `src/bridge/sampler_chain.h`,
`src/bridge/ort_sampling.h`), re-measure the headline models on the release
package before that release ships, and record the run under `bench/results/`.
A host run or an earlier package's numbers do not cover the change.
The procedure is [Release headline remeasure](#release-headline-remeasure).

The CSV validator rejects duplicate headers, short or long rows, non-finite
metrics (including NaN and infinity), negative metrics, and invalid integer
settings. Historical schemas, single-field comment lines and empty optional cells
remain supported. Passing
this structural check does not verify provenance or reproduce a measurement.

## Derived decode roofline

`scripts/generate-benchmark-summary.py` also writes the decode roofline block in
[benchmarks.md](../docs/benchmarks.md#gpu-decode-in-context--known-hardware).
Its fields are derived from the selected summary rows; none is a measurement.
The pure functions are in `scripts/bench_roofline.py` (tests:
`tests/test_bench_roofline.py`).

| Field                      | Definition                                                                                                                                                                                                                                                                               | Limit                                                                                                                                                                                                            |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SKU                        | `bench/hardware-peaks.json` SKU whose `host_tags` entry the CSV `host` column carries (exact or `<tag>-…`)                                                                                                                                                                               | A host or Linux row matches no SKU and is left out of the block. A row whose matches span two SKUs gets no number.                                                                                               |
| Path                       | CSV `backend`: `cpu` / `ort-genai-cpu` → CPU, `d3d12` / `ort-genai-dml` → GPU                                                                                                                                                                                                            | A policy `backend_key` of `dml` must match `ort-genai-dml`; rows written before 2026-07-19 mislabel DML runs and get no number.                                                                                  |
| Weight bytes/token         | `model_bytes` from the row's schema-1 sidecar (`"sidecar"`, under `bench/results/`) when its `model` and `quant` equal the CSV rows', its `hardware` is the row's SKU and its `model_sha256` equals the binding's; otherwise the catalogue GGUF pin named by the row's `weights` binding | The file size. Counts every stored weight once per token: excludes KV cache and activations, overstates untied `GET_ROWS` embeddings. A mismatched sidecar, or no sidecar and no valid binding, gives no number. |
| Weight bytes source        | `sidecar`, or `catalogue:<id> <sha256 prefix>`                                                                                                                                                                                                                                           | A catalogue size is exact: the app accepts a pinned file only when its size equals `approx_bytes`.                                                                                                               |
| Weight GB/s                | weight bytes/token × decode tok/s, GB = 1e9 bytes                                                                                                                                                                                                                                        | Weight traffic only, not achieved bandwidth. Uses the row's median decode.                                                                                                                                       |
| % of measured read ceiling | achieved GB/s ÷ the SKU's `cpu_read_measured` or `gpu_read_measured`                                                                                                                                                                                                                     | A `null` (`NOT_MEASURED`) peak gives no number. Both Series X read ceilings are `null`.                                                                                                                          |
| % of DRAM nominal          | achieved GB/s ÷ the SKU's `dram_nominal`                                                                                                                                                                                                                                                 | Same as above.                                                                                                                                                                                                   |
| Not derived because        | The first reason a cell above is "—"                                                                                                                                                                                                                                                     | A declared sidecar that fails `validate_sidecar` stops the generator instead.                                                                                                                                    |

A `weights` binding, `{"catalogue": "<id>", "sha256": "<pin>", "pinned": "<UTC>"}`,
states that the run used that catalogue file. `pinned` is the committer time, in
UTC, of the first commit that put that sha256 into `uwp/models/manifest.json`
(`git log --reverse --format=%cI -S <sha256> -- uwp/models/manifest.json`);
`check-coherence.py` compares it with git history, and warns instead on a
shallow checkout. The generator refuses the binding, with the reason in the
table, when the id is not the CSV row's `model`, the earliest matched CSV `date`
precedes `pinned` (or is not an ISO-8601 UTC time), the entry has no single
`.gguf` file, the file name does not end in `-<CSV quant>`, or the pin's sha256
has changed since. A sidecar takes precedence over a binding when its `model`,
`quant`, `hardware` SKU and (with a binding) `model_sha256` match; otherwise the
row gets no number and does not fall back to the binding.

A policy row may set `roofline_exclude` to a reason when its file size is not a
meaningful bound (a MoE row reads only the routed experts). Prefill effective
TOPS is not derived: the inputs record no operation count per token. The peaks
themselves are documented in
[uwp-constraints.md §14d](../docs/uwp-constraints.md#14d--hardware-peaks-roofline-denominators).

## Methodology

- **Prompts**: fixed prompts in `bench/prompts/` (same across all runs for comparability).
- **Runs**: warmup run 1 (cold start) is discarded; runs 2..N are each recorded **individually** with a `run_index` column, not pre-averaged in the driver (W1.1). `bench-xbox-ort.sh --runs` defaults to 4 → 3 recorded measurement runs. `scripts/generate-benchmark-summary.py` derives the median and the decode min–max spread from the recorded runs; the previous behaviour appended a single median row, which destroyed the spread needed to tell a real change from run-to-run noise. A selector that resolves to only one row (every row written before this change) is reported as-is and marked _single run_ in the generated table.
- **Metrics**:
  - `prompt_tok_s`: tokens/second during prompt processing
  - `decode_tok_s`: tokens/second during generation (excluding prompt)
  - `peak_ws_mb`: peak working set / RSS in MiB
  - `load_ms`: elapsed model-open call in milliseconds. GGUF times `llama_model_load_from_file`; context creation, LoRA attachment, tokenization and prefill follow it. With mmap, later page faults are charged to the phase that touches those pages. GGUF packages built before this change, including the v1.11.0.0 release package 1.11.0.2203 and later `main` CI packages, used `llama_perf_context().t_load_ms`, which extends into the first evaluated batch. Compare those historical load figures only with the same implementation and prompt/batch settings. ORT times model creation separately. Since #708, GGUF `load_ms` is the model-open time only: do not compare it with a row from an earlier package, including the 2026-11-27 v1.11.0 remeasure.
  - `gpu_mem_mb` / `gpu_budget_mb`: per-process GPU memory CurrentUsage/Budget after model load (`QueryVideoMemoryInfo`, LOCAL segment); 0 on CPU-only runs and Linux builds
  - `n_prompt_tok`: prefill token count actually measured. Without it a row cannot be compared with one taken at another prompt length — the reason the pre-2026-07 DirectML rows are not re-readable.
  - ⚠️ **GGUF pre/post-repack boundary (2026-07-25)**: every llama.cpp row written before build 675 predates `GGML_USE_CPU_REPACK` (PR #155 — it was dead code on Series S), so its `prompt_tok_s` is **not comparable** with post-675 rows: the identical model+prompt measures 241.9 pre vs 393.2 post (`phase13-repack-{before,after}.csv`). Decode columns are unaffected.
  - ⚠️ **GGUF prefill-thread boundary (2026-07-26)**: every llama.cpp row written before build 711 predates the `n_threads_batch` fix (#168, PR #177), so its `prompt_tok_s` was measured on llama.cpp's default **4 prefill threads** regardless of the row's `n_threads` column (which describes decode): 390.7 pre vs 438.1 post at P=298 (`phase13b-threadsbatch-{before,after}.csv`). Decode columns are unaffected.
  - ⚠️ **GGUF bench protocol boundary (#862)**: a `bench.flag` text run renders its prompt with the model's chat template. Under **protocol 1** the llama.cpp path then tokenised that text without special-token parsing, so a marker such as `<|im_start|>` reached the model as several ordinary tokens. Under **protocol 2** the markers are the model's special ids, as in the chat UI and the LAN API. `n_prompt_tok` differs for the same prompt, and with it `prompt_tok_s`, `prefill_ms`, `ttft_ms`, and what the model generates before it stops. A protocol 1 row and a protocol 2 row are **not comparable**, decode columns included, until a paired run of the same package says by how much; none is recorded yet. Which protocol a row belongs to is in its `host` column, see [Bench protocol](#bench-protocol).
  - `n_gen_tok`: tokens actually generated. **Not** the requested `n_predict`: generation is capped by the context window (`prompt + new <= n_ctx`) and can stop early on EOG. A 1574-token prompt at `n_ctx` 2048 caps new tokens at 474 and generated 277.
  - ⚠️ **GGUF one-shot load rules (#1071)**: from the build that carries this change, a llama.cpp `bench.flag` or CLI run caps `n_ctx` at the model's trained context, bounds `n_predict` by the room left in the context (before, a request larger than the room ran into the end of the context and the row failed), and logs the session's memory admission verdict (`admission (reported, not enforced): …`). The verdict never refuses the run and adds no CSV column. No row recorded before the change asked for a context above the trained one or measured more than the admission ceiling, so none changes meaning; a row measured with a context request above the trained context after the change records the capped `n_ctx`.
  - `run_index`: which recorded repetition of a configuration this row is (W1.1). Written by the device from `bench_run_index.txt`. `0` = a single-run / legacy measurement; a non-zero value marks one of several repeats the summary aggregates into a median + spread.
- **CSV schema**: `model,quant,backend,n_ctx,n_threads,prompt_tok_s,decode_tok_s,peak_ws_mb,load_ms,gpu_mem_mb,gpu_budget_mb,n_prompt_tok,n_gen_tok,max_length,host,date,run_index,prefill_ms,ttft_ms,itl_p50_ms,itl_p95_ms,itl_p99_ms,d3d12_prefill_dispatches,d3d12_prefill_submissions,d3d12_decode_dispatches,d3d12_decode_submissions`

  `backend` is `cpu` or `d3d12` for llama.cpp rows (`d3d12` = GGUF layers on
  the d3d12 backend, host tag `-gN`) and `ort-genai-cpu` /
  `ort-genai-dml` for ORT rows. `-noeog` in `host` means the run decoded
  exactly `n_predict` tokens (`--ignore-eog`). `-fa0` / `-fa1` mean flash
  attention was forced off or on (`--flash-attn`, #582). A row without either
  tag ran llama.cpp's auto, which this pin resolves to on for the CPU backend.

  <a id="bench-protocol"></a>**Bench protocol.** `-proto2` in `host` marks a
  protocol 2 row: a llama.cpp row whose templated prompt was tokenised with its
  markers as special tokens (#862). The device writes the tag
  (`write_bench_csv`, from the request it ran), not the driver. A row without
  it is protocol 1; that is every llama.cpp text row recorded before the
  package that carries #862, and no recorded row is edited. The tag is not
  written on ORT rows, whose tokeniser has no such switch and treats a bench
  prompt as it treats a chat prompt, on multi-turn TTFT rows, which run through
  the chat session and always parsed the markers, or on the logit parity probe,
  whose prompt is raw by contract. Those rows did not change.
  `scripts/generate-benchmark-summary.py` reads the tag: a selector whose rows
  span both protocols is an error (narrow it with `host`), and a protocol 2
  row's Backend cell in `docs/benchmarks.md` ends with `· protocol 2`. Rows of
  both protocols can stand in the generated table; compare within one.

  `prefill_ms` is prompt-processing duration. `ttft_ms` is measured from
  prefill start until the first generated token is ready; zero means that no
  token was produced. The fields are appended after `run_index` to preserve
  positional compatibility with older bench scripts. They do not establish
  thermal equilibrium by themselves.

  `itl_p50_ms`, `itl_p95_ms` and `itl_p99_ms` are inter-token latency
  percentiles: the gaps between consecutive generated tokens, with the first
  token left out because its latency is `ttft_ms`. The decode loop stamps
  each token when it counts it in `n_gen_tok`, so `n_gen_tok - 1` gaps feed a
  GGUF row and `n_gen_tok` gaps an ORT row (ORT `n_gen_tok` already excludes
  the first token). One gap is one decode step: forward pass, sampling and
  per-token host work. It is not the gap between streamed text pieces, which
  can be empty or held back until a UTF-8 sequence completes. The percentile
  is nearest-rank: with N gaps sorted ascending, p is the gap at 1-based rank
  `ceil(p * N / 100)`, always an observed value. With prompt lookup on, tokens
  committed from one verify batch have near-zero gaps. The cells are empty,
  not zero, when fewer than two tokens were generated, and on a harness
  failed-run row. A row from a package older than these columns has 19 fields;
  `bench-xbox-ort.sh` refuses it and, because its header now has the ITL
  columns, appends only to a results file with the same header (`--out`).
  `scripts/validate-benchmark.py` accepts both schemas.

  `d3d12_prefill_dispatches`, `d3d12_prefill_submissions`,
  `d3d12_decode_dispatches` and `d3d12_decode_submissions` are the D3D12
  backend counters for each phase of a GGUF run with layers on the GPU
  (#833). A dispatch is a MUL_MAT or GET_ROWS on the GPU; a submission is
  one `ExecuteCommandLists` plus its fence wait. They are read by
  `ggml_d3d12_take_stats` at the same phase boundaries that log the
  `[xllama] d3d12-phase` lines, so a row's counts equal its run's
  `calls=… submissions=… dispatches=…` log values. The counters need no
  timestamp queries, so the uninstrumented build fills them. The cells are
  empty, not zero, when D3D12 did not run: a CPU or ORT row, a phase the run
  never reached, a harness failed-run row. Zero means the backend was active
  and that phase sent it no work. A row from a package older than these
  columns has 22 fields, and `bench-xbox-ort.sh` refuses it as above.
  `scripts/validate-benchmark.py` accepts this schema (v4) and the three
  older ones. CI guards the four cells with `tests/windows/d3d12-model/bench-row.cpp`
  in the `model-capture` job of `d3d12-warp.yml`: on WARP it runs `run_inference` and
  `write_bench_csv` and fails unless each cell is positive and equal to the
  run's totals, and on Linux it fails unless a CPU row leaves them empty.

  A hung or timed-out run is recorded explicitly. `bench-xbox-ort.sh` no longer
  skips a timeout and exits 0 with fewer rows than requested (the 2026-10-11
  LFM2-2.6B run 4 failure: 2 of 3 measurement rows, `rc=0`). The harness writes
  a row whose `host` carries `-timeout`, `-stall`, or `-hung`, then exits
  non-zero. `scripts/generate-benchmark-summary.py` ignores those hosts so a
  hang cannot enter a median. The in-app watchdog (default 180 s of no prefill
  or decode progress; 0 disables) logs the phase and position and writes
  `inference-stall.txt` so the last log line identifies where the run stuck.
  Cadence and timeout are portable: CLI flags, env vars
  (`XLLAMA_DECODE_PROGRESS_EVERY`, `XLLAMA_DECODE_PROGRESS_MS`,
  `XLLAMA_INFER_STALL_TIMEOUT_S`, `XLLAMA_BENCH_TIMEOUT_S`), and optional
  `bench_stall_timeout.txt` / `bench_decode_progress_every.txt` /
  `bench_decode_progress_ms.txt`. See `include/xllama/inference_progress.h`.

  A headline throughput claim also requires the exact model file size and
  quantization, fixed context/prompt/sampling settings, one discarded warm-up,
  and at least three recorded runs after a stable thermal state. Report the
  median and min–max spread, never the best row. Measure power externally at
  the console/UPS outlet and record idle, prefill, sustained decode watts,
  wattmeter model/firmware, sampling interval, ambient temperature, and the
  thermal-equilibrium rule in a sidecar report.
  Generate and validate the sidecar with `scripts/write-benchmark-sidecar.py`;
  validate raw CSVs with `scripts/validate-benchmark.py`.
  The schema-1 sidecar writer and validator share one validation policy:
  model, quantization, build, hardware, thermal rule and wattmeter identifiers
  must be non-empty; both hashes must be lowercase SHA-256; byte size,
  context and power sampling interval must be positive integers. Run counts
  must be integers meeting the warm-up/repetition minimum above. Sampling
  must be a JSON object without non-finite values; ambient temperature and
  power readings must be finite numbers, and power readings non-negative.
  Booleans do not qualify as numeric measurements or counts. Validation
  checks metadata, not whether a run actually happened or reached thermal
  equilibrium; retain the underlying raw evidence for review.
  Both tools preserve
  v1 historical files and identify v2 explicitly.
  Rows written before 2026-07-21 have 13 columns and no prompt/generated counts; rows in `phase12-dml-crossover.csv` carry `n_prompt_tok` but leave `n_gen_tok` empty (the console build that produced them predates that column). Rows written before the W1.1 change have no `run_index` and are read as single measurements. The new fields are appended after `run_index` so no earlier positional column shifts: `bench-xbox-ort.sh` parses `backend` ($3), `decode_tok_s` ($7) and `max_length` ($14) positionally. The script refuses to append to a file whose header does not match, and rejects rows whose field count disagrees with the schema.

  `max_length` (added 2026-07-21) is `min(n_ctx, n_prompt_tok + n_predict)`, the value actually requested of the engine. On DirectML it is the variable that governs prefill throughput — see #130 and `docs/uwp-constraints.md` §5c — so a row without it cannot be interpreted, and `n_ctx` does not substitute for it.

**Backend field values**:

- `ort-genai-cpu`: UWP build (`XLLAMA_USE_ORT` defined). Compile-time label; the runtime execution provider on Xbox Series S is CPU EP (see `docs/uwp-constraints.md §5`).
- `ort-genai-dml`: UWP run whose model directory is a DML asset, or which reported non-zero `gpu_mem_mb` (`src/bridge/bench.cpp`). Rows written before 2026-07-19 mislabel DML runs as `ort-genai-cpu` (older binary).
- `cpu`: Linux build (llama.cpp path).

## App settings (console validation)

Modern Xbox settings for routing + TAESD: [`configs/settings-modern.json`](configs/settings-modern.json).
Upload via Device Portal or see [`docs/recommended-config.md`](../docs/recommended-config.md).

## Running benchmarks

### Xbox AI Benchmark (XAB)

Use the XAB wrapper to run the standard Series S Developer Mode profile across one or
more provisioned models. It composes the existing console harness and keeps
one raw CSV per model; it does not publish a headline without a valid sidecar.

```bash
source ~/.config/xllama/xbox-env
./scripts/run-xab.sh --models lfm25-230m,lfm25-350m --include text,kv,h9 --out bench/results/xab-2026-08-26
```

Use `--dry-run` to inspect the exact commands without contacting the console.
The output manifest records the profile, prompt and requested repetitions.

XAB is not the release headline protocol. Its text runs end at EOG, use the
engine default context on the CPU backend and have no idle gate. Do not point
a headline row in `benchmark-summary.json` at an XAB CSV.

### Release headline remeasure

The headline rows are the `benchmark-summary.json` rows that carry a
`protocol` block (`model`, `ctx`, `n_predict`, `gpu_layers`). Shared settings
live in the top-level `headline_protocol`: hardware, threads, runs,
`max_length`, `ignore_eog`, the settle time and the idle gate. Change the
protocol there and nowhere else. `tests/test_bench_headline_remeasure.py`
pins the resulting invocations.

**When:** before a release ships, if a PR merged since the last remeasure
changed the decode loop, prefill or a sampler chain (the rule in
[Single source of truth](#single-source-of-truth)). Run it on the installed
release package, not a later `main` CI build.

```bash
source ~/.config/xllama/xbox-env
export XLLAMA_EXPECTED_PFN="$(./scripts/deploy.sh pfn)"   # confirm it is the release package
./scripts/bench-headline-remeasure.sh --hardware xbox-series-s --dry-run bench/results/<date>-v<version>-remeasure
./scripts/bench-headline-remeasure.sh --hardware xbox-series-s bench/results/<date>-v<version>-remeasure
```

For each row the driver stops the app, waits, and polls Device Portal
`systemperf` until the idle gate passes. It then runs `bench-xbox-ort.sh` with
the planned arguments, and `bench-xbox-ort.sh` checks `XLLAMA_EXPECTED_PFN`
before and after. The driver refuses an existing output directory and exits
non-zero when any row fails. Output:

- `<row>.csv`: named after the selector's source file, so publishing changes only the directory
- `logs/<row>.log`, `logs/<row>-idle-gate.txt` (every sample and the verdict)
- `logs/protocol.txt`: package, declared hardware, repo HEAD and the invocations

To publish, write `<out-dir>/README.md` (package, SHA-256, CI run, table
against the previous rows; see
[`2026-11-27-v1110-remeasure`](results/2026-11-27-v1110-remeasure/README.md)).
Point each headline row's `source` at the new directory and update its `note`.
Then run `python3 scripts/generate-benchmark-summary.py`, prettier on
`docs/benchmarks.md`, and `generate-benchmark-summary.py --check`.

### Hardware identity for new text campaigns

The text harness requires `--hardware xbox-series-s` or
`--hardware xbox-series-x` (or `XLLAMA_BENCH_HARDWARE`). This is an explicit
operator declaration, not hardware detection. New text rows carry
`xbox-series-s-declared` or `xbox-series-x-declared`, followed by the existing
configuration tags. The package reads `bench_hardware.txt`; absent or invalid
values produce `xbox-unknown`. The harness rejects a missing/mismatched echo,
including old packages that still hardcode Series S. It removes the declaration
on normal exit. This knob is disposable invocation state: every invocation
replaces any preexisting value and deletes the file on exit. After a killed
harness, remove the knob before a manual run.

XAB's default `series-s-devmode` profile declares Series S. For a Series X
text-only campaign:

```bash
./scripts/run-xab.sh --profile series-x-devmode --include text --models lfm25-350m --out bench/results/series-x-campaign
```

The manifest records `hardware_identity_source: operator-declared` and
`hardware_observed: false`. Retain a separate Device Portal/OS receipt of the
actual device model and exact installed package before interpreting any result
as Series X evidence. This change does not establish hardware validation.
Other XAB workloads are blocked under the Series X profile until their identity
paths are qualified. The direct KV driver also uses explicit hardware labels,
but does not implement the text harness's echo validation or manifest contract.
The direct D3D12 selftest accepts the same optional hardware declaration and
checks its echo in every CSV row. Its one-shot `d3d12be.flag` contains the
declaration. The package consumes it before running the probe. An empty or
invalid declaration yields `xbox-unknown`. The autopilot `gpu_selftest` action,
which runs the same selftest inside the UI process, takes the declaration as an
optional `hardware` field; there an invalid value fails the script instead.
The [console runbook](../docs/console-validation-runbook.md#release-acceptance)
describes the selftest receipt and separate physical SKU evidence.

The six headless probes `membw`, `diskbw`, `gpubw`, `gpugemv`, `gpustep` and
`ramceil` take the same declaration (#1022). Their drivers
(`scripts/bench-{diskbw,gpubw,gpugemv,gpustep,ramceil}.sh`) require
`--hardware xbox-series-s|xbox-series-x` or `XLLAMA_BENCH_HARDWARE` and refuse
to run without a valid one; `membw` has no driver, so its flag is written by
hand ([console runbook](../docs/console-validation-runbook.md#probes-and-the-cells-they-fill)).
The flag holds the declaration, and each row's `host` is
`<sku>-declared`, or `xbox-unknown` for an empty or invalid flag; `membw`'s
single-thread row adds `-t1`. Rows recorded before this change carry the
literal `xbox-series-s` (`xbox-series-s-t1`). They were Series S runs, stay
valid as recorded and are not rewritten. The host verdicts
(`xllama-cli --gpubw-verdict` and the others) do not read the `host` column.
The Linux CLI probes (`--membw` and the others) label their rows `host`.

Direct text-harness callers must now pass the hardware declaration. The
Series S prompt sweep, speculative-decoding campaign and fp16 external-data
spike wrappers declare Series S by default and allow
`XLLAMA_BENCH_HARDWARE` to override that declaration. This does not validate
the wrappers on Series X. Historical CSVs and published selectors stay frozen;
new declared labels require deliberate claim selection after review.

### Xbox Series S (automated)

```bash
source ~/.config/xllama/xbox-env
./scripts/bench-xbox-ort.sh smollm2-360m-cpu-int4 --hardware xbox-series-s --runs 3 --out bench/results/phase1-cpu.csv
```

`--threads N` swaps in `bench/configs/genai_config-threads-N.json`; `--gpu-sample`
records GPU engine/memory telemetry on DML rows. `--ctx N` and `--n-predict N`
override the engine defaults (2048 / 512) via `bench_ctx.txt` / `bench_npredict.txt`;
0 keeps the default. `--prompt FILE` and `--out FILE` select the prompt and the
results CSV. `--timeout S` (or `XLLAMA_BENCH_TIMEOUT_S`, default 300) is the
harness wait for `bench-result.csv.done`. `--stall-timeout S`,
`--decode-progress-every N`, and `--decode-progress-ms MS` upload the in-app
watchdog / progress knobs.

### Xbox Series S — prompt-length sweep

`scripts/bench-prompt-sweep.sh` drives `bench-xbox-ort.sh` across a set of
synthetic prompt lengths and both backends, one CSV row per point:

```bash
source ~/.config/xllama/xbox-env
./scripts/bench-prompt-sweep.sh --tokens "150 300 550 800 1100 1600" --runs 4 \
  --out bench/results/phase12-dml-crossover.csv
```

This produced the sweep behind the 1550-token routing threshold and the
pathological DirectML band documented in `docs/uwp-constraints.md` §5b.

### Xbox — multi-turn TTFT (KV-cache reuse, Stage 2b)

Measures the KV-reuse win: turn-2 prefill **with reuse** (append only the new
turn) vs the **cold** baseline (full re-prefill of the 2-turn context), on one
persistent session. Triggered when `bench_turns.txt` is present in LocalState
(its content = the turn-2 user prompt; `prompt.txt` = turn 1). Upload both plus
`model.txt` and `bench.flag`, then fetch `bench-kv-result.csv`:

`scripts/bench-xbox-kv.sh` drives this end-to-end (upload, restart, poll, fetch);
the manual `curl` recipe it replaced is no longer needed:

```bash
source ~/.config/xllama/xbox-env
./scripts/bench-xbox-kv.sh smollm2-360m-cpu-int4 \
  --hardware xbox-series-s --prompt bench/prompts/standard-512.txt \
  --runs 2 --out bench/results/my-kv.csv
```

The driver requires `--hardware xbox-series-s|xbox-series-x` (or
`XLLAMA_BENCH_HARDWARE`). It uploads `bench_hardware.txt` and
`bench_gpu_layers.txt`; `--gpu-layers N` requests GGUF offload (default `0`,
CPU). The KV session receives that layer count, and its CSV host uses the shared
`-declared` hardware label plus `-gN` for a positive GPU request. This is an
operator declaration and requested configuration, not detected hardware or
proof of GPU execution. Missing/invalid manual hardware declarations produce
`xbox-unknown`. Both invocation-owned knobs are removed on normal exit; after
a killed harness, remove them before a manual run. Use `--dry-run` to inspect
these settings without console credentials or network requests.

This extends the previously Series S-only KV driver. XAB's Series X profile
remains text-only pending separate KV qualification. Historical CSVs are unchanged.

Note `bench-xbox-ort.sh` deletes `bench_turns.txt` before every run, so a stale
one cannot hijack a single-turn bench into this mode.

Schema: `model,prefill1_ms,n_p1,prefill2_reuse_ms,n_p2_reuse,prefill2_cold_ms,n_p2_cold,speedup,decode_tok_s,n_ctx,host,date`.
`speedup = prefill2_cold_ms / prefill2_reuse_ms` is the headline number.

### Xbox Series S — deterministic capability suite (H9)

`scripts/eval-xbox-models.sh` sends the fixed tasks in
`bench/eval/phase7-h9.json` through the app's OpenAI-compatible LAN endpoint.
It pins temperature 0 / seed 42 and records output, usage, latency and the
machine-checkable verdict for every task:

```bash
source ~/.config/xllama/xbox-env
./scripts/validate-api.sh spike   # H9 needs the LAN API; bench mode never binds it
./scripts/eval-xbox-models.sh \
  --models lfm25-350m,lfm25-1.2b-instruct,granite42-3b \
  --out bench/results/<date>-h9.jsonl
```

The script truncates `--out` before writing, so always write a new dated file.
The published H9 column reads only the canonical file named by `quality.source`
in `bench/benchmark-summary.json` (since 2026-09-30:
`results/2026-09-30-h9-rescore.jsonl`), and `scripts/check-coherence.py` pins
its scores. `results/phase7-h9.jsonl` is raw history.

The suite covers Italian, arithmetic, JSON extraction, grounded QA, constrained
summarisation, translation, multi-turn memory and abstention. It is a compact
promotion gate, not a general-purpose model benchmark; preserve the task corpus
unchanged when comparing new candidates to the committed Phase 7 baseline.

**Scorer limits.** Scoring is regex over the response text, so a semantically
wrong answer that contains the required tokens can pass. Review found one case
(`lfm25-230m`: "4 core CPU, **ciascuno** occupa 730 MB"). #243 closed it on
2026-09-30 with forbidden patterns for distributive readings in `grounded_qa`,
followed by a full re-run (`results/2026-09-30-h9-rescore.jsonl`). Any further
tightening changes the task definition in `eval/phase7-h9.json` and lands with a
full re-measurement. Recorded JSONL rows are never edited.

### Linux host — standard benchmarks (informational, #597)

`scripts/eval-host-standard.py` scores a GGUF on HellaSwag, WinoGrande,
ARC-Challenge, ARC-Easy and MMLU with llama.cpp's `llama-perplexity`
(loglikelihood of each choice, no generation). It measures the weights and the
quant, so the same GGUF is comparable across catalogue models; it says nothing
about Series S speed, and the LAN API cannot run it (`logprobs` is null).
H9 stays the promotion gate.

```bash
./scripts/apply-llama-patches.sh   # configure refuses an unpatched pin
cmake --preset linux-release && cmake --build build/linux-release -j"$(nproc)"
./scripts/eval-host-standard.py --fetch          # into ~/.cache/xllama/eval-datasets
./scripts/eval-host-standard.py --model ~/models/<model>.gguf \
  --hardware <host-label> --out bench/results/<date>-std-host.jsonl
```

Datasets, revisions, SHA256 and licences are pinned in
`eval/standard-datasets.json`; a file that does not match is refused, and no
dataset is committed. Task counts, `n_ctx` and `n_parallel` are pinned there too (HellaSwag
400 tasks, the others complete), and `llama-perplexity` selects subsets with a
fixed seed, so a re-run scores the same items. Each JSONL row records the model
and dataset SHA256, accuracy and its binomial stderr in percent, chance level,
`n_ctx`, threads, the declared `--hardware`, and the evaluator: the
selected `llama-perplexity` build line and SHA256, plus the repo's llama.cpp
gitlink. `--out`
appends, so one dated file can hold several models. HellaSwag with 400 tasks
has a stderr of about 2.5 points: a gap smaller than about twice that is noise.

`--spec` takes another spec in the same format. A dataset there may carry
`"lines": N`: the file is then the first N lines of what its `url` serves,
and `sha256` pins that prefix (`--fetch` cuts before it checks). Every mode of
`llama-perplexity` scores a choice by its mean log-probability per token.
`scripts/hellaswag_token_mean.py` applies the same HellaSwag rule with
transformers to the items of an lm-evaluation-harness `--log_samples` run, or
to a file in llama-perplexity's own layout (`--klosax`). The
[HellaSwag anchor](results/2026-11-27-hellaswag-anchor/README.md) uses both to
check `llama-perplexity` against an independent implementation (#608).

### Host and Series S — standard generative subsets (informational, #597)

`scripts/eval-standard-generative.py` sends 100 IFEval prompts and 100 GSM8K
problems to any OpenAI-compatible `/v1/chat/completions` endpoint, either host
`llama-server` or the console LAN API. It runs at temperature 0 and seed 42,
and scores every reply in code. The subsets are frozen as key lists in
`eval/standard-generative.json`. The datasets are pinned and cached the same
way as in the loglikelihood lane.

```bash
./scripts/eval-standard-generative.py --fetch
# host reference
llama-server -m <model>.gguf --port 8080 --jinja &
./scripts/eval-standard-generative.py --base-url http://127.0.0.1:8080 --model <id> \
  --hardware <host-label> --endpoint-label "llama-server <pin>" \
  --out bench/results/<date>-std-gen.jsonl
# Series S (LAN API on, console free)
source ~/.config/xllama/xbox-env
./scripts/eval-standard-generative.py --base-url "http://${XBOX_IP}:11434" --model <catalogue-id> \
  --hardware xbox-series-s --endpoint-label "xllama <version>" \
  --out bench/results/<date>-std-gen.jsonl
```

Each item row keeps the reply, `finish_reason`, usage and latency. Each task
then gets one summary row with accuracy, binomial stderr, errors and `length`
stops; IFEval also reports instruction-level accuracy.

- **IFEval** reports strict prompt-level accuracy: every instruction in a prompt
  must hold. The checks are a stdlib port of
  `google-research/instruction_following_eval` (Apache-2.0), with two
  differences from upstream:
  - Sentences are counted by splitting on terminal punctuation, not with nltk
    punkt.
  - The case checks do not also detect English.

  The 31 prompts that need `langdetect` (`language:response_language`) are left
  out of the subset. Scores compare across runs of this script, not with
  published IFEval numbers.

- **GSM8K** asks for a final `Answer: <number>` line and compares that number
  with the reference after `####`. If the reply has no such line, the last
  number in it is used.

For the same model and subset, host and console should agree within the stderr
(about 5 points at 100 items). A larger gap is a shipped-path finding: chat
template, stop sequences, `max_tokens` or thinking split. A run with `--limit`
writes summary rows marked `"partial": true`; it is a smoke test, not a result.

#### Publishing standard results

A campaign directory under `results/` holds the JSONL files of both lanes.
`benchmark-summary.json` names them under `standard`, with each model's label,
GGUF filename and SHA256, and `generate-benchmark-summary.py` renders the
informational section of `docs/benchmarks.md` from them. The generator fails on
a missing or duplicate task, a GGUF hash that differs from the policy, and a
`--limit` (partial) or short generative run. `quality.source` stays the H9
file; `check-coherence.py` pins that.

### Linux host — embedding retrieval (informational, #522)

`scripts/eval-embedding-retrieval.py` scores GGUF embedding models on the
retrieval tasks pinned in `eval/embedding-retrieval.json`: BEIR SciFact (300
test queries over a seeded 600-document corpus) and Belebele Italian (900
questions over 488 passages). It reports nDCG@10 and recall@10. It starts the
llama-server binary you name, with the spec's arguments (no mmap, one slot, a
512-token batch), and sends one input per request. Inputs are cut to 512 tokens
the way the app cuts them. Queries and documents get the prefixes each model card
documents. The GGUF must match the spec's SHA256.

```bash
./scripts/eval-embedding-retrieval.py --fetch     # into ~/.cache/xllama/eval-datasets
python3 -m venv /tmp/ev && /tmp/ev/bin/pip install numpy   # scoring needs numpy
/tmp/ev/bin/python scripts/eval-embedding-retrieval.py --model embed-nomic-v2-moe \
  --gguf <file.gguf> --llama-server <llama-server at the repo pin> \
  --hardware <host-label> --out-dir bench/results/<date>-embedding-retrieval
./scripts/eval-embedding-retrieval.py --compare bench/results/<date>-embedding-retrieval \
  --baseline embed-nomic-v2-moe   # paired per-query nDCG@10 bootstrap
```

Each task writes one summary row (metrics, truncations, throughput, load
average) to `<model>.jsonl` and every query's top 10 to `<model>.runs.jsonl`, so
the scores can be recomputed without a model. Throughput and peak RSS are host
figures only. They do not compare across runs unless the load average is
similar. The first campaign is
[`2026-12-02-embedding-retrieval`](results/2026-12-02-embedding-retrieval/README.md).

### Linux host — recall against prompt depth (screening, #816)

`scripts/eval-context-depth.py` measures how long a prompt can get before a
model stops finding facts in it. Each of 20 texts holds ten known facts at five
depths, half asked by name and half indirectly, and `eval/context-depth.json`
pins the windows, questions and thresholds. The method and the pass rule are in
the [design](../docs/superpowers/specs/2026-12-31-context-depth-eval-design.md).
A host pass only selects a model for the console run; it does not justify a
larger catalogue `n_ctx`.

The server is `llama-server` from the patched submodule, built in a directory of
its own:

```bash
cmake -S llama.cpp -B <server-build> -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_NATIVE=OFF \
  -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON
cmake --build <server-build> --target llama-server -j4
```

```bash
./scripts/eval-context-depth.py fetch      # into ~/.cache/xllama/eval-datasets
./scripts/eval-context-depth.py build --model lfm25-350m --gguf <file.gguf> \
  --server <server-build>/bin/llama-server --n-ctx 8192 --out <fixture.jsonl>
./scripts/eval-context-depth.py run --fixture <fixture.jsonl> --gguf <file.gguf> \
  --server <server-build>/bin/llama-server --hardware <host-label> --out <rows.jsonl>
./scripts/eval-context-depth.py report <rows.jsonl>...
```

One fixture is one model, thinking mode, window and condition. `build
--condition short`, `absent` or `single` writes the controls. Fixtures hold the
SciFact text and stay outside the repo. A stopped run continues when the same
command runs again. `run --api http://<ip>:11434` replaces `--gguf` and
`--server` and replays the literal questions through the console LAN API; the
console must already open the model at the fixture's window
(`scripts/measure-nctx-sweep.sh` shows the temporary manifest override).

### Xbox Series S — paired A/B campaigns

For a change that one LocalState knob switches on or off (the #313
four-column kernel, `d3d12-prefill-columns.txt`), `scripts/bench-paired-knob.sh`
runs matched pairs of `bench-xbox-ort.sh` invocations: arm A without the knob,
arm B with it, AB for odd pairs and BA for even ones, one dropped warmup per
arm. After each arm it checks the lines the app log gained during that arm
against `--expect-a/-b` and `--forbid-a/-b` regexes, so an arm that ran the
wrong code path stops the campaign. Failed arms go to `ledger.jsonl` and are
never replaced.

```bash
./scripts/bench-paired-knob.sh --model lfm25-1.2b-instruct --prompt bench/prompts/long-1k.txt \
  --pairs 20 --knob d3d12-prefill-columns.txt --value 4 --out-dir bench/results/<campaign>/<cell> \
  --expect-a 'prefill_columns=1' --expect-b 'prefill_columns=4' \
  --hardware xbox-series-s --gpu-layers 99 --ignore-eog --n-predict 128
python3 scripts/paired-bench-summary.py bench/results/<campaign>/<cell> --gates prefill,decode,ttft,peak
```

The summary gives each gate's median paired ratio (or memory delta) with a
paired percentile bootstrap 95 % interval and the preregistered margins of
#313. A gate whose interval crosses its margin is inconclusive. For a verdict,
the ledger must identify all 20 complete pairs in alternating order, with
exactly 20 measured CSV rows per arm, the campaign model, hardware tag and
fixed run settings. Each ratio requires a positive observation in both arms.
The peak-memory delta also requires two positive readings because the probe
returns zero when the operating system cannot read the working set.
The bias ADD control and ROPE profiles also require positive measured D3D12
calls, submissions and dispatches for prefill and decode in both arms. A
fallback with zero GPU work cannot establish submission equivalence or a
reduction.
Select the gates for each cell from the
[frozen manifest](../docs/research/evidence/2026-11-16-c4-performance/manifest.json).
A `--gates` cell holds bench protocol 1 rows or protocol 2 rows (`-proto2`),
not both; the [E3 manifest](../docs/research/evidence/2026-12-03-e3-c4-q4_0-campaign/README.md)
repeats the six cells for the rebuilt Q4_0 kernel under protocol 2.
The CI test replays all six cells against the recorded intervals and verdicts.

```bash
python3 -m unittest tests.test_paired_bench_summary.PairedSummaryTests.test_published_pairs_reproduce_the_six_frozen_verdicts
```

Use the separate model, prompt and configuration cells when assessing a change.
For example, the captured C4 experiment passed all three Coder-3B cells and
failed all three LFM2.5-1.2B cells. Replaying the CSVs checks the analysis.
The [campaign report](../docs/research/evidence/2026-11-16-c4-performance/README.md)
records the original console, package, verification and measurement limits.

A knob that `bench-xbox-ort.sh` owns (`--flash-attn`, `--ubatch`, `--kv-q8`)
goes to one arm with `--b-arg` (or `--a-arg`), repeated once per word, instead
of `--knob`: the harness rewrites those files on every run. `--retries N`
reruns an arm whose harness call failed before writing a row, such as a Device
Portal upload timeout; each such attempt is a `retry` line in the ledger, and
the summary ignores it. An estimate with no preregistered margin (#582) uses
`paired-bench-summary.py --report <gates>`: the same medians and intervals,
without a verdict. Freeze the
manifest before the first cell runs. First campaign:
[`docs/research/evidence/2026-11-16-c4-performance/`](../docs/research/evidence/2026-11-16-c4-performance/README.md).

### Linux (manual)

```bash
cmake --preset linux-release
cmake --build build/linux-release -j

./build/linux-release/bin/xllama-cli \
    -m models/smollm2-360m.gguf \
    -p "$(cat bench/prompts/standard-512.txt)" \
    -n 128
```

Timing is printed by the bridge's `write_bench_csv()` in `src/bridge/bench.cpp`.
Capture output and append a CSV row to `results/phase1-cpu.csv`.

## Prompts

| File                       | Tokens (approx) | Purpose                                                       |
| -------------------------- | --------------- | ------------------------------------------------------------- |
| `prompts/standard-512.txt` | ~272            | General-purpose decode benchmark — the name is historical     |
| `prompts/short-32.txt`     | ~32             | Prompt-processing throughput                                  |
| `prompts/long-1k.txt`      | ~1000           | Long-prompt prefill; carries a literal ChatML wrapper (below) |

`standard-512.txt` measures **~272 tokens**, not 512 — the filename predates any
measurement of it. Confirmed by the `n_prompt_tok` column now written by
`write_bench_csv`, and by `docs/benchmarks.md`, which calls it "the 272-token
declarative prompt".

`long-1k.txt` embeds `<|im_start|>`/`<|im_end|>` markup. The bench path re-applies
the model's chat template (`uwp/inference-bridge.cpp`), so feeding it verbatim
double-templates the prompt. `scripts/bench-prompt-sweep.sh` and
`scripts/validate-console.sh` both strip the wrapper and use only the prose.

## Results layout

How a new entry under `results/` is filed. `scripts/check-coherence.py` checks
the second and fourth rule on every pull request. A directory that holds only a
`.gitkeep` is a download target, not a campaign.

1. **Name.** `<YYYY-MM-DD>-<topic>`, the date being the day of the run. One CSV
   or JSONL is a single file; a run with several outputs, logs or sidecars is a
   campaign directory of that name.
2. **A campaign explains itself.** Its `README.md` says what was measured, on
   which package or commit and hardware, how to repeat it, and what the files
   are, or links the evidence document that does.
3. **Evidence is not edited.** A remeasure is a new entry. The policy in
   `benchmark-summary.json` then moves to it, and the old one stays as history.
4. **Something names it.** Each entry is named by a doc, a script or the policy
   outside the entry itself: the doc that draws a conclusion from it, a selector
   `source`, or a row in the table under Results files.

## Results files

Qwen2.5-Coder-3B figures here are earlier measurements of a model under a
non-commercial research licence; it is not in the catalogue.

**This table is not the index of every file in `results/`** — it currently
annotates 13 of ~38, and a file's absence from it is not a sign that the file is
orphaned. The rule: a row exists where the _provenance_ needs explaining (an A/B
whose two halves are only comparable under a stated condition, a measurement
whose units are easy to misread, a negative result). Everything else is reachable
through `benchmark-summary.json`, which declares which run backs which published
row, and through the phase document that owns the campaign — `phase7-*` in
`docs/phase7-hypotheses.md`, `phase12-*` in `docs/uwp-constraints.md §5`,
`phase14-*` in `docs/model-matrix.md`. Before quoting any CSV, check whether one
of those explains what it means.

| File                                                 | Phase | Backend                                  | Status                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| ---------------------------------------------------- | ----- | ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `results/2026-09-30-excellence-default.csv`          | Audit | Unified MSVC, Series S                   | Exact-package audit trial on `1.6.0.1102` / `879c9d1`, with current LFM QAD weights. Protocol and interpretation: [excellence audit](../docs/audit/excellence/README.md). One warm-up plus three timing rows; retain the short-EOS row and do not claim homogeneous sustained throughput. H9 uses the current task rubric. No power/thermal sidecar and no change to published headline selectors.                                                                                                                                                                                                                                                                                                                                                               |
| `results/2026-09-30-excellence-h9.jsonl`             | Audit | Unified MSVC, Series S                   | H9 responses and scores for the same exact-package trial; interpretation and limitations are in the [excellence audit](../docs/audit/excellence/README.md).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `results/2026-09-30-catalogue-gates.csv`             | 16+   | llama.cpp CPU (Series S, t6)             | CI package 1.6.0.1072 (sidecar `2026-09-30-catalogue-gates.json`): QAD Q4_0 headline sources for `lfm25-230m` / `lfm25-350m` / `lfm25-1.2b-instruct`, `phi4-mini` T3 PASS, MiniCPM5-1B and Gemma-3-1B T3 (rejected — measured). #267–#270.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `results/2026-09-30-catalogue-gates-h9.jsonl`        | 16+   | LAN API (Series S)                       | H9 of the same session, old scorer. Raw evidence for the #267/#269 rejections; superseded as the H9 source by the rescore file.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `results/2026-09-30-h9-rescore.jsonl`                | 16+   | LAN API (Series S)                       | **Canonical H9 source** (#243): full re-run on the corrected `grounded_qa` scorer, including a temporary `lfm25-230m-qad` entry. Only `lfm25-230m` Q4_K_M moved (2/8 → 1/8).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `results/2026-09-30-qad-prefill-ab.csv`              | 16+   | llama.cpp CPU (Series S, t6)             | Same-build interleaved A/B, Liquid Q4_K_M (`*-q4km` temporary dirs) against QAD Q4_0: about −15% prefill and +8–13% decode on all three LFM2.5 ids.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `results/2026-09-30-mic.json`                        | 16    | AudioGraph (Series S)                    | WS-F microphone probe **PASS** with an Xbox Wireless headset: 3 s, 48 kHz stereo, RMS 0.0191 (#241). `phase16-mic.json` is the room-empty run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `results/phase1-cpu.csv`                             | 1     | CPU EP (Xbox Series S, Zen 2)            | populated — 4 runs (2026-05-23); best `n_threads=4` at 71.4 tok/s, regression at `n_threads=8` (28.2 tok/s)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `results/phase2-dml.csv`                             | 2     | DML EP (Xbox Series S, RDNA 2)           | ✅ populated (2026-07-07) — utilization matrix (v0.3.6): prefill GPU 354 vs CPU 198 tok/s @1k tok; decode CPU 68 vs GPU fp16 46.8 vs GPU int4 8.8; see `docs/uwp-constraints.md §5`. Note: the committed CSV's `backend` column mislabels DML runs as `ort-genai-cpu` (written by an older binary; `bench.cpp` now emits `ort-genai-dml`)                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `results/profiles/<ts>/`                             | 2     | —                                        | gitignored — downloaded ORT profiling JSON + log tail per run (`profile-dml-run.sh`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `results/phase12-*.csv`                              | 12    | CPU + DML                                | DirectML routing calibration campaign (crossover sweep, max_length band, KV reuse, threads) — see `uwp-constraints.md §5b–§5f`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `results/phase12b-threads-sweep.csv`                 | 12    | CPU EP                                   | the threads-6 ship-condition sweep (3 lengths × {unset,t4,t6} × 3 runs + closing control, build 675, pristine config verified first)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `results/phase13-repack-{before,after}.csv`          | 13    | llama.cpp CPU                            | `GGML_USE_CPU_REPACK` A/B (builds 674/675): prefill +62% on `lfm25-350m` Q4_K_M, decode/RAM unchanged — the post-repack GGUF baseline                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `results/phase13b-threadsbatch-{before,after}.csv`   | 13    | llama.cpp CPU                            | `n_threads_batch` A/B (#168, builds 698/711): prefill +12.1% (P=298) / +10.5% (P=1000) on `lfm25-350m` Q4_K_M, decode/RAM unchanged — the current GGUF prefill headline source                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `results/phase13c-ubatch-sweep.csv`                  | 13    | llama.cpp CPU                            | `n_ubatch` sweep post-repack+#168 (#172, `--ubatch` u128/u256/u512/u1024, P=1000, 3 runs each): **default 512 is the optimum** — u256 −0.7%, u128 −2.4%, u1024 −2.8% and +34 MiB peak. The 2026-07-14 host sweep's "inconclusive" verdict resolves to "keep the default"; peak RAM scales with ubatch (305 → 364 MiB)                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `results/phase15-ramceil.csv`                        | 15    | none (no model loaded)                   | heap-ceiling probe (`ramceil.flag`, MSIX 1.5.1.762): **4864 MB committed / 4893 MiB peak WS** over 38 × 128 MB faulted-in steps, process overhead a flat 29 MB, `avail_phys` ~5113 → 240 MiB. A **lower bound** — it stopped on its own 256 MB floor, not on a failed allocation — and a **headless** one: no model, no XAML, no compositor, so the in-app ceiling is lower. Decides MoE admissibility in H2; the limit itself is [uwp-constraints.md](../docs/uwp-constraints.md) §14a                                                                                                                                                                                                                                                                          |
| `results/phase15-spec-vocab.csv`                     | 15    | none (vocab-only model load)             | H3 precondition: `common_speculative_are_compatible` (`common/speculative.cpp:64`, which **throws** on failure) replicated over 5 catalogue pairs on host. **`qwen25-coder-3b` ← `qwen25-coder-0.5b` PASSES**, so W2 proceeds. Two negatives kept: Qwen3-1.7B vs Coder share a vocab **size** but differ in 4 token texts, and LFM2.5-8B-A1B carries a 128000-token vocab against LFM2.5-350M's 65536 — H2 and H3 do not compose on the MoE                                                                                                                                                                                                                                                                                                                      |
| `results/phase15-spec-pregate.csv`                   | 15    | llama.cpp CPU (host, throttled)          | H3 pre-gate: acceptance rate and drafting frequency for both speculative variants, two prompt regimes (`spec-code-edit`, `spec-chat-open`), k=2/4. Host timings in the file are **throttled and unusable** — only `accept_pct` and `n_drafted` transfer, being properties of the pair and the prompt. Combined with the console cost model by `scripts/analyze-spec-pregate.py`: **draft model 1.43x on code but 0.81x on chat** (0.67x at k=4), **prompt lookup 1.53x on code and 1.00x on chat** — it drafts 10 tokens where the draft model drafts 140. Verdict: draft model rejected, draft-free variant proceeds. Companion `…-pregate-batched.txt` is the `llama-batched-bench` curve showing T(n) linear over n=1..8, i.e. no free plateau at small batch |
| `results/phase15-moe-console.csv`                    | 15    | llama.cpp CPU (Series S)                 | **H2 FAIL**, measured on MSIX 1.5.2.798: `lfm25-8b-a1b` UD-IQ3_S decodes **14.50 tok/s** against the dense `qwen25-coder-3b`'s 14.0, at **3553 MiB** peak (+1437). The sparse-activation premise held — ~631 MB read/token against 645 predicted — but the cost moves off bandwidth, and the model reasons every turn (102 completion tokens to answer "Roma", 401 for two sentences), so perceived latency is ~4× worse. H9 was not run: its tasks cap generation at 16-80 tokens, which a reasoning model cannot clear. Verdict and the two unseparated causes (i-quant dequant vs expert gather) in `docs/phase7-hypotheses.md` §H2                                                                                                                           |
| `results/2026-11-16-moe-8b/`                         | 15    | llama.cpp CPU (Series S, t6)             | H2 checkpoint re-measured on CI 1.7.0.1652 with a fixed 512-token decode: `lfm25-8b-a1b` UD-IQ3_S **14.42 tok/s** decode (H2: 14.50), prefill 61.25 tok/s (H2: 18.97), 3560 MiB. The Q4_K_M file loads (5004 MB) but its compute buffer does not fit the app limit: four recorded timeouts, runs only on the streamed path ([README](results/2026-11-16-moe-8b/README.md)).                                                                                                                                                                                                                                                                                                                                                                                      |
| `results/phase15-spec-w2-console.csv`                | 15    | llama.cpp CPU (Series S)                 | W2 prompt-lookup A/B (`qwen25-coder-3b`, CI 1.5.2.920): code **1.04× FAIL** ≥1.4×; chat ~0.99×. Opt-in only. SSOT `docs/phase15-re-opt.md`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `results/phase15-spec-w2-host-0.5b.csv`              | 15    | llama.cpp CPU (host)                     | W2 prompt-lookup A/B on the host with `qwen25-coder-0.5b` Q4_K_M, 2026-08-07: one code and one chat run per arm. Host rows, not console results. The campaign is in `docs/phase15-re-opt.md`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `results/phase35-imgspike.csv`                       | 3.5   | DirectML and CPU (Series S)              | One 512×512 forward pass per execution provider, 2026-07-08: DirectML 128.67 ms, CPU 1428.22 ms (11.10×). A probe before the diffusion pipeline existed, not an image-generation time; those are in `phase5-diffuse.csv`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `results/2026-09-28-pr-trial-criteria.json`          | —     | —                                        | Acceptance criteria for the embeddings and backend-comparison trial, recorded before the candidate's console runs (`recorded_before_candidate_console_runs`), against baseline commit `4bad1d5`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `results/2026-09-28-pr261-baseline.json`             | —     | Series S (console and LAN suites)        | The baseline those criteria name: `validate-console.sh` and LAN suite outcomes on package `1.5.6.1013` built from `4bad1d5`. Embeddings and model pulling were not in that baseline and were not tested                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `results/prompt-lookup-host-allocations/`            | 15    | llama.cpp CPU (host)                     | Allocation counts with prompt lookup on and off, base against candidate commit. Host only; see its README                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `results/2026-11-30-bench-protocol-2-paired/`        | —     | llama.cpp CPU (Series S, t6)             | Bench protocol 1 against protocol 2 on one paired headline row (#862); see its README and "Bench protocol" above                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `results/2026-11-30-d3d12-probes-shared-submission/` | —     | D3D12 probes (Series S)                  | `gpubw`, `gpugemv` and `gpustep` rerun after the probes moved to the shared submission path (#887, #888); see its README                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `results/phase15-gpubw.csv`                          | 15    | D3D12 STREAM (Series S)                  | W3 M6 **PASS**: **119.07 GB/s** read, 1 GiB, checksum_ok (CI 1.5.2.853) ≥100 kill → H6 eng motivated then parked after H6.1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `results/phase16-gguf.csv`                           | 16    | llama.cpp CPU (Series S, t6)             | Phase 16 model-scouting T3 (2026-08-10, MSIX 1.5.4.887, `n_ctx` 2048, `n_predict` 96, 3 recorded `run_index` each): `lfm25-230m` **PASS** 119.17 tok/s @ 241 MiB (the shipped LiquidAI build; the `unsloth` build's 119.77 is in `phase16-quantiser-ab.csv`); `qwen35-2b` FAIL 19.25 @ 1421 MiB; `maincoder-1b` FAIL 33.49 @ 843 MiB. Also the evidence that the `weights × 1.12` peak factor **under-predicts** (−4% to −47%) — overhead is a ~95 MB floor plus an arch-dependent KV term. Cards and verdicts: `docs/phase16-model-scouting.md`                                                                                                                                                                                                                 |
| `results/phase16-quantiser-ab.csv`                   | 16    | llama.cpp CPU (Series S, t6)             | Phase 16 quantiser A/B on the same model and quant: `unsloth` LFM2.5-230M-Q4_K_M (153,406,656 B) vs the shipped LiquidAI build (153,406,304 B). **Identical** `peak_ws_mb` 241 and H9 2/8; decode 119.77 vs 119.17 (0.5%). The two artefacts are not byte-identical and their greedy output differs, so the shipping figure is the LiquidAI row in `phase16-gguf.csv`; this file is why that distinction was measured rather than assumed                                                                                                                                                                                                                                                                                                                        |
| `results/phase16-mic.json`                           | 16    | AudioGraph probe (Series S)              | Phase 16 WS-F S-gate, not a benchmark: `mic.flag` → `run_mic_probe` on MSIX 1.5.4.897. Carries the WinRT status enums by name, because `AccessDenied` (the sandbox refuses) and `DeviceNotAvailable` (no headset attached) are different answers and only the first closes the workstream. Measured: graph `Success` at 48 kHz stereo, node `DeviceNotAvailable`, 0 samples — **inconclusive by design, not FAIL**. Reasoning: `docs/uwp-constraints.md` §10d                                                                                                                                                                                                                                                                                                    |
| `results/phase16-h9.jsonl`                           | 16    | LAN API (Series S)                       | Phase 16 T4 **harness control only**: `lfm25-350m` re-measured at **4/8**, reproducing its recorded §A1 value before the campaign's own H9 numbers were read. The candidate and incumbent rows (`lfm25-230m` 2/8, `gemma3-270m` 3/8) moved into `phase7-h9.jsonl` when H16.1c shipped, so CI checks them                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `results/phase15-gpugemv.csv`                        | 15    | D3D12 Q4_K GEMV (Series S)               | H6.1: G1 PASS / G2 FAIL (`packed_gbs=2.15` vs soft 40). Measure only; eng parked (#228)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `results/phase15-gpugemv-h62.csv`                    | 15    | D3D12 Q4_K GEMV (Series S)               | H6.2 **K2** (CI `1.5.5.922`): `wave32` G1 PASS, median **25.4** GB/s packed (24.89–26.02); retimed `naive` median 1.96. G2 stays 40. Not a product tok/s table                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `results/phase15-gpugemv-h63.csv`                    | 15    | D3D12 Q4_K GEMV (Series S)               | H6.3 **K3** (CI `1.6.0.1113`): `rows` median **143.06** GB/s packed, `dot4` 136.94, `wave32` 25.12, `naive` 2.10; G1 PASS 3/3. Measure only                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `results/phase15-gpustep-d1.csv`                     | 15    | D3D12 GPU decode probe D1 (Series S)     | **D1 = `D2-matmul-only`** (CI `1.6.0.1117`, headless + in-XAML): round trip 49.7 µs, simulated Coder-3B token 21.16 ms with sync / 14.74 no sync. Schema: `gpustep_csv_header()`; verdict `xllama-cli --gpustep-verdict`. No tok/s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `results/d2a-d3d12-selftest.csv`                     | 15    | ggml backend `d3d12` selftest (Series S) | D2a run 1 (CI `1.6.0.1123`, 64 threads): 12/12 correct; **FAIL** speed — q4_0 2048×8192 90.6, q6_k 2048×11008 94.3 GB/s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `results/d2a-d3d12-selftest-t128.csv`                | 15    | ggml backend `d3d12` selftest (Series S) | D2a run 2 (CI `1.6.0.1124`, 128 threads): 12/12 correct; **FAIL** speed — q6_k 65536×1024 64.1 GB/s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `results/d2a-d3d12-selftest-adaptive.csv`            | 15    | ggml backend `d3d12` selftest (Series S) | **D2a PASS** (CI `1.6.0.1125`, width by K): 12/12 correct, every decode shape ≥ 102 GB/s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `results/d3d12-selftest-151804d-20261124.csv`        | 15    | ggml backend `d3d12` selftest (Series S) | Receipt at `151804d` (2026-11-24): 24/24 correct. Source of the IQ3_XXS decode floor (55 GB/s packed, about 11% below the 2048×2048 decode row). IQ4_XS uses the common 100 GB/s floor. Gate, not a product tok/s table.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `results/d3d12-selftest-d599486-20261124.csv`        | 15    | ggml backend `d3d12` selftest (Series S) | Receipt at `d599486` (2026-11-24): 24/24 correct, GATE=PASS, no knob files. Gate, not a product tok/s table.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `results/d3d12-selftest-d599486-rope-20261124.csv`   | 15    | ggml backend `d3d12` selftest (Series S) | Receipt at `d599486` (2026-11-24) with ROPE knob on, `--require-rope`: 34/34 correct, GATE=PASS, all ten `rope_*` rows bit-identical. Correctness and bit-identity only. Gate, not a product tok/s table.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `results/2026-10-02-d2-gguf-gpu-hostbuft.csv`        | 15    | GGUF CPU vs d3d12 (Series S)             | **D2 verdict rows** (CI `1.6.0.1138`): Coder-3B decode 1.59× / prefill 1.32×, LFM2.5-1.2B 1.58× / 1.74×, LFM2.5-350M 0.95×; peak RAM above CPU on all. Host tags `-g99` `-noeog`; 256 tokens per decode run                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `results/2026-10-02-d2-gguf-gpu-final.csv`           | 15    | GGUF CPU vs d3d12 (Series S)             | CI `1.6.0.1137` decode A/B incl. the dropped tied-lm_head-on-CPU arm (`-ocpu`): Coder-3B peak −510 MiB, LFM2.5-1.2B decode 1.37×                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `results/2026-10-02-d2-gguf-gpu.csv`                 | 15    | GGUF CPU vs d3d12 (Series S)             | First D2b runs (CI `1.6.0.113x`); some decode runs stopped before 256 tokens (stop-sequence knob order, fixed) — superseded by `-hostbuft`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `results/2026-10-02-d2-diag.csv`                     | 15    | d3d12 diagnostics (Series S)             | Thread count, partial layers (`-g36`) and ubatch 256 on Coder-3B; diagnostic only                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `results/2026-10-02-d2-h9-{cpu,gpu}.jsonl`           | 15    | H9 via LAN API (XAML process)            | D2 H9 (CI `1.6.0.1138`): LFM2.5-1.2B 6/8 = 6/8, Coder-3B **6/8 → 5/8** (`constrained_summary`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `results/2026-10-02-d2r2-gatea-selftest.csv`         | 15    | ggml backend `d3d12` selftest (Series S) | **Gate A PASS** (CI `1.6.0.1144`, q8 activations): 12/12 within ≤ 2.9e-7 of the CPU backend's q8 vec_dot, decode 109–164 GB/s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `results/2026-10-02-d2r2-gatea-h9-{cpu,gpu}.jsonl`   | 15    | H9 via LAN API (XAML process)            | Gate A H9 (CI `1.6.0.1144`): Coder-3B 6/8 = 6/8, LFM2.5-1.2B 6/8 = 6/8                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `results/2026-10-02-d2r2-gguf-gpu.csv`               | 15    | GGUF CPU vs d3d12 (Series S)             | First D2-r2 run (CI `1.6.0.1148`, superseded by `-final`): LFM2.5-1.2B decode 1.62× / prefill 1.81×, peak +163/+156 MiB → PASS; Coder-3B 1.55× / 1.27×, peak +159/+220 MiB → FAIL (RAM at P≈1000); 350M 0.97×                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `results/2026-10-02-d2r2-h9-{cpu,gpu}.jsonl`         | 15    | H9 via LAN API (XAML process)            | D2-r2 H9 (CI `1.6.0.1148`): Coder-3B 6/8 = 6/8, LFM2.5-1.2B 6/8 = 6/8                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `results/2026-10-02-d2r2-gguf-gpu-final.csv`         | 15    | GGUF CPU vs d3d12 (Series S)             | **D2-r2 verdict rows** (CI `1.6.0.1156`): Coder-3B decode 1.60× / prefill 1.27×, peak +159/+125 MiB; LFM2.5-1.2B 1.64× / 1.82×, +163/+156 MiB → both PASS; 350M 0.99×                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `results/2026-10-02-d2r2-final-h9-{cpu,gpu}.jsonl`   | 15    | H9 via LAN API (XAML process)            | D2-r2 final H9 (CI `1.6.0.1156`): Coder-3B 6/8 = 6/8, LFM2.5-1.2B 6/8 = 6/8                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `results/2026-10-02-d2r2-selftest.csv`               | 15    | ggml backend `d3d12` selftest (Series S) | Final head (CI `1.6.0.1155`, median of 5): 14/14 — MUL_MAT ≤ 2.9e-7 vs CPU q8 vec_dot, GET_ROWS Q6_K bit-exact; decode 108.7–163.8 GB/s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `results/2026-10-02-d2r2-selftest-single-sample.csv` | 15    | ggml backend `d3d12` selftest (Series S) | Three single-sample selftests on CI `1.6.0.1154`, same blob: q4_0 2048×8192 at 78.2 / 108.8 / 102.9 GB/s — why the selftest now takes a median                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `results/2026-10-02-d3-coder-ctx4096.csv`            | 15    | GGUF CPU vs d3d12 (Series S)             | D3 (CI `1.6.0.1159`): Coder-3B at catalogue `n_ctx` 4096 — decode 1.60×, prefill 1.28–1.35×, peak +150 / +126 MiB                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `results/2026-10-02-d3-default-h9.jsonl`             | 15    | H9 via LAN API (XAML process)            | D3 default configuration (CI `1.6.0.1159`): Coder-3B 6/8, LFM2.5-1.2B 6/8, LFM2.5-350M 4/8                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `results/2026-10-02-fa-gguf-gpu.csv`                 | 15    | GGUF CPU vs d3d12 (Series S)             | **FA gate rows** (CI `1.6.0.1163`, Flash Attention kept on the GPU path): Coder-3B (ctx 4096) decode 1.90× / prefill 1.65×, peak +88 MiB; LFM2.5-1.2B 1.88× / 2.35×, +77 MiB                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `results/2026-10-02-fa-default-h9.jsonl`             | 15    | H9 via LAN API (XAML process)            | FA gate, default configuration (CI `1.6.0.1163`): Coder-3B 6/8, LFM2.5-1.2B 6/8                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `results/store-app-vs-game-2026-08-21.csv`           | store | llama.cpp CPU (Series S, t6)             | Store D1 App vs Game (`lfm25-350m`, CI `1.5.5.922`, `standard-512`): GPU budget **691 vs 3801 MB**. Long-gen decode App **86.6–87.0** vs Game **94.7**. Peak 320 both. Verdict: request Game metadata. SSOT `docs/release-readiness.md` §6                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `results/phase15-thinking-complete.csv`              | 15    | quality / gates (Series S)               | **#223 closed:** short prompts complete at catalogue `n_predict` 1024 (`thinkdone`); train-style multi-step can fail CoT @768. Not a tok/s table                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `results/t6-shipped-confirm.csv`                     | 12    | ORT CPU EP                               | on-device confirmation of the shipped t6 asset (1.5.0.0 migration, 3 runs): 262.4 prefill / 74.8 decode — feeds the generated ORT CPU headline                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |

## Diffusion process peak working set

New `diffuse-result.csv` rows append `process_peak_ws_mb`, read from Windows
`PeakWorkingSetSize` after image encoding and before the result is written.
The value is the process-lifetime peak working set in MiB, including model
preload and other work since launch; zero means the reading is unavailable.
It is neither GPU allocation nor sampled private working set. Use a fresh
process and record its launch/workload when admitting peak-memory evidence.
Historical CSV files are unchanged and may omit this column.

## Logit parity input contract

`scripts/compare-logits.py` returns 0 only for numerical parity, 1 for a
comparison failure and 2 for invalid input or arguments. A matching top-token
string across differently sized vocabularies is not numerical parity. Dumps
must contain a nonempty, complete sequence of finite float32 values. Optional
sidecars must be JSON objects; a declared `vocab_size` must match the dump.
When both sidecars declare the prompt or tokenizer/vocabulary hashes, they must
agree. Conflicting top-token strings fail even when indices match. Missing
sidecars remain supported for historical dumps; equal sizes alone do not prove
vocabulary ordering, so campaigns must retain model/tokenizer provenance.

Thresholds must be finite and nonnegative, top-k positive, and the minimum
overlap in [0, 1]. These input checks do not change the frozen numerical gates
in [GGUF GPU decode](../docs/gguf-gpu-decode.md). CI exercises malformed inputs
and the retained Coder control failure and LFM passes through the actual CLI.
