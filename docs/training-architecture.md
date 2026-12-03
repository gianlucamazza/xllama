# Training architecture (SSOT)

> **SSOT for the training pillar** — dual-lane design, reverse-engineering
> inventory, capability matrix, hybrid personalization loop. Module map of the
> whole product: [architecture.md](architecture.md). AppContainer limits:
> [uwp-constraints.md](uwp-constraints.md) §13. Host runner ops:
> [`training/README.md`](../training/README.md).

**Currency:** 2026-07-20. Host PEFT marker job **PASS**. Lane B device train
**available** — in-process ggml-opt partial FT (`src/bridge/device_train.cpp`);
host and console marker gates **PASS** (console peak_ws 1195 MiB, wall 446 s).
Design + pin constraints: §10. Roadmap: Phase 10.

### Exit criteria (Phase 8) — **MET**

| Criterion                               | Evidence                                  |
| --------------------------------------- | ----------------------------------------- |
| Dual-pillar architecture + RE inventory | this file + `uwp-constraints.md` §13      |
| Host PEFT → merge → A/B                 | `training/host/run_job.sh`, marker PASS   |
| Console serve finetuned GGUF            | `validate-console-training.sh serve` PASS |
| Runtime LoRA on console                 | `lora-rt` PASS on MSIX 1.2.0.546          |
| Preference capture on console           | `rate` PASS → `samples.jsonl`             |
| Device train not oversold at freeze     | full FT and ORT ODT rejected              |

**Frozen:** no further Phase 8 architecture work. Phase 9 delivered both the
operator loop and per-response preference UI. **Phase 10 (Lane B, §10)
supersedes the "training execution stays host-only" default**: an in-process
engine runs fully on the console, `available` with host + console marker-gate
evidence (2026-07-20: peak_ws 1195 MiB, wall 446 s).

**FloppyLM** is not a fourth shipped lane and does **not** change A/B/C
below. [PR #301](https://github.com/gianlucamazza/xllama/pull/301) closed
without merge on 2026-10-01; this repository keeps no FloppyLM engine.
Status: [floppylm.md](floppylm.md).

## 1. Why a training pillar

xllama personalizes and researches **on-device inference** (Xbox Developer Mode). Users
also need a path to **learn** adapters / domain behaviour. Training is a
**parallel pillar**, not a mode of `Session::generate()`:

| Pillar    | Loop                                        | Output                |
| --------- | ------------------------------------------- | --------------------- |
| Inference | forward only                                | tokens / images       |
| Training  | prepare → train → export → merge → evaluate | adapter / merged GGUF |

Artefacts flow **training → disk → inference load** (same GGUF/ORT catalogue
path). No optimizer state lives inside the chat hot path.

## 2. Target shape (three lanes)

```
┌──────────────────────────────────────────────────────────────┐
│                 docs/training-architecture.md (this file)    │
└────────────────────────────┬─────────────────────────────────┘
           ┌─────────────────┼─────────────────┐
           ▼                 ▼                 ▼
    Lane A Host PEFT   Lane B Device train  Lane C Serve
    IMPLEMENTED        AVAILABLE (gates ✓)  IMPLEMENTED
    training/host/*    ggml-opt partial FT  Session + llama
    device=host        device_train.cpp     runtime LoRA
           │                 │                 ▲
           └──────── merged GGUF / LoRA ───────┘
    Hybrid: PreferenceCapture (device) → dataset → Lane A → Lane C
```

### Non-goals (product)

- Pretraining from scratch on Xbox
- Full fine-tune of 350M–3B in the UWP process (partial FT of a filtered
  subset is Lane B, §10 — a different memory class)
- Python / PyTorch inside the MSIX
- Polluting `GenerateParams` with learning rate / epochs

## 3. Reverse-engineering inventory

### 3.1 Shipping NuGet (inference only)

From `uwp/packages.config`:

| Package                                  | Version | Training API?                       |
| ---------------------------------------- | ------- | ----------------------------------- |
| `Microsoft.ML.OnnxRuntime.DirectML`      | 1.24.4  | **No** — not `OnnxRuntime.Training` |
| `Microsoft.ML.OnnxRuntimeGenAI.DirectML` | 0.14.1  | **No** generate-only surface        |
| `Microsoft.AI.DirectML`                  | 1.15.4  | Kernels for forward EP              |

**RE conclusion:** our MSIX cannot call ORT Training without a **new package
pin and rebuild**. On-device training is not a config toggle.

### 3.2 ORT GenAI DLL symbols (vendor pin)

`strings` on `vendor/onnxruntime-genai-patched/win-x64/onnxruntime-genai.dll`:

| Finding                                                                          | Interpretation                                               |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `OgaCreateAdapters`, `OgaLoadAdapter`, `OgaSetActiveAdapter`, `OgaUnloadAdapter` | **Inference-time** adapter container (not gradient training) |
| `No adapter is available for DML`                                                | GenAI adapters **not** available on DML EP for this pin      |
| No `TrainingSession` / train-loop exports in GenAI                               | GenAI remains decode/prefill                                 |

**RE conclusion:** GenAI adapters are Lane C (serve), and currently **DML-blocked**.
CPU EP adapter load is a future spike if we ship ORT-format adapters.

### 3.3 llama.cpp (submodule)

| API                                                             | Role                                                                               |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `llama_adapter_lora_init` / `llama_set_adapters_lora`           | Runtime LoRA **load** (forward)                                                    |
| `examples/training` (`llama-finetune`)                          | WIP full FT; README cites **~24 GB** for 1B FP32                                   |
| `llama_opt_init` / `llama_opt_epoch` + `llama_opt_param_filter` | **In-process training** of a filtered tensor subset (ggml-opt) — the Lane B engine |
| `llama_model_save_to_file`                                      | On-device merged-GGUF export after training                                        |

**RE conclusion (updated for Lane B):** full FT via llama-finetune stays
**rejected** (RAM class). The same ggml-opt machinery with a **param filter**
trains a small subset in-process at PEFT-class memory — and llama/ggml
(incl. `ggml-opt.cpp`) are already compiled into the MSIX llama lane, so Lane B
needs **zero new dependencies**. Pin constraints in §10.

### 3.4 ORT On-Device Training (external product)

Microsoft documents an [on-device training](https://onnxruntime.ai/docs/get-started/training-on-device.html)
flow: offline artifact generation → on-device phase → export inference ONNX.

| Factor                                               | Assessment for xllama Xbox |
| ---------------------------------------------------- | -------------------------- |
| Product fit (privacy personalization)                | Conceptually aligned       |
| In our tree / MSIX                                   | **No**                     |
| AppContainer + GPU budget (uwp-constraints §7) + #91 | Unproven; high risk        |
| Dual artefact format (ONNX train vs GGUF chat)       | Ops cost                   |

**RE conclusion:** the ORT ODT path remains **research** only. It is distinct
from the ggml-opt Lane B engine and would require a new package and artefact path.

### 3.5 Measured resources (host PEFT run + console budgets)

| Quantity                                      | Value                      | Source                           |
| --------------------------------------------- | -------------------------- | -------------------------------- |
| Trainable params (SmolLM2-360M, r=8, q/k/v/o) | ~1.64 M (0.45%)            | host PEFT log                    |
| Adapter optimizer state                       | tens of MB (order of mag.) | scale from trainable count       |
| Base fp16 GGUF                                | ~720 MB                    | `training/out/.../base-f16.gguf` |
| Series S GPU budget                           | see source                 | `uwp-constraints.md` §7          |
| CPU effective BW                              | ~12–13 GB/s                | membw                            |
| Full FT 360M Adam class                       | multi-GB                   | scale argument                   |

**RE conclusion:** **PEFT-class** state can fit device RAM _if_ a train engine
existed; **full FT cannot**. Software stack is the binding constraint today, not
only VRAM for LoRA-sized adapters.

### 3.6 UWP sandbox (recap)

No free `dlopen`, no Python in MSIX, LocalState-only writes, app-local DLLs —
any train engine must be **linked at build time** (see `uwp-constraints.md` §1–§4).

Refresh RE probe:

```bash
./scripts/re-training-stack.sh
```

## 4. Capability matrix (code + docs)

Queryable from C++ / CLI (`xllama-cli --training-capabilities`):

| Capability                   | Status        | Available now?                                                                  |
| ---------------------------- | ------------- | ------------------------------------------------------------------------------- |
| `HostPeftLora`               | available     | **yes**                                                                         |
| `HostMergeGguf`              | available     | **yes**                                                                         |
| `HostEvaluateMarker`         | available     | **yes**                                                                         |
| `RuntimeLoraLoadLlama`       | **available** | **yes** (`SessionParams.lora_path` / CLI `--lora`)                              |
| `RuntimeAdapterLoadOrtGenAI` | designed      | no (DML blocked on pin)                                                         |
| `DeviceOrtOnDeviceTraining`  | research      | no                                                                              |
| `DeviceLlamaFinetune`        | **rejected**  | no (full FT)                                                                    |
| `DeviceGgmlPartialFt`        | **available** | **yes** on `XLLAMA_DEVICE_TRAIN` builds (§10); host + console marker gates PASS |
| `DevicePreferenceCapture`    | **available** | **yes** (UI/autopilot → `training/samples.jsonl`)                               |

`training_device_supported(Device)` is compile-time: **true** on builds with
the Lane B engine (`XLLAMA_DEVICE_TRAIN`: Linux CMake always; MSIX llamacpp /
unified backends), false otherwise. `DeviceGgmlPartialFt` is `available`: host
and console `device-train` runs PASS with measured RSS/wall evidence (2026-07-20,
console peak_ws 1195 MiB, wall 446 s).

## 5. Stage machine and job schema

Stages (`TrainStage`): `prepare` → `train` → `export_adapter` → `merge` →
`evaluate` → `publish`. After a successful merge/evaluation, the host runner
writes `<out>/trained/<id>/provenance.json` (`training/host/trained_provenance.py`,
the console's schema 1) and `base-f16.json` next to the base it converted, which
says where that base came from. Uploading `model.gguf`, `provenance.json` and
`.complete` to `LocalState\trained\<id>\` remains an explicit operator action;
the operator's `manifest.json` override is not involved (§11, trained models
are kept apart).

Job JSON (schema_version 1) — examples:
`training/jobs/smollm2-360m-marker.json` (Lane A, `lora_peft`) and
`training/jobs/smollm2-360m-marker-partialft.json` (Lane B, `partial_ft`:
adds `param_filter`, `n_ctx_train`, `epochs`, `checkpoint_every`,
`max_retention_loss_increase`). C++:
`load_training_job_file` / `validate_training_job`.

Runners: Lane A `training/host/run_job.sh` (or `xllama-cli --train-job`);
Lane B `xllama-cli --train-job` in-process on host; on console either headless
`train.flag` + `LocalState\training\job.json` (§10) or the in-app personalize
path via `run_train_job_localized` (§11).

## 6. Hybrid personalization loop (operator-available)

```
Xbox chat + UI feedback ──► preference samples (LocalState JSONL) ──► export
                                                          │
Host TrainingJob (dataset=samples) ──► PEFT ──► merge GGUF
                                                          │
Xbox Session load ◄───────────────────────────────────────┘
```

### Preference sample line (JSONL)

```json
{
  "ts": "2026-07-17T12:00:00Z",
  "label": "like",
  "messages": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ]
}
```

Labels: `like` | `dislike` | `correction` (correction may include
`preferred_assistant`). No auto-upload: samples stay in the AppContainer until
the operator runs `training/host/pull_console_samples.sh`. The Phase 9 procedure
and `from-console-samples` job live in
[`training/README.md`](../training/README.md#hybrid-ops-phase-9-operator-loop).

## 7. Lane C — serve trained weights

| Path                                    | Status                                                                                                                       |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Load **merged GGUF** as a trained model | **Works today**: `LocalState\trained\<id>\` with its provenance                                                              |
| Runtime LoRA on llama.cpp without merge | **Available** — a trained adapter (`trained\<id>\adapter.gguf`) on its catalogue base (#1076); CLI `--lora` / `--lora-scale` |
| Runtime adapter on ORT GenAI            | Designed — blocked for DML; CPU-only investigation later                                                                     |

## 8. Decision log

| Decision                                           | Rationale                                                                                                     |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Host PEFT first                                    | RE shows inference-only NuGet; host PEFT proven PASS                                                          |
| Compile-gate `device=device`                       | Only builds containing the bounded ggml-opt engine accept it                                                  |
| Reject DeviceLlamaFinetune                         | ~24 GB class + WIP                                                                                            |
| Prefer merge GGUF over runtime LoRA for v1         | Zero Session change; same path as catalogue                                                                   |
| ODT as research not default                        | Package + format + console risk                                                                               |
| Lane B via ggml-opt, not ORT ODT                   | Engine already linked in the MSIX; single GGUF format; no new NuGet pin                                       |
| Lane B = last-block partial FT                     | Pin limitation: KV-cache `set_rows` has no backward (§10); honest fail-fast in prepare                        |
| Lane B on hybrid / recurrent models (LFM2, LFM2.5) | Refused in prepare: llama.cpp aborts (no `SSM_CONV` backward, no hybrid training input) (§10)                 |
| `experimental` → `available` (resolved 2026-07-20) | Host and console evidence had to pass before the flip; both gates PASS (console peak_ws 1195 MiB, wall 446 s) |

## 9. Open spikes (kill criteria)

| Spike                  | Kill if                                                                                                     |
| ---------------------- | ----------------------------------------------------------------------------------------------------------- |
| ORT ODT AppContainer   | Cannot link Training package or peak RSS > 3 GB on 360M PEFT toy (deprioritized: Lane B ships via ggml-opt) |
| Console `device-train` | Peak RSS > 3 GB on the 360M last-block marker job, or PLM kills the loop before an epoch checkpoint         |

## 10. Lane B — on-device training engine (Phase 10)

**What:** the whole pipeline — prepare → train → export → evaluate — runs
in-process on the device, CPU-only, via ggml-opt (`llama_opt_init` /
`llama_opt_epoch`). Code: `include/xllama/device_train.h` +
`src/bridge/device_train.cpp`. Method: `partial_ft` — a `param_filter` of
tensor-name substrings selects the trainable subset; everything else stays
frozen at its original type.

### Stages (all on device)

| Stage          | What happens                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| prepare        | Selective **f32 upcast**: rewrite the base GGUF with filtered tensors stored as f32 (llama_opt trains f32 params only; frozen tensors keep f16/quant). Fail-fast filter validation. Dataset: preference-samples JSONL (each line read by `parse_preference_sample`, a JSON parser; one chat-template rendered document per sample, `dislike` skipped, `correction` uses `preferred_assistant`; a line it refuses fails the job with its line number) or plain text (one document per line); tiny corpora are tiled to the window floor. |
| train          | Each document is tokenized whole, as inference tokenizes a prompt (BOS, template newlines kept), then concatenated. `llama_opt_epoch` over `n_ctx_train`-token windows (stride ½), AdamW, constant LR, KV cache forced f32 (no f16 `OUT_PROD`). Progress callback per batch; abort polled between graph nodes and at every stage boundary; optional `checkpoint_every` GGUF snapshots.                                                                                                                                                  |
| export / merge | `llama_model_save_to_file` → `merged.gguf` (trained f32 subset + frozen originals; loadable by `Session`/catalogue as-is).                                                                                                                                                                                                                                                                                                                                                                                                              |
| evaluate       | In-process `Session` on the merged GGUF, greedy marker A/B (`eval.prompt` / `eval.expect_contains`).                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| publish        | Operator action (upload to `trained\<id>\` with `provenance.json`), same doctrine as Lane A.                                                                                                                                                                                                                                                                                                                                                                                                                                            |

### Dataset read, hash and refusals

The engine reads the dataset file once, at most `kMaxTrainDatasetBytes`
(32 MiB, a memory guard), hashes those bytes (SHA-256, llama.cpp's
`vendor/hash`) and builds every document from that copy: a sample appended
while the run is going neither changes the hash nor trains. Exact duplicate
documents are dropped. After the model loads, a sample whose message text
tokenizes (specials parsed, as the rendered document is) to a token the
vocabulary marks as control is refused: otherwise a typed or LAN-sent
`<|im_end|>` would write the turn structure the model learns. `result.json`
records the hash, the size and every count under `dataset` (`TrainDatasetStats`
in `training_params.h`).

### Retention gate

`max_retention_loss_increase` (nats per token, 0 = off) makes a `partial_ft` job
fail when training moved the model too far from the base. Before the training
model loads, the base model answers the fixed prompts in `kRetentionPrompts`
(`device_train.h`) with a fixed seed. The engine reads the mean next-token loss
on that text before the first epoch and after the last one. If the loss rose by
more than the limit, the job fails with a `retention:` error, writes no
`merged.gguf`, and records both readings in `result.json`
(`retention_loss_base`, `retention_loss_trained`).

The gate adds two stages, `retention_base` (the reference text and the first
reading) and `retention_check` (the second reading and the decision). A job
without the gate neither runs nor lists them. `on_progress` reports the start of
every stage, with the time since the job started; a run stopped through the
abort flag sets `aborted` in the result and in `result.json`, so a caller does
not have to read the error text to tell a cancellation from a failure.

The reference is the base model's own text, so the gate needs no bundled corpus
and measures drift from the base, not quality on an external benchmark. The
in-app flow (§11) sets the limit to `kPersonalizeMaxRetentionLossIncrease`
(`personalize.h`), 1.5.

The limit comes from four host runs on SmolLM2-360M f16 (in-app filter, 8
epochs, `n_ctx_train` 256, one run each, 2026-11-30). The rule was fixed before
the runs: above both recipe runs, below both runs at ten times the learning
rate. Base retention loss was 1.680 in all four.

| Dataset            | Learning rate | Trained loss | Rise  | Outcome                          |
| ------------------ | ------------- | ------------ | ----- | -------------------------------- |
| 12 `like` samples  | 2e-4 (recipe) | 1.878        | 0.198 | train loss falls every epoch     |
| `toy_marker.jsonl` | 2e-4 (recipe) | 2.424        | 0.744 | marker reproduced                |
| 12 `like` samples  | 2e-3          | 5.972        | 4.291 | train loss oscillates            |
| `toy_marker.jsonl` | 2e-3          | 4.787        | 3.107 | train loss diverges, marker lost |

1.5 is near the geometric middle of 0.744 and 3.107. It is a host result on one
model and one seed.

On Series S the headless marker job with the gate at 1.5 passes with the host
readings: 1.680 before, 2.424 after, a rise of 0.744 (2026-11-30, MSIX
1.12.0.2988, one run; `bench/results/phase10-console-devtrain-retention-result.json`).
Wall time was 491 s and the peak working set 1202 MiB. The same job without the
gate took 446 s on 2026-07-20, on another package, so the gate's cost there (one
base-model session, six 128-token generations, two forward passes over the
reference) is about 45 s, from one run on each side.

The in-app flow passes its console gate (`validate-console-training.sh
inapp-train`, 2026-11-30, MSIX 1.12.0.3073, one run, one `like` sample): 1.680
before, 1.805 after, 228 s, peak working set 1250 MiB, and the `personalized`
model published. On 1.12.0.2988 the same flow trained (1.680 to 1.832) and
published nothing: the console disk was close to full, the engine still kept its
744 MB working copy, and the log did not record the publication outcome.

The 2026-07-20 console row of `bench/results/phase10-devtrain.csv` is superseded
for throughput: its `train_tok_s` of 0.91 does not agree with its 54 s epoch over
five 256-token windows. The 2026-11-30 row leaves `epoch_s` and `train_tok_s`
empty, because that run recorded wall time only.

### Held-out learning reading, early stopping and the learning gate

The retention gate measures drift from the base. It cannot tell whether the run
learned anything from the user's samples. `holdout_fraction` (0 = off, at most
0.5) holds a share of the samples out of training: a rendered sample is held out
when the first 64 bits of its SHA-256, read as a number in [0, 1), fall below the
fraction (`device_train_is_heldout`). The choice depends on the sample alone, so
a sample is held out in every run whatever the file order, and a held-out sample
never trains. The split is by document, not by window: the engine's windows
overlap by half and a small corpus is tiled, so a window split
(`llama_opt_epoch`'s `idata_split`) would train on the text it then evaluates.

The engine reads the mean next-token loss on the held-out documents before the
first epoch and after each one (`result.json` `heldout`: `loss_base`,
`loss_by_epoch`, `loss_trained`, `best_epoch`, `epochs_run`;
`dataset.samples_heldout`). Two options act on it, both off by default and both
refused without a held-out share:

- `early_stop_patience` (epochs): the run stops after that many epochs without a
  lower held-out loss and exports the weights of the epoch with the lowest one,
  or the base's when no epoch beat it. The engine keeps a copy of the trained
  tensors at each new low (for the in-app SmolLM2-360M filter, about 37 MB of
  f32). `loss_trained` is then the best epoch's reading.
- `min_heldout_loss_decrease` (nats per token): the job fails with a `learning:`
  error, and writes no `merged.gguf`, when the exported weights do not lower the
  held-out loss by at least that much. The check runs before the retention
  check.

A gate or early stopping with no sample held out fails the job with the reason
(`learning: no sample is held out ...`), instead of passing without a reading.

What it measures: whether the run generalized to the user's own samples that it
did not see. It is not a benchmark, and with a handful of pad samples one or two
are held out, so a reading is noisy. Linux CI checks the mechanism on the
training fixture: the held-out loss falls when held-out and trained samples share
their answer; with diverging answers the run stops early and exports exactly the
bytes of the best epoch's checkpoint (removing the restore fails that check);
the gate refuses a decrease the run cannot reach.

The in-app flow does not set these options yet. Its fraction, patience and
limit need runs on Series S with the corrected token stream (#1105), with the
rule fixed before the runs (#1110).

### Pin limitation — why the filter is last-block-only

The KV-cache write is a `ggml_set_rows` node with **no backward
implementation**, and attention reads K and V back from the cache tensor, not
from the projections that produced them. No gradient crosses a cache write.

What that does depends on the pin:

- **b10025** (when Lane B was built): `ggml_build_backward_expand` asserted on
  any graph where a gradient-carrying tensor fed a cache write. Upstream
  `llama-finetune` aborted the same way.
- **v0.6.0 (current pin) and v0.8.0**, measured 2026-11-30: no abort. Upstream
  `llama-finetune` over every parameter of `stories260K` (f32, CPU, one run per
  pin) completes and the loss falls, but the gradient stops at the cache. After
  training, `attn_k` and `attn_v` of every block are bit-identical to the base
  while the other block tensors changed. Earlier blocks therefore train on a
  gradient that omits every K/V path. This was measured with the upstream
  example on a toy model, not with the Lane B engine on SmolLM2.

The validation table keeps the subset where the truncation changes nothing —
tensors with **no downstream K/V write**:

- **allowed:** last block's `attn_q`, `attn_output`, `ffn_*`, norms; plus
  `output_norm` / `output`;
- **rejected:** any earlier block (a later layer's cache write sits on the
  gradient path) and the last block's `attn_k` / `attn_v` (they feed that
  block's own cache write), plus `token_embd` / `rope_freqs` (not optimizer
  parameters in the pinned llama.cpp path).

`device_train_unsupported_reason()` enforces this in prepare.

**The engine's own configuration is not truncated on v0.8.0 (dense
attention).** The measurement above used upstream `llama-finetune`, whose
`n_ubatch` is smaller than `n_ctx`. The engine sets `n_ubatch == n_ctx`
(`device_train_context_params`, `src/bridge/device_train_context.h`), and on
v0.8.0 that is the condition under which `llama_opt_init` sets
`cparams.training`: attention then reads the current ubatch's K and V, not the
cache, and the gradient reaches `attn_k`, `attn_v` and earlier blocks. A
finite-difference check on the CI training fixture (dense f32 llama, two
blocks) runs in `build (linux)` ("device training gradient matches finite
differences in every block"): one SGD step's update matches the central
difference within 5 % plus the f32 rounding floor for `blk.0.attn_k`,
`blk.0.attn_v`, `blk.0.attn_q`, `blk.0.ffn_up`, `blk.1.attn_v`,
`blk.1.ffn_down` and `output_norm`. With `n_ubatch = n_ctx / 2` the same case
fails (18 of 56 assertions; the K/V updates are exactly 0), which is the
truncation measured above.

The rule above stays until it is measured whether a wider filter improves the
trained model enough to pay its memory (an f32 copy of every selected tensor
plus AdamW state).

### Hybrid and recurrent models are refused

The pinned llama.cpp cannot train LFM2 / LFM2.5 (short-convolution blocks
between attention blocks), and the failure is a process abort, not an error.
Measured 2026-12-02 on LFM2.5-350M (BF16 upcast to F32, CPU, one training step
per filter, each filter one tensor):

| Context                          | Tensor                                                                                                                  | Result                                                                                   |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `n_ubatch == n_ctx` (engine)     | any (`blk.15.ffn_down`, `token_embd_norm`, ...)                                                                         | abort: `GGML_ASSERT(buffer)` in `llama_kv_cache::set_input_k_idxs` (hybrid memory input) |
| `n_ubatch == n_ctx` or `< n_ctx` | upstream of a short convolution (`shortconv.in_proj`, `shortconv.conv`, `attn_norm` of a conv block, any earlier block) | abort: `ggml_compute_backward: unsupported ggml op for backward pass: SSM_CONV`          |
| `n_ubatch < n_ctx`               | after the last short convolution (`blk.15.ffn_*`, `shortconv.out_proj`, `token_embd_norm`)                              | trains                                                                                   |

The last row is the truncated attention gradient of the section above, so
neither context gives a correct gradient through a hybrid model. The engine
therefore loads the base model's header (vocab only) before any other work and
refuses a model llama.cpp reports as hybrid or recurrent
(`llama_model_is_hybrid`, `llama_model_is_recurrent`) with a `prepare:` error;
the job writes `result.json` and nothing else. In the app this matters for an
uploaded `training\base-f16.gguf`: the catalogue base the app picks is
SmolLM2. Linux CI runs it on an LFM2 twin of the training fixture
(`scripts/train-fixture.py --arch lfm2`, one short-convolution and one attention
block); without the check that test case aborts with `SIGABRT`.

Training LFM2 needs upstream work: a backward for `SSM_CONV` and a training-mode
input for the hybrid memory.

### Memory budget (SmolLM2-360M, last-block filter, n_ctx 256)

| Component                                    | Size                                                 |
| -------------------------------------------- | ---------------------------------------------------- |
| Frozen base (f16, no mmap)                   | ~700 MB                                              |
| Trainable subset f32 (≈9.22 M params)        | ~37 MB                                               |
| Gradients + AdamW moments (f32, 3×)          | ~111 MB                                              |
| KV cache f32 + activations + compute buffers | few hundred MB (scales with `n_ctx_train`)           |
| Peak working set (VmHWM, host, mid-run)      | **1 082 MiB** (`bench/results/phase10-devtrain.csv`) |

The acceptance ceiling is 3 GB; `n_ctx_train` is the pressure knob, in steps of
256 (llama.cpp rounds the context up to a multiple of 256, so the validator
accepts only those). Host
throughput and epoch timings: `docs/benchmarks.md` §"On-device training
(Lane B)". Console `peak_ws_mb` measured at the gate: **1195 MiB** (wall 446 s,
epochs 8), well under the 3 GB ceiling.

### Run it

```bash
# Host (same engine, dev lane):
./build/linux-test/bin/xllama-cli --train-job training/jobs/smollm2-360m-marker-partialft.json
# Console (llamacpp/unified MSIX): upload job+dataset+base, drop train.flag:
./scripts/validate-console-training.sh device-train
```

Console mode: `train.flag` → headless MTA thread (same harness as
bench/diffuse), job at `LocalState\training\job.json` (paths LocalState-
relative), progress in `xllama.log`, completion marker
`training\result.done`, artefacts under the job's `out_dir`.

**Evidence:** host and console marker runs both **PASS** (2026-07-20; recipe
below). Console: MSIX 1.4.0.595, peak_ws 1195 MiB, wall 446 s, marker reproduced
— committed at `bench/results/phase10-console-devtrain-result.json`.

**Converging recipe (host).** The first run (LR 5e-4, long marker) under-
converged: the fine-tune learned the `XLLAMA-LORA` prefix but the tail `-OK`
never entered the distribution (greedy and temp-1.6 sampling agreed), with an
oscillating loss floor ~0.59. What converges: LR **2e-4**, the shortened
`XLLAMA-LORA-OK.` target, and `checkpoint_every: 2` to marker-test checkpoints
and early-stop (converged by epoch 8 of 12, loss ~0.47, monotonic). The console
harness LR is aligned to 2e-4.

**Evaluate loads by absolute path.** The evaluate stage opens the merged GGUF
by its absolute `out_dir` path; `resolve_model_path` (UWP) now passes absolute
paths through unchanged instead of prepending `LocalState\models\` (which
doubled the path and failed the on-device load). Linux `resolve_model_path` is
the identity function, so the host path is unaffected.

## 11. Phase 11 — in-app personalization arc (#116)

**Status: code complete** (host unit tests + UWP CI), and the flow passes on
Series S with a real `base-f16` and one sample the gate rates (§10 Retention
gate, `inapp-train`). A run on a user's own accumulated samples is not measured.

Phase 10 made Lane B available only through Device Portal (`train.flag` exits
the XAML process). Phase 11 closes the headless↔UI gap without replacing that
harness path.

### User-visible flow

1. Rate replies with **Like / Correct** (dislike is stored but skipped by the
   engine corpus builder). Each line of `samples.jsonl` records its origin:
   `gui` from the pad, `lan` from `POST /v1/preferences`
   (`preference_capture.h`).
2. **Settings → Train on my feedback** (enabled when usable samples ≥ 1 and a
   base GGUF is resolved). A run takes pad samples only: the job the app writes
   sets `gui_samples_only`, and the corpus builder skips every other line. LAN
   samples are whatever their sender wrote and the LAN API has no
   authentication, so they train only after the user turns on **Also train on
   samples sent over the LAN API** (`train_on_lan_samples` in `settings.json`,
   which no LAN route can change). A line with no origin counts as a LAN sample.
   Settings shows how many samples a run would use and how many it leaves out.
3. The progress bar follows `train_progress_fraction` and the status bar shows
   `format_train_status` (`personalize.h`): the stage, and in the train stage
   epoch, batch, loss, time elapsed and time left. A one-second timer keeps the
   clock moving between optimizer batches. The prompt box and the feedback
   buttons are off during a run. Cancel sets `DeviceTrainCallbacks::abort_flag`:
   the engine stops inside the current optimizer step and publishes nothing,
   whatever the epoch.
4. The run ends through `format_train_outcome`: published, retention rejected,
   cancelled, publish failed or failed. A run whose retention loss rose above
   the limit (§10 Retention gate) publishes nothing and every trained model
   stays as it was; like a cancelled run, it is shown as
   information, not as an error. The same outcome goes to
   `training\outcome.json` and to `GET /v1/training/status`. After a published
   run the app loads the new model at once; that load ends on the outcome
   sentence, not on a bare "Ready".

Console screenshots of the phases, a cancelled run and the LAN status
(2026-11-30, MSIX 1.12.0.3100 and 1.12.0.3111):
[evidence/2026-11-30-inapp-train-progress-gui](research/evidence/2026-11-30-inapp-train-progress-gui/README.md). 5. On success, the run is published as a trained model of its own (#1076),
apart from the downloads (`trained_model.h`). Its id comes from
`personalize_target`: the name typed in Settings (**Name of the next trained
model**), made an id by `trained_id_from_name` and shown as typed, or
`personalized-<YYYYMMDD-HHMMSS>` (UTC) shown as "Personalized <date time> UTC"
when the box is empty. A name whose id is a catalogue or override id is
refused before the run starts; a name a trained model already has publishes
that model's next generation. `LocalState\trained\<id>\` holds `model.gguf`,
`provenance.json` and `.complete`, and Settings selects it. `merged.gguf` is
deleted once the copy is published, and `training\outcome.json` names the id
(`model`).

### Trained models are kept apart from the downloads

- **Where.** `LocalState\models\` holds only catalogue downloads and operator
  uploads. A model trained on the console lives in `LocalState\trained\<id>\`,
  and the operator's LocalState `manifest.json` override never names it.
- **What it was made from.** `provenance.json` records `id`,
  `display`, `base` (`id`: the catalogue id when the base was a catalogue
  model, else empty; `file`: the path the job read; `sha256`: the catalogue
  pin when known; `source`: where an uploaded base came from, as
  `training\base-f16.json` states it, or that nothing states it), `method`,
  `created` (UTC), `samples`, the retention readings and `model_bytes`. A
  merged model is schema 1. Schema 2 adds `adapter`
  (`{"file": "adapter.gguf", "scale": …}`), below.
- **A LoRA adapter as a trained model.** `trained\<id>\` holds `adapter.gguf`
  instead of `model.gguf`, and its provenance names the catalogue GGUF the
  adapter was trained on (`base.id`, required). It has no weights of its own:
  `session_spec.h` loads the base's file from `models\<base>\`
  (`CatalogueLoad::base`) and applies the adapter from the trained directory
  at the provenance's scale. It inherits n_ctx, GPU layers and headroom from
  the base entry, because the base file is what loads. It is listed only when
  its base is a catalogue GGUF entry, served over the LAN only once the base
  is downloaded, and selecting it in the app downloads the base like any
  catalogue model. Adapters come from the host lane
  (`training/host/trained_provenance.py model --adapter --base-id <id>`, then
  an upload); `publish_trained_model` publishes merged weights only.
- **How it is listed.** `LoadModelManifest` appends one entry per complete
  trained model (origin `trained`, with its base). A merged model inherits
  role and sampling from a catalogue base, never n_ctx, GPU layers or LoRA,
  which were measured for the base file. A trained id never shadows a
  catalogue or override id. `GET /v1/models` reports `origin` for every model
  and a `trained` object for a trained one (with `adapter`).
  `GET /v1/training/status` adds `model`: the one the last run published.
  Settings marks it "trained from <base>" and lists every trained model.
- **What a base can be.** `ResolvePersonalizeBase` takes the uploaded
  `training\base-f16.gguf`, or a downloaded catalogue GGUF of a known shape.
  It never takes a trained model or an operator entry, whose own origin would
  be lost.
- **Publication.** It stages weights, provenance and marker under the model
  writer permit and swaps them through a rollback journal in the model's
  directory. Startup finishes or rolls back an interrupted publication before
  constructing the GUI or LAN controller. A failed publication leaves training
  and publication as distinct outcomes in the UI.
- **Cleanup.** A directory left empty (files deleted over the Device Portal,
  which does not remove directories) is dropped at the next startup.
- **Older builds.** They published `LocalState\models\personalized` plus a
  `personalized` entry in the operator's `manifest.json`. At startup such a
  model moves to `trained\personalized` with a provenance that says its base
  was not recorded, and the override entry is dropped
  (`migrate_legacy_personalized`).

### Code map

| Piece                                            | Location                                                                 |
| ------------------------------------------------ | ------------------------------------------------------------------------ |
| Job builder / filter / sample count / provenance | `include/xllama/personalize.h`, `src/bridge/personalize.cpp`             |
| Trained models: layout, provenance, publication  | `include/xllama/trained_model.h`, `src/bridge/trained_model.cpp`         |
| Shared runner (localize paths, `progress.json`)  | `uwp/inference-bridge.cpp` → `run_train_job_localized`                   |
| Headless still uses `train.flag`                 | `run_train()` → same runner → `result.done`                              |
| UI + publish                                     | `MainPageController::StartPersonalizeTrain` / `PublishPersonalizedModel` |
| Autopilot                                        | `start_train`, `train_status`                                            |
| Console gate                                     | `scripts/validate-console-training.sh inapp-train`                       |
| Host tests                                       | `tests/test_personalize.cpp`, `tests/test_trained_model.cpp`             |

### Base model preflight

Resolve order (`ResolvePersonalizeBase`):

1. `LocalState\training\base-f16.gguf` (same path as the device-train harness)
2. Current model if it is a downloaded catalogue model (origin `catalogue`),
   `kind=gguf`, provisioned, and `guess_last_block_from_model_id` knows the
   layer count (SmolLM2 family)
3. Any other such catalogue GGUF

A trained model or an operator entry is never a base.

Last-block `param_filter` matches the pin rules (no `attn_k`/`attn_v`); see
`last_block_param_filter` and `device_train_unsupported_reason`.

### LAN surface (#118)

| Method | Path                     | Role                                                                        |
| ------ | ------------------------ | --------------------------------------------------------------------------- |
| `POST` | `/v1/preferences`        | Same validation as UI rate → `samples.jsonl`                                |
| `GET`  | `/v1/training/status`    | `result.done`, `progress.json`, last run's `result.json` and model, samples |
| `POST` | `/v1/images/generations` | SD-Turbo parity with Image dialog (not training, same API pass)             |

Protocol SSOT: [api-endpoint.md](api-endpoint.md).

## 12. See also

- [architecture.md](architecture.md) — dual pillar map
- [using-the-app.md](using-the-app.md) — Settings personalize UI
- [api-endpoint.md](api-endpoint.md) — LAN prefs / training status
- [uwp-constraints.md](uwp-constraints.md) §13
- [training/README.md](../training/README.md)
- [ROADMAP.md](../ROADMAP.md) Phases 8–11; FloppyLM experimentation
- [floppylm.md](floppylm.md) — FloppyLM is not an xllama engine (closed here 2026-10-01)
