# Training pillar (exploration)

xllama is dual-pillar: **inference** (`Session`) and **training** (this tree).
Training produces artefacts that inference already loads (merged GGUF). The
UWP chat path stays forward-only.

**Architecture SSOT (reverse engineering + capability matrix):**
[`docs/training-architecture.md`](../docs/training-architecture.md).

```
TrainingJob (JSON) ──► host PEFT LoRA ──► adapter ──► merge GGUF
                                                      │
                                                      ▼
                                              xllama::Session / xllama-cli
```

## Layout

| Path                    | Role                                                      |
| ----------------------- | --------------------------------------------------------- |
| `jobs/*.json`           | Declarative train jobs (schema validated by C++)          |
| `datasets/`             | JSONL chat datasets                                       |
| `host/train_lora.py`    | PEFT LoRA trainer (qualified CPU host profile)            |
| `host/run_job.sh`       | Stage runner: prepare → train → export → merge → evaluate |
| `host/requirements.txt` | Python deps for host backend                              |
| `out/`                  | Working artefacts (gitignored)                            |

C++ contracts: `include/xllama/training_params.h`, `include/xllama/training.h`
(`validate_training_job`, `load_training_job_file`, stage/device names);
Lane B engine: `include/xllama/device_train.h` (`run_device_train_job`);
Phase 11 in-app helpers: `include/xllama/personalize.h` (job builder, filters,
sample count, provenance — host-tested in `tests/test_personalize.cpp`);
trained models kept apart from the downloads: `include/xllama/trained_model.h`
(`tests/test_trained_model.cpp`).

## Quick start

The host PEFT trainer loads tokenizer and model classes built into Transformers
with `trust_remote_code=False`, for both Hub IDs and local snapshots. The
included PEFT recipes use SmolLM2 (the built-in Llama architecture). Models that
require custom Python code fail closed; the trainer has no execution opt-in.
Supporting such a model requires a separate reviewed workflow with an immutable
code revision. This loading policy does not establish dependency security or
training and inference parity.

The host runner uses a dedicated Python 3.12 CPU environment at
`training/host/.venv-cpu312`, created and synchronized with `uv`. Install `uv`
with its official installer before running the pipeline. The old `.venv` is
left untouched. `XLLAMA_TRAIN_VENV` can select another dedicated environment;
the runner rejects system-package inheritance and a different Python minor.
Each train/conversion entry synchronizes the complete
`host/requirements-cpu-py312.lock` with mandatory hashes and the CPU Torch
index. Extra packages in that dedicated environment are removed by sync.
A GPU profile requires separate qualification; this path never inherits a
workstation's Torch or falls back to an unpinned install. The deprecated
`lora-spike` shim delegates to this same runner.

`host/requirements.txt` owns direct pins; the lock owns the resolved transitive
graph. Update them as one set after isolated installation, security review,
first-party training, merge/GGUF and inference checks. Qualification and its
remaining device/security scope are tracked in
[#405](https://github.com/gianlucamazza/xllama/issues/405) and
[ADR 0009](../docs/adr/0009-isolated-host-training-toolchain.md).
Dependabot monitoring remains separate from remediation evidence. The direct
Torch pin names the base release for advisory monitoring; the lock selects the
CPU build. The [dated qualification receipt](host/qualification-2026-11-08.json)
binds the official CPU wheel, installed payload hashes and upstream release
commit to the separate base-release advisory query. The scanner's raw skip of
the local `+cpu` version remains recorded; this is bounded known-advisory
coverage, not whole-binary security certification.

The current lock is the one of
[`host/qualification-2026-12-22.json`](host/qualification-2026-12-22.json):
transformers 5.27, PEFT 0.22 and huggingface-hub 2.x, with the same Torch wheel.
transformers now requires the `kernels` package, which can fetch and run code
from the Hub. `run_job.sh` sets `USE_HUB_KERNELS=NO`; set it too when you run
`train_lora.py` directly.

From the **repo root**:

```bash
# Validate job only (no train)
./build/linux-release/bin/xllama-cli --validate-train-job training/jobs/smollm2-360m-marker.json

# Full host pipeline (or via CLI)
./training/host/run_job.sh training/jobs/smollm2-360m-marker.json
# equivalent:
./build/linux-release/bin/xllama-cli --train-job training/jobs/smollm2-360m-marker.json
```

Reuse prior adapter/merge:

```bash
SKIP_TRAIN=1 SKIP_CONVERT=1 ./training/host/run_job.sh training/jobs/smollm2-360m-marker.json
```

Lane B engine on the host (same in-process code path as the console; no Python).
On the laptop, prefix long runs with `bg` so they land in `background.slice` instead of the
desktop tier — hours of full-weight training trip the EC skin-temp cap (PL1 8W, 400 MHz)
and degrade the whole machine:

```bash
bg ./build/linux-test/bin/xllama-cli --train-job training/jobs/smollm2-360m-marker-partialft.json
```

## Tool-calling samples

`xllama-cli -m <model.gguf> --render-train-samples <samples.jsonl>` writes, for
each sample (OpenAI `messages` with `tool_calls` and tool results, `tools`,
ending on the assistant turn to learn), the request prompt exactly as a tool
proposal renders it, the target turn, the token ids and `n_prompt`, the
number of those ids that are the prompt's (`include/xllama/train_render.h`).
The template and tokenizer are the GGUF's own, so a trainer that masks the
first `n_prompt` ids learns on what the console serves, not on a Python
re-render of it (#1173).

A job with `"dataset_format": "tool_samples"` (`lora_peft`, host) runs that
render itself and trains on it:

- `SERVED_GGUF=<file>` names the GGUF the console serves, whose template and
  tokenizer render the samples;
- `base_revision` and `base_subfolder` pin the HF weights that GGUF was made
  from (`BASE_DIR=<dir>` points at a local copy instead of the cache);
- `train_lora.py --rendered` masks the prompt ids out of the loss and runs
  `lora.epochs` passes on `lora.target_modules`, with `holdout_fraction`,
  `early_stop_patience` and `min_heldout_loss_decrease` read on a held-out
  share chosen by each sample's token ids (`metrics.json`);
- every `lora.checkpoint_steps` optimizer steps, and after each held-out
  reading, `adapter/trainer_state/checkpoint-<step>/` keeps the adapter, the
  optimizer, the scheduler, the RNG state and the held-out tracker (best
  epoch, patience). `RESUME=1` continues an interrupted run from its last
  complete checkpoint, on the same batches. The trainer refuses a resume
  whose data or settings differ from the run's (`adapter/run.json`), and a
  fresh start over an unfinished run. A checkpoint cut short has no
  `trainer_state.json`; it is skipped and removed. The adapter exported is the
  best epoch's (`adapter/best/`), not the last one's;
- `merge: false` exports the adapter only, as
  `trained/<name>/adapter.gguf` with a provenance on `base_id`, the catalogue
  model it loads on (#1076).

```bash
SERVED_GGUF=…/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf \
  ./training/host/run_job.sh training/jobs/lfm25-1.2b-tools-it.json
```

That job's adapter was measured on the console against the bare
`lfm25-1.2b-instruct` and ruled out: no gain beyond noise on Italian tool
calls, and abstention broken with no tools
([receipts](../bench/results/2026-12-09-lfm25-tools-it-lora/README.md)).

A second run, `training/jobs/lfm25-1.2b-tools-it2.json`, added replies after a
tool result and plain-chat abstention. It fixed both weak points and gained
beyond noise on every suite, but it was not adopted: it pulls requests toward the
tools its gold calls used, and eight cases broke systematically
([receipts](../bench/results/2026-12-09-lfm25-tools-it2-lora/README.md)).

## Stages

| Stage          | Host status                                                                                 |
| -------------- | ------------------------------------------------------------------------------------------- |
| prepare        | resolve HF snapshot + dataset                                                               |
| train          | PEFT LoRA (`train_lora.py`)                                                                 |
| export_adapter | `convert_hf_to_gguf` + `convert_lora_to_gguf`                                               |
| merge          | `llama-export-lora` → plain GGUF                                                            |
| evaluate       | A/B `xllama-cli --chat --greedy` vs marker                                                  |
| publish        | emit `manifest.override.json` after successful merge/evaluation; device upload stays manual |

## Capabilities

```bash
./build/linux-release/bin/xllama-cli --training-capabilities
./scripts/re-training-stack.sh
```

| Lane              | Today                                                                           |
| ----------------- | ------------------------------------------------------------------------------- |
| Host PEFT + merge | **available**                                                                   |
| Device partial FT | **available** in `XLLAMA_DEVICE_TRAIN` builds; host + console marker gates PASS |
| Serve merged GGUF | **available**                                                                   |

## Device partial fine-tuning (available)

`method: "partial_ft"` uses the in-process ggml-opt engine on Linux and on
llamacpp/unified UWP builds. The current llama.cpp pin only supports selected
last-block Q/output/FFN/norm tensors plus output/output_norm; K/V projections,
earlier blocks, embeddings and rope frequencies fail validation before training.
Full `llama-finetune` and ORT ODT remain rejected.

### Console paths

| Path                  | How                                                            | When to use                                       |
| --------------------- | -------------------------------------------------------------- | ------------------------------------------------- |
| **In-app (Phase 11)** | Settings → **Train on my feedback** after Like/Correct samples | End-user personalize; needs base GGUF (see below) |
| **Headless harness**  | `train.flag` + `training/job.json`                             | CI / `validate-console-training.sh device-train`  |

```bash
./scripts/validate-console-training.sh device-train   # headless, retention gate set
./scripts/validate-console-training.sh inapp-train    # in-app flow through autopilot
```

**In-app base preflight:** place `LocalState\training\base-f16.gguf` (same ~720 MB
f16 GGUF the harness uploads), **or** provision a SmolLM2 GGUF catalogue entry
whose last-block index is known (`guess_last_block_from_model_id`). Samples live
at `LocalState\training\samples.jsonl`. On success the app publishes the run
as a trained model of its own, `trained\<id>\` (`model.gguf`,
`provenance.json`, `.complete`): the name given in Settings, or
`personalized-<YYYYMMDD-HHMMSS>`. It is apart from the downloaded models and
outside the operator's manifest override.

**Runtime LoRA as a trained model:** an adapter trained on the host against a
catalogue GGUF's Hugging Face weights goes to `trained\<id>\adapter.gguf` with
`provenance.json` from `host/trained_provenance.py model --adapter --base-id
<catalogue id>` and `.complete`; the app loads it on the downloaded base. The
`lora-rt` gate does this with `jobs/qwen25-coder-0.5b-marker.json`, through
`scripts/console-install-adapter.sh install <dir>` (`<dir>` holds
`adapter.gguf` and `provenance.json`). That script checks the base on the
console against its catalogue pin, refuses to replace a trained model already
there, and writes `.complete` last. `remove <id>` takes `.complete` off first. Put
`base-f16.json` (`{"source": "…"}`) next to an uploaded base so the
provenance says where the base came from.

**Sample origin:** each line of `samples.jsonl` says where it came from, `gui`
(the pad) or `lan` (`POST /v1/preferences`). The in-app job sets
`gui_samples_only`, so a run trains on pad samples only, unless the user turned
on LAN samples in Settings. A headless job trains on its whole dataset unless it
sets `gui_samples_only` itself.

**Retention gate:** a `partial_ft` job with `max_retention_loss_increase` above 0
fails, and writes no `merged.gguf`, when training raised the loss on text the
base model generated by more than that many nats per token. The in-app flow
always sets it. `result.json` records `retention_loss_base` and
`retention_loss_trained`. Mechanism:
[`docs/training-architecture.md` §10](../docs/training-architecture.md).

Architecture: [`docs/training-architecture.md` §11](../docs/training-architecture.md).
UI: [`docs/using-the-app.md`](../docs/using-the-app.md).

**Host and console marker gates both PASS** (2026-07-20): the greedy eval prompt
reproduces `XLLAMA-LORA-OK.` at loss ~0.47. The recipe that converges is LR
**2e-4** (5e-4 oscillated and under-converged on the marker), the short
`XLLAMA-LORA-OK.` target, and `checkpoint_every: 2` so a checkpoint can be
marker-tested to early-stop (converges by epoch 8). Console gate (MSIX
1.4.0.595): `result.json` wall 446 s, `peak_ws_mb` **1195** (< 3072 ceiling),
marker reproduced end-to-end. Trained weights from this lane are not published
as a product model — the marker is a canary, not a deliverable. See
[`docs/training-architecture.md`](../docs/training-architecture.md) and
[`docs/uwp-constraints.md`](../docs/uwp-constraints.md) §13.

## Hybrid ops (Phase 9 operator loop)

Rate turns on console → retrain on host → re-serve merged GGUF:

```bash
source ~/.config/xllama/xbox-env

# 1) Capture preferences from Like/Dislike/Correct in the UI, or via autopilot
./scripts/validate-console-training.sh rate

# 2) Pull samples + convert to train JSONL
./training/host/pull_console_samples.sh
# → training/out/console-samples/samples.jsonl
# → training/out/console-samples/samples.train.jsonl

# 3) Host train (short); skip marker A/B if samples are not the toy secret job
SKIP_AB=1 STEPS=80 ./training/host/run_job.sh training/jobs/from-console-samples.json

# 4) Optional: quantize + upload via serve harness or manual WDP
#    out dir: training/out/from-console-samples/
#    publish snippet: .../manifest.override.json
```

## Console validation

```bash
source ~/.config/xllama/xbox-env
# After reinstall: ./scripts/provision-models.sh --all-test
./scripts/validate-console.sh all             # shipping bar
./scripts/validate-console-training.sh serve  # merged finetuned GGUF
XLLAMA_TRAIN_FULL=1 ./scripts/validate-console-training.sh all
SKIP_UPLOAD=1 ./scripts/validate-console-training.sh serve
```

## Verified

| Date       | Job / gate                                                                         | Result                                                                                                |
| ---------- | ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| 2026-07-17 | host marker PEFT                                                                   | **PASS**                                                                                              |
| 2026-07-17 | host runtime `--lora`                                                              | **PASS** (matches merge)                                                                              |
| 2026-07-17 | console `validate-console.sh gguf`                                                 | **PASS**                                                                                              |
| 2026-07-17 | console `validate-console-training.sh serve` (Q4 merged)                           | **PASS** (marker in chat)                                                                             |
| 2026-07-17 | MSIX **1.2.0.546** `rate`                                                          | **PASS** (samples.jsonl like)                                                                         |
| 2026-07-17 | MSIX **1.2.0.546** `lora-rt`                                                       | **PASS** (runtime LoRA applied; fix `model.gguf` prefer)                                              |
| 2026-07-17 | `validate-console.sh all` on 1.2.0.546 (after `provision-models.sh sd-turbo-fp16`) | **ALL PASS** (routing + GGUF + TAESD 602 ms; `all` now also runs the settings gate, added 2026-07-21) |
| 2026-07-17 | Phase 8 exploration                                                                | **FROZEN complete** (see `docs/training-architecture.md` exit criteria)                               |

## Compat

`scripts/lora-spike/` is a thin shim that forwards to this module.
