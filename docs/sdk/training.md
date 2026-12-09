# Training API

## `xllama::TrainingJob`

Configuration for on-device fine-tuning. Defined in `training_params.h`.

```cpp
struct TrainingJob {
    int schema_version = 1;
    std::string name;
    TrainMethod method = TrainMethod::LoraPeft;
    TrainDevice device = TrainDevice::Host;
    std::string base_model;
    std::string dataset_path;
    std::string out_dir;
    int lora_rank = 8;
    int lora_alpha = 16;
    int steps = 120;
    int seed = 42;
    float learning_rate = 2e-4f;
    bool tool_samples = false;
    std::string eval_prompt;
    std::string eval_expect_contains;
    double max_retention_loss_increase = 0.0;
    bool do_merge = true;
    bool do_quantize = false;
    bool gui_samples_only = false;
    std::vector<std::string> param_filter;
    int n_ctx_train = 256;
    int epochs = 1;
    int checkpoint_every = 0;
    double holdout_fraction = 0.0;
    double min_heldout_loss_decrease = 0.0;
    int early_stop_patience = 0;
};
```

- `tool_samples` (`"dataset_format": "tool_samples"`) marks a host PEFT job
  whose dataset is tool-calling samples: the runner renders them with
  `--render-train-samples` on the served GGUF and trains on the assistant turn
  only, for `epochs` passes. It is refused on any other method or device, and
  it is the only `lora_peft` job that takes `holdout_fraction`
  ([Tool-calling samples](../../training/README.md#tool-calling-samples)).
- `n_ctx_train` must be a multiple of 256 in [256, 4096]. llama.cpp rounds the
  training context up to a multiple of 256, so `validate_training_job` refuses
  any other value.
- `gui_samples_only` makes the device lane train only on dataset lines whose
  origin is the pad (`preference_capture.h`). Lines sent over the LAN, lines
  with no origin and a plain-text dataset give nothing, and a job left with no
  sample fails. The in-app flow sets it unless the user opted in to LAN samples.
- `max_retention_loss_increase` is the retention gate of the device lane: the
  largest accepted rise, in nats per token, of the loss on text the base model
  generated before training. `0` turns the gate off. A run above it fails and
  writes no `merged.gguf` ([Retention gate](../training-architecture.md#retention-gate)).
- `holdout_fraction` (0 to 0.5) holds samples out of training, chosen by the
  SHA-256 of each rendered sample; their loss is read before training and after
  each epoch. `early_stop_patience` stops after that many epochs without a lower
  held-out loss and exports the best epoch's weights; `min_heldout_loss_decrease`
  fails a run that does not lower the held-out loss by that much. Both need
  `holdout_fraction > 0`
  ([Held-out learning reading](../training-architecture.md#held-out-learning-reading-early-stopping-and-the-learning-gate)).

## `xllama::TrainingResult`

```cpp
struct TrainingResult {
    bool success = false;
    std::vector<TrainStage> stages_completed;
    std::string adapter_path;
    std::string merged_gguf_path;
    std::string error_msg;
    bool aborted = false;
    double last_loss = 0.0;
    double wall_seconds = 0.0;
    std::size_t peak_ws_mb = 0;
    double retention_loss_base = 0.0;
    double retention_loss_trained = 0.0;
    TrainDatasetStats dataset;
    double heldout_loss_base = 0.0;
    double heldout_loss_trained = 0.0;
    std::vector<double> heldout_loss_by_epoch;
    int best_epoch = 0;
    int epochs_run = 0;
};
```

`aborted` is true when the caller's abort flag stopped the run; `success` is
false then, and the run is a cancellation, not a failure of the job.
`dataset` (`TrainDatasetStats`) is what a device run read and trained on: the
SHA-256 and size of the dataset bytes, and how many samples were read, skipped
(dislike, origin), dropped as duplicates, refused for control tokens, used and
held out. The `heldout_*` readings, `best_epoch` (0 = the base) and `epochs_run`
are filled when the job holds samples out.

## `xllama::DeviceTrainProgress`

Progress snapshot delivered from the training loop.

```cpp
struct DeviceTrainProgress {
    TrainStage stage = TrainStage::Prepare;
    int epoch = 0;
    int epochs = 0;
    int64_t ibatch = 0;
    int64_t ibatch_max = 0;
    double loss = 0.0;
    double elapsed_s = 0.0;
    double train_started_s = 0.0;
    double retention_base = 0.0;
    double retention_trained = 0.0;
};
```

One snapshot arrives when each stage starts and one per optimizer batch in the
train stage. `elapsed_s` counts from the start of the job; `train_started_s` is
its value when the train stage began, so a caller can pace the train stage on
its own. The retention readings are 0 until they are known.

## Training Functions

```cpp
// Validate a TrainingJob.
bool validate_training_job(const TrainingJob& job, std::string* err = nullptr);

// Parse a TrainingJob from JSON.
bool parse_training_job_json(const std::string& json, TrainingJob& out,
                             std::string* err = nullptr);

// Load a TrainingJob from disk.
bool load_training_job_file(const std::string& path, TrainingJob& out,
                            std::string* err = nullptr);

// Run the in-process pipeline (PartialFt method only).
TrainingResult run_device_train_job(const TrainingJob& job,
                                    const DeviceTrainCallbacks& cb = {});

// Empty when the trained loss is within max_increase of the base loss, else
// the reason the job fails (a non-finite reading fails).
std::string device_train_retention_failure(double loss_base, double loss_trained,
                                           double max_increase);

// Capability matrix.
size_t training_capabilities(const TrainingCapabilityInfo** out);
bool training_capability_available(TrainingCapability c);
const TrainingCapabilityInfo* training_capability_info(TrainingCapability c);
```

## Training Methods

| Method           | Description                                        |
| ---------------- | -------------------------------------------------- |
| `LoraPeft`       | PEFT LoRA via host Python pipeline                 |
| `PartialFt`      | In-process ggml-opt partial fine-tune (Lane B)     |
| `FullFtReserved` | Reserved — full fine-tune not supported in-process |

## Training Devices

| Device   | Description                                                        |
| -------- | ------------------------------------------------------------------ |
| `Host`   | Linux/desktop — PEFT pipeline or in-process engine                 |
| `Device` | Xbox/UWP — in-process ggml-opt engine (XLLAMA_DEVICE_TRAIN builds) |

## Pipeline Stages

`Prepare` → `RetentionBase` → `Train` → `RetentionCheck` → `ExportAdapter` → `Merge` → `Evaluate` → `Publish`

`RetentionBase` and `RetentionCheck` run, and are listed in
`TrainingResult::stages_completed`, only when the job sets the retention gate.
