// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Training pillar contracts (exploration). Parallel to InferenceParams —
// never mixed into Session / GenerateParams.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xllama {

// How weights are updated. LoraPeft = host PEFT pipeline; PartialFt = the
// in-process ggml-opt engine (Lane B) training a name-filtered tensor subset.
enum class TrainMethod {
    LoraPeft,       // PEFT LoRA (host Python; first exploration backend)
    PartialFt,      // in-process ggml-opt partial fine-tune (device lane engine)
    FullFtReserved, // reserved — full fine-tune not supported in-process
};

// Where the train loop runs.
enum class TrainDevice {
    Host,   // Linux/desktop — PEFT pipeline, or the in-process engine for dev
    Device, // Xbox/UWP — in-process ggml-opt engine (XLLAMA_DEVICE_TRAIN builds)
};

// Ordered pipeline stages shared by host runner + docs.
enum class TrainStage {
    Prepare,
    RetentionBase, // retention gate: reference text and the loss before training
    Train,
    RetentionCheck, // retention gate: the loss after training, against the limit
    ExportAdapter,
    Merge,
    Evaluate,
    Publish,
};

// On-disk adapter / merge product.
enum class AdapterFormat {
    PeftDir,    // adapter_config.json + adapter_model.safetensors
    GgufLora,   // convert_lora_to_gguf output
    MergedGguf, // llama-export-lora product (loadable by Session)
};

// RE-backed capability matrix (see docs/training-architecture.md).
// available=true only when implementable in the current product path.
enum class TrainingCapability {
    HostPeftLora,               // training/host PEFT — available
    HostMergeGguf,              // llama-export-lora — available
    HostEvaluateMarker,         // xllama-cli A/B — available
    RuntimeLoraLoadLlama,       // llama_set_adapters_lora — available
    RuntimeAdapterLoadOrtGenAI, // OgaLoadAdapter — designed; DML blocked on pin
    DeviceOrtOnDeviceTraining,  // ORT ODT package — research
    DeviceLlamaFinetune,        // llama-finetune full FT — rejected (RAM class)
    DeviceGgmlPartialFt,        // in-process ggml-opt partial FT — available when
                                // XLLAMA_DEVICE_TRAIN is on (Lane B gates PASS), else designed
    DevicePreferenceCapture,    // LocalState JSONL — available
};

// One row of the static capability table.
struct TrainingCapabilityInfo {
    TrainingCapability id = TrainingCapability::HostPeftLora;
    bool available = false;  // true => product can use it today
    const char* status = ""; // available | experimental | designed | research | rejected
    const char* name = "";   // stable id string
    const char* reason = ""; // short RE-backed note
};

struct AdapterArtifact {
    std::string path;
    AdapterFormat format = AdapterFormat::PeftDir;
    std::string base_model_id;
};

// Declarative train job (job JSON maps 1:1 on the host runner).
// Upper bound on TrainingJob::epochs. A guard against a typo holding the one
// compute slot for days (the in-app recipe uses 8, the bundled jobs at most
// 12), not a measured quality limit.
inline constexpr int kMaxTrainEpochs = 100;
// Upper bound on TrainingJob::holdout_fraction: at least half of the samples
// train.
inline constexpr double kMaxHoldoutFraction = 0.5;

struct TrainingJob {
    int schema_version = 1;
    std::string name;
    TrainMethod method = TrainMethod::LoraPeft;
    TrainDevice device = TrainDevice::Host;

    std::string base_model;   // HF id or local snapshot path
    std::string dataset_path; // JSONL chat rows
    std::string out_dir;      // working dir for adapter / gguf / result.json

    // LoRA hyperparams (method == LoraPeft)
    int lora_rank = 8;
    int lora_alpha = 16;
    int steps = 120;
    int seed = 42;
    float learning_rate = 2e-4f;
    // A host PEFT job on `tool_samples` (train_render.h): each line is a
    // tool-calling sample the runner renders through the base's own GGUF
    // template and tokenizer, and the trainer learns on the assistant turn
    // only, for `epochs` passes. Unset: chat lines trained for `steps`.
    bool tool_samples = false;

    // Evaluate stage (optional marker A/B)
    std::string eval_prompt;
    std::string eval_expect_contains;

    // Retention gate (device lane): largest accepted rise, in nats per token, of
    // the loss on text the base model generated before training. 0 = no gate.
    double max_retention_loss_increase = 0.0;

    bool do_merge = true;
    bool do_quantize = false;

    // Device lane (method == PartialFt, in-process ggml-opt engine).
    // Tensor-name substring patterns selecting the trainable subset. The current
    // llama.cpp pin supports the last block plus output/output_norm, excluding
    // K/V projections; see device_train_unsupported_reason(). Non-f32 matches
    // are upcast to f32 (llama_opt trains f32 params only).
    // Train only on dataset lines whose origin is the pad (preference_capture.h);
    // lines from the LAN route, and lines with no origin, are skipped.
    bool gui_samples_only = false;

    std::vector<std::string> param_filter;
    int n_ctx_train = 256;    // train context (= n_batch), a multiple of 256
    int epochs = 1;           // full passes over the dataset, in [1, kMaxTrainEpochs]
    int checkpoint_every = 0; // save a checkpoint GGUF every N epochs (0 = off)

    // Held-out learning reading (PartialFt, and LoraPeft on tool_samples). A
    // share of the samples,
    // chosen by the SHA-256 of each rendered sample (so a sample is held out in
    // every run, whatever the file order), is never trained on; the loss on it
    // is read before training and after each epoch. 0 = off, at most
    // kMaxHoldoutFraction.
    double holdout_fraction = 0.0;
    // Learning gate: the job fails, and writes no merged.gguf, when the
    // held-out loss of the exported weights is not at least this many nats per
    // token below the base's. 0 = no gate. Needs holdout_fraction > 0.
    double min_heldout_loss_decrease = 0.0;
    // Early stopping: stop after this many epochs without a lower held-out
    // loss, and export the weights of the epoch with the lowest one (the base's
    // when no epoch beat it). 0 = off. Needs holdout_fraction > 0.
    int early_stop_patience = 0;
};

// Upper bound on the dataset file a device run reads (it is read into memory
// once, hashed and parsed from that copy). A guard on memory, not a measured
// limit: 32 MiB is tens of thousands of chat samples.
inline constexpr std::uint64_t kMaxTrainDatasetBytes = 32ull << 20;

// What a device run read and trained on (the Lane B engine fills it).
struct TrainDatasetStats {
    std::string sha256;             // of the exact bytes the run read
    std::uint64_t bytes = 0;        // size of those bytes
    int samples_read = 0;           // JSONL samples, or plain-text lines
    int skipped_dislike = 0;        // label dislike: not a language-model target
    int skipped_origin = 0;         // gui_samples_only and not rated on the pad
    int duplicates_dropped = 0;     // a document identical to an earlier one
    int refused_control_tokens = 0; // a message tokenizes to a control token
    int samples_used = 0;           // documents the run trained on
    int samples_heldout = 0;        // documents held out for the learning reading
    std::int64_t tokens = 0;        // their tokens, before tiling to the window floor
};

struct TrainingResult {
    bool success = false;
    std::vector<TrainStage> stages_completed;
    std::string adapter_path;
    std::string merged_gguf_path;
    std::string error_msg;
    bool aborted = false; // the caller's abort flag stopped the run; not a failure of the job
    // Optional metrics (the host runner and the Lane B engine fill these;
    // pure validation leaves them empty)
    double last_loss = 0.0;
    double wall_seconds = 0.0;
    std::size_t peak_ws_mb = 0;
    // Retention gate readings (nats per token); both 0 when the gate is off.
    double retention_loss_base = 0.0;
    double retention_loss_trained = 0.0;
    TrainDatasetStats dataset; // empty sha256 when the run never read its dataset
    // Held-out readings (nats per token); empty and 0 when no sample was held out.
    double heldout_loss_base = 0.0;    // before the first epoch
    double heldout_loss_trained = 0.0; // of the exported weights
    std::vector<double> heldout_loss_by_epoch;
    int best_epoch = 0; // epoch of the lowest held-out loss; 0 = the base
    int epochs_run = 0; // epochs completed (fewer than job.epochs after an early stop)
};

} // namespace xllama
