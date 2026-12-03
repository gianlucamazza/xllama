// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Lane B — in-process partial fine-tune engine (ggml-opt / llama_opt).
// Runs the whole pipeline on the device that hosts the process (Xbox UWP or
// Linux dev host): prepare (selective f32 upcast + dataset) → train
// (llama_opt_epoch over a name-filtered trainable subset) → export (merged
// GGUF via llama_model_save_to_file) → evaluate (marker A/B in-process).
// The engine is active only when XLLAMA_DEVICE_TRAIN=1; other builds expose a
// clean unsupported-result stub. Contract in training_params.h.
#pragma once

#include "xllama/training_params.h"

#include <atomic>
#include <functional>
#include <string>
#include <vector>

namespace xllama {

// Progress snapshot delivered from the run: one when each stage starts
// (prepare, retention_base, train, retention_check, export_adapter, evaluate;
// the retention stages only with the gate on) and one per optimizer batch.
struct DeviceTrainProgress {
    TrainStage stage = TrainStage::Prepare;
    int epoch = 0; // 1-based once training starts
    int epochs = 0;
    int64_t ibatch = 0; // batches done in this epoch
    int64_t ibatch_max = 0;
    double loss = 0.0;            // mean train loss of the current result window
    double elapsed_s = 0.0;       // since the job started
    double train_started_s = 0.0; // elapsed_s when the train stage started; 0 before it
    double retention_base = 0.0;  // retention readings once known, else 0
    double retention_trained = 0.0;
};

struct DeviceTrainCallbacks {
    std::function<void(const DeviceTrainProgress&)> on_progress; // optional
    std::function<void(const std::string&)> on_status;           // optional log line sink
    // Cooperative stop. Checked at every stage boundary, after each epoch and
    // before the export, and polled by the CPU backend between the graph nodes
    // of an epoch (llama_set_abort_callback), so a stop does not wait for the
    // epoch to end. A stop seen before the export writes no merged.gguf and
    // no checkpoint; the result has aborted set, and result.json is written.
    std::atomic<bool>* abort_flag = nullptr;
};

// Run the full in-process pipeline for a validated PartialFt job.
// - job.base_model: path to a GGUF file (or a directory containing one).
// - job.dataset_path: preference-samples JSONL ({"label","messages":[...]})
//   or plain text; "dislike" samples are skipped.
// - job.out_dir: receives merged.gguf, optional checkpoint-epochN.gguf and
//   result.json. The f32 working copy of the base (train-base-f32.gguf, as
//   large as the model) is there only until the model is loaded.
// - job.max_retention_loss_increase > 0: the job fails, and writes no
//   merged.gguf, when training raised the retention loss by more than that.
// - job.holdout_fraction > 0: the held-out documents (device_train_is_heldout)
//   are not trained on; their loss is read before training and after each
//   epoch. job.early_stop_patience and job.min_heldout_loss_decrease act on it.
// Not concurrency-safe: one run per process at a time (static progress
// trampoline — ggml_opt_epoch_callback has no userdata).
TrainingResult run_device_train_job(const TrainingJob& job, const DeviceTrainCallbacks& cb = {});

// Retention gate. Before training, the base model answers these fixed prompts
// with a fixed seed; the mean next-token loss on that text is read before the
// first epoch and after the last one. The text is the base model's own, so the
// rise measures how far training moved the model away from what it was.
inline constexpr const char* kRetentionPrompts[] = {
    "Explain what a computer program is.",
    "Describe a walk through a forest in autumn.",
    "Give three tips for cooking pasta.",
    "What causes the seasons on Earth?",
    "Write a short note thanking a friend for a gift.",
    "How does a bicycle stay upright?",
};
inline constexpr int kRetentionPredictTokens = 128;
inline constexpr unsigned kRetentionSeed = 1234;

// Empty when the trained loss is within max_increase of the base loss, else the
// reason the job fails. A non-finite reading fails. Exposed for unit tests.
std::string device_train_retention_failure(double loss_base, double loss_trained,
                                           double max_increase);

// Learning gate. Empty when the held-out loss of the exported weights is at
// least min_decrease below the base's, else the reason the job fails. A
// non-finite reading fails. Exposed for unit tests.
std::string device_train_learning_failure(double loss_base, double loss_trained,
                                          double min_decrease);

// True when a rendered training document is held out at this fraction: the
// first 64 bits of its SHA-256, as a number in [0, 1), fall below fraction.
// The choice depends on the document alone, so it is the same in every run.
// Exposed for unit tests.
bool device_train_is_heldout(const std::string& document_text, double fraction);

// Substring match of a tensor name against job.param_filter patterns.
// Exposed for unit tests.
bool device_train_tensor_matches(const std::string& tensor_name,
                                 const std::vector<std::string>& patterns);

// Filter rule: tensors of the LAST transformer block (except attn_k/attn_v)
// plus post-block tensors (output_norm, output). Embeddings and rope
// frequencies are not optimizer parameters. The rule dates from pins where no
// gradient crossed a KV-cache write (an abort on b10025; a truncated gradient
// on v0.6.0 with n_ubatch < n_ctx). With the engine's n_ubatch == n_ctx on
// v0.8.0 the gradient of dense attention reaches every block (a CI
// finite-difference check); the rule stays until the quality of a wider
// filter is measured (docs/training-architecture.md). Hybrid and recurrent
// models (LFM2/LFM2.5) are refused before prepare: llama.cpp aborts on them.
// Returns an empty string when the tensor is trainable-safe, else
// a human-readable reason. last_block = n_layer - 1. Exposed for unit tests.
std::string device_train_unsupported_reason(const std::string& tensor_name, int last_block);

// One training document: the rendered text, and the message texts it was
// rendered from (the engine refuses a document whose messages tokenize to a
// control token of the vocabulary).
struct TrainDocument {
    std::string text;
    std::vector<std::string> contents;
};

struct TrainDataset {
    std::vector<TrainDocument> documents;
    TrainDatasetStats stats; // sha256, bytes and counts; tokens and refusals come later
};

// Read a dataset file once (at most kMaxTrainDatasetBytes), hash those bytes
// (SHA-256) and build its documents from that copy, so the run trains on
// exactly what it hashed even if the file grows meanwhile. Documents are those
// of device_train_build_documents, with exact duplicates dropped and counted.
// False, with the reason in err, when the file cannot be read, is too large,
// holds a line parse_preference_sample refuses, or leaves no document.
bool device_train_read_dataset(const std::string& dataset_path, const std::string& model_id,
                               bool gui_samples_only, TrainDataset& out,
                               std::string* err = nullptr);

// Build the training documents from a dataset file: one per JSONL chat sample
// (parse_preference_sample, rendered with the base model's chat template), or
// one per non-blank line of a plain-text dataset. Each document is tokenized
// whole, so a template's newlines stay in it. model_id selects the chat
// template family. A line that parse_preference_sample refuses fails the whole
// dataset, with its line number in err. gui_samples_only skips every JSONL
// sample whose origin is not the pad; a plain-text dataset has no such sample.
// Exposed for unit tests.
std::vector<std::string> device_train_build_documents(const std::string& dataset_path,
                                                      const std::string& model_id,
                                                      bool gui_samples_only,
                                                      std::string* err = nullptr);

} // namespace xllama
