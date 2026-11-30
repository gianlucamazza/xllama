// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Phase 11 — pure helpers for the in-app personalization arc (#116).
// Job construction, last-block param filters, sample counting, and the
// LocalState manifest override JSON for serving merged.gguf. No WinRT.
#pragma once

#include "xllama/device_train.h"
#include "xllama/training_params.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace xllama {

// Catalogue / published model id for the personalized GGUF.
inline const char* kPersonalizedModelId = "personalized";
inline const char* kPersonalizedDisplay = "Personalized (from your feedback)";
inline const char* kPersonalizeDefaultDataset = "training/samples.jsonl";
inline const char* kPersonalizeDefaultOutDir = "training/out/personalized";
inline const char* kPersonalizeDefaultBase = "training/base-f16.gguf";
// In-app retention limit (TrainingJob::max_retention_loss_increase), nats per
// token; a run above it is not published. Set between the in-app recipe (rise up
// to 0.74) and the same jobs at ten times the learning rate (rise from 3.1), host
// runs on SmolLM2-360M: docs/training-architecture.md §10 Retention gate.
inline constexpr double kPersonalizeMaxRetentionLossIncrease = 1.5;

// Inputs for build_personalize_job. Paths may be LocalState-relative.
struct PersonalizeSpec {
    std::string base_model; // required: GGUF file or directory
    std::string dataset_path = kPersonalizeDefaultDataset;
    std::string out_dir = kPersonalizeDefaultOutDir;
    std::string name = "personalized";
    // Last transformer block index (n_layer - 1). -1 = guess from base_model id.
    int last_block = -1;
    int epochs = 8;
    float learning_rate = 2e-4f;
    int n_ctx_train = 256;
    // Optional marker eval (empty = skip).
    std::string eval_prompt;
    std::string eval_expect_contains;
    double max_retention_loss_increase = kPersonalizeMaxRetentionLossIncrease;
};

// Last-block partial_ft filter matching device_train_unsupported_reason rules:
// last block attn_q/attn_output/ffn_* + output_norm (no attn_k/attn_v).
std::vector<std::string> last_block_param_filter(int last_block);

// Guess last_block from a model path or catalogue id. Returns -1 if unknown.
// Known: smollm2-360* / smollm2*360* → 31; smollm2-1.7* → 23.
int guess_last_block_from_model_id(const std::string& model_id_or_path);

// Build a validated PartialFt + Device TrainingJob. On failure sets *err.
bool build_personalize_job(const PersonalizeSpec& spec, TrainingJob& out,
                           std::string* err = nullptr);

// Serialize a PartialFt job to a minimal JSON document (for training/job.json).
std::string format_personalize_job_json(const TrainingJob& job);

// LocalState manifest.json override body: models:[{name,display,kind:gguf,files}].
// approx_bytes may be 0.
std::string personalized_manifest_override_json(const std::string& model_id,
                                                const std::string& display, uint64_t approx_bytes);

// Atomically upsert the personalized entry while preserving other local overrides.
bool publish_personalized_manifest(const std::filesystem::path& path, uint64_t model_bytes,
                                   std::string* err);

// Recover an interrupted promotion before loading the local catalogue. The publisher
// holds the process model writer permit. Startup recovery runs before the GUI/API.
bool recover_personalized_publication(const std::filesystem::path& local, std::string* err);
bool publish_personalized_model(const std::filesystem::path& local,
                                const std::filesystem::path& merged, std::string* err);

// Count non-dislike preference lines in a samples.jsonl file (0 if missing/unreadable).
// Dislike rows are skipped by the engine; they do not count toward preflight.
int count_usable_preference_samples(const std::string& samples_path);

// Progress snapshot as one JSON object (for training/progress.json): stage,
// epoch, epochs, ibatch, ibatch_max, loss, fraction and elapsed_s.
std::string format_train_progress_json(const DeviceTrainProgress& p);

// --- What a run shows while it runs and when it ends (GUI and LAN) ---

// Share of the whole run that is done, in [0, 1], never decreasing along a
// run: prepare 5 %, retention base 10 %, train 70 % (by epoch and batch),
// retention check 10 %, export 5 %. A run without the gate skips its two
// shares.
double train_progress_fraction(const DeviceTrainProgress& p);

// One status line for a snapshot: the phase, and for the train stage epoch,
// batch and loss. Elapsed time is appended from one second on. Time left is
// shown once an epoch has finished, from the pace of the train stage alone.
std::string format_train_status(const DeviceTrainProgress& p);

enum class TrainOutcomeKind {
    Published,         // trained and published
    RetentionRejected, // the retention gate refused the model; the previous one stays
    Cancelled,         // the user stopped the run
    PublishFailed,     // trained, but the model could not be published
    Failed,            // any other failure
};

struct TrainOutcome {
    TrainOutcomeKind kind = TrainOutcomeKind::Failed;
    double retention_base = 0.0; // 0 when the gate was off or never read
    double retention_trained = 0.0;
    double retention_limit = 0.0;
    std::string reason; // Failed: the engine error; PublishFailed: the publish error
};

// Stable id of an outcome: published | retention_rejected | cancelled |
// publish_failed | failed.
const char* train_outcome_name(TrainOutcomeKind kind);

// Classify a finished run. `published` and `publish_error` describe the
// publication step, which only runs after a successful result.
TrainOutcome make_train_outcome(const TrainingResult& result, bool published,
                                const std::string& publish_error, double retention_limit);

// The sentence the user reads when the run ends.
std::string format_train_outcome(const TrainOutcome& outcome);

// The outcome as one JSON object (for training/outcome.json): outcome (the
// stable id) and message (the sentence).
std::string format_train_outcome_json(const TrainOutcome& outcome);

// --- What a run shows while it runs and when it ends (GUI and LAN) ---

// Share of the whole run that is done, in [0, 1], never decreasing along a
// run: prepare 5 %, retention base 10 %, train 70 % (by epoch and batch),
// retention check 10 %, export 5 %. A run without the gate skips its two
// shares.
double train_progress_fraction(const DeviceTrainProgress& p);

// One status line for a snapshot: the phase, and for the train stage epoch,
// batch and loss. Elapsed time is appended from one second on. Time left is
// shown once an epoch has finished, from the pace of the train stage alone.
std::string format_train_status(const DeviceTrainProgress& p);

enum class TrainOutcomeKind {
    Published,         // trained and published
    RetentionRejected, // the retention gate refused the model; the previous one stays
    Cancelled,         // the user stopped the run
    PublishFailed,     // trained, but the model could not be published
    Failed,            // any other failure
};

struct TrainOutcome {
    TrainOutcomeKind kind = TrainOutcomeKind::Failed;
    double retention_base = 0.0; // 0 when the gate was off or never read
    double retention_trained = 0.0;
    double retention_limit = 0.0;
    std::string reason; // Failed: the engine error; PublishFailed: the publish error
};

// Stable id of an outcome: published | retention_rejected | cancelled |
// publish_failed | failed.
const char* train_outcome_name(TrainOutcomeKind kind);

// Classify a finished run. `published` and `publish_error` describe the
// publication step, which only runs after a successful result.
TrainOutcome make_train_outcome(const TrainingResult& result, bool published,
                                const std::string& publish_error, double retention_limit);

// The sentence the user reads when the run ends.
std::string format_train_outcome(const TrainOutcome& outcome);

// Parse training/result.done content ("ok" / "fail" with optional trailing junk).
// Returns "ok", "fail", or "" if empty/unknown.
std::string parse_train_result_done(const std::string& content);

} // namespace xllama
