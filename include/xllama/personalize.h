// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Phase 11 — pure helpers for the in-app personalization arc (#116).
// Job construction, last-block param filters, sample counting, and the
// publication of the trained model (trained_model.h). No WinRT.
#pragma once

#include "xllama/device_train.h"
#include "xllama/trained_model.h"
#include "xllama/training_params.h"

#include <cstdint>
#include <ctime>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// The one id every in-app run published as before runs had their own
// (migrate_legacy_personalized keeps a model of that layout under this id).
inline const char* kPersonalizedModelId = "personalized";
inline const char* kPersonalizedDisplay = "Personalized (from your feedback)";
// Prefix of the id a run publishes as when the user names it nothing.
inline const char* kPersonalizedIdPrefix = "personalized-";
// Longest display name a user can give a run (characters as typed).
inline constexpr std::size_t kPersonalizeNameMax = 64;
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
    std::string name = kPersonalizedModelId; // job name: the trained id the run publishes
    // Last transformer block index (n_layer - 1). -1 = guess from base_model id.
    int last_block = -1;
    int epochs = 8;
    float learning_rate = 2e-4f;
    int n_ctx_train = 256;
    // Optional marker eval (empty = skip).
    std::string eval_prompt;
    std::string eval_expect_contains;
    double max_retention_loss_increase = kPersonalizeMaxRetentionLossIncrease;
    // Also train on samples sent over the LAN and on samples of no recorded
    // origin. Off: the job takes samples rated on the pad only.
    bool include_lan_samples = false;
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

// Sidecar of the uploaded in-app base: {"source": "...", "base": "<catalogue
// id, optional>"}, written by training/host/run_job.sh next to base-f16.gguf.
inline const char* kPersonalizeBaseSidecar = "training/base-f16.json";

// Startup recovery of the trained models, before the catalogue is read:
// migrate a model the pre-provenance layout published (models\personalized
// plus an operator-override entry) to trained\personalized, then finish every
// interrupted removal and roll back every interrupted publication
// (recover_trained_models, trained_model.h).
bool recover_trained_storage(const std::filesystem::path& local, std::string* err);
// The migration step alone. Idempotent; nothing to do is success.
bool migrate_legacy_personalized(const std::filesystem::path& local, std::string* err);

// Provenance of the base a run trains from. A catalogue entry (origin
// Catalogue) gives its id and weight pin; an uploaded file gives what its
// sidecar (kPersonalizeBaseSidecar) says, or that nothing says it.
TrainedBase personalize_base_provenance(const std::string& base_path,
                                        const ManifestEntry* catalogue_base,
                                        const std::string& sidecar_json);

// The trained model a run publishes as. Every run is its own model, so a new
// run never replaces the one the user trained before.
struct PersonalizeTarget {
    std::string id;
    std::string display;
};

// The trained id of a name the user typed: ASCII letters and digits lowercased,
// '.', '_' and '-' kept, any other run of characters one '-', ends trimmed.
// Empty when nothing of the name is left.
std::string trained_id_from_name(std::string_view name);

// The target of a run started at |now|. An empty (or blank) |name| gives
// "personalized-YYYYMMDD-HHMMSS" shown as "Personalized YYYY-MM-DD HH:MM UTC";
// a name gives trained_id_from_name(name) shown as the name. A name is refused,
// with the reason in *err, when nothing of it makes an id, when it is longer
// than kPersonalizeNameMax, or when its id is one of |reserved_ids|: the
// catalogue and override ids (a trained model never shadows them) and the
// trained LoRA adapters (merged weights never replace an adapter). A name a
// merged trained model already has is that model's next generation: the run
// replaces it.
std::optional<PersonalizeTarget> personalize_target(std::string_view name, std::time_t now,
                                                    const std::vector<std::string>& reserved_ids,
                                                    std::string* err = nullptr);

struct TrainOutcome;
// The provenance of a published in-app run.
TrainedModel make_personalized_model(const PersonalizeTarget& target, const TrainedBase& base,
                                     const std::string& created, int samples,
                                     const TrainOutcome& outcome);

// Publish a run's merged GGUF as trained model meta.id (publish_trained_model),
// then delete |merged|, which the published copy duplicates.
bool publish_personalized_model(const std::filesystem::path& local, const TrainedModel& meta,
                                const std::filesystem::path& merged, std::string* err);

// Samples in a samples.jsonl file that training can use (a label, and not
// dislike, which the engine skips), by origin. A line of no recorded origin
// counts as lan. All zero when the file is missing or unreadable.
struct PreferenceSampleCounts {
    int gui = 0;
    int lan = 0;
    // What a run takes: pad samples, plus the LAN ones when the user opted in.
    int usable(bool include_lan_samples) const {
        return gui + (include_lan_samples ? lan : 0);
    }
};
PreferenceSampleCounts count_preference_samples(const std::string& samples_path);

// What Settings says about the samples: how many a run would use, and how many
// it leaves out and why, so the train button is never off without a reason.
std::string format_sample_counts(const PreferenceSampleCounts& counts, bool include_lan_samples);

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
    std::string model;  // Published: the trained id the run published as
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
// stable id), message (the sentence) and, when published, model (the id).
std::string format_train_outcome_json(const TrainOutcome& outcome);

// Parse training/result.done content ("ok" / "fail" with optional trailing junk).
// Returns "ok", "fail", or "" if empty/unknown.
std::string parse_train_result_done(const std::string& content);

} // namespace xllama
