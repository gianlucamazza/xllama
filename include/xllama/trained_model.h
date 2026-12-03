// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

// Models trained on the device are kept apart from the models the catalogue
// downloads. Each lives in LocalState\trained\<id>\ with three files:
//
//   model.gguf        the trained weights (merged), or
//   adapter.gguf      a LoRA adapter applied at load to its base catalogue model
//   provenance.json   what it was trained from and how (TrainedModel)
//   .complete         written last; a directory without it is not a model
//
// An adapter model has no weights of its own: it loads its base's catalogue
// file from LocalState\models\<base id>\ and adapter.gguf from its directory
// (session_spec.h CatalogueLoad::base), so its base must be a catalogue GGUF.
//
// A removal (remove_trained_model) writes .removing first: from then on the
// directory is not a model, and the next recovery finishes deleting it.
//
// LocalState\models\ holds only catalogue downloads and operator uploads, and
// the operator's LocalState\manifest.json override never names a trained
// model. The catalogue the app and the LAN API read gains one entry per
// trained model (origin Trained, its base recorded), built from provenance.json
// alone. A trained id never shadows a catalogue id. No WinRT: host-tested.

#include "xllama/catalogue.h"
#include "xllama/model_write.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

inline constexpr char kTrainedRootDir[] = "trained";
inline constexpr char kModelsRootDir[] = "models";
inline constexpr char kTrainedProvenanceFile[] = "provenance.json";
inline constexpr char kTrainedModelFile[] = "model.gguf";
inline constexpr char kTrainedAdapterFile[] = "adapter.gguf";
inline constexpr char kModelCompleteMarker[] = ".complete";
inline constexpr char kTrainedRemovingMarker[] = ".removing";
// Newest provenance schema this build reads. Schema 2 adds `adapter`; a merged
// model is written as schema 1, which every build with trained models reads.
inline constexpr int kTrainedProvenanceSchema = 2;

// What a trained model was made from. `id` is the catalogue id of the base
// when it was a catalogue model; empty for a file the operator uploaded (the
// in-app base training\base-f16.gguf). `source` says where that file came
// from, as its sidecar states it; `sha256` is the catalogue pin when known.
struct TrainedBase {
    std::string id;
    std::string file; // LocalState-relative path the job read
    std::string sha256;
    std::string source;
};

struct TrainedModel {
    std::string id;
    std::string display;
    TrainedBase base;
    std::string method;  // "partial_ft" (device lane), "lora_merged" or "lora_adapter" (host)
    std::string created; // ISO-8601 UTC, "2026-12-01T21:00:00Z"
    int samples = 0;     // preference samples the run trained on
    double retention_base = 0.0;
    double retention_trained = 0.0;
    double retention_limit = 0.0;
    std::uint64_t model_bytes = 0; // the weight file: model.gguf, or adapter.gguf
    // A LoRA adapter on base.id (a catalogue GGUF), applied at this scale.
    bool adapter = false;
    double adapter_scale = 1.0;
};

// The file in trained\<id>\ that holds the model's weights: kTrainedAdapterFile
// for an adapter model, else kTrainedModelFile.
const char* trained_weight_file(const TrainedModel& m);

// A trained id names a directory and a catalogue entry: 1-64 characters of
// [a-z0-9._-], starting with a letter or digit.
bool trained_model_id_valid(std::string_view id);

// "2026-12-01T21:00:00Z" for now (api_chat_wire.h utc_timestamp): the
// `created` of a provenance.
std::string utc_timestamp_now();

// provenance.json body (schema kTrainedProvenanceSchema), and its parser. The
// parser refuses a document without schema, id, display or a valid id, one
// whose schema is newer than this build knows, and an adapter without a base
// catalogue id, with another file than adapter.gguf, or with a scale that is
// not a positive number.
std::string format_trained_provenance(const TrainedModel& m);
std::optional<TrainedModel> parse_trained_provenance(std::string_view json,
                                                     std::string* err = nullptr);

// The complete trained model <local>\trained\<id>\: a directory named by a
// valid id that holds .complete, a provenance.json whose id is the directory
// name, and its weight file (trained_weight_file), and is not being removed.
// nullopt otherwise, with the reason in *why (empty when the directory is
// missing or empty).
std::optional<TrainedModel> read_trained_model(const std::filesystem::path& local,
                                               const std::string& id, std::string* why = nullptr);

// Every complete trained model under <local>\trained\ (read_trained_model). An
// empty directory is ignored; anything else is skipped with the reason in
// |skipped|. Sorted by id.
std::vector<TrainedModel> list_trained_models(const std::filesystem::path& local,
                                              std::vector<std::string>* skipped = nullptr);

// The directory a model id loads from: <local>\trained\<id> when a trained
// model of that id is there (provenance.json present), else <local>\models\<id>.
std::filesystem::path local_model_dir(const std::filesystem::path& local, const std::string& id);

// Whether the API can load |id| from LocalState now, whatever its role (the
// routes check the role themselves): a complete trained model
// (read_trained_model), and for an adapter only while its base's directory is
// loadable; else LocalState\models\<id> with a loadable layout
// (model_dir_files_ready). An id with a path separator, a drive colon or ".."
// is never one; a raw path is the session loader's business. The one presence
// rule of GET /v1/models and of every request that names a model.
bool local_model_servable(const std::filesystem::path& local, const std::string& id);

// Every id local_model_servable accepts, from models\ and trained\, sorted.
std::vector<std::string> local_servable_model_ids(const std::filesystem::path& local);

// The catalogue entry of a trained model. A merged model inherits role and
// sampling from its base's entry when the base is a catalogue model, and
// nothing else: n_ctx and GPU layers were measured for the base file, not for
// these weights. An adapter model loads the base file itself, so it also
// inherits n_ctx, GPU layers and headroom, and names adapter.gguf as its `lora`.
ManifestEntry trained_manifest_entry(const TrainedModel& m, const ManifestEntry* base_entry);

// The catalogue id whose file an entry loads its weights from when the entry
// is a trained adapter (origin Trained with a `lora`); empty for any other entry.
std::wstring trained_adapter_base(const ManifestEntry& e);

// Append the entries of |trained| to |catalogue|. A trained id that a
// catalogue or override entry already uses is skipped with the reason: a
// trained model never shadows another model. An adapter whose base is not a
// catalogue GGUF entry is skipped too: there is no file to apply it to.
void merge_trained_entries(std::vector<ManifestEntry>& catalogue,
                           const std::vector<TrainedModel>& trained,
                           std::vector<std::string>* skipped = nullptr);

// Publish |merged| as trained model |meta.id|: model.gguf, provenance.json and
// .complete replace any previous generation of that id through a rollback
// journal in the model's directory, as one step a power loss cannot split.
// meta.model_bytes is set from the file. On failure the previous generation
// stays and *err says why. Merged weights only: an adapter model is published
// by uploading its directory (training/host/trained_provenance.py), and is
// never replaced by merged weights.
bool publish_trained_model(const std::filesystem::path& local, TrainedModel meta,
                           const std::filesystem::path& merged, std::string* err);

// Finish an interrupted removal of |id|, roll back an interrupted publication
// of it, or drop its directory when nothing is left in it (the files deleted
// over the Device Portal, which does not remove directories). Run by publish_trained_model itself,
// and for every trained directory by recover_trained_models.
bool recover_trained_model(const std::filesystem::path& local, const std::string& id,
                           std::string* err);

// recover_trained_model for every directory under <local>\trained\ named by a
// valid id. Run before the catalogue is read (startup). On failure the other
// directories are still recovered and *err names the first that failed.
bool recover_trained_models(const std::filesystem::path& local, std::string* err);

// What remove_trained_model did.
enum class TrainedRemoval {
    Removed,
    InvalidId,  // not a trained model id (trained_model_id_valid): nothing to look up
    NotFound,   // no trained\<id>\ with anything in it
    Resident,   // |id| is the resident session's model: switch away first
    Selected,   // |id| is the app's selected model, the one it loads next
    WriterBusy, // another model write (download, import, publication) holds the permit
    Failed,     // a file could not be removed; *err says which
};

// The models no surface may remove: the one the resident session holds
// (SessionHub::model) and the one the app has selected and loads next
// (selected_model_id, app_settings.h). Empty means none.
struct TrainedModelUse {
    std::string_view resident;
    std::string_view selected;
};

// Resident or Selected when |id| is in use, else nullopt. The one rule
// remove_trained_model applies; the Settings dialog asks it before its
// confirmation, the API through the removal.
std::optional<TrainedRemoval> trained_model_in_use(std::string_view id, const TrainedModelUse& use);

// Remove trained model |id| under the model writer permit, refusing a model in
// use (trained_model_in_use). The caller holds SessionHub::mtx and passes
// SessionHub::model as |use.resident|, so no surface can load the model while
// it goes.
//
// Order: .removing (durable) first, so the listing ignores the directory from
// then on and recovery finishes the job after a crash; then .complete and
// provenance.json, so neither the listing nor local_model_dir sees a model even
// without the marker; then everything else, and the directory. An interrupted
// removal, or one that failed partway, is finished by calling this again or by
// recover_trained_model.
TrainedRemoval remove_trained_model(const std::filesystem::path& local, const std::string& id,
                                    ModelWriteGate& writers, const TrainedModelUse& use,
                                    std::string* err = nullptr);

} // namespace xllama
