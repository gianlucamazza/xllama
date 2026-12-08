// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// DELETE /api/delete (Ollama): remove a model trained on this console. Only a
// trained model (LocalState\trained\<id>, trained_model.h) can go: a catalogue
// or override id was not trained here, and the route refuses it. The request
// body is {"model":"<id>"}, the field POST /api/pull reads. WinRT-free so every
// status is host-tested; uwp/api-server.cpp takes the hub lock and calls
// remove_trained_model between the two decisions below.
//
// Settings (both SKUs) lists and deletes a downloaded catalogue model in
// LocalState\models\<id> through the helpers below. DELETE /api/delete stays
// trained-only: it still refuses a catalogue id (api_delete_precheck) and does
// not call these helpers.
#pragma once

#include "xllama/catalogue.h"
#include "xllama/model_write.h"
#include "xllama/trained_model.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// The reply body on success, as POST /api/pull with "stream": false.
inline constexpr char kApiDeleteSuccessJson[] = "{\"status\":\"success\"}";

struct ApiDeleteReply {
    const char* status = "200 OK";
    std::string error; // the Ollama {"error":…} text; empty on success
};

// The requested id, or the 400 a malformed body gets.
struct ApiDeleteRequest {
    std::string model;
    std::optional<ApiDeleteReply> refusal;
};

ApiDeleteRequest parse_api_delete_request(std::string_view body);

// The refusals decided before any lock: 403 for an id the catalogue or the
// operator's override names (|origin| is that entry's origin in the merged
// catalogue, nullopt when it has none), 400 for a string that cannot be a
// trained model id. nullopt: take the hub lock and remove it.
std::optional<ApiDeleteReply> api_delete_precheck(const std::string& id,
                                                  std::optional<ModelOrigin> origin);

// The reply to remove_trained_model's outcome: 200, 404 when no such trained
// model is here, 409 for the resident model, the app's selected model and a busy
// model writer, 500
// when a file could not be removed (|error| says which).
ApiDeleteReply api_delete_reply(TrainedRemoval outcome, const std::string& id,
                                const std::string& error);

// A catalogue download (or operator upload) under LocalState\models\<id>.
struct DownloadedModel {
    std::string id;
    std::uint64_t bytes = 0; // on-disk size of that directory
    // True when the directory has no regular `.complete` marker, or a
    // `.removing` marker: Settings can delete it, the model choice must not
    // treat it as downloaded.
    bool incomplete = false;
};

// A models\ directory name: the trained-id charset (1-64 of [a-z0-9._-],
// starting with a letter or digit) and never a path: no '/', '\\', or "..".
bool downloaded_model_id_valid(std::string_view id);

// Sum of regular files under |dir|, not following directory symlinks. 0 if
// |dir| is missing.
std::uint64_t directory_byte_size(const std::filesystem::path& dir);

// Every models\<id>\ whose name is a downloaded id and that has a regular
// `.complete` marker and is not being removed (`.removing`), sorted by id.
// An incomplete download (`.part`, a failed fetch, a torn delete) is not
// listed. Reads only LocalState\models\; trained\ is a different listing.
// The legacy models\personalized directory is not a catalogue download and
// is omitted.
std::vector<DownloadedModel> list_downloaded_models(const std::filesystem::path& local);

// Settings delete box: complete copies plus unmarked catalogue-style
// directories (no `.complete`) and directories with `.removing`. Incomplete
// entries have `incomplete` set so the model choice can ignore them. Hidden
// files, directory symlinks, non-catalogue names and models\personalized are
// omitted. Sorted by id.
std::vector<DownloadedModel> list_removable_downloaded_models(const std::filesystem::path& local);

// Finish an interrupted removal of models\<id>\ (a `.removing` marker), or
// drop the directory when it is empty. Unmarked leftovers (no `.complete`)
// stay: Settings lists those as incomplete so the user can confirm. Run for
// every catalogue-style directory by recover_downloaded_models.
bool recover_downloaded_model(const std::filesystem::path& local, const std::string& id,
                              std::string* err = nullptr);

// recover_downloaded_model for every models\ directory named by a downloaded
// id, except models\personalized. Run at start, next to recover_trained_storage.
// On failure the other directories are still recovered and *err names the first
// that failed.
bool recover_downloaded_models(const std::filesystem::path& local, std::string* err = nullptr);

inline std::uint64_t downloaded_models_total_bytes(const std::vector<DownloadedModel>& listed) {
    std::uint64_t n = 0;
    for (const DownloadedModel& m : listed)
        n += m.bytes;
    return n;
}

// Available bytes on the volume that holds |path|; 0 when the query fails.
std::uint64_t volume_available_bytes(const std::filesystem::path& path);

enum class DownloadedRemoval {
    Removed,
    InvalidId,    // not a downloaded id: nothing looked up, nothing deleted
    NotFound,     // no models\<id>\ directory
    Resident,     // |id| is the resident session's model
    ResidentBase, // |id| is the catalogue base of the loaded trained adapter
    WriterBusy,   // another model write (download, import, publication) holds the permit
    Failed,       // a file could not be removed; *err says which
};

struct DownloadedRemovalResult {
    DownloadedRemoval outcome = DownloadedRemoval::Failed;
    std::uint64_t freed_bytes = 0; // size of models\<id>\ before the removal
};

// Remove LocalState\models\<id>\ under the model writer permit. |resident| is
// SessionHub::model (empty if none is loaded). |resident_base| is
// trained_adapter_base of that entry when it is a trained LoRA (the catalogue
// id whose weights are loaded); empty otherwise. Never deletes the resident
// model or that base. Never deletes outside models\: an id with a separator
// or ".." is InvalidId, as is the legacy models\personalized directory. The
// selected model may go: the GUI then opens the choose-a-model flow. The
// caller holds SessionHub::mtx so no surface can load the model while its
// files go.
//
// Same `.removing` protocol as remove_trained_model (trained_model.h, the LAN
// DELETE /api/delete path): write `.removing` first, so the listing ignores
// the directory from then on and recovery finishes the job after a crash;
// then `.complete` and the rest. An interrupted removal is finished by
// calling this again or by recover_downloaded_model. A leftover without
// `.complete` and without `.removing` is listed as incomplete so Settings
// can retry it.
DownloadedRemovalResult remove_downloaded_model(const std::filesystem::path& local,
                                                const std::string& id, ModelWriteGate& writers,
                                                std::string_view resident,
                                                std::string_view resident_base = {},
                                                std::string* err = nullptr);

} // namespace xllama
