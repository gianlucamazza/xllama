// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/api_delete.h"

#include "xllama/atomic_file.h"
#include "xllama/personalize.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <system_error>

namespace xllama {

namespace fs = std::filesystem;

namespace {

ApiDeleteReply refuse(const char* status, std::string error) {
    ApiDeleteReply reply;
    reply.status = status;
    reply.error = std::move(error);
    return reply;
}

} // namespace

ApiDeleteRequest parse_api_delete_request(std::string_view body) {
    ApiDeleteRequest out;
    const nlohmann::json root =
        nlohmann::json::parse(body.begin(), body.end(), nullptr, /*allow_exceptions=*/false);
    if (!root.is_object()) {
        out.refusal = refuse("400 Bad Request", "invalid JSON body");
        return out;
    }
    const auto model = root.find("model");
    if (model == root.end()) {
        out.refusal = refuse("400 Bad Request", "missing 'model'");
        return out;
    }
    if (!model->is_string()) {
        out.refusal = refuse("400 Bad Request", "'model' must be a string");
        return out;
    }
    out.model = model->get<std::string>();
    if (out.model.empty())
        out.refusal = refuse("400 Bad Request", "missing 'model'");
    return out;
}

std::optional<ApiDeleteReply> api_delete_precheck(const std::string& id,
                                                  std::optional<ModelOrigin> origin) {
    // A trained model never shadows a catalogue id (merge_trained_entries), so
    // an id the catalogue lists is that entry's, whatever trained\ holds.
    if (origin && *origin != ModelOrigin::Trained)
        return refuse("403 Forbidden", "model '" + id +
                                           "' was not trained on this console (origin " +
                                           model_origin_name(*origin) + ")");
    if (!trained_model_id_valid(id))
        return refuse("400 Bad Request", "'" + id + "' is not a trained model id");
    return std::nullopt;
}

ApiDeleteReply api_delete_reply(TrainedRemoval outcome, const std::string& id,
                                const std::string& error) {
    switch (outcome) {
    case TrainedRemoval::Removed:
        return {};
    case TrainedRemoval::InvalidId:
        return refuse("400 Bad Request", "'" + id + "' is not a trained model id");
    case TrainedRemoval::NotFound:
        return refuse("404 Not Found", "model '" + id + "' not found");
    case TrainedRemoval::Resident:
        return refuse("409 Conflict",
                      "model '" + id + "' is loaded; switch to another model first");
    case TrainedRemoval::Selected:
        return refuse("409 Conflict", "model '" + id +
                                          "' is the app's selected model; select another model "
                                          "on the console first");
    case TrainedRemoval::WriterBusy:
        return refuse("409 Conflict", "another model write is in progress");
    case TrainedRemoval::Failed:
        break;
    }
    return refuse("500 Internal Server Error", "could not remove model '" + id + "': " + error);
}

bool downloaded_model_id_valid(std::string_view id) {
    if (id.find("..") != std::string_view::npos)
        return false;
    if (id.find('/') != std::string_view::npos || id.find('\\') != std::string_view::npos)
        return false;
    return trained_model_id_valid(id);
}

std::uint64_t directory_byte_size(const fs::path& dir) {
    std::uint64_t n = 0;
    std::error_code ec;
    const auto opts = fs::directory_options::skip_permission_denied;
    for (fs::recursive_directory_iterator it(dir, opts, ec), end; !ec && it != end;
         it.increment(ec)) {
        if (ec)
            break;
        std::error_code st_ec;
        const auto st = it->symlink_status(st_ec);
        if (st_ec || st.type() != fs::file_type::regular)
            continue;
        const auto sz = it->file_size(st_ec);
        if (!st_ec)
            n += static_cast<std::uint64_t>(sz);
    }
    return n;
}

namespace {

bool regular_marker(const fs::path& path) {
    std::error_code ec;
    return fs::symlink_status(path, ec).type() == fs::file_type::regular;
}

void set_err(std::string* err, const std::string& msg) {
    if (err)
        *err = msg;
}

// Delete a directory and everything in it, then flush its parent's entry.
bool remove_directory_durably(const fs::path& dir, std::string* err) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (ec) {
        set_err(err, ec.message());
        return false;
    }
    if (!sync_directory(dir.parent_path(), ec)) {
        set_err(err,
                "Could not flush " + dir.parent_path().filename().string() + ": " + ec.message());
        return false;
    }
    return true;
}

std::vector<DownloadedModel> list_downloaded_model_dirs(const fs::path& local, bool complete_only) {
    std::vector<DownloadedModel> out;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(local / kModelsRootDir, ec)) {
        std::error_code st_ec;
        const auto st = fs::symlink_status(entry.path(), st_ec);
        if (st_ec || st.type() != fs::file_type::directory)
            continue;
        const std::string id = entry.path().filename().string();
        if (!downloaded_model_id_valid(id) || id == kPersonalizedModelId)
            continue;
        const bool removing = regular_marker(entry.path() / kTrainedRemovingMarker);
        const bool complete = regular_marker(entry.path() / kModelCompleteMarker);
        if (complete_only) {
            if (removing || !complete)
                continue;
        }
        DownloadedModel m;
        m.id = id;
        m.bytes = directory_byte_size(entry.path());
        m.incomplete = removing || !complete;
        out.push_back(std::move(m));
    }
    std::sort(out.begin(), out.end(),
              [](const DownloadedModel& a, const DownloadedModel& b) { return a.id < b.id; });
    return out;
}

} // namespace

std::vector<DownloadedModel> list_downloaded_models(const fs::path& local) {
    return list_downloaded_model_dirs(local, /*complete_only=*/true);
}

std::vector<DownloadedModel> list_removable_downloaded_models(const fs::path& local) {
    return list_downloaded_model_dirs(local, /*complete_only=*/false);
}

bool recover_downloaded_model(const fs::path& local, const std::string& id, std::string* err) {
    if (!downloaded_model_id_valid(id) || id == kPersonalizedModelId) {
        set_err(err, "invalid downloaded model id");
        return false;
    }
    const fs::path dir = local / kModelsRootDir / fs::u8path(id);
    std::error_code ec;
    const auto st = fs::symlink_status(dir, ec);
    if (ec || st.type() != fs::file_type::directory)
        return true; // missing, or a symlink we must not follow
    if (fs::is_empty(dir, ec)) {
        fs::remove(dir, ec);
        return true;
    }
    if (regular_marker(dir / kTrainedRemovingMarker))
        return remove_directory_durably(dir, err);
    return true;
}

bool recover_downloaded_models(const fs::path& local, std::string* err) {
    bool ok = true;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(local / kModelsRootDir, ec)) {
        std::error_code st_ec;
        const auto st = fs::symlink_status(entry.path(), st_ec);
        if (st_ec || st.type() != fs::file_type::directory)
            continue;
        const std::string id = entry.path().filename().string();
        if (!downloaded_model_id_valid(id) || id == kPersonalizedModelId)
            continue;
        std::string error;
        if (!recover_downloaded_model(local, id, &error)) {
            if (ok)
                set_err(err, std::string(kModelsRootDir) + "/" + id + ": " + error);
            ok = false;
        }
    }
    return ok;
}

std::uint64_t volume_available_bytes(const fs::path& path) {
    std::error_code ec;
    const fs::space_info si = fs::space(path, ec);
    if (ec)
        return 0;
    return static_cast<std::uint64_t>(si.available);
}

DownloadedRemovalResult remove_downloaded_model(const fs::path& local, const std::string& id,
                                                ModelWriteGate& writers, std::string_view resident,
                                                std::string_view resident_base, std::string* err) {
    DownloadedRemovalResult result;
    if (!downloaded_model_id_valid(id) || id == kPersonalizedModelId) {
        result.outcome = DownloadedRemoval::InvalidId;
        return result;
    }
    const fs::path dir = local / kModelsRootDir / fs::u8path(id);
    const ModelWriteGate::Permit permit = writers.try_acquire();
    if (!permit.owns_lock()) {
        result.outcome = DownloadedRemoval::WriterBusy;
        return result;
    }
    std::error_code ec;
    if (fs::symlink_status(dir, ec).type() != fs::file_type::directory) {
        result.outcome = DownloadedRemoval::NotFound;
        return result;
    }
    if (!resident.empty() && resident == id) {
        result.outcome = DownloadedRemoval::Resident;
        return result;
    }
    if (!resident_base.empty() && resident_base == id) {
        result.outcome = DownloadedRemoval::ResidentBase;
        return result;
    }
    result.freed_bytes = directory_byte_size(dir);
    if (!replace_file_bytes(dir / kTrainedRemovingMarker, "ok")) {
        set_err(err, "Could not mark the model for removal");
        result.outcome = DownloadedRemoval::Failed;
        return result;
    }
    if (regular_marker(dir / kModelCompleteMarker)) {
        std::error_code marker_ec;
        if (!remove_file_durable(dir / kModelCompleteMarker, marker_ec)) {
            set_err(err, "Could not remove " + std::string(kModelCompleteMarker) + ": " +
                             marker_ec.message());
            result.outcome = DownloadedRemoval::Failed;
            return result;
        }
    }
    if (!remove_directory_durably(dir, err)) {
        result.outcome = DownloadedRemoval::Failed;
        return result;
    }
    result.outcome = DownloadedRemoval::Removed;
    return result;
}

} // namespace xllama
