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

std::vector<DownloadedModel> list_downloaded_models(const fs::path& local) {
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
        std::error_code marker_ec;
        if (fs::symlink_status(entry.path() / kModelCompleteMarker, marker_ec).type() !=
            fs::file_type::regular)
            continue;
        DownloadedModel m;
        m.id = id;
        m.bytes = directory_byte_size(entry.path());
        out.push_back(std::move(m));
    }
    std::sort(out.begin(), out.end(),
              [](const DownloadedModel& a, const DownloadedModel& b) { return a.id < b.id; });
    return out;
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
    const fs::path models = local / kModelsRootDir;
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
    if ((!resident.empty() && resident == id) || (!resident_base.empty() && resident_base == id)) {
        result.outcome = DownloadedRemoval::Resident;
        return result;
    }
    result.freed_bytes = directory_byte_size(dir);
    std::error_code marker_ec;
    if (!remove_file_durable(dir / kModelCompleteMarker, marker_ec)) {
        if (err)
            *err = "Could not remove " + std::string(kModelCompleteMarker) + ": " +
                   marker_ec.message();
        result.outcome = DownloadedRemoval::Failed;
        return result;
    }
    fs::remove_all(dir, ec);
    if (ec) {
        if (err)
            *err = ec.message();
        result.outcome = DownloadedRemoval::Failed;
        return result;
    }
    std::error_code sync_ec;
    sync_directory(models, sync_ec); // POSIX durability; Windows has no directory flush
    result.outcome = DownloadedRemoval::Removed;
    return result;
}

} // namespace xllama
