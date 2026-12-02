// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/api_delete.h"

#include <nlohmann/json.hpp>

namespace xllama {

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

} // namespace xllama
