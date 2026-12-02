// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// DELETE /api/delete (Ollama): remove a model trained on this console. Only a
// trained model (LocalState\trained\<id>, trained_model.h) can go: a catalogue
// or override id was not trained here, and the route refuses it. The request
// body is {"model":"<id>"}, the field POST /api/pull reads. WinRT-free so every
// status is host-tested; uwp/api-server.cpp takes the hub lock and calls
// remove_trained_model between the two decisions below.
#pragma once

#include "xllama/catalogue.h"
#include "xllama/trained_model.h"

#include <optional>
#include <string>
#include <string_view>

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

} // namespace xllama
