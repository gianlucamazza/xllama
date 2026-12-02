// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// api_delete.h: DELETE /api/delete removes a trained model and nothing else.

#include "xllama/api_delete.h"

#include <doctest/doctest.h>

#include <string>

using namespace xllama;

TEST_CASE("api delete: the body names the model as POST /api/pull does") {
    const ApiDeleteRequest ok = parse_api_delete_request(R"({"model":"personalized"})");
    CHECK_FALSE(ok.refusal);
    CHECK(ok.model == "personalized");

    struct Case {
        const char* body;
        const char* error;
    };
    for (const Case& c : {Case{"", "invalid JSON body"}, Case{"[]", "invalid JSON body"},
                          Case{"{", "invalid JSON body"}, Case{"{}", "missing 'model'"},
                          Case{R"({"model":""})", "missing 'model'"},
                          Case{R"({"name":"personalized"})", "missing 'model'"},
                          Case{R"({"model":7})", "'model' must be a string"},
                          Case{R"({"model":null})", "'model' must be a string"}}) {
        CAPTURE(c.body);
        const ApiDeleteRequest r = parse_api_delete_request(c.body);
        REQUIRE(r.refusal);
        CHECK(std::string(r.refusal->status) == "400 Bad Request");
        CHECK(r.refusal->error == c.error);
    }
}

TEST_CASE("api delete: catalogue and override ids are refused before any lock") {
    const auto catalogue = api_delete_precheck("lfm25-350m", ModelOrigin::Catalogue);
    REQUIRE(catalogue);
    CHECK(std::string(catalogue->status) == "403 Forbidden");
    CHECK(catalogue->error ==
          "model 'lfm25-350m' was not trained on this console (origin catalogue)");
    const auto override_id = api_delete_precheck("my-upload", ModelOrigin::Override);
    REQUIRE(override_id);
    CHECK(std::string(override_id->status) == "403 Forbidden");
    CHECK(override_id->error.find("(origin override)") != std::string::npos);

    // A trained entry, or an id the catalogue does not know, goes on to the removal.
    CHECK_FALSE(api_delete_precheck("personalized", ModelOrigin::Trained));
    CHECK_FALSE(api_delete_precheck("not-listed", std::nullopt));

    for (const char* id : {"../models/lfm25-350m", "Upper", "a/b", "..\\x"}) {
        CAPTURE(id);
        const auto invalid = api_delete_precheck(id, std::nullopt);
        REQUIRE(invalid);
        CHECK(std::string(invalid->status) == "400 Bad Request");
    }
}

TEST_CASE("api delete: every removal outcome has its status") {
    const auto status = [](TrainedRemoval outcome) {
        return std::string(api_delete_reply(outcome, "personalized", "disk error").status);
    };
    CHECK(status(TrainedRemoval::Removed) == "200 OK");
    CHECK(api_delete_reply(TrainedRemoval::Removed, "personalized", "").error.empty());
    CHECK(status(TrainedRemoval::InvalidId) == "400 Bad Request");
    CHECK(status(TrainedRemoval::NotFound) == "404 Not Found");
    CHECK(status(TrainedRemoval::Resident) == "409 Conflict");
    CHECK(status(TrainedRemoval::Selected) == "409 Conflict");
    CHECK(api_delete_reply(TrainedRemoval::Selected, "personalized", "").error ==
          "model 'personalized' is the app's selected model; select another model on the "
          "console first");
    CHECK(status(TrainedRemoval::WriterBusy) == "409 Conflict");
    CHECK(status(TrainedRemoval::Failed) == "500 Internal Server Error");
    CHECK(api_delete_reply(TrainedRemoval::NotFound, "personalized", "").error ==
          "model 'personalized' not found");
    CHECK(api_delete_reply(TrainedRemoval::Resident, "personalized", "").error ==
          "model 'personalized' is loaded; switch to another model first");
    CHECK(api_delete_reply(TrainedRemoval::Failed, "personalized", "disk error").error ==
          "could not remove model 'personalized': disk error");
    CHECK(std::string(kApiDeleteSuccessJson) == R"({"status":"success"})");
}
