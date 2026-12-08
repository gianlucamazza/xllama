// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// api_delete.h: DELETE /api/delete removes a trained model and nothing else.
// Settings lists and deletes downloaded catalogue models through the helpers
// below; the HTTP route does not call them.

#include "xllama/api_delete.h"

#include "test_tmpdir.h"
#include "xllama/personalize.h"
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#ifndef _WIN32
    #include <unistd.h>
#endif

using namespace xllama;
namespace fs = std::filesystem;

namespace {

void write_download(const fs::path& local, const std::string& id, std::string_view body,
                    std::string_view extra_name = {}, std::string_view extra_body = {}) {
    const fs::path dir = local / kModelsRootDir / id;
    fs::create_directories(dir);
    std::ofstream(dir / "model.gguf", std::ios::binary) << body;
    std::ofstream(dir / kModelCompleteMarker) << "ok";
    if (!extra_name.empty())
        std::ofstream(dir / extra_name, std::ios::binary) << extra_body;
}

std::uint64_t file_bytes(const fs::path& path) {
    return static_cast<std::uint64_t>(fs::file_size(path));
}

} // namespace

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

TEST_CASE("downloaded_model_id_valid: a models directory name, never a path") {
    CHECK(downloaded_model_id_valid("lfm25-350m"));
    CHECK(downloaded_model_id_valid("qwen25-coder-0.5b"));
    CHECK_FALSE(downloaded_model_id_valid(""));
    CHECK_FALSE(downloaded_model_id_valid("Upper"));
    CHECK_FALSE(downloaded_model_id_valid("a/b"));
    CHECK_FALSE(downloaded_model_id_valid("a\\b"));
    CHECK_FALSE(downloaded_model_id_valid(".."));
    CHECK_FALSE(downloaded_model_id_valid("../models/lfm25-350m"));
    CHECK_FALSE(downloaded_model_id_valid("..\\x"));
    CHECK_FALSE(downloaded_model_id_valid("foo/../../etc"));
    CHECK_FALSE(downloaded_model_id_valid("lfm25..350m"));
    CHECK_FALSE(downloaded_model_id_valid(std::string(65, 'a')));
}

TEST_CASE("list_downloaded_models: sizes come from LocalState/models only") {
    const TestTmpDir tmp;
    CHECK(list_downloaded_models(tmp.path).empty());
    CHECK(downloaded_models_total_bytes(list_downloaded_models(tmp.path)) == 0);

    write_download(tmp.path, "lfm25-350m", std::string(100, 'a'));
    write_download(tmp.path, "lfm25-230m", std::string(40, 'b'), "notice.txt", "n");
    fs::create_directories(tmp.path / kTrainedRootDir / "personalized");
    std::ofstream(tmp.path / kTrainedRootDir / "personalized" / "model.gguf") << "trained";
    fs::create_directories(tmp.path / kModelsRootDir / "Upper");
    std::ofstream(tmp.path / kModelsRootDir / "Upper" / "model.gguf") << "skip";
    std::ofstream(tmp.path / kModelsRootDir / "lfm25-1.2b-instruct") << "not-a-dir";

    const auto listed = list_downloaded_models(tmp.path);
    REQUIRE(listed.size() == 2);
    CHECK(listed[0].id == "lfm25-230m");
    CHECK(listed[1].id == "lfm25-350m");
    const std::uint64_t small = directory_byte_size(tmp.path / kModelsRootDir / "lfm25-230m");
    const std::uint64_t large = directory_byte_size(tmp.path / kModelsRootDir / "lfm25-350m");
    CHECK(listed[0].bytes == small);
    CHECK(listed[1].bytes == large);
    CHECK(small > 40);
    CHECK(large > 100);
    CHECK(downloaded_models_total_bytes(listed) == small + large);
    CHECK(directory_byte_size(tmp.path / kModelsRootDir / "missing") == 0);
    CHECK(volume_available_bytes(tmp.path) > 0);
}

TEST_CASE("remove_downloaded_model: removes the files and reports the freed size") {
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", std::string(200, 'w'));
    write_download(tmp.path, "lfm25-230m", "keep");
    const fs::path gone = tmp.path / kModelsRootDir / "lfm25-350m";
    const std::uint64_t expected = directory_byte_size(gone);
    CHECK(expected == file_bytes(gone / "model.gguf") + file_bytes(gone / kModelCompleteMarker));
    ModelWriteGate writers;
    std::string error;
    const DownloadedRemovalResult r =
        remove_downloaded_model(tmp.path, "lfm25-350m", writers, "other", {}, &error);
    CHECK(r.outcome == DownloadedRemoval::Removed);
    CHECK(r.freed_bytes == expected);
    CHECK(error.empty());
    CHECK_FALSE(fs::exists(gone));
    CHECK(fs::exists(tmp.path / kModelsRootDir / "lfm25-230m" / "model.gguf"));
    const auto listed = list_downloaded_models(tmp.path);
    REQUIRE(listed.size() == 1);
    CHECK(listed[0].id == "lfm25-230m");
    CHECK_FALSE(writers.busy());
}

TEST_CASE("remove_downloaded_model: refuses the loaded model") {
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", "weights");
    ModelWriteGate writers;
    const DownloadedRemovalResult r =
        remove_downloaded_model(tmp.path, "lfm25-350m", writers, "lfm25-350m");
    CHECK(r.outcome == DownloadedRemoval::Resident);
    CHECK(r.freed_bytes == 0);
    CHECK_FALSE(writers.busy());
    CHECK(fs::exists(tmp.path / kModelsRootDir / "lfm25-350m" / "model.gguf"));
    CHECK(list_downloaded_models(tmp.path).size() == 1);
}

TEST_CASE("remove_downloaded_model: the selected model may go when it is not loaded") {
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", "weights");
    ModelWriteGate writers;
    // Selected is a GUI concern; the remover only refuses the resident session.
    const DownloadedRemovalResult r = remove_downloaded_model(tmp.path, "lfm25-350m", writers, "");
    CHECK(r.outcome == DownloadedRemoval::Removed);
    CHECK(r.freed_bytes > 0);
    CHECK_FALSE(fs::exists(tmp.path / kModelsRootDir / "lfm25-350m"));
}

TEST_CASE("remove_downloaded_model: refuses traversal and never leaves models/") {
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", "weights");
    const fs::path secret = tmp.path / "secret.txt";
    std::ofstream(secret) << "keep";
    fs::create_directories(tmp.path / kTrainedRootDir / "personalized");
    std::ofstream(tmp.path / kTrainedRootDir / "personalized" / "model.gguf") << "trained";
    ModelWriteGate writers;
    for (const char* id : {"", "..", "../secret.txt", "..\\secret.txt", "a/b", "lfm25-350m/",
                           "/abs", "Upper", "lfm25..350m", "foo/../../secret.txt"}) {
        CAPTURE(id);
        const DownloadedRemovalResult r = remove_downloaded_model(tmp.path, id, writers, "");
        CHECK(r.outcome == DownloadedRemoval::InvalidId);
        CHECK(r.freed_bytes == 0);
    }
    CHECK(remove_downloaded_model(tmp.path, "nothing-here", writers, "").outcome ==
          DownloadedRemoval::NotFound);
    CHECK(fs::exists(tmp.path / kModelsRootDir / "lfm25-350m" / "model.gguf"));
    CHECK(fs::exists(secret));
    CHECK(fs::file_size(secret) == 4);
    CHECK(fs::exists(tmp.path / kTrainedRootDir / "personalized" / "model.gguf"));
}

TEST_CASE("remove_downloaded_model: a busy writer changes nothing") {
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", "weights");
    ModelWriteGate writers;
    const ModelWriteGate::Permit permit = writers.try_acquire();
    REQUIRE(permit.owns_lock());
    const DownloadedRemovalResult r = remove_downloaded_model(tmp.path, "lfm25-350m", writers, "");
    CHECK(r.outcome == DownloadedRemoval::WriterBusy);
    CHECK(r.freed_bytes == 0);
    CHECK(fs::exists(tmp.path / kModelsRootDir / "lfm25-350m" / "model.gguf"));
}

TEST_CASE("list_downloaded_models: only a directory with .complete is downloaded") {
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", "weights");
    const fs::path incomplete = tmp.path / kModelsRootDir / "lfm25-230m";
    fs::create_directories(incomplete);
    std::ofstream(incomplete / "model.gguf") << "partial";
    std::ofstream(incomplete / "model.gguf.part") << "tmp";
    const auto listed = list_downloaded_models(tmp.path);
    REQUIRE(listed.size() == 1);
    CHECK(listed[0].id == "lfm25-350m");
}

TEST_CASE("list_downloaded_models: the legacy models/personalized directory is omitted") {
    const TestTmpDir tmp;
    write_download(tmp.path, kPersonalizedModelId, "legacy");
    write_download(tmp.path, "lfm25-350m", "weights");
    const auto listed = list_downloaded_models(tmp.path);
    REQUIRE(listed.size() == 1);
    CHECK(listed[0].id == "lfm25-350m");
    ModelWriteGate writers;
    CHECK(remove_downloaded_model(tmp.path, kPersonalizedModelId, writers, "").outcome ==
          DownloadedRemoval::InvalidId);
    CHECK(fs::exists(tmp.path / kModelsRootDir / kPersonalizedModelId / "model.gguf"));
}

TEST_CASE("remove_downloaded_model: refuses the loaded adapter's base") {
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", "weights");
    write_download(tmp.path, "lfm25-230m", "other");
    ModelWriteGate writers;
    const DownloadedRemovalResult blocked =
        remove_downloaded_model(tmp.path, "lfm25-350m", writers, "my-lora", "lfm25-350m");
    CHECK(blocked.outcome == DownloadedRemoval::Resident);
    CHECK(blocked.freed_bytes == 0);
    CHECK(fs::exists(tmp.path / kModelsRootDir / "lfm25-350m" / "model.gguf"));
    const DownloadedRemovalResult other =
        remove_downloaded_model(tmp.path, "lfm25-230m", writers, "my-lora", "lfm25-350m");
    CHECK(other.outcome == DownloadedRemoval::Removed);
    CHECK_FALSE(fs::exists(tmp.path / kModelsRootDir / "lfm25-230m"));
    CHECK(fs::exists(tmp.path / kModelsRootDir / "lfm25-350m" / "model.gguf"));
}

TEST_CASE("remove_downloaded_model: a blocked .complete marker leaves the weights") {
    const TestTmpDir tmp;
    const fs::path dir = tmp.path / kModelsRootDir / "lfm25-350m";
    fs::create_directories(dir / kModelCompleteMarker);
    std::ofstream(dir / "model.gguf") << "weights";
    std::ofstream(dir / kModelCompleteMarker / "block") << "x";
    ModelWriteGate writers;
    std::string error;
    const DownloadedRemovalResult r =
        remove_downloaded_model(tmp.path, "lfm25-350m", writers, "", {}, &error);
    CHECK(r.outcome == DownloadedRemoval::Failed);
    CHECK_FALSE(error.empty());
    CHECK(fs::exists(dir / "model.gguf"));
    CHECK(fs::exists(dir / kModelCompleteMarker / "block"));
}

TEST_CASE("remove_downloaded_model: shards, a .part, a sidecar and a nested directory go") {
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", std::string(50, 'a'));
    const fs::path dir = tmp.path / kModelsRootDir / "lfm25-350m";
    std::ofstream(dir / "model-00001-of-00002.gguf", std::ios::binary) << std::string(30, 'b');
    std::ofstream(dir / "model.gguf.part", std::ios::binary) << std::string(10, 'c');
    std::ofstream(dir / "LICENSE") << "notice";
    fs::create_directories(dir / "tokenizer");
    std::ofstream(dir / "tokenizer" / "vocab.json") << "{}";
    const std::uint64_t expected = directory_byte_size(dir);
    CHECK(expected > 50);
    ModelWriteGate writers;
    const DownloadedRemovalResult r = remove_downloaded_model(tmp.path, "lfm25-350m", writers, "");
    CHECK(r.outcome == DownloadedRemoval::Removed);
    CHECK(r.freed_bytes == expected);
    CHECK_FALSE(fs::exists(dir));
    CHECK_FALSE(fs::exists(dir / "model-00001-of-00002.gguf"));
    CHECK_FALSE(fs::exists(dir / "model.gguf.part"));
    CHECK_FALSE(fs::exists(dir / "LICENSE"));
    CHECK_FALSE(fs::exists(dir / "tokenizer" / "vocab.json"));
}

TEST_CASE("list_downloaded_models: a directory symlink is not listed as downloaded") {
#if defined(_WIN32)
    MESSAGE("SKIP: POSIX-only: creating a directory symlink needs privileges this host test "
            "does not take on Windows");
    return;
#else
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", "weights");
    const fs::path outside = tmp.path / "outside";
    fs::create_directories(outside);
    std::ofstream(outside / "secret") << "keep";
    std::ofstream(outside / kModelCompleteMarker) << "ok";
    const fs::path link = tmp.path / kModelsRootDir / "lfm25-230m";
    REQUIRE(::symlink(outside.c_str(), link.c_str()) == 0);
    const auto listed = list_downloaded_models(tmp.path);
    REQUIRE(listed.size() == 1);
    CHECK(listed[0].id == "lfm25-350m");
    CHECK(fs::exists(outside / "secret"));
#endif
}

TEST_CASE("remove_downloaded_model: a directory symlink is not followed") {
#if defined(_WIN32)
    MESSAGE("SKIP: POSIX-only: creating a directory symlink needs privileges this host test "
            "does not take on Windows");
    return;
#else
    const TestTmpDir tmp;
    const fs::path outside = tmp.path / "outside";
    fs::create_directories(outside);
    std::ofstream(outside / "secret") << "keep";
    const fs::path link = tmp.path / kModelsRootDir / "lfm25-350m";
    fs::create_directories(tmp.path / kModelsRootDir);
    REQUIRE(::symlink(outside.c_str(), link.c_str()) == 0);
    ModelWriteGate writers;
    const DownloadedRemovalResult r = remove_downloaded_model(tmp.path, "lfm25-350m", writers, "");
    CHECK(r.outcome == DownloadedRemoval::NotFound);
    CHECK(fs::exists(outside / "secret"));
    CHECK(fs::file_size(outside / "secret") == 4);
#endif
}

TEST_CASE("remove_downloaded_model: a file symlink inside the model is unlinked, not its target") {
#if defined(_WIN32)
    MESSAGE("SKIP: POSIX-only: creating a file symlink needs privileges this host test "
            "does not take on Windows");
    return;
#else
    const TestTmpDir tmp;
    write_download(tmp.path, "lfm25-350m", "weights");
    const fs::path secret = tmp.path / "secret.txt";
    std::ofstream(secret) << "keep";
    const fs::path dir = tmp.path / kModelsRootDir / "lfm25-350m";
    REQUIRE(::symlink(secret.c_str(), (dir / "alias.gguf").c_str()) == 0);
    const std::uint64_t before = directory_byte_size(dir);
    CHECK(before == file_bytes(dir / "model.gguf") + file_bytes(dir / kModelCompleteMarker));
    ModelWriteGate writers;
    const DownloadedRemovalResult r = remove_downloaded_model(tmp.path, "lfm25-350m", writers, "");
    CHECK(r.outcome == DownloadedRemoval::Removed);
    CHECK(r.freed_bytes == before);
    CHECK_FALSE(fs::exists(dir));
    CHECK(fs::exists(secret));
    CHECK(fs::file_size(secret) == 4);
#endif
}
