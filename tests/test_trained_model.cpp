// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// trained_model.h: trained models kept apart from catalogue downloads.

#include "xllama/trained_model.h"

#include "test_tmpdir.h"
#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace xllama;
namespace fs = std::filesystem;

namespace {

TrainedModel sample_model(const std::string& id = "personalized") {
    TrainedModel m;
    m.id = id;
    m.display = "Personalized (from your feedback)";
    m.base = {"lfm25-350m", "models/lfm25-350m", "3d10", "catalogue"};
    m.method = "partial_ft";
    m.created = "2026-12-01T21:00:00Z";
    m.samples = 12;
    m.retention_base = 1.6;
    m.retention_trained = 1.8;
    m.retention_limit = 1.5;
    m.model_bytes = 42;
    return m;
}

std::string read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
}

void write_model(const fs::path& local, const TrainedModel& m, bool complete = true) {
    const fs::path dir = local / "trained" / m.id;
    fs::create_directories(dir);
    std::ofstream(dir / "model.gguf") << "weights";
    std::ofstream(dir / "provenance.json") << format_trained_provenance(m);
    if (complete)
        std::ofstream(dir / ".complete") << "ok";
}

} // namespace

TEST_CASE("utc_timestamp_now: the created field") {
    CHECK(utc_timestamp_now().size() == 20);
    CHECK(utc_timestamp_now().back() == 'Z');
}

TEST_CASE("trained_model_id_valid: a directory and catalogue id") {
    CHECK(trained_model_id_valid("personalized"));
    CHECK(trained_model_id_valid("smollm2-lora.v2_1"));
    CHECK_FALSE(trained_model_id_valid(""));
    CHECK_FALSE(trained_model_id_valid("-lead"));
    CHECK_FALSE(trained_model_id_valid("Upper"));
    CHECK_FALSE(trained_model_id_valid("a/b"));
    CHECK_FALSE(trained_model_id_valid("..\\x"));
    CHECK_FALSE(trained_model_id_valid(std::string(65, 'a')));
}

TEST_CASE("provenance.json round-trips and refuses what it cannot vouch for") {
    const TrainedModel m = sample_model();
    std::string err;
    const auto back = parse_trained_provenance(format_trained_provenance(m), &err);
    REQUIRE(back);
    CHECK(back->id == m.id);
    CHECK(back->display == m.display);
    CHECK(back->base.id == "lfm25-350m");
    CHECK(back->base.file == "models/lfm25-350m");
    CHECK(back->base.sha256 == "3d10");
    CHECK(back->base.source == "catalogue");
    CHECK(back->method == "partial_ft");
    CHECK(back->created == m.created);
    CHECK(back->samples == 12);
    CHECK(back->retention_trained == doctest::Approx(1.8));
    CHECK(back->model_bytes == 42);

    CHECK_FALSE(parse_trained_provenance("{bad", &err));
    CHECK_FALSE(parse_trained_provenance(R"({"id":"a","display":"A"})", &err));
    CHECK(err == "provenance.json has no schema");
    CHECK_FALSE(parse_trained_provenance(R"({"schema":2,"id":"a","display":"A"})", &err));
    CHECK(err == "provenance.json schema 2 is not one this build reads");
    CHECK_FALSE(parse_trained_provenance(R"({"schema":1,"id":"A/","display":"A"})", &err));
    CHECK(err == "provenance.json has no valid id");
    CHECK_FALSE(parse_trained_provenance(R"({"schema":1,"id":"a"})", &err));
    CHECK(err == "provenance.json has no display name");
}

TEST_CASE("list_trained_models: complete models only, the reason for every other directory") {
    const TestTmpDir tmp;
    write_model(tmp.path, sample_model("personalized"));
    write_model(tmp.path, sample_model("half"), /*complete=*/false);
    TrainedModel wrong = sample_model("other");
    write_model(tmp.path, wrong);
    std::ofstream(tmp.path / "trained" / "other" / "provenance.json")
        << format_trained_provenance(sample_model("personalized"));
    fs::create_directories(tmp.path / "trained" / "Bad Name");
    std::ofstream(tmp.path / "trained" / "Bad Name" / "x") << "x";
    fs::create_directories(tmp.path / "trained" / "emptied"); // files removed: silent
    std::vector<std::string> skipped;
    const auto list = list_trained_models(tmp.path, &skipped);
    REQUIRE(list.size() == 1);
    CHECK(list[0].id == "personalized");
    REQUIRE(skipped.size() == 3);
    std::sort(skipped.begin(), skipped.end());
    CHECK(skipped[0] == "trained/Bad Name: not a trained model id");
    CHECK(skipped[1] == "trained/half: incomplete");
    CHECK(skipped[2] == "trained/other: provenance.json names personalized");
    CHECK(list_trained_models(tmp.path / "nowhere").empty());
}

TEST_CASE("local_model_dir: trained models load from trained/, everything else from models/") {
    const TestTmpDir tmp;
    write_model(tmp.path, sample_model());
    CHECK(local_model_dir(tmp.path, "personalized") == tmp.path / "trained" / "personalized");
    CHECK(local_model_dir(tmp.path, "lfm25-350m") == tmp.path / "models" / "lfm25-350m");
    CHECK(local_model_dir(tmp.path, "../trained/personalized") ==
          tmp.path / "models" / "../trained/personalized");
}

TEST_CASE("merge_trained_entries: origin, base, inheritance from a catalogue base only") {
    ManifestEntry base;
    base.name = L"lfm25-350m";
    base.role = L"coding";
    base.n_ctx = 4096;
    base.gpu_layers = 99;
    base.sampling.temperature = 0.1f;
    ManifestEntry op;
    op.name = L"op-model";
    op.role = L"coding";
    op.origin = ModelOrigin::Override;
    std::vector<ManifestEntry> catalogue{base, op};

    TrainedModel from_op = sample_model("from-op");
    from_op.base.id = "op-model";
    TrainedModel clash = sample_model("lfm25-350m");
    std::vector<std::string> skipped;
    merge_trained_entries(catalogue, {sample_model(), from_op, clash}, &skipped);
    REQUIRE(catalogue.size() == 4);
    REQUIRE(skipped.size() == 1);
    CHECK(skipped[0] == "trained/lfm25-350m: the catalogue already has this id");

    const ManifestEntry* t = FindManifestEntry(catalogue, L"personalized");
    REQUIRE(t);
    CHECK(t->origin == ModelOrigin::Trained);
    CHECK(t->base == L"lfm25-350m");
    CHECK(t->kind == L"gguf");
    CHECK(t->hf_base_url.empty());
    REQUIRE(t->files.size() == 1);
    CHECK(t->files[0].filename == L"model.gguf");
    CHECK(t->files[0].approx_bytes == 42);
    CHECK(t->role == L"coding");
    REQUIRE(t->sampling.temperature);
    CHECK(*t->sampling.temperature == doctest::Approx(0.1f));
    // Measured for the base file, not for these weights.
    CHECK(t->n_ctx == 0);
    CHECK(t->gpu_layers == 0);

    const ManifestEntry* o = FindManifestEntry(catalogue, L"from-op");
    REQUIRE(o);
    CHECK(o->base == L"op-model");
    CHECK(o->role.empty());
    CHECK(std::string(model_origin_name(ModelOrigin::Trained)) == "trained");
    CHECK(std::string(model_origin_name(ModelOrigin::Override)) == "override");
    CHECK(std::string(model_origin_name(ModelOrigin::Catalogue)) == "catalogue");
}

TEST_CASE("publish_trained_model: replaces a generation and rolls back an interrupted one") {
    const TestTmpDir tmp;
    const fs::path merged = tmp.path / "merged.gguf";
    const fs::path dir = tmp.path / "trained" / "personalized";
    std::ofstream(merged) << "first generation";
    std::string error;
    REQUIRE(publish_trained_model(tmp.path, sample_model(), merged, &error));
    CHECK(read(dir / "model.gguf") == "first generation");
    CHECK(read(dir / ".complete") == "ok");
    const auto first = parse_trained_provenance(read(dir / "provenance.json"));
    REQUIRE(first);
    CHECK(first->model_bytes == std::string("first generation").size());

    TrainedModel next = sample_model();
    next.samples = 20;
    std::ofstream(merged) << "second generation";
    REQUIRE(publish_trained_model(tmp.path, next, merged, &error));
    CHECK(read(dir / "model.gguf") == "second generation");
    const std::string second_provenance = read(dir / "provenance.json");
    CHECK(parse_trained_provenance(second_provenance)->samples == 20);
    for (const char* leftover : {".publish-stage", ".publish-pending", ".publish-done"})
        CHECK_FALSE(fs::exists(dir / leftover));

    // A power loss after the journal was committed, mid-swap.
    const fs::path journal = dir / ".publish-pending";
    fs::create_directory(journal);
    fs::rename(dir / "model.gguf", journal / "old-model");
    fs::copy_file(dir / "provenance.json", journal / "old-provenance");
    fs::copy_file(dir / ".complete", journal / "old-marker");
    fs::remove(dir / ".complete");
    std::ofstream(dir / "model.gguf") << "torn";
    std::ofstream(dir / "provenance.json") << "torn";
    REQUIRE(recover_trained_publication(tmp.path, "personalized", &error));
    CHECK(read(dir / "model.gguf") == "second generation");
    CHECK(read(dir / "provenance.json") == second_provenance);
    CHECK(read(dir / ".complete") == "ok");

    CHECK_FALSE(publish_trained_model(tmp.path, sample_model("../x"), merged, &error));
    CHECK(error == "invalid trained model id");
    std::ofstream(merged, std::ios::trunc).close();
    CHECK_FALSE(publish_trained_model(tmp.path, sample_model(), merged, &error));
    CHECK(read(dir / "model.gguf") == "second generation");
}
