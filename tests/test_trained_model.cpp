// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// trained_model.h: trained models kept apart from catalogue downloads.

#include "xllama/routing_policy.h"
#include "xllama/trained_model.h"
#include "xllama/utf8_utils.h"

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
    std::ofstream(dir / trained_weight_file(m)) << "weights";
    std::ofstream(dir / "provenance.json") << format_trained_provenance(m);
    if (complete)
        std::ofstream(dir / ".complete") << "ok";
}

// #1076: a LoRA adapter on a catalogue GGUF, applied at load.
TrainedModel adapter_model(const std::string& id = "coach-lora") {
    TrainedModel m = sample_model(id);
    m.display = "Coach (LoRA)";
    m.base = {"qwen25-coder-0.5b", "", "", "host marker job"};
    m.method = "lora_adapter";
    m.adapter = true;
    m.adapter_scale = 0.5;
    return m;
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
    CHECK_FALSE(parse_trained_provenance(R"({"schema":3,"id":"a","display":"A"})", &err));
    CHECK(err == "provenance.json schema 3 is not one this build reads");
    // A merged model is schema 1, which every build with trained models reads.
    CHECK(format_trained_provenance(m).find("\"schema\": 1,") != std::string::npos);
    CHECK(format_trained_provenance(m).find("adapter") == std::string::npos);
    CHECK_FALSE(back->adapter);
    CHECK_FALSE(parse_trained_provenance(R"({"schema":1,"id":"A/","display":"A"})", &err));
    CHECK(err == "provenance.json has no valid id");
    CHECK_FALSE(parse_trained_provenance(R"({"schema":1,"id":"a"})", &err));
    CHECK(err == "provenance.json has no display name");
}

TEST_CASE("provenance.json: an adapter is schema 2, names its base, and says its file") {
    const TrainedModel m = adapter_model();
    const std::string doc = format_trained_provenance(m);
    CHECK(doc.find("\"schema\": 2,") != std::string::npos);
    std::string err;
    const auto back = parse_trained_provenance(doc, &err);
    REQUIRE(back);
    CHECK(back->adapter);
    CHECK(back->adapter_scale == doctest::Approx(0.5));
    CHECK(back->base.id == "qwen25-coder-0.5b");
    CHECK(std::string(trained_weight_file(*back)) == "adapter.gguf");
    CHECK(std::string(trained_weight_file(sample_model())) == "model.gguf");

    const auto doc_with = [](const char* schema, const char* adapter, const char* base) {
        return std::string(R"({"schema":)") + schema + R"(,"id":"a","display":"A","base":{"id":")" +
               base + R"("},"adapter":)" + adapter + "}";
    };
    CHECK(parse_trained_provenance(doc_with("2", R"({"file":"adapter.gguf"})", "b"), &err));
    CHECK(
        parse_trained_provenance(doc_with("2", R"({"file":"adapter.gguf"})", "b"))->adapter_scale ==
        doctest::Approx(1.0));
    CHECK_FALSE(parse_trained_provenance(doc_with("1", R"({"file":"adapter.gguf"})", "b"), &err));
    CHECK(err == "provenance.json has an adapter that its schema cannot say");
    CHECK_FALSE(parse_trained_provenance(doc_with("2", R"({"file":"../x.gguf"})", "b"), &err));
    CHECK(err == "provenance.json adapter file is not adapter.gguf");
    CHECK_FALSE(
        parse_trained_provenance(doc_with("2", R"({"file":"adapter.gguf","scale":0})", "b"), &err));
    CHECK(err == "provenance.json adapter scale is not a positive number");
    CHECK_FALSE(parse_trained_provenance(
        doc_with("2", R"({"file":"adapter.gguf","scale":"1"})", "b"), &err));
    CHECK_FALSE(parse_trained_provenance(doc_with("2", R"({"file":"adapter.gguf"})", ""), &err));
    CHECK(err == "provenance.json adapter names no base catalogue model");
}

TEST_CASE("read_trained_model: the weight file the provenance names must be there") {
    const TestTmpDir tmp;
    write_model(tmp.path, adapter_model());
    std::string why;
    const auto a = read_trained_model(tmp.path, "coach-lora", &why);
    REQUIRE(a);
    CHECK(a->adapter);
    CHECK(why.empty());
    // A merged model's files under an adapter provenance: no adapter.gguf.
    TrainedModel merged = sample_model("mixed");
    write_model(tmp.path, merged);
    std::ofstream(tmp.path / "trained" / "mixed" / "provenance.json")
        << format_trained_provenance(adapter_model("mixed"));
    CHECK_FALSE(read_trained_model(tmp.path, "mixed", &why));
    CHECK(why == "incomplete: no adapter.gguf");
    CHECK_FALSE(read_trained_model(tmp.path, "absent", &why));
    CHECK(why.empty());
    CHECK_FALSE(read_trained_model(tmp.path, "../models", &why));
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
    CHECK(trained_adapter_base(*t).empty());
    CHECK(trained_adapter_base(base).empty());
}

TEST_CASE("merge_trained_entries: an adapter loads on its catalogue GGUF base") {
    ManifestEntry gguf;
    gguf.name = L"qwen25-coder-0.5b";
    gguf.kind = L"gguf";
    gguf.role = L"coding";
    gguf.n_ctx = 8192;
    gguf.gpu_layers = 24;
    gguf.headroom_mb = 300;
    ManifestEntry ort;
    ort.name = L"smollm2-360m-cpu-int4";
    ManifestEntry op;
    op.name = L"op-gguf";
    op.kind = L"gguf";
    op.origin = ModelOrigin::Override;
    std::vector<ManifestEntry> catalogue{gguf, ort, op};

    TrainedModel on_ort = adapter_model("on-ort");
    on_ort.base.id = "smollm2-360m-cpu-int4";
    TrainedModel on_op = adapter_model("on-op");
    on_op.base.id = "op-gguf";
    TrainedModel on_nothing = adapter_model("on-nothing");
    on_nothing.base.id = "not-there";
    std::vector<std::string> skipped;
    merge_trained_entries(catalogue, {adapter_model(), on_ort, on_op, on_nothing}, &skipped);
    REQUIRE(catalogue.size() == 4);
    REQUIRE(skipped.size() == 3);
    CHECK(skipped[0] ==
          "trained/on-ort: its base smollm2-360m-cpu-int4 is not a catalogue GGUF model");
    CHECK(skipped[1] == "trained/on-op: its base op-gguf is not a catalogue GGUF model");
    CHECK(skipped[2] == "trained/on-nothing: its base not-there is not a catalogue GGUF model");

    const ManifestEntry* a = FindManifestEntry(catalogue, L"coach-lora");
    REQUIRE(a);
    CHECK(a->origin == ModelOrigin::Trained);
    CHECK(a->kind == L"gguf");
    CHECK(a->lora == L"adapter.gguf");
    CHECK(a->lora_scale == doctest::Approx(0.5));
    REQUIRE(a->files.size() == 1);
    CHECK(a->files[0].filename == L"adapter.gguf");
    // The base file is what loads, so its measured limits hold.
    CHECK(a->n_ctx == 8192);
    CHECK(a->gpu_layers == 24);
    CHECK(a->headroom_mb == 300);
    CHECK(a->role == L"coding");
    CHECK(trained_adapter_base(*a) == L"qwen25-coder-0.5b");
}

TEST_CASE("publish_trained_model: an adapter is uploaded, not published from a run") {
    const TestTmpDir tmp;
    const fs::path file = tmp.path / "adapter.gguf";
    std::ofstream(file) << "lora";
    std::string err;
    CHECK_FALSE(publish_trained_model(tmp.path, adapter_model(), file, &err));
    CHECK(err == "an adapter model is published by uploading its directory");
    CHECK_FALSE(fs::exists(tmp.path / "trained" / "coach-lora"));
    // Nor are merged weights published over an adapter of the same id.
    write_model(tmp.path, adapter_model());
    TrainedModel merged = sample_model("coach-lora");
    CHECK_FALSE(publish_trained_model(tmp.path, merged, file, &err));
    CHECK(err == "trained model coach-lora is a LoRA adapter; merged weights do not replace it");
    CHECK(read_trained_model(tmp.path, "coach-lora")->adapter);
    CHECK_FALSE(fs::exists(tmp.path / "trained" / "coach-lora" / "model.gguf"));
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
    REQUIRE(recover_trained_model(tmp.path, "personalized", &error));
    CHECK(read(dir / "model.gguf") == "second generation");
    CHECK(read(dir / "provenance.json") == second_provenance);
    CHECK(read(dir / ".complete") == "ok");

    CHECK_FALSE(publish_trained_model(tmp.path, sample_model("../x"), merged, &error));
    CHECK(error == "invalid trained model id");
    std::ofstream(merged, std::ios::trunc).close();
    CHECK_FALSE(publish_trained_model(tmp.path, sample_model(), merged, &error));
    CHECK(read(dir / "model.gguf") == "second generation");
}

TEST_CASE("remove_trained_model: removes the directory and the model leaves the listing") {
    const TestTmpDir tmp;
    write_model(tmp.path, sample_model("personalized"));
    write_model(tmp.path, sample_model("other"));
    ModelWriteGate writers;
    std::string error;
    CHECK(remove_trained_model(tmp.path, "personalized", writers, {"lfm25-350m", "lfm25-350m"},
                               &error) == TrainedRemoval::Removed);
    CHECK_FALSE(fs::exists(tmp.path / "trained" / "personalized"));
    const auto list = list_trained_models(tmp.path);
    REQUIRE(list.size() == 1);
    CHECK(list[0].id == "other");
    CHECK_FALSE(writers.busy()); // the permit is released
    CHECK(local_model_dir(tmp.path, "personalized") == tmp.path / "models" / "personalized");
}

TEST_CASE("remove_trained_model: unknown and invalid ids change nothing") {
    const TestTmpDir tmp;
    write_model(tmp.path, sample_model());
    fs::create_directories(tmp.path / "models" / "lfm25-350m");
    std::ofstream(tmp.path / "models" / "lfm25-350m" / "model.gguf") << "catalogue";
    fs::create_directories(tmp.path / "trained" / "emptied");
    ModelWriteGate writers;
    CHECK(remove_trained_model(tmp.path, "nothing-here", writers, {}) == TrainedRemoval::NotFound);
    CHECK(remove_trained_model(tmp.path, "emptied", writers, {}) == TrainedRemoval::NotFound);
    // A catalogue download is not under trained\, whatever its id.
    CHECK(remove_trained_model(tmp.path, "lfm25-350m", writers, {}) == TrainedRemoval::NotFound);
    for (const char* id : {"", "..", "../models/lfm25-350m", "..\\models\\lfm25-350m",
                           "personalized/", "/abs", "Personalized"})
        CHECK(remove_trained_model(tmp.path, id, writers, {}) == TrainedRemoval::InvalidId);
    CHECK(fs::exists(tmp.path / "models" / "lfm25-350m" / "model.gguf"));
    CHECK(fs::exists(tmp.path / "trained" / "emptied"));
    CHECK(list_trained_models(tmp.path).size() == 1);
}

TEST_CASE("trained_model_in_use: the resident model, then the selected one") {
    CHECK(trained_model_in_use("personalized", {"personalized", ""}) == TrainedRemoval::Resident);
    CHECK(trained_model_in_use("personalized", {"", "personalized"}) == TrainedRemoval::Selected);
    CHECK(trained_model_in_use("personalized", {"personalized", "personalized"}) ==
          TrainedRemoval::Resident);
    CHECK_FALSE(trained_model_in_use("personalized", {"lfm25-350m", "lfm25-350m"}));
    CHECK_FALSE(trained_model_in_use("personalized", {}));
    CHECK_FALSE(trained_model_in_use("", {}));
}

TEST_CASE("remove_trained_model: refuses the app's selected model") {
    const TestTmpDir tmp;
    write_model(tmp.path, sample_model());
    ModelWriteGate writers;
    CHECK(remove_trained_model(tmp.path, "personalized", writers, {"", "personalized"}) ==
          TrainedRemoval::Selected);
    CHECK_FALSE(writers.busy());
    CHECK(list_trained_models(tmp.path).size() == 1);
    CHECK_FALSE(fs::exists(tmp.path / "trained" / "personalized" / ".removing"));
}

TEST_CASE("remove_trained_model: refuses the resident model and a busy writer") {
    const TestTmpDir tmp;
    write_model(tmp.path, sample_model());
    const fs::path dir = tmp.path / "trained" / "personalized";
    ModelWriteGate writers;
    CHECK(remove_trained_model(tmp.path, "personalized", writers, {"personalized", ""}) ==
          TrainedRemoval::Resident);
    CHECK_FALSE(writers.busy());
    {
        const ModelWriteGate::Permit download = writers.try_acquire();
        REQUIRE(download.owns_lock());
        CHECK(remove_trained_model(tmp.path, "personalized", writers, {}) ==
              TrainedRemoval::WriterBusy);
    }
    for (const char* name : {"model.gguf", "provenance.json", ".complete"})
        CHECK(fs::exists(dir / name));
    CHECK_FALSE(fs::exists(dir / ".removing"));
    CHECK(list_trained_models(tmp.path).size() == 1);
    CHECK(remove_trained_model(tmp.path, "personalized", writers, {}) == TrainedRemoval::Removed);
}

TEST_CASE("remove_trained_model: an interrupted removal is not listed and is finished later") {
    const TestTmpDir tmp;
    const fs::path dir = tmp.path / "trained" / "personalized";
    // A power loss after the marker, before the files went: the listing
    // ignores the directory even though .complete is still there.
    write_model(tmp.path, sample_model());
    std::ofstream(dir / ".removing") << "ok";
    std::vector<std::string> skipped;
    CHECK(list_trained_models(tmp.path, &skipped).empty());
    REQUIRE(skipped.size() == 1);
    CHECK(skipped[0] == "trained/personalized: being removed");
    // A later removal finishes it.
    ModelWriteGate writers;
    CHECK(remove_trained_model(tmp.path, "personalized", writers, {}) == TrainedRemoval::Removed);
    CHECK_FALSE(fs::exists(dir));

    // Startup recovery finishes it too, and leaves the other models alone.
    write_model(tmp.path, sample_model());
    write_model(tmp.path, sample_model("kept"));
    std::ofstream(dir / ".removing") << "ok";
    fs::remove(dir / ".complete");
    fs::remove(dir / "provenance.json");
    std::string error;
    REQUIRE(recover_trained_models(tmp.path, &error));
    CHECK_FALSE(fs::exists(dir));
    const auto list = list_trained_models(tmp.path);
    REQUIRE(list.size() == 1);
    CHECK(list[0].id == "kept");
    CHECK(recover_trained_models(tmp.path / "nowhere", &error));
}

TEST_CASE("publish_trained_model: finishes an interrupted removal of the same id first") {
    const TestTmpDir tmp;
    const fs::path dir = tmp.path / "trained" / "personalized";
    write_model(tmp.path, sample_model());
    std::ofstream(dir / ".removing") << "ok";
    std::ofstream(dir / "stale.bin") << "left by the removal";
    const fs::path merged = tmp.path / "merged.gguf";
    std::ofstream(merged) << "new generation";
    std::string error;
    REQUIRE(publish_trained_model(tmp.path, sample_model(), merged, &error));
    CHECK_FALSE(fs::exists(dir / ".removing"));
    CHECK_FALSE(fs::exists(dir / "stale.bin"));
    CHECK(read(dir / "model.gguf") == "new generation");
    CHECK(list_trained_models(tmp.path).size() == 1);
}

TEST_CASE("recover_trained_models: drops a directory emptied over the Device Portal") {
    const TestTmpDir tmp;
    write_model(tmp.path, sample_model());
    fs::create_directories(tmp.path / "trained" / "emptied");
    std::string err;
    CHECK(recover_trained_models(tmp.path, &err));
    CHECK_FALSE(fs::exists(tmp.path / "trained" / "emptied"));
    CHECK(fs::exists(tmp.path / "trained" / "personalized" / "model.gguf"));
}

// The one presence rule of GET /v1/models and of every LAN request that names a
// model: a trained model is served like a download, whatever its role.
TEST_CASE("local_model_servable: downloads, trained models, and adapters on a present base") {
    const TestTmpDir tmp;
    const auto put = [&](const fs::path& rel, const char* text = "x") {
        fs::create_directories((tmp.path / rel).parent_path());
        std::ofstream(tmp.path / rel) << text;
    };
    put("models/lfm25-350m/LFM2.5-350M-Q4_0.gguf");
    put("models/smollm2-360m-cpu-int4/genai_config.json");
    fs::create_directories(tmp.path / "models" / "empty");
    put("models/only-adapter/adapter.gguf"); // a bare runtime-LoRA file is not a model
    write_model(tmp.path, sample_model("personalized-20261202-210000"));
    write_model(tmp.path, sample_model("half"), /*complete=*/false);
    TrainedModel on_present = adapter_model("lora-present");
    on_present.base.id = "lfm25-350m";
    write_model(tmp.path, on_present);
    TrainedModel on_missing = adapter_model("lora-missing"); // base qwen25-coder-0.5b absent
    write_model(tmp.path, on_missing);

    CHECK(local_model_servable(tmp.path, "lfm25-350m"));
    CHECK(local_model_servable(tmp.path, "smollm2-360m-cpu-int4"));
    CHECK(local_model_servable(tmp.path, "personalized-20261202-210000"));
    CHECK(local_model_servable(tmp.path, "lora-present"));
    CHECK_FALSE(local_model_servable(tmp.path, "lora-missing"));
    CHECK_FALSE(local_model_servable(tmp.path, "half"));
    CHECK_FALSE(local_model_servable(tmp.path, "empty"));
    CHECK_FALSE(local_model_servable(tmp.path, "only-adapter"));
    CHECK_FALSE(local_model_servable(tmp.path, "absent"));
    for (const char* raw : {"", ".", "..", "../models/lfm25-350m", "models\\lfm25-350m", "C:x"})
        CHECK_FALSE(local_model_servable(tmp.path, raw));

    CHECK(local_servable_model_ids(tmp.path) ==
          std::vector<std::string>{"lfm25-350m", "lora-present", "personalized-20261202-210000",
                                   "smollm2-360m-cpu-int4"});
    CHECK(local_servable_model_ids(tmp.path / "nowhere").empty());
}

// Presence is not the role: a trained model keeps its base's chat role, so the
// embedding and rerank routes, which check the catalogue role, still refuse it.
TEST_CASE("merge_trained_entries: a trained chat model is neither an embedding nor a reranker") {
    ManifestEntry chat;
    chat.name = L"lfm25-350m";
    chat.kind = L"gguf";
    std::vector<ManifestEntry> catalogue{chat};
    TrainedModel lora = adapter_model("lora-present");
    lora.base.id = "lfm25-350m";
    merge_trained_entries(catalogue, {sample_model("personalized"), lora});
    for (const wchar_t* id : {L"personalized", L"lora-present"}) {
        const ManifestEntry* e = FindManifestEntry(catalogue, id);
        REQUIRE(e);
        const std::string role = wstring_to_utf8(e->role);
        CHECK(role_is_chat(role));
        CHECK_FALSE(role_is_embedding(role));
        CHECK_FALSE(role_is_rerank(role));
    }
}
