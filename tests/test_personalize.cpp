// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/personalize.h"
#include "xllama/training.h"

#include "test_tmpdir.h"
#include "xllama/local_knob.h"
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace xllama;

TEST_CASE("last_block_param_filter: SmolLM2-360M shape (block 31)") {
    const auto f = last_block_param_filter(31);
    REQUIRE(f.size() == 6);
    CHECK(f[0] == "blk.31.attn_q.weight");
    CHECK(f[1] == "blk.31.attn_output.weight");
    CHECK(f[2] == "blk.31.ffn_gate.weight");
    CHECK(f[3] == "blk.31.ffn_up.weight");
    CHECK(f[4] == "blk.31.ffn_down.weight");
    CHECK(f[5] == "output_norm.weight");
    // Must not include K/V (no backward through set_rows on this pin).
    for (const auto& p : f) {
        CHECK(p.find("attn_k") == std::string::npos);
        CHECK(p.find("attn_v") == std::string::npos);
    }
}

TEST_CASE("last_block_param_filter: negative returns empty") {
    CHECK(last_block_param_filter(-1).empty());
}

TEST_CASE("guess_last_block_from_model_id: known catalogue ids") {
    CHECK(guess_last_block_from_model_id("smollm2-360m-cpu-int4") == 31);
    CHECK(guess_last_block_from_model_id("training/base-f16.gguf") == 31);
    CHECK(guess_last_block_from_model_id("models/smollm2-1.7b-cpu-int4") == 23);
    CHECK(guess_last_block_from_model_id("lfm25-350m") == -1);
}

TEST_CASE("build_personalize_job: happy path matches device-train recipe") {
    PersonalizeSpec spec;
    spec.base_model = "training/base-f16.gguf";
    spec.dataset_path = "training/samples.jsonl";
    spec.out_dir = "training/out/personalized";
    TrainingJob job;
    std::string err;
    REQUIRE(build_personalize_job(spec, job, &err));
    CHECK(err.empty());
    CHECK(job.method == TrainMethod::PartialFt);
    CHECK(job.device == TrainDevice::Device);
    CHECK(job.epochs == 8);
    CHECK(job.n_ctx_train == 256);
    CHECK(job.param_filter == last_block_param_filter(31));
    CHECK(job.base_model == "training/base-f16.gguf");
    CHECK(job.max_retention_loss_increase == kPersonalizeMaxRetentionLossIncrease);
    CHECK(validate_training_job(job));
}

TEST_CASE("build_personalize_job: rejects empty base and unknown last_block") {
    PersonalizeSpec spec;
    TrainingJob job;
    std::string err;
    CHECK_FALSE(build_personalize_job(spec, job, &err));
    CHECK(err.find("base_model") != std::string::npos);

    spec.base_model = "lfm25-350m";
    err.clear();
    CHECK_FALSE(build_personalize_job(spec, job, &err));
    CHECK(err.find("last_block") != std::string::npos);

    spec.last_block = 15;
    err.clear();
    REQUIRE(build_personalize_job(spec, job, &err));
    CHECK(job.param_filter[0] == "blk.15.attn_q.weight");
}

TEST_CASE("format_personalize_job_json: round-trips through the job parser") {
    PersonalizeSpec spec;
    spec.base_model = "training/base-f16.gguf";
    TrainingJob job;
    REQUIRE(build_personalize_job(spec, job));
    const std::string json = format_personalize_job_json(job);
    TrainingJob parsed;
    std::string err;
    REQUIRE(parse_training_job_json(json, parsed, &err));
    CHECK(err.empty());
    CHECK(parsed.method == TrainMethod::PartialFt);
    CHECK(parsed.device == TrainDevice::Device);
    CHECK(parsed.base_model == job.base_model);
    CHECK(parsed.param_filter == job.param_filter);
    CHECK(parsed.epochs == job.epochs);
    CHECK(parsed.max_retention_loss_increase == job.max_retention_loss_increase);
}

TEST_CASE("count_preference_samples: by origin, skipping dislike, empty and unlabelled lines") {
    const TestTmpDir tmp;
    const std::string path = (tmp.path / "samples.jsonl").string();
    {
        std::ofstream out(path);
        out << R"({"origin":"gui","label":"like","messages":[{"role":"user","content":"a"}]})"
            << "\n";
        out << R"({"origin":"gui","label":"dislike","messages":[{"role":"user","content":"b"}]})"
            << "\n";
        out << R"({"origin":"lan","label":"correction","messages":[{"role":"user","content":"c"}],)"
            << R"("preferred_assistant":"fixed"})"
            << "\n";
        // A correction with no text is not a sample the engine trains on.
        out << R"({"origin":"gui","label":"correction","messages":[{"role":"user","content":"e"}]})"
            << "\n";
        // Message text that looks like a dislike label is the sender's text, not a label.
        out << R"({"origin":"gui","label":"like","messages":[{"role":"user","content":"\"label\":\"dislike\""}]})"
            << "\n";
        // A label inside a message is not a top-level label.
        out << R"({"origin":"gui","messages":[{"role":"user","content":"\"label\":\"like\""}]})"
            << "\n";
        // Written before origins were recorded: the less trusted origin.
        out << R"({"label":"like","messages":[{"role":"user","content":"d"}]})"
            << "\n";
        out << "\n";
        out << "not-json\n";
    }
    const PreferenceSampleCounts counts = count_preference_samples(path);
    CHECK(counts.gui == 2);
    CHECK(counts.lan == 2);
    CHECK(counts.usable(false) == 2);
    CHECK(counts.usable(true) == 4);
    const PreferenceSampleCounts none = count_preference_samples("no-such-file.jsonl");
    CHECK(none.gui == 0);
    CHECK(none.lan == 0);
}

TEST_CASE("format_sample_counts: what a run uses, and what it leaves out") {
    PreferenceSampleCounts counts;
    CHECK(format_sample_counts(counts, false) == "0 samples rated on the pad");
    counts.gui = 1;
    CHECK(format_sample_counts(counts, false) == "1 sample rated on the pad");
    CHECK(format_sample_counts(counts, true) == "1 sample rated on the pad");
    counts.lan = 1;
    CHECK(format_sample_counts(counts, false) ==
          "1 sample rated on the pad; 1 more, sent over the LAN or saved before origins were "
          "recorded, is not used");
    counts.gui = 3;
    counts.lan = 5;
    CHECK(format_sample_counts(counts, false) ==
          "3 samples rated on the pad; 5 more, sent over the LAN or saved before origins were "
          "recorded, are not used");
    CHECK(format_sample_counts(counts, true) ==
          "8 samples: 3 rated on the pad, 5 from the LAN or older");
}

TEST_CASE("build_personalize_job: pad samples only unless the user opted in to LAN ones") {
    PersonalizeSpec spec;
    spec.base_model = "training/base-f16.gguf";
    TrainingJob job;
    std::string err;
    REQUIRE_MESSAGE(build_personalize_job(spec, job, &err), err);
    CHECK(job.gui_samples_only);
    CHECK(format_personalize_job_json(job).find("\"gui_samples_only\": true") != std::string::npos);

    spec.include_lan_samples = true;
    REQUIRE_MESSAGE(build_personalize_job(spec, job, &err), err);
    CHECK_FALSE(job.gui_samples_only);
    const std::string written = format_personalize_job_json(job);
    CHECK(written.find("\"gui_samples_only\": false") != std::string::npos);

    // The file the app writes is the job the engine reads back.
    TrainingJob parsed;
    REQUIRE_MESSAGE(parse_training_job_json(written, parsed, &err), err);
    CHECK_FALSE(parsed.gui_samples_only);
}

TEST_CASE("parse_train_result_done") {
    CHECK(parse_train_result_done("ok\n") == "ok");
    CHECK(parse_train_result_done("  fail") == "fail");
    CHECK(parse_train_result_done("").empty());
    CHECK(parse_train_result_done("maybe").empty());
}

TEST_CASE("format_train_progress_json: stable keys") {
    DeviceTrainProgress p;
    p.stage = TrainStage::Train;
    p.epoch = 2;
    p.epochs = 8;
    p.ibatch = 10;
    p.ibatch_max = 10;
    p.loss = 1.5;
    p.elapsed_s = 61.26;
    const std::string j = format_train_progress_json(p);
    CHECK(j.find("\"fraction\":0.3250") != std::string::npos); // 0.15 + 0.70 * 2 / 8
    CHECK(j.find("\"elapsed_s\":61.3") != std::string::npos);
    p.stage = TrainStage::RetentionCheck;
    CHECK(format_train_progress_json(p).find("\"stage\":\"retention_check\"") != std::string::npos);
    CHECK(j.find("\"stage\":\"train\"") != std::string::npos);
    CHECK(j.find("\"epoch\":2") != std::string::npos);
    CHECK(j.find("\"epochs\":8") != std::string::npos);
    CHECK(j.find("\"loss\":1.500000") != std::string::npos);
}

namespace {
DeviceTrainProgress snapshot(TrainStage stage, int epoch = 0, int64_t ibatch = 0,
                             double elapsed_s = 0.0) {
    DeviceTrainProgress p;
    p.stage = stage;
    p.epoch = epoch;
    p.epochs = 8;
    p.ibatch = ibatch;
    p.ibatch_max = epoch > 0 ? 40 : 0;
    p.loss = 1.9234;
    p.elapsed_s = elapsed_s;
    return p;
}
} // namespace

TEST_CASE("train_progress_fraction: never decreases along a run and stays in [0, 1]") {
    std::vector<DeviceTrainProgress> run = {snapshot(TrainStage::Prepare),
                                            snapshot(TrainStage::RetentionBase),
                                            snapshot(TrainStage::Train)};
    for (int epoch = 1; epoch <= 8; ++epoch)
        for (int64_t batch = 1; batch <= 40; ++batch)
            run.push_back(snapshot(TrainStage::Train, epoch, batch));
    run.push_back(snapshot(TrainStage::RetentionCheck, 8));
    run.push_back(snapshot(TrainStage::ExportAdapter, 8));
    run.push_back(snapshot(TrainStage::Evaluate, 8));
    double last = 0.0;
    for (const auto& p : run) {
        const double f = train_progress_fraction(p);
        CHECK(f >= last);
        CHECK(f >= 0.0);
        CHECK(f <= 1.0);
        last = f;
    }
    CHECK(train_progress_fraction(snapshot(TrainStage::Prepare)) == doctest::Approx(0.0));
    CHECK(train_progress_fraction(snapshot(TrainStage::RetentionBase)) == doctest::Approx(0.05));
    CHECK(train_progress_fraction(snapshot(TrainStage::Train)) == doctest::Approx(0.15));
    CHECK(train_progress_fraction(snapshot(TrainStage::Train, 4, 40)) == doctest::Approx(0.50));
    CHECK(train_progress_fraction(snapshot(TrainStage::Train, 8, 40)) == doctest::Approx(0.85));
    CHECK(train_progress_fraction(snapshot(TrainStage::RetentionCheck, 8)) ==
          doctest::Approx(0.85));
    CHECK(train_progress_fraction(snapshot(TrainStage::ExportAdapter, 8)) == doctest::Approx(0.95));

    // Out-of-range counters are clamped, not trusted.
    DeviceTrainProgress wild = snapshot(TrainStage::Train, 12, 400);
    CHECK(train_progress_fraction(wild) == doctest::Approx(0.85));
    wild.epochs = 0;
    CHECK(train_progress_fraction(wild) == doctest::Approx(0.15));
}

TEST_CASE("format_train_status: one line per stage, clock from one second on") {
    CHECK(format_train_status(snapshot(TrainStage::Prepare)) == "Preparing your feedback…");
    CHECK(format_train_status(snapshot(TrainStage::RetentionBase, 0, 0, 42.9)) ==
          "Measuring the model before training… · 0:42 elapsed");
    CHECK(format_train_status(snapshot(TrainStage::Train, 0, 0, 61)) == "Training… · 1:01 elapsed");
    CHECK(format_train_status(snapshot(TrainStage::RetentionCheck, 8, 0, 3725)) ==
          "Checking what the model remembers… · 1:02:05 elapsed");
    CHECK(format_train_status(snapshot(TrainStage::ExportAdapter, 8, 0, 0.4)) ==
          "Saving the personalized model…");
    CHECK(format_train_status(snapshot(TrainStage::Evaluate, 8)) ==
          "Testing the personalized model…");
}

TEST_CASE("format_train_status: time left appears after the first epoch, from the train pace") {
    DeviceTrainProgress first = snapshot(TrainStage::Train, 1, 12, 134);
    first.train_started_s = 100;
    CHECK(format_train_status(first) ==
          "Training · epoch 1/8 · batch 12/40 · loss 1.92 · 2:14 elapsed");

    // 3 of 8 epochs done in 180 s of training: 300 s left, whatever came before.
    DeviceTrainProgress later = snapshot(TrainStage::Train, 3, 40, 1180);
    later.train_started_s = 1000;
    CHECK(format_train_status(later) ==
          "Training · epoch 3/8 · batch 40/40 · loss 1.92 · 19:40 elapsed · ~5 min left");

    DeviceTrainProgress nearly = snapshot(TrainStage::Train, 8, 20, 300);
    nearly.train_started_s = 0;
    CHECK(format_train_status(nearly) ==
          "Training · epoch 8/8 · batch 20/40 · loss 1.92 · 5:00 elapsed · under a minute left");

    DeviceTrainProgress done = snapshot(TrainStage::Train, 8, 40, 300);
    CHECK(format_train_status(done) ==
          "Training · epoch 8/8 · batch 40/40 · loss 1.92 · 5:00 elapsed");
}

TEST_CASE("make_train_outcome and format_train_outcome: the five ways a run ends") {
    TrainingResult ok;
    ok.success = true;
    ok.retention_loss_base = 1.68;
    ok.retention_loss_trained = 1.83;

    const TrainOutcome published = make_train_outcome(ok, true, "", 1.5);
    CHECK(published.kind == TrainOutcomeKind::Published);
    CHECK(std::string(train_outcome_name(published.kind)) == "published");
    CHECK(format_train_outcome(published) ==
          "Personalized model ready · retention +0.15 (limit 1.5)");

    TrainingResult no_gate;
    no_gate.success = true;
    CHECK(format_train_outcome(make_train_outcome(no_gate, true, "", 0.0)) ==
          "Personalized model ready");

    const TrainOutcome unpublished = make_train_outcome(ok, false, "disk full", 1.5);
    CHECK(unpublished.kind == TrainOutcomeKind::PublishFailed);
    CHECK(std::string(train_outcome_name(unpublished.kind)) == "publish_failed");
    CHECK(format_train_outcome(unpublished) == "Train OK but publish failed: disk full");

    TrainingResult drifted;
    drifted.retention_loss_base = 1.68;
    drifted.retention_loss_trained = 3.78;
    drifted.error_msg = "retention: loss on the base model's own text rose";
    const TrainOutcome rejected = make_train_outcome(drifted, false, "", 1.5);
    CHECK(rejected.kind == TrainOutcomeKind::RetentionRejected);
    CHECK(std::string(train_outcome_name(rejected.kind)) == "retention_rejected");
    CHECK(format_train_outcome(rejected) ==
          "Not published: the model drifted too far from what it knew (+2.10, limit 1.5). "
          "The model you were using is unchanged.");

    TrainingResult stopped;
    stopped.aborted = true;
    stopped.error_msg = "train: aborted by caller";
    const TrainOutcome cancelled = make_train_outcome(stopped, false, "", 1.5);
    CHECK(cancelled.kind == TrainOutcomeKind::Cancelled);
    CHECK(std::string(train_outcome_name(cancelled.kind)) == "cancelled");
    CHECK(format_train_outcome(cancelled) == "Training cancelled. Nothing was changed.");
    CHECK(format_train_outcome_json(cancelled) ==
          "{\"outcome\":\"cancelled\",\"message\":\"Training cancelled. Nothing was changed.\"}");

    // A failure after the gate passed keeps its own reason: the two readings
    // are within the limit, so it is not a rejection.
    TrainingResult export_failed = ok;
    export_failed.success = false;
    export_failed.error_msg = "export: merged GGUF write failed";
    const TrainOutcome failed = make_train_outcome(export_failed, false, "", 1.5);
    CHECK(failed.kind == TrainOutcomeKind::Failed);
    CHECK(std::string(train_outcome_name(failed.kind)) == "failed");
    CHECK(format_train_outcome(failed) == "Training failed: export: merged GGUF write failed");

    // An aborted run is cancelled even when the text says otherwise, and an
    // error text that mentions retention is not what makes a rejection.
    TrainingResult text_only;
    text_only.error_msg = "retention: failed to tokenize the reference text";
    CHECK(make_train_outcome(text_only, false, "", 1.5).kind == TrainOutcomeKind::Failed);
}

TEST_CASE("personalized: a pre-provenance model moves to trained/ and leaves the override") {
    namespace fs = std::filesystem;
    const TestTmpDir tmp;
    const auto& root = tmp.path;
    const auto legacy = root / "models" / "personalized";
    fs::create_directories(legacy);
    std::ofstream(legacy / "model.gguf") << "old weights";
    std::ofstream(legacy / ".complete") << "ok";
    std::ofstream(root / "manifest.json")
        << R"({"models":[{"name":"custom","display":"Mine"},{"name":"personalized","kind":"gguf"}]})";
    std::string error;
    REQUIRE(recover_trained_storage(root, &error));
    CHECK_FALSE(fs::exists(legacy));
    const auto trained = list_trained_models(root);
    REQUIRE(trained.size() == 1);
    CHECK(trained[0].id == "personalized");
    CHECK(trained[0].base.id.empty());
    CHECK(trained[0].base.source.find("not recorded") == 0);
    CHECK(trained[0].model_bytes == std::string("old weights").size());
    std::ifstream m(root / "manifest.json");
    const std::string manifest(std::istreambuf_iterator<char>(m), {});
    CHECK(manifest.find("custom") != manifest.npos);
    CHECK(manifest.find("personalized") == manifest.npos);
    // Idempotent: nothing left to move.
    REQUIRE(recover_trained_storage(root, &error));
    CHECK(list_trained_models(root).size() == 1);
}

TEST_CASE("personalized: an interrupted old-layout publication rolls back before the move") {
    namespace fs = std::filesystem;
    const TestTmpDir tmp;
    const auto& root = tmp.path;
    const auto legacy = root / "models" / "personalized";
    const auto journal = legacy / ".publish-pending";
    fs::create_directories(journal);
    std::ofstream(journal / "old-model") << "previous weights";
    std::ofstream(journal / "old-marker") << "ok";
    std::ofstream(journal / "old-manifest") << R"({"models":[{"name":"custom"}]})";
    std::ofstream(legacy / "model.gguf") << "half-written";
    std::ofstream(root / "manifest.json") << "interrupted manifest";
    std::string error;
    REQUIRE(recover_trained_storage(root, &error));
    const auto trained = list_trained_models(root);
    REQUIRE(trained.size() == 1);
    std::ifstream w(root / "trained" / "personalized" / "model.gguf");
    CHECK(std::string(std::istreambuf_iterator<char>(w), {}) == "previous weights");
    std::ifstream m(root / "manifest.json");
    CHECK(std::string(std::istreambuf_iterator<char>(m), {}).find("custom") != std::string::npos);
}

TEST_CASE("personalized: nothing to migrate is success and leaves other files alone") {
    const TestTmpDir tmp;
    std::ofstream(tmp.path / "manifest.json") << R"({"models":[{"name":"custom"}]})";
    std::string error;
    REQUIRE(recover_trained_storage(tmp.path, &error));
    CHECK(list_trained_models(tmp.path).empty());
    std::ifstream m(tmp.path / "manifest.json");
    CHECK(std::string(std::istreambuf_iterator<char>(m), {}) ==
          R"({"models":[{"name":"custom"}]})");
}

TEST_CASE("personalize_base_provenance: catalogue pin, sidecar, or an honest unknown") {
    ManifestEntry cat;
    cat.name = L"smollm2-360m-q4km";
    cat.files = {ModelFile{L"LICENSE", L"", 1, L"aa", L"licence"},
                 ModelFile{L"m.gguf", L"", 2, L"bb", L""}};
    TrainedBase b = personalize_base_provenance("models/smollm2-360m-q4km", &cat, "");
    CHECK(b.id == "smollm2-360m-q4km");
    CHECK(b.sha256 == "bb");
    CHECK(b.source == "catalogue");
    cat.origin = ModelOrigin::Override; // an operator entry is not a catalogue base
    b = personalize_base_provenance("models/smollm2-360m-q4km", &cat, "");
    CHECK(b.id.empty());
    b = personalize_base_provenance(
        "training/base-f16.gguf", nullptr,
        R"({"source":"hf:HuggingFaceTB/SmolLM2-360M-Instruct f16","base":"smollm2-360m"})");
    CHECK(b.file == "training/base-f16.gguf");
    CHECK(b.source == "hf:HuggingFaceTB/SmolLM2-360M-Instruct f16");
    CHECK(b.id == "smollm2-360m");
    b = personalize_base_provenance("training/base-f16.gguf", nullptr, "");
    CHECK(b.id.empty());
    CHECK(b.source.find("no training/base-f16.json") != std::string::npos);
}

TEST_CASE("publish_personalized_model: publishes with provenance and drops the merged duplicate") {
    namespace fs = std::filesystem;
    const TestTmpDir tmp;
    const auto merged = tmp.path / "training" / "out" / "personalized" / "merged.gguf";
    fs::create_directories(merged.parent_path());
    std::ofstream(merged) << "trained generation";
    TrainOutcome outcome;
    outcome.retention_base = 1.6;
    outcome.retention_trained = 1.8;
    outcome.retention_limit = 1.5;
    TrainedBase base;
    base.file = "training/base-f16.gguf";
    base.source = "hf:x";
    const PersonalizeTarget target{"personalized-20261201-210000",
                                   "Personalized 2026-12-01 21:00 UTC"};
    const TrainedModel meta =
        make_personalized_model(target, base, "2026-12-01T21:00:00Z", 12, outcome);
    std::string error;
    REQUIRE(publish_personalized_model(tmp.path, meta, merged, &error));
    CHECK_FALSE(fs::exists(merged));
    const auto trained = list_trained_models(tmp.path);
    REQUIRE(trained.size() == 1);
    CHECK(trained[0].id == "personalized-20261201-210000");
    CHECK(trained[0].display == "Personalized 2026-12-01 21:00 UTC");
    CHECK(trained[0].samples == 12);
    CHECK(trained[0].created == "2026-12-01T21:00:00Z");
    CHECK(trained[0].retention_trained == doctest::Approx(1.8));
    CHECK(trained[0].base.source == "hf:x");
    CHECK_FALSE(fs::exists(tmp.path / "models" / "personalized"));
    CHECK_FALSE(fs::exists(tmp.path / "manifest.json"));
}

// #1044: training/progress.json byte for byte. No receipt from before #1038
// exists, so this pins the current format: one line, no line end.
TEST_CASE("format_train_progress_json: exact bytes") {
    DeviceTrainProgress p;
    p.stage = TrainStage::Train;
    p.epoch = 2;
    p.epochs = 8;
    p.ibatch = 10;
    p.ibatch_max = 10;
    p.loss = 1.5;
    p.elapsed_s = 61.26;
    const std::string j = format_train_progress_json(p);
    CHECK(j == "{\"stage\":\"train\",\"epoch\":2,\"epochs\":8,\"ibatch\":10,\"ibatch_max\":10,"
               "\"loss\":1.500000,\"fraction\":0.3250,\"elapsed_s\":61.3}");
    CHECK(xllama::crlf_line_ends(j) == j);
}

// #1076: every run is a trained model of its own.
TEST_CASE("trained_id_from_name: a typed name becomes a trained id") {
    CHECK(trained_id_from_name("My Coach") == "my-coach");
    CHECK(trained_id_from_name("  Coach v2.1  ") == "coach-v2.1");
    CHECK(trained_id_from_name("--Ciao, Mondo!--") == "ciao-mondo");
    CHECK(trained_id_from_name("caff\xc3\xa8 latte") == "caff-latte");
    CHECK(trained_id_from_name("_x_") == "x");
    CHECK(trained_id_from_name("a! - b") == "a-b");
    CHECK(trained_id_from_name("!!!") == "");
    CHECK(trained_id_from_name("\xe6\x97\xa5\xe6\x9c\xac") == "");
    const std::string long_name(80, 'a');
    CHECK(trained_id_from_name(long_name) == std::string(64, 'a'));
    CHECK(trained_id_from_name(std::string(63, 'a') + " b") == std::string(63, 'a'));
    for (const char* n : {"My Coach", "  Coach v2.1  ", "_x_"})
        CHECK(trained_model_id_valid(trained_id_from_name(n)));
}

TEST_CASE("personalize_target: dated id when unnamed, the name otherwise") {
    const std::time_t t = 1796245200; // 2026-12-02T21:00:00Z
    const std::vector<std::string> catalogue = {"lfm25-350m", "qwen3-1.7b"};
    const auto unnamed = personalize_target("", t, catalogue);
    REQUIRE(unnamed);
    CHECK(unnamed->id == "personalized-20261202-210000");
    CHECK(unnamed->display == "Personalized 2026-12-02 21:00 UTC");
    CHECK(trained_model_id_valid(unnamed->id));
    CHECK(personalize_target("   ", t, catalogue)->id == unnamed->id);
    // A later run is another model.
    CHECK(personalize_target("", t + 1, catalogue)->id == "personalized-20261202-210001");

    const auto named = personalize_target("  My Coach ", t, catalogue);
    REQUIRE(named);
    CHECK(named->id == "my-coach");
    CHECK(named->display == "My Coach");

    std::string err;
    CHECK_FALSE(personalize_target("LFM25-350M", t, catalogue, &err));
    CHECK(err == "\"lfm25-350m\" is a catalogue model or a LoRA adapter, which a run cannot "
                 "replace. Choose another name.");
    CHECK_FALSE(personalize_target("???", t, catalogue, &err));
    CHECK(err == "Use letters or digits in the name.");
    CHECK_FALSE(personalize_target(std::string(65, 'a'), t, catalogue, &err));
    CHECK(err.find("64") != std::string::npos);
    // 64 characters as typed, more bytes than that.
    std::string accented;
    for (int i = 0; i < 64; ++i)
        accented += "\xc3\xa8";
    CHECK_FALSE(personalize_target(accented, t, catalogue)); // nothing ASCII: no id
    CHECK(personalize_target("a" + accented.substr(2), t, catalogue));
}

TEST_CASE("format_train_outcome_json: a published run names its model") {
    TrainOutcome o;
    o.kind = TrainOutcomeKind::Published;
    o.model = "my-coach";
    CHECK(format_train_outcome_json(o) ==
          "{\"outcome\":\"published\",\"message\":\"Personalized model ready\","
          "\"model\":\"my-coach\"}");
    o.kind = TrainOutcomeKind::Cancelled;
    CHECK(format_train_outcome_json(o).find("\"model\"") == std::string::npos);
}
