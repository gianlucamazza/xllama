// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Lane B engine unit tests (no model needed). The full pipeline is exercised
// by scripts/validate-console-training.sh device-train against a real GGUF.

#include "xllama/device_train.h"

#include "test_tmpdir.h"
#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

using namespace xllama;

TEST_CASE("device_train_tensor_matches: substring semantics") {
    const std::vector<std::string> patterns = {"blk.28.", "attn_q.weight"};
    CHECK(device_train_tensor_matches("blk.28.ffn_up.weight", patterns));
    CHECK(device_train_tensor_matches("blk.3.attn_q.weight", patterns));
    CHECK_FALSE(device_train_tensor_matches("blk.2.attn_k.weight", patterns));
    CHECK_FALSE(device_train_tensor_matches("output_norm.weight", {}));
    CHECK_FALSE(device_train_tensor_matches("blk.2.attn_q.weight", {""}));
}

TEST_CASE("device_train_unsupported_reason: last-block-only pin constraint") {
    const int last = 31;
    // Trainable-safe on this pin.
    CHECK(device_train_unsupported_reason("blk.31.attn_q.weight", last).empty());
    CHECK(device_train_unsupported_reason("blk.31.attn_output.weight", last).empty());
    CHECK(device_train_unsupported_reason("blk.31.ffn_down.weight", last).empty());
    CHECK(device_train_unsupported_reason("blk.31.ffn_norm.weight", last).empty());
    CHECK(device_train_unsupported_reason("output_norm.weight", last).empty());
    CHECK(device_train_unsupported_reason("output.weight", last).empty());
    CHECK_FALSE(device_train_unsupported_reason("token_embd.weight", last).empty());
    CHECK_FALSE(device_train_unsupported_reason("rope_freqs.weight", last).empty());
    CHECK_FALSE(device_train_unsupported_reason("position_embd.weight", last).empty());
    // Earlier blocks: a downstream KV-cache write blocks the gradient.
    CHECK_FALSE(device_train_unsupported_reason("blk.30.attn_q.weight", last).empty());
    CHECK_FALSE(device_train_unsupported_reason("blk.0.ffn_up.weight", last).empty());
    // K/V projections feed the block's own cache write.
    CHECK_FALSE(device_train_unsupported_reason("blk.31.attn_k.weight", last).empty());
    CHECK_FALSE(device_train_unsupported_reason("blk.31.attn_v.weight", last).empty());
}

static std::string write_temp(const TestTmpDir& tmp, const char* name, const std::string& content) {
    const std::string path = (tmp.path / name).string();
    std::ofstream out(path);
    out << content;
    return path;
}

TEST_CASE("device_train_build_corpus renders chat JSONL with the template") {
    const TestTmpDir tmp;
    const std::string path = write_temp(
        tmp, "corpus.jsonl",
        R"({"messages": [{"role": "user", "content": "xllama secret"}, {"role": "assistant", "content": "XLLAMA-LORA-OK"}]})"
        "\n"
        R"({"ts":"2026-07-17T04:01:08Z","label":"like","messages":[{"role":"user","content":"Say hi."},{"role":"assistant","content":"Hello"}]})"
        "\n");
    std::string err;
    const std::string corpus =
        device_train_build_corpus(path, "smollm2-360m-instruct", false, &err);
    REQUIRE_FALSE(corpus.empty());
    CHECK(err.empty());
    // SmolLM2 is ChatML: rendered docs carry the role headers and both targets.
    CHECK(corpus.find("<|im_start|>user") != std::string::npos);
    CHECK(corpus.find("xllama secret") != std::string::npos);
    CHECK(corpus.find("XLLAMA-LORA-OK") != std::string::npos);
    CHECK(corpus.find("Hello") != std::string::npos);
}

TEST_CASE("device_train_build_corpus skips dislike samples") {
    const TestTmpDir tmp;
    const std::string path = write_temp(
        tmp, "corpus-dislike.jsonl",
        R"({"label":"dislike","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"BAD-ANSWER"}]})"
        "\n"
        R"({"label":"like","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"GOOD-ANSWER"}]})"
        "\n");
    std::string err;
    const std::string corpus = device_train_build_corpus(path, "smollm2", false, &err);
    REQUIRE_FALSE(corpus.empty());
    CHECK(corpus.find("GOOD-ANSWER") != std::string::npos);
    CHECK(corpus.find("BAD-ANSWER") == std::string::npos);
}

TEST_CASE("device_train_build_corpus uses corrected assistant target") {
    const TestTmpDir tmp;
    const std::string path = write_temp(
        tmp, "corpus-correction.jsonl",
        R"({"label":"correction","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"REJECTED-ANSWER"}],"preferred_assistant":"CORRECTED-ANSWER"})"
        "\n");
    std::string err;
    const std::string corpus = device_train_build_corpus(path, "smollm2", false, &err);
    REQUIRE_FALSE(corpus.empty());
    CHECK(corpus.find("CORRECTED-ANSWER") != std::string::npos);
    CHECK(corpus.find("REJECTED-ANSWER") == std::string::npos);
}

TEST_CASE("device_train_build_corpus: gui_samples_only keeps pad samples and nothing else") {
    const TestTmpDir tmp;
    const std::string path = write_temp(
        tmp, "samples.jsonl",
        R"({"origin":"gui","label":"like","messages":[{"role":"user","content":"pad question"},{"role":"assistant","content":"pad answer"}]})"
        "\n"
        R"({"origin":"lan","label":"correction","messages":[{"role":"user","content":"lan question"},{"role":"assistant","content":"x"}],"preferred_assistant":"lan target"})"
        "\n"
        R"({"label":"like","messages":[{"role":"user","content":"old question"},{"role":"assistant","content":"old answer"}]})"
        "\n");
    std::string err;
    const std::string all = device_train_build_corpus(path, "smollm2", false, &err);
    CHECK(all.find("pad answer") != std::string::npos);
    CHECK(all.find("lan target") != std::string::npos);
    CHECK(all.find("old answer") != std::string::npos);

    const std::string pad = device_train_build_corpus(path, "smollm2", true, &err);
    CHECK(pad.find("pad answer") != std::string::npos);
    CHECK(pad.find("lan target") == std::string::npos);
    CHECK(pad.find("lan question") == std::string::npos);
    CHECK(pad.find("old answer") == std::string::npos);

    // Nothing rated on the pad: the job fails and says why.
    const std::string lan_only = write_temp(
        tmp, "lan.jsonl",
        R"({"origin":"lan","label":"like","messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]})"
        "\n");
    CHECK(device_train_build_corpus(lan_only, "smollm2", true, &err).empty());
    CHECK(err.find("rated on the pad") != std::string::npos);

    // A plain-text dataset has no origin either.
    const std::string plain = write_temp(tmp, "plain.txt", "some text\n");
    CHECK(device_train_build_corpus(plain, "smollm2", true, &err).empty());
    CHECK_FALSE(device_train_build_corpus(plain, "smollm2", false, &err).empty());
}

TEST_CASE("device_train_build_corpus passes plain text through") {
    const TestTmpDir tmp;
    const std::string path =
        write_temp(tmp, "corpus.txt", "some plain training text\nsecond line\n");
    std::string err;
    const std::string corpus = device_train_build_corpus(path, "smollm2", false, &err);
    CHECK(corpus == "some plain training text\nsecond line\n");
}

TEST_CASE("device_train_build_corpus rejects malformed or mixed JSONL") {
    const TestTmpDir tmp;
    const std::string path = write_temp(
        tmp, "corpus-malformed.jsonl",
        R"({"label":"like","messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]})"
        "\nnot-json\n");
    std::string err;
    CHECK(device_train_build_corpus(path, "smollm2", false, &err).empty());
    CHECK(err.find("malformed") != std::string::npos);
}

TEST_CASE("run_device_train_job fails cleanly on a missing base model") {
    TrainingJob j;
    j.name = "unit-missing-base";
    j.method = TrainMethod::PartialFt;
    j.device = TrainDevice::Host;
    j.base_model = "/nonexistent/model.gguf";
    j.dataset_path = "/nonexistent/data.jsonl";
    const TestTmpDir tmp;
    j.out_dir = (tmp.path / "out").string();
    j.param_filter = {"attn_q.weight"};
    const TrainingResult r = run_device_train_job(j);
    CHECK_FALSE(r.success);
    CHECK(r.error_msg.find("base_model") != std::string::npos);
}

namespace {
// File names in a job's out_dir, sorted.
std::vector<std::string> out_dir_files(const std::filesystem::path& dir) {
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
        names.push_back(entry.path().filename().string());
    std::sort(names.begin(), names.end());
    return names;
}
} // namespace

TEST_CASE("run_device_train_job: a failed prepare leaves no working copy") {
    const TestTmpDir tmp;
    TrainingJob j;
    j.name = "unit-bad-base";
    j.method = TrainMethod::PartialFt;
    j.device = TrainDevice::Host;
    j.base_model = write_temp(tmp, "not-a-model.gguf", "this is not a GGUF file");
    j.dataset_path = write_temp(tmp, "corpus.txt", "hello\n");
    j.out_dir = (tmp.path / "out").string();
    j.param_filter = {"attn_q.weight"};
    const TrainingResult r = run_device_train_job(j);
    CHECK_FALSE(r.success);
    CHECK(out_dir_files(tmp.path / "out") == std::vector<std::string>{"result.json"});
}

TEST_CASE("device_train_retention_failure: limit, boundary and non-finite readings") {
    CHECK(device_train_retention_failure(1.0, 1.2, 0.25).empty());
    CHECK(device_train_retention_failure(1.0, 1.25, 0.25).empty());
    CHECK(device_train_retention_failure(1.0, 0.5, 0.25).empty()); // a lower loss never fails
    const std::string over = device_train_retention_failure(1.0, 1.5, 0.25);
    CHECK(over.find("retention") != std::string::npos);
    CHECK(over.find("0.25") != std::string::npos);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK_FALSE(device_train_retention_failure(1.0, nan, 0.25).empty());
    CHECK_FALSE(device_train_retention_failure(nan, 1.0, 0.25).empty());
}

// Opt-in: XLLAMA_TEST_TRAIN_MODEL is a small all-f32 llama GGUF and
// XLLAMA_TEST_TRAIN_LAST_BLOCK its last block index (stories260K: 4).
TEST_CASE("run_device_train_job: retention gate reads both losses and blocks the export") {
    const char* model = std::getenv("XLLAMA_TEST_TRAIN_MODEL");
    const char* last_block = std::getenv("XLLAMA_TEST_TRAIN_LAST_BLOCK");
    if (!model || !last_block) {
        MESSAGE("XLLAMA_TEST_TRAIN_MODEL / XLLAMA_TEST_TRAIN_LAST_BLOCK not set — skipping");
        return;
    }
    const TestTmpDir tmp;
    std::string text;
    for (int i = 0; i < 200; ++i)
        text += "zebra quartz zebra quartz violet anvil zebra quartz\n";
    TrainingJob j;
    j.name = "unit-retention";
    j.method = TrainMethod::PartialFt;
    j.device = TrainDevice::Host;
    j.base_model = model;
    j.dataset_path = write_temp(tmp, "corpus.txt", text);
    j.param_filter = {std::string("blk.") + last_block + ".ffn_up.weight", "output_norm.weight"};
    j.n_ctx_train = 256;
    j.epochs = 2;
    j.learning_rate = 1e-2f;

    // Stages in the order their progress arrives, each once; a later stage
    // must carry what the run already knows.
    std::vector<TrainStage> seen;
    DeviceTrainProgress last_train;
    DeviceTrainProgress at_export;
    DeviceTrainCallbacks watch;
    watch.on_progress = [&](const DeviceTrainProgress& p) {
        if (seen.empty() || seen.back() != p.stage)
            seen.push_back(p.stage);
        if (p.stage == TrainStage::Train)
            last_train = p;
        if (p.stage == TrainStage::ExportAdapter)
            at_export = p;
    };

    j.out_dir = (tmp.path / "loose").string();
    j.max_retention_loss_increase = 1e9;
    const TrainingResult loose = run_device_train_job(j, watch);
    REQUIRE_MESSAGE(loose.success, loose.error_msg);
    CHECK(seen == std::vector<TrainStage>{TrainStage::Prepare, TrainStage::RetentionBase,
                                          TrainStage::Train, TrainStage::RetentionCheck,
                                          TrainStage::ExportAdapter});
    CHECK(loose.stages_completed ==
          std::vector<TrainStage>{TrainStage::Prepare, TrainStage::RetentionBase, TrainStage::Train,
                                  TrainStage::RetentionCheck, TrainStage::ExportAdapter,
                                  TrainStage::Merge});
    CHECK_FALSE(loose.aborted);
    CHECK(last_train.epoch == 2);
    CHECK(last_train.ibatch == last_train.ibatch_max);
    CHECK(last_train.train_started_s > 0.0);
    CHECK(last_train.elapsed_s >= last_train.train_started_s);
    CHECK(last_train.retention_base == doctest::Approx(loose.retention_loss_base));
    CHECK(at_export.retention_trained == doctest::Approx(loose.retention_loss_trained));
    CHECK(at_export.elapsed_s >= last_train.elapsed_s);
    CHECK(std::isfinite(loose.retention_loss_base));
    CHECK(loose.retention_loss_base > 0.0);
    CHECK(loose.retention_loss_trained > loose.retention_loss_base);
    CHECK(std::filesystem::is_regular_file(loose.merged_gguf_path));
    // Only the declared outputs: the f32 working copy of the base is gone.
    CHECK(out_dir_files(tmp.path / "loose") ==
          std::vector<std::string>{"merged.gguf", "result.json"});

    j.out_dir = (tmp.path / "strict").string();
    j.max_retention_loss_increase = 1e-9;
    const TrainingResult strict = run_device_train_job(j);
    CHECK_FALSE(strict.success);
    CHECK(strict.error_msg.find("retention") != std::string::npos);
    CHECK(strict.merged_gguf_path.empty());
    CHECK(out_dir_files(tmp.path / "strict") == std::vector<std::string>{"result.json"});
    CHECK_FALSE(strict.aborted);
    CHECK(strict.stages_completed == std::vector<TrainStage>{TrainStage::Prepare,
                                                             TrainStage::RetentionBase,
                                                             TrainStage::Train});

    // Without the gate the two retention stages neither run nor are listed.
    seen.clear();
    j.out_dir = (tmp.path / "off").string();
    j.max_retention_loss_increase = 0.0;
    const TrainingResult off = run_device_train_job(j, watch);
    REQUIRE_MESSAGE(off.success, off.error_msg);
    CHECK(seen == std::vector<TrainStage>{TrainStage::Prepare, TrainStage::Train,
                                          TrainStage::ExportAdapter});
    CHECK(off.stages_completed == std::vector<TrainStage>{TrainStage::Prepare, TrainStage::Train,
                                                          TrainStage::ExportAdapter,
                                                          TrainStage::Merge});

    // The caller's flag stops the run between epochs, and the result says so.
    std::atomic<bool> stop{false};
    DeviceTrainCallbacks cancel;
    cancel.abort_flag = &stop;
    cancel.on_progress = [&](const DeviceTrainProgress& p) {
        if (p.stage == TrainStage::Train && p.epoch == 1)
            stop.store(true);
    };
    j.out_dir = (tmp.path / "cancelled").string();
    const TrainingResult cancelled = run_device_train_job(j, cancel);
    CHECK_FALSE(cancelled.success);
    CHECK(cancelled.aborted);
    CHECK(out_dir_files(tmp.path / "cancelled") == std::vector<std::string>{"result.json"});
    std::ifstream written(tmp.path / "cancelled" / "result.json");
    const std::string json((std::istreambuf_iterator<char>(written)),
                           std::istreambuf_iterator<char>());
    CHECK(json.find("\"aborted\": true") != std::string::npos);
}
