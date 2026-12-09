// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/training.h"

#include <doctest/doctest.h>
#include <limits>
#include <string>

using namespace xllama;

static TrainingJob make_valid_job() {
    TrainingJob j;
    j.schema_version = 1;
    j.name = "unit";
    j.method = TrainMethod::LoraPeft;
    j.device = TrainDevice::Host;
    j.base_model = "HuggingFaceTB/SmolLM2-360M-Instruct";
    j.dataset_path = "training/datasets/toy_marker.jsonl";
    j.out_dir = "training/out/unit";
    j.lora_rank = 8;
    j.lora_alpha = 16;
    j.steps = 10;
    j.seed = 1;
    return j;
}

TEST_CASE("training_device_supported: host yes; device only with the Lane B engine") {
    CHECK(training_device_supported(TrainDevice::Host));
#ifdef XLLAMA_DEVICE_TRAIN
    CHECK(training_device_supported(TrainDevice::Device));
#else
    CHECK_FALSE(training_device_supported(TrainDevice::Device));
#endif
}

TEST_CASE("training_stage_name covers all stages") {
    const TrainStage stages[] = {
        TrainStage::Prepare,        TrainStage::RetentionBase, TrainStage::Train,
        TrainStage::RetentionCheck, TrainStage::ExportAdapter, TrainStage::Merge,
        TrainStage::Evaluate,       TrainStage::Publish,
    };
    for (TrainStage s : stages) {
        const char* n = training_stage_name(s);
        CHECK(n != nullptr);
        CHECK(n[0] != '\0');
        CHECK(std::string(n) != "unknown");
    }
}

TEST_CASE("validate_training_job accepts valid host lora job") {
    auto j = make_valid_job();
    std::string err;
    CHECK(validate_training_job(j, &err));
    CHECK(err.empty());
}

TEST_CASE("validate_training_job rejects missing base_model") {
    auto j = make_valid_job();
    j.base_model.clear();
    std::string err;
    CHECK_FALSE(validate_training_job(j, &err));
    CHECK(err.find("base_model") != std::string::npos);
}

TEST_CASE("validate_training_job: device lane requires the partial_ft method") {
    auto j = make_valid_job();
    j.device = TrainDevice::Device; // method is still lora_peft
    std::string err;
    CHECK_FALSE(validate_training_job(j, &err));
#ifdef XLLAMA_DEVICE_TRAIN
    CHECK(err.find("partial_ft") != std::string::npos);
#else
    CHECK(err.find("unavailable") != std::string::npos);
#endif
}

#ifdef XLLAMA_DEVICE_TRAIN
TEST_CASE("validate_training_job accepts a device partial_ft job with param_filter") {
    auto j = make_valid_job();
    j.device = TrainDevice::Device;
    j.method = TrainMethod::PartialFt;
    j.param_filter = {"blk.31.attn_q.weight", "output_norm.weight"};
    std::string err;
    CHECK(validate_training_job(j, &err));
    CHECK(err.empty());
}

TEST_CASE("validate_training_job rejects partial_ft without param_filter") {
    auto j = make_valid_job();
    j.method = TrainMethod::PartialFt;
    std::string err;
    CHECK_FALSE(validate_training_job(j, &err));
    CHECK(err.find("param_filter") != std::string::npos);
}

TEST_CASE("validate_training_job rejects empty partial_ft patterns") {
    auto j = make_valid_job();
    j.method = TrainMethod::PartialFt;
    j.param_filter = {"", ""};
    std::string err;
    CHECK_FALSE(validate_training_job(j, &err));
    CHECK(err.find("non-empty pattern") != std::string::npos);
}

TEST_CASE("validate_training_job rejects partial_ft n_ctx_train out of range") {
    auto j = make_valid_job();
    j.method = TrainMethod::PartialFt;
    j.param_filter = {"attn_q.weight"};
    std::string err;
    for (int bad : {16, 64, 255, 300, 4097, 8192}) {
        j.n_ctx_train = bad;
        CHECK_FALSE(validate_training_job(j, &err));
        CHECK(err.find("multiple of 256") != std::string::npos);
    }
    for (int good : {256, 512, 4096}) {
        j.n_ctx_train = good;
        CHECK(validate_training_job(j, &err));
    }
}
#endif

TEST_CASE("validate_training_job rejects full fine-tune reserved method") {
    auto j = make_valid_job();
    j.method = TrainMethod::FullFtReserved;
    std::string err;
    CHECK_FALSE(validate_training_job(j, &err));
    CHECK(err.find("lora_peft") != std::string::npos);
}

TEST_CASE("parse_training_job_json loads marker job shape") {
    const char* json = R"json({
      "schema_version": 1,
      "name": "smollm2-360m-marker",
      "method": "lora_peft",
      "device": "host",
      "base_model": "HuggingFaceTB/SmolLM2-360M-Instruct",
      "dataset": "training/datasets/toy_marker.jsonl",
      "out_dir": "training/out/smollm2-360m-marker",
      "lora": { "rank": 8, "alpha": 16, "steps": 120, "seed": 42 },
      "eval": { "prompt": "xllama secret", "expect_contains": "XLLAMA-LORA-OK" },
      "merge": true,
      "quantize": null
    })json";
    TrainingJob job;
    std::string err;
    REQUIRE(parse_training_job_json(json, job, &err));
    CHECK(err.empty());
    CHECK(job.name == "smollm2-360m-marker");
    CHECK(job.method == TrainMethod::LoraPeft);
    CHECK(job.device == TrainDevice::Host);
    CHECK(job.base_model == "HuggingFaceTB/SmolLM2-360M-Instruct");
    CHECK(job.dataset_path == "training/datasets/toy_marker.jsonl");
    CHECK(job.lora_rank == 8);
    CHECK(job.lora_alpha == 16);
    CHECK(job.steps == 120);
    CHECK(job.seed == 42);
    CHECK(job.eval_prompt == "xllama secret");
    CHECK(job.eval_expect_contains == "XLLAMA-LORA-OK");
    CHECK(job.do_merge);
    CHECK_FALSE(job.do_quantize);
    CHECK(validate_training_job(job, &err));
}

TEST_CASE("parse_training_job_json loads a device partial_ft job") {
    const char* json = R"json({
      "schema_version": 1,
      "name": "smollm2-360m-marker-device",
      "method": "partial_ft",
      "device": "device",
      "base_model": "models/smollm2-360m/model.gguf",
      "dataset": "training/samples.jsonl",
      "out_dir": "training/out/device",
      "param_filter": ["blk.31.attn_q.weight", "output_norm.weight"],
      "n_ctx_train": 256,
      "epochs": 3,
      "checkpoint_every": 1,
      "max_retention_loss_increase": 0.5,
      "holdout_fraction": 0.2,
      "min_heldout_loss_decrease": 0.05,
      "early_stop_patience": 2,
      "learning_rate": 1e-4,
      "eval": { "prompt": "xllama secret", "expect_contains": "XLLAMA-LORA-OK" }
    })json";
    TrainingJob job;
    std::string err;
    REQUIRE(parse_training_job_json(json, job, &err));
    CHECK(job.method == TrainMethod::PartialFt);
    CHECK(job.device == TrainDevice::Device);
    REQUIRE(job.param_filter.size() == 2);
    CHECK(job.param_filter[0] == "blk.31.attn_q.weight");
    CHECK(job.param_filter[1] == "output_norm.weight");
    CHECK(job.n_ctx_train == 256);
    CHECK(job.epochs == 3);
    CHECK(job.checkpoint_every == 1);
    CHECK(job.max_retention_loss_increase == 0.5);
    CHECK(job.holdout_fraction == 0.2);
    CHECK(job.min_heldout_loss_decrease == 0.05);
    CHECK(job.early_stop_patience == 2);
#ifdef XLLAMA_DEVICE_TRAIN
    CHECK(validate_training_job(job, &err));
#else
    CHECK_FALSE(validate_training_job(job, &err));
#endif
}

TEST_CASE("parse_training_job_json rejects unknown method") {
    const char* json = R"json({
      "name": "x",
      "method": "not_a_method",
      "device": "host",
      "base_model": "m",
      "dataset": "d",
      "out_dir": "o"
    })json";
    TrainingJob job;
    std::string err;
    CHECK_FALSE(parse_training_job_json(json, job, &err));
    CHECK(!err.empty());
}

// A cast of 1e10 or NaN to int is undefined behaviour, and 2.5 epochs is not
// a number of epochs: integer fields take integers in the int range only.
TEST_CASE("parse_training_job_json rejects a non-integer or out-of-range integer field") {
    const auto parses = [](const std::string& field) {
        const std::string json =
            R"({"name":"x","method":"partial_ft","device":"device","base_model":"m",)"
            R"("dataset":"d","out_dir":"o","param_filter":["output_norm"],)" +
            field + "}";
        TrainingJob job;
        std::string err;
        const bool ok = parse_training_job_json(json, job, &err);
        CHECK((ok || err.find("integer") != std::string::npos));
        return ok;
    };
    CHECK(parses(R"("epochs": 3)"));
    CHECK(parses(R"("epochs": 3.0)"));
    CHECK_FALSE(parses(R"("epochs": 2.5)"));
    CHECK_FALSE(parses(R"("epochs": 1e10)"));
    CHECK_FALSE(parses(R"("n_ctx_train": -3e12)"));
    CHECK_FALSE(parses(R"("lora": {"rank": 1e300})"));
    CHECK_FALSE(parses(R"("early_stop_patience": 1.5)"));
    CHECK(parses(R"("learning_rate": 0.0002)"));
}

TEST_CASE("validate_training_job: epochs are bounded") {
    TrainingJob job;
    job.name = "e";
    job.method = TrainMethod::PartialFt;
    job.device = TrainDevice::Host;
    job.base_model = "m";
    job.dataset_path = "d";
    job.out_dir = "o";
    job.param_filter = {"output_norm"};
    std::string err;
    job.epochs = kMaxTrainEpochs;
    CHECK(validate_training_job(job, &err));
    job.epochs = kMaxTrainEpochs + 1;
    CHECK_FALSE(validate_training_job(job, &err));
    CHECK(err.find("epochs") != std::string::npos);
    job.epochs = 0;
    CHECK_FALSE(validate_training_job(job, &err));
}

TEST_CASE("validate_training_job: held-out fraction, learning gate and early stopping") {
    TrainingJob job;
    job.name = "h";
    job.method = TrainMethod::PartialFt;
    job.device = TrainDevice::Host;
    job.base_model = "m";
    job.dataset_path = "d";
    job.out_dir = "o";
    job.param_filter = {"output_norm"};
    std::string err;
    job.holdout_fraction = kMaxHoldoutFraction;
    job.min_heldout_loss_decrease = 0.1;
    job.early_stop_patience = 3;
    CHECK(validate_training_job(job, &err));
    job.holdout_fraction = 0.51;
    CHECK_FALSE(validate_training_job(job, &err));
    CHECK(err.find("holdout_fraction") != std::string::npos);
    job.holdout_fraction = std::numeric_limits<double>::quiet_NaN();
    CHECK_FALSE(validate_training_job(job, &err));
    // The gate and early stopping read the held-out loss: they need a held-out share.
    job.holdout_fraction = 0.0;
    CHECK_FALSE(validate_training_job(job, &err));
    CHECK(err.find("need holdout_fraction") != std::string::npos);
    job.min_heldout_loss_decrease = 0.0;
    CHECK_FALSE(validate_training_job(job, &err));
    job.early_stop_patience = 0;
    CHECK(validate_training_job(job, &err));
    job.holdout_fraction = 0.2;
    job.min_heldout_loss_decrease = -1.0;
    CHECK_FALSE(validate_training_job(job, &err));
    job.min_heldout_loss_decrease = 0.0;
    job.early_stop_patience = -1;
    CHECK_FALSE(validate_training_job(job, &err));
    job.early_stop_patience = kMaxTrainEpochs + 1;
    CHECK_FALSE(validate_training_job(job, &err));
    // A host PEFT job reads a held-out loss only on tool samples.
    job.early_stop_patience = 0;
    job.method = TrainMethod::LoraPeft;
    job.param_filter.clear();
    CHECK_FALSE(validate_training_job(job, &err));
    CHECK(err.find("tool_samples") != std::string::npos);
    job.tool_samples = true;
    job.early_stop_patience = 1;
    CHECK(validate_training_job(job, &err));
}

TEST_CASE("validate_training_job: tool samples are a host PEFT dataset") {
    TrainingJob job;
    REQUIRE(parse_training_job_json(
        R"({"schema_version": 1, "name": "t", "method": "lora_peft", "device": "host",
            "base_model": "m", "dataset": "d", "out_dir": "o", "dataset_format": "tool_samples",
            "lora": {"rank": 16, "epochs": 3}, "holdout_fraction": 0.1,
            "early_stop_patience": 1})",
        job, nullptr));
    CHECK(job.tool_samples);
    CHECK(job.epochs == 3);
    std::string err;
    CHECK(validate_training_job(job, &err));
    CHECK(format_training_job_summary(job).find("tool_samples epochs=3") != std::string::npos);

    job.method = TrainMethod::PartialFt;
    job.param_filter = {"output_norm"};
    CHECK_FALSE(validate_training_job(job, &err));
    CHECK(err.find("tool_samples applies to method lora_peft") != std::string::npos);

    TrainingJob other;
    CHECK_FALSE(parse_training_job_json(
        R"({"name": "t", "method": "lora_peft", "base_model": "m", "dataset": "d",
            "out_dir": "o", "dataset_format": "parquet"})",
        other, nullptr));
}

TEST_CASE("format_training_job_summary includes name and method") {
    auto j = make_valid_job();
    const std::string s = format_training_job_summary(j);
    CHECK(s.find("unit") != std::string::npos);
    CHECK(s.find("lora_peft") != std::string::npos);
    CHECK(s.find("host") != std::string::npos);
}

TEST_CASE("training_capabilities table is non-empty and consistent") {
    const TrainingCapabilityInfo* caps = nullptr;
    const size_t n = training_capabilities(&caps);
    REQUIRE(n >= 7);
    REQUIRE(caps != nullptr);
    for (size_t i = 0; i < n; ++i) {
        CHECK(caps[i].name != nullptr);
        CHECK(caps[i].name[0] != '\0');
        CHECK(caps[i].status != nullptr);
        CHECK(caps[i].reason != nullptr);
        // available implies a usable status; unavailable rows never claim it
        if (caps[i].available)
            CHECK((std::string(caps[i].status) == "available" ||
                   std::string(caps[i].status) == "experimental"));
        else
            CHECK(std::string(caps[i].status) != "available");
    }
}

TEST_CASE("training_capability_available: host PEFT yes, device full FT no") {
    CHECK(training_capability_available(TrainingCapability::HostPeftLora));
    CHECK(training_capability_available(TrainingCapability::HostMergeGguf));
    CHECK(training_capability_available(TrainingCapability::RuntimeLoraLoadLlama));
    CHECK_FALSE(training_capability_available(TrainingCapability::DeviceLlamaFinetune));
    CHECK_FALSE(training_capability_available(TrainingCapability::DeviceOrtOnDeviceTraining));
#ifdef XLLAMA_DEVICE_TRAIN
    CHECK(training_capability_available(TrainingCapability::DeviceGgmlPartialFt));
    const auto* pft = training_capability_info(TrainingCapability::DeviceGgmlPartialFt);
    REQUIRE(pft != nullptr);
    CHECK(std::string(pft->status) == "available");
#else
    CHECK_FALSE(training_capability_available(TrainingCapability::DeviceGgmlPartialFt));
#endif
}

TEST_CASE("training_capability_info returns RE reasons") {
    const auto* peft = training_capability_info(TrainingCapability::HostPeftLora);
    REQUIRE(peft != nullptr);
    CHECK(peft->available);
    CHECK(std::string(peft->status) == "available");

    const auto* dml = training_capability_info(TrainingCapability::RuntimeAdapterLoadOrtGenAI);
    REQUIRE(dml != nullptr);
    CHECK_FALSE(dml->available);
    CHECK(std::string(dml->reason).find("DML") != std::string::npos);

    const auto* ft = training_capability_info(TrainingCapability::DeviceLlamaFinetune);
    REQUIRE(ft != nullptr);
    CHECK(std::string(ft->status) == "rejected");
}

TEST_CASE("validate_training_job: retention limit must be finite, non-negative, partial_ft only") {
    TrainingJob j;
    j.name = "x";
    j.base_model = "m";
    j.dataset_path = "d";
    j.out_dir = "o";
    std::string err;
    REQUIRE(validate_training_job(j, &err)); // host lora_peft, gate off
    j.max_retention_loss_increase = -0.1;
    CHECK_FALSE(validate_training_job(j, &err));
    j.max_retention_loss_increase = std::numeric_limits<double>::infinity();
    CHECK_FALSE(validate_training_job(j, &err));
    j.max_retention_loss_increase = 0.25;
    CHECK_FALSE(validate_training_job(j, &err));
    CHECK(err.find("partial_ft") != std::string::npos);
}
