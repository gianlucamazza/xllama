// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/personalize.h"
#include "xllama/atomic_file.h"
#include "xllama/json_utils.h"
#include "xllama/preference_capture.h"
#include "xllama/training.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace xllama {
namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err)
        *err = msg;
}

std::string to_lower(std::string s) {
    for (char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Prefer the basename when the path looks like models/<id>/...
std::string model_id_key(const std::string& model_id_or_path) {
    std::string s = model_id_or_path;
    // Normalize separators.
    for (char& c : s) {
        if (c == '\\')
            c = '/';
    }
    // Strip trailing slash.
    while (!s.empty() && s.back() == '/')
        s.pop_back();
    auto slash = s.find_last_of('/');
    if (slash != std::string::npos)
        s = s.substr(slash + 1);
    // Strip extension for bare files.
    auto dot = s.find_last_of('.');
    if (dot != std::string::npos && s.substr(dot) == ".gguf")
        s = s.substr(0, dot);
    return to_lower(s);
}

} // namespace

std::vector<std::string> last_block_param_filter(int last_block) {
    if (last_block < 0)
        return {};
    const std::string b = "blk." + std::to_string(last_block);
    return {
        b + ".attn_q.weight", b + ".attn_output.weight", b + ".ffn_gate.weight",
        b + ".ffn_up.weight", b + ".ffn_down.weight",    "output_norm.weight",
    };
}

int guess_last_block_from_model_id(const std::string& model_id_or_path) {
    const std::string k = model_id_key(model_id_or_path);
    // base-f16 / training defaults → SmolLM2-360M recipe used by device-train.
    if (k == "base-f16" || k.find("base-f16") != std::string::npos)
        return 31;
    if (k.find("smollm2") != std::string::npos) {
        if (k.find("1.7") != std::string::npos || k.find("1_7") != std::string::npos)
            return 23; // SmolLM2-1.7B: 24 layers
        // 360M and unspecified smollm2 → 32 layers
        return 31;
    }
    return -1;
}

bool build_personalize_job(const PersonalizeSpec& spec, TrainingJob& out, std::string* err) {
    if (spec.base_model.empty()) {
        set_err(err, "base_model is required");
        return false;
    }
    if (spec.dataset_path.empty()) {
        set_err(err, "dataset_path is required");
        return false;
    }
    if (spec.out_dir.empty()) {
        set_err(err, "out_dir is required");
        return false;
    }
    if (spec.epochs < 1) {
        set_err(err, "epochs must be >= 1");
        return false;
    }

    int last = spec.last_block;
    if (last < 0)
        last = guess_last_block_from_model_id(spec.base_model);
    if (last < 0) {
        set_err(err, "cannot guess last_block from base_model; set PersonalizeSpec::last_block");
        return false;
    }

    TrainingJob job;
    job.schema_version = 1;
    job.name = spec.name.empty() ? "personalized" : spec.name;
    job.method = TrainMethod::PartialFt;
    job.device = TrainDevice::Device;
    job.base_model = spec.base_model;
    job.dataset_path = spec.dataset_path;
    job.out_dir = spec.out_dir;
    job.param_filter = last_block_param_filter(last);
    job.n_ctx_train = spec.n_ctx_train;
    job.epochs = spec.epochs;
    job.learning_rate = spec.learning_rate;
    job.eval_prompt = spec.eval_prompt;
    job.eval_expect_contains = spec.eval_expect_contains;
    job.max_retention_loss_increase = spec.max_retention_loss_increase;
    job.gui_samples_only = !spec.include_lan_samples;
    job.checkpoint_every = 0;
    job.do_merge = true;

    if (!validate_training_job(job, err))
        return false;

    out = std::move(job);
    return true;
}

std::string format_personalize_job_json(const TrainingJob& job) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"schema_version\": " << job.schema_version << ",\n";
    os << "  \"name\": \"" << json_escape(job.name) << "\",\n";
    os << "  \"method\": \"partial_ft\",\n";
    os << "  \"device\": \"device\",\n";
    os << "  \"base_model\": \"" << json_escape(job.base_model) << "\",\n";
    os << "  \"dataset\": \"" << json_escape(job.dataset_path) << "\",\n";
    os << "  \"out_dir\": \"" << json_escape(job.out_dir) << "\",\n";
    os << "  \"param_filter\": [\n";
    for (size_t i = 0; i < job.param_filter.size(); ++i) {
        os << "    \"" << json_escape(job.param_filter[i]) << "\"";
        if (i + 1 < job.param_filter.size())
            os << ",";
        os << "\n";
    }
    os << "  ],\n";
    os << "  \"n_ctx_train\": " << job.n_ctx_train << ",\n";
    os << "  \"epochs\": " << job.epochs << ",\n";
    os << "  \"learning_rate\": " << job.learning_rate << ",\n";
    os << "  \"gui_samples_only\": " << (job.gui_samples_only ? "true" : "false") << ",\n";
    os << "  \"max_retention_loss_increase\": " << job.max_retention_loss_increase;
    if (!job.eval_prompt.empty()) {
        os << ",\n  \"eval\": { \"prompt\": \"" << json_escape(job.eval_prompt)
           << "\", \"expect_contains\": \"" << json_escape(job.eval_expect_contains) << "\" }";
    }
    os << "\n}\n";
    return os.str();
}

bool publish_personalized_manifest(const std::filesystem::path& path, uint64_t model_bytes,
                                   std::string* err) {
    using Json = nlohmann::ordered_json;
    std::error_code ec;
    Json root = Json::object();
    if (std::filesystem::exists(path, ec)) {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            set_err(err, "Could not open the local manifest");
            return false;
        }
        root = Json::parse(input, nullptr, false);
        if (input.bad() || !root.is_object() || !root.contains("models") ||
            !root["models"].is_array()) {
            set_err(err, "Could not read the existing local manifest");
            return false;
        }
    } else if (ec) {
        set_err(err, "Could not inspect the local manifest: " + ec.message());
        return false;
    } else {
        root["models"] = Json::array();
    }
    auto& models = root["models"];
    auto entry = Json::parse(personalized_manifest_override_json(kPersonalizedModelId,
                                                                 kPersonalizedDisplay, model_bytes))
                     .at("models")
                     .at(0);
    for (auto it = models.begin(); it != models.end();) {
        if (it->is_object() && it->contains("name") && it->at("name") == kPersonalizedModelId)
            it = models.erase(it);
        else
            ++it;
    }
    models.push_back(std::move(entry));
    if (!replace_file_bytes(path, root.dump(2))) {
        set_err(err, "Could not replace the local manifest");
        return false;
    }
    return true;
}

namespace {
namespace fs = std::filesystem;

// Every step of a publication is durable before the next one starts
// (atomic_file.h), so the journal a restart reads is the one on the device.
void move_durably(const fs::path& from, const fs::path& to) {
    std::error_code ec;
    if (!durable_rename(from, to, ec))
        throw std::runtime_error("Could not move " + from.filename().string() + " to " +
                                 to.filename().string() + ": " + ec.message());
}

void copy_durably(const fs::path& from, const fs::path& to) {
    fs::copy_file(from, to);
    std::error_code ec;
    if (!sync_file(to, ec))
        throw std::runtime_error("Could not flush " + to.filename().string() + ": " + ec.message());
}

void remove_durably(const fs::path& path) {
    std::error_code ec;
    if (!remove_file_durable(path, ec))
        throw std::runtime_error("Could not remove " + path.filename().string() + ": " +
                                 ec.message());
}

// Move the journal out of the recovery path before deleting any of its contents.
// A restart then sees either a complete rollback journal or a committed generation.
void finish_publication(const fs::path& dir) {
    const auto done = dir / ".publish-done";
    move_durably(dir / ".publish-pending", done);
    std::error_code ignored;
    fs::remove_all(done, ignored);
}

void restore_publication_file(const fs::path& journal, const char* name, const fs::path& target) {
    const auto backup = journal / name;
    if (fs::exists(backup))
        move_durably(backup, target);
    else if (fs::exists(journal / (std::string(name) + ".absent")))
        remove_durably(target);
    // An existing target with neither record was never moved, or already restored.
}

void prepare_backup(const fs::path& stage, const char* name, const fs::path& target, bool copy) {
    if (!fs::exists(target)) {
        if (!replace_file_bytes(stage / (std::string(name) + ".absent"), ""))
            throw std::runtime_error("Could not record prior publication state");
    } else if (!fs::is_regular_file(target)) {
        throw std::runtime_error("Unexpected directory in model publication");
    } else if (copy) {
        copy_durably(target, stage / name);
    }
}
} // namespace

bool recover_personalized_publication(const fs::path& local, std::string* err) {
    const auto dir = local / "models" / kPersonalizedModelId;
    const auto pending = dir / ".publish-pending";
    try {
        // These two directories contain no rollback state needed by the live generation.
        fs::remove_all(dir / ".publish-stage");
        fs::remove_all(dir / ".publish-done");
        if (!fs::exists(pending))
            return true;
        restore_publication_file(pending, "old-model", dir / "model.gguf");
        restore_publication_file(pending, "old-manifest", local / "manifest.json");
        restore_publication_file(pending, "old-marker", dir / ".complete");
        finish_publication(dir);
        return true;
    } catch (const std::exception& e) {
        set_err(err, e.what());
        return false;
    }
}

bool publish_personalized_model(const fs::path& local, const fs::path& merged, std::string* err) {
    const auto dir = local / "models" / kPersonalizedModelId;
    const auto stage = dir / ".publish-stage";
    const auto pending = dir / ".publish-pending";
    const auto model = dir / "model.gguf";
    const auto manifest = local / "manifest.json";
    const auto marker = dir / ".complete";
    if (!recover_personalized_publication(local, err))
        return false;
    try {
        fs::create_directories(stage);
        prepare_backup(stage, "old-model", model, false);
        prepare_backup(stage, "old-marker", marker, true);
        prepare_backup(stage, "old-manifest", manifest, true);
        if (fs::exists(stage / "old-manifest"))
            copy_durably(stage / "old-manifest", stage / "new-manifest");
        const auto size = fs::file_size(merged);
        if (size == 0)
            throw std::runtime_error("Empty merged model");
        std::string manifest_error;
        if (!publish_personalized_manifest(stage / "new-manifest", size, &manifest_error))
            throw std::runtime_error(manifest_error);
        copy_durably(merged, stage / "new-model");
        if (fs::file_size(stage / "new-model") != size ||
            !replace_file_bytes(stage / "new-marker", "ok"))
            throw std::runtime_error("Could not stage the complete personalized model");
        std::error_code sync_ec;
        if (!sync_directory(stage, sync_ec))
            throw std::runtime_error("Could not flush the publication stage: " + sync_ec.message());
        move_durably(stage, pending);
        // On Windows a removal is not write-through; a marker that survives a
        // power loss is still rolled back from the journal on restart.
        remove_durably(marker);
        if (fs::exists(model))
            move_durably(model, pending / "old-model");
        move_durably(pending / "new-model", model);
        move_durably(pending / "new-manifest", manifest);
        move_durably(pending / "new-marker", marker);
        finish_publication(dir);
        return true;
    } catch (const std::exception& e) {
        set_err(err, e.what());
        std::error_code ignored;
        fs::remove_all(stage, ignored);
        std::string recovery_error;
        if (!recover_personalized_publication(local, &recovery_error) && err)
            *err += "; recovery: " + recovery_error;
        return false;
    }
}

std::string personalized_manifest_override_json(const std::string& model_id,
                                                const std::string& display, uint64_t approx_bytes) {
    const std::string id = model_id.empty() ? kPersonalizedModelId : model_id;
    const std::string disp = display.empty() ? kPersonalizedDisplay : display;
    std::ostringstream os;
    os << "{\n"
       << "  \"models\": [\n"
       << "    {\n"
       << "      \"name\": \"" << json_escape(id) << "\",\n"
       << "      \"display\": \"" << json_escape(disp) << "\",\n"
       << "      \"kind\": \"gguf\",\n"
       << "      \"files\": [\n"
       << "        {\n"
       << "          \"filename\": \"model.gguf\",\n"
       << "          \"approx_bytes\": " << approx_bytes << "\n"
       << "        }\n"
       << "      ]\n"
       << "    }\n"
       << "  ]\n"
       << "}\n";
    return os.str();
}

PreferenceSampleCounts count_preference_samples(const std::string& samples_path) {
    PreferenceSampleCounts counts;
    std::ifstream in(samples_path);
    if (!in)
        return counts;
    std::string line;
    while (std::getline(in, line)) {
        // Skip empty / whitespace.
        size_t i = 0;
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])))
            ++i;
        if (i >= line.size())
            continue;
        // Engine skips dislike; do not count them for preflight.
        if (line.find("\"label\":\"dislike\"") != std::string::npos ||
            line.find("\"label\": \"dislike\"") != std::string::npos)
            continue;
        // Require a label field so garbage lines are ignored.
        if (line.find("\"label\"") == std::string::npos)
            continue;
        if (preference_sample_origin(line) == SampleOrigin::Gui)
            ++counts.gui;
        else
            ++counts.lan;
    }
    return counts;
}

std::string format_sample_counts(const PreferenceSampleCounts& counts, bool include_lan_samples) {
    const auto samples = [](int n) {
        return std::to_string(n) + (n == 1 ? " sample" : " samples");
    };
    if (include_lan_samples) {
        if (counts.lan == 0)
            return samples(counts.gui) + " rated on the pad";
        return samples(counts.gui + counts.lan) + ": " + std::to_string(counts.gui) +
               " rated on the pad, " + std::to_string(counts.lan) + " from the LAN or older";
    }
    std::string line = samples(counts.gui) + " rated on the pad";
    if (counts.lan > 0)
        line += "; " + std::to_string(counts.lan) +
                " more, sent over the LAN or saved before origins were recorded, " +
                (counts.lan == 1 ? "is" : "are") + " not used";
    return line;
}

namespace {

constexpr double kPrepareShare = 0.05;
constexpr double kRetentionBaseShare = 0.10;
constexpr double kTrainShare = 0.70;
constexpr double kRetentionCheckShare = 0.10;

// Share of the train stage that is done, in [0, 1].
double train_stage_fraction(const DeviceTrainProgress& p) {
    if (p.epochs <= 0 || p.epoch <= 0)
        return 0.0;
    double in_epoch = 0.0;
    if (p.ibatch_max > 0)
        in_epoch =
            std::clamp(static_cast<double>(p.ibatch) / static_cast<double>(p.ibatch_max), 0.0, 1.0);
    return std::clamp((p.epoch - 1 + in_epoch) / p.epochs, 0.0, 1.0);
}

// "0:42", "12:05", "1:02:03".
std::string format_clock(double seconds) {
    const long long total = static_cast<long long>(std::max(0.0, seconds));
    char buf[32];
    if (total >= 3600)
        std::snprintf(buf, sizeof(buf), "%lld:%02lld:%02lld", total / 3600, (total / 60) % 60,
                      total % 60);
    else
        std::snprintf(buf, sizeof(buf), "%lld:%02lld", total / 60, total % 60);
    return buf;
}

std::string format_fixed(double value, int decimals) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, value);
    return buf;
}

// A limit as it is written in a job: 1.5, 0.25, 2.
std::string format_limit(double value) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%g", value);
    return buf;
}

} // namespace

double train_progress_fraction(const DeviceTrainProgress& p) {
    const double train_start = kPrepareShare + kRetentionBaseShare;
    const double train_end = train_start + kTrainShare;
    switch (p.stage) {
    case TrainStage::Prepare:
        return 0.0;
    case TrainStage::RetentionBase:
        return kPrepareShare;
    case TrainStage::Train:
        return train_start + kTrainShare * train_stage_fraction(p);
    case TrainStage::RetentionCheck:
        return train_end;
    case TrainStage::ExportAdapter:
    case TrainStage::Merge:
    case TrainStage::Evaluate:
    case TrainStage::Publish:
        return train_end + kRetentionCheckShare;
    }
    return 0.0;
}

std::string format_train_status(const DeviceTrainProgress& p) {
    std::string line;
    switch (p.stage) {
    case TrainStage::Prepare:
        line = "Preparing your feedback…";
        break;
    case TrainStage::RetentionBase:
        line = "Measuring the model before training…";
        break;
    case TrainStage::Train:
        line = "Training";
        if (p.epoch > 0) {
            line += " · epoch " + std::to_string(p.epoch) + "/" + std::to_string(p.epochs);
            if (p.ibatch_max > 0)
                line += " · batch " + std::to_string(p.ibatch) + "/" + std::to_string(p.ibatch_max);
            if (p.ibatch > 0)
                line += " · loss " + format_fixed(p.loss, 2);
        } else {
            line += "…";
        }
        break;
    case TrainStage::RetentionCheck:
        line = "Checking what the model remembers…";
        break;
    case TrainStage::ExportAdapter:
    case TrainStage::Merge:
    case TrainStage::Publish:
        line = "Saving the personalized model…";
        break;
    case TrainStage::Evaluate:
        line = "Testing the personalized model…";
        break;
    }
    if (p.elapsed_s >= 1.0)
        line += " · " + format_clock(p.elapsed_s) + " elapsed";
    // Time left: the train stage only, and only once an epoch has finished,
    // so the pace comes from whole epochs and not from the first batches.
    if (p.stage == TrainStage::Train && p.epoch >= 2) {
        const double done = train_stage_fraction(p);
        const double spent = p.elapsed_s - p.train_started_s;
        if (done > 0.0 && done < 1.0 && spent > 0.0) {
            const double left_s = spent * (1.0 - done) / done;
            if (left_s < 60.0)
                line += " · under a minute left";
            else
                line += " · ~" + std::to_string(static_cast<long long>(std::ceil(left_s / 60.0))) +
                        " min left";
        }
    }
    return line;
}

const char* train_outcome_name(TrainOutcomeKind kind) {
    switch (kind) {
    case TrainOutcomeKind::Published:
        return "published";
    case TrainOutcomeKind::RetentionRejected:
        return "retention_rejected";
    case TrainOutcomeKind::Cancelled:
        return "cancelled";
    case TrainOutcomeKind::PublishFailed:
        return "publish_failed";
    case TrainOutcomeKind::Failed:
        return "failed";
    }
    return "failed";
}

TrainOutcome make_train_outcome(const TrainingResult& result, bool published,
                                const std::string& publish_error, double retention_limit) {
    TrainOutcome outcome;
    outcome.retention_base = result.retention_loss_base;
    outcome.retention_trained = result.retention_loss_trained;
    outcome.retention_limit = retention_limit;
    if (result.success) {
        outcome.kind = published ? TrainOutcomeKind::Published : TrainOutcomeKind::PublishFailed;
        if (!published)
            outcome.reason = publish_error;
        return outcome;
    }
    if (result.aborted) {
        outcome.kind = TrainOutcomeKind::Cancelled;
        return outcome;
    }
    // The gate's own rule, read from the two numbers and not from the error text.
    const bool both_read = std::isfinite(result.retention_loss_base) &&
                           std::isfinite(result.retention_loss_trained) &&
                           result.retention_loss_base > 0.0 && result.retention_loss_trained > 0.0;
    if (retention_limit > 0.0 && both_read &&
        result.retention_loss_trained - result.retention_loss_base > retention_limit) {
        outcome.kind = TrainOutcomeKind::RetentionRejected;
        return outcome;
    }
    outcome.kind = TrainOutcomeKind::Failed;
    outcome.reason = result.error_msg;
    return outcome;
}

std::string format_train_outcome(const TrainOutcome& outcome) {
    const double rise = outcome.retention_trained - outcome.retention_base;
    const std::string signed_rise = (rise < 0.0 ? "" : "+") + format_fixed(rise, 2);
    const std::string limit = format_limit(outcome.retention_limit);
    switch (outcome.kind) {
    case TrainOutcomeKind::Published:
        if (outcome.retention_base > 0.0 && outcome.retention_limit > 0.0)
            return "Personalized model ready · retention " + signed_rise + " (limit " + limit + ")";
        return "Personalized model ready";
    case TrainOutcomeKind::RetentionRejected:
        return "Not published: the model drifted too far from what it knew (" + signed_rise +
               ", limit " + limit + "). The model you were using is unchanged.";
    case TrainOutcomeKind::Cancelled:
        return "Training cancelled. Nothing was changed.";
    case TrainOutcomeKind::PublishFailed:
        return "Train OK but publish failed: " + outcome.reason;
    case TrainOutcomeKind::Failed:
        return "Training failed: " + outcome.reason;
    }
    return "Training failed: " + outcome.reason;
}

std::string format_train_progress_json(const DeviceTrainProgress& p) {
    const char* stage = training_stage_name(p.stage);
    char buf[400];
    std::snprintf(buf, sizeof(buf),
                  "{\"stage\":\"%s\",\"epoch\":%d,\"epochs\":%d,\"ibatch\":%lld,"
                  "\"ibatch_max\":%lld,\"loss\":%.6f,\"fraction\":%.4f,\"elapsed_s\":%.1f}",
                  stage, p.epoch, p.epochs, static_cast<long long>(p.ibatch),
                  static_cast<long long>(p.ibatch_max), std::isfinite(p.loss) ? p.loss : 0.0,
                  train_progress_fraction(p), p.elapsed_s);
    return std::string(buf);
}

std::string format_train_outcome_json(const TrainOutcome& outcome) {
    return std::string("{\"outcome\":\"") + train_outcome_name(outcome.kind) + "\",\"message\":\"" +
           json_escape(format_train_outcome(outcome)) + "\"}";
}

std::string parse_train_result_done(const std::string& content) {
    size_t i = 0;
    while (i < content.size() && std::isspace(static_cast<unsigned char>(content[i])))
        ++i;
    if (content.compare(i, 2, "ok") == 0)
        return "ok";
    if (content.compare(i, 4, "fail") == 0)
        return "fail";
    return {};
}

} // namespace xllama
