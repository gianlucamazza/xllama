// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/personalize.h"
#include "xllama/api_chat_wire.h"
#include "xllama/atomic_file.h"
#include "xllama/json_utils.h"
#include "xllama/preference_capture.h"
#include "xllama/training.h"
#include "xllama/utf8_utils.h"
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
    job.name = spec.name.empty() ? kPersonalizedModelId : spec.name;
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

namespace {
namespace fs = std::filesystem;

void move_durably(const fs::path& from, const fs::path& to) {
    std::error_code ec;
    if (!durable_rename(from, to, ec))
        throw std::runtime_error("Could not move " + from.filename().string() + " to " +
                                 to.filename().string() + ": " + ec.message());
}

void remove_durably(const fs::path& path) {
    std::error_code ec;
    if (!remove_file_durable(path, ec))
        throw std::runtime_error("Could not remove " + path.filename().string() + ": " +
                                 ec.message());
}

void restore_legacy_file(const fs::path& journal, const char* name, const fs::path& target) {
    const auto backup = journal / name;
    if (fs::exists(backup))
        move_durably(backup, target);
    else if (fs::exists(journal / (std::string(name) + ".absent")))
        remove_durably(target);
}

// The "personalized" entry the old publisher put in the operator's override.
void drop_legacy_override_entry(const fs::path& manifest) {
    using Json = nlohmann::ordered_json;
    std::error_code ec;
    if (!fs::exists(manifest, ec))
        return;
    std::ifstream input(manifest, std::ios::binary);
    Json root = Json::parse(input, nullptr, false);
    input.close();
    if (!root.is_object() || !root.contains("models") || !root["models"].is_array())
        return; // not ours to rewrite; LoadModelManifest reports it
    auto& models = root["models"];
    const auto before = models.size();
    for (auto it = models.begin(); it != models.end();) {
        if (it->is_object() && it->contains("name") && it->at("name") == kPersonalizedModelId)
            it = models.erase(it);
        else
            ++it;
    }
    if (models.size() != before && !replace_file_bytes(manifest, root.dump(2)))
        throw std::runtime_error("Could not rewrite the local manifest");
}
} // namespace

bool migrate_legacy_personalized(const fs::path& local, std::string* err) {
    const fs::path legacy = local / kModelsRootDir / kPersonalizedModelId;
    const fs::path dir = local / kTrainedRootDir / kPersonalizedModelId;
    try {
        std::error_code ec;
        // Finish an interrupted publication of the old layout first: its
        // journal also restores the operator manifest it had rewritten.
        const fs::path pending = legacy / ".publish-pending";
        fs::remove_all(legacy / ".publish-stage", ec);
        fs::remove_all(legacy / ".publish-done", ec);
        if (fs::exists(pending)) {
            restore_legacy_file(pending, "old-model", legacy / kTrainedModelFile);
            restore_legacy_file(pending, "old-manifest", local / "manifest.json");
            restore_legacy_file(pending, "old-marker", legacy / kModelCompleteMarker);
            move_durably(pending, legacy / ".publish-done");
            fs::remove_all(legacy / ".publish-done", ec);
        }
        const bool legacy_model = fs::is_regular_file(legacy / kTrainedModelFile, ec) &&
                                  fs::is_regular_file(legacy / kModelCompleteMarker, ec);
        // A migration cut short after the move: the weights are already here.
        const bool moved = !fs::exists(dir / kModelCompleteMarker, ec) &&
                           fs::is_regular_file(dir / kTrainedModelFile, ec);
        if (!legacy_model && !moved) {
            drop_legacy_override_entry(local / "manifest.json");
            return true;
        }
        if (fs::exists(dir / kModelCompleteMarker, ec))
            return true; // a model published with provenance wins; leave the old one alone
        fs::create_directories(dir);
        if (legacy_model) {
            remove_durably(legacy / kModelCompleteMarker);
            move_durably(legacy / kTrainedModelFile, dir / kTrainedModelFile);
        }
        TrainedModel m;
        m.id = kPersonalizedModelId;
        m.display = kPersonalizedDisplay;
        m.method = "partial_ft";
        m.base.source = "not recorded: published before trained models kept their provenance";
        m.model_bytes = fs::file_size(dir / kTrainedModelFile);
        if (!replace_file_bytes(dir / kTrainedProvenanceFile, format_trained_provenance(m)) ||
            !replace_file_bytes(dir / kModelCompleteMarker, "ok"))
            throw std::runtime_error("Could not write the migrated model's provenance");
        drop_legacy_override_entry(local / "manifest.json");
        fs::remove_all(legacy, ec);
        return true;
    } catch (const std::exception& e) {
        set_err(err, std::string("migrating the personalized model: ") + e.what());
        return false;
    }
}

bool recover_trained_storage(const fs::path& local, std::string* err) {
    return migrate_legacy_personalized(local, err) && recover_trained_models(local, err);
}

TrainedBase personalize_base_provenance(const std::string& base_path,
                                        const ManifestEntry* catalogue_base,
                                        const std::string& sidecar_json) {
    TrainedBase base;
    base.file = base_path;
    if (catalogue_base && catalogue_base->origin == ModelOrigin::Catalogue) {
        base.id = wstring_to_utf8(catalogue_base->name);
        for (const ModelFile& f : catalogue_base->files)
            if (!f.sha256.empty() && (f.role.empty() || f.role == L"weight")) {
                base.sha256 = wstring_to_utf8(f.sha256);
                break;
            }
        base.source = "catalogue";
        return base;
    }
    using Json = nlohmann::json;
    const Json side = Json::parse(sidecar_json, nullptr, false);
    if (side.is_object() && side.contains("source") && side["source"].is_string() &&
        !side["source"].get<std::string>().empty())
        base.source = side["source"].get<std::string>();
    else
        base.source = "operator upload; no " + std::string(kPersonalizeBaseSidecar) +
                      " says where it came from";
    if (side.is_object() && side.contains("base") && side["base"].is_string())
        base.id = side["base"].get<std::string>();
    return base;
}

namespace {
// Characters as typed: UTF-8 bytes that start a code point.
std::size_t utf8_codepoint_count(std::string_view s) {
    return static_cast<std::size_t>(std::count_if(
        s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}
} // namespace

std::string trained_id_from_name(std::string_view name) {
    std::string id;
    bool gap = false;
    for (const char raw : name) {
        const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(raw)));
        const bool keep =
            (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!keep) {
            gap = true;
            continue;
        }
        if (gap && !id.empty() && id.back() != '-' && c != '-')
            id.push_back('-');
        gap = false;
        if (id.empty() && !std::isalnum(static_cast<unsigned char>(c)))
            continue; // an id starts with a letter or digit
        id.push_back(c);
    }
    while (!id.empty() && !std::isalnum(static_cast<unsigned char>(id.back())))
        id.pop_back();
    if (id.size() > 64)
        id.resize(64);
    while (!id.empty() && !std::isalnum(static_cast<unsigned char>(id.back())))
        id.pop_back();
    return id;
}

std::optional<PersonalizeTarget> personalize_target(std::string_view name, std::time_t now,
                                                    const std::vector<std::string>& reserved_ids,
                                                    std::string* err) {
    const auto blank = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!name.empty() && blank(static_cast<unsigned char>(name.front())))
        name.remove_prefix(1);
    while (!name.empty() && blank(static_cast<unsigned char>(name.back())))
        name.remove_suffix(1);
    PersonalizeTarget t;
    if (name.empty()) {
        const std::string ts = utc_timestamp(now); // 2026-12-01T21:00:00Z
        std::string digits;
        for (const char c : ts.substr(0, 19))
            if (c != ':' && c != '-')
                digits.push_back(c == 'T' ? '-' : c);
        t.id = kPersonalizedIdPrefix + digits;
        t.display = "Personalized " + ts.substr(0, 10) + " " + ts.substr(11, 5) + " UTC";
        return t;
    }
    if (utf8_codepoint_count(name) > kPersonalizeNameMax) {
        set_err(err,
                "The name is longer than " + std::to_string(kPersonalizeNameMax) + " characters.");
        return std::nullopt;
    }
    t.id = trained_id_from_name(name);
    if (!trained_model_id_valid(t.id)) {
        set_err(err, "Use letters or digits in the name.");
        return std::nullopt;
    }
    if (std::find(reserved_ids.begin(), reserved_ids.end(), t.id) != reserved_ids.end()) {
        set_err(err, "\"" + t.id +
                         "\" is a catalogue model or a LoRA adapter, which a run cannot "
                         "replace. Choose another name.");
        return std::nullopt;
    }
    t.display = std::string(name);
    return t;
}

TrainedModel make_personalized_model(const PersonalizeTarget& target, const TrainedBase& base,
                                     const std::string& created, int samples,
                                     const TrainOutcome& outcome) {
    TrainedModel m;
    m.id = target.id;
    m.display = target.display;
    m.base = base;
    m.method = "partial_ft";
    m.created = created;
    m.samples = samples;
    m.retention_base = outcome.retention_base;
    m.retention_trained = outcome.retention_trained;
    m.retention_limit = outcome.retention_limit;
    return m;
}

bool publish_personalized_model(const fs::path& local, const TrainedModel& meta,
                                const fs::path& merged, std::string* err) {
    if (!recover_trained_storage(local, err) || !publish_trained_model(local, meta, merged, err))
        return false;
    // The published copy is the model now; the run's merged.gguf is a
    // duplicate of several hundred MB.
    std::error_code ignored;
    fs::remove(merged, ignored);
    return true;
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
    std::string out = std::string("{\"outcome\":\"") + train_outcome_name(outcome.kind) +
                      "\",\"message\":\"" + json_escape(format_train_outcome(outcome)) + "\"";
    if (outcome.kind == TrainOutcomeKind::Published && !outcome.model.empty())
        out += ",\"model\":\"" + json_escape(outcome.model) + "\"";
    return out + "}";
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
