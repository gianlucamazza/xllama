// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/trained_model.h"

#include "xllama/api_chat_wire.h"
#include "xllama/atomic_file.h"
#include "xllama/model_provision.h"
#include "xllama/utf8_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace xllama {

namespace fs = std::filesystem;

namespace {

using Json = nlohmann::ordered_json;

void set_err(std::string* err, const std::string& msg) {
    if (err)
        *err = msg;
}

std::string read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string text_field(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string();
}

double number_field(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_number() ? it->get<double>() : 0.0;
}

// --- Publication journal ----------------------------------------------------
// Every step is durable before the next one starts (atomic_file.h), so the
// journal a restart reads is the one on the device.

void move_durably(const fs::path& from, const fs::path& to) {
    std::error_code ec;
    if (!durable_rename(from, to, ec))
        throw std::runtime_error("Could not move " + from.filename().string() + " to " +
                                 to.filename().string() + ": " + ec.message());
}

void copy_durably(const fs::path& from, const fs::path& to) {
    fs::copy_file(from, to, fs::copy_options::overwrite_existing);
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

// Delete a directory and everything in it, then flush its parent's entry.
void remove_directory_durably(const fs::path& dir) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (ec)
        throw std::runtime_error("Could not remove " + dir.filename().string() + ": " +
                                 ec.message());
    if (!sync_directory(dir.parent_path(), ec))
        throw std::runtime_error("Could not flush " + dir.parent_path().filename().string() + ": " +
                                 ec.message());
}

// Move the journal out of the recovery path before deleting its contents. A
// restart then sees either a complete rollback journal or a committed generation.
void finish_journal(const fs::path& dir) {
    const auto done = dir / ".publish-done";
    move_durably(dir / ".publish-pending", done);
    std::error_code ignored;
    fs::remove_all(done, ignored);
}

void restore_file(const fs::path& journal, const char* name, const fs::path& target) {
    const auto backup = journal / name;
    if (fs::exists(backup))
        move_durably(backup, target);
    else if (fs::exists(journal / (std::string(name) + ".absent")))
        remove_durably(target);
    // An existing target with neither record was never moved, or already restored.
}

void prepare_backup(const fs::path& stage, const char* name, const fs::path& target) {
    if (!fs::exists(target)) {
        if (!replace_file_bytes(stage / (std::string(name) + ".absent"), ""))
            throw std::runtime_error("Could not record prior publication state");
    } else if (!fs::is_regular_file(target)) {
        throw std::runtime_error("Unexpected directory in model publication");
    }
}

} // namespace

bool trained_model_id_valid(std::string_view id) {
    if (id.empty() || id.size() > 64)
        return false;
    auto alnum = [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); };
    if (!alnum(id.front()))
        return false;
    return std::all_of(id.begin(), id.end(),
                       [&](char c) { return alnum(c) || c == '.' || c == '_' || c == '-'; });
}

std::string utc_timestamp_now() {
    return utc_timestamp(std::time(nullptr));
}

const char* trained_weight_file(const TrainedModel& m) {
    return m.adapter ? kTrainedAdapterFile : kTrainedModelFile;
}

std::string format_trained_provenance(const TrainedModel& m) {
    Json root;
    // Schema 1 is a merged model; schema 2 is the first that can say `adapter`.
    root["schema"] = m.adapter ? 2 : 1;
    root["id"] = m.id;
    root["display"] = m.display;
    root["base"] = {{"id", m.base.id},
                    {"file", m.base.file},
                    {"sha256", m.base.sha256},
                    {"source", m.base.source}};
    root["method"] = m.method;
    root["created"] = m.created;
    root["samples"] = m.samples;
    root["retention"] = {
        {"base", m.retention_base}, {"trained", m.retention_trained}, {"limit", m.retention_limit}};
    root["model_bytes"] = m.model_bytes;
    if (m.adapter)
        root["adapter"] = {{"file", kTrainedAdapterFile}, {"scale", m.adapter_scale}};
    return root.dump(2) + "\n";
}

std::optional<TrainedModel> parse_trained_provenance(std::string_view json, std::string* err) {
    const Json root = Json::parse(json.begin(), json.end(), nullptr, /*allow_exceptions=*/false);
    if (!root.is_object()) {
        set_err(err, "provenance.json is not a JSON object");
        return std::nullopt;
    }
    const auto schema = root.find("schema");
    if (schema == root.end() || !schema->is_number_integer()) {
        set_err(err, "provenance.json has no schema");
        return std::nullopt;
    }
    if (schema->get<int>() > kTrainedProvenanceSchema || schema->get<int>() < 1) {
        set_err(err, "provenance.json schema " + std::to_string(schema->get<int>()) +
                         " is not one this build reads");
        return std::nullopt;
    }
    TrainedModel m;
    m.id = text_field(root, "id");
    m.display = text_field(root, "display");
    if (!trained_model_id_valid(m.id)) {
        set_err(err, "provenance.json has no valid id");
        return std::nullopt;
    }
    if (m.display.empty()) {
        set_err(err, "provenance.json has no display name");
        return std::nullopt;
    }
    if (const auto base = root.find("base"); base != root.end() && base->is_object()) {
        m.base.id = text_field(*base, "id");
        m.base.file = text_field(*base, "file");
        m.base.sha256 = text_field(*base, "sha256");
        m.base.source = text_field(*base, "source");
    }
    m.method = text_field(root, "method");
    m.created = text_field(root, "created");
    m.samples = static_cast<int>(number_field(root, "samples"));
    if (const auto r = root.find("retention"); r != root.end() && r->is_object()) {
        m.retention_base = number_field(*r, "base");
        m.retention_trained = number_field(*r, "trained");
        m.retention_limit = number_field(*r, "limit");
    }
    const double bytes = number_field(root, "model_bytes");
    m.model_bytes = bytes > 0 ? static_cast<std::uint64_t>(bytes) : 0;
    if (const auto a = root.find("adapter"); a != root.end()) {
        if (schema->get<int>() < 2 || !a->is_object()) {
            set_err(err, "provenance.json has an adapter that its schema cannot say");
            return std::nullopt;
        }
        if (text_field(*a, "file") != kTrainedAdapterFile) {
            set_err(err, std::string("provenance.json adapter file is not ") + kTrainedAdapterFile);
            return std::nullopt;
        }
        const auto scale = a->find("scale");
        if (scale != a->end() && (!scale->is_number() || !std::isfinite(scale->get<double>()) ||
                                  scale->get<double>() <= 0.0)) {
            set_err(err, "provenance.json adapter scale is not a positive number");
            return std::nullopt;
        }
        if (m.base.id.empty()) {
            set_err(err, "provenance.json adapter names no base catalogue model");
            return std::nullopt;
        }
        m.adapter = true;
        m.adapter_scale = scale != a->end() ? scale->get<double>() : 1.0;
    }
    return m;
}

std::optional<TrainedModel> read_trained_model(const fs::path& local, const std::string& id,
                                               std::string* why) {
    set_err(why, "");
    std::error_code ec;
    const fs::path dir = local / kTrainedRootDir / fs::u8path(id);
    // An empty directory is what removing a model's files leaves (WDP deletes
    // files, not directories): no model, and nothing to report.
    if (!fs::is_directory(dir, ec) || fs::is_empty(dir, ec))
        return std::nullopt;
    if (!trained_model_id_valid(id)) {
        set_err(why, "not a trained model id");
        return std::nullopt;
    }
    if (fs::exists(dir / kTrainedRemovingMarker, ec)) {
        set_err(why, "being removed");
        return std::nullopt;
    }
    if (!fs::is_regular_file(dir / kModelCompleteMarker, ec)) {
        set_err(why, "incomplete");
        return std::nullopt;
    }
    std::string error;
    auto m = parse_trained_provenance(read_bytes(dir / kTrainedProvenanceFile), &error);
    if (!m) {
        set_err(why, error);
        return std::nullopt;
    }
    if (m->id != id) {
        set_err(why, "provenance.json names " + m->id);
        return std::nullopt;
    }
    if (!fs::is_regular_file(dir / trained_weight_file(*m), ec)) {
        set_err(why, std::string("incomplete: no ") + trained_weight_file(*m));
        return std::nullopt;
    }
    return m;
}

std::vector<TrainedModel> list_trained_models(const fs::path& local,
                                              std::vector<std::string>* skipped) {
    std::vector<TrainedModel> out;
    std::error_code ec;
    for (const auto& dir : fs::directory_iterator(local / kTrainedRootDir, ec)) {
        if (!dir.is_directory(ec))
            continue;
        const std::string name = dir.path().filename().string();
        std::string why;
        if (auto m = read_trained_model(local, name, &why))
            out.push_back(std::move(*m));
        else if (!why.empty() && skipped)
            skipped->push_back(std::string(kTrainedRootDir) + "/" + name + ": " + why);
    }
    std::sort(out.begin(), out.end(),
              [](const TrainedModel& a, const TrainedModel& b) { return a.id < b.id; });
    return out;
}

namespace {
bool dir_loadable(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec))
        return false;
    std::vector<std::string> files;
    for (const auto& f : fs::directory_iterator(dir, ec))
        files.push_back(f.path().filename().string());
    return !ec && model_dir_files_ready(files);
}

bool plain_id(const std::string& id) {
    return !id.empty() && id.find_first_of("\\/:") == std::string::npos && id != "." &&
           id.find("..") == std::string::npos;
}
} // namespace

bool local_model_servable(const fs::path& local, const std::string& id) {
    if (!plain_id(id))
        return false;
    if (const auto t = read_trained_model(local, id))
        return !t->adapter ||
               (plain_id(t->base.id) && dir_loadable(local / kModelsRootDir / t->base.id));
    return dir_loadable(local / kModelsRootDir / fs::u8path(id));
}

std::vector<std::string> local_servable_model_ids(const fs::path& local) {
    std::vector<std::string> ids;
    std::error_code ec;
    for (const char* root : {kModelsRootDir, kTrainedRootDir})
        for (const auto& entry : fs::directory_iterator(local / root, ec)) {
            const std::string id = entry.path().filename().string();
            if (entry.is_directory(ec) && local_model_servable(local, id) &&
                std::find(ids.begin(), ids.end(), id) == ids.end())
                ids.push_back(id);
        }
    std::sort(ids.begin(), ids.end());
    return ids;
}

fs::path local_model_dir(const fs::path& local, const std::string& id) {
    const fs::path trained = local / kTrainedRootDir / fs::u8path(id);
    std::error_code ec;
    if (trained_model_id_valid(id) && fs::is_regular_file(trained / kTrainedProvenanceFile, ec))
        return trained;
    return local / kModelsRootDir / fs::u8path(id);
}

ManifestEntry trained_manifest_entry(const TrainedModel& m, const ManifestEntry* base_entry) {
    ManifestEntry e;
    e.name = utf8_to_wstring(m.id);
    e.display = utf8_to_wstring(m.display);
    e.kind = L"gguf";
    e.files = {
        ModelFile{utf8_to_wstring(trained_weight_file(m)), L"", m.model_bytes, L"", L"weight"}};
    e.origin = ModelOrigin::Trained;
    e.base = utf8_to_wstring(m.base.id);
    if (base_entry) {
        e.role = base_entry->role;
        e.sampling = base_entry->sampling;
        e.model_name = base_entry->model_name;
        e.maker = base_entry->maker;
    }
    if (m.adapter) {
        e.lora = utf8_to_wstring(kTrainedAdapterFile);
        e.lora_scale = m.adapter_scale;
        if (base_entry) {
            // The base file is what loads: its measured limits hold.
            e.n_ctx = base_entry->n_ctx;
            e.gpu_layers = base_entry->gpu_layers;
            e.headroom_mb = base_entry->headroom_mb;
        }
    }
    return e;
}

std::wstring trained_adapter_base(const ManifestEntry& e) {
    return e.origin == ModelOrigin::Trained && !e.lora.empty() ? e.base : std::wstring();
}

void merge_trained_entries(std::vector<ManifestEntry>& catalogue,
                           const std::vector<TrainedModel>& trained,
                           std::vector<std::string>* skipped) {
    const std::size_t known = catalogue.size();
    for (const TrainedModel& m : trained) {
        const std::wstring id = utf8_to_wstring(m.id);
        if (FindManifestEntry(catalogue, id)) {
            if (skipped)
                skipped->push_back(std::string(kTrainedRootDir) + "/" + m.id +
                                   ": the catalogue already has this id");
            continue;
        }
        // Inherit from the base only when the base is a downloaded catalogue
        // model, never from another trained model or an operator entry.
        const ManifestEntry* base = nullptr;
        if (!m.base.id.empty())
            for (std::size_t i = 0; i < known; ++i)
                if (catalogue[i].name == utf8_to_wstring(m.base.id) &&
                    catalogue[i].origin == ModelOrigin::Catalogue)
                    base = &catalogue[i];
        if (m.adapter && (!base || base->kind != L"gguf")) {
            if (skipped)
                skipped->push_back(std::string(kTrainedRootDir) + "/" + m.id + ": its base " +
                                   m.base.id + " is not a catalogue GGUF model");
            continue;
        }
        ManifestEntry e = trained_manifest_entry(m, base);
        catalogue.push_back(std::move(e));
    }
}

bool recover_trained_model(const fs::path& local, const std::string& id, std::string* err) {
    if (!trained_model_id_valid(id)) {
        set_err(err, "invalid trained model id");
        return false;
    }
    const fs::path dir = local / kTrainedRootDir / id;
    const fs::path pending = dir / ".publish-pending";
    try {
        // What deleting a model's files over the Device Portal leaves (WDP
        // removes files, not directories): an empty directory, dropped here.
        std::error_code ec;
        if (fs::is_directory(dir, ec) && fs::is_empty(dir, ec)) {
            fs::remove(dir, ec);
            return true;
        }
        // A removal that did not finish: nothing in the directory is a model.
        if (fs::exists(dir / kTrainedRemovingMarker)) {
            remove_directory_durably(dir);
            return true;
        }
        std::error_code ignored;
        // These two contain no rollback state the live generation needs.
        fs::remove_all(dir / ".publish-stage", ignored);
        fs::remove_all(dir / ".publish-done", ignored);
        if (!fs::exists(pending))
            return true;
        restore_file(pending, "old-model", dir / kTrainedModelFile);
        restore_file(pending, "old-provenance", dir / kTrainedProvenanceFile);
        restore_file(pending, "old-marker", dir / kModelCompleteMarker);
        finish_journal(dir);
        return true;
    } catch (const std::exception& e) {
        set_err(err, e.what());
        return false;
    }
}

bool recover_trained_models(const fs::path& local, std::string* err) {
    bool ok = true;
    std::error_code ec;
    for (const auto& dir : fs::directory_iterator(local / kTrainedRootDir, ec)) {
        const std::string id = dir.path().filename().string();
        if (!dir.is_directory(ec) || !trained_model_id_valid(id))
            continue;
        std::string error;
        if (!recover_trained_model(local, id, &error)) {
            if (ok)
                set_err(err, std::string(kTrainedRootDir) + "/" + id + ": " + error);
            ok = false;
        }
    }
    return ok;
}

std::optional<TrainedRemoval> trained_model_in_use(std::string_view id,
                                                   const TrainedModelUse& use) {
    if (!id.empty() && id == use.resident)
        return TrainedRemoval::Resident;
    if (!id.empty() && id == use.selected)
        return TrainedRemoval::Selected;
    return std::nullopt;
}

TrainedRemoval remove_trained_model(const fs::path& local, const std::string& id,
                                    ModelWriteGate& writers, const TrainedModelUse& use,
                                    std::string* err) {
    if (!trained_model_id_valid(id))
        return TrainedRemoval::InvalidId;
    const ModelWriteGate::Permit permit = writers.try_acquire();
    if (!permit.owns_lock())
        return TrainedRemoval::WriterBusy;
    const fs::path dir = local / kTrainedRootDir / id;
    std::error_code ec;
    if (!fs::is_directory(fs::symlink_status(dir, ec)) || fs::is_empty(dir, ec))
        return TrainedRemoval::NotFound;
    if (const auto in_use = trained_model_in_use(id, use))
        return *in_use;
    try {
        if (!replace_file_bytes(dir / kTrainedRemovingMarker, "ok"))
            throw std::runtime_error("Could not mark the model for removal");
        remove_durably(dir / kModelCompleteMarker);
        remove_durably(dir / kTrainedProvenanceFile);
        remove_directory_durably(dir);
        return TrainedRemoval::Removed;
    } catch (const std::exception& e) {
        set_err(err, e.what());
        return TrainedRemoval::Failed;
    }
}

bool publish_trained_model(const fs::path& local, TrainedModel meta, const fs::path& merged,
                           std::string* err) {
    if (!trained_model_id_valid(meta.id)) {
        set_err(err, "invalid trained model id");
        return false;
    }
    if (meta.adapter) {
        set_err(err, "an adapter model is published by uploading its directory");
        return false;
    }
    if (const auto current = read_trained_model(local, meta.id); current && current->adapter) {
        set_err(err, "trained model " + meta.id +
                         " is a LoRA adapter; merged weights do not "
                         "replace it");
        return false;
    }
    const fs::path dir = local / kTrainedRootDir / meta.id;
    const fs::path stage = dir / ".publish-stage";
    const fs::path pending = dir / ".publish-pending";
    const fs::path model = dir / kTrainedModelFile;
    const fs::path provenance = dir / kTrainedProvenanceFile;
    const fs::path marker = dir / kModelCompleteMarker;
    if (!recover_trained_model(local, meta.id, err))
        return false;
    try {
        fs::create_directories(stage);
        prepare_backup(stage, "old-model", model);
        prepare_backup(stage, "old-provenance", provenance);
        prepare_backup(stage, "old-marker", marker);
        if (fs::exists(provenance))
            copy_durably(provenance, stage / "old-provenance");
        if (fs::exists(marker))
            copy_durably(marker, stage / "old-marker");
        const auto size = fs::file_size(merged);
        if (size == 0)
            throw std::runtime_error("Empty trained model");
        meta.model_bytes = size;
        copy_durably(merged, stage / "new-model");
        if (fs::file_size(stage / "new-model") != size ||
            !replace_file_bytes(stage / "new-provenance", format_trained_provenance(meta)) ||
            !replace_file_bytes(stage / "new-marker", "ok"))
            throw std::runtime_error("Could not stage the trained model");
        std::error_code sync_ec;
        if (!sync_directory(stage, sync_ec))
            throw std::runtime_error("Could not flush the publication stage: " + sync_ec.message());
        move_durably(stage, pending);
        // On Windows a removal is not write-through; a marker that survives a
        // power loss is still rolled back from the journal on restart.
        if (fs::exists(marker))
            remove_durably(marker);
        if (fs::exists(model))
            move_durably(model, pending / "old-model");
        if (fs::exists(provenance))
            remove_durably(provenance);
        move_durably(pending / "new-model", model);
        move_durably(pending / "new-provenance", provenance);
        move_durably(pending / "new-marker", marker);
        finish_journal(dir);
        return true;
    } catch (const std::exception& e) {
        set_err(err, e.what());
        std::error_code ignored;
        fs::remove_all(stage, ignored);
        std::string recovery_error;
        if (!recover_trained_model(local, meta.id, &recovery_error) && err)
            *err += "; recovery: " + recovery_error;
        return false;
    }
}

} // namespace xllama
