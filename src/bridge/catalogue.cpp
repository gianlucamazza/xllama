// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/catalogue.h"

#include "xllama/utf8_utils.h"

#include <nlohmann/json.hpp>

#include <climits>
#include <cmath>
#include <optional>
#include <utility>

namespace xllama {

namespace {

using json = nlohmann::json;

// Thrown inside one entry's parse; the entry is skipped with this reason.
struct EntryError {
    std::string reason;
};

const json* member(const json& object, const char* key) {
    const auto it = object.find(key);
    return it == object.end() || it->is_null() ? nullptr : &*it;
}

std::wstring text(const json& object, const char* key, std::wstring fallback = {}) {
    const json* v = member(object, key);
    if (!v)
        return fallback;
    if (!v->is_string())
        throw EntryError{std::string(key) + " must be a string"};
    return utf8_to_wstring(v->get<std::string>());
}

// A whole number in [0, max]: counts, sizes and layer numbers.
double count(const json& object, const char* key, double max) {
    const json* v = member(object, key);
    if (!v)
        return 0;
    if (!v->is_number())
        throw EntryError{std::string(key) + " must be a number"};
    const double d = v->get<double>();
    if (!std::isfinite(d) || d != std::floor(d) || d < 0 || d > max)
        throw EntryError{std::string(key) + " must be a whole number from 0"};
    return d;
}

// A finite rate >= 0 (tok/s); absent is 0.
double rate(const json& object, const char* key) {
    const json* v = member(object, key);
    if (!v)
        return 0;
    if (!v->is_number())
        throw EntryError{std::string(key) + " must be a number"};
    const double d = v->get<double>();
    if (!std::isfinite(d) || d < 0)
        throw EntryError{std::string(key) + " must be a number from 0"};
    return d;
}

ModelFile parse_file(const json& f) {
    if (!f.is_object())
        throw EntryError{"files[] entries must be objects"};
    ModelFile mf;
    mf.filename = text(f, "filename");
    mf.remote = text(f, "remote");
    // Exact in a double up to 2^53, far beyond any model file.
    mf.approx_bytes = static_cast<uint64_t>(count(f, "approx_bytes", 9007199254740992.0));
    mf.sha256 = text(f, "sha256");
    mf.role = text(f, "role");
    return mf;
}

ManifestEntry parse_entry(const json& obj) {
    ManifestEntry e;
    e.name = text(obj, "name");
    if (e.name.empty())
        return e;
    e.display = text(obj, "display", e.name);
    e.model_name = text(obj, "model_name");
    e.maker = text(obj, "maker");
    e.kind = text(obj, "kind", L"ort-genai");
    e.hf_base_url = text(obj, "hf_base_url");
    e.lora = text(obj, "lora");
    if (const json* scale = member(obj, "lora_scale")) {
        if (!scale->is_number())
            throw EntryError{"lora_scale must be a number"};
        e.lora_scale = scale->get<double>();
    }
    // 0 / absent → shipping default at session open (resolve_n_ctx).
    e.n_ctx = static_cast<int>(count(obj, "n_ctx", INT_MAX));
    // 0 / absent → keep Settings / UI n_predict (global default 512).
    e.n_predict = static_cast<int>(count(obj, "n_predict", INT_MAX));
    e.role = text(obj, "role");
    // 0 / absent → CPU; the operator knob still overrides (D3).
    e.gpu_layers = static_cast<int>(count(obj, "gpu_layers", INT_MAX));
    // 0 / absent → unmeasured: a transient job releases the chat model first.
    e.headroom_mb = static_cast<int>(count(obj, "headroom_mb", INT_MAX));
    if (const json* store = member(obj, "store")) {
        if (!store->is_boolean())
            throw EntryError{"store must be a boolean"};
        e.store = store->get<bool>();
    }
    if (const json* kv_q8 = member(obj, "kv_q8")) {
        if (!kv_q8->is_boolean())
            throw EntryError{"kv_q8 must be a boolean"};
        e.kv_q8 = kv_q8->get<bool>();
    }
    if (const json* measured = member(obj, "measured")) {
        if (!measured->is_object())
            throw EntryError{"measured must be an object"};
        e.measured.decode_tps = rate(*measured, "decode_tps");
        if (e.measured.decode_tps <= 0)
            throw EntryError{"measured.decode_tps must be above 0"};
        e.measured.prefill_tps = rate(*measured, "prefill_tps");
        e.measured.peak_mib = static_cast<int>(count(*measured, "peak_mib", INT_MAX));
        e.measured.source = text(*measured, "source");
    }
    if (const json* suggestion = member(obj, "suggested_for");
        suggestion && suggestion->is_string()) {
        const auto value = suggestion->get<std::string>();
        if (value == "balanced_chat" || value == "larger_chat" || value == "coding")
            e.suggested_for = value;
    }
    if (const json* recommended = member(obj, "recommended")) {
        if (!recommended->is_boolean())
            throw EntryError{"recommended must be a boolean"};
        e.recommended = recommended->get<bool>();
    }
    // A model default the API would reject is no default.
    if (const json* sampling = member(obj, "sampling")) {
        std::string error;
        const std::optional<SamplingOverrides> parsed =
            parse_sampling_overrides(sampling->dump(), &error);
        if (!parsed)
            throw EntryError{error};
        e.sampling = *parsed;
    }
    if (const json* files = member(obj, "files")) {
        if (!files->is_array())
            throw EntryError{"files must be an array"};
        for (const json& f : *files) {
            ModelFile mf = parse_file(f);
            if (!mf.filename.empty())
                e.files.push_back(std::move(mf));
        }
    }
    return e;
}

std::string entry_label(const json& obj, size_t index) {
    const json* name = member(obj, "name");
    if (name && name->is_string() && !name->get<std::string>().empty())
        return name->get<std::string>();
    return "models[" + std::to_string(index) + "]";
}

std::string envelope_text(const json& root, const char* key) {
    const json* v = member(root, key);
    return v && v->is_string() ? v->get<std::string>() : std::string();
}

} // namespace

const char* model_origin_name(ModelOrigin origin) {
    switch (origin) {
    case ModelOrigin::Catalogue:
        return "catalogue";
    case ModelOrigin::Override:
        return "override";
    case ModelOrigin::Trained:
        return "trained";
    }
    return "catalogue";
}

std::vector<ManifestEntry> parse_catalogue(std::string_view utf8,
                                           std::vector<std::string>* skipped) {
    std::vector<ManifestEntry> out;
    json root;
    try {
        root = json::parse(utf8.begin(), utf8.end());
    } catch (const json::exception& err) {
        // A syntax error, or a number beyond the range of a double (valid JSON
        // that RFC 8259 lets a parser refuse): no entry can be read, so the
        // reason is the document's.
        if (skipped)
            skipped->push_back(std::string("catalogue: cannot be parsed: ") + err.what());
        return out;
    }
    if (!root.is_object())
        return out;
    const json* models = member(root, "models");
    if (!models || !models->is_array())
        return out;
    for (size_t i = 0; i < models->size(); ++i) {
        const json& item = (*models)[i];
        if (!item.is_object()) {
            if (skipped)
                skipped->push_back("models[" + std::to_string(i) + "]: not an object");
            continue;
        }
        try {
            ManifestEntry e = parse_entry(item);
            if (!e.name.empty())
                out.push_back(std::move(e));
        } catch (const EntryError& err) {
            if (skipped)
                skipped->push_back(entry_label(item, i) + ": " + err.reason);
        }
    }
    return out;
}

CatalogueDocument read_catalogue_document(std::string_view utf8) {
    CatalogueDocument doc;
    const json root = json::parse(utf8.begin(), utf8.end(), nullptr, /*allow_exceptions=*/false);
    if (!root.is_object())
        return doc;
    if (!root.contains("payload") && !root.contains("signature")) {
        doc.kind = CatalogueDocKind::Plain;
        return doc;
    }
    doc.kind = CatalogueDocKind::Signed;
    if (const json* v = member(root, "schema_version"); v && v->is_number())
        doc.envelope.schema_version = v->get<double>();
    doc.envelope.key_id = envelope_text(root, "key_id");
    doc.envelope.payload = envelope_text(root, "payload");
    doc.envelope.signature = envelope_text(root, "signature");
    doc.envelope.catalogue_version = envelope_text(root, "catalogue_version");
    return doc;
}

bool trusted_entries_have_hashes(const std::vector<ManifestEntry>& entries) {
    for (const auto& entry : entries) {
        if (entry.hf_base_url.empty())
            continue;
        for (const auto& file : entry.files) {
            if (file.sha256.size() != 64)
                return false;
            for (wchar_t c : file.sha256) {
                const bool hex = (c >= L'0' && c <= L'9') || (c >= L'a' && c <= L'f');
                if (!hex)
                    return false;
            }
        }
    }
    return true;
}

} // namespace xllama
