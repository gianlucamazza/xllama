// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The model catalogue (uwp/models/manifest.json, and a LocalState override):
// its entry type and its parser. The UWP app reads the files, verifies the
// signed envelope and merges the override (model-downloader.cpp); the
// document rules live here, so they are host-tested against the shipped
// manifest instead of living in WinRT JsonObject accessors.
//
// WinRT-free, host-testable.
#pragma once

#include "xllama/model_sampling.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

struct ModelFile {
    // Local path under the model dir; may contain subdirs ("unet/model.onnx").
    std::wstring filename;
    // Asset name in the download source (release assets are flat); empty =
    // same as filename.
    std::wstring remote;
    uint64_t approx_bytes = 0; // 0 = unknown; progress bar + skip-if-present completeness
    // Lowercase SHA-256 of the complete file. Empty is permitted only for
    // legacy/custom Dev Mode entries; trusted catalogue entries must provide it.
    std::wstring sha256;
    // files[].role: empty applies the documented filename default in
    // model_file_plan.h. "weight"/"data" count for verification; "licence"/
    // "notice"/"sidecar" fetch independently and never invalidate weights.
    std::wstring role;
};

// Series S figures for one catalogue entry, copied from the generated row of
// bench/benchmark-summary.json named by `source` (scripts/check-coherence.py
// fails when a copy drifts from that row). They let the app show measured
// speed and memory before a download. decode_tps == 0 means not measured.
struct ModelMeasurement {
    double decode_tps = 0;  // decode tok/s, median of the recorded repeats
    double prefill_tps = 0; // prompt tok/s; 0 when the row has none
    int peak_mib = 0;       // peak working set, MiB
    std::wstring source;    // bench/results path of the row, for provenance
};

// Where a catalogue entry comes from. Catalogue: the signed catalogue in the
// package. Override: the operator's LocalState\manifest.json (Developer Mode),
// which may replace a catalogue entry or add one. Trained: a model trained on
// this device (trained_model.h), kept apart from the downloads.
enum class ModelOrigin { Catalogue, Override, Trained };

// "catalogue" | "override" | "trained".
const char* model_origin_name(ModelOrigin origin);

// One entry of the model catalogue. An empty hf_base_url means the model cannot
// be auto-downloaded (USB/Device-Portal provisioning only). kind selects the
// consumer AND the backend: "ort-genai" (default, chat picker, ORT GenAI
// backend), "diffusion" (image dialog; hidden from the chat picker), or "gguf"
// (chat picker, llama.cpp backend).
struct ManifestEntry {
    std::wstring name;
    std::wstring display;
    // Optional: the model as its card names it, without packaging details, and
    // who trained it. Discovery reports them beside `display` (#961); the app
    // does not use them.
    std::wstring model_name;
    std::wstring maker;
    std::wstring kind{L"ort-genai"};
    std::wstring hf_base_url;
    std::vector<ModelFile> files;
    // Optional GGUF LoRA relative to the model dir (llama.cpp only). Empty = none.
    // Catalogue publish contract for fine-tuned adapters (training pillar Lane C).
    std::wstring lora;
    double lora_scale = 1.0;
    // Optional session context size (0 = kDefaultNCtx). Coding models use 4096.
    // Bounded per backend by catalogue_n_ctx() / bound_gguf_n_ctx() (routing_policy.h).
    int n_ctx = 0;
    // Optional Max-new-tokens default when the user (or autopilot) selects this
    // model (0 = leave the UI/settings value alone). Added for a thinking model
    // whose CoT+answer did not fit the UI default 512 (#223); no catalogue entry
    // sets it since that model was retired (#981).
    int n_predict = 0;
    // Optional workload role: "" (general chat) or "coding". Drives denser
    // token estimates and the coding system-prompt default on the LAN API.
    std::wstring role;
    // Optional GGUF layers on the d3d12 backend by default (0 = CPU). Set only
    // for models whose D2-r2 gate passed at this entry's n_ctx; the operator
    // knob gguf_gpu_layers.txt overrides it (resolve_gguf_gpu_layers, D3).
    int gpu_layers = 0;
    // Optional: q8_0 K/V cache with forced flash attention (#171). Halves the
    // KV bytes a GGUF session needs, at slower prefill (#582). Local/manifest
    // overrides only; the bundled catalogue does not set it.
    bool kv_q8 = false;
    // Working-set headroom in MB a transient job of this model (an image, a
    // transcription) adds over the process: the largest increase measured on a
    // Series S, rounded up. The fit-or-release rule (transient_job.h) reads it.
    // 0 = not measured, which always releases the resident chat model first.
    int headroom_mb = 0;
    // Optional per-model sampling defaults, the "model" layer of
    // resolve_sampling (xllama/model_sampling.h). Empty = the global defaults.
    SamplingOverrides sampling;
    // When true, the Store SKU may list this entry. Developer Mode ignores the
    // flag and shows the full catalogue. See filter_store_catalogue().
    bool store = false;
    // Optional measured Series S figures (see ModelMeasurement).
    ModelMeasurement measured;
    // The catalogue recommends this chat model: the first-launch choice marks
    // it and preselects it. A recommendation only; nothing downloads it
    // without the user (model_recommendation.h). At most one entry sets it.
    bool recommended = false;
    std::string suggested_for;
    // Set by whoever assembles the catalogue (LoadModelManifest), never read
    // from the JSON: a document cannot claim to be the signed catalogue.
    ModelOrigin origin = ModelOrigin::Catalogue;
    // Trained entries: the catalogue id of the model they were trained from,
    // empty when the base was an uploaded file (trained_model.h).
    std::wstring base;
};

// App-mode peak working-set budget (MiB) used to decide `store: true`.
// Source: Xbox App envelope 1024 MB (uwp-constraints.md §5 / platform.h)
// minus kSessionMemoryMarginMb 192 minus ~320 MiB UI/process headroom. The
// 320 MiB figure is the August Q4_K_M App peak of lfm25-350m
// (bench/results/store-app-vs-game-2026-08-21.csv). App-designation peak
// memory for the QAD Q4_0 builds is not measured. 512 leaves that headroom
// under the 1024 MB cap. lfm25-230m is a Game-envelope desk estimate, not an
// App measurement; keep it on the floor pending an App console smoke and drop
// it if that peak is above this budget. Models without an App measurement at
// or below this number stay off the Store allowlist (230m excepted as above).
inline constexpr int kStoreAppPeakBudgetMiB = 512;

// True when a recorded App peak (MiB) fits the Store App budget. 0 is "not
// measured" and does not pass.
inline bool store_app_peak_within_budget(int peak_mib) {
    return peak_mib > 0 && peak_mib <= kStoreAppPeakBudgetMiB;
}

// True when the Store SKU may show |e|: explicit `store: true`, not an image
// model, not ORT/DirectML (ort-genai), and not a GPU-offload entry
// (gpu_layers > 0).
inline bool store_catalogue_entry_allowed(const ManifestEntry& e) {
    if (!e.store)
        return false;
    if (e.kind == L"diffusion")
        return false;
    if (e.kind == L"ort-genai")
        return false;
    if (e.gpu_layers > 0)
        return false;
    return true;
}

// Drop every entry the Store SKU must not list. Developer Mode does not call
// this; the signed catalogue stays whole.
inline void filter_store_catalogue(std::vector<ManifestEntry>& entries) {
    std::vector<ManifestEntry> kept;
    kept.reserve(entries.size());
    for (auto& e : entries) {
        if (store_catalogue_entry_allowed(e))
            kept.push_back(std::move(e));
    }
    entries = std::move(kept);
}

// Find an entry by model dir name; nullptr if absent.
inline const ManifestEntry* FindManifestEntry(const std::vector<ManifestEntry>& m,
                                              const std::wstring& name) {
    for (const auto& e : m)
        if (e.name == name)
            return &e;
    return nullptr;
}

// Parses a catalogue document {"models": [...]} (UTF-8). An entry that breaks
// the schema (a field of the wrong type, a negative or fractional count, an
// invalid sampling object) is skipped whole, and "<name>: <reason>" is appended
// to |skipped| when given; the other entries still load. An entry without a
// name and a file without a filename are dropped. Returns empty when the
// document is not an object with a "models" array. A document that cannot be
// parsed (a syntax error, or a number beyond the range of a double) has no
// readable entry: "catalogue: cannot be parsed: <reason>" is appended to |skipped|.
std::vector<ManifestEntry> parse_catalogue(std::string_view utf8,
                                           std::vector<std::string>* skipped = nullptr);

// The signed form of a catalogue file: {"schema_version", "key_id",
// "payload" (base64 catalogue), "signature" (base64), "catalogue_version"}.
// Fields absent or of another type read as 0 / empty, which verification
// refuses.
struct CatalogueEnvelope {
    double schema_version = 0;
    std::string key_id;
    std::string payload;
    std::string signature;
    std::string catalogue_version;
};

enum class CatalogueDocKind { Invalid, Plain, Signed };

struct CatalogueDocument {
    CatalogueDocKind kind = CatalogueDocKind::Invalid;
    CatalogueEnvelope envelope; // Signed only
};

// Classifies a catalogue file: Invalid when it is not a JSON object, Signed
// when it has a "payload" or "signature" member (the envelope is then read),
// Plain otherwise (parse it with parse_catalogue).
CatalogueDocument read_catalogue_document(std::string_view utf8);

// A trusted catalogue pins every downloadable file: each entry with a download
// source has a 64-character lowercase hex SHA-256 on every file.
bool trusted_entries_have_hashes(const std::vector<ManifestEntry>& entries);

} // namespace xllama
