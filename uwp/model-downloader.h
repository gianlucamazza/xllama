// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#ifdef XLLAMA_UWP

    #include "pch.h"

    #include <functional>
    #include <string>
    #include <vector>

    #include "xllama/catalog_trust.h"
    #include "xllama/catalogue.h" // ModelFile, ManifestEntry, FindManifestEntry
    #include "xllama/model_sampling.h"
    #include "xllama/model_write.h"
    #include "xllama/session.h"

namespace xllama {

// Async download of a catalogue model to ApplicationData LocalFolder. When a
// dispatcher is supplied, callbacks run on the UI thread; with nullptr, they
// run on a background thread for callers such as the LAN API.
class ModelDownloader {
  public:
    // Returns true if all files have been downloaded (marker file present).
    static bool IsComplete(std::wstring const& local_dir);

    // First catalogue file under |local_dir| that is missing, has the wrong size,
    // or whose pinned SHA-256 mismatches or cannot be read; empty when all pass.
    // Blocking (hashes the files): call off the UI thread.
    static std::wstring FirstUnverifiedFile(std::wstring const& local_dir,
                                            std::vector<ModelFile> const& files);

    // The ONE process-wide gate, also used by the GUI USB importer.
    static ModelWriteGate& WriterGate();
    static constexpr const wchar_t* kBusyError = L"another model write is in progress";

    // Download files in |files| from |hf_repo_url|/<filename> to
    // |local_dir|/<filename>. Each pin is classified (`PinCheck`): Ok skips,
    // Refetch HTTP-gets, Unverified keeps the bytes and refuses `.complete`.
    // `writer.complete` publishes |publish_files| when non-empty, otherwise
    // every |files| name, so a sidecar-only write cannot prune weights.
    // The writer creates |local_dir| after admission.
    // on_progress(bytes_done, bytes_total): called periodically; bytes_total
    //   is the sum of approx_bytes across files (may be 0 if unknown).
    // on_done(success, error_message): called exactly once when finished.
    static winrt::Windows::Foundation::IAsyncAction
    DownloadAsync(std::wstring hf_repo_url, std::wstring local_dir, std::vector<ModelFile> files,
                  winrt::Windows::UI::Core::CoreDispatcher dispatcher,
                  std::function<void(uint64_t, uint64_t)> on_progress,
                  std::function<void(bool, std::wstring)> on_done,
                  std::vector<std::wstring> publish_files = {});

    // Restore the last atomically backed-up generation. The callback is invoked
    // on |dispatcher|. Store callers must expose this only as an explicit
    // recovery action, never as a silent background update.
    static winrt::Windows::Foundation::IAsyncAction
    RollbackAsync(std::wstring local_dir, std::vector<ModelFile> files,
                  winrt::Windows::UI::Core::CoreDispatcher dispatcher,
                  std::function<void(bool, std::wstring)> on_done);
};

// Load the model catalogue: InstalledPath\models\manifest.json (bundled) is
// the base; LocalState\manifest.json (uploadable via Device Portal, no
// reinstall) is merged PER ENTRY on top — same-name entries replace the
// bundled ones, new names are appended, unmentioned bundled entries stay.
// Falls back to a built-in single-entry catalogue (the historical hardcoded
// SmolLM2-360M) if neither parses, so the app never starts with an empty list.
// When include_local_override is false, returns only the catalogue bundled in
// the installed package. Network-facing model pulls use this to avoid treating
// a Device Portal override as a publisher-approved download source.
std::vector<ManifestEntry> LoadModelManifest(ManifestTrust* trust = nullptr,
                                             bool include_local_override = true);

// ADR 0007: the session parameters for a catalogue model id — the one way GUI
// chat, LAN chat, embeddings and pull build a session (session_spec.h). Reads
// the merged catalogue, the model directory, the GPU-layers knob and the
// optional GGUF thread-count knob.
SessionParams CatalogueSessionParams(const std::string& model);

// The catalogue headroom_mb of |model| for the fit-or-release rule
// (transient_job.h); 0 (unmeasured, always release) when the merged catalogue
// has no such entry.
std::size_t CatalogueHeadroomMb(const std::string& model);

// True when the model dir is usable without a download: .complete marker, a
// WDP/USB upload (genai_config.json or *.gguf present), bundled in the MSIX,
// or on removable storage at xllama\models\<name>. This LOOSE form accepts any
// gguf/ORT layout and cannot tell a stale quant from the current one.
bool IsModelProvisioned(std::wstring const& model_name);

// Expected-aware form: a dir counts as provisioned only if it holds the manifest's
// CURRENT expected files (`expected_files` = entry.files[].filename). An empty
// list falls back to the loose behavior above. Use this so a stale-quant dir (an
// older .gguf than the manifest now names) is re-downloaded instead of loaded.
bool IsModelProvisioned(std::wstring const& model_name,
                        std::vector<std::wstring> const& expected_files);

} // namespace xllama

#endif // XLLAMA_UWP
