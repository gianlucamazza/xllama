// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

// What the model choice shows before a download: which catalogue entry the
// catalogue recommends, its download size, and (Developer Mode only) its
// measured Series S speed. The Store SKU omits the speed: those figures are
// Developer Mode measurements. No model ships in the package and none is a
// default: the app downloads a model only when the user picks one. The
// recommendation preselects an entry in that choice and nothing else.

#include "xllama/catalogue.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xllama {

// Sum of files[].approx_bytes; 0 when no file declares a size.
std::uint64_t catalogue_entry_bytes(const ManifestEntry& e);

// The chat entry the catalogue marks `recommended`, or nullptr when none of
// |entries| does (a filtered Store catalogue, a LocalState override that drops
// it). Image and non-chat entries never count.
const ManifestEntry* recommended_chat_model(const std::vector<ManifestEntry>& entries);

// "~219 MB" / "~2.45 GB" in decimal units, as the docs state sizes; empty
// when the size is unknown.
std::wstring format_download_size(std::uint64_t bytes);

// One line of the model choice: the catalogue display name, the download
// size, the measured decode speed when the catalogue has one (omitted when
// XLLAMA_STORE_SKU is defined: those figures are Developer Mode measurements;
// Store (App-mode) speeds are not measured), "downloaded" when |on_disk_bytes|
// is set (a copy is already in LocalState\models\), and "trained from <base>"
// (or "trained on this console") on a model trained here ("LoRA adapter on
// <base>" on a trained adapter), and "Recommended" on the recommended entry.
// Example (Developer Mode):
// "LFM2.5 350M (GGUF · CPU · QAD) · ~219 MB · 98.9 tok/s on Series S · downloaded · Recommended".
std::wstring format_model_choice_label(const ManifestEntry& e, bool recommended,
                                       std::optional<std::uint64_t> on_disk_bytes = std::nullopt);

} // namespace xllama
