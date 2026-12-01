// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <vector>

namespace xllama {

// ---------------------------------------------------------------------------
// Path resolution
//
// Linux: returns the input unchanged (assumed absolute).
// UWP: resolves relative to ApplicationData::Current().LocalFolder().
// ---------------------------------------------------------------------------

// Resolve a model filename: UWP -> LocalFolder\models\<filename>
std::string resolve_model_path(const std::string& filename);

// Resolve a generic filename: UWP -> LocalFolder\<filename>
std::string resolve_local_path(const std::string& filename);

// Returns true if the model identifier (bare catalogue name or path) refers to
// a GGUF model for the llama.cpp backend.
// - Fast path: input ends with ".gguf".
// - Otherwise resolves the path and checks for a .gguf file or a directory
//   containing at least one *.gguf. This makes bare-name catalogue entries
//   (e.g. "qwen35-0.8b") work correctly with Backend::Auto in unified builds.
bool model_uses_llama_backend(const std::string& model_id);

// llama_model_load_from_file needs a FILE path, but catalogue GGUF entries
// resolve to a directory (LocalState\models\<name>\<file>.gguf). If path is a
// directory, pick a base weights file:
//   1) model.gguf if present
//   2) otherwise the *.gguf files except |exclude_filename| and adapter-looking
//      names must be one model: a single whole file, or one complete split
//      set ("<prefix>-NNNNN-of-MMMMM.gguf", every shard 1..M), opened by shard
//      1 (llama.cpp loads a split set only from its first shard)
//   3) with no such file, an adapter-looking name, taken by name
// Empty string if none, and also when the files are more than one model or a
// split set with a shard missing (#722): picking one by name would load the
// wrong model, or let llama.cpp fail on another shard. |error| (optional)
// then says why. If path is not a directory, return it unchanged.
// |exclude_filename| is the basename only (e.g. "adapter.gguf") so a runtime
// LoRA next to the base is never loaded as the model.
std::string first_gguf_in_dir(const std::string& path, const std::string& exclude_filename = {},
                              std::string* error = nullptr);

// The rule first_gguf_in_dir applies, over a directory's file names (basenames
// of regular files): the name of the base GGUF to load, or empty with |error|
// set as above. The extension, the shard pattern and |exclude_filename|
// compare case-insensitively (Windows file names). The LAN API's discovery (model_dir_files_ready)
// uses it too, so a directory is listed as servable exactly when it loads.
std::string pick_gguf(const std::vector<std::string>& names,
                      const std::string& exclude_filename = {}, std::string* error = nullptr);

} // namespace xllama
