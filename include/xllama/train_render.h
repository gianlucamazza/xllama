// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Render tool-calling training samples into the tokens inference would see.
// A host trainer that formats a chat with its own Python template and
// tokenizer can drift from what the console sends: another Jinja engine,
// another tool-schema layout, another tokenization of special markers. This
// renders each sample through the GGUF's own template (render_tool_train_sample,
// the tool-proposal path) and tokenizes it as a Session tokenizes a prompt, so
// the trainer learns on the ids the model is served with.
#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>

namespace xllama {

struct TrainRenderSummary {
    bool ok = false;
    std::string error; // names the sample's line when one fails
    size_t samples = 0;
    size_t tokens = 0;        // every sample's tokens
    size_t target_tokens = 0; // the assistant turns' tokens (the trained ones)
};

// Reads `samples_path`, one parse_tool_sample object per line (blank lines
// skipped), loads only the vocabulary and chat template of `model_path`, and
// writes one JSON object per sample to `out`:
//
//   {"line": N, "prompt": "...", "target": "...", "tokens": [...], "n_prompt": K}
//
// `tokens` is prompt + target tokenized as Session::generate tokenizes a
// templated prompt (special tokens added and parsed); its first K ids are the
// prompt's own tokenization. A sample fails when the prompt's tokens are not a
// prefix of the sample's (a token straddling the boundary), so a loss mask on
// the first K ids is exact. The first failing sample stops the run.
TrainRenderSummary render_train_samples(const std::string& model_path,
                                        const std::string& samples_path, bool enable_thinking,
                                        std::ostream& out);

} // namespace xllama
