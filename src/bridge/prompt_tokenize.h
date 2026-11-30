// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// How a one-shot run (run_inference: CLI, headless bench) turns its prompt
// into tokens. A persistent Session tokenises in session_llama.cpp and always
// parses specials, because every Session caller passes a rendered template.
#pragma once

#include "llama.h"
#include "xllama/inference_params.h"

#include <cstdint>
#include <vector>

namespace xllama {

// Returns nullptr and fills `tokens`, or an error text.
//
// Special-token parsing follows InferenceParams::chat_template: a prompt
// rendered by apply_chat_template (chat_prompt.h) carries markers that must
// map to the ids the model was trained on. A raw prompt keeps them as text, so
// user input cannot smuggle special tokens.
inline const char* tokenize_run_prompt(const llama_vocab* vocab, const InferenceParams& params,
                                       std::vector<llama_token>& tokens) {
    const bool parse_special = params.chat_template;
    const auto text_len = static_cast<int32_t>(params.prompt.size());
    // A size query with a null buffer returns the NEGATED required token count
    // (llama.h: "Returns a negative number on failure - the number of tokens
    // that would have been returned"). Negative here is the expected answer,
    // not an error.
    const int32_t needed =
        llama_tokenize(vocab, params.prompt.c_str(), text_len, nullptr, 0, true, parse_special);
    if (needed == INT32_MIN)
        return "tokenization overflow";
    tokens.resize(static_cast<size_t>(-needed));
    const int32_t n_tokens =
        llama_tokenize(vocab, params.prompt.c_str(), text_len, tokens.data(),
                       static_cast<int32_t>(tokens.size()), true, parse_special);
    if (n_tokens < 0) {
        tokens.clear();
        return "tokenization failed";
    }
    tokens.resize(static_cast<size_t>(n_tokens));
    return nullptr;
}

} // namespace xllama
