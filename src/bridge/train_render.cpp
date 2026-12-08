// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/train_render.h"

#include "xllama/tool_request.h"
#include "xllama/tool_template.h"

#include <fstream>
#include <ostream>
#include <string>

#ifdef XLLAMA_USE_LLAMA

    #include "xllama/llama_raii.h"

    #include "llama.h"
    #include "llama_gpu.h" // install_llama_log

    #include <algorithm>
    #include <cstdint>
    #include <nlohmann/json.hpp>
    #include <vector>

namespace xllama {
namespace {

// Session::generate's tokenization of a full templated prompt
// (session_llama.cpp): special tokens added and parsed.
bool tokenize(const llama_vocab* vocab, const std::string& text, std::vector<llama_token>& ids) {
    const auto len = static_cast<int32_t>(text.size());
    const int32_t needed = llama_tokenize(vocab, text.c_str(), len, nullptr, 0, true, true);
    if (needed == INT32_MIN)
        return false;
    ids.resize(static_cast<size_t>(-needed));
    const int32_t n = llama_tokenize(vocab, text.c_str(), len, ids.data(),
                                     static_cast<int32_t>(ids.size()), true, true);
    if (n < 0)
        return false;
    ids.resize(static_cast<size_t>(n));
    return true;
}

} // namespace

TrainRenderSummary render_train_samples(const std::string& model_path,
                                        const std::string& samples_path, bool enable_thinking,
                                        std::ostream& out) {
    TrainRenderSummary summary;
    std::ifstream in(samples_path, std::ios::binary);
    if (!in) {
        summary.error = "cannot read " + samples_path;
        return summary;
    }
    llama_backend_init();
    install_llama_log();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;
    const LlamaModelPtr model{llama_model_load_from_file(model_path.c_str(), mparams)};
    if (!model) {
        summary.error = "cannot read the model: " + model_path;
        return summary;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model.get());

    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.find_first_not_of(" \t") == std::string::npos)
            continue;
        const std::string where = samples_path + ":" + std::to_string(line_no) + ": ";
        const ToolSample sample = parse_tool_sample(line);
        if (!sample.error.empty()) {
            summary.error = where + sample.error;
            return summary;
        }
        const TrainSampleRender rendered = render_tool_train_sample(
            model.get(), enable_thinking, "", sample.messages, sample.tools);
        if (!rendered.ok) {
            summary.error = where + rendered.error;
            return summary;
        }
        std::vector<llama_token> prompt_ids;
        std::vector<llama_token> ids;
        if (!tokenize(vocab, rendered.prompt, prompt_ids) ||
            !tokenize(vocab, rendered.prompt + rendered.target, ids)) {
            summary.error = where + "tokenization failed";
            return summary;
        }
        if (ids.size() <= prompt_ids.size() ||
            !std::equal(prompt_ids.begin(), prompt_ids.end(), ids.begin())) {
            summary.error = where + "a token straddles the end of the prompt";
            return summary;
        }
        nlohmann::json row;
        row["line"] = line_no;
        row["prompt"] = rendered.prompt;
        row["target"] = rendered.target;
        row["tokens"] = ids;
        row["n_prompt"] = prompt_ids.size();
        out << row.dump() << '\n';
        ++summary.samples;
        summary.tokens += ids.size();
        summary.target_tokens += ids.size() - prompt_ids.size();
    }
    if (summary.samples == 0) {
        summary.error = samples_path + ": no samples";
        return summary;
    }
    summary.ok = true;
    return summary;
}

} // namespace xllama

#else

namespace xllama {

TrainRenderSummary render_train_samples(const std::string&, const std::string&, bool,
                                        std::ostream&) {
    TrainRenderSummary summary;
    summary.error = "rendering training samples needs the llama.cpp backend";
    return summary;
}

} // namespace xllama

#endif
