// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/response_format.h"

#ifdef XLLAMA_USE_LLAMA
    #include "json-schema-to-grammar.h"
    #include "json.h"

    #include <exception>
#endif

namespace xllama {

ResponseFormatGrammar response_format_grammar(const std::string& schema_json) {
    ResponseFormatGrammar out;
#ifdef XLLAMA_USE_LLAMA
    try {
        // force_gbnf: a GBNF grammar for llama_sampler_init_grammar, whatever
        // the llama.cpp build options.
        out.gbnf = json_schema_to_grammar(common_json::parse(schema_json), /*force_gbnf=*/true);
    } catch (const std::exception& e) {
        out.error = e.what();
        out.gbnf.clear();
        return out;
    }
    if (out.gbnf.empty())
        out.error = "JSON schema conversion produced no grammar";
#else
    (void)schema_json;
    out.error = "this build has no grammar sampler";
#endif
    return out;
}

std::string structured_output_reasoning(const std::string& model_id, const ReasoningFields& fields,
                                        ReasoningDecision& decision) {
    const bool asked_on = fields.effort == ReasoningSwitch::On ||
                          fields.enable_thinking == ReasoningSwitch::On ||
                          decision.budget != kReasoningBudgetOff;
    if (asked_on)
        return "structured output needs reasoning off";
    if (!decision.thinking)
        return "";
    if (model_supports_reasoning_control(model_id)) {
        decision.thinking = false;
        return "";
    }
    return "model '" + model_id +
           "' always reasons first; structured output is not available for it";
}

std::string response_format_backend_error(const std::string& model_id) {
    return "model '" + model_id +
           "' has no grammar sampler (ONNX Runtime GenAI); response_format json_object and "
           "json_schema need a GGUF chat model";
}

} // namespace xllama
