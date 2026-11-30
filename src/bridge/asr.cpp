// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/asr.h"

#include <algorithm>

#ifdef XLLAMA_USE_ORT
    #include "xllama/ort_raii.h"

    #include <chrono>
    #include <stdexcept>
#endif

namespace xllama::asr {

namespace {

// The language tokens of the multilingual Whisper tokenizer, in its order
// (tokenizer.json of openai/whisper-base as exported by the GenAI builder).
constexpr std::array<std::string_view, 99> kWhisperLanguages = {
    "en", "zh", "de", "es",  "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv",
    "it", "id", "hi", "fi",  "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
    "th", "ur", "hr", "bg",  "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr",
    "az", "sl", "kn", "et",  "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si",  "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu",
    "am", "yi", "lo", "uz",  "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su"};

std::string_view trim(std::string_view s) {
    constexpr std::string_view kSpace = " \t\r\n";
    const std::size_t first = s.find_first_not_of(kSpace);
    if (first == std::string_view::npos)
        return {};
    return s.substr(first, s.find_last_not_of(kSpace) - first + 1);
}

} // namespace

const std::array<std::string_view, 99>& whisper_languages() {
    return kWhisperLanguages;
}

bool is_whisper_language(std::string_view code) {
    return std::find(kWhisperLanguages.begin(), kWhisperLanguages.end(), code) !=
           kWhisperLanguages.end();
}

std::optional<std::string> whisper_prompt(std::string_view language, std::string_view hint) {
    if (!is_whisper_language(language))
        return std::nullopt;
    hint = trim(hint);
    if (hint.find("<|") != std::string_view::npos)
        return std::nullopt;
    std::string prompt;
    if (!hint.empty()) {
        // Whisper's previous-text convention: a space before the words.
        prompt += "<|startofprev|> ";
        prompt += hint;
    }
    prompt += "<|startoftranscript|><|";
    prompt += language;
    prompt += "|><|transcribe|>";
    prompt += kForcedPromptEnd;
    return prompt;
}

std::size_t first_generated_index(const std::int32_t* sequence, std::size_t count,
                                  std::int32_t prompt_end) {
    if (!sequence)
        return 0;
    for (std::size_t i = count; i > 0; --i)
        if (sequence[i - 1] == prompt_end)
            return i;
    return 0;
}

#ifdef XLLAMA_USE_ORT

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

struct Transcriber::Impl {
    OgaModelPtr model;
    OgaMultiModalProcessorPtr processor;
    std::int32_t prompt_end = -1;
};

Transcriber::Transcriber(const std::string& model_dir) : impl_(std::make_unique<Impl>()) {
    OgaModel* raw_model = nullptr;
    oga_check(OgaCreateModel(model_dir.c_str(), &raw_model), "OgaCreateModel");
    impl_->model.reset(raw_model);
    OgaMultiModalProcessor* raw_proc = nullptr;
    oga_check(OgaCreateMultiModalProcessor(impl_->model.get(), &raw_proc),
              "OgaCreateMultiModalProcessor");
    impl_->processor.reset(raw_proc);
    // The id of the token that ends every forced prompt, so the decoded text
    // starts after the prompt (and after a hint, which is ordinary text).
    OgaTokenizer* raw_tok = nullptr;
    oga_check(OgaCreateTokenizer(impl_->model.get(), &raw_tok), "OgaCreateTokenizer");
    OgaTokenizerPtr tokenizer(raw_tok);
    const std::string end(kForcedPromptEnd);
    oga_check(OgaTokenizerToTokenId(tokenizer.get(), end.c_str(), &impl_->prompt_end),
              "OgaTokenizerToTokenId");
}

Transcriber::~Transcriber() = default;

Transcript Transcriber::transcribe(const audio::AsrInput& input, const std::string& prompt) {
    Transcript out;
    if (!input.energy.has_speech || input.mono16k.empty())
        return out;
    out.ran_model = true;
    auto t0 = std::chrono::steady_clock::now();
    // OgaLoadAudiosFromBuffers takes an encoded file: hand it 16 kHz mono PCM16.
    const std::string wav = audio::encode_wav_pcm16(input.mono16k, audio::kAsrSampleRate);
    const void* data[] = {wav.data()};
    const size_t sizes[] = {wav.size()};
    OgaAudios* raw_audios = nullptr;
    oga_check(OgaLoadAudiosFromBuffers(data, sizes, 1, &raw_audios), "OgaLoadAudiosFromBuffers");
    OgaAudiosPtr audios(raw_audios);
    OgaNamedTensors* raw_inputs = nullptr;
    oga_check(OgaProcessorProcessAudios(impl_->processor.get(), prompt.c_str(), audios.get(),
                                        &raw_inputs),
              "OgaProcessorProcessAudios");
    OgaNamedTensorsPtr inputs(raw_inputs);
    out.timings.process_ms = ms_since(t0);

    t0 = std::chrono::steady_clock::now();
    OgaGeneratorParams* raw_params = nullptr;
    oga_check(OgaCreateGeneratorParams(impl_->model.get(), &raw_params),
              "OgaCreateGeneratorParams");
    OgaGeneratorParamsPtr params(raw_params);
    oga_check(OgaGeneratorParamsSetSearchNumber(params.get(), "max_length", kWhisperMaxLength),
              "max_length");
    oga_check(OgaGeneratorParamsSetSearchBool(params.get(), "do_sample", false), "do_sample");
    OgaGenerator* raw_gen = nullptr;
    oga_check(OgaCreateGenerator(impl_->model.get(), params.get(), &raw_gen), "OgaCreateGenerator");
    OgaGeneratorPtr gen(raw_gen);
    oga_check(OgaGenerator_SetInputs(gen.get(), inputs.get()), "OgaGenerator_SetInputs");
    while (!OgaGenerator_IsDone(gen.get()))
        oga_check(OgaGenerator_GenerateNextToken(gen.get()), "OgaGenerator_GenerateNextToken");
    out.timings.generate_ms = ms_since(t0);

    const size_t count = OgaGenerator_GetSequenceCount(gen.get(), 0);
    const std::int32_t* seq = OgaGenerator_GetSequenceData(gen.get(), 0);
    const size_t first = first_generated_index(seq, count, impl_->prompt_end);
    out.timings.tokens = count - first;
    const char* text = nullptr;
    oga_check(OgaProcessorDecode(impl_->processor.get(), seq + first, count - first, &text),
              "OgaProcessorDecode");
    // Whisper's tokens carry a leading space (" Mr. Quilter"); the text a
    // caller gets has no outer whitespace, as OpenAI's route returns it.
    out.text = std::string(trim(text ? std::string_view(text) : std::string_view()));
    OgaDestroyString(text);
    return out;
}

#endif // XLLAMA_USE_ORT

} // namespace xllama::asr
