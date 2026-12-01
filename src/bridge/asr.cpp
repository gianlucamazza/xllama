// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/asr.h"

#include "xllama/local_knob.h"

#include <algorithm>
#include <limits>

#ifdef XLLAMA_USE_ORT
    #include "xllama/ort_raii.h"

    #include <chrono>
    #include <condition_variable>
    #include <mutex>
    #include <stdexcept>
    #include <thread>
#endif

namespace xllama::asr {

std::chrono::milliseconds transcribe_budget(std::string_view knob_text) {
    const std::optional<int> ms = parse_knob_int(normalize_knob_text(knob_text));
    if (!ms || *ms < 1 || *ms > kTranscribeBudget.count())
        return kTranscribeBudget;
    return std::chrono::milliseconds(*ms);
}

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

RequestError check_request(std::string_view language, std::string_view hint) {
    if (!is_whisper_language(language))
        return RequestError::InvalidLanguage;
    if (hint.find("<|") != std::string_view::npos)
        return RequestError::SpecialTokenInHint;
    return RequestError::None;
}

std::optional<std::string> whisper_prompt(std::string_view language, std::string_view hint) {
    if (check_request(language, hint) != RequestError::None)
        return std::nullopt;
    hint = trim(hint);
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

namespace {

// openai/whisper tokenizer.py: the musical notes always have their first token
// suppressed, whatever they encode to.
constexpr std::array<std::string_view, 7> kMusicalNotes = {"♩", "♪", "♫", "♬", "♭", "♮", "♯"};

} // namespace

const std::vector<std::string>& whisper_non_speech_symbols() {
    static const std::vector<std::string> symbols = [] {
        std::vector<std::string> s;
        for (const char* c :
             {"\"", "#", "(", ")", "*", "+", "/", ":", ";", "<",  "=",  ">",  "@", "[",
              "\\", "]", "^", "_", "`", "{", "|", "}", "~", "「", "」", "『", "』"})
            s.emplace_back(c);
        for (const char* c : {"<<", ">>", "<<<", ">>>", "--", "---", "-(", "-[", "('", "(\"",
                              "((", "))", "(((", ")))", "[[", "]]",  "{{", "}}", "♪♪", "♪♪♪"})
            s.emplace_back(c);
        for (std::string_view note : kMusicalNotes)
            s.emplace_back(note);
        return s;
    }();
    return symbols;
}

std::vector<std::int32_t> whisper_non_speech_tokens(const TokenEncoder& encode) {
    std::vector<std::int32_t> ids;
    for (const char* prefixed : {" -", " '"}) {
        const std::vector<std::int32_t> t = encode(prefixed);
        if (!t.empty())
            ids.push_back(t.front());
    }
    for (const std::string& symbol : whisper_non_speech_symbols()) {
        const bool note =
            std::find(kMusicalNotes.begin(), kMusicalNotes.end(), symbol) != kMusicalNotes.end();
        for (const std::string& text : {symbol, " " + symbol}) {
            const std::vector<std::int32_t> t = encode(text);
            if (!t.empty() && (t.size() == 1 || note))
                ids.push_back(t.front());
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

void suppress_logits(float* logits, std::size_t vocab, const std::vector<std::int32_t>& ids) {
    if (!logits)
        return;
    for (std::int32_t id : ids)
        if (id >= 0 && static_cast<std::size_t>(id) < vocab)
            logits[id] = -std::numeric_limits<float>::infinity();
}

#ifdef XLLAMA_USE_ORT

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The id of |token|, or nothing when this tokenizer does not have it.
std::optional<std::int32_t> token_id(const OgaTokenizer* tokenizer, const char* token) {
    std::int32_t id = -1;
    if (OgaResult* r = OgaTokenizerToTokenId(tokenizer, token, &id)) {
        OgaDestroyResult(r);
        return std::nullopt;
    }
    return id;
}

// Ends a generator's run once |budget| passes: terminate_session sets ONNX
// Runtime's RunOptions terminate flag, which the session checks between
// kernels, so the GenAI call in progress (or the next one) throws. Destroying
// the watchdog stops it before the generator it points at can go away, so it
// must be declared after that generator.
class RunWatchdog {
  public:
    RunWatchdog(OgaGenerator* gen, std::chrono::milliseconds budget)
        : thread_([this, gen, budget] {
              std::unique_lock<std::mutex> lk(mu_);
              if (cv_.wait_for(lk, budget, [this] { return finished_; }))
                  return;
              fired_ = true;
              if (OgaResult* r = OgaGenerator_SetRuntimeOption(gen, "terminate_session", "1"))
                  OgaDestroyResult(r);
          }) {}
    ~RunWatchdog() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            finished_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }
    RunWatchdog(const RunWatchdog&) = delete;
    RunWatchdog& operator=(const RunWatchdog&) = delete;

    bool fired() {
        std::lock_guard<std::mutex> lk(mu_);
        return fired_;
    }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool finished_ = false;
    bool fired_ = false;
    std::thread thread_; // last: it starts once the state above exists
};

} // namespace

struct Transcriber::Impl {
    OgaModelPtr model;
    OgaMultiModalProcessorPtr processor;
    OgaTokenizerPtr tokenizer;
    std::int32_t eot = -1;
    std::int32_t prompt_end = -1;
    std::int32_t start_of_prev = -1;
    std::int32_t start_of_transcript = -1;
    std::vector<std::int32_t> suppress;       // every step
    std::vector<std::int32_t> suppress_first; // the first generated step only

    // Plain text to token ids, without the special tokens encode adds.
    std::vector<std::int32_t> encode(const std::string& text) const {
        OgaSequences* raw = nullptr;
        oga_check(OgaCreateSequences(&raw), "OgaCreateSequences");
        OgaSequencesPtr seqs(raw);
        oga_check(OgaTokenizerEncode(tokenizer.get(), text.c_str(), seqs.get()),
                  "OgaTokenizerEncode");
        const std::int32_t* data = OgaSequencesGetSequenceData(seqs.get(), 0);
        std::vector<std::int32_t> ids;
        for (std::size_t i = 0; i < OgaSequencesGetSequenceCount(seqs.get(), 0); ++i)
            if (data[i] < eot)
                ids.push_back(data[i]);
        return ids;
    }

    std::string decode(const std::int32_t* ids, std::size_t count) const {
        const char* text = nullptr;
        oga_check(OgaTokenizerDecode(tokenizer.get(), ids, count, &text), "OgaTokenizerDecode");
        std::string out = text ? text : "";
        OgaDestroyString(text);
        return out;
    }

    // The hint as the decoder sees it (" " + words) cut to its last
    // kWhisperHintTokens tokens. A decoded tail can re-encode to more tokens
    // than it came from, so the cut shrinks until the re-encoded text fits.
    std::string hint_window(std::string_view hint) const {
        hint = trim(hint);
        const std::vector<std::int32_t> ids = encode(" " + std::string(hint));
        if (ids.size() <= kWhisperHintTokens)
            return std::string(hint);
        for (std::size_t keep = kWhisperHintTokens; keep > 0; --keep) {
            const std::string tail =
                std::string(trim(decode(ids.data() + ids.size() - keep, keep)));
            if (encode(" " + tail).size() <= kWhisperHintTokens)
                return tail;
        }
        return {};
    }
};

Transcriber::Transcriber(const std::string& model_dir) : impl_(std::make_unique<Impl>()) {
    OgaModel* raw_model = nullptr;
    oga_check(OgaCreateModel(model_dir.c_str(), &raw_model), "OgaCreateModel");
    impl_->model.reset(raw_model);
    OgaMultiModalProcessor* raw_proc = nullptr;
    oga_check(OgaCreateMultiModalProcessor(impl_->model.get(), &raw_proc),
              "OgaCreateMultiModalProcessor");
    impl_->processor.reset(raw_proc);
    OgaTokenizer* raw_tok = nullptr;
    oga_check(OgaCreateTokenizer(impl_->model.get(), &raw_tok), "OgaCreateTokenizer");
    impl_->tokenizer.reset(raw_tok);
    const OgaTokenizer* tokenizer = impl_->tokenizer.get();
    // The ids the forced prompt is made of: the decoded text starts after
    // prompt_end, and the hint sits between start_of_prev and
    // start_of_transcript.
    const auto required = [&](const char* token) {
        const std::optional<std::int32_t> id = token_id(tokenizer, token);
        if (!id)
            throw std::runtime_error(std::string("Whisper tokenizer has no ") + token);
        return *id;
    };
    impl_->eot = required("<|endoftext|>");
    impl_->prompt_end = required(std::string(kForcedPromptEnd).c_str());
    impl_->start_of_prev = required("<|startofprev|>");
    impl_->start_of_transcript = required("<|startoftranscript|>");

    // The reference decoder's suppressions (openai/whisper decoding.py).
    const Impl& impl = *impl_;
    const TokenEncoder encode = [&impl](const std::string& text) { return impl.encode(text); };
    impl_->suppress = whisper_non_speech_tokens(encode);
    for (const char* special :
         {"<|transcribe|>", "<|translate|>", "<|startoftranscript|>", "<|startofprev|>",
          "<|startoflm|>", "<|nospeech|>", "<|nocaptions|>"})
        if (const std::optional<std::int32_t> id = token_id(tokenizer, special))
            impl_->suppress.push_back(*id);
    // The prompt ends in <|notimestamps|>: no timestamp token may follow, so none
    // can reach the text.
    if (const std::optional<std::int32_t> first_ts = token_id(tokenizer, "<|0.00|>"))
        for (std::int32_t id = *first_ts; id < *first_ts + 1501; ++id)
            impl_->suppress.push_back(id);
    // suppress_blank: the first token is neither a blank nor end-of-text.
    impl_->suppress_first = encode(" ");
    impl_->suppress_first.push_back(impl_->eot);
}

Transcriber::~Transcriber() = default;

Transcript Transcriber::transcribe(const audio::AsrInput& input, std::string_view language,
                                   std::string_view hint, std::chrono::milliseconds budget) {
    Transcript out;
    out.error = check_request(language, hint);
    if (out.error != RequestError::None)
        return out;
    if (!input.energy().has_speech || input.mono16k().empty())
        return out;
    const std::optional<std::string> prompt = whisper_prompt(language, impl_->hint_window(hint));
    if (!prompt) // the window keeps the hint's own characters: never refused here
        throw std::logic_error("Whisper prompt refused after check_request passed");
    out.ran_model = true;
    auto t0 = std::chrono::steady_clock::now();
    // OgaLoadAudiosFromBuffers takes an encoded file: hand it 16 kHz mono PCM16.
    const std::string wav = audio::encode_wav_pcm16(input.mono16k(), audio::kAsrSampleRate);
    const void* data[] = {wav.data()};
    const size_t sizes[] = {wav.size()};
    OgaAudios* raw_audios = nullptr;
    oga_check(OgaLoadAudiosFromBuffers(data, sizes, 1, &raw_audios), "OgaLoadAudiosFromBuffers");
    OgaAudiosPtr audios(raw_audios);
    OgaNamedTensors* raw_inputs = nullptr;
    oga_check(OgaProcessorProcessAudios(impl_->processor.get(), prompt->c_str(), audios.get(),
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
    RunWatchdog watchdog(gen.get(), budget);
    try {
        oga_check(OgaGenerator_SetInputs(gen.get(), inputs.get()), "OgaGenerator_SetInputs");
        bool first_step = true;
        while (!OgaGenerator_IsDone(gen.get())) {
            // GetLogits computes this step's logits; SetLogits makes the next
            // GenerateNextToken sample from the suppressed copy.
            OgaTensor* raw_logits = nullptr;
            oga_check(OgaGenerator_GetLogits(gen.get(), &raw_logits), "OgaGenerator_GetLogits");
            OgaTensorPtr logits(raw_logits);
            OgaElementType type{};
            oga_check(OgaTensorGetType(logits.get(), &type), "OgaTensorGetType");
            if (type != OgaElementType_float32)
                throw std::runtime_error("Whisper logits are not float32");
            std::size_t rank = 0;
            oga_check(OgaTensorGetShapeRank(logits.get(), &rank), "OgaTensorGetShapeRank");
            std::vector<std::int64_t> shape(rank);
            oga_check(OgaTensorGetShape(logits.get(), shape.data(), rank), "OgaTensorGetShape");
            if (shape.empty() || shape.back() <= 0)
                throw std::runtime_error("Whisper logits have no vocabulary dimension");
            void* data = nullptr;
            oga_check(OgaTensorGetData(logits.get(), &data), "OgaTensorGetData");
            float* row = static_cast<float*>(data);
            const std::size_t vocab = static_cast<std::size_t>(shape.back());
            suppress_logits(row, vocab, impl_->suppress);
            if (first_step)
                suppress_logits(row, vocab, impl_->suppress_first);
            first_step = false;
            oga_check(OgaGenerator_SetLogits(gen.get(), logits.get()), "OgaGenerator_SetLogits");
            oga_check(OgaGenerator_GenerateNextToken(gen.get()), "OgaGenerator_GenerateNextToken");
        }
    } catch (const std::exception&) {
        if (!watchdog.fired())
            throw;
        // Ended by the budget: the caller gets a timeout, not a GenAI error.
        out.timed_out = true;
        out.timings.generate_ms = ms_since(t0);
        return out;
    }
    out.timings.generate_ms = ms_since(t0);

    const size_t count = OgaGenerator_GetSequenceCount(gen.get(), 0);
    const std::int32_t* seq = OgaGenerator_GetSequenceData(gen.get(), 0);
    const size_t first = first_generated_index(seq, count, impl_->prompt_end);
    // The hint tokens the decoder was actually given.
    const std::int32_t* prev = std::find(seq, seq + first, impl_->start_of_prev);
    if (prev != seq + first)
        out.hint_tokens = static_cast<std::size_t>(
            std::find(prev, seq + first, impl_->start_of_transcript) - prev - 1);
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
