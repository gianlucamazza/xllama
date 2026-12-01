// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/api_transcription.h"

#include "xllama/asr.h"
#include "xllama/json_utils.h"

namespace xllama {

namespace {

std::optional<TranscriptionRequest> refuse(TranscriptionRefusal* out, std::string message,
                                           std::string code, std::string param) {
    if (out) {
        out->status = "400 Bad Request";
        out->message = std::move(message);
        out->code = std::move(code);
        out->param = std::move(param);
    }
    return std::nullopt;
}

std::string field(const std::vector<MultipartPart>& form, std::string_view name) {
    const MultipartPart* p = find_part(form, name);
    return p ? std::string(p->data) : std::string();
}

} // namespace

std::optional<TranscriptionRequest>
read_transcription_request(const std::vector<MultipartPart>& form, TranscriptionRefusal* refusal) {
    TranscriptionRequest r;
    const MultipartPart* file = find_part(form, "file");
    if (!file || file->data.empty())
        return refuse(refusal, "file is required: a WAV upload", "invalid_value", "file");
    r.file = file->data;
    r.model = field(form, "model");
    if (r.model.empty())
        return refuse(refusal, "model is required", "invalid_value", "model");
    r.language = field(form, "language");
    if (r.language.empty())
        return refuse(refusal, "language is required: there is no auto-detection", "invalid_value",
                      "language");
    r.prompt = field(form, "prompt");
    switch (asr::check_request(r.language, r.prompt)) {
    case asr::RequestError::None:
        break;
    case asr::RequestError::InvalidLanguage:
        return refuse(refusal, "language '" + r.language + "' is not a Whisper language code",
                      "invalid_value", "language");
    case asr::RequestError::SpecialTokenInHint:
        return refuse(refusal, "prompt must not contain special tokens (<|...|>)", "invalid_value",
                      "prompt");
    }
    const std::string stream = field(form, "stream");
    if (stream == "true" || stream == "1")
        return refuse(refusal, "stream is not supported on this route", "invalid_value", "stream");
    const std::string format = field(form, "response_format");
    if (format.empty() || format == "json") {
        r.text_reply = false;
    } else if (format == "text") {
        r.text_reply = true;
    } else if (format == "verbose_json" || format == "srt" || format == "vtt") {
        return refuse(refusal,
                      "response_format '" + format + "' is not supported; use json or text",
                      "unsupported_response_format", "response_format");
    } else {
        return refuse(refusal, "response_format must be json or text", "invalid_value",
                      "response_format");
    }
    return r;
}

TranscriptionRefusal unsupported_audio_format(std::string_view why) {
    TranscriptionRefusal r;
    r.status = "415 Unsupported Media Type";
    r.message = "unsupported audio: " + std::string(why);
    r.code = "unsupported_audio_format";
    r.param = "file";
    return r;
}

TranscriptionRefusal audio_too_long() {
    TranscriptionRefusal r;
    r.message = "audio longer than " + std::to_string(static_cast<int>(audio::kAsrMaxSeconds)) +
                " s (one Whisper window)";
    r.code = "audio_too_long";
    r.param = "file";
    return r;
}

TranscriptionRefusal transcription_timeout(std::chrono::milliseconds budget) {
    TranscriptionRefusal r;
    r.status = "503 Service Unavailable";
    r.message =
        "transcription ended after its " + std::to_string(budget.count()) + " ms budget; retry";
    r.code = "transcription_timeout";
    return r;
}

TranscriptionReply transcription_reply(std::string_view text, bool text_reply) {
    if (text_reply)
        return {"text/plain; charset=utf-8", std::string(text)};
    return {"application/json", "{\"text\":\"" + json_escape(std::string(text)) + "\"}"};
}

} // namespace xllama
