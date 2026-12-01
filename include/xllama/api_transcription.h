// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// POST /v1/audio/transcriptions: the form fields and the reply, decided here
// so the host suite tests them (docs/api-endpoint.md, ADR 0016). The route in
// uwp/api-server.cpp adds what only the console knows: the catalogue role of
// the model, whether it is downloaded, the audio and the Transcriber.
#pragma once

#include "xllama/multipart.h"

#include <chrono>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

struct TranscriptionRequest {
    std::string model;
    std::string language;
    std::string prompt;      // vocabulary hint; may be empty
    std::string_view file;   // the uploaded bytes (points into the request body)
    bool text_reply = false; // response_format=text
};

// A refusal in the route's error envelope: status line, message, and the
// OpenAI `code` and `param` when the contract names them.
struct TranscriptionRefusal {
    const char* status = "400 Bad Request";
    std::string message;
    std::string code;
    std::string param;
};

// Reads the fields of a parsed form. nullopt with |refusal| set for a missing
// file, model or language; a language Whisper does not have; a prompt with a
// special token; stream=true; or a response_format other than json and text
// (verbose_json, srt and vtt are unsupported_response_format). temperature is
// accepted and ignored: decoding is greedy.
std::optional<TranscriptionRequest>
read_transcription_request(const std::vector<MultipartPart>& form, TranscriptionRefusal* refusal);

// The refusals the route makes from the audio and the run.
TranscriptionRefusal unsupported_audio_format(std::string_view why);          // 415
TranscriptionRefusal audio_too_long();                                        // 400
TranscriptionRefusal transcription_timeout(std::chrono::milliseconds budget); // 503, #1059

struct TranscriptionReply {
    std::string content_type; // application/json or text/plain; charset=utf-8
    std::string body;
};

// {"text":"..."} for json, the bare text for text. Silence is empty text.
TranscriptionReply transcription_reply(std::string_view text, bool text_reply);

} // namespace xllama
