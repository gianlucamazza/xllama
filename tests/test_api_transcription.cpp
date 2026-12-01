// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/api_transcription.h"

#include <string>
#include <vector>

using namespace xllama;

namespace {
std::vector<MultipartPart> fields(std::initializer_list<std::pair<const char*, const char*>> kv) {
    std::vector<MultipartPart> out;
    for (const auto& [k, v] : kv) {
        MultipartPart p;
        p.name = k;
        p.data = v;
        out.push_back(p);
    }
    return out;
}

TranscriptionRefusal refusal_of(const std::vector<MultipartPart>& form) {
    TranscriptionRefusal r;
    CHECK_FALSE(read_transcription_request(form, &r));
    return r;
}
} // namespace

TEST_CASE("transcription request: the contract's fields") {
    TranscriptionRefusal r;
    const auto req = read_transcription_request(fields({{"file", "RIFF"},
                                                        {"model", "whisper-small-dml-fp16"},
                                                        {"language", "it"},
                                                        {"prompt", "Xbox, LFM2.5"},
                                                        {"temperature", "0.7"}}),
                                                &r);
    REQUIRE(req);
    CHECK(req->model == "whisper-small-dml-fp16");
    CHECK(req->language == "it");
    CHECK(req->prompt == "Xbox, LFM2.5");
    CHECK(req->file == "RIFF");
    CHECK_FALSE(req->text_reply); // json by default
    CHECK(read_transcription_request(
              fields(
                  {{"file", "x"}, {"model", "m"}, {"language", "en"}, {"response_format", "text"}}),
              &r)
              ->text_reply);
}

TEST_CASE("transcription request: refusals carry the contract's code and param") {
    auto r = refusal_of(fields({{"model", "m"}, {"language", "en"}}));
    CHECK(r.code == "invalid_value");
    CHECK(r.param == "file");
    r = refusal_of(fields({{"file", "x"}, {"language", "en"}}));
    CHECK(r.param == "model");
    r = refusal_of(fields({{"file", "x"}, {"model", "m"}}));
    CHECK(r.param == "language");
    r = refusal_of(fields({{"file", "x"}, {"model", "m"}, {"language", "xx"}}));
    CHECK(r.param == "language");
    r = refusal_of(
        fields({{"file", "x"}, {"model", "m"}, {"language", "en"}, {"prompt", "<|translate|>"}}));
    CHECK(r.code == "invalid_value");
    CHECK(r.param == "prompt");
    r = refusal_of(fields({{"file", "x"}, {"model", "m"}, {"language", "en"}, {"stream", "true"}}));
    CHECK(r.param == "stream");
    for (const char* f : {"verbose_json", "srt", "vtt"}) {
        r = refusal_of(
            fields({{"file", "x"}, {"model", "m"}, {"language", "en"}, {"response_format", f}}));
        CHECK(r.code == "unsupported_response_format");
        CHECK(r.param == "response_format");
        CHECK(std::string(r.status) == "400 Bad Request");
    }
    r = refusal_of(
        fields({{"file", "x"}, {"model", "m"}, {"language", "en"}, {"response_format", "xml"}}));
    CHECK(r.code == "invalid_value");
}

TEST_CASE("transcription: audio and run refusals, and the reply bodies") {
    CHECK(std::string(unsupported_audio_format("not RIFF").status) == "415 Unsupported Media Type");
    CHECK(unsupported_audio_format("not RIFF").code == "unsupported_audio_format");
    CHECK(audio_too_long().code == "audio_too_long");
    CHECK(std::string(audio_too_long().status) == "400 Bad Request");
    CHECK(transcription_timeout(std::chrono::milliseconds(250)).code == "transcription_timeout");
    CHECK(std::string(transcription_timeout(std::chrono::milliseconds(250)).status) ==
          "503 Service Unavailable");
    CHECK(transcription_timeout(std::chrono::milliseconds(250)).message.find("250 ms") !=
          std::string::npos);

    const auto json = transcription_reply("Ciao, \"mondo\"", false);
    CHECK(json.content_type == "application/json");
    CHECK(json.body == "{\"text\":\"Ciao, \\\"mondo\\\"\"}");
    const auto text = transcription_reply("Ciao", true);
    CHECK(text.content_type == "text/plain; charset=utf-8");
    CHECK(text.body == "Ciao");
    CHECK(transcription_reply("", false).body == "{\"text\":\"\"}"); // silence
    CHECK(transcription_reply("", true).body.empty());
}
