// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/multipart.h"

#include <string>

using namespace xllama;

namespace {
// What curl -F model=whisper-small-dml-fp16 -F language=it -F file=@a.wav sends.
std::string form(const std::string& boundary, const std::string& wav) {
    return "--" + boundary + "\r\n" +
           "Content-Disposition: form-data; name=\"model\"\r\n\r\n"
           "whisper-small-dml-fp16\r\n"
           "--" +
           boundary + "\r\n" +
           "Content-Disposition: form-data; name=\"language\"\r\n\r\n"
           "it\r\n"
           "--" +
           boundary + "\r\n" +
           "Content-Disposition: form-data; name=\"file\"; filename=\"a;b.wav\"\r\n"
           "Content-Type: audio/wav\r\n\r\n" +
           wav + "\r\n--" + boundary + "--\r\n";
}
} // namespace

TEST_CASE("multipart: boundary from the Content-Type") {
    CHECK(multipart_boundary("multipart/form-data; boundary=X-abc") == std::string("X-abc"));
    CHECK(multipart_boundary("Multipart/Form-Data;boundary=\"q;uoted\"") == std::string("q;uoted"));
    std::string error;
    CHECK_FALSE(multipart_boundary("application/json", &error));
    CHECK(error.find("multipart/form-data") != std::string::npos);
    CHECK_FALSE(multipart_boundary("multipart/form-data"));
    CHECK_FALSE(multipart_boundary("multipart/form-data; boundary=\"\""));
    CHECK_FALSE(multipart_boundary("multipart/form-data; boundary=" + std::string(71, 'a')));
}

TEST_CASE("multipart: fields and a binary file, which may hold CR LF and dashes") {
    std::string wav = "RIFF\r\n--not-the-boundary\r\n";
    wav += '\0';
    wav += "\xff\x01";
    const std::string body = form("b0und4ry", wav);
    std::string error;
    const auto parts = parse_multipart(body, "b0und4ry", &error);
    REQUIRE_MESSAGE(parts, error);
    REQUIRE(parts->size() == 3);
    CHECK(find_part(*parts, "model")->data == "whisper-small-dml-fp16");
    CHECK(find_part(*parts, "language")->data == "it");
    const MultipartPart* file = find_part(*parts, "file");
    REQUIRE(file);
    CHECK(file->filename == "a;b.wav");
    CHECK(file->content_type == "audio/wav");
    CHECK(file->data == wav);
    CHECK(find_part(*parts, "prompt") == nullptr);
}

TEST_CASE("multipart: malformed bodies are refused, never guessed") {
    std::string error;
    CHECK_FALSE(parse_multipart("garbage", "b", &error));
    CHECK_FALSE(parse_multipart("--b\r\nContent-Disposition: form-data; name=\"x\"\r\n\r\nv", "b",
                                &error)); // never closed
    CHECK(error.find("not closed") != std::string::npos);
    CHECK_FALSE(parse_multipart("--b\r\nContent-Type: text/plain\r\n\r\nv\r\n--b--", "b", &error));
    CHECK(error.find("Content-Disposition") != std::string::npos);
    CHECK_FALSE(parse_multipart(
        "--b\r\nContent-Disposition: attachment; name=\"x\"\r\n\r\nv\r\n--b--", "b", &error));
    const std::string twice = "--b\r\nContent-Disposition: form-data; name=\"x\"\r\n\r\n1\r\n"
                              "--b\r\nContent-Disposition: form-data; name=\"x\"\r\n\r\n2\r\n--b--";
    CHECK_FALSE(parse_multipart(twice, "b", &error));
    CHECK(error.find("twice") != std::string::npos);
    std::string many;
    for (std::size_t i = 0; i <= kMultipartMaxParts; ++i)
        many += "--b\r\nContent-Disposition: form-data; name=\"f" + std::to_string(i) +
                "\"\r\n\r\nv\r\n";
    many += "--b--";
    CHECK_FALSE(parse_multipart(many, "b", &error));
    CHECK(error.find("too many") != std::string::npos);
}

TEST_CASE("multipart: an empty form is valid") {
    const auto parts = parse_multipart("--b--\r\n", "b");
    REQUIRE(parts);
    CHECK(parts->empty());
}
