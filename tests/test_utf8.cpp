// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/utf8_utils.h"

#include <string>

TEST_CASE("UTF-8 roundtrip: ASCII") {
    std::string original = "Hello, World!";
    auto w = xllama::utf8_to_wstring(original);
    CHECK(w == L"Hello, World!");
    CHECK(xllama::wstring_to_utf8(w) == original);
}

TEST_CASE("UTF-8 roundtrip: empty") {
    CHECK(xllama::utf8_to_wstring(std::string()).empty());
    CHECK(xllama::wstring_to_utf8(std::wstring()).empty());
}

TEST_CASE("UTF-8 roundtrip: multi-byte") {
    std::string original = "\xC3\xA9\xC3\xA0\xC3\xBC"; // éàü
    auto w = xllama::utf8_to_wstring(original);
    CHECK(w == L"éàü");
    CHECK(xllama::wstring_to_utf8(w) == original);
}

TEST_CASE("UTF-8 roundtrip: outside the BMP") {
    std::string original = "a\xF0\x9F\x98\x80z"; // a😀z
    auto w = xllama::utf8_to_wstring(original);
    CHECK(xllama::wstring_to_utf8(w) == original);
}

TEST_CASE("UTF-8: invalid input becomes U+FFFD") {
    const std::string replacement = "\xEF\xBF\xBD";
    // A lone continuation byte.
    CHECK(xllama::wstring_to_utf8(xllama::utf8_to_wstring("a\x80z")) == "a" + replacement + "z");
    // A truncated sequence and an overlong '/' never pass through as raw bytes
    // or as the character they disguise.
    const std::string truncated = xllama::wstring_to_utf8(xllama::utf8_to_wstring("x\xE2\x82"));
    CHECK(truncated.rfind("x" + replacement, 0) == 0);
    CHECK(truncated.find('\x82') == std::string::npos);
    CHECK(xllama::wstring_to_utf8(xllama::utf8_to_wstring("\xC0\xAF")).find('/') ==
          std::string::npos);
}
