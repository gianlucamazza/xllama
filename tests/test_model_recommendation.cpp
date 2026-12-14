// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// model_recommendation.h: the recommended entry and the model-choice label.

#include "xllama/model_recommendation.h"

#include <doctest/doctest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using xllama::ManifestEntry;
using xllama::parse_catalogue;

namespace {

std::string shipped_manifest() {
    std::ifstream in(MANIFEST_JSON_PATH, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool label_has_toks(const std::wstring& s) {
    return s.find(L"tok/s") != std::wstring::npos;
}

// Digits, optional fraction, optional space, then tok/s (the Store label must
// not show a Developer Mode figure this way either).
bool label_has_digit_toks(const std::wstring& s) {
    const std::wstring unit = L"tok/s";
    for (size_t pos = s.find(unit); pos != std::wstring::npos; pos = s.find(unit, pos + 1)) {
        size_t i = pos;
        while (i > 0 && (s[i - 1] == L' ' || s[i - 1] == L'\t'))
            --i;
        if (i > 0 && s[i - 1] >= L'0' && s[i - 1] <= L'9')
            return true;
    }
    return false;
}

} // namespace

TEST_CASE("model_recommendation: measured and recommended parse, malformed values skip the entry") {
    const auto entries = parse_catalogue(R"({"models":[
        {"name":"a","measured":{"decode_tps":98.3,"prefill_tps":371.6,"peak_mib":311,
                                "source":"x.csv"},"recommended":true},
        {"name":"b"}
    ]})");
    REQUIRE(entries.size() == 2);
    CHECK(entries[0].measured.decode_tps == doctest::Approx(98.3));
    CHECK(entries[0].measured.prefill_tps == doctest::Approx(371.6));
    CHECK(entries[0].measured.peak_mib == 311);
    CHECK(entries[0].measured.source == L"x.csv");
    CHECK(entries[0].recommended);
    CHECK(entries[1].measured.decode_tps == 0);
    CHECK_FALSE(entries[1].recommended);

    std::vector<std::string> skipped;
    CHECK(parse_catalogue(R"({"models":[{"name":"c","recommended":"yes"},
                                        {"name":"d","measured":[]},
                                        {"name":"e","measured":{"decode_tps":0}},
                                        {"name":"f","measured":{"decode_tps":-1}}]})",
                          &skipped)
              .empty());
    REQUIRE(skipped.size() == 4);
    CHECK(skipped[0] == "c: recommended must be a boolean");
    CHECK(skipped[1] == "d: measured must be an object");
    CHECK(skipped[2] == "e: measured.decode_tps must be above 0");
    CHECK(skipped[3] == "f: decode_tps must be a number from 0");
}

TEST_CASE("model_recommendation: only a chat entry can be recommended") {
    const auto entries = parse_catalogue(R"({"models":[
        {"name":"img","kind":"diffusion","recommended":true},
        {"name":"emb","kind":"gguf","role":"embedding","recommended":true},
        {"name":"chat","kind":"gguf","recommended":true}
    ]})");
    const ManifestEntry* rec = xllama::recommended_chat_model(entries);
    REQUIRE(rec != nullptr);
    CHECK(rec->name == L"chat");
    CHECK(xllama::recommended_chat_model({}) == nullptr);
    CHECK(xllama::recommended_chat_model(parse_catalogue(R"({"models":[{"name":"x"}]})")) ==
          nullptr);
}

TEST_CASE("model_recommendation: size and label") {
    CHECK(xllama::format_download_size(0).empty());
    CHECK(xllama::format_download_size(219312832) == L"~219 MB");
    CHECK(xllama::format_download_size(2450000000ULL) == L"~2.45 GB");

    const auto entries = parse_catalogue(R"j({"models":[
        {"name":"m","display":"M (GGUF)","files":[{"filename":"a","approx_bytes":219312832}],
         "measured":{"decode_tps":98.3,"peak_mib":311}},
        {"name":"bare"}
    ]})j");
    REQUIRE(entries.size() == 2);
    CHECK(xllama::catalogue_entry_bytes(entries[0]) == 219312832);
#ifdef XLLAMA_STORE_SKU
    CHECK(xllama::format_model_choice_label(entries[0], true) ==
          L"M (GGUF) · ~219 MB · Recommended to start");
    CHECK(xllama::format_model_choice_label(entries[0], false) == L"M (GGUF) · ~219 MB");
#else
    CHECK(xllama::format_model_choice_label(entries[0], true) ==
          L"M (GGUF) · ~219 MB · 98.3 tok/s on Series S · Recommended to start");
    CHECK(xllama::format_model_choice_label(entries[0], false) ==
          L"M (GGUF) · ~219 MB · 98.3 tok/s on Series S");
#endif
    CHECK(xllama::format_model_choice_label(entries[1], false) == L"bare");
    ManifestEntry trained = entries[1];
    trained.origin = xllama::ModelOrigin::Trained;
    trained.base = L"lfm25-350m";
    CHECK(xllama::format_model_choice_label(trained, false) ==
          L"bare \u00b7 trained from lfm25-350m");
    trained.base.clear();
    CHECK(xllama::format_model_choice_label(trained, false) ==
          L"bare \u00b7 trained on this console");
    trained.base = L"qwen25-coder-0.5b";
    trained.lora = L"adapter.gguf";
    CHECK(xllama::format_model_choice_label(trained, false) ==
          L"bare \u00b7 LoRA adapter on qwen25-coder-0.5b");
#ifdef XLLAMA_STORE_SKU
    CHECK(xllama::format_model_choice_label(entries[0], false, 219312832) ==
          L"M (GGUF) · ~219 MB · downloaded");
#else
    CHECK(xllama::format_model_choice_label(entries[0], false, 219312832) ==
          L"M (GGUF) · ~219 MB · 98.3 tok/s on Series S · downloaded");
#endif
    CHECK(xllama::format_model_choice_label(entries[0], false).find(L"downloaded") ==
          std::wstring::npos);
    CHECK(xllama::format_model_choice_label(entries[1], false, 1000000) ==
          L"bare \u00b7 downloaded \u00b7 ~1 MB");
}

#ifdef XLLAMA_STORE_SKU
TEST_CASE("model_recommendation: Store SKU model-choice label has no tok/s") {
    const auto entries = parse_catalogue(R"j({"models":[
        {"name":"m","display":"M (GGUF)","files":[{"filename":"a","approx_bytes":219312832}],
         "measured":{"decode_tps":98.3,"peak_mib":311}}
    ]})j");
    REQUIRE(entries.size() == 1);
    const std::wstring recommended = xllama::format_model_choice_label(entries[0], true);
    const std::wstring plain = xllama::format_model_choice_label(entries[0], false);
    CHECK_FALSE(label_has_toks(recommended));
    CHECK_FALSE(label_has_toks(plain));
    CHECK_FALSE(label_has_digit_toks(recommended));
    CHECK_FALSE(label_has_digit_toks(plain));
    CHECK(recommended == L"M (GGUF) · ~219 MB · Recommended to start");
    CHECK(plain == L"M (GGUF) · ~219 MB");
}
#else
TEST_CASE("model_recommendation: Developer Mode model-choice label keeps measured tok/s") {
    const auto entries = parse_catalogue(R"j({"models":[
        {"name":"m","display":"M (GGUF)","files":[{"filename":"a","approx_bytes":219312832}],
         "measured":{"decode_tps":98.3,"peak_mib":311}}
    ]})j");
    REQUIRE(entries.size() == 1);
    const std::wstring recommended = xllama::format_model_choice_label(entries[0], true);
    const std::wstring plain = xllama::format_model_choice_label(entries[0], false);
    CHECK(label_has_toks(recommended));
    CHECK(label_has_toks(plain));
    CHECK(label_has_digit_toks(recommended));
    CHECK(label_has_digit_toks(plain));
    CHECK(recommended == L"M (GGUF) · ~219 MB · 98.3 tok/s on Series S · Recommended to start");
    CHECK(plain == L"M (GGUF) · ~219 MB · 98.3 tok/s on Series S");
}
#endif

TEST_CASE("model_recommendation: the shipped catalogue recommends one Store chat model") {
    std::vector<std::string> skipped;
    auto entries = parse_catalogue(shipped_manifest(), &skipped);
    REQUIRE(skipped.empty());
    int flagged = 0;
    for (const ManifestEntry& e : entries)
        flagged += e.recommended ? 1 : 0;
    CHECK(flagged == 1);
    const ManifestEntry* rec = xllama::recommended_chat_model(entries);
    REQUIRE(rec != nullptr);
    CHECK(rec->measured.decode_tps > 0);
    CHECK(rec->measured.peak_mib > 0);
    // The Store SKU filters the catalogue; the recommendation must survive it.
    const std::wstring id = rec->name; // filter_store_catalogue moves entries
    xllama::filter_store_catalogue(entries);
    const ManifestEntry* store_rec = xllama::recommended_chat_model(entries);
    REQUIRE(store_rec != nullptr);
    CHECK(store_rec->name == id);
    const std::wstring store_label = xllama::format_model_choice_label(*store_rec, true);
#ifdef XLLAMA_STORE_SKU
    CHECK_FALSE(label_has_toks(store_label));
    CHECK_FALSE(label_has_digit_toks(store_label));
#else
    CHECK(label_has_toks(store_label));
    CHECK(label_has_digit_toks(store_label));
#endif
}

TEST_CASE("model_recommendation: use suggestions are optional and do not select a model") {
    const auto entries = parse_catalogue(R"({"models":[
        {"name":"balanced","suggested_for":"balanced_chat"},
        {"name":"large","suggested_for":"larger_chat"},
        {"name":"coder","suggested_for":"coding"},
        {"name":"future","suggested_for":"unknown"},
        {"name":"bad","suggested_for":true}]})");
    REQUIRE(entries.size() == 5);
    CHECK(xllama::recommended_chat_model(entries) == nullptr);
    CHECK(xllama::format_model_choice_label(entries[0], false) == L"balanced · Balanced chat");
    CHECK(xllama::format_model_choice_label(entries[1], false) == L"large · Larger chat model");
    CHECK(xllama::format_model_choice_label(entries[2], false) == L"coder · Coding");
    CHECK(entries[3].suggested_for.empty());
    CHECK(entries[4].suggested_for.empty());
}
