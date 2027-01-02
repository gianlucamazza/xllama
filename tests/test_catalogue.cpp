// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// catalogue.h: the model catalogue entry type and its parser.

#include "xllama/catalogue.h"
#include "xllama/utf8_utils.h"

#include <doctest/doctest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

using xllama::ManifestEntry;
using xllama::parse_catalogue;

namespace {

std::string shipped_manifest() {
    std::ifstream in(MANIFEST_JSON_PATH, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

} // namespace

TEST_CASE("catalogue: the shipped manifest parses whole") {
    const std::string text = shipped_manifest();
    REQUIRE_FALSE(text.empty());
    std::vector<std::string> skipped;
    const std::vector<ManifestEntry> entries = parse_catalogue(text, &skipped);
    INFO("skipped: " << (skipped.empty() ? std::string() : skipped.front()));
    CHECK(skipped.empty());

    // The same document read independently: one entry per model, fields intact.
    const nlohmann::json doc = nlohmann::json::parse(text);
    const auto& models = doc.at("models");
    REQUIRE(entries.size() == models.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const ManifestEntry& e = entries[i];
        const auto& m = models[i];
        CAPTURE(m.at("name").get<std::string>());
        CHECK(xllama::wstring_to_utf8(e.name) == m.at("name").get<std::string>());
        CHECK(xllama::wstring_to_utf8(e.kind) == m.value("kind", std::string("ort-genai")));
        CHECK(e.n_ctx == m.value("n_ctx", 0));
        CHECK(e.n_predict == m.value("n_predict", 0));
        CHECK(e.gpu_layers == m.value("gpu_layers", 0));
        CHECK(e.kv_q8 == m.value("kv_q8", false));
        // No shipped entry turns the q8_0 KV cache on: one that does goes
        // through the model ladder first (docs/community-forks.md, 2027-01-02).
        CHECK_FALSE(e.kv_q8);
        CHECK(e.headroom_mb == m.value("headroom_mb", 0));
        CHECK(e.store == m.value("store", false));
        // A model that loads per use as a transient job carries its measured
        // headroom; a chat model never does (it is the resident session).
        const std::string role = m.value("role", std::string());
        if (e.kind == L"diffusion" || role == "transcription" || role == "rerank")
            CHECK(e.headroom_mb > 0);
        else
            CHECK(e.headroom_mb == 0);
        REQUIRE(e.files.size() == m.value("files", nlohmann::json::array()).size());
        for (size_t j = 0; j < e.files.size(); ++j) {
            const auto& f = m.at("files")[j];
            CHECK(xllama::wstring_to_utf8(e.files[j].filename) ==
                  f.at("filename").get<std::string>());
            CHECK(e.files[j].approx_bytes == f.value("approx_bytes", uint64_t{0}));
            CHECK(xllama::wstring_to_utf8(e.files[j].sha256) == f.value("sha256", std::string()));
        }
    }
    // Every downloadable file of the shipped catalogue is hash-pinned, as a
    // signed (trusted) catalogue requires.
    CHECK(xllama::trusted_entries_have_hashes(entries));
    CHECK(xllama::FindManifestEntry(entries, L"smollm2-360m-cpu-int4") != nullptr);
    CHECK(xllama::FindManifestEntry(entries, L"no-such-model") == nullptr);
}

TEST_CASE("catalogue: defaults for omitted fields") {
    const auto entries = parse_catalogue(R"({"models":[{"name":"m"}]})");
    REQUIRE(entries.size() == 1);
    CHECK(entries[0].display == L"m");
    CHECK(entries[0].kind == L"ort-genai");
    CHECK(entries[0].lora_scale == 1.0);
    CHECK(entries[0].n_ctx == 0);
    CHECK(entries[0].headroom_mb == 0);
    CHECK(entries[0].store == false);
    CHECK(entries[0].files.empty());
}

TEST_CASE("catalogue: a malformed entry is skipped, the others load") {
    std::vector<std::string> skipped;
    const auto entries = parse_catalogue(R"({"models":[
        {"name":"good","n_ctx":4096},
        {"name":"bad-type","n_ctx":"4096"},
        {"name":"bad-count","n_predict":-1},
        {"name":"bad-fraction","gpu_layers":1.5},
        {"name":"bad-file","files":[{"filename":"a","approx_bytes":"big"}]},
        {"name":"bad-files","files":{}},
        {"name":"bad-sampling","sampling":{"temperature":9}},
        {"name":"bad-scale","lora_scale":"x"},
        {"name":"bad-headroom","headroom_mb":-1},
        {"name":42},
        "not an object",
        {"display":"no name"},
        {"name":"also-good","files":[{"filename":""},{"filename":"model.gguf","approx_bytes":7}]}
    ]})",
                                         &skipped);
    REQUIRE(entries.size() == 2);
    CHECK(entries[0].name == L"good");
    CHECK(entries[0].n_ctx == 4096);
    CHECK(entries[1].name == L"also-good");
    REQUIRE(entries[1].files.size() == 1); // the empty filename is dropped
    CHECK(entries[1].files[0].approx_bytes == 7);

    REQUIRE(skipped.size() == 10);
    CHECK(skipped[0] == "bad-type: n_ctx must be a number");
    CHECK(skipped[1] == "bad-count: n_predict must be a whole number from 0");
    CHECK(skipped[2] == "bad-fraction: gpu_layers must be a whole number from 0");
    CHECK(skipped[3] == "bad-file: approx_bytes must be a number");
    CHECK(skipped[4] == "bad-files: files must be an array");
    CHECK(skipped[5].rfind("bad-sampling: ", 0) == 0);
    CHECK(skipped[6] == "bad-scale: lora_scale must be a number");
    CHECK(skipped[7] == "bad-headroom: headroom_mb must be a whole number from 0");
    CHECK(skipped[8] == "models[9]: name must be a string");
    CHECK(skipped[9] == "models[10]: not an object");
}

TEST_CASE("catalogue: a document without a models array is empty") {
    for (const char* text : {"", "not json", "[]", "{}", R"({"models":{}})", R"({"models":null})"})
        CHECK(parse_catalogue(text).empty());
}

TEST_CASE("catalogue: a document that cannot be parsed is reported, not silently empty") {
    // A number beyond the range of a double fails the whole document, like a
    // syntax error: the parse cannot keep it, so no entry can be read.
    for (const char* text :
         {"not json", R"({"models":[{"name":"good"},{"name":"bad","lora_scale":1e400}]})"}) {
        std::vector<std::string> skipped;
        CHECK(parse_catalogue(text, &skipped).empty());
        REQUIRE(skipped.size() == 1);
        CHECK(skipped[0].rfind("catalogue: cannot be parsed: ", 0) == 0);
    }
}

TEST_CASE("catalogue: sampling defaults are read") {
    const auto entries =
        parse_catalogue(R"({"models":[{"name":"m","sampling":{"temperature":0.3,"top_k":20}}]})");
    REQUIRE(entries.size() == 1);
    REQUIRE(entries[0].sampling.temperature);
    CHECK(*entries[0].sampling.temperature == doctest::Approx(0.3f));
    REQUIRE(entries[0].sampling.top_k);
    CHECK(*entries[0].sampling.top_k == 20);
}

TEST_CASE("catalogue: document kinds and the signed envelope") {
    using xllama::CatalogueDocKind;
    CHECK(xllama::read_catalogue_document("nope").kind == CatalogueDocKind::Invalid);
    CHECK(xllama::read_catalogue_document("[1]").kind == CatalogueDocKind::Invalid);
    CHECK(xllama::read_catalogue_document(R"({"models":[]})").kind == CatalogueDocKind::Plain);

    const auto signed_doc = xllama::read_catalogue_document(
        R"({"schema_version":2,"key_id":"release-v1","payload":"cGF5","signature":"c2ln",)"
        R"("catalogue_version":"2026.11"})");
    CHECK(signed_doc.kind == CatalogueDocKind::Signed);
    CHECK(signed_doc.envelope.schema_version == 2.0);
    CHECK(signed_doc.envelope.key_id == "release-v1");
    CHECK(signed_doc.envelope.payload == "cGF5");
    CHECK(signed_doc.envelope.signature == "c2ln");
    CHECK(signed_doc.envelope.catalogue_version == "2026.11");

    // A malformed envelope is still Signed (so it is verified, and refused),
    // never read as a plain catalogue.
    const auto broken = xllama::read_catalogue_document(R"({"signature":5,"models":[]})");
    CHECK(broken.kind == CatalogueDocKind::Signed);
    CHECK(broken.envelope.schema_version == 0.0);
    CHECK(broken.envelope.signature.empty());
}

TEST_CASE("catalogue: trusted catalogues pin every downloadable file") {
    auto entries = parse_catalogue(R"({"models":[
        {"name":"usb-only","files":[{"filename":"a"}]},
        {"name":"pinned","hf_base_url":"https://x","files":[{"filename":"a","sha256":
         "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}]}]})");
    REQUIRE(entries.size() == 2);
    CHECK(xllama::trusted_entries_have_hashes(entries));
    entries[1].files[0].sha256[0] = L'A'; // upper-case hex is not the pinned form
    CHECK_FALSE(xllama::trusted_entries_have_hashes(entries));
    entries[1].files[0].sha256 = L"abc";
    CHECK_FALSE(xllama::trusted_entries_have_hashes(entries));
}

TEST_CASE("catalogue: model_name and maker are optional text beside display") {
    const auto entries = parse_catalogue(R"j({"models":[
        {"name":"a","display":"A (GGUF · CPU)","model_name":"A","maker":"Maker Inc."},
        {"name":"b","display":"B (GGUF · CPU)"}]})j");
    REQUIRE(entries.size() == 2);
    CHECK(xllama::wstring_to_utf8(entries[0].model_name) == "A");
    CHECK(xllama::wstring_to_utf8(entries[0].maker) == "Maker Inc.");
    CHECK(xllama::wstring_to_utf8(entries[0].display) == "A (GGUF · CPU)");
    CHECK(entries[1].model_name.empty());
    CHECK(entries[1].maker.empty());
    // A wrong type is the entry's error, as for the other text fields.
    std::vector<std::string> skipped;
    CHECK(parse_catalogue(R"({"models":[{"name":"c","model_name":7}]})", &skipped).empty());
    CHECK(skipped.size() == 1);
}

TEST_CASE("catalogue: a shipped chat entry with a model name never repeats packaging in it") {
    // The point of the field (#961): a model told its name must not recite
    // "(GGUF · CPU · 3.57 GB, experimental)".
    std::vector<std::string> skipped;
    const auto entries = parse_catalogue(shipped_manifest(), &skipped);
    int named = 0;
    for (const ManifestEntry& e : entries) {
        const std::string name = xllama::wstring_to_utf8(e.model_name);
        const std::string maker = xllama::wstring_to_utf8(e.maker);
        CAPTURE(xllama::wstring_to_utf8(e.name));
        if (name.empty()) {
            CHECK(maker.empty());
            continue;
        }
        ++named;
        CHECK_FALSE(maker.empty());
        for (const char* packaging : {"(", "GGUF", "CPU", "GPU", " GB", "·"})
            CHECK(name.find(packaging) == std::string::npos);
        // The display name starts with the model name: one is the other plus packaging.
        CHECK(xllama::wstring_to_utf8(e.display).rfind(name, 0) == 0);
    }
    CHECK(named >= 15);
}

TEST_CASE("catalogue: store flag is a boolean and defaults to off") {
    const auto on = parse_catalogue(R"({"models":[{"name":"a","store":true}]})");
    REQUIRE(on.size() == 1);
    CHECK(on[0].store);
    const auto off = parse_catalogue(R"({"models":[{"name":"b","store":false}]})");
    REQUIRE(off.size() == 1);
    CHECK_FALSE(off[0].store);
    std::vector<std::string> skipped;
    CHECK(parse_catalogue(R"({"models":[{"name":"c","store":1}]})", &skipped).empty());
    REQUIRE(skipped.size() == 1);
    CHECK(skipped[0] == "c: store must be a boolean");
}

TEST_CASE("catalogue: kv_q8 is a boolean and defaults to off") {
    const auto entries = parse_catalogue(R"({"models":[
        {"name":"a","kind":"gguf","kv_q8":true},
        {"name":"b","kind":"gguf","kv_q8":false},
        {"name":"c","kind":"gguf"}
    ]})");
    REQUIRE(entries.size() == 3);
    CHECK(entries[0].kv_q8);
    CHECK_FALSE(entries[1].kv_q8);
    CHECK_FALSE(entries[2].kv_q8);
    std::vector<std::string> skipped;
    CHECK(parse_catalogue(R"({"models":[{"name":"d","kv_q8":1}]})", &skipped).empty());
    REQUIRE(skipped.size() == 1);
    CHECK(skipped[0] == "d: kv_q8 must be a boolean");
}

TEST_CASE("catalogue: Store SKU filter drops images and entries over the App budget") {
    auto entries = parse_catalogue(R"({"models":[
        {"name":"ok-cpu","kind":"gguf","store":true},
        {"name":"hidden","kind":"gguf"},
        {"name":"image","kind":"diffusion","store":true,"headroom_mb":3250},
        {"name":"gpu","kind":"gguf","gpu_layers":99,"store":true},
        {"name":"smollm2-360m-cpu-int4","kind":"ort-genai","store":true}
    ]})");
    REQUIRE(entries.size() == 5);
    xllama::filter_store_catalogue(entries);
    REQUIRE(entries.size() == 1);
    CHECK(entries[0].name == L"ok-cpu");
}

TEST_CASE("catalogue: Store App peak budget is 512 MiB") {
    CHECK(xllama::kStoreAppPeakBudgetMiB == 512);
    CHECK(xllama::store_app_peak_within_budget(320));
    CHECK(xllama::store_app_peak_within_budget(512));
    CHECK_FALSE(xllama::store_app_peak_within_budget(513));
    CHECK_FALSE(xllama::store_app_peak_within_budget(0));
    CHECK_FALSE(xllama::store_app_peak_within_budget(-1));
}

TEST_CASE("catalogue: shipped Store allowlist is App-budget CPU chat only") {
    std::vector<std::string> skipped;
    auto entries = parse_catalogue(shipped_manifest(), &skipped);
    REQUIRE(skipped.empty());
    const std::size_t all = entries.size();
    REQUIRE(all > 2);
    CHECK(xllama::kStoreAppPeakBudgetMiB == 512);
    // The recommended model (model_recommendation.h) is a Store entry, so the
    // first-launch choice recommends the same model on every SKU.
    const auto* def = xllama::FindManifestEntry(entries, L"lfm25-350m");
    REQUIRE(def != nullptr);
    CHECK(def->recommended);
    CHECK(def->store);
    CHECK(xllama::store_catalogue_entry_allowed(*def));
    CHECK(def->hf_base_url == L"https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/main");
    REQUIRE(!def->files.empty());
    CHECK(def->files[0].filename == L"LFM2.5-350M-QAD-Q4_0.gguf");
    CHECK(def->files[0].approx_bytes == 219312832);

    int store_n = 0;
    for (const ManifestEntry& e : entries) {
        if (!e.store)
            continue;
        ++store_n;
        CAPTURE(xllama::wstring_to_utf8(e.name));
        CHECK(e.kind != L"diffusion");
        CHECK(e.kind != L"ort-genai");
        CHECK(e.gpu_layers == 0);
        CHECK(xllama::store_catalogue_entry_allowed(e));
        const std::string id = xllama::wstring_to_utf8(e.name);
        CHECK((id == "lfm25-230m" || id == "lfm25-350m"));
    }
    CHECK(store_n == 2);

    xllama::filter_store_catalogue(entries);
    REQUIRE(entries.size() == 2);
    CHECK(xllama::FindManifestEntry(entries, L"lfm25-350m") != nullptr);
    CHECK(xllama::FindManifestEntry(entries, L"lfm25-230m") != nullptr);
    CHECK(xllama::FindManifestEntry(entries, L"sd-turbo-fp16") == nullptr);
    CHECK(xllama::FindManifestEntry(entries, L"smollm2-360m-cpu-int4") == nullptr);
    CHECK(xllama::FindManifestEntry(entries, L"gemma3-270m") == nullptr);
    CHECK(xllama::FindManifestEntry(entries, L"gemma4-e2b") == nullptr);
    CHECK(xllama::FindManifestEntry(entries, L"llama32-3b") == nullptr);
    CHECK(xllama::FindManifestEntry(entries, L"qwen25-coder-0.5b") == nullptr);
    CHECK(all > entries.size());
}

TEST_CASE("catalogue: models that need a missing in-app acceptance stay off Store") {
    auto entries = parse_catalogue(shipped_manifest());
    for (const wchar_t* id : {L"gemma3-270m", L"gemma4-e2b", L"llama32-3b"}) {
        const auto* e = xllama::FindManifestEntry(entries, id);
        REQUIRE(e != nullptr);
        CHECK_FALSE(e->store);
        CHECK_FALSE(xllama::store_catalogue_entry_allowed(*e));
    }
    for (const ManifestEntry& e : entries) {
        if (e.kind == L"diffusion") {
            CHECK_FALSE(e.store);
            CHECK_FALSE(xllama::store_catalogue_entry_allowed(e));
        }
    }
}

TEST_CASE("catalogue: Store SKU hides the Image entry point") {
    auto read = [](const char* path) {
        std::ifstream in(path, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    const std::string mainpage = read(MAINPAGE_CPP_PATH);
    const std::string image = read(MAINPAGE_IMAGE_CPP_PATH);
    REQUIRE_FALSE(mainpage.empty());
    REQUIRE_FALSE(image.empty());
    auto guarded = [](const std::string& text, const std::string& needle) {
        const auto pos = text.find(needle);
        REQUIRE(pos != std::string::npos);
        const auto guard = text.rfind("#ifndef XLLAMA_STORE_SKU", pos);
        REQUIRE(guard != std::string::npos);
        const auto end = text.find("#endif", guard);
        REQUIRE(end != std::string::npos);
        CHECK(end > pos);
    };
    guarded(mainpage, "m_imageButton = Button();");
    guarded(mainpage, "m_imageButton.Click(");
    CHECK(image.find("MainPageController::ShowImageDialog()") != std::string::npos);
    CHECK(image.find("#ifdef XLLAMA_STORE_SKU") != std::string::npos);
    CHECK(image.find("co_return;") != std::string::npos);
}
