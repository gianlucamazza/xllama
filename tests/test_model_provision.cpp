// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/model_provision.h"

#include <string>
#include <vector>

using namespace xllama;

using WS = std::vector<std::wstring>;

TEST_CASE("provision: gguf current quant present -> true") {
    WS present{L"gemma-4-E2B-it-Q3_K_S.gguf"};
    WS expected{L"gemma-4-E2B-it-Q3_K_S.gguf"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: stale quant present, current expected -> false (the bug)") {
    // The reported on-console case: dir holds the old IQ2_M, manifest wants Q3_K_S.
    WS present{L"gemma-4-E2B-it-UD-IQ2_M.gguf"};
    WS expected{L"gemma-4-E2B-it-Q3_K_S.gguf"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: old + new both present, expects new -> true (extra ignored)") {
    WS present{L"gemma-4-E2B-it-UD-IQ2_M.gguf", L"gemma-4-E2B-it-Q3_K_S.gguf"};
    WS expected{L"gemma-4-E2B-it-Q3_K_S.gguf"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: ort-genai full set present -> true") {
    WS present{L"genai_config.json", L"tokenizer.json", L"tokenizer_config.json", L"model.onnx"};
    WS expected{L"genai_config.json", L"tokenizer.json", L"tokenizer_config.json", L"model.onnx"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: ort-genai missing model.onnx -> false") {
    WS present{L"genai_config.json", L"tokenizer.json", L"tokenizer_config.json"};
    WS expected{L"genai_config.json", L"tokenizer.json", L"tokenizer_config.json", L"model.onnx"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: diffusion multi-subdir set present -> true") {
    WS present{L"text_encoder/model.onnx", L"unet/model.onnx", L"vae_decoder/model.onnx"};
    WS expected{L"text_encoder/model.onnx", L"unet/model.onnx", L"vae_decoder/model.onnx"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: native backslash present vs forward-slash expected -> true") {
    WS present{L"unet\\model.onnx", L"vae_decoder\\model.onnx"};
    WS expected{L"unet/model.onnx", L"vae_decoder/model.onnx"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: case-insensitive filename match -> true") {
    WS present{L"model.onnx"};
    WS expected{L"Model.ONNX"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: empty expected -> false (caller does loose fallback)") {
    WS present{L"anything.gguf"};
    CHECK_FALSE(dir_satisfies_expected_files(present, WS{}));
}

TEST_CASE("provision: empty present, non-empty expected -> false") {
    WS expected{L"model.gguf"};
    CHECK_FALSE(dir_satisfies_expected_files(WS{}, expected));
}

TEST_CASE("provision: present is a strict superset of expected -> true") {
    WS present{L"model.gguf", L"README.md", L".complete", L"extra.bin"};
    WS expected{L"model.gguf"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: diffusion with one required subdir file missing -> false") {
    WS present{L"text_encoder/model.onnx", L"unet/model.onnx"};
    WS expected{L"text_encoder/model.onnx", L"unet/model.onnx", L"vae_decoder/model.onnx"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: normalize_model_path lowercases and unifies separators") {
    CHECK(normalize_model_path(L"UNet\\Model.ONNX") == L"unet/model.onnx");
}

TEST_CASE("model_dir_files_ready: base GGUF counts, bare adapter does not") {
    CHECK(model_dir_files_ready({"model.gguf"}));
    CHECK(model_dir_files_ready({"Model.GGUF", "adapter.gguf"}));
    CHECK_FALSE(model_dir_files_ready({"adapter.gguf"}));
    CHECK_FALSE(model_dir_files_ready({"ADAPTER.GGUF"}));
}

TEST_CASE("model_dir_files_ready: a directory is servable exactly when it loads (#722)") {
    CHECK(model_dir_files_ready({"m-00002-of-00002.gguf", "M-00001-OF-00002.GGUF"}));
    CHECK_FALSE(model_dir_files_ready({"a-Q4_K_M.gguf", "b-Q4_K_M.gguf"}));
    CHECK_FALSE(model_dir_files_ready({"m-00001-of-00003.gguf", "m-00003-of-00003.gguf"}));
    CHECK_FALSE(
        model_dir_files_ready({"whole.gguf", "s-00001-of-00002.gguf", "s-00002-of-00002.gguf"}));
    // An ORT layout next to stray GGUF files is still the ORT model.
    CHECK(model_dir_files_ready({"genai_config.json", "a.gguf", "b.gguf"}));
}

TEST_CASE("model_dir_files_ready: ORT layouts count") {
    CHECK(model_dir_files_ready({"genai_config.json", "model.onnx.data"}));
    CHECK(model_dir_files_ready({"model.onnx"}));
    CHECK(model_dir_files_ready({"GenAI_Config.JSON"}));
}

TEST_CASE("model_dir_files_ready: junk-only directories are not servable") {
    CHECK_FALSE(model_dir_files_ready({}));
    CHECK_FALSE(model_dir_files_ready({"README.md", ".complete", "manifest.json"}));
    CHECK_FALSE(model_dir_files_ready({"notgguf", "gguf", ".gguf-tmp"}));
}

TEST_CASE("provision: licence pairing requires LICENSE next to the weights") {
    // LFM / models-v1 entries list LICENSE in files[]; a weights-only dir is stale.
    WS present{L"LFM2.5-350M-QAD-Q4_0.gguf"};
    WS expected{L"LFM2.5-350M-QAD-Q4_0.gguf", L"LICENSE"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
    present.push_back(L"LICENSE");
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: SD-Turbo licence pairing requires LICENSE and NOTICE") {
    WS present{L"unet/model.onnx", L"LICENSE"};
    WS expected{L"unet/model.onnx", L"LICENSE", L"NOTICE"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
    present.push_back(L"NOTICE");
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("USB inventory identifies the missing catalogue path before publication") {
    const std::vector<std::wstring> expected{L"genai_config.json", L"decoder/model.onnx"};
    CHECK(xllama::missing_usb_model_file({L"genai_config.json"}, expected) ==
          L"decoder/model.onnx");
    CHECK(xllama::missing_usb_model_file({L"GENAI_CONFIG.JSON", L"decoder\\model.onnx"}, expected)
              .empty());
}

TEST_CASE("uncatalogued ORT USB imports require a graph beside the config") {
    CHECK(xllama::missing_usb_model_file({L"decoder.ONNX"}, {}) == L"genai_config.json");
    CHECK_FALSE(xllama::missing_usb_model_file({L"genai_config.json"}, {}).empty());
    CHECK(xllama::missing_usb_model_file({L"genai_config.json", L"decoder.ONNX"}, {}).empty());
}
