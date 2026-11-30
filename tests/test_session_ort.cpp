// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// OrtSession (session_ort.cpp) on a real ONNX Runtime GenAI CPU model.
//
// Built only with XLLAMA_ENABLE_ORT (the unified build, as in the UWP package).
// The model-backed cases run when XLLAMA_TEST_ORT_MODEL names an ORT GenAI
// model directory (CI: the catalogue's smollm2-360m-cpu-int4, fetched and
// hash-checked by scripts/fetch-ort-genai.py --model).

#include "xllama/session.h"

#include <doctest/doctest.h>

#ifdef XLLAMA_USE_ORT

    #include <atomic>
    #include <cctype>
    #include <cstdlib>
    #include <memory>
    #include <string>

namespace {

const char* ort_model() {
    const char* dir = std::getenv("XLLAMA_TEST_ORT_MODEL");
    return dir && *dir ? dir : nullptr;
}

std::unique_ptr<xllama::Session> open_ort(const char* dir) {
    xllama::SessionParams sp;
    sp.model_path = dir;
    sp.n_ctx = 1024;
    std::string err;
    auto session = xllama::Session::create(sp, &err);
    INFO("Session::create: " << err);
    REQUIRE(session);
    return session;
}

xllama::GenerateParams greedy(const std::string& prompt, int n_predict) {
    xllama::GenerateParams gp;
    gp.prompt = prompt;
    gp.n_predict = n_predict;
    gp.temperature = 0.0f;
    gp.top_k = 1;
    gp.seed = 42;
    return gp;
}

const std::string kPrompt =
    "<|im_start|>user\nName three colours.<|im_end|>\n<|im_start|>assistant\n";

} // namespace

TEST_CASE("session_ort: an ORT GenAI directory routes to the ORT backend") {
    const char* dir = ort_model();
    if (!dir)
        return;
    xllama::SessionParams sp;
    sp.model_path = dir;
    CHECK(xllama::Session::backend_for(sp) == xllama::Backend::OrtGenAI);
}

TEST_CASE("session_ort: stateless greedy generation is repeatable") {
    const char* dir = ort_model();
    if (!dir)
        return;
    auto session = open_ort(dir);
    CHECK(session->context_length() > 0);

    std::string streamed;
    xllama::GenerateParams gp = greedy(kPrompt, 12);
    gp.on_token = [&streamed](std::string_view piece) { streamed += piece; };
    const xllama::InferenceResult first = session->generate(gp);
    INFO(first.error_msg);
    REQUIRE(first.success);
    CHECK(first.n_eval > 0);
    CHECK(first.n_eval <= 12);
    CHECK(first.n_prompt > 0);
    CHECK_FALSE(first.output_text.empty());
    CHECK(streamed == first.output_text);

    const xllama::InferenceResult second = session->generate(greedy(kPrompt, 12));
    REQUIRE(second.success);
    CHECK(second.output_text == first.output_text);
}

TEST_CASE("session_ort: count_tokens matches the prompt the generator saw") {
    const char* dir = ort_model();
    if (!dir)
        return;
    auto session = open_ort(dir);
    const int counted = session->count_tokens(kPrompt);
    CHECK(counted > 0);
    const xllama::InferenceResult r = session->generate(greedy(kPrompt, 2));
    REQUIRE(r.success);
    CHECK(r.n_prompt == counted);
}

TEST_CASE("session_ort: a continuation turn prefills only the delta") {
    const char* dir = ort_model();
    if (!dir)
        return;
    auto session = open_ort(dir);

    xllama::GenerateParams turn1 = greedy(kPrompt, 8);
    turn1.reuse_kv = true;
    turn1.reset_kv = true;
    const xllama::InferenceResult r1 = session->generate(turn1);
    INFO(r1.error_msg);
    REQUIRE(r1.success);

    const std::string delta = "<|im_end|>\n<|im_start|>user\nAnd one more?<|im_end|>\n"
                              "<|im_start|>assistant\n";
    xllama::GenerateParams turn2 = greedy(delta, 8);
    turn2.reuse_kv = true;
    turn2.reset_kv = false;
    const xllama::InferenceResult r2 = session->generate(turn2);
    INFO(r2.error_msg);
    REQUIRE(r2.success);
    CHECK(r2.n_eval > 0);
    CHECK(r2.n_prompt < r1.n_prompt + r1.n_eval + session->count_tokens(delta));
}

TEST_CASE("session_ort: a client stop sequence ends the reply") {
    const char* dir = ort_model();
    if (!dir)
        return;
    auto session = open_ort(dir);
    const xllama::InferenceResult free_run = session->generate(greedy(kPrompt, 16));
    REQUIRE(free_run.success);
    REQUIRE(free_run.output_text.size() >= 2);

    // A whole word from the middle of the free reply (with its leading space,
    // as the tokenizer emits it) as a stop: the greedy rerun is identical up to
    // it, so it must end there, with the stop cut off. The match is on the
    // output's suffix after each token (apply_stop_sequences).
    const std::string& text = free_run.output_text;
    const size_t mid = text.find(' ', text.size() / 2);
    REQUIRE(mid != std::string::npos);
    size_t word_end = mid + 1;
    while (word_end < text.size() && std::isalpha(static_cast<unsigned char>(text[word_end])))
        ++word_end;
    const std::string stop = text.substr(mid, word_end - mid);
    INFO("free reply: [" << text << "] stop: [" << stop << "]");
    xllama::GenerateParams gp = greedy(kPrompt, 16);
    gp.stop_sequences = {stop};
    const xllama::InferenceResult stopped = session->generate(gp);
    INFO("stopped reply: [" << stopped.output_text << "]");
    REQUIRE(stopped.success);
    CHECK(stopped.ended_with_stop);
    CHECK(stopped.n_eval < free_run.n_eval);
    CHECK(stopped.output_text == text.substr(0, mid));
}

TEST_CASE("session_ort: a raised abort flag stops generation") {
    const char* dir = ort_model();
    if (!dir)
        return;
    auto session = open_ort(dir);
    std::atomic<bool> abort{false};
    xllama::GenerateParams gp = greedy(kPrompt, 64);
    gp.abort_flag = &abort;
    gp.abort_reason = xllama::AbortReason::UserStop;
    // The flag's owner names a reason; it is reported only once the flag is set.
    xllama::GenerateParams unstopped = gp;
    unstopped.n_predict = 2;
    CHECK(session->generate(unstopped).abort_reason == xllama::AbortReason::None);
    gp.on_token = [&abort](std::string_view) { abort.store(true); };
    const xllama::InferenceResult r = session->generate(gp);
    CHECK(r.n_eval <= 2);
    CHECK(r.success);
    CHECK(r.abort_reason == xllama::AbortReason::UserStop);
}

#endif // XLLAMA_USE_ORT
