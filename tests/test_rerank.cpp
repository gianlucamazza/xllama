// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/rerank.h"
#include "xllama/session.h"

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using xllama::build_rerank_pair;
using xllama::RerankPairSpecials;

namespace {

// XLM-RoBERTa as the pin's converter writes it: <s>=0, </s>=2 as EOS and SEP,
// all three add_* flags set.
RerankPairSpecials xlmr() {
    RerankPairSpecials s;
    s.bos = 0;
    s.eos = 2;
    s.sep = 2;
    s.add_bos = s.add_eos = s.add_sep = true;
    return s;
}

} // namespace

TEST_CASE("rerank pair: <s> query </s></s> doc </s>, as llama-server lays it out") {
    const auto pair = build_rerank_pair({10, 11}, {20, 21, 22}, xlmr(), 512, true);
    REQUIRE(pair);
    CHECK(*pair == std::vector<std::int32_t>{0, 10, 11, 2, 2, 20, 21, 22, 2});
}

TEST_CASE("rerank pair: a GGUF without add_sep gets one separator") {
    // The 2024 gpustack bge-reranker-v2-m3 GGUF: no add_sep_token, so the pair
    // is one </s> short of the reference tokenizer (#558 host evidence).
    RerankPairSpecials s = xlmr();
    s.add_sep = false;
    const auto pair = build_rerank_pair({10}, {20}, s, 512, true);
    REQUIRE(pair);
    CHECK(*pair == std::vector<std::int32_t>{0, 10, 2, 20, 2});
}

TEST_CASE("rerank pair: SEP stands in for a missing EOS") {
    RerankPairSpecials s;
    s.bos = 101;
    s.sep = 102;
    s.add_bos = s.add_eos = true;
    const auto pair = build_rerank_pair({7}, {8}, s, 512, true);
    REQUIRE(pair);
    CHECK(*pair == std::vector<std::int32_t>{101, 7, 102, 8, 102});
}

TEST_CASE("rerank pair: an over-long document loses its tail, the closing special stays") {
    bool truncated = false;
    const auto pair =
        build_rerank_pair({10, 11}, {20, 21, 22, 23, 24}, xlmr(), 8, true, &truncated);
    REQUIRE(pair);
    CHECK(truncated);
    CHECK(pair->size() == 8);
    CHECK(*pair == std::vector<std::int32_t>{0, 10, 11, 2, 2, 20, 21, 2});

    bool exact = true;
    CHECK(build_rerank_pair({10, 11}, {20, 21, 22}, xlmr(), 9, true, &exact));
    CHECK_FALSE(exact);
}

TEST_CASE("rerank pair: refusals") {
    std::string err;
    CHECK_FALSE(build_rerank_pair({10, 11}, {20, 21, 22, 23}, xlmr(), 8, false, nullptr, &err));
    CHECK(err.find("truncate is false") != std::string::npos);
    // The query and the four specials leave no room for one document token.
    CHECK_FALSE(build_rerank_pair({10, 11, 12, 13}, {20}, xlmr(), 8, true, nullptr, &err));
    CHECK(err.find("query needs 9 tokens") != std::string::npos);
    CHECK_FALSE(build_rerank_pair({}, {20}, xlmr(), 8, true, nullptr, &err));
    CHECK_FALSE(build_rerank_pair({10}, {}, xlmr(), 8, true, nullptr, &err));
}

TEST_CASE("rerank order: descending score, ties keep request order, top_n cuts") {
    const std::vector<float> scores{0.5f, 2.0f, -1.0f, 2.0f};
    CHECK(xllama::rerank_order(scores) == std::vector<std::size_t>{1, 3, 0, 2});
    CHECK(xllama::rerank_order(scores, 2) == std::vector<std::size_t>{1, 3});
    CHECK(xllama::rerank_order(scores, 10).size() == 4);
    CHECK(xllama::rerank_order({}).empty());
}

TEST_CASE("rerank: a session not opened as a reranker refuses") {
    struct Plain : xllama::Session {
        xllama::InferenceResult generate(const xllama::GenerateParams&) override {
            return {};
        }
        int count_tokens(const std::string&) override {
            return 0;
        }
    } plain;
    const xllama::RerankResult r = plain.rerank({"q", {"d"}, true});
    CHECK_FALSE(r.success);
    CHECK(r.error_msg.find("not supported") != std::string::npos);
}

#ifdef XLLAMA_USE_LLAMA
// Host parity (#558): the pin-converted bge-reranker-v2-m3 Q8_0
// (models-v1 rerank-bge-v2-m3, sha256 6f92f018…) against float32 transformers
// logits on the 48-pair fixture of
// docs/research/evidence/2026-12-02-reranker-host-558. Opt-in: point
// XLLAMA_TEST_RERANK_MODEL at the GGUF. CI does not fetch a 636 MB model, so
// a run without it skips with a message.
TEST_CASE("rerank: bge-reranker-v2-m3 matches the reference on the 48-pair fixture") {
    const char* model = std::getenv("XLLAMA_TEST_RERANK_MODEL");
    if (!model || !*model) {
        MESSAGE("XLLAMA_TEST_RERANK_MODEL not set: skipped");
        return;
    }
    std::ifstream f(std::string(XLLAMA_TEST_FIXTURE_DIR) + "/rerank/bge-reranker-v2-m3-558.json");
    REQUIRE(f);
    const nlohmann::json fixture = nlohmann::json::parse(f);

    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 2048;
    sp.n_threads = 4;
    sp.rerank = true;
    std::string err;
    auto session = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(session, err);

    double max_error = 0;
    int top1 = 0;
    for (const auto& q : fixture["queries"]) {
        xllama::RerankParams p;
        p.query = q["query"].get<std::string>();
        p.documents = q["documents"].get<std::vector<std::string>>();
        const std::vector<float> want = q["reference_logits"].get<std::vector<float>>();
        const xllama::RerankResult r = session->rerank(p);
        REQUIRE_MESSAGE(r.success, r.error_msg);
        REQUIRE(r.scores.size() == want.size());
        // The pair layout is the reference tokenizer's: same token count.
        int want_tokens = 0;
        for (const auto& n : q["reference_tokens"])
            want_tokens += n.get<int>();
        CHECK(r.n_tokens == want_tokens);
        for (std::size_t i = 0; i < want.size(); ++i)
            max_error = std::max(max_error, std::fabs(double(r.scores[i]) - want[i]));
        top1 += xllama::rerank_order(r.scores, 1) == xllama::rerank_order(want, 1);
    }
    MESSAGE("max |logit - reference| = " << max_error);
    CHECK(top1 == 6);
    // Host evidence: 0.178 through llama-server; Q8_0 against float32.
    CHECK(max_error < 0.25);

    // A rerank session is not a chat or embedding session.
    CHECK_FALSE(session->embed({"text", 0, true}).success);
    xllama::GenerateParams gp;
    gp.prompt = "hello";
    CHECK_FALSE(session->generate(gp).success);
}
#endif
