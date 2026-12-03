// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/api_rerank.h"

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <string>

using nlohmann::json;
using xllama::read_rerank_request;
using xllama::RerankRefusal;

namespace {

// The param a refused body names, or "accepted".
std::string refused_param(const std::string& body) {
    RerankRefusal refusal;
    if (read_rerank_request(body, &refusal))
        return "accepted";
    CHECK(std::string(refusal.status) == "400 Bad Request");
    CHECK_FALSE(refusal.message.empty());
    return refusal.param;
}

} // namespace

TEST_CASE("rerank request: the llama-server / Jina / Cohere fields") {
    RerankRefusal refusal;
    const auto r = read_rerank_request(
        R"({"model":"rerank-bge-v2-m3","query":"q","documents":["a","b","c"],"top_n":2,)"
        R"("return_documents":true,"truncate":false})",
        &refusal);
    REQUIRE(r);
    CHECK(r->model == "rerank-bge-v2-m3");
    CHECK(r->params.query == "q");
    CHECK(r->params.documents == std::vector<std::string>{"a", "b", "c"});
    CHECK(r->top_n == 2);
    CHECK(r->return_documents);
    CHECK_FALSE(r->params.truncate);

    // Defaults: every document, no echo, truncate on. null is absent.
    const auto d = read_rerank_request(
        R"({"model":"m","query":"q","documents":["a"],"top_n":null,"truncate":null})", &refusal);
    REQUIRE(d);
    CHECK(d->top_n == 0);
    CHECK_FALSE(d->return_documents);
    CHECK(d->params.truncate);
}

TEST_CASE("rerank request: refusals name the field") {
    CHECK(refused_param("not json") == "");
    CHECK(refused_param("[1]") == "");
    CHECK(refused_param(R"({"query":"q","documents":["a"]})") == "model");
    CHECK(refused_param(R"({"model":"","query":"q","documents":["a"]})") == "model");
    CHECK(refused_param(R"({"model":"m","documents":["a"]})") == "query");
    CHECK(refused_param(R"({"model":"m","query":"","documents":["a"]})") == "query");
    CHECK(refused_param(R"({"model":"m","query":3,"documents":["a"]})") == "query");
    CHECK(refused_param(R"({"model":"m","query":"q"})") == "documents");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":[]})") == "documents");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":"a"})") == "documents");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":["a",""]})") == "documents");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":[{"text":"a"}]})") == "documents");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":["a"],"top_n":0})") == "top_n");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":["a"],"top_n":1.5})") == "top_n");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":["a"],"top_n":"1"})") == "top_n");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":["a"],"return_documents":1})") ==
          "return_documents");
    CHECK(refused_param(R"({"model":"m","query":"q","documents":["a"],"truncate":"no"})") ==
          "truncate");

    json many = {{"model", "m"}, {"query", "q"}, {"documents", json::array()}};
    for (std::size_t i = 0; i < xllama::kRerankMaxDocuments; ++i)
        many["documents"].push_back("d");
    CHECK(refused_param(many.dump()) == "accepted");
    many["documents"].push_back("d");
    CHECK(refused_param(many.dump()) == "documents");
}

TEST_CASE("rerank reply: results by descending score with request indices") {
    RerankRefusal refusal;
    auto r = read_rerank_request(
        R"({"model":"rerank-bge-v2-m3","query":"q","documents":["a","b","c"]})", &refusal);
    REQUIRE(r);
    const json j = json::parse(xllama::rerank_reply_json(*r, {-2.5f, 3.25f, 0.5f}, 21));
    CHECK(j["object"] == "list");
    CHECK(j["model"] == "rerank-bge-v2-m3");
    REQUIRE(j["results"].size() == 3);
    CHECK(j["results"][0] == json({{"index", 1}, {"relevance_score", 3.25}}));
    CHECK(j["results"][1]["index"] == 2);
    CHECK(j["results"][2]["index"] == 0);
    CHECK(j["results"][2]["relevance_score"].get<double>() == doctest::Approx(-2.5));
    CHECK(j["usage"] == json({{"prompt_tokens", 21}, {"total_tokens", 21}}));

    r->top_n = 1;
    r->return_documents = true;
    const json top = json::parse(xllama::rerank_reply_json(*r, {-2.5f, 3.25f, 0.5f}, 21));
    REQUIRE(top["results"].size() == 1);
    CHECK(top["results"][0]["index"] == 1);
    CHECK(top["results"][0]["document"] == json({{"text", "b"}}));
}
