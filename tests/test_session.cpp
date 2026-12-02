// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/chat_prompt.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/prefix_snapshot.h"
#include "xllama/session.h"
#include "xllama/session_hub.h"
#include "xllama/thinking_split.h"

#include "test_tmpdir.h"
#include <chrono>
#include <doctest/doctest.h>

#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

TEST_CASE("SessionHub: failed create leaves the hub empty and bumps generation") {
    auto& hub = xllama::session_hub();
    std::lock_guard<std::mutex> lk(hub.mtx);
    const uint64_t g0 = hub.generation;
    xllama::SessionParams sp;
    sp.model_path = "/nonexistent/hub-model.gguf";
    std::string err;
    CHECK(hub.ensure_locked("hub-model", sp, &err) == nullptr);
    CHECK(hub.session == nullptr);
    CHECK(hub.model.empty());
    // The attempted swap must invalidate any holder's generation even though
    // creation failed — its old session pointer is gone either way.
    CHECK(hub.generation == g0 + 1);
    hub.reset_locked(); // no-op when already empty
    CHECK(hub.generation == g0 + 1);
}

TEST_CASE("a stale release after a quick switch back leaves the selected model resident (#987)") {
    using xllama::ModelSelection;
    using xllama::release_switched_away;
    ModelSelection selection;
    // A is pre-loading; the user selects B, then A again. Each selection starts
    // a release that waits for the hub while A loads.
    const auto to_b = selection.begin();
    const auto back_to_a = selection.begin();
    // A is resident when the releases run, in the order they were started.
    CHECK_FALSE(release_switched_away(true, "A", "B", selection.latest(to_b)));
    CHECK_FALSE(release_switched_away(true, "A", "A", selection.latest(back_to_a)));
    // The latest selection still frees a model switched away from.
    const auto to_c = selection.begin();
    CHECK(release_switched_away(true, "A", "C", selection.latest(to_c)));
    // Nothing resident, nothing to free.
    CHECK_FALSE(release_switched_away(false, "", "C", selection.latest(to_c)));
}

TEST_CASE("resolve_max_length: the #130 ladder has one home") {
    using xllama::resolve_max_length;
    // override < 0: saturate to n_ctx — what Session always requests.
    CHECK(resolve_max_length(2048, 1289, 256, -1) == 2048);
    CHECK(resolve_max_length(3072, 10, 96, -1) == 3072);
    // override == 0: derive min(n_ctx, prompt + n_predict) — bench default,
    // keeps every historical row's meaning.
    CHECK(resolve_max_length(2048, 1289, 256, 0) == 1545); // the shipping default
                                                           // that landed in the valley
    CHECK(resolve_max_length(2048, 1800, 512, 0) == 2048); // clamped to context
    // override > 0: explicit, clamped to (n_prompt, n_ctx].
    CHECK(resolve_max_length(2048, 1289, 256, 1801) == 1801);
    CHECK(resolve_max_length(2048, 1289, 256, 100) == 1290);  // floor: prompt+1
    CHECK(resolve_max_length(2048, 1289, 256, 9999) == 2048); // ceiling: n_ctx
    // F01: an INT_MAX n_predict saturates instead of overflowing.
    CHECK(resolve_max_length(2048, 1289, INT_MAX, 0) == 2048);
}

TEST_CASE("Session::create rejects non-existent model path") {
    xllama::SessionParams sp;
    sp.model_path = "/nonexistent/path/model.gguf";
    std::string err;
    auto s = xllama::Session::create(sp, &err);
    CHECK(s == nullptr);
    CHECK(!err.empty());
}

TEST_CASE("Session::create rejects empty model path") {
    xllama::SessionParams sp;
    sp.model_path = "";
    std::string err;
    auto s = xllama::Session::create(sp, &err);
    CHECK(s == nullptr);
    CHECK(!err.empty());
}

TEST_CASE("model_uses_llama_backend detects .gguf suffix and dir layout") {
    using xllama::model_uses_llama_backend;

    CHECK(model_uses_llama_backend("foo.gguf"));
    CHECK(model_uses_llama_backend("/abs/path/model.Q4_K.gguf"));
    CHECK_FALSE(model_uses_llama_backend("smollm2-360m"));
    CHECK_FALSE(model_uses_llama_backend("some-ort-model-dir"));

    // Temp dir containing a .gguf file (simulates catalogue layout on disk)
    const TestTmpDir root;
    const auto tmp = root.path / "gguf-layout";
    std::filesystem::create_directories(tmp);
    {
        std::ofstream f((tmp / "model.gguf").string());
        f << "dummy";
    }
    CHECK(model_uses_llama_backend(tmp.string()));

    // Dir without .gguf should be false
    const auto tmp2 = root.path / "no-gguf";
    std::filesystem::create_directories(tmp2);
    CHECK_FALSE(model_uses_llama_backend(tmp2.string()));
}

TEST_CASE("first_gguf_in_dir prefers model.gguf over adapter.gguf") {
    using xllama::first_gguf_in_dir;
    const TestTmpDir root;
    const auto& tmp = root.path;
    {
        std::ofstream a((tmp / "adapter.gguf").string());
        a << "adapter";
        std::ofstream m((tmp / "model.gguf").string());
        m << "model";
    }
    const std::string picked = first_gguf_in_dir(tmp.string(), "adapter.gguf");
    CHECK(picked.find("model.gguf") != std::string::npos);
    // Without exclude, model.gguf still preferred by name
    const std::string picked2 = first_gguf_in_dir(tmp.string());
    CHECK(picked2.find("model.gguf") != std::string::npos);
}

TEST_CASE("first_gguf_in_dir never returns a directory named like a GGUF") {
    using xllama::first_gguf_in_dir;
    namespace fs = std::filesystem;
    const TestTmpDir tmp;
    // A directory whose name ends in .gguf sorts before the weights file and
    // would win the tie by name; the caller needs a file to load.
    fs::create_directories(tmp.path / "aaa.gguf");
    std::ofstream(tmp.path / "zzz-00001-of-00002.gguf") << 1;
    std::ofstream(tmp.path / "zzz-00002-of-00002.gguf") << 2;
    CHECK(fs::path(first_gguf_in_dir(tmp.path.string())).filename() == "zzz-00001-of-00002.gguf");
    const TestTmpDir only_dir;
    fs::create_directories(only_dir.path / "model-dir.gguf");
    CHECK(first_gguf_in_dir(only_dir.path.string()).empty());
}

TEST_CASE("first_gguf_in_dir opens a split GGUF by its first shard, whatever the directory order") {
    using xllama::first_gguf_in_dir;
    namespace fs = std::filesystem;
    const TestTmpDir tmp;
    const fs::path root = tmp.path;
    // llama.cpp refuses any shard but the first ("model must be loaded with
    // the first split"). A directory listing comes back in an order the file
    // system chooses (newest first on tmpfs, hashed on ext4), so each set is
    // written once ascending and once descending.
    int set = 0;
    for (const char* stem : {"alpha", "Bravo-7B-Q4_K_M", "c", "delta.v2", "echo_model", "f-0"}) {
        const fs::path dir = root / stem;
        fs::create_directories(dir);
        const bool ascending = (set++ % 2) == 0;
        for (int i = 1; i <= 4; ++i) {
            const int shard = ascending ? i : 5 - i;
            char name[96];
            std::snprintf(name, sizeof(name), "%s-%05d-of-00004.gguf", stem, shard);
            std::ofstream(dir / name) << shard;
        }
        std::ofstream(dir / "adapter-lora.gguf") << "adapter";
        const std::string picked = fs::path(first_gguf_in_dir(dir.string())).filename().string();
        CHECK(picked == std::string(stem) + "-00001-of-00004.gguf");
    }
    // A name that only looks numbered is an ordinary file.
    const fs::path plain = root / "plain";
    fs::create_directories(plain);
    std::ofstream(plain / "model-2-of-3.gguf") << "x";
    CHECK(fs::path(first_gguf_in_dir(plain.string())).filename() == "model-2-of-3.gguf");
}

TEST_CASE("first_gguf_in_dir refuses a directory that does not name one model (#722)") {
    using xllama::first_gguf_in_dir;
    namespace fs = std::filesystem;
    const TestTmpDir tmp;
    const auto refused = [&](const char* dir_name, std::initializer_list<const char*> files,
                             const char* reason) {
        const fs::path dir = tmp.path / dir_name;
        fs::create_directories(dir);
        for (const char* f : files)
            std::ofstream(dir / f) << f;
        std::string err;
        CAPTURE(dir_name);
        CHECK(first_gguf_in_dir(dir.string(), {}, &err).empty());
        CHECK(err.find(reason) != std::string::npos);
        // The caller that passes no error still gets nothing to load.
        CHECK(first_gguf_in_dir(dir.string()).empty());
    };
    // Two models side by side: picking one by name loads the wrong one silently.
    refused("two-whole", {"a-Q4_K_M.gguf", "b-Q4_K_M.gguf"}, "more than one model");
    // A whole file next to the shards of another model.
    refused("whole-and-split",
            {"zzz-whole.gguf", "aaa-00001-of-00002.gguf", "aaa-00002-of-00002.gguf"},
            "more than one model");
    // Shards of two split models.
    refused("two-splits",
            {"a-00001-of-00002.gguf", "a-00002-of-00002.gguf", "b-00001-of-00002.gguf",
             "b-00002-of-00002.gguf"},
            "more than one model");
    // The same prefix with two shard counts is two sets.
    refused("two-counts",
            {"m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "m-00001-of-00003.gguf"},
            "more than one model");
    // A set with a shard missing: shard 1 alone or only later shards.
    refused("missing-later", {"m-00001-of-00003.gguf", "m-00003-of-00003.gguf"}, "missing shard 2");
    refused("missing-first", {"m-00002-of-00003.gguf", "m-00003-of-00003.gguf"}, "missing shard 1");

    // A complete set next to an adapter and an excluded LoRA is one model.
    const fs::path ok = tmp.path / "ok";
    fs::create_directories(ok);
    for (const char* f :
         {"m-00002-of-00002.gguf", "m-00001-of-00002.gguf", "adapter.gguf", "x.gguf"})
        std::ofstream(ok / f) << f;
    std::string err = "stale";
    CHECK(fs::path(first_gguf_in_dir(ok.string(), "x.gguf", &err)).filename() ==
          "m-00001-of-00002.gguf");
    CHECK(err.empty());
}

namespace {
// The smallest Session: what a backend that overrides nothing reports.
struct DefaultsSession final : xllama::Session {
    xllama::InferenceResult generate(const xllama::GenerateParams&) override {
        return {};
    }
    int count_tokens(const std::string&) override {
        return 0;
    }
};
} // namespace

TEST_CASE("Session::gpu_layers is 0 for a backend with no GGUF GPU layers") {
    CHECK(DefaultsSession().gpu_layers() == 0);
}

TEST_CASE("Session reports the applied GPU layers, not the request (opt-in model)") {
    const char* path = std::getenv("XLLAMA_TEST_MODEL");
    if (!path) {
        MESSAGE("Set XLLAMA_TEST_MODEL to a GGUF to run the applied GPU layer case");
        return;
    }
    xllama::SessionParams sp;
    sp.model_path = path;
    sp.n_threads = 1;
    sp.n_ctx = 128;
    sp.n_gpu_layers = 99;
    std::string err;
    auto session = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(session, err);
    // The host suite has no D3D12 device: the request stands at 99 and nothing
    // was placed.
    CHECK(session->gpu_layers() == 0);
    xllama::GenerateParams gp;
    gp.prompt = "abc";
    gp.n_predict = 1;
    const auto res = session->generate(gp);
    REQUIRE_MESSAGE(res.success, res.error_msg);
    CHECK(res.gpu_layers == session->gpu_layers());
    // A CPU session measured no D3D12 phase: unset, not zero.
    CHECK_FALSE(res.d3d12_prefill.has_value());
    CHECK_FALSE(res.d3d12_decode.has_value());
}

TEST_CASE("Session::create fails when LoRA path is invalid (llama)") {
    // Real base not required: create fails at model load first if path is junk.
    // Here we only assert empty model + lora still rejects cleanly.
    xllama::SessionParams sp;
    sp.model_path = "/nonexistent/base.gguf";
    sp.lora_path = "/nonexistent/adapter.gguf";
    sp.backend = xllama::Backend::LlamaCpp;
    std::string err;
    auto s = xllama::Session::create(sp, &err);
    CHECK(s == nullptr);
    CHECK(!err.empty());
}

TEST_CASE("Session::create Auto with explicit Backend::LlamaCpp on GGUF layout") {
    // Even without real weights the dispatch must select the llama path.
    // We only assert that it does not succeed via the ORT path and that an error is produced.
    const TestTmpDir root;
    const auto& tmp = root.path;
    {
        std::ofstream f((tmp / "mini.gguf").string());
        f << "not-a-real-gguf";
    }

    xllama::SessionParams sp;
    sp.model_path = tmp.string();
    sp.backend = xllama::Backend::Auto; // should resolve to Llama via layout

    std::string err;
    auto s = xllama::Session::create(sp, &err);
    // On Linux this build only has llama; we expect a load failure from the llama code path.
    CHECK(s == nullptr);
    CHECK(!err.empty());
}

// #170a: a full-prompt turn rewinds the resident KV to the common token prefix
// instead of clearing. Opt-in — needs a real GGUF:
//   XLLAMA_TEST_MODEL=/path/to/model.gguf ./xllama-tests
TEST_CASE("Session: KV prefix reuse collapses a repeated prefill (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env)
        return;

    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 512;
    std::string err;
    auto sess = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(sess, err);

    auto mkgp = [](const std::string& p) {
        xllama::GenerateParams gp;
        gp.prompt = p;
        gp.n_predict = 12;
        gp.temperature = 0.0f; // greedy: outputs must be reproducible
        return gp;
    };
    const std::string prompt = "The capital of France is";

    const auto r_cold = sess->generate(mkgp(prompt));
    REQUIRE(r_cold.success);
    REQUIRE(r_cold.n_p_eval > 1);
    CHECK(r_cold.n_prompt == r_cold.n_p_eval);

    // Regenerate: identical prompt on the same session. Two legal regimes:
    // pure-attention caches rewind and re-prefill exactly 1 token (the logits
    // source); hybrid caches (LFM2) cannot erase a partial tail — seq_rm
    // returns false — so the session Clears and re-prefills the whole prompt
    // (a full-state snapshot restore would skip the last-token logit seed).
    // Byte-identical output is the correctness bar in both regimes.
    const auto r_regen = sess->generate(mkgp(prompt));
    REQUIRE(r_regen.success);
    CHECK(r_regen.n_p_eval <= r_cold.n_p_eval);
    // #335: the prompt is as long as before even when only its tail prefilled;
    // usage.prompt_tokens reads n_prompt, not n_p_eval.
    CHECK(r_regen.n_prompt == r_cold.n_prompt);
    CHECK(r_regen.output_text == r_cold.output_text);

    // Extended prompt (the LAN-API shape). This prompt diverges from the
    // resident generated tail right after the original prompt, so it exercises
    // the tail-removal path in both regimes.
    const bool full_rewind = r_regen.n_p_eval == 1;
    const std::string ext = prompt + " Paris, and the capital of Italy is";
    const auto r_ext = sess->generate(mkgp(ext));
    REQUIRE(r_ext.success);
    CHECK(r_ext.n_prompt == sess->count_tokens(ext));

    auto fresh = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(fresh, err);
    const auto r_fresh = fresh->generate(mkgp(ext));
    REQUIRE(r_fresh.success);
    if (full_rewind) {
        // Pure-attention: only the extension past the common prefix re-prefills.
        CHECK(r_ext.n_p_eval < sess->count_tokens(ext));
        // Exact equality is the wrong bar here (it holds for the regenerate
        // case above, where the resident bytes are identical): the resident
        // prefix was accumulated in a different batch shape than the fresh
        // session's single prefill, so the K/V last bits differ and greedy can
        // flip at a NEAR-TIE downstream — inherent to every prefix cache,
        // observed as " Rome." vs " Rome.\n\nThe answer is Paris.". The
        // correctness signal is the leading strong-signal token agreeing.
        REQUIRE(r_fresh.output_text.size() >= 5);
        REQUIRE(r_ext.output_text.size() >= 5);
        CHECK(r_ext.output_text.substr(0, 5) == r_fresh.output_text.substr(0, 5));
    } else {
        // Hybrid (LFM2): seq_rm refuses a tail rewind. A matching prefix
        // snapshot means only the suffix prefills; otherwise this is a full
        // clear + single-batch re-prefill (byte-identical to a fresh session).
        CHECK(r_ext.n_p_eval <= r_fresh.n_p_eval);
        if (r_ext.n_p_eval == r_fresh.n_p_eval)
            CHECK(r_ext.output_text == r_fresh.output_text);
        else if (!r_ext.output_text.empty() && !r_fresh.output_text.empty())
            CHECK(r_ext.output_text.substr(0, 1) == r_fresh.output_text.substr(0, 1));
    }
}

// A prompt longer than the logical batch must be prefilled in chunks. This is
// not a "nicer error" test: llama_decode ASSERTS n_tokens <= n_batch (GGML_ABORT,
// Release included), so before the chunking this test process died. n_batch
// defaults to min(n_ctx, 2048), so the regime only exists above the shipping
// context — which is exactly what the coding catalogue opens (n_ctx 4096, ceiling
// 3846 prompt tokens). Opt-in — needs a real GGUF:
//   XLLAMA_TEST_MODEL=/path/to/model.gguf ./xllama-tests
TEST_CASE("Session: a prompt past n_batch prefills in chunks (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env)
        return;

    // Same regime as a 4096-token coding session with the default 2048 batch,
    // at 1/30th of the tokens: what matters is prompt > n_batch, and n_batch is
    // a knob. A 2100-token prefill in a Debug build takes minutes; this runs in
    // seconds and fails identically (an abort, not a failed assertion) without
    // the chunking.
    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 512;
    sp.n_batch = 64;
    std::string err;
    auto sess = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(sess, err);

    // Grow past n_batch with the model's own tokenizer, so the test does not
    // depend on one vocabulary's density.
    std::string prompt = "Summarize the following log.\n";
    int n_prompt = 0;
    for (int i = 0; i < 200 && n_prompt <= 96; ++i) {
        prompt += "line " + std::to_string(i) + ": nothing happened\n";
        if ((i % 4) == 3)
            n_prompt = sess->count_tokens(prompt);
    }
    n_prompt = sess->count_tokens(prompt);
    REQUIRE(n_prompt > sp.n_batch); // past the logical batch: the regime under test
    REQUIRE(n_prompt < 400);        // still inside n_ctx with room to generate

    xllama::GenerateParams gp;
    gp.prompt = prompt;
    gp.n_predict = 8;
    gp.temperature = 0.0f; // greedy: the two sessions below must agree
    const auto r = sess->generate(gp);
    REQUIRE_MESSAGE(r.success, r.error_msg); // before the chunking: SIGABRT here
    CHECK(r.n_p_eval == n_prompt);           // every token was prefilled, not just the first chunk

    // And chunking must not change what the model reads: the same prompt in ONE
    // batch (default n_batch, well above this prompt) sees the same context.
    // Only the leading token is compared — a different batch shape moves the
    // last K/V bits, so greedy can flip at a near-tie downstream (same caveat as
    // the #170a prefix-reuse case above).
    sp.n_batch = 0;
    auto whole = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(whole, err);
    const auto r_whole = whole->generate(gp);
    REQUIRE(r_whole.success);
    CHECK(r_whole.n_p_eval == n_prompt);
    CHECK(r.n_eval == r_whole.n_eval);
    if (!r.output_text.empty() && !r_whole.output_text.empty())
        CHECK(r.output_text.substr(0, 1) == r_whole.output_text.substr(0, 1));
}

// A full prompt that cannot fit the context has nothing to evict — the trimmer
// upstream owns that — so it must fail fast rather than reach the decode, where
// an over-context batch is an abort. Opt-in:
//   XLLAMA_TEST_MODEL=/path/to/model.gguf ./xllama-tests
TEST_CASE("Session: a prompt past n_ctx fails fast (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env)
        return;

    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 512;
    std::string err;
    auto sess = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(sess, err);

    std::string prompt;
    for (int i = 0; i < 400; ++i)
        prompt += "token " + std::to_string(i) + " ";
    REQUIRE(sess->count_tokens(prompt) > 512);

    xllama::GenerateParams gp;
    gp.prompt = prompt;
    gp.n_predict = 8;
    const auto r = sess->generate(gp);
    CHECK_FALSE(r.success);
    CHECK(r.error_msg.find("prompt too long") != std::string::npos);
    CHECK(r.n_eval == 0);
}

// #170b: the resident KV round-trips through a file, so a conversation the
// session no longer holds resumes without re-reading its history. Opt-in —
// needs a real GGUF:
//   XLLAMA_TEST_MODEL=/path/to/model.gguf ./xllama-tests
TEST_CASE("Session: KV state round-trips through a file (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env)
        return;

    const TestTmpDir tmp;
    const auto state_path = tmp.path / "kv-state.bin";
    std::error_code ec;

    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 2048; // the shipping context: file size scales with it
    std::string err;
    auto a = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(a, err);

    auto mkgp = [](const std::string& p, bool reset) {
        xllama::GenerateParams gp;
        gp.prompt = p;
        gp.n_predict = 16;
        gp.temperature = 0.0f; // greedy: the two sessions must agree exactly
        gp.reuse_kv = true;
        gp.reset_kv = reset;
        return gp;
    };
    // A conversation of realistic length: re-reading exactly this is the cost
    // the file exists to avoid, and its size is what the eviction policy has
    // to budget for.
    std::string filler;
    for (int i = 0; i < 80; ++i)
        filler += "Item " + std::to_string(i) +
                  ": the harbour master filed a report on tide tables and cargo manifests. ";
    const std::string seed_prompt =
        "<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\n" + filler +
        "The capital of France is Paris. The capital of Italy is Rome. Remember "
        "both.<|im_end|>\n<|im_start|>assistant\n";
    const std::string follow = "<|im_end|>\n<|im_start|>user\nWhich city did I name "
                               "first?<|im_end|>\n<|im_start|>assistant\n";

    const auto r_seed = a->generate(mkgp(seed_prompt, /*reset=*/true));
    REQUIRE_MESSAGE(r_seed.success, r_seed.error_msg);

    // A state over the caller's cap is refused before anything is copied or
    // written: no file, no temp file, and the KV stays resident.
    {
        std::string cap_err;
        CHECK_FALSE(a->save_state(state_path.string(), &cap_err, /*max_bytes=*/1));
        CHECK(cap_err.find("snapshot cap") != std::string::npos);
        CHECK_FALSE(std::filesystem::exists(state_path));
        CHECK_FALSE(std::filesystem::exists(state_path.string() + ".tmp"));
    }

    const auto t0 = std::chrono::steady_clock::now();
    const bool saved = a->save_state(state_path.string(), &err);
    const double save_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE_MESSAGE(saved, err);
    const auto bytes = std::filesystem::file_size(state_path, ec);
    MESSAGE("state file: " << bytes / 1024 << " KiB for " << r_seed.n_p_eval << " prompt tokens ("
                           << bytes / 1024 / (r_seed.n_p_eval ? r_seed.n_p_eval : 1)
                           << " KiB/token), save " << save_ms << " ms, prefill was "
                           << r_seed.t_p_eval_ms << " ms");

    // The continuation the resident session would produce, for comparison.
    const auto r_cont_resident = a->generate(mkgp(follow, /*reset=*/false));
    REQUIRE_MESSAGE(r_cont_resident.success, r_cont_resident.error_msg);

    // A second session that never saw the conversation: restoring the file
    // must put it in the same state, not merely a similar one.
    auto b = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(b, err);
    const auto t1 = std::chrono::steady_clock::now();
    const bool loaded = b->load_state(state_path.string(), &err);
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    REQUIRE_MESSAGE(loaded, err);
    MESSAGE("load " << load_ms << " ms");

    const auto r_cont_restored = b->generate(mkgp(follow, /*reset=*/false));
    REQUIRE_MESSAGE(r_cont_restored.success, r_cont_restored.error_msg);
    // Only the follow-up is prefilled — the history came from the file.
    CHECK(r_cont_restored.n_p_eval == r_cont_resident.n_p_eval);
    CHECK(r_cont_restored.n_p_eval < r_seed.n_p_eval);
    CHECK(r_cont_restored.output_text == r_cont_resident.output_text);

    // A file whose fingerprint does not match must be refused, not fed to the
    // cache: the pin checks shape only, so this is the whole defence against
    // loading another model's KV.
    xllama::SessionParams sp2 = sp;
    sp2.n_ctx = 1024; // same weights, different context configuration
    auto c = xllama::Session::create(sp2, &err);
    REQUIRE_MESSAGE(c, err);
    err.clear();
    CHECK_FALSE(c->load_state(state_path.string(), &err));
    CHECK(!err.empty());
    // Refusal must leave the session usable.
    const auto r_after = c->generate(mkgp("<|im_start|>user\nHi.<|im_end|>\n"
                                          "<|im_start|>assistant\n",
                                          /*reset=*/true));
    CHECK(r_after.success);

    std::filesystem::remove(state_path, ec);
}

// #169: a continuation turn that would overflow n_ctx evicts the oldest
// resident tokens past n_keep (front-drop + RoPE shift) instead of failing,
// so a long chat never leaves the reuse regime. Opt-in — needs a real GGUF:
//   XLLAMA_TEST_MODEL=/path/to/model.gguf ./xllama-tests
TEST_CASE(
    "Session: context shift keeps continuations alive past n_ctx (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env)
        return;

    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 256; // small on purpose: a few turns must overflow it
    std::string err;
    auto sess = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(sess, err);

    const std::string sys = "<|im_start|>system\nYou are terse.<|im_end|>\n";
    const int n_keep = sess->count_tokens(sys);
    REQUIRE(n_keep > 0);

    // Seed the persistent context (reuse + reset).
    xllama::GenerateParams seed;
    seed.prompt = sys + "<|im_start|>user\nSay ok.<|im_end|>\n<|im_start|>assistant\n";
    seed.n_predict = 32;
    seed.temperature = 0.0f;
    seed.reuse_kv = true;
    seed.reset_kv = true;
    seed.n_keep = n_keep;
    seed.turn_close = "<|im_end|>\n";
    const auto r_seed = sess->generate(seed);
    REQUIRE_MESSAGE(r_seed.success, r_seed.error_msg);

    // Enough continuation turns to overflow n_ctx=256 several times over.
    // Capability decides the contract (known once the lazy context exists):
    // LFM2 and pure-attention archs shift, so every turn must succeed;
    // an arch that cannot shift (Qwen3.5's imrope cache — seq_add would be
    // a GGML_ASSERT abort, which the gate must prevent) keeps the #173
    // fail-fast, so the overflowing turn must fail CLEANLY with n_eval == 0 —
    // before it asks the UI to retry with a fitted full prompt.
    const bool shifts = sess->can_context_shift();
    int total_tokens = sess->count_tokens(seed.prompt) + r_seed.n_eval;
    bool saw_clean_overflow = false;
    for (int i = 0; i < 8; ++i) {
        xllama::GenerateParams cont;
        cont.prompt = "<|im_end|>\n<|im_start|>user\nAnd again, tell me more "
                      "about that, please.<|im_end|>\n<|im_start|>assistant\n";
        cont.n_predict = 48;
        cont.temperature = 0.0f;
        cont.reuse_kv = true;
        cont.reset_kv = false;
        cont.n_keep = n_keep;
        cont.turn_close = "<|im_end|>\n";
        const auto rc = sess->generate(cont);
        if (shifts) {
            REQUIRE_MESSAGE(rc.success, rc.error_msg);
            CHECK(rc.n_p_eval > 0);
        } else if (!rc.success) {
            CHECK(rc.n_eval == 0);
            CHECK(rc.retry_full_prompt);
            CHECK(rc.error_msg.find("context full") != std::string::npos);
            saw_clean_overflow = true;
            break;
        }
        total_tokens += rc.n_p_eval + rc.n_eval;
    }
    if (shifts) {
        // The conversation genuinely outgrew the context — the loop above
        // only proves the point if eviction actually had to happen.
        CHECK(total_tokens > sp.n_ctx);
    } else {
        CHECK(saw_clean_overflow);
    }
}

// Hybrid-shaped hook (documented): with XLLAMA_TEST_MODEL, the planner in
// prefix_snapshot.h is exercised through LlamaSession. A matching extension
// keeps the in-memory prefix snapshot (smaller n_p_eval than a cold run). A
// non-extension either restores that snapshot or clears and matches cold.
TEST_CASE(
    "Session: hybrid prefix snapshot reuses a full-prompt suffix (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 512;
    sp.n_threads = 2;
    std::string error;
    auto sess = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(sess, error);

    auto mkgp = [](const std::string& p) {
        xllama::GenerateParams gp;
        gp.prompt = p;
        gp.n_predict = 8;
        gp.temperature = 0.0f;
        return gp;
    };
    const std::string first = "<|im_start|>user\nName a colour.<|im_end|>\n<|im_start|>assistant\n";
    const auto r1 = sess->generate(mkgp(first));
    REQUIRE_MESSAGE(r1.success, r1.error_msg);
    REQUIRE(r1.n_p_eval > 0);

    // Extension of the saved prefix (the first prompt): not of the generated
    // tail. Hybrid restores the snapshot; non-hybrid rewinds. Either way the
    // extra prefill is the suffix, not the whole second prompt.
    const std::string ext = first + "Blue.<|im_end|>\n<|im_start|>user\nAnd another."
                                    "<|im_end|>\n<|im_start|>assistant\n";
    const auto r_ext = sess->generate(mkgp(ext));
    REQUIRE_MESSAGE(r_ext.success, r_ext.error_msg);
    CHECK(r_ext.n_p_eval < r_ext.n_prompt);
    CHECK(r_ext.n_prompt == sess->count_tokens(ext));

    // Unrelated user text. Hybrid cannot rewind, so this is a full prefill
    // (n_p_eval == n_prompt). Attention-only models share the ChatML wrapper
    // with `first` and rewind that prefix (n_p_eval < n_prompt, at least 1).
    const std::string other = "<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n";
    const auto r_other = sess->generate(mkgp(other));
    REQUIRE_MESSAGE(r_other.success, r_other.error_msg);
    CHECK(r_other.n_p_eval >= 1);
    CHECK(r_other.n_p_eval <= r_other.n_prompt);
}

TEST_CASE("Session: hybrid prefix snapshot slack and exact regenerate "
          "(opt-in: XLLAMA_TEST_MODEL)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 512;
    sp.n_threads = 2;
    std::string error;
    auto sess = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(sess, error);

    auto mkgp = [](const std::string& p) {
        xllama::GenerateParams gp;
        gp.prompt = p;
        gp.n_predict = 8;
        gp.temperature = 0.0f;
        return gp;
    };
    const std::string stem = "<|im_start|>system\nYou are a helpful assistant. "
                             "Answer with one word only.\n<|im_end|>\n"
                             "<|im_start|>user\nPlease name one item from this category: ";
    const std::string p1 = stem + "colour.<|im_end|>\n<|im_start|>assistant\n";
    const std::string p2 = stem + "fruit.<|im_end|>\n<|im_start|>assistant\n";
    REQUIRE(sess->count_tokens(p1) > static_cast<int>(xllama::kPrefixSnapshotTailSlack));
    REQUIRE(p1 != p2);

    const auto r1 = sess->generate(mkgp(p1));
    REQUIRE_MESSAGE(r1.success, r1.error_msg);
    REQUIRE(r1.n_p_eval > 0);

    const auto r_regen = sess->generate(mkgp(p1));
    REQUIRE_MESSAGE(r_regen.success, r_regen.error_msg);
    CHECK(r_regen.n_prompt == r1.n_prompt);
    CHECK(r_regen.output_text == r1.output_text);
    // Attention rewinds to the last token; a hybrid restores its checkpoint
    // and re-prefills only the tail after it. Neither prefills from scratch.
    CHECK(r_regen.n_p_eval >= 1);
    CHECK(r_regen.n_p_eval < r_regen.n_prompt);

    auto cold1 = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(cold1, error);
    const auto c1 = cold1->generate(mkgp(p1));
    REQUIRE_MESSAGE(c1.success, c1.error_msg);
    CHECK(r_regen.output_text == c1.output_text);
    cold1.reset();

    const auto r_div = sess->generate(mkgp(p2));
    REQUIRE_MESSAGE(r_div.success, r_div.error_msg);
    CHECK(r_div.n_p_eval < r_div.n_prompt);
    CHECK(r_div.n_p_eval >= 1);
    CHECK_FALSE(r_div.output_text.empty());

    auto cold2 = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(cold2, error);
    const auto c2 = cold2->generate(mkgp(p2));
    REQUIRE_MESSAGE(c2.success, c2.error_msg);
    CHECK(r_div.output_text == c2.output_text);
}

// Snapshot restoration is not a promise that a hybrid recurrent state can
// rewind to edited/re-rendered history. Compare its fallback with a fresh run.
TEST_CASE("Session: divergent restored snapshot matches cold prefill (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    const TestTmpDir tmp;
    const auto path = tmp.path / "divergent-state.bin";
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 512;
    sp.n_threads = 2;
    std::string error;
    auto source = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(source, error);
    xllama::GenerateParams gp;
    gp.prompt = "<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n";
    gp.n_predict = 12;
    gp.temperature = 0;
    REQUIRE(source->generate(gp).success);
    REQUIRE_MESSAGE(source->save_state(path.string(), &error), error);
    source.reset();
    auto restored = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(restored, error);
    REQUIRE_MESSAGE(restored->load_state(path.string(), &error), error);
    gp.prompt += "Edited assistant reply.<|im_end|>\n<|im_start|>user\nSay goodbye."
                 "<|im_end|>\n<|im_start|>assistant\n";
    const auto actual = restored->generate(gp);
    REQUIRE_MESSAGE(actual.success, actual.error_msg);
    restored.reset();
    auto cold = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(cold, error);
    const auto expected = cold->generate(gp);
    REQUIRE_MESSAGE(expected.success, expected.error_msg);
    CHECK(actual.n_p_eval <= expected.n_p_eval);
    if (actual.n_p_eval == expected.n_p_eval)
        CHECK(actual.output_text == expected.output_text);
}

TEST_CASE("Session: hybrid head/tail prefill matches the opt-out greedy output "
          "(opt-in: XLLAMA_TEST_MODEL)") {
    // With snapshots on, a hybrid full prefill longer than the tail slack runs as
    // head (captured) + tail. That must not change what a cold turn generates
    // compared with hybrid-prefix-snapshots=0 (one prefill).
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    xllama::SessionParams on;
    on.model_path = model;
    on.n_ctx = 1024;
    on.n_threads = 2;
    xllama::SessionParams off = on;
    off.prefix_snapshots = false;

    const std::string stem = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                             "<|im_start|>user\n";
    const std::vector<std::string> prompts = {
        stem + "Name one colour.<|im_end|>\n<|im_start|>assistant\n",
        stem + "Explain in two sentences why the sky looks blue during the day and red at "
               "sunset.<|im_end|>\n<|im_start|>assistant\n",
    };
    for (const std::string& p : prompts) {
        xllama::GenerateParams gp;
        gp.prompt = p;
        gp.n_predict = 32;
        gp.temperature = 0.0f;
        std::string error;
        auto s_on = xllama::Session::create(on, &error);
        REQUIRE_MESSAGE(s_on, error);
        const auto r_on = s_on->generate(gp);
        REQUIRE_MESSAGE(r_on.success, r_on.error_msg);
        s_on.reset();
        auto s_off = xllama::Session::create(off, &error);
        REQUIRE_MESSAGE(s_off, error);
        const auto r_off = s_off->generate(gp);
        REQUIRE_MESSAGE(r_off.success, r_off.error_msg);
        CHECK(r_on.n_p_eval == r_off.n_p_eval);
        CHECK(r_on.output_text == r_off.output_text);
    }
}

TEST_CASE("Session: a new conversation with the same long prefix restores a grid checkpoint "
          "(#601, opt-in: XLLAMA_TEST_MODEL)") {
    // Two different conversations share a system prompt longer than 1024
    // tokens. The second must restore the 1024 checkpoint of the first instead
    // of prefilling from scratch, and generate what a cold session generates.
    // A cold session with checkpoints on (prefill split at the grid) must also
    // match one with them off (one prefill).
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    xllama::SessionParams on;
    on.model_path = model;
    on.n_ctx = 4096;
    on.n_threads = 2;
    xllama::SessionParams off = on;
    off.prefix_snapshots = false;

    std::string system = "<|im_start|>system\nYou are the harbour office assistant. Rules:\n";
    for (int i = 0; i < 60; ++i)
        system += "Rule " + std::to_string(i) +
                  ": log every vessel, its berth, its cargo and the tide at arrival.\n";
    system += "<|im_end|>\n<|im_start|>user\n";
    const std::string a = system + "Which berth takes tankers?<|im_end|>\n<|im_start|>assistant\n";
    const std::string b = system + "Summarise the rules in one sentence.<|im_end|>\n"
                                   "<|im_start|>assistant\n";
    auto mkgp = [](const std::string& prompt) {
        xllama::GenerateParams gp;
        gp.prompt = prompt;
        gp.n_predict = 24;
        gp.temperature = 0.0f;
        return gp;
    };

    std::string error;
    auto warm = xllama::Session::create(on, &error);
    REQUIRE_MESSAGE(warm, error);
    const int shared = warm->count_tokens(system);
    REQUIRE_MESSAGE(shared > 1100, "the shared prefix must pass the 1024 grid point");
    REQUIRE_MESSAGE(shared < 1500, "and stay below the 1536 one");
    const auto first = warm->generate(mkgp(a));
    REQUIRE_MESSAGE(first.success, first.error_msg);
    CHECK(first.n_p_eval == first.n_prompt);
    const auto second = warm->generate(mkgp(b));
    REQUIRE_MESSAGE(second.success, second.error_msg);
    // A hybrid restores the 1024 grid checkpoint; a non-hybrid rewinds to the
    // common prefix, which reuses at least as much.
    CHECK(second.n_p_eval <= second.n_prompt - 1024);
    warm.reset();

    auto cold = xllama::Session::create(on, &error);
    REQUIRE_MESSAGE(cold, error);
    const auto expected = cold->generate(mkgp(b));
    REQUIRE_MESSAGE(expected.success, expected.error_msg);
    CHECK(expected.n_p_eval == expected.n_prompt);
    CHECK(second.output_text == expected.output_text);
    cold.reset();

    auto single = xllama::Session::create(off, &error);
    REQUIRE_MESSAGE(single, error);
    const auto unsplit = single->generate(mkgp(b));
    REQUIRE_MESSAGE(unsplit.success, unsplit.error_msg);
    CHECK(unsplit.output_text == expected.output_text);
}

namespace {
struct EpochProbeSession final : xllama::Session {
    xllama::InferenceResult generate(const xllama::GenerateParams&) override {
        return {};
    }
    int count_tokens(const std::string&) override {
        return 0;
    }
    void rewrite() {
        touch_kv();
    }
};
} // namespace

TEST_CASE("Session::kv_epoch: unique per instance, renewed on every rewrite") {
    EpochProbeSession a;
    EpochProbeSession b;
    CHECK(a.kv_epoch() != 0);
    CHECK(a.kv_epoch() != b.kv_epoch()); // a reloaded session never matches the old one
    const uint64_t before = a.kv_epoch();
    a.rewrite();
    CHECK(a.kv_epoch() != before);
    CHECK(a.kv_epoch() != b.kv_epoch());
}

namespace {
xllama::GenerateParams greedy_turn(const std::string& prompt, bool reuse, bool reset) {
    xllama::GenerateParams gp;
    gp.prompt = prompt;
    gp.n_predict = 8;
    gp.temperature = 0.0f;
    gp.reuse_kv = reuse;
    gp.reset_kv = reset;
    return gp;
}
} // namespace

TEST_CASE("Session: a continuation on a KV another caller rewrote is refused (opt-in: "
          "XLLAMA_TEST_MODEL)") {
    // The GUI continues its own conversation with a delta; the LAN API sends a
    // stateless full prompt on the same resident session in between. Appending
    // the GUI delta to the API's KV would continue the API conversation.
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 1024;
    std::string error;
    auto s = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(s, error);

    const std::string sys = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    const std::string gui1 = sys + "<|im_start|>user\nMy name is Ada.<|im_end|>\n"
                                   "<|im_start|>assistant\n";
    const auto r1 = s->generate(greedy_turn(gui1, true, true));
    REQUIRE_MESSAGE(r1.success, r1.error_msg);
    const uint64_t gui_epoch = s->kv_epoch();

    // Same owner: a continuation keeps the epoch.
    const std::string delta = "<|im_end|>\n<|im_start|>user\nSay it again.<|im_end|>\n"
                              "<|im_start|>assistant\n";
    xllama::GenerateParams own = greedy_turn(delta, true, false);
    own.expected_kv_epoch = gui_epoch;
    const auto r_own = s->generate(own);
    REQUIRE_MESSAGE(r_own.success, r_own.error_msg);
    CHECK(s->kv_epoch() == gui_epoch);

    // Another caller's full prompt rewrites the KV.
    const std::string api = sys + "<|im_start|>user\nList three colours.<|im_end|>\n"
                                  "<|im_start|>assistant\n";
    const auto r_api = s->generate(greedy_turn(api, false, false));
    REQUIRE_MESSAGE(r_api.success, r_api.error_msg);
    CHECK(s->kv_epoch() != gui_epoch);

    // The GUI's next continuation is refused before anything is touched.
    xllama::GenerateParams stale = greedy_turn(delta, true, false);
    stale.expected_kv_epoch = gui_epoch;
    const uint64_t api_epoch = s->kv_epoch();
    const auto r_stale = s->generate(stale);
    CHECK_FALSE(r_stale.success);
    CHECK(r_stale.n_eval == 0);
    CHECK(r_stale.retry_full_prompt);
    CHECK(r_stale.error_msg.find("changed since the last turn") != std::string::npos);
    CHECK(s->kv_epoch() == api_epoch);
}

TEST_CASE("Session: a full prompt past n_ctx leaves the resident KV and its epoch intact "
          "(opt-in: XLLAMA_TEST_MODEL)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 512;
    std::string error;
    auto s = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(s, error);
    const std::string turn = "<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n";
    REQUIRE(s->generate(greedy_turn(turn, true, true)).success);
    const uint64_t epoch = s->kv_epoch();

    std::string huge;
    for (int i = 0; i < 400; ++i)
        huge += "token " + std::to_string(i) + " ";
    const auto r = s->generate(greedy_turn(huge, false, false));
    CHECK_FALSE(r.success);
    CHECK(r.error_msg.find("prompt too long") != std::string::npos);
    CHECK_FALSE(r.retry_full_prompt);
    CHECK(s->kv_epoch() == epoch); // rejected before the #170a rewind

    // ...so the conversation still continues on its own KV.
    xllama::GenerateParams cont = greedy_turn(
        "<|im_end|>\n<|im_start|>user\nAgain.<|im_end|>\n<|im_start|>assistant\n", true, false);
    cont.expected_kv_epoch = epoch;
    const auto r_cont = s->generate(cont);
    CHECK_MESSAGE(r_cont.success, r_cont.error_msg);
}

TEST_CASE("Session: a KV file carries the prefix checkpoint, so an edited reply after a load "
          "re-prefills only the tail (opt-in: XLLAMA_TEST_MODEL)") {
    // Without the checkpoint trailer a hybrid model loaded from disk has no
    // checkpoint: the first divergence Clears and prefills everything.
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    const TestTmpDir tmp;
    const auto path = tmp.path / "ckpt-state.bin";
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 512;
    sp.n_threads = 2;
    std::string error;
    xllama::GenerateParams gp;
    gp.prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\nSay hello to the reader.<|im_end|>\n<|im_start|>assistant\n";
    gp.n_predict = 12;
    gp.temperature = 0;
    {
        auto source = xllama::Session::create(sp, &error);
        REQUIRE_MESSAGE(source, error);
        REQUIRE(source->generate(gp).success);
        REQUIRE_MESSAGE(source->save_state(path.string(), &error), error);
    }
    xllama::GenerateParams edited = gp;
    edited.prompt += "Edited assistant reply.<|im_end|>\n<|im_start|>user\nSay goodbye."
                     "<|im_end|>\n<|im_start|>assistant\n";
    auto restored = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(restored, error);
    REQUIRE_MESSAGE(restored->load_state(path.string(), &error), error);
    const auto actual = restored->generate(edited);
    REQUIRE_MESSAGE(actual.success, actual.error_msg);
    restored.reset();
    auto cold = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(cold, error);
    const auto expected = cold->generate(edited);
    REQUIRE_MESSAGE(expected.success, expected.error_msg);
    CHECK(actual.n_p_eval < expected.n_p_eval);
    CHECK(actual.output_text == expected.output_text);
}

TEST_CASE("Session: a shift with no turn boundary to evict fails fast instead of cutting a "
          "message (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 256;
    std::string error;
    auto s = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(s, error);
    // One long user turn with no terminator before the overflow: nothing whole
    // can be evicted.
    std::string user;
    for (int i = 0; i < 40; ++i)
        user += "word" + std::to_string(i) + " ";
    xllama::GenerateParams seed = greedy_turn("<|im_start|>user\n" + user, true, true);
    seed.turn_close = "<|im_end|>\n";
    REQUIRE(s->generate(seed).success);
    if (!s->can_context_shift())
        return;
    xllama::GenerateParams cont = greedy_turn(user + user + user, true, false);
    cont.turn_close = "<|im_end|>\n";
    cont.expected_kv_epoch = s->kv_epoch();
    const auto r = s->generate(cont);
    CHECK_FALSE(r.success);
    CHECK(r.n_eval == 0);
    CHECK(r.error_msg.find("context full") != std::string::npos);
    CHECK(r.retry_full_prompt);
}

// Measurement, not a gate: does a hybrid's recurrent state still carry a fact
// from a turn the #169 shift evicted? Attention-only models cannot (the cells
// are gone); a hybrid's conv/SSM state absorbed it before the eviction. The
// result is recorded in docs/sdk/session.md and context_shift.h.
TEST_CASE("Session: probe for evicted-turn recall after a context shift (opt-in: "
          "XLLAMA_TEST_MODEL, measurement)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 128; // small: the first turn must be evicted
    std::string error;
    auto s = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(s, error);
    const std::string sys = "<|im_start|>system\nYou are terse.<|im_end|>\n";
    const int n_keep = s->count_tokens(sys);
    auto turn = [&](const std::string& prompt, bool reset, int n_predict) {
        xllama::GenerateParams gp = greedy_turn(prompt, true, reset);
        gp.n_predict = n_predict;
        gp.n_keep = n_keep;
        gp.turn_close = "<|im_end|>\n";
        if (!reset)
            gp.expected_kv_epoch = s->kv_epoch();
        return s->generate(gp);
    };
    REQUIRE(turn(sys + "<|im_start|>user\nRemember this code word: PAPAYA.<|im_end|>\n"
                       "<|im_start|>assistant\n",
                 true, 8)
                .success);
    for (int i = 0; i < 14; ++i) {
        const auto r = turn("<|im_end|>\n<|im_start|>user\nName a random animal, one word."
                            "<|im_end|>\n<|im_start|>assistant\n",
                            false, 8);
        REQUIRE_MESSAGE(r.success, r.error_msg);
    }
    const auto probe =
        turn("<|im_end|>\n<|im_start|>user\nWhat was the code word I asked you to "
             "remember? Answer with the word only.<|im_end|>\n<|im_start|>assistant\n",
             false, 8);
    REQUIRE_MESSAGE(probe.success, probe.error_msg);
    const bool recalled = probe.output_text.find("PAPAYA") != std::string::npos ||
                          probe.output_text.find("Papaya") != std::string::npos ||
                          probe.output_text.find("papaya") != std::string::npos;
    const std::string verdict = recalled ? "YES" : "no";
    MESSAGE("evicted-turn recall: " << verdict << " — reply '" << probe.output_text << "'");
}

// Each turn occupies more than half the context and has one eviction boundary.
// The third turn therefore retains exactly the system prefix and that turn.
TEST_CASE("Session: repeated hybrid shifts match a cold continuation") {
    const char* model = std::getenv("XLLAMA_TEST_HYBRID_SHIFT_MODEL");
    if (!model)
        return;
    const std::string end = "<|im_end|>";
    const std::string prefix = "<|im_start|>system\nRepeat the most recent color." + end;
    for (bool snapshots : {false, true}) {
        xllama::SessionParams sp;
        sp.model_path = model;
        sp.n_ctx = 128;
        sp.n_threads = 2;
        sp.prefix_snapshots = snapshots;
        std::string error;
        auto warm = xllama::Session::create(sp, &error);
        REQUIRE_MESSAGE(warm, error);
        std::string last_turn;
        bool first = true;
        for (const std::string word : {" red", " blue", " green"}) {
            std::string turn = "\n<|im_start|>user\nSay the color:";
            while (warm->count_tokens(turn + end) < 80)
                turn += word;
            last_turn = turn + end;
            auto gp = greedy_turn(first ? prefix + last_turn : last_turn, true, first);
            gp.n_keep = warm->count_tokens(prefix);
            gp.turn_close = end;
            gp.n_predict = 0;
            const auto r = warm->generate(gp);
            REQUIRE_MESSAGE(r.success, r.error_msg);
            REQUIRE(warm->can_context_shift());
            first = false;
        }
        const auto probe = greedy_turn("\n<|im_start|>assistant\nThe color is", true, false);
        const auto shifted = warm->generate(probe);
        REQUIRE_MESSAGE(shifted.success, shifted.error_msg);
        REQUIRE(shifted.n_eval > 0);
        warm.reset();

        auto cold = xllama::Session::create(sp, &error);
        REQUIRE_MESSAGE(cold, error);
        auto replay = greedy_turn(prefix + last_turn, true, true);
        replay.n_predict = 0;
        REQUIRE(cold->generate(replay).success);
        const auto fresh = cold->generate(probe);
        REQUIRE_MESSAGE(fresh.success, fresh.error_msg);
        CHECK(shifted.n_eval == fresh.n_eval);
        CHECK(shifted.output_text == fresh.output_text);
        CHECK(shifted.termination == fresh.termination);
    }
}

// Private (anonymous) resident memory. The console reads weights into
// allocated buffers (no mmap, docs/uwp-constraints.md §1), so this, not VmRSS
// with the mapped GGUF pages, is the host figure that matches it.
static std::size_t anon_rss_mb() {
    FILE* fp = std::fopen("/proc/self/status", "r");
    if (!fp)
        return 0;
    char line[256];
    std::size_t kb = 0;
    while (std::fgets(line, sizeof(line), fp))
        if (std::strncmp(line, "RssAnon:", 8) == 0) {
            kb = static_cast<std::size_t>(std::strtoul(line + 8, nullptr, 10));
            break;
        }
    std::fclose(fp);
    return kb / 1024;
}

// Calibration for kSessionMemoryMarginMb: the dry run must cover the private
// memory a real load and first turn add. Records both numbers.
TEST_CASE("Session::estimate_memory covers the real load (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    for (int n_ctx : {2048, 8192}) {
        xllama::SessionParams sp;
        sp.model_path = model;
        sp.n_ctx = n_ctx;
        std::string error;
        const auto est = xllama::Session::estimate_memory(sp, &error);
        REQUIRE_MESSAGE(est, error);
        CHECK(est->host_model_mb > 0);
        CHECK(est->host_context_mb > 0);
        const std::size_t ws0 = anon_rss_mb();
        auto s = xllama::Session::create(sp, &error);
        REQUIRE_MESSAGE(s, error);
        REQUIRE(s->generate(greedy_turn("<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n",
                                        false, false))
                    .success);
        const std::size_t ws1 = anon_rss_mb();
        const std::size_t grown = ws1 > ws0 ? ws1 - ws0 : 0;
        MESSAGE("n_ctx " << n_ctx << ": estimate " << est->host_mb() << " MB (weights "
                         << est->host_model_mb << ", context " << est->host_context_mb
                         << ", compute " << est->host_compute_mb << "), private memory grew "
                         << grown << " MB");
        CHECK(grown <= est->host_mb() + xllama::kSessionMemoryMarginMb);
    }
}

TEST_CASE("Session::estimate_memory: a GGUF n_ctx above the trained context is capped there "
          "(opt-in: XLLAMA_TEST_MODEL)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    // Dry runs only (no_alloc): both requests are far above any catalogue
    // model's trained context, so both open at it and size the same KV (#570).
    // Without the cap the second would size twice the context of the first.
    std::size_t context_mb[2] = {};
    int i = 0;
    for (int n_ctx : {1 << 24, 1 << 25}) {
        xllama::SessionParams sp;
        sp.model_path = model;
        sp.n_ctx = n_ctx;
        std::string error;
        const auto est = xllama::Session::estimate_memory(sp, &error);
        REQUIRE_MESSAGE(est, error);
        context_mb[i++] = est->host_context_mb;
    }
    MESSAGE("context at the trained n_ctx: " << context_mb[0] << " MB");
    CHECK(context_mb[0] > 0);
    CHECK(context_mb[0] == context_mb[1]);
}

TEST_CASE("Session: an abort ends a prefill inside its batch, and the next turn is clean "
          "(opt-in: XLLAMA_TEST_MODEL)") {
    const char* model = std::getenv("XLLAMA_TEST_MODEL");
    if (!model)
        return;
    // One logical batch for the whole prompt: before #580 an abort was only seen
    // between n_batch chunks, so it waited for the full prefill here.
    xllama::SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = 4096;
    sp.n_batch = 4096;
    std::string error;
    auto s = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(s, error);

    // Two prompts of the same length that share no prefix: the aborted run must
    // prefill from scratch. Repeating the warm-up prompt would restore its KV or
    // hybrid prefix checkpoint and finish before the abort.
    const auto make_prompt = [](const char* noun) {
        std::string filler;
        for (int i = 0; i < 140; ++i)
            filler += std::string(noun) + " " + std::to_string(i) +
                      ": the archive lists a lantern, a compass and a copper signal near the "
                      "harbor. ";
        return "<|im_start|>user\n" + filler + "Reply OK.<|im_end|>\n<|im_start|>assistant\n";
    };
    const std::string warm_prompt = make_prompt("Entry");
    const std::string long_prompt = make_prompt("Record");

    const auto t_full0 = std::chrono::steady_clock::now();
    const auto full = s->generate(greedy_turn(warm_prompt, true, true));
    const double full_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_full0)
            .count();
    REQUIRE_MESSAGE(full.success, full.error_msg);
    REQUIRE(full.n_p_eval > 2048); // more than one ubatch, so the abort can land inside

    const uint64_t epoch_before = s->kv_epoch();
    std::atomic<bool> abort{false};
    auto gp = greedy_turn(long_prompt, true, true);
    gp.abort_flag = &abort;
    const double abort_after_ms = full_ms / 10;
    std::thread stopper([&abort, abort_after_ms] {
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(abort_after_ms));
        abort.store(true);
    });
    const auto t0 = std::chrono::steady_clock::now();
    const auto aborted = s->generate(gp);
    const double aborted_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stopper.join();
    MESSAGE("full prefill " << full_ms << " ms; aborted after " << abort_after_ms
                            << " ms, returned at " << aborted_ms << " ms");
    CHECK_FALSE(aborted.success);
    if (aborted.decode_rc == 2) { // llama.cpp observed Stop within an ubatch
        CHECK(aborted.termination == xllama::DecodeTermination::BackendAbort);
    } else { // between chunks
        CHECK(aborted.decode_rc == 0);
        CHECK(aborted.termination == xllama::DecodeTermination::Cancelled);
    }
    CHECK_FALSE(aborted.error_msg.empty());
    CHECK(aborted_ms < full_ms / 2);

    // The partial prefill was dropped and the KV epoch renewed: a continuation
    // written against the earlier context is refused...
    const std::string q = "<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n";
    CHECK(s->kv_epoch() != epoch_before);
    auto cont = greedy_turn("<|im_start|>user\nAnd?<|im_end|>\n", true, false);
    cont.expected_kv_epoch = epoch_before;
    CHECK_FALSE(s->generate(cont).success);
    // ...and the caller's full-prompt turn answers like a fresh session.
    const auto next = s->generate(greedy_turn(q, true, true));
    REQUIRE_MESSAGE(next.success, next.error_msg);
    auto fresh = xllama::Session::create(sp, &error);
    REQUIRE_MESSAGE(fresh, error);
    const auto ref = fresh->generate(greedy_turn(q, true, true));
    REQUIRE_MESSAGE(ref.success, ref.error_msg);
    CHECK(next.output_text == ref.output_text);
}

// #585: usage.completion_tokens_details.reasoning_tokens counts on_token
// pieces, so on_token must report one piece per generated token, and a reply
// cut off mid-thought must count every token as reasoning. Opt-in, needs a
// thinking GGUF (the case was seen on LFM2.5-8B-A1B):
//   XLLAMA_TEST_THINKING_MODEL=/path/to/LFM2.5-8B-A1B-Q4_K_M.gguf ./xllama-tests
TEST_CASE("Session: reasoning tokens of a reply cut off mid-thought "
          "(opt-in: XLLAMA_TEST_THINKING_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_THINKING_MODEL");
    if (!model_env)
        return;
    const xllama::ChatFormat fmt = xllama::chat_format_for(model_env);
    REQUIRE(fmt.strip_thinking_content);

    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 2048;
    std::string err;
    auto sess = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(sess, err);

    const auto run = [&](const std::string& user, int n_predict) {
        xllama::GenerateParams gp;
        gp.prompt = fmt.render_prompt("", {}, user);
        gp.stop_sequences = fmt.stop_sequences;
        gp.n_predict = n_predict;
        gp.temperature = 0.0f;
        int pieces = 0;
        xllama::ReasoningTokenCounter counter;
        gp.on_token = [&pieces, &counter](std::string_view piece) {
            ++pieces;
            counter.push(piece);
        };
        const auto r = sess->generate(gp);
        REQUIRE_MESSAGE(r.success, r.error_msg);
        CHECK(pieces == r.n_eval);
        return std::make_pair(r, counter.count(true));
    };

    // 16 tokens cannot finish the reasoning of a multi-step question.
    const auto [cut, cut_reasoning] =
        run("A train leaves at 9:40 and arrives at 13:05. How long is the trip? Explain.", 16);
    CHECK(cut.n_eval == 16);
    const xllama::ThinkingSplit cut_split = fmt.split_output(cut.output_text);
    CHECK_FALSE(cut_split.reasoning.empty());
    CHECK(cut_split.content.empty());
    CHECK(cut_reasoning == cut.n_eval);

    // Room to finish: the reasoning is part of the reply, not all of it.
    const auto [full, full_reasoning] = run("Say hello.", 512);
    const xllama::ThinkingSplit full_split = fmt.split_output(full.output_text);
    MESSAGE("short reply: " << full.n_eval << " tokens, " << full_reasoning << " reasoning");
    if (!full_split.content.empty() && !full_split.reasoning.empty()) {
        CHECK(full_reasoning > 0);
        CHECK(full_reasoning < full.n_eval);
    }
}

// #595: usage.prompt_tokens_details.cached_tokens is n_prompt - n_p_eval. An
// append-only client (the LAN API's tool path: a full prompt every turn,
// reuse_kv false) must find the previous turn's prompt and reply already in
// the KV, so most of each new prompt is cached. Opt-in, needs a real GGUF:
//   XLLAMA_TEST_MODEL=/path/to/model.gguf ./xllama-tests
TEST_CASE("Session: an append-only conversation reuses the previous turn as a prefix "
          "(opt-in: XLLAMA_TEST_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env)
        return;
    const xllama::ChatFormat fmt = xllama::chat_format_for(model_env);
    xllama::SessionParams sp;
    sp.model_path = model_env;
    sp.n_ctx = 2048;
    std::string err;
    auto sess = xllama::Session::create(sp, &err);
    REQUIRE_MESSAGE(sess, err);

    std::vector<xllama::ChatTurn> history;
    const char* users[] = {"Name three rivers in Europe.", "Which of them is the longest?",
                           "And which flows through Vienna?"};
    for (const char* user : users) {
        xllama::GenerateParams gp;
        gp.prompt = fmt.render_prompt("You are terse.", history, user);
        gp.stop_sequences = fmt.stop_sequences;
        gp.n_predict = 24;
        gp.temperature = 0.0f;
        const auto r = sess->generate(gp);
        REQUIRE_MESSAGE(r.success, r.error_msg);
        const int cached = r.n_prompt - r.n_p_eval;
        MESSAGE("turn " << history.size() + 1 << ": prompt " << r.n_prompt << ", prefilled "
                        << r.n_p_eval << ", cached " << cached);
        CHECK(cached >= 0);
        if (!history.empty()) {
            // The previous prompt is a strict prefix of this one: at most the
            // reply's re-rendered tail and the new turn prefill. A hybrid cache
            // restores its checkpoint a few tokens before the previous end.
            CHECK(cached > r.n_prompt / 2);
        }
        history.push_back({user, fmt.postprocess_output(r.output_text)});
    }
}

TEST_CASE("Session: a zero-token engine failure never requests a full-prompt retry") {
    xllama::InferenceResult result;
    result.error_msg = "injected backend failure";
    CHECK_FALSE(result.retry_full_prompt);
    CHECK_FALSE(result.completed_reply(false));
    result.output_text = "already displayed";
    CHECK_FALSE(result.completed_reply(false));
    result.success = true;
    CHECK_FALSE(result.completed_reply(true));
    CHECK(result.completed_reply(false));
    result.termination = xllama::DecodeTermination::EndOfGeneration;
    CHECK(result.completed_reply(true)); // Cancel raced with an already finished turn.
    result.success = false;
    result.termination = xllama::DecodeTermination::Unspecified;
    CHECK_FALSE(result.user_cancelled(true)); // An ORT exception.

    result.termination = xllama::DecodeTermination::BackendAbort;
    CHECK(result.user_cancelled(true));
    CHECK_FALSE(result.user_cancelled(false));
    result.termination = xllama::DecodeTermination::BackendFailure;
    CHECK_FALSE(result.user_cancelled(true));
    result.termination = xllama::DecodeTermination::Stalled;
    result.stalled = true;
    CHECK_FALSE(result.user_cancelled(true));
}

TEST_CASE("Session: only preflight refusal authorizes replay (opt-in model)") {
    const char* path = std::getenv("XLLAMA_TEST_DECODE_FAULT_MODEL");
    if (!path)
        path = std::getenv("XLLAMA_TEST_MODEL");
    if (!path)
        return;
    xllama::SessionParams params;
    params.model_path = path;
    params.n_ctx = 128;
    params.n_threads = 1;
    std::string error;
    auto session = xllama::Session::create(params, &error);
    REQUIRE_MESSAGE(session, error);

    REQUIRE(session->generate(greedy_turn("abcd", true, true)).success);
    const auto epoch = session->kv_epoch();
    auto stale = greedy_turn("mf", true, false);
    stale.expected_kv_epoch = epoch + 1;
    const auto refused = session->generate(stale);
    REQUIRE_FALSE(refused.success);
    CHECK(refused.retry_full_prompt);
    CHECK(refused.n_eval == 0);
    CHECK(session->kv_epoch() == epoch);

    std::string prompt;
    for (int i = 0; i < 512; ++i)
        prompt += "abcdefghijklmnop";
    REQUIRE(session->count_tokens(prompt) > session->context_length());
    const auto oversized = session->generate(greedy_turn(prompt, false, false));
    REQUIRE_FALSE(oversized.success);
    CHECK(oversized.n_eval == 0);
    CHECK_FALSE(oversized.retry_full_prompt);
    const auto delta = session->generate(greedy_turn(prompt, true, false));
    REQUIRE_FALSE(delta.success);
    CHECK(delta.retry_full_prompt);
    stale.expected_kv_epoch = epoch;
    CHECK(session->generate(stale).success);
}
