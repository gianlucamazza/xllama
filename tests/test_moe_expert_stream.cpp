// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Native CPU expert streaming (#480) against the resident model on generated
// lfm2moe GGUF fixtures: same checkpoint, tokens, context and threads, compared
// row by row, bit for bit (the strict same-kernel diagnostic of the parity plan).
// Built only with XLLAMA_ENABLE_MOE_STREAMING.

#include <doctest/doctest.h>

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "test_tmpdir.h"
#include "xllama/llama_batch.h"
#include "xllama/moe_expert_stream.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

constexpr int kEmbd = 256; // a K-quant row is 256 wide
constexpr int kFfn = 256;
constexpr int kFfnExp = 256;
constexpr int kExperts = 8;
constexpr int kUsed = 2;
constexpr int kVocab = 64;
constexpr int kLayers = 3; // conv + dense, attention + MoE, conv + MoE
constexpr int kHeads = 4;
constexpr int kHeadsKv = 2;

struct FixtureTypes {
    ggml_type gate, up, down; // layer 1 routed experts; layer 2 is always F32
};

class Writer {
  public:
    Writer() : gguf_(gguf_init_empty()) {
        ggml_init_params params{};
        params.mem_size = 64u << 20;
        ctx_.reset(ggml_init(params));
        REQUIRE(gguf_ != nullptr);
        REQUIRE(ctx_ != nullptr);
    }

    gguf_context* gguf() {
        return gguf_.get();
    }

    void add(const std::string& name, ggml_type type, std::initializer_list<int64_t> shape,
             float scale) {
        int64_t ne[4] = {1, 1, 1, 1};
        int dims = 0;
        for (const auto n : shape)
            ne[dims++] = n;
        ggml_tensor* t = ggml_new_tensor(ctx_.get(), type, dims, ne);
        ggml_set_name(t, name.c_str());
        std::vector<float> values(static_cast<size_t>(ggml_nelements(t)));
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (auto& v : values)
            v = dist(rng_);
        if (type == GGML_TYPE_F32) {
            std::memcpy(t->data, values.data(), ggml_nbytes(t));
        } else {
            const int64_t rows = ggml_nelements(t) / ne[0];
            REQUIRE(ggml_quantize_chunk(type, values.data(), t->data, 0, rows, ne[0], nullptr) ==
                    ggml_nbytes(t));
        }
        gguf_add_tensor(gguf_.get(), t);
    }

    void write(const std::filesystem::path& path) {
        REQUIRE(gguf_write_to_file(gguf_.get(), path.c_str(), false));
    }

  private:
    gguf_context_ptr gguf_;
    ggml_context_ptr ctx_;
    std::mt19937 rng_{480};
};

void write_fixture(const std::filesystem::path& path, const char* arch, FixtureTypes types) {
    Writer w;
    auto* g = w.gguf();
    const std::string a = arch;
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_str(g, "general.name", "xllama MoE streaming fixture (synthetic weights)");
    gguf_set_val_u32(g, (a + ".context_length").c_str(), 128);
    gguf_set_val_u32(g, (a + ".embedding_length").c_str(), kEmbd);
    gguf_set_val_u32(g, (a + ".block_count").c_str(), kLayers);
    gguf_set_val_u32(g, (a + ".feed_forward_length").c_str(), kFfn);
    gguf_set_val_u32(g, (a + ".expert_feed_forward_length").c_str(), kFfnExp);
    gguf_set_val_u32(g, (a + ".expert_count").c_str(), kExperts);
    gguf_set_val_u32(g, (a + ".expert_used_count").c_str(), kUsed);
    gguf_set_val_u32(g, (a + ".expert_gating_func").c_str(), 2); // sigmoid
    gguf_set_val_u32(g, (a + ".leading_dense_block_count").c_str(), 1);
    gguf_set_val_u32(g, (a + ".shortconv.l_cache").c_str(), 3);
    gguf_set_val_f32(g, (a + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_f32(g, (a + ".rope.freq_base").c_str(), 1000000.0f);
    const int32_t heads[kLayers] = {kHeads, kHeads, kHeads};
    const int32_t heads_kv[kLayers] = {0, kHeadsKv, 0}; // 0: a shortconv layer
    gguf_set_arr_data(g, (a + ".attention.head_count").c_str(), GGUF_TYPE_INT32, heads, kLayers);
    gguf_set_arr_data(g, (a + ".attention.head_count_kv").c_str(), GGUF_TYPE_INT32, heads_kv,
                      kLayers);
    gguf_set_val_u32(g, (a + ".vocab_size").c_str(), kVocab);

    std::vector<std::string> tokens;
    std::vector<const char*> token_ptrs;
    std::vector<float> scores;
    std::vector<int32_t> types_arr;
    for (int i = 0; i < kVocab; ++i) {
        tokens.push_back(i == 0   ? "<unk>"
                         : i == 1 ? "<s>"
                         : i == 2 ? "</s>"
                                  : "t" + std::to_string(i));
        scores.push_back(0.0f);
        types_arr.push_back(i == 0 ? 2 : i < 3 ? 3 : 1);
    }
    for (const auto& t : tokens)
        token_ptrs.push_back(t.c_str());
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types_arr.data(),
                      types_arr.size());
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);

    const float s = 1.0f / std::sqrt(static_cast<float>(kEmbd));
    w.add("token_embd.weight", GGML_TYPE_F32, {kEmbd, kVocab}, 1.0f);
    w.add("token_embd_norm.weight", GGML_TYPE_F32, {kEmbd}, 1.0f);
    w.add("output.weight", GGML_TYPE_F32, {kEmbd, kVocab}, s);
    const int head_dim = kEmbd / kHeads;
    for (int il = 0; il < kLayers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        w.add(b + "attn_norm.weight", GGML_TYPE_F32, {kEmbd}, 1.0f);
        w.add(b + "ffn_norm.weight", GGML_TYPE_F32, {kEmbd}, 1.0f);
        if (heads_kv[il] == 0) {
            w.add(b + "shortconv.conv.weight", GGML_TYPE_F32, {3, kEmbd}, 0.5f);
            w.add(b + "shortconv.in_proj.weight", GGML_TYPE_F32, {kEmbd, 3 * kEmbd}, s);
            w.add(b + "shortconv.out_proj.weight", GGML_TYPE_F32, {kEmbd, kEmbd}, s);
        } else {
            w.add(b + "attn_q_norm.weight", GGML_TYPE_F32, {head_dim}, 1.0f);
            w.add(b + "attn_k_norm.weight", GGML_TYPE_F32, {head_dim}, 1.0f);
            w.add(b + "attn_q.weight", GGML_TYPE_F32, {kEmbd, kEmbd}, s);
            w.add(b + "attn_k.weight", GGML_TYPE_F32, {kEmbd, kHeadsKv * head_dim}, s);
            w.add(b + "attn_v.weight", GGML_TYPE_F32, {kEmbd, kHeadsKv * head_dim}, s);
            w.add(b + "attn_output.weight", GGML_TYPE_F32, {kEmbd, kEmbd}, s);
        }
        if (il == 0) {
            w.add(b + "ffn_gate.weight", GGML_TYPE_F32, {kEmbd, kFfn}, s);
            w.add(b + "ffn_up.weight", GGML_TYPE_F32, {kEmbd, kFfn}, s);
            w.add(b + "ffn_down.weight", GGML_TYPE_F32, {kFfn, kEmbd}, s);
            continue;
        }
        const bool quant = il == 1;
        w.add(b + "ffn_gate_inp.weight", GGML_TYPE_F32, {kEmbd, kExperts}, 1.0f);
        w.add(b + "exp_probs_b.bias", GGML_TYPE_F32, {kExperts}, 0.1f);
        w.add(b + "ffn_gate_exps.weight", quant ? types.gate : GGML_TYPE_F32,
              {kEmbd, kFfnExp, kExperts}, s);
        w.add(b + "ffn_up_exps.weight", quant ? types.up : GGML_TYPE_F32,
              {kEmbd, kFfnExp, kExperts}, s);
        w.add(b + "ffn_down_exps.weight", quant ? types.down : GGML_TYPE_F32,
              {kFfnExp, kEmbd, kExperts}, 1.0f / std::sqrt(static_cast<float>(kFfnExp)));
    }
    w.write(path);
}

constexpr FixtureTypes kMixed{GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K};

struct ModelDeleter {
    void operator()(llama_model* m) const {
        llama_model_free(m);
    }
};
struct ContextDeleter {
    void operator()(llama_context* c) const {
        llama_free(c);
    }
};
using ModelPtr = std::unique_ptr<llama_model, ModelDeleter>;
using ContextPtr = std::unique_ptr<llama_context, ContextDeleter>;

void quiet_logs() {
    static bool once = [] {
        llama_backend_init();
        llama_log_set(
            [](ggml_log_level level, const char* text, void*) {
                if (level == GGML_LOG_LEVEL_ERROR)
                    std::fputs(text, stderr);
            },
            nullptr);
        return true;
    }();
    (void)once;
}

ModelPtr load(const std::filesystem::path& path, const xllama::MoeExpertStream* stream) {
    quiet_logs();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE; // the console loads without mmap (uwp-constraints §1)
    mparams.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mparams.use_extra_bufts = false; // no repacked kernels: both arms run the same CPU kernels
    if (stream)
        mparams.tensor_buft_overrides = stream->tensor_overrides();
    return ModelPtr(llama_model_load_from_file(path.c_str(), mparams));
}

ContextPtr context(llama_model* model, int threads) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = 64;
    cparams.n_ubatch = 64;
    cparams.n_seq_max = 1;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.no_perf = true;
    return ContextPtr(llama_init_from_model(model, cparams));
}

std::vector<llama_token> prompt_tokens() {
    std::vector<llama_token> ids{1};
    for (int i = 0; i < 39; ++i)
        ids.push_back(3 + (i * 17 + 5) % (kVocab - 3));
    return ids;
}
const std::vector<llama_token> kForced{7, 40, 21, 63};

using Rows = std::vector<std::vector<float>>;

// Prefill rows at every prompt position, then one row after each teacher-forced
// token. Returns the first llama_process status that is not 0.
int run(llama_context* ctx, Rows& rows) {
    const auto prompt = prompt_tokens();
    const auto every_row = [](int) { return true; };
    const auto n_prompt = static_cast<int32_t>(prompt.size());
    xllama::LlamaBatchExtPtr batch(llama_batch_ext_init(ctx));
    REQUIRE(batch);
    REQUIRE(xllama::batch_add_tokens(batch.get(), prompt.data(), n_prompt, 0, every_row));
    int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (status == 0) {
        for (int32_t i = 0; i < n_prompt; ++i) {
            const float* row = llama_get_logits_ith(ctx, i);
            rows.emplace_back(row, row + kVocab);
        }
        llama_pos pos = static_cast<llama_pos>(prompt.size());
        for (const auto token : kForced) {
            llama_batch_ext_clear(batch.get());
            REQUIRE(xllama::batch_add_tokens(batch.get(), &token, 1, pos++, every_row));
            status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (status != 0)
                break;
            const float* row = llama_get_logits_ith(ctx, 0);
            rows.emplace_back(row, row + kVocab);
        }
    }
    return status;
}

Rows resident_rows(const std::filesystem::path& path, int threads) {
    auto model = load(path, nullptr);
    REQUIRE(model != nullptr);
    auto ctx = context(model.get(), threads);
    REQUIRE(ctx != nullptr);
    Rows rows;
    REQUIRE(run(ctx.get(), rows) == 0);
    return rows;
}

void require_bitwise_equal(const Rows& resident, const Rows& streamed) {
    REQUIRE(streamed.size() == resident.size());
    size_t differing = 0;
    for (size_t r = 0; r < resident.size(); ++r) {
        for (int v = 0; v < kVocab; ++v)
            REQUIRE(std::isfinite(resident[r][v]));
        if (std::memcmp(resident[r].data(), streamed[r].data(), kVocab * sizeof(float)) != 0)
            ++differing;
    }
    CHECK(differing == 0);
}

xllama::MoeExpertStreamOptions slots(size_t n) {
    xllama::MoeExpertStreamOptions o;
    o.slots = n;
    return o;
}

} // namespace

TEST_CASE("moe expert stream: streamed logits equal the resident model bit for bit") {
    TestTmpDir dir;
    const auto path = dir.path / "lfm2moe-fixture.gguf";
    write_fixture(path, "lfm2moe", kMixed);

    for (const int threads : {1, 4}) {
        const Rows resident = resident_rows(path, threads);
        // The rows differ across positions: the fixture routes, it is not constant.
        REQUIRE(resident.size() == prompt_tokens().size() + kForced.size());
        CHECK(std::memcmp(resident[1].data(), resident[2].data(), kVocab * sizeof(float)) != 0);

        // 1 slot: every expert change is a read; 6 tensors x 8 experts: everything fits.
        for (const size_t n : {size_t{1}, size_t{2}, size_t{6 * kExperts}}) {
            INFO("threads=" << threads << ", slots=" << n);
            auto stream = xllama::MoeExpertStream::open(path.string(), slots(n));
            CHECK(stream->plan().arch == "lfm2moe");
            CHECK(stream->plan().routed_tensors == 6);
            auto model = load(path, stream.get());
            REQUIRE(model != nullptr);
            stream->check_bound();
            auto ctx = context(model.get(), threads);
            REQUIRE(ctx != nullptr);
            Rows rows;
            REQUIRE(run(ctx.get(), rows) == 0);
            CHECK(stream->error().empty());
            require_bitwise_equal(resident, rows);

            const auto& c = stream->counters();
            CHECK(c.requests > 0);
            CHECK(c.logical_read_bytes > 0);
            if (n == 1)
                CHECK(c.hits < c.requests);
            if (n == 6 * kExperts)
                CHECK(c.evictions == 0);
            ctx.reset();
            model.reset();
        }
    }
}

TEST_CASE("moe expert stream: only the routed tensors leave the resident load") {
    TestTmpDir dir;
    const auto path = dir.path / "lfm2moe-fixture.gguf";
    write_fixture(path, "lfm2moe", kMixed);
    auto stream = xllama::MoeExpertStream::open(path.string(), slots(2));
    const auto& plan = stream->plan();
    // Layer 1: Q4_K gate/up and Q6_K down; layer 2: F32.
    const uint64_t q4k = ggml_row_size(GGML_TYPE_Q4_K, kEmbd) * kFfnExp * kExperts;
    const uint64_t q6k = ggml_row_size(GGML_TYPE_Q6_K, kFfnExp) * kEmbd * kExperts;
    const uint64_t f32 = uint64_t{4} * kEmbd * kFfnExp * kExperts;
    CHECK(plan.routed_bytes == 2 * q4k + q6k + 3 * f32);
    CHECK(plan.slot_bytes == uint64_t{4} * kEmbd * kFfnExp);
    CHECK(plan.cache_bytes == xllama::MoeExpertCache::required_bytes(6, 2, plan.slot_bytes));

    // The loader skips the routed tensors but still counts them, so it finalizes
    // and reports completion.
    float progress = 0.0f;
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mparams.use_extra_bufts = false;
    mparams.tensor_buft_overrides = stream->tensor_overrides();
    mparams.progress_callback = [](float p, void* ud) {
        *static_cast<float*>(ud) = p;
        return true;
    };
    mparams.progress_callback_user_data = &progress;
    quiet_logs();
    ModelPtr model(llama_model_load_from_file(path.c_str(), mparams));
    REQUIRE(model != nullptr);
    CHECK(progress == 1.0f);
    stream->check_bound();
    // Loading read no expert: only decode reads them, through the cache.
    CHECK(stream->counters().logical_read_bytes == 0);
    CHECK(stream->counters().requests == 0);
}

TEST_CASE("moe expert stream: a failed or cancelled read fails the decode, then recovers") {
    TestTmpDir dir;
    const auto path = dir.path / "lfm2moe-fixture.gguf";
    write_fixture(path, "lfm2moe", kMixed);
    const Rows resident = resident_rows(path, 4);

    auto stream = xllama::MoeExpertStream::open(path.string(), slots(2));
    auto model = load(path, stream.get());
    REQUIRE(model != nullptr);
    stream->check_bound();

    SUBCASE("cancelled") {
        std::atomic_bool stop{true};
        stream->set_stop(&stop);
        auto ctx = context(model.get(), 4);
        Rows rows;
        SUBCASE("alone") {}
        SUBCASE("with the context's abort callback") {
            // A cancellation that fires on the failed node must not turn the
            // failure into an abort (status 2).
            llama_set_abort_callback(
                ctx.get(),
                [](void* ud) {
                    return !static_cast<xllama::MoeExpertStream*>(ud)->error().empty();
                },
                stream.get());
        }
        CHECK(run(ctx.get(), rows) == -3);
        CHECK(stream->error().find("cancelled") != std::string::npos);
        CHECK(rows.empty());

        // A fresh context on the same model and cache produces the resident rows.
        stop = false;
        ctx = context(model.get(), 4);
        rows.clear();
        REQUIRE(run(ctx.get(), rows) == 0);
        require_bitwise_equal(resident, rows);
    }
    SUBCASE("short read") {
        // The file loses its last tensor (layer 2 F32 down experts) after admission:
        // every expert of it is now short.
        const auto bytes = std::filesystem::file_size(path);
        std::filesystem::resize_file(path, bytes - uint64_t{4} * kFfnExp * kEmbd * kExperts);
        auto ctx = context(model.get(), 4);
        Rows rows;
        CHECK(run(ctx.get(), rows) == -3);
        CHECK(stream->error().find("incomplete") != std::string::npos);
    }
}

TEST_CASE("moe expert stream: refusals happen at open, before cache allocation") {
    TestTmpDir dir;

    SUBCASE("unsupported architecture") {
        const auto path = dir.path / "dense.gguf";
        write_fixture(path, "lfm2", kMixed); // lfm2 is not in the routing table
        CHECK_THROWS_WITH_AS(xllama::MoeExpertStream::open(path.string(), slots(2)),
                             doctest::Contains("not supported for streaming"), std::runtime_error);
    }
    SUBCASE("unsupported expert type") {
        const auto path = dir.path / "q8.gguf";
        write_fixture(path, "lfm2moe", {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K});
        CHECK_THROWS_WITH_AS(xllama::MoeExpertStream::open(path.string(), slots(2)),
                             doctest::Contains("q8_0"), std::runtime_error);
    }
    SUBCASE("budget") {
        const auto path = dir.path / "budget.gguf";
        write_fixture(path, "lfm2moe", kMixed);
        auto o = slots(2);
        o.budget_bytes = 1024;
        CHECK_THROWS_WITH_AS(xllama::MoeExpertStream::open(path.string(), o),
                             doctest::Contains("above the budget"), std::runtime_error);
    }
    SUBCASE("architecture of the wrong type") {
        const auto path = dir.path / "arch-u32.gguf";
        gguf_context* g = gguf_init_empty();
        gguf_set_val_u32(g, "general.architecture", 7);
        REQUIRE(gguf_write_to_file(g, path.string().c_str(), true));
        gguf_free(g);
        CHECK_THROWS_WITH_AS(xllama::MoeExpertStream::open(path.string(), slots(2)),
                             doctest::Contains("not a string"), std::runtime_error);
    }
    SUBCASE("missing file") {
        CHECK_THROWS_AS(xllama::MoeExpertStream::open((dir.path / "none.gguf").string(), slots(2)),
                        std::runtime_error);
    }
}

TEST_CASE("moe expert stream: process budget and app quota apply before cache allocation") {
    TestTmpDir dir;
    const auto path = dir.path / "admission.gguf";
    write_fixture(path, "lfm2moe", kMixed);
    auto o = slots(2);
    const auto plan = xllama::MoeExpertStream::open(path.string(), o)->plan();
    CHECK_FALSE(plan.projected_bytes.has_value());
    REQUIRE(plan.non_routed_bytes > 0);
    // This fixture has no padding between tensors or after its final tensor.
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    REQUIRE(header != nullptr);
    CHECK(plan.non_routed_bytes + plan.routed_bytes ==
          std::filesystem::file_size(path) - gguf_get_data_offset(header.get()));

    auto& m = o.memory.emplace();
    m.in_use = 100;
    m.resident_weights = plan.non_routed_bytes + 11;
    m.context = 23;
    m.workspace = 37;
    m.output = 41;
    m.metadata = 53;
    m.staging = 67;
    m.reserve = 79;
    const uint64_t exact = plan.non_routed_bytes + plan.cache_bytes + 411;
    m.process_budget = m.app_quota = exact;
    const auto open = [&](const xllama::MoeExpertStreamOptions& request) {
        return xllama::MoeExpertStream::open(path.string(), request);
    };
    {
        auto stream = open(o);
        CHECK(stream->plan().projected_bytes == exact);
        CHECK(stream->counters().requests == 0);
    }

    auto pressured = o;
    --pressured.memory->app_quota;
    CHECK_THROWS_WITH_AS(open(pressured), doctest::Contains("app quota"), std::runtime_error);
    auto capped = o;
    --capped.memory->process_budget;
    CHECK_THROWS_WITH_AS(open(capped), doctest::Contains("process budget"), std::runtime_error);
    auto larger = o;
    larger.slots = 3;
    CHECK_THROWS_WITH_AS(open(larger), doctest::Contains("process budget"), std::runtime_error);
    auto limited = o;
    limited.budget_bytes = plan.cache_bytes - 1;
    CHECK_THROWS_WITH_AS(open(limited), doctest::Contains("above the budget"), std::runtime_error);

    for (auto* field : {&m.in_use, &m.resident_weights, &m.context, &m.workspace, &m.output,
                        &m.metadata, &m.reserve, &m.process_budget, &m.app_quota}) {
        const auto saved = *field;
        *field = 0;
        CHECK_THROWS_WITH_AS(open(o), doctest::Contains("incomplete"), std::runtime_error);
        *field = saved;
    }
    auto direct = o;
    direct.memory->staging = 0; // synchronous reads into the arena
    CHECK(open(direct)->plan().projected_bytes == exact - 67);
    auto understated = o;
    understated.memory->resident_weights = plan.non_routed_bytes - 1;
    CHECK_THROWS_WITH_AS(open(understated), doctest::Contains("non-routed"), std::runtime_error);
    m.in_use = m.process_budget = m.app_quota = UINT64_MAX;
    CHECK_THROWS_WITH_AS(open(o), doctest::Contains("overflow"), std::overflow_error);
}

TEST_CASE("moe expert stream: the held source survives replacement of the original path") {
    struct BorrowedReader final : xllama::MoeExpertReader {
        explicit BorrowedReader(FILE* file) : fd(fileno(file)) {}
        size_t read(uint64_t offset, unsigned char* dst, size_t bytes) override {
            const auto n = ::pread(fd, dst, bytes, static_cast<off_t>(offset));
            if (n < 0)
                throw std::runtime_error("pread failed");
            ++reads;
            return static_cast<size_t>(n);
        }
        int fd;
        size_t reads = 0;
    };

    TestTmpDir dir;
    const auto path = dir.path / "held.gguf";
    write_fixture(path, "lfm2moe", kMixed);
    const auto expected = resident_rows(path, 1);
    const auto bytes = std::filesystem::file_size(path);
    const auto open_file = [&](const char* mode) {
        FILE* raw = std::fopen(path.c_str(), mode);
        if (!raw)
            throw std::runtime_error("cannot open held test fixture");
        return std::shared_ptr<FILE>(raw, std::fclose);
    };
    auto file = open_file("rb");
    auto reader = std::make_shared<BorrowedReader>(file.get());
    REQUIRE(std::filesystem::remove(path));
    CHECK_THROWS_AS(open_file("rb"), std::runtime_error);
    {
        auto replacement = open_file("wb");
        REQUIRE(std::fputs("different file", replacement.get()) >= 0);
    }

    REQUIRE(std::fseek(file.get(), 7, SEEK_SET) == 0);
    using Stream = xllama::MoeExpertStream;
    CHECK_THROWS_AS(Stream::open_held({}, reader, bytes, slots(2)), std::invalid_argument);
    CHECK_THROWS_AS(Stream::open_held(file, {}, bytes, slots(2)), std::invalid_argument);
    CHECK_THROWS_AS(Stream::open_held(file, reader, bytes - 1, slots(2)), std::runtime_error);
    auto incomplete = slots(2);
    incomplete.memory.emplace();
    CHECK_THROWS_WITH_AS(Stream::open_held(file, reader, bytes, incomplete),
                         "incomplete streamed CPU memory projection", std::runtime_error);
    auto stream = xllama::MoeExpertStream::open_held(file, reader, bytes, slots(2));
    REQUIRE(stream != nullptr);
    CHECK(stream->plan().routed_tensors == 6);
    REQUIRE(std::fseek(file.get(), 11, SEEK_SET) == 0);
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    params.use_extra_bufts = false;
    CHECK_THROWS_AS(stream->load_held_model(params), std::invalid_argument);
    params.tensor_buft_overrides = stream->tensor_overrides();
    auto incompatible = params;
    incompatible.n_gpu_layers = 1;
    CHECK_THROWS_AS(stream->load_held_model(incompatible), std::invalid_argument);
    incompatible = params;
    incompatible.use_extra_bufts = true;
    CHECK_THROWS_AS(stream->load_held_model(incompatible), std::invalid_argument);
    std::weak_ptr<FILE> owner = file;
    file.reset();
    REQUIRE_FALSE(owner.expired());
    ModelPtr model(stream->load_held_model(params));
    REQUIRE(model != nullptr);
    stream->check_bound();
    CHECK(reader->reads == 0);
    auto ctx = context(model.get(), 1);
    REQUIRE(ctx != nullptr);
    Rows rows;
    REQUIRE(run(ctx.get(), rows) == 0);
    CHECK(reader->reads > 0);
    CHECK(stream->error().empty());
    require_bitwise_equal(expected, rows);
    ctx.reset();
    model.reset();
    stream.reset();
    CHECK(owner.expired());
}
