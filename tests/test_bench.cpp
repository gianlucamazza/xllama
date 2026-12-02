// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "test_tmpdir.h"
#include <doctest/doctest.h>

#include "xllama/benchmark_identity.h"
#include "xllama/chat_prompt.h"
#include "xllama/inference.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// The bench CSV is parsed positionally by scripts/bench-xbox-ort.sh ($3 backend,
// $7 decode_tok_s) and by column name elsewhere, so both the field order and the
// arity are a contract. Split rather than substring-match: find() would still
// pass if a column were inserted or shifted somewhere else in the row.
static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i = 0; i <= line.size(); ++i) {
        if (i == line.size() || line[i] == ',') {
            out.push_back(line.substr(start, i - start));
            start = i + 1;
        }
    }
    return out;
}

static const char* kExpectedHeader = "model,quant,backend,n_ctx,n_threads,prompt_tok_s,"
                                     "decode_tok_s,peak_ws_mb,load_ms,gpu_mem_mb,gpu_budget_mb,"
                                     "n_prompt_tok,n_gen_tok,max_length,host,date,run_index,"
                                     "prefill_ms,ttft_ms,itl_p50_ms,itl_p95_ms,itl_p99_ms,"
                                     "d3d12_prefill_dispatches,d3d12_prefill_submissions,"
                                     "d3d12_decode_dispatches,d3d12_decode_submissions";

static xllama::InferenceParams make_params() {
    xllama::InferenceParams p;
    p.model_path = "test-model.gguf";
    p.n_predict = 128;
    p.n_ctx = 2048;
    p.n_threads = 4;
    return p;
}

TEST_CASE("Bench CSV writer: basic output") {
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    auto params = make_params();

    xllama::InferenceResult res;
    res.success = true;
    res.t_load_ms = 1000.0;
    res.t_p_eval_ms = 500.0;
    res.t_eval_ms = 2000.0;
    res.n_p_eval = 10;
    res.n_eval = 20;
    res.peak_ws_mb = 512;

    xllama::write_bench_csv(params, res, "linux-test");

    // Read back the generated CSV
    std::string csv_path = xllama::resolve_local_path("bench-result.csv");
    std::ifstream ifs(csv_path);
    REQUIRE(ifs.is_open());

    std::string header;
    std::getline(ifs, header);
    CHECK(header == kExpectedHeader);

    std::string row;
    std::getline(ifs, row);
    const std::vector<std::string> f = split_csv(row);
    REQUIRE(f.size() == split_csv(kExpectedHeader).size());
    CHECK(f[0] == "test-model");
    // "test-model.gguf" carries no quant token, and an unrecognised quant is
    // reported as such rather than guessed — see the quant test below.
    CHECK(f[1] == "unknown");
    CHECK(f[2] == "cpu");
    CHECK(f[3] == "2048");
    CHECK(f[4] == "4");
    CHECK(f[7] == "512");  // peak_ws_mb
    CHECK(f[8] == "1000"); // load_ms
    CHECK(f[9] == "0");    // gpu_mem_mb
    CHECK(f[10] == "0");   // gpu_budget_mb
    // n_prompt_tok must carry res.n_p_eval (10 here): without the real prefill
    // token count a row cannot be compared against one taken at another length.
    CHECK(f[11] == "10"); // n_prompt_tok = res.n_p_eval
    CHECK(f[12] == "20"); // n_gen_tok  = res.n_eval
    CHECK(f[13] == "0");  // max_length — unset on this result (GGUF path)
    CHECK(f[14] == "linux-test");
    CHECK(f[16] == "0");     // run_index — unset params default to 0 (single-run)
    CHECK(f[17] == "500.0"); // prefill_ms
    CHECK(f[18] == "0.0");   // ttft_ms — no first-token timing supplied
    // No token instants: the ITL cells are empty, not a fake zero.
    CHECK(f[19].empty());
    CHECK(f[20].empty());
    CHECK(f[21].empty());
    // D3D12 did not run: the four counter cells are empty, not zero (#833).
    for (size_t i = 22; i < 26; ++i)
        CHECK(f[i].empty());

    // Clean up
    std::remove(csv_path.c_str());
    std::string done_path = xllama::resolve_local_path("bench-result.csv.done");
    std::remove(done_path.c_str());
}

TEST_CASE("Bench CSV writer: quant from GGUF filename") {
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    auto write_and_read_quant = [](const std::string& model_path) -> std::string {
        xllama::InferenceParams p;
        p.model_path = model_path;
        p.n_predict = 1;
        p.n_ctx = 512;
        p.n_threads = 2;
        xllama::InferenceResult res;
        res.success = true;
        res.t_load_ms = 1;
        res.t_p_eval_ms = 1;
        res.t_eval_ms = 1;
        res.n_p_eval = 1;
        res.n_eval = 1;
        res.peak_ws_mb = 1;
        xllama::write_bench_csv(p, res, "linux-test");
        std::ifstream ifs(xllama::resolve_local_path("bench-result.csv"));
        REQUIRE(ifs.is_open());
        std::string header, row;
        std::getline(ifs, header);
        std::getline(ifs, row);
        ifs.close();
        std::remove(xllama::resolve_local_path("bench-result.csv").c_str());
        std::remove(xllama::resolve_local_path("bench-result.csv.done").c_str());
        // quant is column 2
        auto c1 = row.find(',');
        REQUIRE(c1 != std::string::npos);
        auto c2 = row.find(',', c1 + 1);
        REQUIRE(c2 != std::string::npos);
        return row.substr(c1 + 1, c2 - c1 - 1);
    };

    CHECK(write_and_read_quant("Phi-3.5-mini-instruct-Q3_K_S.gguf") == "Q3_K_S");
    CHECK(write_and_read_quant("Llama-3.2-3B-Instruct-Q3_K_S.gguf") == "Q3_K_S");
    CHECK(write_and_read_quant("models/foo-Q4_K_M.gguf") == "Q4_K_M");

    // i-quants, and the UD (unsloth dynamic) variants the catalogue actually
    // uses. IQ3_S was missing, so LFM2.5-8B-A1B's first console run recorded
    // "Q4_K_M" — a quant whose 5156 MB does not fit the measured heap ceiling,
    // i.e. a label no reader could have believed but also could not have caught.
    CHECK(write_and_read_quant("LFM2.5-8B-A1B-UD-IQ3_S.gguf") == "UD-IQ3_S");
    CHECK(write_and_read_quant("foo-IQ3_S.gguf") == "IQ3_S");
    CHECK(write_and_read_quant("foo-IQ2_XXS.gguf") == "IQ2_XXS");
    CHECK(write_and_read_quant("foo-UD-Q2_K_XL.gguf") == "UD-Q2_K_XL");

    // Longest-match-first: a shorter token that is a substring of the real one
    // must not win, or the label is silently truncated.
    CHECK(write_and_read_quant("foo-IQ3_XXS.gguf") == "IQ3_XXS");

    // An unrecognised quant must NOT be guessed. A plausible invented label is
    // indistinguishable from a measured one; "unknown" is visible to a reader
    // and overridable via benchmark-summary.json's `quant_label`.
    CHECK(write_and_read_quant("unknown-model.gguf") == "unknown");
}

TEST_CASE("Bench CSV writer: gpu memory columns") {
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    auto params = make_params();
    // W1.1: run_index must reach the CSV from params, not be hardcoded. Assert a
    // non-zero value here so a writer that ignored the field would fail (the basic
    // case above only proves the default 0 is emitted).
    params.run_index = 2;

    xllama::InferenceResult res;
    res.success = true;
    res.t_load_ms = 1000.0;
    res.t_eval_ms = 2000.0;
    res.n_eval = 20;
    res.peak_ws_mb = 512;
    res.gpu_mem_mb = 300;
    res.gpu_budget_mb = 768;
    // #130: max_length governs DirectML prefill throughput, so a row without it
    // cannot be interpreted. Assert a non-zero value reaches the CSV — asserting
    // only the GGUF-path 0 above would pass even if the field were never wired.
    res.max_length = 1801;

    xllama::write_bench_csv(params, res, "linux-test");

    std::string csv_path = xllama::resolve_local_path("bench-result.csv");
    std::ifstream ifs(csv_path);
    REQUIRE(ifs.is_open());

    std::string header;
    std::getline(ifs, header);
    CHECK(header == kExpectedHeader);

    std::string row;
    std::getline(ifs, row);
    const std::vector<std::string> f = split_csv(row);
    REQUIRE(f.size() == split_csv(kExpectedHeader).size());
    CHECK(f[7] == "512");   // peak_ws_mb
    CHECK(f[8] == "1000");  // load_ms
    CHECK(f[9] == "300");   // gpu_mem_mb
    CHECK(f[10] == "768");  // gpu_budget_mb
    CHECK(f[11] == "0");    // n_prompt_tok — n_p_eval is left unset on this result
    CHECK(f[12] == "20");   // n_gen_tok
    CHECK(f[13] == "1801"); // max_length
    CHECK(f[14] == "linux-test");
    CHECK(f[16] == "2"); // run_index — carried from params, not hardcoded
    CHECK(f[17] == "0.0");
    CHECK(f[18] == "0.0");

    std::remove(csv_path.c_str());
    std::string done_path = xllama::resolve_local_path("bench-result.csv.done");
    std::remove(done_path.c_str());
}

TEST_CASE("gpu_mem_info: unavailable on non-UWP builds") {
    auto gpu = xllama::gpu_mem_info();
    CHECK_FALSE(gpu.available);
    CHECK(gpu.current_mb == 0);
    CHECK(gpu.budget_mb == 0);
}

TEST_CASE("gpu_mem_info_from_bytes: whole MiB, rounded down, and marked available") {
    const std::uint64_t mib = 1024ull * 1024ull;
    const auto gpu = xllama::gpu_mem_info_from_bytes(3801ull * mib + 17, 2ull * mib - 1);
    CHECK(gpu.available);
    CHECK(gpu.budget_mb == 3801);
    CHECK(gpu.current_mb == 1);
    // A budget above 4 GiB must not wrap in a 32-bit intermediate.
    CHECK(xllama::gpu_mem_info_from_bytes(9000ull * mib, 0).budget_mb == 9000);
    // A query that answered zero is still an answer, unlike a failed one.
    CHECK(xllama::gpu_mem_info_from_bytes(0, 0).available);
}

TEST_CASE("Bench CSV writer: stalled run writes a tagged row") {
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    auto params = make_params();
    params.run_index = 4;

    xllama::InferenceResult res;
    res.success = false;
    res.stalled = true;
    res.error_msg = "inference stalled: phase=prefill prompt=0/298 decode=0 after 180s";

    xllama::write_bench_csv(params, res, "linux-test");

    std::string csv_path = xllama::resolve_local_path("bench-result.csv");
    std::ifstream ifs(csv_path);
    REQUIRE(ifs.is_open());
    std::string header, row;
    std::getline(ifs, header);
    std::getline(ifs, row);
    CHECK(header == kExpectedHeader);
    const std::vector<std::string> f = split_csv(row);
    REQUIRE(f.size() == split_csv(kExpectedHeader).size());
    CHECK(f[14] == "linux-test-stall");
    CHECK(f[16] == "4");

    std::remove(csv_path.c_str());
    std::remove(xllama::resolve_local_path("bench-result.csv.done").c_str());
}

// #862: a row whose templated prompt was tokenised with special tokens is
// bench protocol 2 and says so in the host column; the summary generator keeps
// it apart from protocol 1 rows (bench/README.md).
TEST_CASE("Bench CSV writer: a templated request tags the row as protocol 2") {
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    const auto host_of = [](const xllama::InferenceParams& params) {
        xllama::InferenceResult res;
        res.success = true;
        xllama::write_bench_csv(params, res, "xbox-series-s-declared-t6");
        const std::string csv_path = xllama::resolve_local_path("bench-result.csv");
        std::ifstream ifs(csv_path);
        REQUIRE(ifs.is_open());
        std::string header, row;
        std::getline(ifs, header);
        std::getline(ifs, row);
        ifs.close();
        std::remove(csv_path.c_str());
        std::remove(xllama::resolve_local_path("bench-result.csv.done").c_str());
        const std::vector<std::string> f = split_csv(row);
        REQUIRE(f.size() == split_csv(kExpectedHeader).size());
        return f[14];
    };

    auto templated = make_params();
    templated.prompt = "Say hi.";
    xllama::apply_chat_template(templated, xllama::kDefaultSystemPrompt);
    CHECK(host_of(templated) == "xbox-series-s-declared-t6-proto2");

    // A raw prompt is not protocol 2: its markers stay text.
    CHECK(host_of(make_params()) == "xbox-series-s-declared-t6");

    // The stall tag stays last, where the bench drivers look for it.
    xllama::InferenceResult stalled;
    stalled.stalled = true;
    xllama::write_bench_csv(templated, stalled, "xbox-series-s-declared-t6");
    const std::string csv_path = xllama::resolve_local_path("bench-result.csv");
    std::ifstream ifs(csv_path);
    REQUIRE(ifs.is_open());
    std::string header, row;
    std::getline(ifs, header);
    std::getline(ifs, row);
    ifs.close();
    std::remove(csv_path.c_str());
    std::remove(xllama::resolve_local_path("bench-result.csv.done").c_str());
    CHECK(split_csv(row)[14] == "xbox-series-s-declared-t6-proto2-stall");
}

TEST_CASE("Bench CSV writer: failed inference skips file") {
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    // write_bench_csv early-returns when res.success == false — no file created.
    auto params = make_params();

    xllama::InferenceResult res;
    res.success = false;
    res.error_msg = "model not found";

    xllama::write_bench_csv(params, res, "linux-test");

    std::string csv_path = xllama::resolve_local_path("bench-result.csv");
    std::ifstream ifs(csv_path);
    CHECK_FALSE(ifs.is_open()); // file must NOT have been created
}

TEST_CASE("Bench CSV writer: zero-duration result") {
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    // Ensures no division-by-zero when t_eval_ms == 0.
    auto params = make_params();

    xllama::InferenceResult res;
    res.success = true;
    res.t_load_ms = 0.0;
    res.t_p_eval_ms = 0.0;
    res.t_eval_ms = 0.0;
    res.n_p_eval = 0;
    res.n_eval = 0;
    res.peak_ws_mb = 0;

    // Must not throw or crash
    CHECK_NOTHROW(xllama::write_bench_csv(params, res, "linux-test"));

    std::string csv_path = xllama::resolve_local_path("bench-result.csv");
    std::remove(csv_path.c_str());
    std::string done_path = xllama::resolve_local_path("bench-result.csv.done");
    std::remove(done_path.c_str());
}

TEST_CASE("Benchmark hardware identity: declaration never becomes observed detection") {
    CHECK(xllama::declared_benchmark_host("xbox-series-s") == "xbox-series-s-declared");
    CHECK(xllama::declared_benchmark_host("xbox-series-x") == "xbox-series-x-declared");
    CHECK(xllama::declared_benchmark_host("") == "xbox-unknown");
    CHECK(xllama::declared_benchmark_host("series-x") == "xbox-unknown");
    CHECK(xllama::declared_benchmark_host("xbox-series-x,forged") == "xbox-unknown");
}

TEST_CASE("Selftest hardware flag reads one complete bounded declaration") {
    auto host = [](const std::string& bytes) {
        std::istringstream flag(bytes);
        return xllama::declared_benchmark_host(xllama::read_benchmark_hardware_flag(flag));
    };
    CHECK(host("xbox-series-s") == "xbox-series-s-declared");
    CHECK(host("xbox-series-x\r\n") == "xbox-series-x-declared");
    CHECK(host("") == "xbox-unknown");
    CHECK(host("xbox-series-s\nxbox-series-x") == "xbox-unknown");
    CHECK(host(std::string("xbox-series-s") + '\0' + "suffix") == "xbox-unknown");
    std::istringstream oversized("xbox-series-x" + std::string(8192, ' '));
    CHECK(xllama::read_benchmark_hardware_flag(oversized).empty());
    CHECK(oversized.tellg() == 32);
}

TEST_CASE("Bench CSV writer: ITL percentiles from token instants") {
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    auto params = make_params();
    xllama::InferenceResult res;
    res.success = true;
    res.n_eval = 5;
    // Gaps 10, 20, 30, 40 ms: nearest rank p50 = 2nd (20), p95 = p99 = 4th (40).
    const auto t0 = std::chrono::steady_clock::now();
    for (int ms : {0, 10, 30, 60, 100})
        res.token_times.push_back(t0 + std::chrono::milliseconds(ms));

    xllama::write_bench_csv(params, res, "linux-test");
    const std::string csv_path = xllama::resolve_local_path("bench-result.csv");
    std::ifstream ifs(csv_path);
    REQUIRE(ifs.is_open());
    std::string header, row;
    std::getline(ifs, header);
    std::getline(ifs, row);
    const std::vector<std::string> f = split_csv(row);
    REQUIRE(f.size() == split_csv(kExpectedHeader).size());
    CHECK(f[19] == "20.00");
    CHECK(f[20] == "40.00");
    CHECK(f[21] == "40.00");

    ifs.close();
    std::remove(csv_path.c_str());
    std::remove(xllama::resolve_local_path("bench-result.csv.done").c_str());
}

TEST_CASE("Bench CSV writer: D3D12 phase totals (#833)") {
    auto read_row = [](const xllama::InferenceResult& res) {
        xllama::write_bench_csv(make_params(), res, "linux-test");
        const std::string csv_path = xllama::resolve_local_path("bench-result.csv");
        std::ifstream ifs(csv_path);
        std::string header, row;
        std::getline(ifs, header);
        std::getline(ifs, row);
        ifs.close();
        std::remove(csv_path.c_str());
        std::remove(xllama::resolve_local_path("bench-result.csv.done").c_str());
        return split_csv(row);
    };
    xllama::InferenceResult res;
    res.success = true;
    res.n_eval = 1;

    SUBCASE("both phases measured") {
        // The #421 decode capture: 1504 dispatches in 1152 submissions.
        res.d3d12_prefill = xllama::D3d12PhaseTotals{96, 2};
        res.d3d12_decode = xllama::D3d12PhaseTotals{1504, 1152};
        const std::vector<std::string> f = read_row(res);
        REQUIRE(f.size() == split_csv(kExpectedHeader).size());
        CHECK(f[22] == "96");
        CHECK(f[23] == "2");
        CHECK(f[24] == "1504");
        CHECK(f[25] == "1152");
    }
    SUBCASE("a measured phase with no GPU work writes zeros") {
        res.d3d12_prefill = xllama::D3d12PhaseTotals{0, 0};
        const std::vector<std::string> f = read_row(res);
        REQUIRE(f.size() == split_csv(kExpectedHeader).size());
        CHECK(f[22] == "0");
        CHECK(f[23] == "0");
        // Decode never reached take_stats (e.g. prefill-only run): unknown.
        CHECK(f[24].empty());
        CHECK(f[25].empty());
    }
}

TEST_CASE("Bench CSV writer: ITL columns from a real decode (opt-in: XLLAMA_TEST_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env) {
        MESSAGE("XLLAMA_TEST_MODEL not set — skipping real-decode ITL");
        return;
    }
    xllama::InferenceParams ip;
    ip.model_path = model_env;
    ip.prompt = "Count from one to twenty.";
    ip.n_predict = 32;
    ip.temperature = 0.0f;
    ip.ignore_eog = true; // every one of the 32 tokens is decoded, empty pieces included
    const xllama::InferenceResult res = xllama::run_inference(ip);
    REQUIRE(res.success);
    REQUIRE(res.token_times.size() == static_cast<size_t>(res.n_eval));

    // After the decode: XLLAMA_TEST_MODEL may be a relative path.
    const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
    xllama::write_bench_csv(ip, res, "linux-test");
    const std::string csv_path = xllama::resolve_local_path("bench-result.csv");
    std::ifstream ifs(csv_path);
    REQUIRE(ifs.is_open());
    std::string header, row;
    std::getline(ifs, header);
    std::getline(ifs, row);
    MESSAGE(header);
    MESSAGE(row);
    const std::vector<std::string> f = split_csv(row);
    REQUIRE(f.size() == split_csv(kExpectedHeader).size());
    const double p50 = std::stod(f[19]);
    const double p95 = std::stod(f[20]);
    const double p99 = std::stod(f[21]);
    CHECK(p50 > 0.0);
    CHECK(p50 <= p95);
    CHECK(p95 <= p99);

    ifs.close();
    std::remove(csv_path.c_str());
    std::remove(xllama::resolve_local_path("bench-result.csv.done").c_str());
}

TEST_CASE("generation_room: what is left of the context bounds the tokens to generate") {
    using xllama::generation_room;
    CHECK(generation_room(100, 2048, 25) == 100); // room to spare
    CHECK(generation_room(100, 64, 25) == 39);    // clamped to what is left
    CHECK(generation_room(100, 64, 64) == 0);     // context already full
    CHECK(generation_room(100, 64, 80) == 0);     // never negative
    CHECK(generation_room(0, 64, 10) == 0);
    CHECK(generation_room(-5, 64, 10) == 0); // a negative request generates nothing
}

TEST_CASE("run_inference applies the session's context rules and reports admission "
          "(opt-in: XLLAMA_TEST_MODEL)") {
    const char* model_env = std::getenv("XLLAMA_TEST_MODEL");
    if (!model_env) {
        MESSAGE("XLLAMA_TEST_MODEL not set — skipping the one-shot load plan case");
        return;
    }
    xllama::InferenceParams ip;
    ip.model_path = model_env;
    // A prompt that takes most of a 256-token context, so little room is left.
    std::string prompt;
    for (int i = 0; i < 90; ++i)
        prompt += "one two ";
    ip.prompt = prompt;
    ip.n_ctx = 256;
    ip.n_predict = 500; // far more than the room left
    ip.temperature = 0.0f;
    ip.ignore_eog = true;
    const xllama::InferenceResult res = xllama::run_inference(ip);
    // Before: the decode ran into the end of the context and failed. Now the
    // request is bounded by the room left, as LlamaSession::generate does.
    REQUIRE_MESSAGE(res.success, res.error_msg);
    CHECK(res.n_ctx == 256);
    CHECK(res.n_prompt > 128);
    CHECK(res.n_eval == 256 - res.n_prompt);
    // Admission is computed and reported on this path, never enforced.
    REQUIRE(res.memory_admission.has_value());
    CHECK(res.memory_admission->ok);
}

TEST_CASE("Bench CSV writer: n_ctx is the context the run used, the request when unknown") {
    const auto n_ctx_cell = [](int requested, int used) {
        const TestTmpCwd cwd; // write_bench_csv writes bench-result.csv to the working directory
        auto params = make_params();
        params.n_ctx = requested;
        xllama::InferenceResult res;
        res.success = true;
        res.n_ctx = used;
        xllama::write_bench_csv(params, res, "linux-test");
        std::ifstream ifs(xllama::resolve_local_path("bench-result.csv"));
        std::string header, row;
        std::getline(ifs, header);
        std::getline(ifs, row);
        const std::vector<std::string> f = split_csv(row);
        REQUIRE(f.size() > 3);
        return f[3];
    };
    // A request above the model's trained context: the row carries the cap.
    CHECK(n_ctx_cell(40000, 32768) == "32768");
    CHECK(n_ctx_cell(2048, 2048) == "2048");
    // A backend that does not report it (ORT): the request, as before.
    CHECK(n_ctx_cell(4096, 0) == "4096");
}
