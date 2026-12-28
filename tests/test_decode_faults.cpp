// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Exercise the production loop and public entry points. Linker wrapping keeps
// the scripted backend and the decode fault entirely outside the product.
#include "../src/bridge/decode_loop.h"
#include "xllama/inference.h"
#include "xllama/session.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <doctest/doctest.h>
#include <thread>
#include <unistd.h>

using namespace xllama;

namespace {
struct Script {
    std::vector<llama_token> samples = {'A', 'B', 'X'};
    std::vector<llama_token> cells = {'A', 'B', 'C'};
    size_t sampled = 0;
    int calls = 0;
    int fail_call = 0;
    int rc = -3;
    bool rewind = true;
    bool pending = false;
    bool weight_copy_failed = false;
    // Set inside the failing call, as a Stop or a disconnect that llama.cpp's
    // abort callback observes within a batch.
    std::atomic<bool>* raise_on_fail = nullptr;
};
Script script;
bool real_model = false;

// log_output writes to stderr on the host. Collect what one call logged.
class StderrCapture {
  public:
    StderrCapture() : file_(std::tmpfile()), saved_(dup(STDERR_FILENO)) {
        REQUIRE(file_);
        REQUIRE(saved_ >= 0);
        std::fflush(stderr);
        REQUIRE(dup2(fileno(file_), STDERR_FILENO) >= 0);
    }
    ~StderrCapture() {
        restore();
        std::fclose(file_);
    }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;

    std::string take() {
        restore();
        std::string out;
        std::rewind(file_);
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof(buf), file_)) > 0;)
            out.append(buf, n);
        std::fputs(out.c_str(), stderr); // keep the run's log readable
        return out;
    }

  private:
    void restore() {
        if (saved_ < 0)
            return;
        std::fflush(stderr);
        dup2(saved_, STDERR_FILENO);
        close(saved_);
        saved_ = -1;
    }
    std::FILE* file_;
    int saved_;
};
bool has(const std::string& text, const char* needle) {
    return text.find(needle) != std::string::npos;
}
} // namespace

// Without a model there is no context to build a llama_batch_ext from, so the
// scripted backend keeps the token ids itself behind the same opaque pointer.
struct ScriptedBatch {
    std::vector<llama_token> tokens;
};
ScriptedBatch* scripted(llama_batch_ext* batch) {
    return reinterpret_cast<ScriptedBatch*>(batch);
}

extern "C" {
llama_batch_ext* __real_llama_batch_ext_init(llama_context*);
llama_batch_ext* __wrap_llama_batch_ext_init(llama_context* ctx) {
    return real_model ? __real_llama_batch_ext_init(ctx)
                      : reinterpret_cast<llama_batch_ext*>(new ScriptedBatch);
}
void __real_llama_batch_ext_free(llama_batch_ext*);
void __wrap_llama_batch_ext_free(llama_batch_ext* batch) {
    if (real_model)
        __real_llama_batch_ext_free(batch);
    else
        delete scripted(batch);
}
int32_t __real_llama_batch_ext_add_token(llama_batch_ext*, llama_seq_id, llama_token);
int32_t __wrap_llama_batch_ext_add_token(llama_batch_ext* batch, llama_seq_id seq, llama_token id) {
    if (real_model)
        return __real_llama_batch_ext_add_token(batch, seq, id);
    if (scripted(batch)->tokens.size() >= 8) // llama_n_batch below
        return -1;
    scripted(batch)->tokens.push_back(id);
    return static_cast<int32_t>(scripted(batch)->tokens.size()) - 1;
}
bool __real_llama_batch_ext_set_pos(llama_batch_ext*, int32_t, const llama_pos*);
bool __wrap_llama_batch_ext_set_pos(llama_batch_ext* batch, int32_t idx, const llama_pos* pos) {
    if (real_model)
        return __real_llama_batch_ext_set_pos(batch, idx, pos);
    // The scripted KV is one sequence without holes.
    const auto first = static_cast<llama_pos>(script.cells.size());
    CHECK(*pos == first + idx);
    return true;
}
bool __real_llama_batch_ext_set_output_logits(llama_batch_ext*, int32_t, bool);
bool __wrap_llama_batch_ext_set_output_logits(llama_batch_ext* batch, int32_t idx, bool value) {
    return real_model ? __real_llama_batch_ext_set_output_logits(batch, idx, value) : true;
}
int32_t __real_llama_process(llama_context*, llama_process_type, llama_batch_ext*);
int32_t __wrap_llama_process(llama_context* ctx, llama_process_type type, llama_batch_ext* batch) {
    REQUIRE(type == LLAMA_PROCESS_TYPE_DECODE);
    if (real_model)
        script.pending = true;
    if (++script.calls == script.fail_call) {
        if (script.weight_copy_failed) {
            ++ggml_transfer_failures;
            return 0; // Raw GGML/llama reports a successful CPU split.
        }
        // llama.cpp can retain processed ubatches on abort/fatal. Exercise
        // callers against an already mutated context on those returns.
        if (script.rc == 2 || script.rc < -1) {
            if (real_model)
                REQUIRE(__real_llama_process(ctx, type, batch) == 0);
            else
                script.cells.push_back(scripted(batch)->tokens.at(0));
        }
        // After the real decode, which the live abort callback would end early.
        if (script.raise_on_fail)
            script.raise_on_fail->store(true);
        return script.rc;
    }
    if (real_model)
        return __real_llama_process(ctx, type, batch);
    const auto& tokens = scripted(batch)->tokens;
    script.cells.insert(script.cells.end(), tokens.begin(), tokens.end());
    return 0;
}
void __real_llama_synchronize(llama_context*);
void __wrap_llama_synchronize(llama_context* ctx) {
    script.pending = false;
    __real_llama_synchronize(ctx);
}
void __real_llama_memory_clear(llama_memory_t, bool);
void __wrap_llama_memory_clear(llama_memory_t mem, bool data) {
    if (real_model && script.calls == script.fail_call && script.calls > 0)
        CHECK_FALSE(script.pending);
    __real_llama_memory_clear(mem, data);
}
void __real_llama_set_abort_callback(llama_context*, ggml_abort_callback, void*);
void __wrap_llama_set_abort_callback(llama_context* ctx, ggml_abort_callback cb, void* data) {
    if (real_model && !cb)
        CHECK_FALSE(script.pending);
    __real_llama_set_abort_callback(ctx, cb, data);
}
llama_token __wrap_llama_sampler_sample(llama_sampler*, llama_context* ctx, int32_t) {
    if (real_model) {
        const auto* vocab = llama_model_get_vocab(llama_get_model(ctx));
        for (llama_token t = 0; t < llama_vocab_n_tokens(vocab); ++t) {
            if ((llama_vocab_get_attr(vocab, t) & LLAMA_TOKEN_ATTR_NORMAL) &&
                !llama_vocab_is_eog(vocab, t))
                return t;
        }
        FAIL("model has no ordinary token");
    }
    return script.samples.at(script.sampled++);
}
bool __real_llama_vocab_is_eog(const llama_vocab*, llama_token);
bool __wrap_llama_vocab_is_eog(const llama_vocab* vocab, llama_token token) {
    return real_model ? __real_llama_vocab_is_eog(vocab, token) : token == 0;
}
int32_t __real_llama_token_to_piece(const llama_vocab*, llama_token, char*, int32_t, int32_t, bool);
int32_t __wrap_llama_token_to_piece(const llama_vocab* vocab, llama_token token, char* buf,
                                    int32_t size, int32_t strip, bool special) {
    if (real_model)
        return __real_llama_token_to_piece(vocab, token, buf, size, strip, special);
    buf[0] = static_cast<char>(token);
    return 1;
}
uint32_t __real_llama_n_batch(const llama_context*);
uint32_t __wrap_llama_n_batch(const llama_context* ctx) {
    return real_model ? __real_llama_n_batch(ctx) : 8;
}
llama_memory_t __real_llama_get_memory(const llama_context*);
llama_memory_t __wrap_llama_get_memory(const llama_context* ctx) {
    return real_model ? __real_llama_get_memory(ctx) : nullptr;
}
llama_pos __real_llama_memory_seq_pos_max(llama_memory_t, llama_seq_id);
llama_pos __wrap_llama_memory_seq_pos_max(llama_memory_t mem, llama_seq_id seq) {
    return real_model ? __real_llama_memory_seq_pos_max(mem, seq)
                      : static_cast<llama_pos>(script.cells.size()) - 1;
}
bool __real_llama_memory_seq_rm(llama_memory_t, llama_seq_id, llama_pos, llama_pos);
bool __wrap_llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq, llama_pos start,
                                llama_pos end) {
    if (real_model)
        return __real_llama_memory_seq_rm(mem, seq, start, end);
    if (script.rewind)
        script.cells.resize(static_cast<size_t>(start));
    return script.rewind;
}
}

TEST_CASE("prefill rejects a void weight transfer failure before accepting the next batch") {
    script = Script{};
    script.fail_call = 1;
    script.weight_copy_failed = true;
    const llama_token token = 'A';
    int rc = 0;
    CHECK_FALSE(prefill_chunked(nullptr, &token, 1, nullptr, 0, &rc));
    CHECK(rc == -3);
    CHECK(prefill_chunked(nullptr, &token, 1));
    CHECK(script.calls == 2);
}

TEST_CASE("decode failure reaches the shared result from every llama_decode call site") {
    for (int call : {1, 2, 3}) { // lead, verify batch, rejected draft replacement
        for (auto [rc, reason] : {std::pair{1, DecodeTermination::NoKvSlot},
                                  std::pair{2, DecodeTermination::BackendAbort},
                                  std::pair{-1, DecodeTermination::InvalidBatch},
                                  std::pair{-3, DecodeTermination::BackendFailure}}) {
            CAPTURE(call);
            CAPTURE(rc);
            script = Script{};
            script.fail_call = call;
            script.rc = rc;
            auto history = script.cells;
            DecodeLoopParams p;
            p.n_predict = 3;
            p.prompt_lookup = true;
            p.spec_n_gram = 1;
            p.token_history = &history;
            InferenceResult result;
            std::string streamed;
            p.on_token = [&](std::string_view text) { streamed += text; };
            const auto loop = decode_loop(p, result.output_text);
            InferenceWatchdog wd({0, 0, 0}, nullptr);
            finish_decode(loop, result, wd, AbortReason::ClientDisconnect);
            CHECK_FALSE(result.success);
            CHECK(result.termination == reason);
            CHECK(result.decode_rc == rc);
            CHECK(result.error_msg.find(std::to_string(rc)) != std::string::npos);
            // Nobody set an abort flag: no status reads as a requested abort.
            CHECK(result.abort_reason == AbortReason::None);
            CHECK(result.error_msg.find("aborted (") == std::string::npos);
            CHECK_FALSE(result.hit_token_limit(1));
            CHECK(script.calls == call);
            CHECK(result.output_text == streamed);
            CHECK(streamed == (call == 3 ? "ABX" : "A"));
            CHECK(result.n_eval == static_cast<int>(streamed.size()));
            // One ITL instant per counted token, on every commit path.
            CHECK(result.token_times.size() == static_cast<size_t>(result.n_eval));
            if (rc == 2 || rc < -1)
                CHECK(history.size() + 1 == script.cells.size());
            else
                CHECK(history == script.cells);
        }
    }
}

// #826: llama.cpp reports an abort it was asked for as status 2 and logs it in
// the words of a failure. The message both GGUF paths log is decided here, from
// whether the watchdog or the caller's flag asked, never from the status alone.
namespace {
struct Outcome {
    InferenceResult prefill; // fail_prefill: the abort callback is live here
    InferenceResult decode;  // finish_decode after a failed decode step
};
Outcome outcome_of(int rc, const InferenceWatchdog& wd, AbortReason caller) {
    Outcome out;
    fail_prefill(out.prefill, rc, wd, caller);
    DecodeLoopResult loop;
    loop.fail_decode(rc);
    finish_decode(loop, out.decode, wd, caller);
    return out;
}
bool reads_as_failure(const std::string& msg) {
    return msg.find("fail") != std::string::npos || msg.find("without") != std::string::npos;
}
} // namespace

TEST_CASE("an abort status with a request reads as the request, on prefill and decode") {
    for (auto [caller, text] :
         {std::pair{AbortReason::ClientDisconnect, "aborted (client disconnected)"},
          std::pair{AbortReason::UserStop, "aborted (user stop)"},
          std::pair{AbortReason::Requested, "aborted (stop requested)"}}) {
        CAPTURE(text);
        std::atomic<bool> flag{true};
        InferenceWatchdog wd({0, 0, 0}, &flag);
        const Outcome o = outcome_of(2, wd, caller);
        for (const InferenceResult* r : {&o.prefill, &o.decode}) {
            CHECK(r->error_msg == text); // the whole message: no rc, no failure word
            CHECK(r->abort_reason == caller);
            CHECK(r->termination == DecodeTermination::BackendAbort);
            CHECK(r->decode_rc == 2);
            CHECK_FALSE(r->success); // the prefill is incomplete either way
            CHECK_FALSE(r->stalled);
        }
        // Seen between two chunks, before llama_decode ran: the same text.
        InferenceResult between;
        fail_prefill(between, 0, wd, caller);
        CHECK(between.error_msg == text);
        CHECK(between.termination == DecodeTermination::Cancelled);
        CHECK(between.abort_reason == caller);
    }
}

TEST_CASE("an abort status nobody asked for stays a failure with its status") {
    std::atomic<bool> flag{false};
    InferenceWatchdog unset({0, 0, 0}, &flag);
    InferenceWatchdog none({0, 0, 0}, nullptr);
    for (const InferenceWatchdog* wd : {&unset, &none}) {
        const Outcome o = outcome_of(2, *wd, AbortReason::ClientDisconnect);
        for (const InferenceResult* r : {&o.prefill, &o.decode}) {
            CHECK(r->error_msg == "backend aborted batch without an abort request "
                                  "(llama_decode rc=2: ggml status ABORTED)");
            CHECK(reads_as_failure(r->error_msg));
            CHECK(r->abort_reason == AbortReason::None);
            CHECK(r->termination == DecodeTermination::BackendAbort);
            CHECK_FALSE(r->success);
        }
    }
}

TEST_CASE("a compute failure stays a failure while an abort is requested") {
    std::atomic<bool> flag{true}; // a Stop racing a real failure must not relabel it
    InferenceWatchdog wd({0, 0, 0}, &flag);
    for (auto [rc, text] :
         {std::pair{-3, "backend failure (llama_decode rc=-3: ggml status FAILED, or a tensor "
                        "transfer failed)"},
          std::pair{-2, "backend failure (llama_decode rc=-2: ggml status ALLOC_FAILED, or "
                        "llama.cpp could not prepare the batch)"},
          std::pair{-7, "backend failure (llama_decode rc=-7)"},
          std::pair{1, "no KV slot for batch (llama_decode rc=1)"},
          std::pair{-1, "invalid input batch (llama_decode rc=-1)"}}) {
        CAPTURE(rc);
        const Outcome o = outcome_of(rc, wd, AbortReason::ClientDisconnect);
        for (const InferenceResult* r : {&o.prefill, &o.decode}) {
            CHECK(r->error_msg == text);
            CHECK(r->error_msg.find("aborted (") == std::string::npos);
            CHECK(r->abort_reason == AbortReason::None);
            CHECK(r->decode_rc == rc);
            CHECK_FALSE(r->success);
        }
    }
}

TEST_CASE("a stall names the watchdog and keeps a failure status that came with it") {
    std::atomic<bool> flag{false};
    InferenceWatchdog wd({0, 0, 1}, &flag, /*poll_ms=*/20);
    wd.enter_prefill(10);
    for (int i = 0; i < 200 && !wd.stalled(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(wd.stalled());
    REQUIRE(flag.load()); // the watchdog sets the caller's flag too
    const std::string stall = "aborted (stall watchdog): " + wd.stall_error();
    const Outcome aborted = outcome_of(2, wd, AbortReason::ClientDisconnect);
    for (const InferenceResult* r : {&aborted.prefill, &aborted.decode}) {
        CHECK(r->error_msg == stall);
        CHECK(r->abort_reason == AbortReason::StallWatchdog);
        CHECK(r->termination == DecodeTermination::Stalled);
        CHECK(r->stalled);
    }
    InferenceResult between;
    fail_prefill(between, 0, wd, AbortReason::ClientDisconnect);
    CHECK(between.error_msg == stall);
    CHECK(between.stalled);
    const Outcome failed = outcome_of(-3, wd, AbortReason::ClientDisconnect);
    CHECK(failed.prefill.error_msg ==
          stall + " (llama_decode rc=-3: ggml status FAILED, or a tensor transfer failed)");
    CHECK(failed.decode.error_msg == failed.prefill.error_msg);
}

// The default script commits A on the classic path, B as an accepted draft and
// X as the classic replacement of a rejected draft. Each ITL instant must be
// taken before that token reaches on_token, on both commit paths, so a slow
// streaming callback always falls inside the following gap.
TEST_CASE("decode loop stamps each token before on_token on every commit path") {
    script = Script{};
    auto history = script.cells;
    DecodeLoopParams p;
    p.n_predict = 3;
    p.prompt_lookup = true;
    p.spec_n_gram = 1;
    p.token_history = &history;
    std::vector<std::chrono::steady_clock::time_point> streamed_at;
    p.on_token = [&](std::string_view) {
        streamed_at.push_back(std::chrono::steady_clock::now());
        std::this_thread::sleep_for(std::chrono::milliseconds(2)); // a slow stream reader
    };
    std::string text;
    const DecodeLoopResult loop = decode_loop(p, text);
    REQUIRE(text == "ABX");
    REQUIRE(loop.n_accepted == 1); // B really took the draft-commit path
    REQUIRE(loop.token_times.size() == 3);
    REQUIRE(streamed_at.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
        CAPTURE(i);
        CHECK(loop.token_times[i] <= streamed_at[i]);
        if (i > 0) // the previous token's callback is inside this gap
            CHECK(loop.token_times[i] - loop.token_times[i - 1] >= std::chrono::milliseconds(2));
    }
}

TEST_CASE("decode natural stops and speculative rewinds keep history aligned with cells") {
    script = Script{};
    auto history = script.cells;
    DecodeLoopParams p;
    p.n_predict = 3;
    p.prompt_lookup = true;
    p.spec_n_gram = 1;
    p.token_history = &history;
    std::vector<std::string> stops;
    p.stop_sequences = &stops;
    std::atomic<bool> cancel{false};
    p.abort_flag = &cancel;
    std::string expected_text = "ABX";
    auto reason = DecodeTermination::TokenLimit;
    int expected_count = 3;
    SUBCASE("rejected draft replacement stays resident") {}
    SUBCASE("classic EOG skips decode") {
        script.samples = {0};
        expected_text.clear();
        expected_count = 0;
        reason = DecodeTermination::EndOfGeneration;
    }
    SUBCASE("EOG in rejected draft") {
        script.samples.back() = 0;
        expected_text = "AB";
        expected_count = 2;
        reason = DecodeTermination::EndOfGeneration;
    }
    SUBCASE("stop on matching draft commits stop and removes suffix") {
        stops = {"B"};
        expected_text = "A";
        expected_count = 2;
        reason = DecodeTermination::StopSequence;
    }
    SUBCASE("stop on rejected replacement at cap takes precedence") {
        stops = {"X"};
        expected_text = "AB";
        reason = DecodeTermination::StopSequence;
    }
    SUBCASE("cancel during lead before drafting") {
        p.on_token = [&](std::string_view) { cancel = true; };
        expected_text = "A";
        expected_count = 1;
        reason = DecodeTermination::Cancelled;
    }
    SUBCASE("refused rewind after verify leaves state unusable") {
        script.rewind = false;
        expected_text = "AB";
        expected_count = 2;
        reason = DecodeTermination::RewindFailure;
    }
    InferenceResult result;
    const auto loop = decode_loop(p, result.output_text);
    InferenceWatchdog wd({0, 0, 0}, nullptr);
    finish_decode(loop, result, wd, AbortReason::UserStop);
    CHECK(result.termination == reason);
    // A Stop between two tokens keeps the reply and success; only the note for
    // the log says the run was cut short, and why.
    const bool cancelled = reason == DecodeTermination::Cancelled;
    CHECK(result.abort_reason == (cancelled ? AbortReason::UserStop : AbortReason::None));
    CHECK(decode_abort_note(result) == (cancelled ? "aborted (user stop)" : ""));
    CHECK(result.output_text == expected_text);
    CHECK(result.n_eval == expected_count);
    CHECK(result.token_times.size() == static_cast<size_t>(expected_count));
    CHECK(std::is_sorted(result.token_times.begin(), result.token_times.end()));
    CHECK(result.hit_token_limit(p.n_predict) == (reason == DecodeTermination::TokenLimit));
    CHECK(result.success == (reason != DecodeTermination::RewindFailure));
    if (result.success) {
        CHECK(history == script.cells);
        CHECK(history.size() == 3 + static_cast<size_t>(expected_count));
    }
}

TEST_CASE("failed generation invalidates Session state and fails run_inference (opt-in model)") {
    const char* path = std::getenv("XLLAMA_TEST_DECODE_FAULT_MODEL");
    if (!path)
        path = std::getenv("XLLAMA_TEST_MODEL");
    if (!path) {
        MESSAGE(
            "Set XLLAMA_TEST_DECODE_FAULT_MODEL to run the model-backed cache invalidation case");
        return;
    }
    struct Backend {
        Backend() {
            real_model = true;
        }
        ~Backend() {
            real_model = false;
        }
    } backend;
    SessionParams sp;
    sp.model_path = path;
    sp.n_threads = 1;
    sp.n_ctx = 128;
    std::string err;
    auto session = Session::create(sp, &err);
    REQUIRE_MESSAGE(session, err);
    GenerateParams gp;
    gp.prompt = "abc";
    gp.n_predict = 2;
    gp.reuse_kv = gp.reset_kv = true;
    script = Script{};
    REQUIRE(session->generate(gp).success);
    gp.reset_kv = false;
    gp.expected_kv_epoch = session->kv_epoch();
    script.fail_call = script.calls + 2; // continuation prefill then one emitted token
    auto failed = session->generate(gp);
    CHECK_FALSE(failed.success);
    CHECK_FALSE(failed.retry_full_prompt);
    CHECK_FALSE(failed.completed_reply(false));
    CHECK(failed.decode_rc == -3);
    CHECK(failed.n_eval == 1);
    CHECK(session->kv_epoch() != gp.expected_kv_epoch);
    CHECK_FALSE(session->save_state("unused.gguf-state", &err));
    const auto stale = session->generate(gp);
    CHECK_FALSE(stale.success);
    CHECK(stale.retry_full_prompt);
    gp.reset_kv = true;
    auto recovered = session->generate(gp);
    REQUIRE(recovered.success);
    CHECK(recovered.n_p_eval == recovered.n_prompt);

    InferenceParams ip;
    ip.prompt = gp.prompt;
    ip.model_path = path;
    ip.n_threads = 1;
    ip.n_ctx = 128;
    ip.n_predict = 2;
    script.fail_call = script.calls + 2;
    failed = run_inference(ip);
    CHECK_FALSE(failed.success);
    CHECK_FALSE(failed.retry_full_prompt);
    CHECK_FALSE(failed.completed_reply(false));
    CHECK(failed.decode_rc == -3);
    CHECK(failed.n_eval == 1);

    // #826: status 2 inside the prefill batch, through both public entry
    // points. With the flag raised during the call the log names the request;
    // with nobody asking, and for a compute failure, it stays a failure.
    struct Case {
        int rc;
        bool requested;
        const char* message;
    };
    for (const Case& c :
         {Case{2, true, "aborted (client disconnected)"},
          Case{2, false,
               "backend aborted batch without an abort request (llama_decode rc=2: ggml status "
               "ABORTED)"},
          Case{-3, true,
               "backend failure (llama_decode rc=-3: ggml status FAILED, or a tensor transfer "
               "failed)"}}) {
        CAPTURE(c.message);
        const std::string session_line =
            std::string("[xllama] session generate: ") + c.message + "\n";
        const std::string oneshot_line = std::string("[xllama] ") + c.message + "\n";
        std::atomic<bool> flag{false};
        script.rc = c.rc;
        script.raise_on_fail = c.requested ? &flag : nullptr;

        gp.reset_kv = true;
        gp.abort_flag = &flag;
        gp.abort_reason = AbortReason::ClientDisconnect;
        script.fail_call = script.calls + 1; // the prefill batch
        std::string log;
        {
            StderrCapture capture;
            failed = session->generate(gp);
            log = capture.take();
        }
        CHECK_FALSE(failed.success);
        CHECK(failed.decode_rc == c.rc);
        CHECK(failed.error_msg == c.message);
        CHECK(has(log, session_line.c_str()));
        CHECK(has(log, "aborted (") == (c.rc == 2 && c.requested));
        CHECK(failed.abort_reason ==
              (c.rc == 2 && c.requested ? AbortReason::ClientDisconnect : AbortReason::None));

        flag = false;
        ip.abort_flag = &flag;
        ip.abort_reason = AbortReason::ClientDisconnect;
        script.fail_call = script.calls + 1;
        {
            StderrCapture capture;
            const auto oneshot = run_inference(ip);
            log = capture.take();
            CHECK_FALSE(oneshot.success);
            CHECK(oneshot.decode_rc == c.rc);
            CHECK(oneshot.error_msg == failed.error_msg); // one decision, two surfaces
            CHECK(oneshot.abort_reason == failed.abort_reason);
        }
        CHECK(has(log, oneshot_line.c_str()));
        CHECK(has(log, "aborted (") == (c.rc == 2 && c.requested));
    }
    script.raise_on_fail = nullptr;

    // A disconnect between two decode steps keeps the partial reply and
    // success; the session still logs why the run was short.
    script = Script{};
    std::atomic<bool> stop{false};
    gp.reset_kv = true;
    gp.n_predict = 8;
    gp.abort_flag = &stop;
    gp.on_token = [&stop](std::string_view) { stop = true; };
    {
        StderrCapture capture;
        const auto partial = session->generate(gp);
        const std::string log = capture.take();
        CHECK(partial.success);
        CHECK(partial.termination == DecodeTermination::Cancelled);
        CHECK(partial.abort_reason == AbortReason::ClientDisconnect);
        CHECK(has(log, "[xllama] session generate: aborted (client disconnected)\n"));
        CHECK(has(log, "[xllama] session generate: n=1 "));
        CHECK(partial.n_ctx >= sp.n_ctx);
        char metrics[192];
        std::snprintf(metrics, sizeof(metrics), "ttft=%.1fms decode=%.1fms peak_ws_mb=%zu n_ctx=%d",
                      partial.t_first_token_ms, partial.t_eval_ms, partial.peak_ws_mb,
                      partial.n_ctx);
        CHECK(has(log, metrics));
    }
}
