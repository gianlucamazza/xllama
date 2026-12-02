// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/inference.h"
#include "xllama/chat_prompt.h"
#include "xllama/logit_dump.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/prompt_budget.h"
#include "xllama/reasoning_budget.h"
#include "xllama/routing_policy.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

// Backend availability — mirrors src/bridge/session.cpp. See the note there.
#if !defined(XLLAMA_USE_LLAMA)
    #if defined(XLLAMA_LINUX) || !defined(XLLAMA_USE_ORT)
        #define XLLAMA_USE_LLAMA 1
    #endif
#endif

#if !defined(XLLAMA_USE_ORT) && !defined(XLLAMA_USE_LLAMA)
    #error "no inference backend compiled (define XLLAMA_USE_ORT and/or XLLAMA_USE_LLAMA)"
#endif

namespace xllama {
namespace detail {
#ifdef XLLAMA_USE_ORT
InferenceResult run_inference_ort(const InferenceParams& params);
#endif
#ifdef XLLAMA_USE_LLAMA
InferenceResult run_inference_llama(const InferenceParams& params);
#endif
} // namespace detail
} // namespace xllama

// ---------------------------------------------------------------------------
// ONNX Runtime GenAI path (UWP + DirectML GPU)
// ---------------------------------------------------------------------------
#ifdef XLLAMA_USE_ORT

// clang-format off
#include "ort_common.h" // ORT GenAI C API, after windows.h on Windows
#include "decode_loop_ort.h"
#include "ort_sampling.h" // shared ORT search-param builder (#125); needs ort_genai_c.h
    #include "xllama/ort_raii.h"
// clang-format on

    #include <chrono>

namespace xllama {
namespace detail {

// IEEE 754 binary16 → float32. DirectML logit tensors are frequently float16;
// the parity dump normalizes to float32 to match the llama.cpp reference.
static inline float half_to_float(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign; // ±0
        } else {
            // Subnormal: normalize.
            int e = -1;
            uint32_t m = mant;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            m &= 0x3FFu;
            bits = sign | ((127 - 15 - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13); // Inf / NaN
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

InferenceResult run_inference_ort(const InferenceParams& params) {
    InferenceResult res;
    if (params.reasoning_budget >= 0) {
        res.error_msg = kOrtReasoningBudgetError;
        return res;
    }

    // Convert SEH (D3D12/DML OOM/AV) → std::runtime_error so the catch block can log it.
    // Consolidated into ort_common.h to eliminate duplication with session.cpp.
    install_se_translator();

    const std::string model_dir = resolve_model_path(params.model_path);

    if (params.on_status)
        params.on_status("loading model");

    try {
        // Redirect ORT GenAI internal log messages into xllama.log.
        // Consolidated into ort_common.h — eliminates duplication with session.cpp.
        register_oga_logging();

        // Log memory state before the large ORT allocation for OOM diagnostics.
        {
            char mem_buf[256];
            snprintf(mem_buf, sizeof(mem_buf),
                     "[xllama] pre-OgaCreateModel: avail_phys=%.1f GB current_ws=%zu MB model=%s\n",
                     static_cast<double>(avail_phys_mb()) / 1024.0, peak_working_set_mb(),
                     model_dir.c_str());
            log_output(mem_buf);
            // NB: do NOT query GPU memory here. gpu_mem_info() opens and caches an
            // IDXGIAdapter3 on adapter 0; on the Xbox shared-GPU sandbox that blocks
            // the DirectML EP from creating its D3D12 device in the following
            // OgaCreateModel call (dml_helpers.cpp: 887A0036 "element already
            // exists"). SmolLM2-360M + this DML config loaded fine in v0.3.0 before
            // this probe existed. GPU memory is sampled post-load/post-decode below,
            // after DML has created its device — that is where the GPU-truth signal
            // (current ≈ model size) matters anyway.
        }

        // --- model ---
        // Wall-clock around OgaCreateModel: ORT GenAI has no llama_perf-style load timer.
        auto t_load0 = std::chrono::steady_clock::now();
        OgaModel* raw_model = nullptr;
        oga_check(OgaCreateModel(model_dir.c_str(), &raw_model), "OgaCreateModel");
        OgaModelPtr model(raw_model);
        res.t_load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0)
                .count();
        {
            char load_buf[128];
            snprintf(load_buf, sizeof(load_buf), "[xllama] ORT model loaded in %.0f ms\n",
                     res.t_load_ms);
            log_output(load_buf);
            GpuMemInfo gpu = gpu_mem_info();
            if (gpu.available) {
                res.gpu_mem_mb = gpu.current_mb;
                res.gpu_budget_mb = gpu.budget_mb;
                snprintf(load_buf, sizeof(load_buf),
                         "[xllama] gpu-mem post-load: current=%zuMB budget=%zuMB\n", gpu.current_mb,
                         gpu.budget_mb);
                log_output(load_buf);
            }
        }

        if (params.on_status)
            params.on_status("tokenizing");

        // --- tokenizer ---
        OgaTokenizer* raw_tok = nullptr;
        oga_check(OgaCreateTokenizer(model.get(), &raw_tok), "OgaCreateTokenizer");
        OgaTokenizerPtr tok(raw_tok);

        OgaTokenizerStream* raw_stream = nullptr;
        oga_check(OgaCreateTokenizerStream(tok.get(), &raw_stream), "OgaCreateTokenizerStream");
        OgaTokenizerStreamPtr stream(raw_stream);

        // --- encode prompt ---
        OgaSequences* raw_seqs = nullptr;
        oga_check(OgaCreateSequences(&raw_seqs), "OgaCreateSequences");
        OgaSequencesPtr seqs(raw_seqs);
        oga_check(OgaTokenizerEncode(tok.get(), params.prompt.c_str(), seqs.get()),
                  "OgaTokenizerEncode");
        size_t n_prompt_tok = OgaSequencesGetSequenceCount(seqs.get(), 0);
        // Size max_length from the ACTUAL prompt, clamped to the context: the old
        // fixed "n_predict + 512" headroom underflowed on long prompts (a 959-tok
        // routed turn exceeded max_length 768 before generating a single token).
        // #130: full ladder lives in resolve_max_length (inference_params.h),
        // shared with Session so the two surfaces cannot drift apart.
        const int max_len = resolve_max_length(params.n_ctx, static_cast<int>(n_prompt_tok),
                                               params.n_predict, params.max_length_override);
        res.max_length = max_len;
        {
            char pbuf[128];
            snprintf(pbuf, sizeof(pbuf), "[xllama] prompt=%zu tok, max_length=%d (new≤%d)\n",
                     n_prompt_tok, max_len, max_len - static_cast<int>(n_prompt_tok));
            log_output(pbuf);
        }

        // --- generator params ---
        OgaGeneratorParams* raw_params = nullptr;
        oga_check(OgaCreateGeneratorParams(model.get(), &raw_params), "OgaCreateGeneratorParams");
        OgaGeneratorParamsPtr gparams(raw_params);
        oga_check(OgaGeneratorParamsSetSearchNumber(gparams.get(), "max_length",
                                                    static_cast<double>(max_len)),
                  "SetSearchNumber max_length");
        // Temperature + the greedy guard via the shared helper (ort_sampling.h),
        // the same one OrtSession uses — so the two ORT surfaces cannot drift
        // apart again the way they did before this fix. Greedy (incl. temp 0)
        // pins argmax; it is the prerequisite for logit parity.
        apply_ort_sampling(gparams.get(), params.sampling());
        // --- generator ---
        OgaGenerator* raw_gen = nullptr;
        oga_check(OgaCreateGenerator(model.get(), gparams.get(), &raw_gen), "OgaCreateGenerator");
        OgaGeneratorPtr gen(raw_gen);

        if (params.on_status)
            params.on_status("generating");

        InferenceWatchdog wd(params.progress(), params.abort_flag);
        wd.enter_prefill(static_cast<int>(n_prompt_tok));

        // Record wall-clock start BEFORE AppendTokenSequences: measured on-console
        // (0.3.5), the prompt prefill runs inside AppendTokenSequences, not inside
        // the first GenerateNextToken (which returned in ~40 µs). t0 → end of the
        // first loop iteration covers the prefill under either implementation.
        // (ORT GenAI has no perf API like llama_perf.)
        auto t0 = std::chrono::steady_clock::now();

        // ORT GenAI ≥ 0.7: feed input sequences to generator (not to params)
        oga_check(OgaGenerator_AppendTokenSequences(gen.get(), seqs.get()), "AppendTokenSequences");
        wd.prefill_done(static_cast<int>(n_prompt_tok), std::chrono::duration<double, std::milli>(
                                                            std::chrono::steady_clock::now() - t0)
                                                            .count());

        // Logit-parity dump: capture the last prompt-token logits.
        //
        // ORT GenAI state machine (verified on the vendored source, identical in
        // v0.14 and 0.15-dev — generators.cpp): AppendTokens runs the prefill
        // forward itself and leaves computed_logits_=true, so GetLogits returns
        // the true last-prompt-token distribution — equal to the last row of
        // GetOutput("logits") and to llama_get_logits_ith(ctx,-1) (canonical
        // pattern: test/c_api_tests.cpp GetLogitsCAPI). After the first
        // GenerateNextToken the flag is false and GetLogits RECOMPUTES a forward
        // over the just-sampled token — the "position after the first generated
        // token" bug observed on-console (golden argmax at rank ~2780).
        //
        // Must be invoked right after AppendTokenSequences, BEFORE the first
        // GenerateNextToken. The C API always copies to a float32 [batch,1,vocab]
        // tensor (ort_genai_c.cpp), but keep the fp16 branch defensive.
        auto dump_prefill_logits = [&]() {
            OgaTensor* raw_logits = nullptr;
            oga_check(OgaGenerator_GetLogits(gen.get(), &raw_logits), "GetLogits");
            OgaTensorPtr logits_t(raw_logits);

            OgaElementType etype = OgaElementType_undefined;
            oga_check(OgaTensorGetType(logits_t.get(), &etype), "TensorGetType");
            size_t rank = 0;
            oga_check(OgaTensorGetShapeRank(logits_t.get(), &rank), "TensorGetShapeRank");
            std::vector<int64_t> shape(rank);
            oga_check(OgaTensorGetShape(logits_t.get(), shape.data(), rank), "TensorGetShape");
            int64_t total = 1;
            for (size_t i = 0; i < rank; ++i)
                total *= shape[i];
            const int vocab =
                rank > 0 ? static_cast<int>(shape[rank - 1]) : static_cast<int>(total);

            // Diagnostic: shape + dtype in the log so an on-device mismatch is
            // attributable without another build cycle.
            {
                std::string s =
                    "[xllama] logits tensor: etype=" + std::to_string(etype) + " shape=[";
                for (size_t i = 0; i < rank; ++i)
                    s += (i ? "," : "") + std::to_string(shape[i]);
                s += "]\n";
                log_output(s);
            }

            void* data = nullptr;
            oga_check(OgaTensorGetData(logits_t.get(), &data), "TensorGetData");

            // Keep only the last token's row (total may cover [batch, seq, vocab]).
            std::vector<float> f32(static_cast<size_t>(vocab));
            const int64_t off = total - vocab; // last row offset
            if (etype == OgaElementType_float32) {
                const float* src = static_cast<const float*>(data) + off;
                for (int i = 0; i < vocab; ++i)
                    f32[static_cast<size_t>(i)] = src[i];
            } else if (etype == OgaElementType_float16) {
                const uint16_t* src = static_cast<const uint16_t*>(data) + off;
                for (int i = 0; i < vocab; ++i)
                    f32[static_cast<size_t>(i)] = half_to_float(src[i]);
            } else {
                log_output("[xllama] WARN: unsupported logit tensor type, dump skipped\n");
                f32.clear();
            }

            if (!f32.empty()) {
                int top1_id = 0;
                float top1_val = f32[0];
                for (int i = 1; i < vocab; ++i)
                    if (f32[static_cast<size_t>(i)] > top1_val) {
                        top1_val = f32[static_cast<size_t>(i)];
                        top1_id = i;
                    }
                const char* piece = nullptr;
                std::string top1_piece;
                if (!OgaTokenizerDecode(tok.get(), &top1_id, 1, &piece) && piece) {
                    top1_piece = piece;
                    OgaDestroyString(piece);
                }
                if (write_logit_dump(params.dump_logits_path, f32.data(), vocab, model_dir,
                                     params.prompt, "ort", params.greedy, top1_piece))
                    log_output("[xllama] logits dumped to " + params.dump_logits_path + "\n");
                else
                    log_output("[xllama] WARN: logit dump failed: " + params.dump_logits_path +
                               "\n");
            }
        };

        // AppendTokenSequences has already run the prefill: computed_logits_ is
        // true and GetLogits here is the last-prompt-token distribution. Any
        // later (post-GenerateNextToken) capture reads the wrong position.
        if (!params.dump_logits_path.empty())
            dump_prefill_logits();

        // Consolidated decode loop — handles stop sequences (previously the
        // stateless path silently ignored them), timing, and metrics.
        run_decode_loop_ort(gen.get(), stream.get(), params, res, t0, n_prompt_tok,
                            params.n_predict, &wd);
        res.abort_reason = wd.abort_reason(params.abort_reason);
        if (wd.stalled()) {
            res.success = false;
            res.stalled = true;
            res.error_msg = format_abort_error(res.abort_reason, wd.stall_error());
            log_output(("[xllama] " + res.error_msg + "\n").c_str());
            return res;
        }
        if (res.abort_reason != AbortReason::None)
            log_output("[xllama] " + format_abort_error(res.abort_reason) + "\n");

        auto t_end = std::chrono::steady_clock::now();
        double elapsed_s = std::chrono::duration<double>(t_end - t0).count();
        double prefill_ms = res.t_p_eval_ms;
        double decode_s = res.t_eval_ms / 1000.0;
        int n_decode = res.n_eval;

        res.peak_ws_mb = peak_working_set_mb();

        char log_buf[256];
        snprintf(log_buf, sizeof(log_buf),
                 "[xllama] done: prefill=%.1f tok/s (%zu tok, %.0f ms) decode=%.1f tok/s n=%d "
                 "elapsed=%.4fs peak=%zuMB\n",
                 prefill_ms > 0.0 ? n_prompt_tok / (prefill_ms / 1000.0) : 0.0, n_prompt_tok,
                 prefill_ms, decode_s > 0.0 ? n_decode / decode_s : 0.0, n_decode, elapsed_s,
                 res.peak_ws_mb);
        log_output(log_buf);

        GpuMemInfo gpu = gpu_mem_info();
        if (gpu.available) {
            snprintf(log_buf, sizeof(log_buf),
                     "[xllama] gpu-mem post-decode: current=%zuMB budget=%zuMB\n", gpu.current_mb,
                     gpu.budget_mb);
            log_output(log_buf);
        }

    } catch (const std::exception& e) {
        res.error_msg = e.what();
        log_output(("[xllama] inference error: " + res.error_msg + "\n").c_str());
        if (params.on_status)
            params.on_status("error: " + res.error_msg);
    }

    return res;
}
} // namespace detail

} // namespace xllama

#endif // XLLAMA_USE_ORT

// ---------------------------------------------------------------------------
// llama.cpp path (Linux / CLI + UWP llamacpp/unified)
// ---------------------------------------------------------------------------
#ifdef XLLAMA_USE_LLAMA

    #include "llama.h"
    #include "llama_transfer.h"

    #include "decode_loop.h"
    #include "llama_gpu.h"
    #include "prompt_tokenize.h"
    #include "sampler_chain.h" // shared sampler chain (#125); needs llama.h
    #include "xllama/llama_raii.h"
    #include "xllama/tensor_capture.h"

    #include <memory>
    #include <vector>

namespace xllama {
namespace detail {

namespace {

// #420: opt-in eval callback state. Active only during the prompt prefill so
// the records describe exactly the graph whose last-token logits are dumped.
struct TensorCaptureState {
    GgmlTransferCheck transfers;
    std::unique_ptr<TensorCaptureWriter> writer;
    bool active = false;
    std::vector<float> f32;
    std::vector<uint8_t> raw;
    // ADR 0010 part 1: the operand most recently written, so the Q, K and V
    // products of one layer share a single copy of their common input.
    const ggml_tensor* last_input = nullptr;
    int last_input_eval = -1;
    std::string last_input_file;
};

// Copy a contiguous f32/f16 range only while the capture transaction is healthy.
bool tensor_capture_read(TensorCaptureState& st, const ggml_tensor* t, uint64_t values,
                         size_t offset) {
    st.f32.resize(static_cast<size_t>(values));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, st.f32.data(), offset,
                                static_cast<size_t>(values) * sizeof(float));
        return !st.transfers.failed();
    }
    st.raw.resize(static_cast<size_t>(values) * sizeof(ggml_fp16_t));
    ggml_backend_tensor_get(t, st.raw.data(), offset, st.raw.size());
    if (st.transfers.failed())
        return false;
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(st.raw.data()), st.f32.data(),
                          static_cast<int64_t>(values));
    return true;
}

bool tensor_capture_is_weight_matmul(const ggml_tensor* t) {
    return t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
           tensor_capture_is_weight_name(tensor_capture_base_name(t->src[0]->name));
}

// Records one weight MUL_MAT with its activation operand, or a skip entry
// (which scripts/control-parity.py treats as a failed capture).
void tensor_capture_matmul(TensorCaptureState& st, const ggml_tensor* t, int eval) {
    TensorCaptureWriter& w = *st.writer;
    const ggml_tensor* in = t->src[1];
    const std::string weight = tensor_capture_base_name(t->src[0]->name);
    const std::string wtype = ggml_type_name(t->src[0]->type);
    const int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    const int64_t ine[4] = {in->ne[0], in->ne[1], in->ne[2], in->ne[3]};
    const auto usable = [](const ggml_tensor* x) {
        return (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && ggml_is_contiguous(x);
    };
    if (!usable(t) || !usable(in)) {
        w.skip(weight, "MUL_MAT", wtype, ne, "matmul operand not a contiguous float tensor");
        return;
    }
    const uint64_t out_values = tensor_capture_total(ne);
    const uint64_t in_values = tensor_capture_total(ine);
    const bool reuse = st.last_input == in && st.last_input_eval == eval;
    if (out_values == 0 || in_values == 0 || !w.fits(out_values + (reuse ? 0 : in_values))) {
        w.skip(weight, "MUL_MAT", wtype, ne,
               out_values == 0 || in_values == 0 ? "empty" : "budget exhausted");
        return;
    }
    if (!reuse) {
        if (!tensor_capture_read(st, in, in_values, 0))
            return;
        if (!w.write_input(st.f32.data(), in_values, st.last_input_file))
            return;
        st.last_input = in;
        st.last_input_eval = eval;
    }
    if (tensor_capture_read(st, t, out_values, 0))
        w.write_matmul(weight, wtype, ne, st.f32.data(), out_values, st.last_input_file, ine);
}

bool tensor_capture_eval(ggml_tensor* t, bool ask, void* user_data) {
    auto* st = static_cast<TensorCaptureState*>(user_data);
    if (!st || !st->active || !st->writer || st->writer->failed())
        return ask ? false : true;
    if (st->transfers.failed())
        return false;
    const TensorCaptureSpec& spec = st->writer->spec();
    const bool matched = tensor_capture_matches(spec, t->name);
    const bool matmul = st->writer->matmul_open() && tensor_capture_is_weight_matmul(t);
    const bool stop = st->writer->matmul_open() && spec.matmul_stop == t->name;
    if (!matched && !matmul && !stop)
        return ask ? false : true;
    if (ask)
        return true;
    if (matmul)
        tensor_capture_matmul(*st, t, st->writer->eval());
    if (st->transfers.failed())
        return false;
    st->writer->note_node(t->name);
    if (!matched)
        return true;

    const int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    const std::string op = ggml_op_desc(t);
    const std::string type = ggml_type_name(t->type);
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        st->writer->skip(t->name, op, type, ne, "unsupported type");
        return true;
    }
    if (!ggml_is_contiguous(t)) {
        st->writer->skip(t->name, op, type, ne, "non-contiguous");
        return true;
    }
    const uint64_t total = tensor_capture_total(ne);
    const uint64_t values = tensor_capture_values(st->writer->spec(), ne);
    if (values == 0 || !st->writer->fits(values)) {
        st->writer->skip(t->name, op, type, ne, values == 0 ? "empty" : "budget exhausted");
        return true;
    }
    const size_t esize = ggml_type_size(t->type);
    const size_t offset = static_cast<size_t>(total - values) * esize;
    if (!tensor_capture_read(*st, t, values, offset))
        return false;
    st->writer->write(t->name, op, type, ne, st->f32.data(), values);
    return true;
}

// Prefill for a capture run: one llama_decode per physical ubatch, so each
// graph evaluation is delimited explicitly (graph node names are not unique;
// Qcur-N, for instance, names several nodes). The batches reproduce the split
// a single llama_decode performs internally: consecutive n_ubatch slices from
// position 0 of sequence 0, with an output only for the final prompt token.
bool prefill_capture_ubatches(llama_context* ctx, const llama_token* tokens, int n_tokens,
                              TensorCaptureWriter& writer, InferenceWatchdog* wd, int& decode_rc) {
    const int n_ubatch = std::max(1, static_cast<int>(llama_n_ubatch(ctx)));
    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
    bool ok = true;
    for (int off = 0; ok && off < n_tokens; off += n_ubatch) {
        if (wd && wd->aborted()) {
            ok = false;
            break;
        }
        const int chunk = std::min(n_ubatch, n_tokens - off);
        batch.n_tokens = chunk;
        for (int i = 0; i < chunk; ++i) {
            batch.token[i] = tokens[off + i];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (off + i == n_tokens - 1) ? 1 : 0;
        }
        writer.begin_eval();
        decode_rc = gguf_decode_checked(ctx, batch);
        ok = decode_rc == 0;
        if (ok && wd)
            wd->note_prefill_chunk(off + chunk);
    }
    llama_batch_free(batch);
    return ok;
}

// Prefill for a per-position logit dump (ADR 0010 part 2): the same explicit
// ubatch split as a capture run, with an output requested at every kept
// position. Each kept row is appended to `out` straight after its ubatch.
bool prefill_dump_positions(llama_context* ctx, const llama_token* tokens, int n_tokens, int stride,
                            LogitPositionsWriter& out, InferenceWatchdog* wd, int& decode_rc) {
    const int n_ubatch = std::max(1, static_cast<int>(llama_n_ubatch(ctx)));
    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
    bool ok = true;
    for (int off = 0; ok && off < n_tokens; off += n_ubatch) {
        if (wd && wd->aborted()) {
            ok = false;
            break;
        }
        const int chunk = std::min(n_ubatch, n_tokens - off);
        batch.n_tokens = chunk;
        for (int i = 0; i < chunk; ++i) {
            batch.token[i] = tokens[off + i];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = logit_dump_keeps(off + i, n_tokens, stride) ? 1 : 0;
        }
        decode_rc = gguf_decode_checked(ctx, batch);
        ok = decode_rc == 0;
        for (int i = 0; ok && i < chunk; ++i)
            if (batch.logits[i])
                ok = out.append(off + i, llama_get_logits_ith(ctx, i));
        if (ok && wd)
            wd->note_prefill_chunk(off + chunk);
    }
    llama_batch_free(batch);
    return ok;
}

} // namespace

InferenceResult run_inference_llama(const InferenceParams& params) {
    InferenceResult res;

    // Catalogue GGUF entries resolve to the model DIRECTORY; llama loads a file.
    std::string lora_base;
    if (!params.lora_path.empty())
        lora_base = std::filesystem::path(params.lora_path).filename().string();
    std::string pick_err;
    const std::string abs_model_path =
        first_gguf_in_dir(resolve_model_path(params.model_path), lora_base, &pick_err);
    if (abs_model_path.empty()) {
        res.error_msg = !pick_err.empty() ? pick_err
                                          : "no .gguf file in model dir: " +
                                                resolve_model_path(params.model_path);
        log_output("[xllama] " + res.error_msg + "\n");
        if (params.on_status)
            params.on_status("error: " + res.error_msg);
        return res;
    }

    llama_model_params mparams = llama_model_default_params();
    // Layers asked of the d3d12 backend; > 0 selects the GPU context and
    // pools below. res.gpu_layers is set to what was placed after the load.
    const int gpu_layers = apply_gguf_gpu_layers(params.n_gpu_layers, mparams, abs_model_path);

    if (params.on_status)
        params.on_status("loading model");

    install_llama_log();
    // Upstream t_load_ms is revised after the first evaluation and can include
    // prefill. Time the same boundary as the ORT path: model creation itself.
    const auto load_start = std::chrono::steady_clock::now();
    llama_model* raw_model = gguf_load_checked(abs_model_path.c_str(), mparams);
    res.t_load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start)
            .count();
    log_gguf_ws("after model load");
    if (!raw_model) {
        res.error_msg = "failed to load model: " + abs_model_path;
        log_output("[xllama] " + res.error_msg + "\n");
        if (params.on_status)
            params.on_status("error: " + res.error_msg);
        return res;
    }
    LlamaModelPtr model(raw_model);
    log_output("[xllama] model loaded\n");
    res.gpu_layers = gguf_placed_gpu_layers(gpu_layers, model.get());
    if (gpu_layers > 0) {
        const GpuMemInfo gpu = gpu_mem_info();
        if (gpu.available) {
            res.gpu_mem_mb = gpu.current_mb;
            res.gpu_budget_mb = gpu.budget_mb;
            log_output("[xllama] gpu-mem post-load: current=" + std::to_string(gpu.current_mb) +
                       "MB budget=" + std::to_string(gpu.budget_mb) + "MB\n");
        }
    }

    LlamaAdapterLoraPtr adapter;
    if (!params.lora_path.empty()) {
        llama_adapter_lora* raw_ad = gguf_adapter_checked(model.get(), params.lora_path.c_str());
        if (!raw_ad) {
            res.error_msg = "failed to load LoRA adapter: " + params.lora_path;
            log_output("[xllama] " + res.error_msg + "\n");
            if (params.on_status)
                params.on_status("error: " + res.error_msg);
            return res;
        }
        adapter.reset(raw_ad);
        log_output("[xllama] LoRA adapter loaded (runtime)\n");
    }

    if (params.on_status)
        params.on_status("decoding");

    const int n_threads = params.n_threads > 0 ? params.n_threads : detect_threads_llama();

    // The session's context rule (#570): the request, capped at the model's
    // trained context. Above it llama.cpp only warns and the model runs past
    // what it was trained on.
    const int n_ctx_train = gguf_context_length(abs_model_path);
    const int n_ctx = bound_gguf_n_ctx(params.n_ctx, n_ctx_train);
    if (n_ctx < session_n_ctx(params.n_ctx))
        log_output("[xllama] n_ctx " + std::to_string(session_n_ctx(params.n_ctx)) +
                   " capped at the model's trained context " + std::to_string(n_ctx) + "\n");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_threads = n_threads;
    // Prefill runs on n_threads_batch (default 4, independent of n_threads) —
    // see LlamaSession::generate and #168.
    cparams.n_threads_batch = n_threads;
    if (params.n_batch > 0)
        cparams.n_batch = static_cast<uint32_t>(params.n_batch);
    if (params.n_ubatch > 0)
        cparams.n_ubatch = static_cast<uint32_t>(params.n_ubatch);
    uint32_t outputs_max = gguf_gpu_outputs_max(false, params.prompt_lookup);
    if (params.dump_logits_stride > 0 && !params.dump_logits_path.empty()) {
        // A per-position dump asks for many logits rows per ubatch; the GPU
        // path's one-row reserve would make llama.cpp assert on the first one.
        const int rows = logit_dump_rows_per_ubatch(static_cast<int>(cparams.n_ubatch),
                                                    params.dump_logits_stride);
        outputs_max = std::max(outputs_max, static_cast<uint32_t>(rows));
    }
    apply_gguf_gpu_context(gpu_layers, cparams, outputs_max);
    // #420: intermediate tensor capture. Off unless both a directory and a
    // spec are given; a bad spec or directory fails the run instead of
    // silently producing an empty capture.
    TensorCaptureState capture;
    if (!params.tensor_capture_dir.empty() || !params.tensor_capture_spec.empty()) {
        TensorCaptureSpec spec;
        std::string err;
        if (params.tensor_capture_dir.empty() || params.tensor_capture_spec.empty())
            err = "tensor capture needs both a directory and a spec";
        else if (parse_tensor_capture_spec(params.tensor_capture_spec, spec, err)) {
            std::error_code ec;
            std::filesystem::create_directories(params.tensor_capture_dir, ec);
            if (ec || !std::filesystem::is_directory(params.tensor_capture_dir))
                err = "tensor capture directory unavailable: " + params.tensor_capture_dir;
        }
        if (!err.empty()) {
            res.error_msg = err;
            log_output("[xllama] " + err + "\n");
            return res;
        }
        capture.writer = std::make_unique<TensorCaptureWriter>(params.tensor_capture_dir, spec);
        cparams.cb_eval = tensor_capture_eval;
        cparams.cb_eval_user_data = &capture;
        log_output("[xllama] tensor capture: dir=" + params.tensor_capture_dir +
                   " spec=" + params.tensor_capture_spec + "\n");
    }
    if (params.n_batch > 0 || params.n_ubatch > 0)
        log_output("[xllama] prefill batch override: n_batch=" + std::to_string(cparams.n_batch) +
                   " n_ubatch=" + std::to_string(cparams.n_ubatch) + "\n");
    if (params.flash_attn == 0 || params.flash_attn == 1) {
        cparams.flash_attn_type =
            params.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        log_output(std::string("[xllama] flash attention: ") + (params.flash_attn ? "on" : "off") +
                   " (#582)\n");
    }
    const llama_flash_attn_type fa_requested = cparams.flash_attn_type;
    if (params.kv_q8) {
        // #171: q8_0 KV needs flash attention (quantized V throws without it);
        // mirror LlamaSession — force FA, fall back below if the arch refuses.
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        log_output("[xllama] KV cache: q8_0 + flash attention (#171)\n");
    }

    // What the admission is judged against: the working set with the weights
    // loaded and no context yet, as LlamaSession sees it. Read here, where it
    // costs nothing; the verdict itself is computed after the measurement
    // (report_admission below), because its dry run would otherwise sit inside
    // the window peak_ws_mb covers and move a measured column.
    const std::size_t host_in_use_before_context_mb = working_set_mb();

    GgufCpuThreadpools cpu_pools; // outlives ctx below (llama_gpu.h)
    llama_context* raw_ctx = llama_init_from_model(model.get(), cparams);
    if (!raw_ctx && params.kv_q8) {
        log_output("[xllama] q8_0 KV context failed — falling back to default cache types\n");
        cparams.type_k = llama_context_default_params().type_k;
        cparams.type_v = llama_context_default_params().type_v;
        cparams.flash_attn_type = fa_requested;
        raw_ctx = llama_init_from_model(model.get(), cparams);
    }
    if (!raw_ctx) {
        res.error_msg = "failed to create context";
        log_output("[xllama] failed to create context\n");
        return res;
    }
    LlamaContextPtr ctx(raw_ctx);
    log_gguf_ws("after context");
    cpu_pools.attach(gpu_layers, ctx.get(), static_cast<int>(cparams.n_threads),
                     static_cast<int>(cparams.n_threads_batch));
    if (gpu_layers > 0) {
        res.gpu_weight_bytes = gguf_d3d12_weight_bytes(ctx.get());
        log_gguf_gpu_placement(res.gpu_layers, gpu_layers, res.gpu_weight_bytes);
    }

    if (adapter) {
        llama_adapter_lora* arr[1] = {adapter.get()};
        float scales[1] = {params.lora_scale};
        if (llama_set_adapters_lora(ctx.get(), arr, 1, scales) != 0) {
            res.error_msg = "llama_set_adapters_lora failed";
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
    }

    const llama_vocab* vocab = llama_model_get_vocab(model.get());

    std::vector<llama_token> tokens;
    if (const char* tokenize_error = tokenize_run_prompt(vocab, params, tokens)) {
        res.error_msg = tokenize_error;
        log_output("[xllama] " + res.error_msg + "\n");
        return res;
    }

    log_output(("[xllama] prompt tokens: " + std::to_string(tokens.size()) + "\n").c_str());
    const auto t_prompt0 = std::chrono::steady_clock::now();
    // Prefill chunking and the context guard live in decode_loop.h — see there
    // for why an oversized logical batch aborts rather than erroring.
    const int n_prompt_tokens = static_cast<int>(tokens.size());
    const int n_ctx_active = static_cast<int>(llama_n_ctx(ctx.get()));
    // What the run uses, not what it asked for: llama.cpp raises a context
    // below its minimum, so the request alone would misreport it.
    res.n_ctx = n_ctx_active;
    if (n_prompt_tokens + 1 > n_ctx_active) {
        res.error_msg = context_overflow_message(n_prompt_tokens, n_ctx_active);
        log_output(("[xllama] " + res.error_msg + "\n").c_str());
        return res;
    }
    InferenceWatchdog wd(params.progress(), params.abort_flag);
    // #421: bracket the backend counters by phase. Only a GPU-layer run
    // touches the D3D12 device; a CPU run reports nothing rather than zeros.
    D3d12PhaseMeter d3d12_meter(gpu_layers);
    std::unique_ptr<LogitPositionsWriter> positions;
    if (params.dump_logits_stride > 0 && !params.dump_logits_path.empty()) {
        if (capture.writer) {
            res.error_msg = "a per-position logit dump cannot be combined with tensor capture";
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
        positions = std::make_unique<LogitPositionsWriter>(params.dump_logits_path,
                                                           llama_vocab_n_tokens(vocab));
    }
    wd.enter_prefill(n_prompt_tokens);
    capture.active = static_cast<bool>(capture.writer);
    int prefill_rc = 0;
    bool prefill_ok = false;
    if (capture.writer)
        prefill_ok = prefill_capture_ubatches(ctx.get(), tokens.data(), n_prompt_tokens,
                                              *capture.writer, &wd, prefill_rc);
    else if (positions)
        prefill_ok = prefill_dump_positions(ctx.get(), tokens.data(), n_prompt_tokens,
                                            params.dump_logits_stride, *positions, &wd, prefill_rc);
    else
        prefill_ok =
            prefill_chunked(ctx.get(), tokens.data(), n_prompt_tokens, &wd, 0, &prefill_rc);
    capture.active = false;
    if (positions) {
        const bool written =
            prefill_ok && positions->finish(abs_model_path, params.prompt, "llama.cpp",
                                            params.dump_logits_stride, n_prompt_tokens);
        log_output("[xllama] logit positions: " + std::to_string(positions->positions()) +
                   " stride=" + std::to_string(params.dump_logits_stride) +
                   (written ? "" : " FAILED") + "\n");
        if (prefill_ok && !written) {
            res.error_msg = "per-position logit dump failed";
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
    }
    if (capture.writer) {
        log_output("[xllama] tensor capture: records=" + std::to_string(capture.writer->records()) +
                   " skipped=" + std::to_string(capture.writer->skipped()) +
                   " bytes=" + std::to_string(capture.writer->bytes_written()) +
                   (capture.writer->failed() ? " FAILED" : "") + "\n");
        if (prefill_ok && (capture.writer->failed() || capture.writer->records() == 0)) {
            res.error_msg = capture.writer->failed() ? "tensor capture write failed"
                                                     : "tensor capture matched no tensor";
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
    }
    if (!prefill_ok) {
        fail_prefill(res, prefill_rc, wd, params.abort_reason);
        log_output(("[xllama] " + res.error_msg + "\n").c_str());
        return res;
    }
    const double prompt_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prompt0)
            .count();
    wd.prefill_done(n_prompt_tokens, prompt_ms);
    res.d3d12_prefill = d3d12_meter.take("prefill");

    // Logit-parity dump: capture the last prefill-token logits (one deterministic
    // forward pass, no autoregressive drift) before any sampling touches them.
    if (!params.dump_logits_path.empty()) {
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const float* logits = llama_get_logits_ith(ctx.get(), -1);
        if (logits) {
            // Detokenize argmax so the sidecar can catch tokenizer/vocab misalignment.
            int top1_id = 0;
            float top1_val = logits[0];
            for (int i = 1; i < n_vocab; ++i)
                if (logits[i] > top1_val) {
                    top1_val = logits[i];
                    top1_id = i;
                }
            char pbuf[256] = {};
            int plen = llama_token_to_piece(vocab, top1_id, pbuf, sizeof(pbuf) - 1, 0, false);
            std::string top1_piece = plen > 0 ? std::string(pbuf, static_cast<size_t>(plen)) : "";
            if (write_logit_dump(params.dump_logits_path, logits, n_vocab, abs_model_path,
                                 params.prompt, "llama.cpp", params.greedy, top1_piece))
                log_output("[xllama] logits dumped to " + params.dump_logits_path + "\n");
            else
                log_output("[xllama] WARN: logit dump failed: " + params.dump_logits_path + "\n");
        }
    }

    const llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    LlamaSamplerPtr sampler(llama_sampler_chain_init(sparams));
    // Shared with Session — see src/bridge/sampler_chain.h. Before #125 this
    // path built temp -> dist and nothing else: no top_k, no top_p, no
    // repetition penalty, so a CLI run could not reproduce a GUI generation
    // even given identical flags. Greedy (including temperature 0) is handled
    // inside the builder.
    add_sampler_stages(sampler.get(), params.sampling(), vocab);

    const auto t_gen0 = std::chrono::steady_clock::now();
    DecodeLoopParams dlp;
    dlp.ctx = ctx.get();
    dlp.sampler = sampler.get();
    dlp.vocab = vocab;
    // The session's generation rule: no more tokens than the context has room
    // for. Before, a request larger than the room ran into the end of the
    // context and the decode failed.
    const int n_predict_eff = generation_room(params.n_predict, n_ctx_active, n_prompt_tokens);
    if (n_predict_eff < params.n_predict)
        log_output("[xllama] n_predict " + std::to_string(params.n_predict) + " bounded to " +
                   std::to_string(n_predict_eff) + " by the context (" +
                   std::to_string(n_ctx_active) + " tokens, " + std::to_string(n_prompt_tokens) +
                   " in the prompt)\n");
    dlp.n_predict = n_predict_eff;
    dlp.stop_sequences = &params.stop_sequences;
    dlp.abort_flag = params.abort_flag;
    dlp.on_token = params.on_token;
    dlp.echo_stdout = params.echo_stdout;
    dlp.decode_start = t_gen0;
    dlp.prompt_lookup = params.prompt_lookup;
    dlp.ignore_eog = params.ignore_eog;
    // Prefill has finished. Lookup can append directly to the prompt buffer.
    dlp.token_history = params.prompt_lookup ? &tokens : nullptr;
    dlp.watchdog = &wd;
    // #680: the same reasoning budget as Session::generate.
    ReasoningBudgetMeter budget(
        params.reasoning_budget,
        !thinking_prefill_at_end(params.prompt, ThinkingMarkup::ThinkTags).empty());
    const std::vector<llama_token> reasoning_close =
        params.reasoning_budget >= 0 ? tokenize_reasoning_close(vocab) : std::vector<llama_token>{};
    if (params.reasoning_budget >= 0) {
        dlp.reasoning_budget = &budget;
        dlp.reasoning_close = &reasoning_close;
    }
    wd.enter_decode(n_predict_eff);
    const DecodeLoopResult dlr = decode_loop(dlp, res.output_text);
    res.d3d12_decode = d3d12_meter.take("decode");
    if (params.echo_stdout)
        std::fputc('\n', stdout);

    const double gen_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
            .count();
    res.t_p_eval_ms = prompt_ms;
    res.t_eval_ms = gen_ms;
    res.t_first_token_ms = dlr.first_token_ms > 0.0 ? prompt_ms + dlr.first_token_ms : 0.0;
    res.n_p_eval = n_prompt_tokens;
    res.n_prompt = res.n_p_eval;
    res.peak_ws_mb = peak_working_set_mb();
    finish_decode(dlr, res, wd, params.abort_reason);
    if (!res.success) {
        log_output("[xllama] " + res.error_msg + "\n");
        return res;
    }
    if (const std::string note = decode_abort_note(res); !note.empty())
        log_output("[xllama] " + note + "\n");

    char log_buf[320];
    snprintf(log_buf, sizeof(log_buf),
             "[xllama] done: load=%.0fms prompt=%.1f tok/s decode=%.1f tok/s peak=%zuMB"
             " drafted=%d spec_accept=%d\n",
             res.t_load_ms,
             res.n_p_eval > 0 && res.t_p_eval_ms > 0
                 ? static_cast<double>(res.n_p_eval) / (res.t_p_eval_ms / 1000.0)
                 : 0.0,
             res.n_eval > 0 && res.t_eval_ms > 0
                 ? static_cast<double>(res.n_eval) / (res.t_eval_ms / 1000.0)
                 : 0.0,
             res.peak_ws_mb, res.n_drafted, res.n_spec_accepted);
    log_output(log_buf);

    // The session's memory admission for the context this run created. Reported,
    // not enforced (#1071): the GUI and the LAN API refuse a load that does not
    // fit; a benchmark or probe run stays reproducible and its log says what the
    // app would have answered. Every measured value is already in |res|, so the
    // dry run cannot change one. The weights were resident before the context,
    // so the estimate charges only the context and compute buffers, against the
    // working set read at that point; a GPU-layer run uses the post-load GPU
    // reading taken above.
    {
        const std::optional<SessionMemory> need =
            estimate_session_memory(abs_model_path, mparams, cparams, /*weights_resident=*/true);
        if (need) {
            const MemoryVerdict verdict =
                admit_session_memory(*need, res.n_ctx, host_in_use_before_context_mb,
                                     app_memory_limit_mb(), res.gpu_mem_mb, res.gpu_budget_mb);
            res.memory_admission = verdict;
            log_output(std::string("[xllama] admission (reported, not enforced): ") +
                       (verdict.ok ? "would admit" : "would refuse: " + verdict.message) +
                       ", host " + std::to_string(need->host_mb()) + " MB, device " +
                       std::to_string(need->device_mb) + " MB, n_ctx " + std::to_string(res.n_ctx) +
                       "\n");
        } else {
            log_output("[xllama] admission (reported, not enforced): memory dry run failed\n");
        }
    }

    return res;
}
} // namespace detail

} // namespace xllama

#endif // XLLAMA_USE_LLAMA

// ---------------------------------------------------------------------------
// Public entry: dispatch to the compiled backend(s).
// ---------------------------------------------------------------------------
namespace xllama {

InferenceResult run_inference(const InferenceParams& params) {
#if defined(XLLAMA_USE_ORT) && defined(XLLAMA_USE_LLAMA)
    // Layout-aware Auto (same helper as Session) so bench paths using bare
    // model names from model.txt also dispatch correctly for GGUF layouts.
    if (model_uses_llama_backend(params.model_path))
        return detail::run_inference_llama(params);
    if (!params.tensor_capture_dir.empty() || !params.tensor_capture_spec.empty()) {
        InferenceResult res;
        res.error_msg = "tensor capture is only available on the llama.cpp path";
        return res;
    }
    return detail::run_inference_ort(params);
#elif defined(XLLAMA_USE_ORT)
    if (!params.tensor_capture_dir.empty() || !params.tensor_capture_spec.empty()) {
        InferenceResult res;
        res.error_msg = "tensor capture is only available on the llama.cpp path";
        return res;
    }
    return detail::run_inference_ort(params);
#else // XLLAMA_USE_LLAMA
    return detail::run_inference_llama(params);
#endif
}

} // namespace xllama
