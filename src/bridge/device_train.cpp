// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Lane B engine — see include/xllama/device_train.h for the contract and
// docs/training-architecture.md §Lane B for the design + memory budget.

#include "xllama/device_train.h"

#include "xllama/chat_prompt.h"
#include "xllama/json_utils.h"
#include "xllama/llama_raii.h"
#include "xllama/platform.h"
#include "xllama/preference_capture.h"
#include "xllama/session.h"
#include "xllama/training.h"

#include "device_train_context.h"

#include "hash/hash.h"

#include "ggml-backend.h"
#include "ggml-opt.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama_gpu.h" // install_llama_log

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace xllama {
namespace {

#ifdef XLLAMA_DEVICE_TRAIN
void status(const DeviceTrainCallbacks& cb, const std::string& line) {
    if (cb.on_status)
        cb.on_status(line);
}
#endif

// Render one chat sample into a training document with the model's template:
// completed history turns + final user turn + assistant generation header +
// the target assistant text + the closing delimiter.
std::string render_sample(const ChatFormat& fmt, const PreferenceSample& sample) {
    std::vector<ChatTurn> history;
    std::string pending_user;
    std::string final_user;
    std::string final_assistant;
    for (const auto& [role, content] : sample.messages) {
        if (role == "user") {
            pending_user = content;
        } else if (role == "assistant" && !pending_user.empty()) {
            history.push_back(ChatTurn{pending_user, content});
            pending_user.clear();
        }
    }
    if (history.empty())
        return {};
    final_user = history.back().user;
    final_assistant = history.back().assistant;
    if (sample.label == "correction") // parse_preference_sample: never blank here
        final_assistant = sample.preferred_assistant;
    history.pop_back();
    // Same default system prompt as the chat UI / API endpoint.
    std::string doc = fmt.render_prompt("You are a helpful AI assistant.", history, final_user);
    doc += final_assistant;
    doc += fmt.assistant_close();
    return doc;
}

#ifdef XLLAMA_DEVICE_TRAIN

struct OptDatasetFree {
    void operator()(ggml_opt_dataset* d) const {
        ggml_opt_dataset_free(d);
    }
};
using OptDatasetPtr = std::unique_ptr<ggml_opt_dataset, OptDatasetFree>;

// --- param filter trampoline (llama_opt_param_filter has userdata) ---

// The filter's patterns, and the tensors it accepted (llama_set_param may still
// skip one: the trained set is those with GGML_TENSOR_FLAG_PARAM after init).
struct ParamFilter {
    std::vector<std::string> patterns;
    std::vector<ggml_tensor*> accepted;
};

bool param_filter_cb(const struct ggml_tensor* tensor, void* userdata) {
    auto* filter = static_cast<ParamFilter*>(userdata);
    if (!device_train_tensor_matches(ggml_get_name(tensor), filter->patterns))
        return false;
    filter->accepted.push_back(const_cast<ggml_tensor*>(tensor));
    return true;
}

// A copy of the trained tensors' values, to export an earlier epoch's weights.
struct WeightSnapshot {
    std::vector<ggml_tensor*> tensors;
    std::vector<std::vector<std::uint8_t>> data;

    void take() {
        data.resize(tensors.size());
        for (size_t i = 0; i < tensors.size(); ++i) {
            data[i].resize(ggml_nbytes(tensors[i]));
            ggml_backend_tensor_get(tensors[i], data[i].data(), 0, data[i].size());
        }
    }
    void restore() const {
        for (size_t i = 0; i < tensors.size(); ++i)
            ggml_backend_tensor_set(tensors[i], data[i].data(), 0, data[i].size());
    }
};

// --- constant-LR optimizer params ---

struct OptPars {
    float lr = 2e-4f;
};

ggml_opt_optimizer_params opt_pars_cb(void* userdata) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    const auto* op = static_cast<const OptPars*>(userdata);
    p.adamw.alpha = op->lr;
    p.sgd.alpha = op->lr;
    return p;
}

// --- abort trampoline: the CPU backend polls it between graph nodes ---

bool abort_requested_cb(void* userdata) {
    return static_cast<const std::atomic<bool>*>(userdata)->load();
}

// --- epoch progress trampoline ---
// ggml_opt_epoch_callback carries no userdata, so the active run parks its
// callback state here. run_device_train_job is documented not concurrency-safe.

struct ProgressState {
    const DeviceTrainCallbacks* cb = nullptr;
    int epoch = 0;
    int epochs = 0;
    std::chrono::steady_clock::time_point t_start;
    double train_started_s = 0.0;
    double retention_base = 0.0;
};

ProgressState g_progress; // NOLINT: single active run by contract

void epoch_progress_cb(bool train, ggml_opt_context_t /*opt_ctx*/, ggml_opt_dataset_t /*dataset*/,
                       ggml_opt_result_t result, int64_t ibatch, int64_t ibatch_max,
                       int64_t /*t_start_us*/) {
    if (!train || !g_progress.cb || !g_progress.cb->on_progress)
        return;
    DeviceTrainProgress p;
    p.stage = TrainStage::Train;
    p.epoch = g_progress.epoch;
    p.epochs = g_progress.epochs;
    p.ibatch = ibatch;
    p.ibatch_max = ibatch_max;
    p.elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - g_progress.t_start)
            .count();
    p.train_started_s = g_progress.train_started_s;
    p.retention_base = g_progress.retention_base;
    double unc = 0.0;
    ggml_opt_result_loss(result, &p.loss, &unc);
    g_progress.cb->on_progress(p);
}

// --- prepare stage: selective f32 upcast of the base GGUF ---
// llama_opt only trains GGML_TYPE_F32 tensors (llama_set_param skips the
// rest), so every tensor selected by param_filter must be stored as f32 in
// the GGUF the train loop loads. Everything else keeps its original type
// (frozen forward works on f16/quantized weights).

bool prepare_mixed_gguf(const std::string& base_gguf, const std::vector<std::string>& patterns,
                        const std::string& out_path, const DeviceTrainCallbacks& cb,
                        std::string* err) {
    ggml_context* data_ctx = nullptr;
    gguf_init_params iparams{/*no_alloc=*/false, /*ctx=*/&data_ctx};
    gguf_context* src = gguf_init_from_file(base_gguf.c_str(), iparams);
    if (!src || !data_ctx) {
        if (err)
            *err = "prepare: cannot read base GGUF: " + base_gguf;
        if (src)
            gguf_free(src);
        return false;
    }

    gguf_context* dst = gguf_init_empty();
    gguf_set_kv(dst, src); // carry all metadata (arch, hparams, tokenizer, …)

    // Fail fast on filters the current llama.cpp pin cannot train (see
    // device_train_unsupported_reason) instead of aborting inside ggml.
    int last_block = -1;
    {
        const int64_t arch_key = gguf_find_key(src, "general.architecture");
        if (arch_key >= 0) {
            const std::string arch = gguf_get_val_str(src, arch_key);
            const int64_t bc_key = gguf_find_key(src, (arch + ".block_count").c_str());
            if (bc_key >= 0)
                last_block = static_cast<int>(gguf_get_val_u32(src, bc_key)) - 1;
        }
    }
    if (last_block < 0) {
        if (err)
            *err = "prepare: cannot determine the model's last transformer block";
        ggml_free(data_ctx);
        gguf_free(src);
        gguf_free(dst);
        return false;
    }

    std::vector<std::unique_ptr<float[]>> upcast_buffers;
    // Meta-only context for the f32 twins; data points into upcast_buffers.
    const size_t n_tensors = static_cast<size_t>(gguf_get_n_tensors(src));
    ggml_init_params mparams{/*mem_size=*/(n_tensors + 2) * ggml_tensor_overhead(),
                             /*mem_buffer=*/nullptr, /*no_alloc=*/true};
    ggml_context* meta_ctx = ggml_init(mparams);

    int64_t upcast_count = 0;
    int64_t trainable_elems = 0;
    // Iterate the GGUF tensor index, not data_ctx: gguf_init_from_file also
    // creates a raw data-blob tensor in the context that is not a weight.
    for (int64_t i = 0; i < gguf_get_n_tensors(src); ++i) {
        const char* name = gguf_get_tensor_name(src, i);
        ggml_tensor* t = ggml_get_tensor(data_ctx, name);
        if (!t)
            continue;
        const bool trainable = device_train_tensor_matches(name, patterns);
        if (trainable && last_block >= 0) {
            const std::string reason = device_train_unsupported_reason(name, last_block);
            if (!reason.empty()) {
                if (err)
                    *err = std::string("prepare: param_filter selects ") + name + ": " + reason;
                ggml_free(meta_ctx);
                ggml_free(data_ctx);
                gguf_free(src);
                gguf_free(dst);
                return false;
            }
        }
        if (!trainable || t->type == GGML_TYPE_F32) {
            if (trainable)
                trainable_elems += ggml_nelements(t);
            gguf_add_tensor(dst, t);
            continue;
        }
        const ggml_type_traits* traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            if (err)
                *err = std::string("prepare: no f32 conversion for tensor type of ") + name;
            ggml_free(meta_ctx);
            ggml_free(data_ctx);
            gguf_free(src);
            gguf_free(dst);
            return false;
        }
        const int64_t ne = ggml_nelements(t);
        upcast_buffers.emplace_back(new float[ne]);
        float* buf = upcast_buffers.back().get();
        traits->to_float(t->data, buf, ne);

        ggml_tensor* f32 = ggml_new_tensor(meta_ctx, GGML_TYPE_F32, ggml_n_dims(t), t->ne);
        ggml_set_name(f32, name);
        f32->data = buf;
        gguf_add_tensor(dst, f32);
        ++upcast_count;
        trainable_elems += ne;
    }

    bool ok = true;
    if (trainable_elems == 0) {
        if (err)
            *err = "prepare: param_filter matches no tensors in the base GGUF";
        ok = false;
    } else if (!gguf_write_to_file(dst, out_path.c_str(), /*only_meta=*/false)) {
        if (err)
            *err = "prepare: cannot write " + out_path;
        ok = false;
    } else {
        std::ostringstream os;
        os << "prepare: " << out_path << " (" << upcast_count << " tensors upcast to f32, "
           << trainable_elems << " trainable elements)";
        status(cb, os.str());
    }

    ggml_free(meta_ctx);
    ggml_free(data_ctx);
    gguf_free(src);
    gguf_free(dst);
    return ok;
}

std::string resolve_base_gguf(const std::string& base_model, std::string* err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_regular_file(base_model, ec))
        return base_model;
    if (fs::is_directory(base_model, ec)) {
        for (const auto& e : fs::directory_iterator(base_model, ec)) {
            if (e.path().extension() == ".gguf")
                return e.path().string();
        }
    }
    if (err)
        *err = "base_model is not a GGUF file or a directory containing one: " + base_model;
    return {};
}

void write_result_json(const std::string& out_dir, const TrainingResult& r) {
    std::ofstream out(out_dir + "/result.json");
    if (!out)
        return;
    out << "{\n  \"success\": " << (r.success ? "true" : "false") << ",\n  \"stages\": [";
    for (size_t i = 0; i < r.stages_completed.size(); ++i) {
        out << (i ? ", " : "") << "\"" << training_stage_name(r.stages_completed[i]) << "\"";
    }
    out << "],\n  \"aborted\": " << (r.aborted ? "true" : "false") << ",\n";
    out << "  \"merged_gguf\": \"" << json_escape(r.merged_gguf_path) << "\",\n";
    out << "  \"last_loss\": " << r.last_loss << ",\n";
    out << "  \"wall_seconds\": " << r.wall_seconds << ",\n";
    out << "  \"peak_ws_mb\": " << r.peak_ws_mb << ",\n";
    out << "  \"retention_loss_base\": " << r.retention_loss_base << ",\n";
    out << "  \"retention_loss_trained\": " << r.retention_loss_trained << ",\n";
    out << "  \"heldout\": {\"loss_base\": " << r.heldout_loss_base
        << ", \"loss_trained\": " << r.heldout_loss_trained << ", \"loss_by_epoch\": [";
    for (size_t i = 0; i < r.heldout_loss_by_epoch.size(); ++i)
        out << (i ? ", " : "") << r.heldout_loss_by_epoch[i];
    out << "], \"best_epoch\": " << r.best_epoch << ", \"epochs_run\": " << r.epochs_run << "},\n";
    const TrainDatasetStats& d = r.dataset;
    out << "  \"dataset\": {\"sha256\": \"" << d.sha256 << "\", \"bytes\": " << d.bytes
        << ", \"samples_read\": " << d.samples_read
        << ", \"skipped_dislike\": " << d.skipped_dislike
        << ", \"skipped_origin\": " << d.skipped_origin
        << ", \"duplicates_dropped\": " << d.duplicates_dropped
        << ", \"refused_control_tokens\": " << d.refused_control_tokens
        << ", \"samples_used\": " << d.samples_used
        << ", \"samples_heldout\": " << d.samples_heldout << ", \"tokens\": " << d.tokens << "},\n";
    out << "  \"error\": \"" << json_escape(r.error_msg) << "\"\n}\n";
}

// Tokenize one document with BOS and append it.
bool append_doc_tokens(const llama_vocab* vocab, const std::string& doc,
                       std::vector<llama_token>& tokens) {
    std::vector<llama_token> doc_tokens(doc.size() + 8);
    int n = llama_tokenize(vocab, doc.c_str(), static_cast<int32_t>(doc.size()), doc_tokens.data(),
                           static_cast<int32_t>(doc_tokens.size()), /*add_special=*/true,
                           /*parse_special=*/true);
    if (n < 0) {
        doc_tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, doc.c_str(), static_cast<int32_t>(doc.size()), doc_tokens.data(),
                           static_cast<int32_t>(doc_tokens.size()), /*add_special=*/true,
                           /*parse_special=*/true);
    }
    if (n <= 0)
        return false;
    tokens.insert(tokens.end(), doc_tokens.begin(), doc_tokens.begin() + n);
    return true;
}

// True when any text tokenizes (specials parsed, as the rendered document is)
// to a token the vocabulary marks as control.
bool device_train_has_control_token(const llama_vocab* vocab,
                                    const std::vector<std::string>& texts) {
    std::vector<llama_token> ids;
    for (const auto& text : texts) {
        ids.assign(text.size() + 8, 0);
        int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), ids.data(),
                               static_cast<int32_t>(ids.size()), /*add_special=*/false,
                               /*parse_special=*/true);
        if (n < 0) {
            ids.resize(static_cast<size_t>(-n));
            n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), ids.data(),
                               static_cast<int32_t>(ids.size()), false, true);
        }
        for (int i = 0; i < n; ++i) {
            if (llama_vocab_get_attr(vocab, ids[static_cast<size_t>(i)]) & LLAMA_TOKEN_ATTR_CONTROL)
                return true;
        }
    }
    return false;
}

// Next-token dataset of n_ctx-token windows at stride n_ctx/2, the layout of
// common_opt_dataset_init (no common dep). llama_opt_epoch needs one window at
// least, so a short token stream is tiled up to 2*n_ctx + 2 tokens.
// Null when tokens is empty or the allocation fails.
ggml_opt_dataset_t make_window_dataset(std::vector<llama_token> tokens, uint32_t n_ctx) {
    if (tokens.empty())
        return nullptr;
    const size_t min_tokens = static_cast<size_t>(n_ctx) * 2 + 2;
    const std::vector<llama_token> tile = tokens;
    while (tokens.size() < min_tokens) {
        const size_t count = std::min(tile.size(), min_tokens - tokens.size());
        tokens.insert(tokens.end(), tile.begin(), tile.begin() + count);
    }
    const int64_t ne_datapoint = static_cast<int64_t>(n_ctx);
    const int64_t stride = ne_datapoint / 2;
    // Window i reads tokens [i*stride, i*stride + n_ctx]: the last start is the
    // largest multiple of stride that still leaves n_ctx + 1 tokens.
    const int64_t ndata = (static_cast<int64_t>(tokens.size()) - ne_datapoint - 1) / stride + 1;
    ggml_opt_dataset_t dataset = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint,
                                                       ne_datapoint, ndata, /*ndata_shard=*/1);
    if (!dataset)
        return nullptr;
    llama_token* data = static_cast<llama_token*>(ggml_opt_dataset_data(dataset)->data);
    llama_token* labels = static_cast<llama_token*>(ggml_opt_dataset_labels(dataset)->data);
    for (int64_t i = 0; i < ndata; ++i) {
        std::memcpy(data + i * ne_datapoint, tokens.data() + i * stride,
                    ne_datapoint * sizeof(llama_token));
        std::memcpy(labels + i * ne_datapoint, tokens.data() + i * stride + 1,
                    ne_datapoint * sizeof(llama_token));
    }
    return dataset;
}

// Mean next-token loss over a whole dataset, no weight update.
double dataset_loss(llama_context* lctx, ggml_opt_dataset_t dataset) {
    ggml_opt_result_t result = ggml_opt_result_init();
    llama_opt_epoch(lctx, dataset, /*result_train=*/nullptr, result, /*idata_split=*/0,
                    /*callback_train=*/nullptr, /*callback_eval=*/nullptr);
    double loss = 0.0, unc = 0.0;
    ggml_opt_result_loss(result, &loss, &unc);
    ggml_opt_result_free(result);
    return loss;
}

// The base model's answers to kRetentionPrompts, one rendered document each.
std::vector<std::string> generate_retention_reference(const std::string& base_gguf,
                                                      const std::string& model_id,
                                                      std::string* err) {
    SessionParams sp;
    sp.model_path = base_gguf;
    sp.backend = Backend::LlamaCpp;
    sp.n_ctx = kDefaultNCtx;
    std::string serr;
    auto session = Session::create(sp, &serr);
    if (!session) {
        if (err)
            *err = "retention: cannot load base model: " + serr;
        return {};
    }
    const ChatFormat fmt = chat_format_for(model_id);
    std::vector<std::string> docs;
    for (const char* prompt : kRetentionPrompts) {
        GenerateParams gp;
        gp.prompt = fmt.render_prompt(kDefaultSystemPrompt, {}, prompt);
        gp.stop_sequences = fmt.stop_sequences;
        gp.n_predict = kRetentionPredictTokens;
        gp.seed = kRetentionSeed;
        const auto res = session->generate(gp);
        if (res.output_text.empty())
            continue;
        docs.push_back(gp.prompt + res.output_text + fmt.assistant_close());
    }
    if (docs.empty() && err)
        *err = "retention: the base model generated no reference text";
    return docs;
}

#endif // XLLAMA_DEVICE_TRAIN

} // namespace

std::string device_train_retention_failure(double loss_base, double loss_trained,
                                           double max_increase) {
    if (!std::isfinite(loss_base) || !std::isfinite(loss_trained))
        return "retention: non-finite loss reading";
    const double increase = loss_trained - loss_base;
    if (increase <= max_increase)
        return {};
    std::ostringstream os;
    os << "retention: loss on the base model's own text rose by " << increase << " nats/token ("
       << loss_base << " -> " << loss_trained << "), above the limit " << max_increase;
    return os.str();
}

std::string device_train_learning_failure(double loss_base, double loss_trained,
                                          double min_decrease) {
    if (!std::isfinite(loss_base) || !std::isfinite(loss_trained))
        return "learning: non-finite held-out loss reading";
    const double decrease = loss_base - loss_trained;
    if (decrease >= min_decrease)
        return {};
    std::ostringstream os;
    os << "learning: held-out loss fell by " << decrease << " nats/token (" << loss_base << " -> "
       << loss_trained << "), below the required " << min_decrease;
    return os.str();
}

bool device_train_is_heldout(const std::string& document_text, double fraction) {
    if (!(fraction > 0.0))
        return false;
    const std::string hex = hash_sha256_hex(document_text.data(), document_text.size());
    const std::uint64_t h = std::stoull(hex.substr(0, 16), nullptr, 16);
    // The top 53 bits as a double in [0, 1), exactly.
    return static_cast<double>(h >> 11) * 0x1.0p-53 < fraction;
}

bool device_train_tensor_matches(const std::string& tensor_name,
                                 const std::vector<std::string>& patterns) {
    for (const auto& p : patterns) {
        if (!p.empty() && tensor_name.find(p) != std::string::npos)
            return true;
    }
    return false;
}

std::string device_train_unsupported_reason(const std::string& tensor_name, int last_block) {
    if (tensor_name == "token_embd.weight" || tensor_name == "rope_freqs.weight")
        return "tensor is excluded by llama_set_param and would not be optimized";
    if (tensor_name.rfind("blk.", 0) != 0) {
        if (tensor_name == "output.weight" || tensor_name == "output_norm.weight")
            return {};
        return "only output/output_norm are supported outside the last transformer block";
    }
    const size_t dot = tensor_name.find('.', 4);
    if (dot == std::string::npos)
        return "unrecognized block tensor name";
    int block = -1;
    try {
        block = std::stoi(tensor_name.substr(4, dot - 4));
    } catch (...) {
        return "unrecognized block tensor name";
    }
    if (block != last_block) {
        return "tensor is in block " + std::to_string(block) + " but only the last block (" +
               std::to_string(last_block) +
               ") is trainable on this llama.cpp pin (KV-cache set_rows has no backward; "
               "gradients cannot cross a downstream cache write)";
    }
    if (tensor_name.find("attn_k.") != std::string::npos ||
        tensor_name.find("attn_v.") != std::string::npos ||
        tensor_name.find("attn_kv") != std::string::npos) {
        return "attn_k/attn_v feed the block's own KV-cache write (set_rows, no backward); "
               "train attn_q / attn_output / ffn_* / norms instead";
    }
    return {};
}

bool device_train_read_dataset(const std::string& dataset_path, const std::string& model_id,
                               bool gui_samples_only, TrainDataset& out, std::string* err) {
    out = TrainDataset{};
    const auto fail = [err](const std::string& why) {
        if (err)
            *err = why;
        return false;
    };
    // One read, then everything works from this copy: a writer appending to
    // the file meanwhile changes neither the hash nor what trains.
    std::error_code ec;
    const auto size = std::filesystem::file_size(dataset_path, ec);
    if (ec)
        return fail("cannot open dataset: " + dataset_path);
    if (size > kMaxTrainDatasetBytes)
        return fail("dataset is " + std::to_string(size) + " bytes, above the limit of " +
                    std::to_string(kMaxTrainDatasetBytes) + ": " + dataset_path);
    std::ifstream in(dataset_path, std::ios::binary);
    if (!in)
        return fail("cannot open dataset: " + dataset_path);
    std::string bytes(static_cast<size_t>(size), '\0');
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    bytes.resize(static_cast<size_t>(in.gcount()));
    out.stats.bytes = bytes.size();
    out.stats.sha256 = hash_sha256_hex(bytes.data(), bytes.size());

    const ChatFormat fmt = chat_format_for(model_id);
    std::unordered_set<std::string> seen;
    std::istringstream lines(bytes);
    std::string line;
    bool mode_set = false;
    bool jsonl_mode = false;
    size_t line_no = 0;
    const auto add = [&](TrainDocument doc) {
        if (doc.text.empty())
            return;
        if (!seen.insert(doc.text).second) {
            ++out.stats.duplicates_dropped;
            return;
        }
        out.documents.push_back(std::move(doc));
    };
    while (std::getline(lines, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        const size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos)
            continue;
        if (!mode_set) {
            jsonl_mode = line[first] == '{';
            mode_set = true;
        }
        if (jsonl_mode) {
            PreferenceSample sample;
            std::string why;
            if (line[first] != '{' || !parse_preference_sample(line, sample, &why)) {
                out = TrainDataset{};
                return fail("malformed or mixed-format JSONL dataset: " + dataset_path + ":" +
                            std::to_string(line_no) + ": " +
                            (why.empty() ? std::string("not a JSON object") : why));
            }
            ++out.stats.samples_read;
            if (sample.label == "dislike") {
                ++out.stats.skipped_dislike; // negative preference: not an LM target
                continue;
            }
            if (gui_samples_only && sample.origin != SampleOrigin::Gui) {
                ++out.stats.skipped_origin; // sent over the LAN, or of no recorded origin
                continue;
            }
            TrainDocument doc;
            doc.text = render_sample(fmt, sample);
            for (const auto& [role, content] : sample.messages)
                doc.contents.push_back(content);
            if (sample.label == "correction")
                doc.contents.push_back(sample.preferred_assistant);
            add(std::move(doc));
        } else {
            ++out.stats.samples_read;
            // Plain-text dataset: one document per line. It has no origin, so
            // a job that asks for pad samples only takes nothing from it.
            if (gui_samples_only) {
                ++out.stats.skipped_origin;
                continue;
            }
            add(TrainDocument{line, {line}});
        }
    }
    out.stats.samples_used = static_cast<int>(out.documents.size());
    if (out.documents.empty())
        return fail((gui_samples_only ? "dataset has no usable sample rated on the pad: "
                                      : "dataset produced an empty training corpus: ") +
                    dataset_path);
    return true;
}

std::vector<std::string> device_train_build_documents(const std::string& dataset_path,
                                                      const std::string& model_id,
                                                      bool gui_samples_only, std::string* err) {
    TrainDataset dataset;
    if (!device_train_read_dataset(dataset_path, model_id, gui_samples_only, dataset, err))
        return {};
    std::vector<std::string> texts;
    for (auto& doc : dataset.documents)
        texts.push_back(std::move(doc.text));
    return texts;
}

#ifndef XLLAMA_DEVICE_TRAIN

TrainingResult run_device_train_job(const TrainingJob& job, const DeviceTrainCallbacks& cb) {
    (void)job;
    (void)cb;
    TrainingResult result;
    result.error_msg = "built without XLLAMA_DEVICE_TRAIN (llama.cpp backend required)";
    return result;
}

#else

// Empty when llama_opt can train this architecture at the pin, else why not.
// A hybrid model (LFM2/LFM2.5: short-convolution and attention blocks) or a
// recurrent one aborts the process inside llama.cpp: its memory has no
// training-mode input (GGML_ASSERT(buffer) in set_input_k_idxs with
// n_ubatch == n_ctx), and SSM_CONV has no backward pass. The vocab-only load
// reads the header, not the weights.
static std::string architecture_refusal(const std::string& base_gguf) {
    llama_backend_init();
    install_llama_log();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;
    LlamaModelPtr header{llama_model_load_from_file(base_gguf.c_str(), mparams)};
    if (!header)
        return "prepare: cannot read the base model: " + base_gguf;
    const bool hybrid = llama_model_is_hybrid(header.get());
    if (!hybrid && !llama_model_is_recurrent(header.get()))
        return {};
    char arch[64] = {};
    llama_model_meta_val_str(header.get(), "general.architecture", arch, sizeof(arch));
    return std::string("prepare: ") + arch + " is a " + (hybrid ? "hybrid" : "recurrent") +
           " model; the pinned llama.cpp cannot train it (its recurrent memory has no "
           "training-mode input and SSM_CONV has no backward pass)";
}

TrainingResult run_device_train_job(const TrainingJob& job, const DeviceTrainCallbacks& cb) {
    TrainingResult result;
    const auto t_start = std::chrono::steady_clock::now();
    const auto finish = [&](bool ok, const std::string& err_msg) {
        result.success = ok;
        result.error_msg = err_msg;
        result.wall_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        result.peak_ws_mb = peak_working_set_mb();
        write_result_json(job.out_dir, result);
        return result;
    };

    // A stop is honoured at every stage boundary and, through the llama abort
    // callback below, between the graph nodes of an epoch.
    const auto abort_requested = [&cb] { return cb.abort_flag && cb.abort_flag->load(); };
    const auto aborted_result = [&] {
        result.aborted = true;
        return finish(false, "train: aborted by caller");
    };

    // One snapshot when a stage starts; the train stage adds one per batch.
    double train_started_s = 0.0;
    const auto enter = [&](TrainStage stage) {
        if (!cb.on_progress)
            return;
        DeviceTrainProgress p;
        p.stage = stage;
        p.epochs = job.epochs;
        p.elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        p.train_started_s = train_started_s;
        p.retention_base = result.retention_loss_base;
        p.retention_trained = result.retention_loss_trained;
        if (stage != TrainStage::Prepare && stage != TrainStage::RetentionBase &&
            stage != TrainStage::Train) {
            p.epoch = job.epochs; // training is over: every epoch is done
            p.loss = result.last_loss;
        }
        cb.on_progress(p);
    };

    std::string err;
    if (!validate_training_job(job, &err))
        return finish(false, err);
    if (job.method != TrainMethod::PartialFt)
        return finish(false, "device engine supports method partial_ft only");

    std::error_code ec;
    std::filesystem::create_directories(job.out_dir, ec);
    if (ec)
        return finish(false, "cannot create out_dir: " + job.out_dir + ": " + ec.message());
    std::filesystem::remove(job.out_dir + "/result.json", ec);
    if (ec)
        return finish(false, "cannot clear stale result.json: " + ec.message());

    // ---- prepare ----
    enter(TrainStage::Prepare);
    const std::string base_gguf = resolve_base_gguf(job.base_model, &err);
    if (base_gguf.empty())
        return finish(false, err);
    if (const std::string refusal = architecture_refusal(base_gguf); !refusal.empty())
        return finish(false, refusal);
    const std::string mixed_gguf = job.out_dir + "/train-base-f32.gguf";
    // The working copy is as large as the model and only feeds the load below.
    // It goes on every way out, including a prepare that failed half-written.
    const struct WorkingCopy {
        const std::string& path;
        void remove() const {
            std::error_code remove_ec;
            std::filesystem::remove(path, remove_ec);
        }
        ~WorkingCopy() {
            remove();
        }
    } working_copy{mixed_gguf};
    if (!prepare_mixed_gguf(base_gguf, job.param_filter, mixed_gguf, cb, &err))
        return finish(false, err);

    TrainDataset dataset_in;
    const bool dataset_ok = device_train_read_dataset(job.dataset_path, job.base_model,
                                                      job.gui_samples_only, dataset_in, &err);
    result.dataset = dataset_in.stats;
    if (!dataset_ok)
        return finish(false, err);
    result.stages_completed.push_back(TrainStage::Prepare);
    if (abort_requested())
        return aborted_result();

    // The reference comes from the untouched base, in a session that is gone
    // before the training model loads: the two never share the heap.
    const bool retention_gate = job.max_retention_loss_increase > 0.0;
    std::vector<std::string> retention_docs;
    if (retention_gate) {
        enter(TrainStage::RetentionBase);
        status(cb, "retention: generating reference text with the base model");
        retention_docs = generate_retention_reference(base_gguf, job.base_model, &err);
        if (retention_docs.empty())
            return finish(false, err);
        if (abort_requested())
            return aborted_result();
    }

    // ---- train ----
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    // Trainable weights must be writable, and UWP has no mmap. b10105 replaced
    // the use_mmap/use_mlock/use_direct_io booleans with this enum; NONE is the
    // former use_mmap=false.
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.n_gpu_layers = 0; // CPU only: Xbox has no ggml GPU backend
    install_llama_log();
    LlamaModelPtr model{llama_model_load_from_file(mixed_gguf.c_str(), mparams)};
    if (!model)
        return finish(false, "train: cannot load " + mixed_gguf);
    working_copy.remove(); // the weights are in memory: give the disk back before the export

    const uint32_t n_ctx = static_cast<uint32_t>(job.n_ctx_train);
    const llama_context_params cparams = device_train_context_params(n_ctx);
    LlamaContextPtr lctx{llama_init_from_model(model.get(), cparams)};
    if (!lctx)
        return finish(false, "train: cannot create llama context");
    // A stop request ends the graph being computed (between nodes), so a
    // cancel does not wait for the epoch: every later batch aborts at once and
    // the in-memory weights, possibly half-updated, are never saved.
    if (cb.abort_flag)
        llama_set_abort_callback(lctx.get(), abort_requested_cb, cb.abort_flag);

    // Tokenize each document whole, as inference tokenizes a prompt (the
    // template's newlines are part of it), so each starts with BOS; then
    // concatenate.
    const llama_vocab* vocab = llama_model_get_vocab(model.get());
    int used = 0;
    int heldout = 0;
    std::vector<llama_token> tokens;
    std::vector<llama_token> heldout_tokens;
    for (const auto& doc : dataset_in.documents) {
        // The template's own markers are control tokens; a message that
        // produces one would let its sender write the turn structure the
        // model learns (an "<|im_end|>" in a LAN correction, say).
        if (device_train_has_control_token(vocab, doc.contents)) {
            ++result.dataset.refused_control_tokens;
            continue;
        }
        const bool held = device_train_is_heldout(doc.text, job.holdout_fraction);
        if (!append_doc_tokens(vocab, doc.text, held ? heldout_tokens : tokens))
            return finish(false, "train: failed to tokenize a dataset document");
        ++(held ? heldout : used);
    }
    result.dataset.samples_used = used;
    result.dataset.samples_heldout = heldout;
    result.dataset.tokens = static_cast<std::int64_t>(tokens.size());
    if (result.dataset.refused_control_tokens > 0)
        status(cb, "train: " + std::to_string(result.dataset.refused_control_tokens) +
                       " sample(s) refused: a message holds a control token");
    if (tokens.empty())
        return finish(false, "train: no sample left to train on (" +
                                 std::to_string(result.dataset.refused_control_tokens) +
                                 " refused for control tokens, " + std::to_string(heldout) +
                                 " held out)");
    // The learning gate and early stopping read the held-out loss: without a
    // held-out sample there is nothing to read, and the job says so.
    const bool needs_heldout = job.min_heldout_loss_decrease > 0.0 || job.early_stop_patience > 0;
    if (needs_heldout && heldout_tokens.empty())
        return finish(false, "learning: no sample is held out at holdout_fraction " +
                                 std::to_string(job.holdout_fraction) + " (" +
                                 std::to_string(used) + " samples); add samples or raise it");
    // Tiny corpora (toy/preference datasets) are tiled to the one-window floor.
    const size_t n_tokens = std::max(tokens.size(), static_cast<size_t>(n_ctx) * 2 + 2);
    const OptDatasetPtr dataset{make_window_dataset(std::move(tokens), n_ctx)};
    if (!dataset)
        return finish(false, "train: cannot allocate optimizer dataset");
    const int64_t ndata = ggml_opt_dataset_ndata(dataset.get());
    OptDatasetPtr heldout_dataset;
    if (!heldout_tokens.empty()) {
        heldout_dataset.reset(make_window_dataset(std::move(heldout_tokens), n_ctx));
        if (!heldout_dataset)
            return finish(false, "learning: cannot allocate the held-out dataset");
    }

    OptDatasetPtr retention_dataset;
    if (retention_gate) {
        std::vector<llama_token> retention_tokens;
        for (const auto& doc : retention_docs) {
            if (!append_doc_tokens(vocab, doc, retention_tokens))
                return finish(false, "retention: failed to tokenize the reference text");
        }
        retention_dataset.reset(make_window_dataset(std::move(retention_tokens), n_ctx));
        if (!retention_dataset)
            return finish(false, "retention: cannot allocate the reference dataset");
    }
    {
        std::ostringstream os;
        os << "train: " << n_tokens << " tokens, " << ndata << " windows of " << n_ctx
           << ", epochs=" << job.epochs;
        status(cb, os.str());
    }

    OptPars opt_pars{job.learning_rate};
    ParamFilter filter{job.param_filter, {}};
    llama_opt_params lopt{};
    lopt.n_ctx_train = n_ctx;
    lopt.param_filter = param_filter_cb;
    lopt.param_filter_ud = &filter;
    lopt.get_opt_pars = opt_pars_cb;
    lopt.get_opt_pars_ud = &opt_pars;
    lopt.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    llama_opt_init(lctx.get(), model.get(), lopt);

    if (retention_gate) {
        result.retention_loss_base = dataset_loss(lctx.get(), retention_dataset.get());
        if (abort_requested())
            return aborted_result();
        std::ostringstream os;
        os << "retention: base loss=" << result.retention_loss_base;
        status(cb, os.str());
        result.stages_completed.push_back(TrainStage::RetentionBase);
    }

    // Early stopping exports the best epoch's weights: keep a copy of the
    // trained tensors (the base's to start with) whenever the held-out loss
    // reaches a new low.
    WeightSnapshot best_weights;
    if (job.early_stop_patience > 0) {
        for (ggml_tensor* t : filter.accepted) {
            if (t->flags & GGML_TENSOR_FLAG_PARAM)
                best_weights.tensors.push_back(t);
        }
        best_weights.take();
    }
    if (heldout_dataset) {
        result.heldout_loss_base = dataset_loss(lctx.get(), heldout_dataset.get());
        if (abort_requested())
            return aborted_result();
        if (!std::isfinite(result.heldout_loss_base))
            return finish(false, "learning: non-finite held-out loss reading");
        std::ostringstream os;
        os << "learning: " << heldout
           << " held-out sample(s), base loss=" << result.heldout_loss_base;
        status(cb, os.str());
    }
    double best_heldout = result.heldout_loss_base;
    int epochs_since_best = 0;

    train_started_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    enter(TrainStage::Train);
    g_progress =
        ProgressState{&cb, 0, job.epochs, t_start, train_started_s, result.retention_loss_base};
    ggml_opt_result_t result_train = ggml_opt_result_init();
    bool aborted = false;
    std::string train_error;
    for (int epoch = 1; epoch <= job.epochs; ++epoch) {
        if (abort_requested()) {
            aborted = true;
            break;
        }
        g_progress.epoch = epoch;
        // idata_split = ndata: all data trains; evaluation A/B happens below.
        llama_opt_epoch(lctx.get(), dataset.get(), result_train, /*result_eval=*/nullptr,
                        /*idata_split=*/ndata, epoch_progress_cb, /*callback_eval=*/nullptr);
        // Checked after the epoch too: a stop during the last epoch must not
        // reach the export, and an aborted epoch's loss is not a reading.
        if (abort_requested()) {
            aborted = true;
            break;
        }
        double loss = 0.0, unc = 0.0;
        ggml_opt_result_loss(result_train, &loss, &unc);
        result.last_loss = loss;
        ggml_opt_result_reset(result_train);
        if (!std::isfinite(loss)) {
            train_error = "train: optimizer produced a non-finite loss";
            break;
        }
        result.epochs_run = epoch;
        {
            std::ostringstream os;
            os << "train: epoch " << epoch << "/" << job.epochs << " loss=" << loss;
            status(cb, os.str());
        }
        bool stop_early = false;
        if (heldout_dataset) {
            const double h = dataset_loss(lctx.get(), heldout_dataset.get());
            if (abort_requested()) {
                aborted = true;
                break;
            }
            if (!std::isfinite(h)) {
                train_error = "learning: non-finite held-out loss reading";
                break;
            }
            result.heldout_loss_by_epoch.push_back(h);
            if (h < best_heldout) {
                best_heldout = h;
                result.best_epoch = epoch;
                epochs_since_best = 0;
                if (job.early_stop_patience > 0)
                    best_weights.take();
            } else {
                ++epochs_since_best;
            }
            std::ostringstream os;
            os << "learning: epoch " << epoch << " held-out loss=" << h;
            status(cb, os.str());
            stop_early =
                job.early_stop_patience > 0 && epochs_since_best >= job.early_stop_patience;
        }
        if (job.checkpoint_every > 0 && epoch % job.checkpoint_every == 0 && epoch != job.epochs) {
            const std::string ckpt =
                job.out_dir + "/checkpoint-epoch" + std::to_string(epoch) + ".gguf";
            std::error_code save_ec;
            std::filesystem::remove(ckpt, save_ec);
            save_ec.clear();
            llama_model_save_to_file(model.get(), ckpt.c_str());
            if (!std::filesystem::is_regular_file(ckpt, save_ec) ||
                std::filesystem::file_size(ckpt, save_ec) == 0) {
                train_error = "train: checkpoint write failed: " + ckpt;
                break;
            }
            status(cb, "train: checkpoint " + ckpt);
        }
        if (stop_early) {
            std::ostringstream os;
            os << "learning: early stop after epoch " << epoch << ", no lower held-out loss in "
               << job.early_stop_patience << " epoch(s); keeping epoch " << result.best_epoch;
            status(cb, os.str());
            break;
        }
    }
    ggml_opt_result_free(result_train);
    g_progress = ProgressState{};
    if (aborted)
        return aborted_result();
    if (!train_error.empty())
        return finish(false, train_error);
    result.stages_completed.push_back(TrainStage::Train);

    if (heldout_dataset) {
        if (job.early_stop_patience > 0) {
            // The exported weights are the best epoch's (the base's for 0).
            if (result.best_epoch != result.epochs_run)
                best_weights.restore();
            result.heldout_loss_trained = best_heldout;
        } else {
            result.heldout_loss_trained = result.heldout_loss_by_epoch.back();
        }
        if (job.min_heldout_loss_decrease > 0.0) {
            const std::string failure =
                device_train_learning_failure(result.heldout_loss_base, result.heldout_loss_trained,
                                              job.min_heldout_loss_decrease);
            if (!failure.empty())
                return finish(false, failure);
        }
    }

    const std::string merged = job.out_dir + "/merged.gguf";
    std::error_code save_ec;
    std::filesystem::remove(merged, save_ec);
    save_ec.clear();
    if (retention_gate) {
        enter(TrainStage::RetentionCheck);
        result.retention_loss_trained = dataset_loss(lctx.get(), retention_dataset.get());
        if (abort_requested())
            return aborted_result();
        std::ostringstream os;
        os << "retention: trained loss=" << result.retention_loss_trained;
        status(cb, os.str());
        const std::string failure = device_train_retention_failure(result.retention_loss_base,
                                                                   result.retention_loss_trained,
                                                                   job.max_retention_loss_increase);
        if (!failure.empty())
            return finish(false, failure);
        result.stages_completed.push_back(TrainStage::RetentionCheck);
    }

    // ---- export (merged GGUF: trained f32 subset + frozen original tensors) ----
    // The last point a stop is honoured: after it the model is written whole.
    if (abort_requested())
        return aborted_result();
    enter(TrainStage::ExportAdapter);
    llama_model_save_to_file(model.get(), merged.c_str());
    if (!std::filesystem::is_regular_file(merged, save_ec) ||
        std::filesystem::file_size(merged, save_ec) == 0)
        return finish(false, "export: merged GGUF write failed: " + merged);
    lctx.reset(); // release optimizer/compute buffers before evaluation
    model.reset();
    result.merged_gguf_path = merged;
    result.stages_completed.push_back(TrainStage::ExportAdapter);
    result.stages_completed.push_back(TrainStage::Merge);
    status(cb, "export: " + merged);

    // ---- evaluate (optional marker A/B, same in-process Session as chat) ----
    if (!job.eval_prompt.empty()) {
        enter(TrainStage::Evaluate);
        SessionParams sp;
        sp.model_path = merged;
        sp.backend = Backend::LlamaCpp;
        sp.n_ctx = kDefaultNCtx;
        std::string serr;
        auto session = Session::create(sp, &serr);
        if (!session)
            return finish(false, "evaluate: cannot load merged model: " + serr);
        const ChatFormat fmt = chat_format_for(job.base_model);
        GenerateParams gp;
        gp.prompt = fmt.render_prompt(kDefaultSystemPrompt, {}, job.eval_prompt);
        gp.stop_sequences = fmt.stop_sequences;
        gp.n_predict = 64;
        gp.top_k = 1; // greedy
        gp.temperature = 1.0f;
        auto res = session->generate(gp);
        const std::string output = fmt.postprocess_output(res.output_text);
        status(cb, "evaluate: output: " + output);
        if (!job.eval_expect_contains.empty() &&
            output.find(job.eval_expect_contains) == std::string::npos) {
            return finish(false, "evaluate: output does not contain marker \"" +
                                     job.eval_expect_contains + "\"");
        }
        result.stages_completed.push_back(TrainStage::Evaluate);
    }

    return finish(true, {});
}

#endif // XLLAMA_DEVICE_TRAIN

} // namespace xllama
