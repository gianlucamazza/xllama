// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#ifdef XLLAMA_USE_LLAMA

    #include "tensor_capture_eval.h"

    #include "ggml-backend.h"

namespace xllama {

namespace {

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

} // namespace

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

} // namespace xllama

#endif // XLLAMA_USE_LLAMA
