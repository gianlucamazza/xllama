// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include "ggml-backend.h"
#include <fstream>
#include <string_view>

// Fixed 8B CPU fixture. Files consist of ASCII record
// headers followed by contiguous little-endian 32-bit tensor data.
struct LayerTrace {
    std::ofstream file;
    int layers = 0;
    int routers = 0;
    int outputs = 0;
    size_t bytes = 0;
    bool failed = false;
    int decode_steps = 0;

    static bool eval(ggml_tensor* t, bool ask, void* data) noexcept {
        auto& self = *static_cast<LayerTrace*>(data);
        const std::string_view name(t->name);
        const bool router = name.find("ffn_moe_argsort-") == 0;
        const bool layer = name.find("l_out-") == 0;
        const bool output = name == "result_output";
        if (ask) {
            if (self.failed || name.empty() || name.find(' ') != std::string_view::npos)
                return false;
            // Keep the early vocabulary rows as controls. The last
            // two graphs include the recurrent inputs and intermediate products.
            if (self.decode_steps) {
                if (self.outputs < self.decode_steps - 2)
                    return output;
                return router ||
                       (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) > 0);
            }
            return router || layer || output || name.find("ffn_moe_logits-") == 0 ||
                   name.find("ffn_moe_probs_biased-") == 0 ||
                   (self.layers == 0 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                    ggml_nelements(t) > 0);
        }
        try {
            const size_t size = ggml_nbytes(t);
            const size_t limit = (self.decode_steps ? 96u : 32u) * 1024 * 1024;
            if (t->type != (router ? GGML_TYPE_I32 : GGML_TYPE_F32) || !ggml_is_contiguous(t) ||
                !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer) || size == 0 ||
                size > limit - self.bytes) {
                self.failed = true;
                return false;
            }
            self.file << name << ' ' << ggml_op_name(t->op) << ' ' << ggml_type_name(t->type);
            for (auto extent : t->ne)
                self.file << ' ' << extent;
            self.file << '\n';
            self.file.write(static_cast<const char*>(t->data), static_cast<std::streamsize>(size));
            self.failed = !self.file.good();
            self.bytes += size;
            self.routers += router;
            self.layers += layer;
            self.outputs += output;
        } catch (...) {
            self.failed = true;
        }
        return !self.failed;
    }

    bool finish() {
        file.close();
        const int graphs = decode_steps ? 2 : 1;
        return !failed && file.good() && layers == 24 * graphs && routers == 22 * graphs &&
               outputs == (decode_steps ? decode_steps : 1);
    }
};
