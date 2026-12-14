// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// Formatting for the d3d12 selftest CSV and the dispatch, layer and phase
// log lines; the knob parsers and the f32 add match the selftest uses.

// Built only with the llama.cpp backend (it links ggml); the ORT-only UWP
// variant compiles this file to nothing.
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/ggml_d3d12.h"
    #include "xllama/local_knob.h"

    #include <algorithm>
    #include <cmath>
    #include <cstdint>
    #include <cstdio>
    #include <cstring>
    #include <ctime>
    #include <functional>
    #include <limits>
    #include <optional>
    #include <string>
    #include <string_view>
    #include <vector>

namespace xllama {

// --- Selftest reports ---

const char* d3d12_selftest_csv_header() {
    return "type,n,k,ncols,rel_err,gpu_ms,packed_gbs,ok,d3d12_ran,host,date,error\n";
}

bool d3d12_flag_enabled(std::string_view config) {
    const auto first = config.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos || config[first] != '1')
        return false;
    return config.find_first_not_of(" \t\r\n", first + 1) == std::string_view::npos;
}

D3d12BackendOptions
d3d12_backend_options_from(const std::function<std::string(const char* name)>& read) {
    D3d12BackendOptions options;
    options.rope = d3d12_flag_enabled(read("d3d12-rope.txt"));
    options.bias_add = d3d12_flag_enabled(read("d3d12-bias-add.txt"));
    options.gpu_quant = d3d12_flag_enabled(read("d3d12-gpu-quant.txt"));
    options.dispatch_timing = d3d12_flag_enabled(read("d3d12-dispatch-timing.txt"));
    options.prefill_columns = d3d12_prefill_columns(read("d3d12-prefill-columns.txt"));
    options.segment = d3d12_flag_enabled(read("d3d12-segment.txt"));
    options.rms_norm = options.segment;
    options.swiglu = d3d12_flag_enabled(read("d3d12-swiglu.txt"));
    options.flash_decode = d3d12_flag_enabled(read("d3d12-flash-decode.txt"));
    return options;
}

D3d12BackendOptions read_d3d12_backend_options() {
    return d3d12_backend_options_from([](const char* name) { return read_local_text(name); });
}

const char* d3d12_cols_class(std::int64_t ncols) {
    if (ncols <= 1)
        return "1";
    if (ncols < 64)
        return "2-63";
    if (ncols < 512)
        return "64-511";
    return "512+";
}

void D3d12DispatchProfile::add(const D3d12DispatchKind& kind, double gpu_ms, double weight_bytes,
                               std::int64_t ncols) {
    auto it = std::find_if(rows_.begin(), rows_.end(),
                           [&](const D3d12DispatchRow& r) { return r.kind == kind; });
    if (it == rows_.end()) {
        rows_.push_back(D3d12DispatchRow{kind});
        it = rows_.end() - 1;
    }
    ++it->count;
    it->gpu_ms += gpu_ms;
    it->weight_bytes += weight_bytes;
    it->columns += static_cast<std::uint64_t>(ncols > 0 ? ncols : 0);
}

std::vector<D3d12DispatchRow> D3d12DispatchProfile::sorted() const {
    std::vector<D3d12DispatchRow> out = rows_;
    std::stable_sort(
        out.begin(), out.end(),
        [](const D3d12DispatchRow& a, const D3d12DispatchRow& b) { return a.gpu_ms > b.gpu_ms; });
    return out;
}

namespace {
void write_ms_or_missing(char* buf, std::size_t n, std::uint64_t timed, double ms) {
    if (timed == 0)
        std::snprintf(buf, n, "missing");
    else
        std::snprintf(buf, n, "%.3f", ms);
}
} // namespace

std::string format_d3d12_dispatch_profile(const char* phase, const D3d12DispatchProfile& p) {
    if (p.empty())
        return {};
    std::string out;
    double total = 0.0;
    std::uint64_t timed = 0;
    for (const D3d12DispatchRow& r : p.sorted()) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[xllama] d3d12-dispatch phase=%s op=%s type=%s cpg=%d threads=%d cols=%s "
                      "count=%llu gpu_ms=%.3f ms_per=%.4f weight_mib=%.1f columns=%llu\n",
                      phase ? phase : "-", r.kind.op.c_str(), r.kind.type.c_str(),
                      r.kind.columns_per_group, r.kind.threads, r.kind.cols.c_str(),
                      static_cast<unsigned long long>(r.count), r.gpu_ms,
                      r.count ? r.gpu_ms / static_cast<double>(r.count) : 0.0,
                      r.weight_bytes / 1048576.0, static_cast<unsigned long long>(r.columns));
        out += buf;
        total += r.gpu_ms;
        timed += r.count;
    }
    char gpu[32];
    write_ms_or_missing(gpu, sizeof(gpu), timed, total);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[xllama] d3d12-dispatch phase=%s summary kinds=%zu timed=%llu missing=%llu "
                  "gpu_ms=%s\n",
                  phase ? phase : "-", p.rows().size(), static_cast<unsigned long long>(timed),
                  static_cast<unsigned long long>(p.missing()), gpu);
    out += buf;
    return out;
}

namespace {

std::optional<int> parse_nonneg_int(std::string_view s, std::size_t i, std::size_t* end) {
    if (i >= s.size() || s[i] < '0' || s[i] > '9')
        return std::nullopt;
    int v = 0;
    std::size_t j = i;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9') {
        const int d = s[j] - '0';
        if (v > (std::numeric_limits<int>::max() - d) / 10)
            return std::nullopt;
        v = v * 10 + d;
        ++j;
    }
    if (end)
        *end = j;
    return v;
}

bool layer_component_end(std::string_view s, std::size_t j) {
    return j == s.size() || s[j] == '.' || s[j] == '#' || s[j] == '/';
}

} // namespace

std::optional<int> d3d12_layer_from_name(std::string_view name) {
    std::string_view inner = name;
    const auto hash1 = name.find('#');
    const auto hash2 = name.rfind('#');
    if (hash1 != std::string_view::npos && hash2 != hash1)
        inner = name.substr(hash1 + 1, hash2 - hash1 - 1);

    for (std::size_t i = 0; i + 4 <= inner.size(); ++i) {
        if ((i == 0 || inner[i - 1] == '.' || inner[i - 1] == '/' || inner[i - 1] == '#') &&
            inner.compare(i, 4, "blk.") == 0) {
            std::size_t end = 0;
            const auto v = parse_nonneg_int(inner, i + 4, &end);
            if (v && layer_component_end(inner, end))
                return v;
        }
    }

    const auto dash = inner.rfind('-');
    if (dash != std::string_view::npos && dash + 1 < inner.size()) {
        std::size_t end = 0;
        const auto v = parse_nonneg_int(inner, dash + 1, &end);
        if (v && end == inner.size())
            return v;
    }
    return std::nullopt;
}

std::optional<int> d3d12_layer_from_names(std::string_view tensor_name,
                                          std::string_view node_name) {
    if (const auto layer = d3d12_layer_from_name(tensor_name))
        return layer;
    return d3d12_layer_from_name(node_name);
}

std::string d3d12_layer_label(std::optional<int> layer) {
    if (!layer)
        return kD3d12UnattributedLayer;
    return std::to_string(*layer);
}

void D3d12LayerProfile::add(const D3d12LayerKey& key, const std::optional<double>& gpu_ms,
                            const std::optional<double>& wait_ms) {
    auto it = std::find_if(rows_.begin(), rows_.end(),
                           [&](const D3d12LayerRow& r) { return r.key == key; });
    if (it == rows_.end()) {
        rows_.push_back(D3d12LayerRow{key});
        it = rows_.end() - 1;
    }
    ++it->count;
    if (gpu_ms) {
        ++it->gpu_timed;
        it->gpu_ms += *gpu_ms;
    } else {
        ++it->gpu_missing;
    }
    if (wait_ms) {
        ++it->wait_timed;
        it->wait_ms += *wait_ms;
    } else {
        ++it->wait_missing;
    }
}

std::vector<D3d12LayerRow> D3d12LayerProfile::sorted() const {
    std::vector<D3d12LayerRow> out = rows_;
    std::stable_sort(out.begin(), out.end(), [](const D3d12LayerRow& a, const D3d12LayerRow& b) {
        const bool a_u = !a.key.layer.has_value();
        const bool b_u = !b.key.layer.has_value();
        if (a_u != b_u)
            return b_u; // unattributed last
        if (a.key.layer && b.key.layer && *a.key.layer != *b.key.layer)
            return *a.key.layer < *b.key.layer;
        return a.key.op < b.key.op;
    });
    return out;
}

std::string format_d3d12_layer_profile(const char* phase, const D3d12LayerProfile& p) {
    if (p.empty())
        return {};
    std::string out;
    std::uint64_t timed = 0, missing = 0, wait_timed = 0, wait_missing = 0;
    double gpu_total = 0.0, wait_total = 0.0;
    for (const D3d12LayerRow& r : p.sorted()) {
        char gpu[32], wait[32];
        write_ms_or_missing(gpu, sizeof(gpu), r.gpu_timed, r.gpu_ms);
        write_ms_or_missing(wait, sizeof(wait), r.wait_timed, r.wait_ms);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[xllama] d3d12-layer phase=%s layer=%s op=%s count=%llu gpu_ms=%s "
                      "wait_ms=%s gpu_missing=%llu wait_missing=%llu\n",
                      phase ? phase : "-", d3d12_layer_label(r.key.layer).c_str(), r.key.op.c_str(),
                      static_cast<unsigned long long>(r.count), gpu, wait,
                      static_cast<unsigned long long>(r.gpu_missing),
                      static_cast<unsigned long long>(r.wait_missing));
        out += buf;
        timed += r.gpu_timed;
        missing += r.gpu_missing;
        wait_timed += r.wait_timed;
        wait_missing += r.wait_missing;
        gpu_total += r.gpu_ms;
        wait_total += r.wait_ms;
    }
    char gpu[32], wait[32];
    write_ms_or_missing(gpu, sizeof(gpu), timed, gpu_total);
    write_ms_or_missing(wait, sizeof(wait), wait_timed, wait_total);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[xllama] d3d12-layer phase=%s summary rows=%zu timed=%llu missing=%llu "
                  "gpu_ms=%s wait_ms=%s wait_missing=%llu\n",
                  phase ? phase : "-", p.rows().size(), static_cast<unsigned long long>(timed),
                  static_cast<unsigned long long>(missing), gpu, wait,
                  static_cast<unsigned long long>(wait_missing));
    out += buf;
    return out;
}

std::string format_d3d12_phase(const char* phase, const D3d12PhaseStats& s) {
    char gpu[32];
    if (s.gpu_time_valid())
        std::snprintf(gpu, sizeof(gpu), "%.3f", s.gpu_ms);
    else
        std::snprintf(gpu, sizeof(gpu), "unavailable");
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "[xllama] d3d12-phase phase=%s calls=%llu submissions=%llu dispatches=%llu "
                  "wall_ms=%.3f quant_ms=%.3f record_ms=%.3f exec_wait_ms=%.3f gpu_ms=%s "
                  "ts_valid=%llu ts_missing=%llu flush_end=%llu flush_input=%llu "
                  "flush_scratch=%llu",
                  phase ? phase : "-", static_cast<unsigned long long>(s.calls),
                  static_cast<unsigned long long>(s.submissions),
                  static_cast<unsigned long long>(s.dispatches), s.wall_ms, s.quant_ms, s.record_ms,
                  s.exec_wait_ms, gpu, static_cast<unsigned long long>(s.ts_valid),
                  static_cast<unsigned long long>(s.ts_missing),
                  static_cast<unsigned long long>(s.flush_end),
                  static_cast<unsigned long long>(s.flush_input),
                  static_cast<unsigned long long>(s.flush_scratch));
    std::string line = buf;
    if (s.tracked_bias_submissions != 0)
        line += " tracked_bias_submissions=" + std::to_string(s.tracked_bias_submissions);
    if (s.rms_norm_mul_dispatches != 0)
        line += " rms_norm_mul_dispatches=" + std::to_string(s.rms_norm_mul_dispatches);
    if (s.swiglu_dispatches != 0)
        line += " swiglu_dispatches=" + std::to_string(s.swiglu_dispatches);
    if (s.flash_decode_dispatches != 0)
        line += " flash_decode_dispatches=" + std::to_string(s.flash_decode_dispatches);
    return line + '\n';
}

float d3d12_add_f32_daz_ftz(float x, float y) {
    const auto flush = [](float v) {
        return std::fpclassify(v) == FP_SUBNORMAL ? std::copysign(0.0f, v) : v;
    };
    return flush(flush(x) + flush(y));
}

D3d12F32Match d3d12_match_f32_exact_or_ftz(const float* actual, const float* exact,
                                           const float* ftz, std::size_t count, std::size_t stride,
                                           std::size_t offset, std::size_t width) {
    const auto bits = [](const float* p, std::size_t i) {
        std::uint32_t b = 0;
        std::memcpy(&b, p + i, sizeof(b));
        return b;
    };
    D3d12F32Match m;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t a = bits(actual, i), e = bits(exact, i), f = bits(ftz, i);
        if (a == e)
            continue;
        if (a == f) {
            m.ftz = true;
            continue;
        }
        const std::size_t col = stride ? i / stride : 0;
        const std::size_t pos = stride ? i % stride : i;
        const bool in_view = pos >= offset && pos - offset < width;
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "i=%zu col=%zu %s=%zu expected=0x%08x ftz=0x%08x got=0x%08x", i, col,
                      in_view ? "elem" : "pad", in_view ? pos - offset : pos,
                      static_cast<unsigned>(e), static_cast<unsigned>(f), static_cast<unsigned>(a));
        m.first_mismatch = buf;
        m.ftz = false;
        return m;
    }
    m.ok = true;
    return m;
}

std::string format_d3d12_selftest_row(const D3d12SelftestRow& r, const char* host_label) {
    char date_buf[32];
    std::time_t now = std::time(nullptr);
    std::strftime(date_buf, sizeof(date_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::string err = r.error.empty() ? "-" : r.error;
    for (char& ch : err)
        if (ch == ',' || ch == '\n' || ch == '\r')
            ch = ' ';
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s,%d,%d,%d,%.3g,%.4f,%.2f,%d,%d,%s,%s,%s\n", r.type.c_str(),
                  r.n, r.k, r.ncols, r.rel_err, r.gpu_ms, r.packed_gbs, r.ok ? 1 : 0,
                  r.d3d12_ran ? 1 : 0, host_label ? host_label : "unknown", date_buf, err.c_str());
    return buf;
}

} // namespace xllama

#endif // XLLAMA_USE_LLAMA
