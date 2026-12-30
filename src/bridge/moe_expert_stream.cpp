// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/moe_expert_stream.h"

#include "ggml-cpu.h"
#include "gguf.h"
#include "xllama/moe_streaming.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
    #include <fcntl.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

namespace xllama {

namespace {

#ifndef _WIN32
// Holds one open file for the stream's lifetime (MoeExpertReader contract).
class PosixReader final : public MoeExpertReader {
  public:
    explicit PosixReader(const std::string& path)
        : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ < 0)
            throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 0) {
            const int err = errno;
            ::close(fd_);
            throw std::runtime_error("cannot stat " + path + ": " + std::strerror(err));
        }
        bytes_ = static_cast<uint64_t>(st.st_size);
    }
    ~PosixReader() override {
        ::close(fd_);
    }
    PosixReader(const PosixReader&) = delete;
    PosixReader& operator=(const PosixReader&) = delete;

    uint64_t bytes() const noexcept {
        return bytes_;
    }

    size_t read(uint64_t offset, unsigned char* dst, size_t bytes) override {
        size_t done = 0;
        while (done < bytes) {
            if (offset + done > static_cast<uint64_t>(std::numeric_limits<off_t>::max()))
                throw std::runtime_error("expert offset beyond off_t");
            const ssize_t got =
                ::pread(fd_, dst + done, bytes - done, static_cast<off_t>(offset + done));
            if (got < 0) {
                if (errno == EINTR)
                    continue;
                throw std::runtime_error(std::string("expert read failed: ") +
                                         std::strerror(errno));
            }
            if (got == 0)
                break; // end of file: the cache refuses the short read
            done += static_cast<size_t>(got);
        }
        return done;
    }

  private:
    int fd_;
    uint64_t bytes_ = 0;
};

#endif

const char* role_base(MoeRole role) {
    switch (role) {
    case MoeRole::gate_exps:
        return "gate";
    case MoeRole::up_exps:
        return "up";
    case MoeRole::down_exps:
        return "down";
    case MoeRole::gate_up_exps:
        return "gate_up";
    }
    return "";
}

struct GgufDeleter {
    void operator()(gguf_context* g) const {
        gguf_free(g);
    }
};
struct GgmlDeleter {
    void operator()(ggml_context* c) const {
        ggml_free(c);
    }
};

void add_bytes(uint64_t& total, uint64_t bytes) {
    if (bytes > std::numeric_limits<uint64_t>::max() - total)
        throw std::overflow_error("streamed CPU memory projection overflow");
    total += bytes;
}

uint64_t project_memory(const MoeStreamMemory& m, const MoeExpertStreamPlan& plan) {
    if (!m.in_use || !m.resident_weights || !m.context || !m.workspace || !m.output ||
        !m.metadata || !m.reserve || !m.process_budget || !m.app_quota)
        throw std::runtime_error("incomplete streamed CPU memory projection");
    if (m.resident_weights < plan.non_routed_bytes)
        throw std::runtime_error("resident weight estimate below the non-routed GGUF payload");

    uint64_t total = plan.cache_bytes;
    for (auto bytes : {m.in_use, m.resident_weights, m.context, m.workspace, m.output, m.metadata,
                       m.staging, m.reserve})
        add_bytes(total, bytes);
    if (total > m.process_budget)
        throw std::runtime_error("streamed CPU memory projection exceeds the process budget");
    if (total > m.app_quota)
        throw std::runtime_error("streamed CPU memory projection exceeds the app quota");
    return total;
}

struct Routed {
    std::string name;
    MoeExpertTensor descriptor;
    int64_t ne[4];
    bool bound = false;
};

} // namespace

struct MoeExpertStream::Impl {
    std::shared_ptr<FILE> held;
    std::shared_ptr<MoeExpertReader> reader;
    uint64_t file_bytes = 0;
    FILE* rewind_held() const {
        if (std::fseek(held.get(), 0, SEEK_SET) != 0)
            throw std::runtime_error("held stream rewind failed");
        return held.get();
    }
    MoeExpertStreamPlan plan;
    std::vector<Routed> routed;
    std::unordered_map<std::string, size_t> by_name;
    std::unordered_map<const ggml_tensor*, size_t> by_tensor;
    std::unique_ptr<MoeExpertCache> cache;
    MoeExpertCache::Lease lease;
    const std::atomic_bool* stop = nullptr;
    std::string error;
    std::string pattern;
    llama_model_tensor_buft_override overrides[2]{};
    ggml_backend_buffer_type_t buft = nullptr;

    ~Impl() {
        lease.reset();
        cache.reset();
        ggml_backend_cpu_expert_stream_buffer_type_free(buft);
    }

    bool init_tensor(const ggml_tensor* t) {
        const auto it = by_name.find(ggml_get_name(t));
        if (it == by_name.end()) {
            error = std::string("tensor ") + ggml_get_name(t) + " is not a routed expert tensor";
            return false;
        }
        auto& r = routed[it->second];
        if (t->type != r.descriptor.type || t->ne[0] != r.ne[0] || t->ne[1] != r.ne[1] ||
            t->ne[2] != r.ne[2] || t->ne[3] != r.ne[3] ||
            static_cast<uint64_t>(t->nb[2]) * r.descriptor.experts != ggml_nbytes(t)) {
            error = "tensor " + r.name + " does not match its GGUF shape, type or packing";
            return false;
        }
        if (r.bound) {
            error = "tensor " + r.name + " allocated twice";
            return false;
        }
        r.bound = true;
        by_tensor[t] = it->second;
        return true;
    }

    const void* acquire(const ggml_tensor* t, int64_t expert) {
        try {
            if (lease.data())
                throw std::logic_error("an expert slice is already leased");
            const auto it = by_tensor.find(t);
            if (it == by_tensor.end())
                throw std::logic_error(std::string("unbound expert tensor ") + ggml_get_name(t));
            if (expert < 0)
                throw std::out_of_range("negative expert id");
            lease = cache->acquire(it->second, static_cast<uint64_t>(expert), stop);
            return lease.data();
        } catch (const std::exception& e) {
            error = std::string(ggml_get_name(t)) + " expert " + std::to_string(expert) + ": " +
                    e.what();
            return nullptr;
        }
    }

    void release() noexcept {
        lease.reset();
    }
};

namespace {
bool cb_init_tensor(void* ctx, const ggml_tensor* t) {
    return static_cast<MoeExpertStream::Impl*>(ctx)->init_tensor(t);
}
const void* cb_acquire(void* ctx, const ggml_tensor* t, int64_t expert) {
    return static_cast<MoeExpertStream::Impl*>(ctx)->acquire(t, expert);
}
void cb_release(void* ctx, const ggml_tensor*, int64_t) {
    static_cast<MoeExpertStream::Impl*>(ctx)->release();
}
} // namespace

std::unique_ptr<MoeExpertStream> MoeExpertStream::open(const std::string& gguf_path,
                                                       const MoeExpertStreamOptions& options) {
#ifdef _WIN32
    (void)gguf_path;
    (void)options;
    throw std::invalid_argument("Windows requires a verified reader");
#else
    auto impl = std::make_unique<Impl>();
    auto reader = std::make_shared<PosixReader>(gguf_path);
    impl->file_bytes = reader->bytes();
    impl->reader = std::move(reader);
    return open_impl(gguf_path, options, std::move(impl));
#endif
}

std::unique_ptr<MoeExpertStream> MoeExpertStream::open_held(std::shared_ptr<FILE> file,
                                                            std::shared_ptr<MoeExpertReader> reader,
                                                            uint64_t bytes,
                                                            const MoeExpertStreamOptions& options) {
    if (!file || !reader || !bytes)
        throw std::invalid_argument("missing held file, reader or extent");
#ifdef _WIN32
    if (!options.memory || !options.memory->staging)
        throw std::invalid_argument("Windows requires a memory projection with staging");
    const auto extent = _fseeki64(file.get(), 0, SEEK_END) == 0 ? _ftelli64(file.get()) : -1;
#else
    const auto extent = fseeko(file.get(), 0, SEEK_END) == 0 ? ftello(file.get()) : -1;
#endif
    if (extent < 0 || static_cast<uint64_t>(extent) != bytes)
        throw std::runtime_error("held file extent mismatch");
    auto impl = std::make_unique<Impl>();
    impl->held = std::move(file);
    impl->reader = std::move(reader);
    impl->file_bytes = bytes;
    return open_impl("held input", options, std::move(impl));
}

llama_model* MoeExpertStream::load_held_model(llama_model_params params) const {
    if (!impl_->held || params.tensor_buft_overrides != tensor_overrides() ||
        params.n_gpu_layers != 0 || params.load_mode != LLAMA_LOAD_MODE_NONE ||
        params.lazy_mode != LLAMA_LAZY_MODE_OFF || params.use_extra_bufts)
        throw std::invalid_argument("held input requires matching CPU stream parameters");
    return llama_model_load_from_file_ptr(impl_->rewind_held(), params);
}

std::unique_ptr<MoeExpertStream> MoeExpertStream::open_impl(const std::string& gguf_path,
                                                            const MoeExpertStreamOptions& options,
                                                            std::unique_ptr<Impl> impl) {
    ggml_context* meta_raw = nullptr;
    std::unique_ptr<gguf_context, GgufDeleter> gguf(
        impl->held ? gguf_init_from_file_ptr(impl->rewind_held(), {true, &meta_raw})
                   : gguf_init_from_file(gguf_path.c_str(), {true, &meta_raw}));
    std::unique_ptr<ggml_context, GgmlDeleter> meta(meta_raw);
    if (!gguf || !meta)
        throw std::runtime_error("cannot read the GGUF header of " + gguf_path);

    const auto split = gguf_find_key(gguf.get(), "split.count");
    if (split >= 0 && (gguf_get_kv_type(gguf.get(), split) != GGUF_TYPE_UINT16 ||
                       gguf_get_val_u16(gguf.get(), split) > 1))
        throw std::runtime_error("a split GGUF cannot be streamed");
    const auto arch_key = gguf_find_key(gguf.get(), "general.architecture");
    if (arch_key < 0)
        throw std::runtime_error("the GGUF has no general.architecture");
    if (gguf_get_kv_type(gguf.get(), arch_key) != GGUF_TYPE_STRING)
        throw std::runtime_error("the GGUF general.architecture is not a string");
    const std::string arch = gguf_get_val_str(gguf.get(), arch_key);
    const MoeArch* table = moe_arch(arch);
    if (!table)
        throw std::runtime_error("architecture " + arch + " is not supported for streaming");

    const uint64_t data_offset = gguf_get_data_offset(gguf.get());
    size_t slot_bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
        const std::string name = gguf_get_tensor_name(gguf.get(), i);
        if (moe_is_unrouted_expert_tensor(arch, name))
            throw std::runtime_error("expert tensor " + name + " is not routed for " + arch);
        const uint64_t offset = gguf_get_tensor_offset(gguf.get(), i);
        if (data_offset > impl->file_bytes || offset > impl->file_bytes - data_offset ||
            gguf_get_tensor_size(gguf.get(), i) > impl->file_bytes - data_offset - offset)
            throw std::runtime_error("tensor extent outside the GGUF file");
        const auto role = moe_routed_role(arch, name);
        if (!role) {
            add_bytes(impl->plan.non_routed_bytes, gguf_get_tensor_size(gguf.get(), i));
            continue;
        }
        const ggml_tensor* t = ggml_get_tensor(meta.get(), name.c_str());
        if (!t)
            throw std::runtime_error("tensor " + name + " missing from the GGUF metadata");
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_Q4_K && t->type != GGML_TYPE_Q6_K)
            throw std::runtime_error("expert tensor " + name + " has type " +
                                     ggml_type_name(t->type) +
                                     "; streaming supports F32, Q4_K and Q6_K");
        if (t->ne[3] != 1 || t->ne[2] < 1 || !ggml_is_contiguous(t) ||
            static_cast<uint64_t>(t->nb[2]) * static_cast<uint64_t>(t->ne[2]) != ggml_nbytes(t))
            throw std::runtime_error("expert tensor " + name + " is not packed expert-major");
        Routed r;
        r.name = name;
        r.descriptor = {*role,
                        t->type,
                        static_cast<uint64_t>(t->ne[0]),
                        static_cast<uint64_t>(t->ne[1]),
                        static_cast<uint64_t>(t->ne[2]),
                        data_offset + offset};
        for (int d = 0; d < 4; ++d)
            r.ne[d] = t->ne[d];
        slot_bytes = std::max(slot_bytes, static_cast<size_t>(t->nb[2]));
        add_bytes(impl->plan.routed_bytes, ggml_nbytes(t));
        impl->by_name.emplace(name, impl->routed.size());
        impl->routed.push_back(std::move(r));
    }
    if (impl->routed.empty())
        throw std::runtime_error("the GGUF has no routed expert tensor");

    std::vector<MoeExpertTensor> descriptors;
    descriptors.reserve(impl->routed.size());
    for (const auto& r : impl->routed)
        descriptors.push_back(r.descriptor);
    const size_t need =
        MoeExpertCache::required_bytes(descriptors.size(), options.slots, slot_bytes);
    if (options.budget_bytes && need > options.budget_bytes)
        throw std::runtime_error("the expert cache needs " + std::to_string(need) +
                                 " bytes, above the budget of " +
                                 std::to_string(options.budget_bytes));
    impl->plan.cache_bytes = need;
    if (options.memory)
        impl->plan.projected_bytes = project_memory(*options.memory, impl->plan);
    // The cache validates every extent against the file and allocates its arena here.
    impl->cache =
        std::make_unique<MoeExpertCache>(*impl->reader, impl->file_bytes, descriptors.data(),
                                         descriptors.size(), options.slots, slot_bytes, need);

    impl->plan.arch = arch;
    impl->plan.routed_tensors = impl->routed.size();
    impl->plan.slot_bytes = slot_bytes;

    std::string roles;
    for (const auto role : table->roles)
        roles += std::string(roles.empty() ? "" : "|") + role_base(role);
    impl->pattern = "^blk\\.[0-9]+\\.ffn_(" + roles + ")_exps\\.weight$";

    const ggml_cpu_expert_provider provider{impl.get(), cb_init_tensor, cb_acquire, cb_release};
    impl->buft = ggml_backend_cpu_expert_stream_buffer_type_new(&provider);
    impl->overrides[0] = {impl->pattern.c_str(), impl->buft};
    impl->overrides[1] = {nullptr, nullptr};
    return std::unique_ptr<MoeExpertStream>(new MoeExpertStream(std::move(impl)));
}

MoeExpertStream::MoeExpertStream(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MoeExpertStream::~MoeExpertStream() = default;

const MoeExpertStreamPlan& MoeExpertStream::plan() const noexcept {
    return impl_->plan;
}

const llama_model_tensor_buft_override* MoeExpertStream::tensor_overrides() const noexcept {
    return impl_->overrides;
}

ggml_backend_buffer_type_t MoeExpertStream::buffer_type() const noexcept {
    return impl_->buft;
}

void MoeExpertStream::check_bound() const {
    if (!impl_->error.empty())
        throw std::runtime_error(impl_->error);
    for (const auto& r : impl_->routed)
        if (!r.bound)
            throw std::runtime_error("routed tensor " + r.name +
                                     " was not allocated in the expert-stream buffer");
}

void MoeExpertStream::set_stop(const std::atomic_bool* stop) noexcept {
    impl_->stop = stop;
}

const std::string& MoeExpertStream::error() const noexcept {
    return impl_->error;
}

const MoeCacheCounters& MoeExpertStream::counters() const noexcept {
    return impl_->cache->counters();
}

} // namespace xllama
