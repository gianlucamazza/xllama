// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#ifdef XLLAMA_UWP

// clang-format off
#include "pch.h"
#include "model-downloader.h"
#include <bcrypt.h>
#include <winrt/Windows.System.Threading.h>
// clang-format on

    #include "xllama/atomic_file.h"
    #include "xllama/catalog_trust.h"
    #include "xllama/download_retry.h"
    #include "xllama/manifest_merge.h"
    #include "xllama/model_file_plan.h"
    #include "xllama/model_provision.h"
    #include "xllama/model_sampling.h"
    #include "xllama/path_utils.h"
    #include "xllama/prefix_snapshot.h"
    #include "xllama/session_spec.h"
    #include "xllama/trained_model.h"
    #include "xllama/withdrawn_models.h"

    #include "inference-bridge.h" // gguf_gpu_layers_knob
    #include "xllama/platform.h"
    #include "xllama/utf8_utils.h"

    #include <atomic>
    #include <chrono>
    #include <exception>
    #include <filesystem>
    #include <fstream>
    #include <memory>
    #include <mutex>

using namespace winrt;
using namespace winrt::Windows::Foundation;
using namespace winrt::Windows::Storage;
using namespace winrt::Windows::Storage::Streams;
using namespace winrt::Windows::Web::Http;
using namespace winrt::Windows::Web::Http::Filters;
using namespace winrt::Windows::UI::Core;

namespace xllama {

static constexpr wchar_t kCompleteMarker[] = L".complete";

bool ModelDownloader::IsComplete(std::wstring const& local_dir) {
    std::filesystem::path p(local_dir);
    if (usb_import_pending(p))
        return false;
    p /= kCompleteMarker;
    return std::filesystem::exists(p);
}

ModelWriteGate& ModelDownloader::WriterGate() {
    static ModelWriteGate gate;
    return gate;
}

namespace {

// Await resume_foreground directly in the caller coroutine. Awaiting an
// IAsyncAction wrapper preserves the caller's apartment and undoes the switch.
// A null dispatcher denotes the API worker; it must stay on that worker.

// RSA public key pinned for the signed model catalogue. The private half lives
// only in the GitHub Actions secret and is never committed or included in an
// artifact.
// BCRYPT_RSAPUBLIC_BLOB: 3072-bit modulus, exponent 65537, big-endian values.
// Rotate by changing key_id and this blob in the same release.
[[maybe_unused]] static constexpr uint8_t kCatalogueLegacyPublicKeyBlob[284] = {
    0x52, 0x53, 0x41, 0x31, 0x00, 0x08, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0xd5, 0x36, 0xac, 0x32,
    0x21, 0x85, 0xff, 0xb5, 0xe0, 0x0a, 0xb5, 0x6a, 0xc7, 0xa9, 0x90, 0x44, 0xc1, 0x68, 0x0f, 0x46,
    0x4a, 0x2e, 0x26, 0xd4, 0x95, 0x37, 0xbd, 0xb7, 0x6b, 0x9a, 0x4d, 0x17, 0x35, 0x07, 0x2d, 0xee,
    0xbd, 0xda, 0x3e, 0xcf, 0x11, 0x5c, 0x48, 0x58, 0xab, 0xcc, 0x0e, 0xdc, 0x0a, 0x6c, 0x66, 0xb9,
    0x06, 0x10, 0x88, 0x60, 0xe1, 0x53, 0x56, 0xdd, 0x00, 0xa0, 0xce, 0x24, 0xa1, 0x1d, 0x2d, 0x20,
    0x5b, 0xc8, 0x84, 0x95, 0x73, 0xb7, 0xef, 0xc1, 0xea, 0x19, 0xe2, 0x2f, 0x71, 0x88, 0xaa, 0xa1,
    0xd4, 0xa0, 0x0c, 0x51, 0xa5, 0xaf, 0x43, 0xb4, 0x3d, 0xbd, 0x67, 0xd7, 0xd6, 0xa0, 0x7f, 0x74,
    0x67, 0x71, 0x2c, 0x58, 0x7e, 0x6a, 0x84, 0xed, 0xf9, 0xf9, 0x0a, 0xcd, 0xf5, 0x03, 0x9e, 0x89,
    0x19, 0xbc, 0x4d, 0x6e, 0xed, 0xa6, 0x0b, 0x56, 0xd8, 0x5a, 0xee, 0xbf, 0x3b, 0x3f, 0xb3, 0xb7,
    0x7a, 0x2f, 0x43, 0x50, 0x4c, 0x50, 0xc0, 0xfc, 0x58, 0xbe, 0x25, 0x4a, 0xe9, 0x46, 0xb9, 0xb3,
    0x93, 0xf9, 0xe7, 0x7d, 0xb2, 0x3f, 0x75, 0x42, 0x41, 0xe3, 0x02, 0x1f, 0xe1, 0x7e, 0x3a, 0xaa,
    0x6f, 0x49, 0x8c, 0xfe, 0xd4, 0xbf, 0xaa, 0x57, 0xd6, 0xdf, 0x48, 0x4f, 0xd4, 0x96, 0x19, 0xff,
    0xb3, 0x58, 0x0a, 0x44, 0x8f, 0x3d, 0xcc, 0x08, 0x2f, 0x52, 0xcc, 0xc9, 0xba, 0xd5, 0xe5, 0x08,
    0x45, 0x5e, 0xd2, 0xdf, 0xd7, 0xdb, 0x3a, 0x49, 0xea, 0x7e, 0x1e, 0x6c, 0xbf, 0x71, 0x81, 0x76,
    0x0d, 0xc0, 0xc2, 0x38, 0x52, 0x9a, 0xea, 0x21, 0xab, 0x33, 0xed, 0x08, 0x60, 0x1e, 0x19, 0x01,
    0x6c, 0xf7, 0xb2, 0xa1, 0xa1, 0x14, 0x66, 0xb4, 0xad, 0x98, 0xef, 0x88, 0xe5, 0x76, 0xe4, 0x39,
    0x88, 0x53, 0x50, 0x10, 0x5d, 0xa4, 0x87, 0x63, 0x31, 0x0c, 0x74, 0x29,
};

// Release key generated for the signed model catalogue. Keep the private key
// only in the GitHub Actions secret; it must never be committed or included in
// an artifact.
static constexpr uint8_t kCataloguePublicKeyBlob[412] = {
    0x52, 0x53, 0x41, 0x31, 0x00, 0x0c, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0xb4, 0x77, 0xa4, 0xab,
    0x55, 0x3e, 0x7d, 0x4c, 0x59, 0x0f, 0x6b, 0xdb, 0x95, 0xe8, 0xf1, 0xdc, 0x4f, 0x47, 0xf5, 0x13,
    0x15, 0x3f, 0x11, 0x6d, 0x0a, 0x27, 0x28, 0x6c, 0x89, 0xff, 0x49, 0xe8, 0x15, 0x1f, 0xec, 0x7d,
    0x78, 0x87, 0x4c, 0xfc, 0x7b, 0x0c, 0xeb, 0xd1, 0x82, 0xe1, 0xe8, 0xef, 0xb0, 0xed, 0x7b, 0x4a,
    0x3d, 0xf6, 0xdf, 0x2a, 0xf8, 0x06, 0xb7, 0x17, 0xf2, 0xd9, 0x4a, 0x70, 0xcb, 0x4a, 0xe0, 0xc9,
    0x07, 0xf1, 0x3e, 0x11, 0xa3, 0x8c, 0xe3, 0xa4, 0xd2, 0x13, 0xff, 0xd8, 0xc4, 0x4e, 0x5f, 0x98,
    0x3c, 0x92, 0xb2, 0xdc, 0x63, 0x09, 0xb5, 0xbb, 0x2b, 0x3b, 0xfa, 0xff, 0xde, 0xf9, 0xfb, 0x70,
    0xbd, 0x9e, 0x38, 0x4a, 0x0a, 0xeb, 0x8b, 0xaa, 0xa2, 0xa3, 0xa5, 0xb8, 0x31, 0x21, 0x21, 0x20,
    0x64, 0xd0, 0x61, 0x1a, 0x22, 0x11, 0x46, 0xf7, 0x6b, 0xc0, 0x94, 0xd7, 0x42, 0x54, 0xc4, 0x68,
    0x47, 0x40, 0xf9, 0xc8, 0x0b, 0x3d, 0x58, 0x17, 0xce, 0x42, 0x32, 0x7c, 0xcd, 0x07, 0xa9, 0xa0,
    0x3d, 0xaa, 0x15, 0x46, 0x2a, 0x81, 0xa3, 0xf4, 0xdb, 0x9d, 0x3a, 0xda, 0x46, 0xd5, 0xcb, 0x05,
    0x36, 0x63, 0x54, 0x64, 0x7d, 0x33, 0xa7, 0xe7, 0x6e, 0xac, 0xaf, 0x03, 0x0b, 0x18, 0x9e, 0x19,
    0xae, 0xbf, 0xf5, 0xd5, 0xeb, 0xea, 0x41, 0x92, 0x71, 0xc4, 0x51, 0x9d, 0x96, 0xbb, 0x42, 0xda,
    0x27, 0xd2, 0x72, 0x80, 0x1e, 0x67, 0x3b, 0x31, 0xcf, 0x91, 0xaf, 0x34, 0xf5, 0xde, 0x1c, 0x4b,
    0xab, 0xd0, 0xff, 0x38, 0xbd, 0x4e, 0x72, 0x4a, 0x41, 0xb5, 0xa7, 0x79, 0xbf, 0x68, 0xbe, 0xfb,
    0xd3, 0x1a, 0xfc, 0xb9, 0x47, 0x99, 0x29, 0x9f, 0x97, 0xec, 0xcc, 0x0a, 0x77, 0x61, 0x4c, 0x99,
    0xa8, 0xb7, 0x95, 0xfe, 0xb0, 0xd4, 0xa3, 0x86, 0x4b, 0x1d, 0x5d, 0xe4, 0xbd, 0x8f, 0xa2, 0xfe,
    0x14, 0x36, 0xc1, 0xa1, 0x0e, 0x8a, 0x0f, 0x74, 0x78, 0x49, 0x26, 0x1c, 0x4a, 0x0c, 0xf4, 0x04,
    0x25, 0x0e, 0x96, 0xec, 0xe4, 0x66, 0x97, 0x0b, 0xb4, 0x30, 0xc8, 0x57, 0x9b, 0x77, 0xfc, 0xa3,
    0x3d, 0x53, 0xd8, 0x3e, 0x57, 0x3d, 0xeb, 0x24, 0xd1, 0x4f, 0xda, 0x87, 0xfd, 0x41, 0x91, 0x71,
    0x8d, 0x18, 0x2c, 0x9e, 0x79, 0x32, 0x39, 0x16, 0x9a, 0x09, 0xf1, 0xb4, 0x16, 0x0f, 0x89, 0x0f,
    0x85, 0x86, 0xcd, 0x7c, 0x13, 0xb0, 0xf1, 0x3e, 0xe6, 0xeb, 0x7a, 0x42, 0x67, 0x1b, 0xec, 0x9e,
    0x35, 0xb8, 0x5b, 0xfa, 0xf1, 0x21, 0x78, 0xf2, 0x7e, 0x1d, 0xfc, 0x22, 0xa8, 0x10, 0x59, 0x56,
    0x0b, 0xd2, 0x1c, 0x19, 0xe1, 0xb2, 0x43, 0xfe, 0xe1, 0xf3, 0x20, 0x81, 0xb7, 0x80, 0x3b, 0x31,
    0xa6, 0x1b, 0xba, 0xe5, 0x63, 0x69, 0xf4, 0x2b, 0x9e, 0xd4, 0xe0, 0x17,
};
static constexpr wchar_t kCatalogueKeyId[] = L"release-v1";

// The envelope's fields come from read_catalogue_document (catalogue.h); this
// checks them and the RSA signature, and yields the signed catalogue text.
bool verify_catalogue_envelope(const CatalogueEnvelope& envelope, std::string& payload_text,
                               ManifestTrust* trust) {
    using namespace winrt::Windows::Security::Cryptography;
    using namespace winrt::Windows::Security::Cryptography::Core;
    try {
        if (envelope.schema_version != 2.0)
            throw winrt::hresult_invalid_argument();
        const std::wstring key_id = utf8_to_wstring(envelope.key_id);
        if (key_id != kCatalogueKeyId)
            throw winrt::hresult_invalid_argument();
        if (envelope.payload.empty() || envelope.signature.empty())
            throw winrt::hresult_invalid_argument();
        auto payload =
            CryptographicBuffer::DecodeFromBase64String(winrt::to_hstring(envelope.payload));
        auto signature =
            CryptographicBuffer::DecodeFromBase64String(winrt::to_hstring(envelope.signature));
        auto key_bytes = CryptographicBuffer::CreateFromByteArray(
            winrt::array_view<const uint8_t>(kCataloguePublicKeyBlob));
        auto provider = AsymmetricKeyAlgorithmProvider::OpenAlgorithm(
            AsymmetricAlgorithmNames::RsaSignPkcs1Sha256());
        auto key =
            provider.ImportPublicKey(key_bytes, CryptographicPublicKeyBlobType::BCryptPublicKey);
        if (!CryptographicEngine::VerifySignature(key, payload, signature))
            throw winrt::hresult_invalid_argument();
        winrt::com_array<uint8_t> bytes;
        CryptographicBuffer::CopyToByteArray(payload, bytes);
        payload_text.assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        if (trust) {
            trust->trusted = true;
            trust->catalogue_version = envelope.catalogue_version;
            trust->key_id = envelope.key_id;
            trust->error.clear();
        }
        return true;
    } catch (...) {
        if (trust) {
            trust->trusted = false;
            trust->error = "catalogue signature verification failed";
        }
        return false;
    }
}

// On-disk size of local_dir/filename (subdir-aware). 0 if missing/unreadable.
uint64_t local_file_size(const std::filesystem::path& local_dir, const std::wstring& rel) {
    std::error_code ec;
    const auto p = local_dir / rel;
    if (!std::filesystem::is_regular_file(p, ec))
        return 0;
    auto sz = std::filesystem::file_size(p, ec);
    return ec ? 0 : static_cast<uint64_t>(sz);
}

enum class FileHashResult { Match, Mismatch, Unavailable };

FileHashResult file_sha256_result(const std::filesystem::path& path, const std::wstring& expected) {
    if (expected.empty())
        return FileHashResult::Match;
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    FileHashResult result = FileHashResult::Unavailable;
    do {
        if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0)
            break;
        DWORD object_len = 0;
        DWORD result_len = 0;
        if (BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&object_len),
                              sizeof(object_len), &result_len, 0) != 0)
            break;
        std::vector<UCHAR> object(object_len);
        if (BCryptCreateHash(alg, &hash, object.data(), object_len, nullptr, 0, 0) != 0)
            break;
        FILE* fp = _wfopen(path.c_str(), L"rb");
        if (!fp)
            break;
        std::array<UCHAR, 256 * 1024> buf{};
        size_t n = 0;
        bool read_ok = true;
        while ((n = fread(buf.data(), 1, buf.size(), fp)) > 0) {
            if (BCryptHashData(hash, buf.data(), static_cast<ULONG>(n), 0) != 0) {
                read_ok = false;
                break;
            }
        }
        read_ok = read_ok && ferror(fp) == 0;
        fclose(fp);
        if (!read_ok)
            break;
        std::array<UCHAR, 32> digest{}; // SHA-256 digest length
        if (BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0) != 0)
            break;
        static constexpr char hex[] = "0123456789abcdef";
        std::string actual;
        actual.reserve(digest.size() * 2);
        for (UCHAR b : digest) {
            actual.push_back(hex[b >> 4]);
            actual.push_back(hex[b & 0x0f]);
        }
        result = actual == ::xllama::wstring_to_utf8(expected) ? FileHashResult::Match
                                                               : FileHashResult::Mismatch;
    } while (false);
    if (hash)
        BCryptDestroyHash(hash);
    if (alg)
        BCryptCloseAlgorithmProvider(alg, 0);
    return result;
}

// Cancels the network operation in flight once nothing has arrived for
// kDownloadStallSeconds (download_retry.h, #1192). Windows.Web.Http has no
// timeout: a server that never sends headers, or a body that goes quiet, would
// otherwise keep the coroutine suspended with no exception to retry on. A
// thread-pool timer polls; nothing blocks a thread while it waits. arm() starts
// the count for one operation, so a slow body whose reads keep returning data
// is never cut.
class StallWatchdog {
  public:
    StallWatchdog() : state_(std::make_shared<State>()) {
        // The timer holds a weak reference: a strong one would keep the state
        // alive through the timer it owns.
        std::weak_ptr<State> weak = state_;
        state_->timer = winrt::Windows::System::Threading::ThreadPoolTimer::CreatePeriodicTimer(
            [weak](winrt::Windows::System::Threading::ThreadPoolTimer const&) {
                if (auto st = weak.lock())
                    st->tick();
            },
            std::chrono::seconds(::xllama::kDownloadWatchdogSeconds));
    }
    ~StallWatchdog() {
        std::lock_guard<std::mutex> lock(state_->mtx);
        if (state_->timer)
            state_->timer.Cancel();
        state_->op = nullptr;
    }
    StallWatchdog(const StallWatchdog&) = delete;
    StallWatchdog& operator=(const StallWatchdog&) = delete;

    void arm(IAsyncInfo const& op) {
        std::lock_guard<std::mutex> lock(state_->mtx);
        state_->op = op;
        state_->stalled = false;
        state_->since = std::chrono::steady_clock::now();
    }
    // True when the timer cancelled the operation armed last.
    bool disarm() {
        std::lock_guard<std::mutex> lock(state_->mtx);
        state_->op = nullptr;
        return state_->stalled;
    }

  private:
    struct State {
        std::mutex mtx;
        IAsyncInfo op{nullptr};
        bool stalled = false;
        std::chrono::steady_clock::time_point since{};
        winrt::Windows::System::Threading::ThreadPoolTimer timer{nullptr};
        void tick() {
            std::lock_guard<std::mutex> lock(mtx);
            if (!op)
                return;
            const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - since)
                                    .count();
            if (!::xllama::download_stalled(waited))
                return;
            stalled = true;
            try {
                op.Cancel();
            } catch (...) {
            }
            op = nullptr;
        }
    };
    std::shared_ptr<State> state_;
};

} // namespace

IAsyncAction ModelDownloader::DownloadAsync(std::wstring hf_repo_url, std::wstring local_dir,
                                            std::vector<ModelFile> files, CoreDispatcher dispatcher,
                                            std::function<void(uint64_t, uint64_t)> on_progress,
                                            std::function<void(bool, std::wstring)> on_done,
                                            std::vector<std::wstring> publish_files) {
    ModelWriteOperation writer(WriterGate(), std::filesystem::path(local_dir));
    bool finished = false;
    auto done = [&writer, &on_done, &finished](bool ok, std::wstring error) {
        if (finished)
            return;
        finished = true;
        writer.release();
        on_done(ok, std::move(error));
    };
    auto done_from_catch = [&writer, &on_done, &finished, dispatcher](bool ok, std::wstring error) {
        if (finished)
            return;
        finished = true;
        writer.release();
        if (!dispatcher) {
            on_done(ok, std::move(error));
            return;
        }
        dispatcher.RunAsync(CoreDispatcherPriority::Normal,
                            [on_done, ok, error = std::move(error)]() { on_done(ok, error); });
    };
    if (!writer.owns_lock()) {
        log_output("[downloader] writer busy: no files changed\n");
        if (dispatcher)
            co_await winrt::resume_foreground(dispatcher);
        done(false, kBusyError);
        co_return;
    }
    // Filesystem callers can supply forward slashes; WinRT StorageFolder
    // requires a native Windows path even when the directory already exists.
    local_dir = std::filesystem::path(local_dir).make_preferred().wstring();
    // Compute total bytes for progress display.
    uint64_t total_bytes = 0;
    for (auto const& f : files)
        total_bytes += f.approx_bytes;

    co_await resume_background();
    try {
        HttpBaseProtocolFilter filter;
        filter.AllowAutoRedirect(true);
        // The default filter also writes each response to the system HTTP
        // cache. A model body is streamed to LocalState already, so caching it
        // would store the bytes a second time during the transfer.
        filter.CacheControl().WriteBehavior(HttpCacheWriteBehavior::NoCache);
        HttpClient client(filter);

        // Default User-Agent is blocked by some CDNs; set something reasonable.
        client.DefaultRequestHeaders().UserAgent().TryParseAdd(L"xllama/0.1 WinRT");

        uint64_t bytes_done = 0;
        constexpr uint32_t kBufSize = 256 * 1024; // 256 KB read buffer
        constexpr int kMaxAttempts = ::xllama::kDownloadMaxAttempts;
        StallWatchdog watchdog;
        const std::filesystem::path local_dir_fs(local_dir);

        std::vector<PinCheck> decisions;
        decisions.reserve(files.size());
        std::wstring unverified_name;
        for (const auto& f : files) {
            const uint64_t have = local_file_size(local_dir_fs, f.filename);
            PresentFile obs{f.filename, have, {}};
            ManifestFilePin pin =
                make_file_pin(f.filename, f.approx_bytes, ::xllama::wstring_to_utf8(f.sha256),
                              ::xllama::wstring_to_utf8(f.role));
            PinCheck c = classify_file_pin(&obs, pin);
            if (c == PinCheck::Ok && !f.sha256.empty()) {
                FileHashResult hr = file_sha256_result(local_dir_fs / f.filename, f.sha256);
                for (int r = 0; r < kHashVerifyRetries && hr == FileHashResult::Unavailable; ++r) {
                    co_await winrt::resume_after(std::chrono::seconds(kHashVerifyRetryPauseS));
                    hr = file_sha256_result(local_dir_fs / f.filename, f.sha256);
                }
                if (hr == FileHashResult::Match) {
                    obs.sha256 = ::xllama::wstring_to_utf8(f.sha256);
                    c = classify_file_pin(&obs, pin);
                } else if (hr == FileHashResult::Mismatch) {
                    c = PinCheck::Refetch;
                } else {
                    obs.hash_unreadable = true;
                    c = classify_file_pin(&obs, pin);
                }
            }
            decisions.push_back(c);
            if (c == PinCheck::Unverified && unverified_name.empty())
                unverified_name = f.filename;
        }

        {
            size_t n_ok = 0, n_fetch = 0, n_unv = 0;
            for (PinCheck c : decisions) {
                if (c == PinCheck::Ok)
                    ++n_ok;
                else if (c == PinCheck::Refetch)
                    ++n_fetch;
                else
                    ++n_unv;
            }
            log_output(("[downloader] plan: " + std::to_string(n_fetch) + " fetch, " +
                        std::to_string(n_ok) + " skip, " + std::to_string(n_unv) + " unverified\n")
                           .c_str());
        }

        // Free-space preflight: fail before the first request, with both
        // numbers, instead of at the last megabyte of a multi-gigabyte body.
        {
            std::vector<DownloadSpaceFile> fetch;
            for (size_t i = 0; i < files.size(); ++i) {
                if (decisions[i] != PinCheck::Refetch)
                    continue;
                const auto& file = files[i];
                // A killed earlier transfer may have left its staging file.
                // The fetch below always starts from byte zero. Reclaim that
                // space under the writer permit before measuring the volume.
                std::error_code cleanup_ec;
                if (!writer.discard_partial(file.filename, cleanup_ec))
                    throw std::filesystem::filesystem_error(
                        "Cannot reclaim download staging file",
                        local_dir_fs / (file.filename + L".part"), cleanup_ec);
                fetch.push_back({file.approx_bytes, local_file_size(local_dir_fs, file.filename),
                                 local_file_size(local_dir_fs, file.filename + L".previous")});
            }
            std::error_code begin_ec;
            DownloadSpaceCheck space;
            if (!writer.begin(begin_ec, download_peak_bytes(fetch), space)) {
                const auto msg = space.ok ? "Cannot prepare model write: " + begin_ec.message()
                                          : download_space_error(space);
                log_output(("[downloader] " + msg + "\n").c_str());
                if (dispatcher)
                    co_await winrt::resume_foreground(dispatcher);
                done(false, utf8_to_wstring(msg));
                co_return;
            }
            log_output("[downloader] writer acquired: download\n");
        }

        for (size_t i = 0; i < files.size(); ++i) {
            const auto& f = files[i];
            if (decisions[i] == PinCheck::Ok) {
                const uint64_t have = local_file_size(local_dir_fs, f.filename);
                bytes_done += (f.approx_bytes > 0 ? f.approx_bytes : have);
                log_output(("[downloader] skip " + ::xllama::wstring_to_utf8(f.filename) +
                            " (already present, " + std::to_string(have) + " bytes)\n")
                               .c_str());
                auto snap_done = bytes_done;
                auto snap_total = total_bytes;
                if (dispatcher)
                    co_await winrt::resume_foreground(dispatcher);
                on_progress(snap_done, snap_total);
                co_await resume_background();
                continue;
            }
            if (decisions[i] == PinCheck::Unverified) {
                log_output(("[downloader] cannot verify " + ::xllama::wstring_to_utf8(f.filename) +
                            " (hash unavailable); keeping it, not refetching\n")
                               .c_str());
                continue;
            }

            auto url_str = hf_repo_url + L"/" + (f.remote.empty() ? f.filename : f.remote);
            Uri uri(url_str);

            std::wstring last_err;
            bool file_ok = false;

            for (int attempt = 1; attempt <= kMaxAttempts && !file_ok; ++attempt) {
                if (attempt > 1) {
                    const int backoff_s = ::xllama::download_backoff_seconds(attempt);
                    log_output(("[downloader] retry " + std::to_string(attempt) + "/" +
                                std::to_string(kMaxAttempts) + " for " +
                                ::xllama::wstring_to_utf8(f.filename) + " after " +
                                std::to_string(backoff_s) + "s\n")
                                   .c_str());
                    co_await winrt::resume_after(std::chrono::seconds(backoff_s));
                }

                // --- Send HTTP request --------------------------------------------
                HttpRequestMessage req(HttpMethod::Get(), uri);
                HttpResponseMessage resp{nullptr};
                last_err.clear();
                // co_await is illegal inside a catch block (MSVC C2304): flag the
                // failure and await/report after the try/catch.
                const std::string file_u8 = ::xllama::wstring_to_utf8(f.filename);
                // Logs the fault and says whether the attempt loop goes on.
                auto fault = [&](::xllama::DownloadFault kind, int http_status,
                                 const std::string& detail) {
                    last_err =
                        utf8_to_wstring(::xllama::download_fault_text(kind, file_u8, detail));
                    log_output(
                        ("[downloader] " + ::xllama::wstring_to_utf8(last_err) + "\n").c_str());
                    return ::xllama::download_after_fault(kind, http_status, attempt).retry;
                };
                bool net_failed = false;
                {
                    auto send =
                        client.SendRequestAsync(req, HttpCompletionOption::ResponseHeadersRead);
                    watchdog.arm(send);
                    try {
                        resp = co_await send;
                    } catch (...) {
                        net_failed = true;
                    }
                    const bool stalled = watchdog.disarm();
                    if (net_failed && fault(stalled ? ::xllama::DownloadFault::Stall
                                                    : ::xllama::DownloadFault::Network,
                                            0, {}))
                        continue;
                }
                if (net_failed) {
                    if (dispatcher)
                        co_await winrt::resume_foreground(dispatcher);
                    done(false, last_err);
                    co_return;
                }

                if (!resp.IsSuccessStatusCode()) {
                    const int code = static_cast<int>(resp.StatusCode());
                    if (fault(::xllama::DownloadFault::HttpStatus, code, std::to_string(code)))
                        continue;
                    if (dispatcher)
                        co_await winrt::resume_foreground(dispatcher);
                    done(false, last_err);
                    co_return;
                }

                // --- Open target file ---------------------------------------------
                // filename may carry a relative subpath (e.g. "unet/model.onnx");
                // create intermediate folders as needed.
                //
                // Download into "<leaf>.part" and rename over the target only after
                // the full body is written. ReplaceExisting directly on the live file
                // truncated a good model.onnx first and secured bytes later — any
                // mid-download failure (or a locked mmap'd model) left a corrupt
                // 464 MB file that OgaCreateModel then failed to parse.
                StorageFolder folder{nullptr};
                StorageFile out_file{nullptr};
                std::wstring leaf;
                bool create_failed = false;
                try {
                    folder = co_await StorageFolder::GetFolderFromPathAsync(local_dir);
                    leaf = f.filename;
                    size_t sep;
                    while ((sep = leaf.find_first_of(L"/\\")) != std::wstring::npos) {
                        folder = co_await folder.CreateFolderAsync(
                            winrt::hstring(leaf.substr(0, sep)),
                            CreationCollisionOption::OpenIfExists);
                        leaf = leaf.substr(sep + 1);
                    }
                    out_file = co_await folder.CreateFileAsync(
                        winrt::hstring(leaf + L".part"), CreationCollisionOption::ReplaceExisting);
                } catch (...) {
                    last_err = L"Cannot create file " + f.filename + L" in " + local_dir;
                    create_failed = true;
                }
                if (create_failed) {
                    if (dispatcher)
                        co_await winrt::resume_foreground(dispatcher);
                    done(false, last_err);
                    co_return;
                }

                IRandomAccessStream out_stream{nullptr};
                bool open_failed = false;
                try {
                    out_stream = co_await out_file.OpenAsync(FileAccessMode::ReadWrite);
                } catch (...) {
                    last_err = L"Cannot open " + f.filename + L" for write";
                    open_failed = true;
                }
                if (open_failed) {
                    if (dispatcher)
                        co_await winrt::resume_foreground(dispatcher);
                    done(false, last_err);
                    co_return;
                }

                // --- Stream response body to file in chunks -----------------------
                auto out_writer = DataWriter(out_stream.GetOutputStreamAt(0));
                Buffer buf(kBufSize);

                const uint64_t bytes_before = bytes_done;
                uint64_t file_bytes = 0;
                bool read_failed = false;
                bool read_stalled = false;
                bool write_failed = false;
                IInputStream content_stream{nullptr};
                {
                    auto open = resp.Content().ReadAsInputStreamAsync();
                    watchdog.arm(open);
                    try {
                        content_stream = co_await open;
                    } catch (...) {
                        read_failed = true;
                    }
                    read_stalled = watchdog.disarm();
                }
                while (!read_failed) {
                    IBuffer read_buf{nullptr};
                    {
                        // Each read restarts the stall count: a slow body that
                        // keeps delivering bytes is never cut.
                        auto read =
                            content_stream.ReadAsync(buf, kBufSize, InputStreamOptions::Partial);
                        watchdog.arm(read);
                        try {
                            read_buf = co_await read;
                        } catch (...) {
                            read_failed = true;
                        }
                        read_stalled = watchdog.disarm();
                    }
                    if (read_failed)
                        break;

                    if (read_buf.Length() == 0)
                        break;

                    // A write failure (disk full) must not leave the .part
                    // behind: it would hold the space the next attempt needs.
                    try {
                        out_writer.WriteBuffer(read_buf);
                        co_await out_writer.StoreAsync();
                    } catch (winrt::hresult_error const& e) {
                        last_err = utf8_to_wstring(::xllama::download_fault_text(
                            ::xllama::DownloadFault::Write, file_u8,
                            ::xllama::wstring_to_utf8(std::wstring(e.message().c_str()))));
                        write_failed = true;
                    } catch (...) {
                        last_err = utf8_to_wstring(
                            ::xllama::download_fault_text(::xllama::DownloadFault::Write, file_u8));
                        write_failed = true;
                    }
                    if (write_failed)
                        break;

                    bytes_done += read_buf.Length();
                    file_bytes += read_buf.Length();

                    if (bytes_done % (512 * 1024) < kBufSize) {
                        auto snap_done = bytes_done;
                        auto snap_total = total_bytes;
                        if (dispatcher)
                            co_await winrt::resume_foreground(dispatcher);
                        on_progress(snap_done, snap_total);
                        co_await resume_background();
                    }

                    // Every pinned byte is here: the SHA-256 check below
                    // decides, whether or not the server ever ends the body.
                    if (::xllama::download_body_complete(file_bytes, f.approx_bytes,
                                                         !f.sha256.empty()))
                        break;
                }

                if (read_failed || write_failed) {
                    // Drop partial file; a read error retries from scratch, a
                    // write error does not (the volume will not have grown).
                    try {
                        co_await out_writer.FlushAsync();
                    } catch (...) {
                    }
                    out_writer.DetachStream();
                    out_stream = nullptr;
                    bytes_done = bytes_before;
                    try {
                        co_await out_file.DeleteAsync();
                    } catch (...) {
                    }
                    if (write_failed)
                        log_output(
                            ("[downloader] " + ::xllama::wstring_to_utf8(last_err) + "\n").c_str());
                    if (read_failed && fault(read_stalled ? ::xllama::DownloadFault::Stall
                                                          : ::xllama::DownloadFault::Read,
                                             0, {}))
                        continue;
                    if (dispatcher)
                        co_await winrt::resume_foreground(dispatcher);
                    done(false, last_err);
                    co_return;
                }

                co_await out_writer.FlushAsync();
                out_writer.DetachStream();
                out_stream = nullptr;

                // Verify the complete staged file before replacing a usable target.
                // Unavailable is a failure here: we just wrote the bytes.
                if (!f.sha256.empty() && file_sha256_result(local_dir_fs / (f.filename + L".part"),
                                                            f.sha256) != FileHashResult::Match) {
                    // A body corrupted in transit is transient: drop the .part
                    // and use the attempts left (#1192).
                    const bool again = fault(::xllama::DownloadFault::HashMismatch, 0, {});
                    bytes_done = bytes_before;
                    try {
                        co_await out_file.DeleteAsync();
                    } catch (...) {
                    }
                    if (again)
                        continue;
                    if (dispatcher)
                        co_await winrt::resume_foreground(dispatcher);
                    done(false, last_err);
                    co_return;
                }

                // Atomically promote the completed .part over the target. The old
                // file is backed up before promotion. A locked target fails the
                // rename here without having destroyed the existing model.
                {
                    const auto target = local_dir_fs / f.filename;
                    const auto previous = std::filesystem::path(target.wstring() + L".previous");
                    std::error_code backup_ec;
                    if (std::filesystem::is_regular_file(target, backup_ec) &&
                        !std::filesystem::copy_file(
                            target, previous, std::filesystem::copy_options::overwrite_existing,
                            backup_ec)) {
                        last_err = L"Cannot back up " + f.filename;
                        try {
                            co_await out_file.DeleteAsync();
                        } catch (...) {
                        }
                        if (dispatcher)
                            co_await winrt::resume_foreground(dispatcher);
                        done(false, last_err);
                        co_return;
                    }
                }
                bool rename_failed = false;
                try {
                    co_await out_file.RenameAsync(winrt::hstring(leaf),
                                                  NameCollisionOption::ReplaceExisting);
                } catch (...) {
                    last_err = L"Cannot replace " + f.filename + L" (target in use?)";
                    rename_failed = true;
                }
                if (rename_failed) {
                    try {
                        co_await out_file.DeleteAsync();
                    } catch (...) {
                    }
                    if (dispatcher)
                        co_await winrt::resume_foreground(dispatcher);
                    done(false, last_err);
                    co_return;
                }

                log_output(("[downloader] " + ::xllama::wstring_to_utf8(f.filename) + " done (" +
                            std::to_string(bytes_done) + " bytes total so far)\n")
                               .c_str());
                file_ok = true;
            }

            if (!file_ok) {
                if (dispatcher)
                    co_await winrt::resume_foreground(dispatcher);
                done(false, last_err.empty() ? L"Download failed for " + f.filename : last_err);
                co_return;
            }
        }

        if (!unverified_name.empty()) {
            if (dispatcher)
                co_await winrt::resume_foreground(dispatcher);
            done(false, L"Could not verify " + unverified_name + L"; will retry");
            co_return;
        }

        std::vector<std::wstring> expected = std::move(publish_files);
        if (expected.empty()) {
            for (const auto& file : files)
                expected.push_back(file.filename);
        }
        std::error_code complete_ec;
        if (!writer.complete(expected, complete_ec)) {
            if (dispatcher)
                co_await winrt::resume_foreground(dispatcher);
            done(false, L"Cannot complete model write: " + utf8_to_wstring(complete_ec.message()));
            co_return;
        }

        if (dispatcher)
            co_await winrt::resume_foreground(dispatcher);
        done(true, L"");
    } catch (winrt::hresult_error const& e) {
        log_output(("[downloader] exception: " +
                    ::xllama::wstring_to_utf8(std::wstring(e.message().c_str())) + "\n")
                       .c_str());
        done_from_catch(false, std::wstring(e.message().c_str()));
        co_return;
    } catch (std::exception const& e) {
        log_output((std::string("[downloader] exception: ") + e.what() + "\n").c_str());
        done_from_catch(false, utf8_to_wstring(e.what()));
        co_return;
    } catch (...) {
        log_output("[downloader] unexpected exception; aborting write, process continues\n");
        done_from_catch(false, L"unexpected download error");
        co_return;
    }
}

IAsyncAction ModelDownloader::RollbackAsync(std::wstring local_dir, std::vector<ModelFile> files,
                                            CoreDispatcher dispatcher,
                                            std::function<void(bool, std::wstring)> on_done) {
    ModelWriteOperation writer(WriterGate(), std::filesystem::path(local_dir));
    auto done = [&writer, &on_done](bool ok, std::wstring error) {
        writer.release();
        on_done(ok, std::move(error));
    };
    if (!writer.owns_lock()) {
        log_output("[downloader] writer busy: no files changed\n");
        if (dispatcher)
            co_await winrt::resume_foreground(dispatcher);
        done(false, kBusyError);
        co_return;
    }
    co_await resume_background();
    const std::filesystem::path root(local_dir);
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> moves;
    for (const auto& file : files) {
        const auto current = root / file.filename;
        const auto previous = std::filesystem::path(current.wstring() + L".previous");
        std::error_code ec;
        if (!std::filesystem::is_regular_file(previous, ec)) {
            if (dispatcher)
                co_await winrt::resume_foreground(dispatcher);
            done(false, L"No rollback generation for " + file.filename);
            co_return;
        }
        moves.emplace_back(current, previous);
    }

    std::error_code begin_ec;
    if (!writer.begin(begin_ec)) {
        if (dispatcher)
            co_await winrt::resume_foreground(dispatcher);
        done(false, L"Cannot prepare rollback: " + utf8_to_wstring(begin_ec.message()));
        co_return;
    }
    for (const auto& [current, previous] : moves) {
        // One write-through replace: no window without either generation.
        std::error_code ec;
        if (!durable_rename(previous, current, ec)) {
            log_output(("[downloader] rollback move failed: " + ec.message() + "\n").c_str());
            if (dispatcher)
                co_await winrt::resume_foreground(dispatcher);
            done(false, L"Cannot restore rollback generation");
            co_return;
        }
    }
    std::error_code marker_ec;
    if (!writer.complete({}, marker_ec)) {
        if (dispatcher)
            co_await winrt::resume_foreground(dispatcher);
        done(false, L"Cannot write rollback marker");
        co_return;
    }
    if (dispatcher)
        co_await winrt::resume_foreground(dispatcher);
    done(true, L"");
}

// ---------------------------------------------------------------------------
// Model catalogue (models/manifest.json)
// ---------------------------------------------------------------------------

namespace {

// Parse a catalogue document (catalogue.h). Entries that break the schema are
// skipped with a log line; the rest load.
std::vector<ManifestEntry> parse_manifest(const std::string& text) {
    std::vector<std::string> skipped;
    std::vector<ManifestEntry> out = parse_catalogue(text, &skipped);
    for (const std::string& reason : skipped)
        log_output(("[catalogue] skip " + reason + "\n").c_str());
    return out;
}

std::vector<ManifestEntry> read_manifest_file(std::wstring const& path,
                                              ManifestTrust* trust = nullptr) {
    FILE* fp = _wfopen(path.c_str(), L"rb");
    if (!fp)
        return {};
    std::string bytes;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        bytes.append(buf, n);
    fclose(fp);
    const CatalogueDocument doc = read_catalogue_document(bytes);
    if (doc.kind == CatalogueDocKind::Invalid)
        return parse_manifest(bytes); // loads nothing; logs why the file cannot be parsed
    if (doc.kind == CatalogueDocKind::Signed) {
        std::string payload;
        if (!verify_catalogue_envelope(doc.envelope, payload, trust))
            return {};
        return parse_manifest(payload);
    }
    if (trust) {
        trust->trusted = false;
        trust->error = "catalogue is unsigned";
    }
    return parse_manifest(bytes);
}

bool dir_has_ort_or_gguf(const std::filesystem::path& dir) {
    std::error_code ec;
    if (std::filesystem::exists(dir / L"genai_config.json", ec))
        return true;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec))
            continue;
        auto ext = ent.path().extension().wstring();
        if (ext == L".gguf")
            return true;
    }
    return false;
}

// Directory-relative paths of every regular file under `dir` (recursive, so
// diffusion subdir files like unet/model.onnx are seen). The .complete marker is
// bookkeeping, not a model file — omit it. Empty if the dir is absent.
std::vector<std::wstring> list_relative_files(const std::filesystem::path& dir) {
    std::vector<std::wstring> out;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec))
        return out;
    for (const auto& ent : std::filesystem::recursive_directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec))
            continue;
        // Lexical relative path — NOT std::filesystem::relative(), which calls
        // weakly_canonical() on both operands and fails inside the Xbox
        // AppContainer on inaccessible parent segments (same class of failure as
        // the documented ORT external-data gotcha). When it failed here, every
        // file was skipped, the list came back empty, and EnsureModel declared a
        // fully-present GPU model "missing" — triggering a destructive
        // re-download that truncated a good model.onnx.
        auto rel = ent.path().lexically_relative(dir);
        if (rel.empty())
            continue;
        std::wstring w = rel.wstring();
        if (w == L".complete")
            continue;
        out.push_back(std::move(w));
    }
    return out;
}

// Is `dir` provisioned? Loose mode (empty expected) keeps the historical
// any-gguf/genai_config check; expected mode requires the manifest's current file
// set to be present (so a stale quant no longer counts as provisioned).
bool dir_provisioned(const std::filesystem::path& dir, const std::vector<std::wstring>& expected) {
    if (expected.empty())
        return dir_has_ort_or_gguf(dir);
    return dir_satisfies_expected_files(list_relative_files(dir), expected);
}

} // namespace

std::wstring ModelDownloader::FirstUnverifiedFile(std::wstring const& local_dir,
                                                  std::vector<ModelFile> const& files) {
    const std::filesystem::path dir(local_dir);
    std::vector<PresentFile> present;
    std::vector<ManifestFilePin> pins;
    for (const auto& f : files) {
        const std::string sha = ::xllama::wstring_to_utf8(f.sha256);
        pins.push_back(
            make_file_pin(f.filename, f.approx_bytes, sha, ::xllama::wstring_to_utf8(f.role)));
        PresentFile obs{f.filename, local_file_size(dir, f.filename), {}};
        if (obs.size != 0 && !f.sha256.empty()) {
            switch (file_sha256_result(dir / f.filename, f.sha256)) {
            case FileHashResult::Match:
                obs.sha256 = sha;
                break;
            case FileHashResult::Mismatch:
                return f.filename;
            case FileHashResult::Unavailable:
                obs.hash_unreadable = true;
                break;
            }
        }
        present.push_back(std::move(obs));
    }
    return first_unsatisfied_pin(present, pins);
}

bool IsModelProvisioned(std::wstring const& model_name) {
    return IsModelProvisioned(model_name, {});
}

namespace {
// |follow_adapter|: a trained adapter has no weights of its own, so it is there
// when its base is. The base is looked up once, never as another adapter, so
// two adapters naming each other cannot recurse.
bool model_provisioned(std::wstring const& model_name,
                       std::vector<std::wstring> const& expected_files, bool follow_adapter) {
    if (model_name.empty())
        return false;

    auto local = ApplicationData::Current().LocalFolder();
    const std::filesystem::path local_root(local.Path().c_str());
    if (const auto trained = read_trained_model(local_root, wstring_to_utf8(model_name));
        trained && trained->adapter)
        return follow_adapter &&
               model_provisioned(utf8_to_wstring(trained->base.id), {}, /*follow_adapter=*/false);
    // LocalState\models\<id>, or LocalState\trained\<id> for a trained model.
    std::wstring local_dir = local_model_dir(local_root, wstring_to_utf8(model_name)).wstring();
    // The .complete marker is a fast-path ONLY in loose mode: in expected mode a
    // stale-quant dir can still carry a valid old marker — exactly what defeats
    // auto-upgrade — so the expected-file scan is authoritative there.
    if (usb_import_pending(local_dir))
        return false;
    if (expected_files.empty() && ModelDownloader::IsComplete(local_dir))
        return true;
    if (dir_provisioned(std::filesystem::path(local_dir), expected_files))
        return true;

    try {
        auto pkg = winrt::Windows::ApplicationModel::Package::Current();
        std::wstring installed =
            std::wstring(pkg.InstalledPath().c_str()) + L"\\models\\" + model_name;
        if (dir_provisioned(std::filesystem::path(installed), expected_files))
            return true;
    } catch (...) {
    }

    // USB cache written by EnsureModelAsync when a removable model is found.
    std::wstring cache_path = std::wstring(local.Path().c_str()) + L"\\usb_model_root.txt";
    FILE* fp = _wfopen(cache_path.c_str(), L"r");
    if (fp) {
        wchar_t root[512] = {};
        if (fgetws(root, static_cast<int>(std::size(root)), fp)) {
            std::wstring usb = root;
            while (!usb.empty() &&
                   (usb.back() == L'\n' || usb.back() == L'\r' || usb.back() == L' '))
                usb.pop_back();
            if (!usb.empty() && usb.back() == L'\\')
                usb.pop_back();
            if (!usb.empty()) {
                std::wstring usb_dir = usb + L"\\xllama\\models\\" + model_name;
                if (dir_provisioned(std::filesystem::path(usb_dir), expected_files))
                    return true;
            }
        }
        fclose(fp);
    }
    return false;
}
} // namespace

bool IsModelProvisioned(std::wstring const& model_name,
                        std::vector<std::wstring> const& expected_files) {
    return model_provisioned(model_name, expected_files, /*follow_adapter=*/true);
}

std::size_t CatalogueHeadroomMb(const std::string& model) {
    const auto manifest = LoadModelManifest();
    const ManifestEntry* entry = FindManifestEntry(manifest, utf8_to_wstring(model));
    return entry ? static_cast<std::size_t>(entry->headroom_mb) : 0;
}

SessionParams CatalogueSessionParams(const std::string& model) {
    const auto manifest = LoadModelManifest();
    const ManifestEntry* entry = FindManifestEntry(manifest, utf8_to_wstring(model));
    CatalogueLoad c;
    if (entry) {
        c.found = true;
        c.gguf = entry->kind == L"gguf";
        c.n_ctx = entry->n_ctx;
        c.gpu_layers = entry->gpu_layers;
        c.kv_q8 = entry->kv_q8;
        c.lora = wstring_to_utf8(entry->lora);
        c.lora_scale = static_cast<float>(entry->lora_scale);
        c.base = wstring_to_utf8(trained_adapter_base(*entry));
    }
    SessionParams sp =
        resolve_session_params(model, c, resolve_model_path(model), bridge::gguf_gpu_layers_knob(),
                               bridge::gguf_n_threads_knob());
    sp.prefix_snapshots = prefix_snapshots_enabled(bridge::hybrid_prefix_snapshots_knob());
    sp.resident_flash_kv = c.gguf && bridge::gguf_resident_flash_kv_enabled();
    return sp;
}

std::vector<ManifestEntry> LoadModelManifest(ManifestTrust* trust, bool include_local_override) {
    // 1. Bundled catalogue (base).
    auto pkg = winrt::Windows::ApplicationModel::Package::Current();
    ManifestTrust bundled_trust;
    auto entries = read_manifest_file(
        std::wstring(pkg.InstalledPath().c_str()) + L"\\models\\manifest.json", &bundled_trust);
    #ifdef XLLAMA_STORE_SKU
    if (!bundled_trust.trusted) {
        if (trust)
            *trust = bundled_trust;
        log_output("[manifest] ERROR: Store requires a signed catalogue\\n");
        return {};
    }
    if (!trusted_entries_have_hashes(entries)) {
        bundled_trust.trusted = false;
        bundled_trust.error = "trusted catalogue contains an unpinned download";
        if (trust)
            *trust = bundled_trust;
        log_output("[manifest] ERROR: trusted catalogue contains an unpinned download\\n");
        return {};
    }
    if (trust)
        *trust = bundled_trust;
    #else
    if (trust)
        *trust = bundled_trust;
    #endif
    // 2. LocalState override (uploadable via Device Portal, no reinstall),
    // merged PER ENTRY: a same-name entry replaces the bundled one, a new name
    // is appended. The override no longer hides bundled entries it does not
    // mention — a stale override used to shadow the whole catalogue (found
    // 2026-07-10: an Exp-2-era single-entry override made sd-turbo-fp16 and
    // the GGUF entries invisible after the catalogue grew).
    std::vector<ManifestEntry> override_entries;
    if (include_local_override) {
        auto local = winrt::Windows::Storage::ApplicationData::Current().LocalFolder();
        override_entries =
            read_manifest_file(std::wstring(local.Path().c_str()) + L"\\manifest.json");
    }
    #ifdef XLLAMA_STORE_SKU
    (void)override_entries;
    override_entries.clear();
    #endif
    if (!override_entries.empty()) {
        for (const auto& e : override_entries) {
            if (model_id_is_withdrawn(e.name)) {
                log_output("[manifest] ignoring withdrawn id " + wstring_to_utf8(e.name) +
                           " in LocalState override\n");
            }
        }
        drop_withdrawn_entries(override_entries);
    }
    if (!override_entries.empty()) {
        log_output("[manifest] merging LocalState\\manifest.json override (per-entry)\n");
        for (auto& e : override_entries)
            e.origin = ModelOrigin::Override; // what the JSON says never makes it the catalogue
        merge_manifest_entries(entries, std::move(override_entries));
    }
    #ifndef XLLAMA_STORE_SKU
    // 3. Models trained on this console, from LocalState\trained (trained_model.h):
    // their own entries, never an override, never shadowing a catalogue id.
    if (include_local_override) {
        const std::filesystem::path local(
            winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path().c_str());
        std::vector<std::string> skipped;
        merge_trained_entries(entries, list_trained_models(local, &skipped), &skipped);
        for (const std::string& why : skipped)
            log_output("[manifest] trained model skipped: " + why + "\n");
    }
    #endif
    #ifdef XLLAMA_STORE_SKU
    filter_store_catalogue(entries);
    #endif
    if (entries.empty())
        // No built-in model list: every model comes from the catalogue, and the
        // model choice says the catalogue cannot be read instead of offering a
        // model nobody picked. Store: the App-budget filter can also empty it.
        log_output("[manifest] ERROR: the model catalogue is empty or cannot be read\n");
    return entries;
}

} // namespace xllama

#endif // XLLAMA_UWP
