// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string_view>
#ifdef _WIN32
    #include <io.h>
#else
    #include <unistd.h>
#endif

namespace xllama {

// Flush the staged bytes to the device before the rename publishes them, so a
// power loss cannot leave a renamed but empty or partial file behind.
inline bool flush_file_to_device(FILE* file) {
#ifdef _WIN32
    return _commit(_fileno(file)) == 0; // FlushFileBuffers
#else
    return ::fsync(fileno(file)) == 0;
#endif
}

// Serialize same-process writers so they can reuse a sibling staging file
// left by a previous interrupted publication.
inline std::mutex& atomic_file_mutex() {
    static std::mutex mutex;
    return mutex;
}

// Stage `target`.tmp, check every write, flush and close, then rename over the
// target. MSVC's std::filesystem::rename is MoveFileExW with
// MOVEFILE_REPLACE_EXISTING, so an existing target is replaced on Windows too.
// Any failure leaves the previous target untouched and returns false.
template <typename Writer>
bool replace_file_checked(const std::filesystem::path& target, Writer write,
                          std::optional<std::uintmax_t> expected_size = {}) {
    std::lock_guard<std::mutex> lock(atomic_file_mutex());
    auto staged = target;
    staged += ".tmp";
#ifdef _WIN32
    FILE* file = _wfopen(staged.c_str(), L"wb");
#else
    FILE* file = std::fopen(staged.c_str(), "wb");
#endif
    if (!file)
        return false;
    std::error_code ec;
    bool ok = false;
    try {
        ok = write(file) && !std::ferror(file) && std::fflush(file) == 0 &&
             flush_file_to_device(file);
    } catch (...) {
        std::fclose(file);
        std::filesystem::remove(staged, ec);
        throw;
    }
    if (std::fclose(file) == 0 && ok &&
        (!expected_size || (std::filesystem::file_size(staged, ec) == *expected_size && !ec))) {
        std::filesystem::rename(staged, target, ec);
        if (!ec)
            return true;
    }
    std::filesystem::remove(staged, ec);
    return false;
}

inline bool replace_file_bytes(const std::filesystem::path& target, std::string_view bytes) {
    return replace_file_checked(target, [&](FILE* file) {
        return std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
    });
}

} // namespace xllama
