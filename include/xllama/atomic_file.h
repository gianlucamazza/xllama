// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#pragma once

// Durable file publication shared by chat history, personalization, KV
// snapshots, model rollback and PNG output.
//
// A replace stages `<target>.tmp` in the target's own directory, so the
// rename never crosses a volume, flushes the staged bytes to the device and
// renames the staged file over the target:
//
// - Windows: MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH).
//   The MoveFileExW documentation says WRITE_THROUGH "does not return until
//   the file is actually moved on the disk", and lists the API for UWP apps
//   (WINAPI_PARTITION_APP in the SDK header). MOVEFILE_COPY_ALLOWED is left
//   out on purpose: std::filesystem::rename in the MSVC STL passes it, and it
//   can turn a move into copy + delete. ReplaceFileW does not support
//   REPLACEFILE_WRITE_THROUGH and MoveFileFromAppW cannot replace an existing
//   file, so neither is used.
// - POSIX: rename(2), then fsync(2) on the parent directory. fsync on the file
//   does not make its directory entry durable; the directory needs its own.
//
// Residual risk: write-through is the documented OS contract; it is not
// verified against power loss on the console. Windows has no write-through
// delete, so remove_file_durable flushes only on POSIX. On POSIX a failed
// directory fsync is reported as a failure although the rename has already
// happened: the target then holds the new bytes, visible but not confirmed
// durable (ReplaceStatus::target_updated).

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string_view>
#include <system_error>
#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <io.h>
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <unistd.h>
#endif

namespace xllama {

// The step of a replace that failed. `none` is success.
enum class ReplaceStage { none, open, write, flush, close, size, rename, sync_dir };

struct ReplaceStatus {
    ReplaceStage stage = ReplaceStage::none;
    // errno (generic category) from the C runtime and POSIX calls,
    // GetLastError (system category) from the Win32 rename.
    std::error_code error;
    // True once the rename has published the new bytes. Only a sync_dir failure
    // returns false with this set: the target is new but not confirmed durable.
    bool target_updated = false;
};

namespace detail {

inline std::error_code errno_error(int fallback = EIO) {
    return {errno ? errno : fallback, std::generic_category()};
}

// Put the error back where the caller would read it (errno or GetLastError)
// after cleanup calls that may have clobbered it.
inline void restore_os_error(const std::error_code& ec) {
#ifdef _WIN32
    if (ec.category() == std::system_category()) {
        ::SetLastError(static_cast<DWORD>(ec.value()));
        return;
    }
#endif
    errno = ec.value();
}

#ifndef _WIN32
inline int fsync_directory_posix(const char* dir) {
    const int fd = ::open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
        return -1;
    const int rc = ::fsync(fd);
    const int saved = errno;
    ::close(fd);
    errno = saved;
    return rc;
}

// Test seam for the directory flush: returns 0, or -1 with errno set.
using DirectorySync = int (*)(const char*);
inline DirectorySync& directory_sync_hook() {
    static DirectorySync hook = &fsync_directory_posix;
    return hook;
}
#endif

} // namespace detail

// The directory whose entry a rename of `path` changes.
inline std::filesystem::path parent_directory(const std::filesystem::path& path) {
    auto parent = path.parent_path();
    return parent.empty() ? std::filesystem::path(".") : parent;
}

// The sibling staging file of `target`: same directory, hence same volume.
inline std::filesystem::path staging_path(const std::filesystem::path& target) {
    auto staged = target;
    staged += ".tmp";
    return staged;
}

// Flush the staged bytes to the device before the rename publishes them, so a
// power loss cannot leave a renamed but empty or partial file behind.
inline bool flush_file_to_device(FILE* file) {
#ifdef _WIN32
    return _commit(_fileno(file)) == 0; // FlushFileBuffers
#else
    return ::fsync(fileno(file)) == 0;
#endif
}

// Make the entries of `dir` durable. On Windows the write-through move has
// already flushed the entry and there is no directory flush for an app, so
// this succeeds without doing anything.
inline bool sync_directory(const std::filesystem::path& dir, std::error_code& ec) {
    ec.clear();
#ifdef _WIN32
    (void)dir;
    return true;
#else
    errno = 0;
    if (detail::directory_sync_hook()(dir.c_str()) == 0)
        return true;
    ec = detail::errno_error();
    return false;
#endif
}

// Reopen an already written file (for example a std::filesystem::copy_file
// result) and flush its bytes to the device.
inline bool sync_file(const std::filesystem::path& path, std::error_code& ec) {
    ec.clear();
#ifdef _WIN32
    FILE* file = _wfopen(path.c_str(), L"r+b");
#else
    FILE* file = std::fopen(path.c_str(), "r+b");
#endif
    if (!file) {
        ec = detail::errno_error();
        return false;
    }
    if (!flush_file_to_device(file))
        ec = detail::errno_error();
    std::fclose(file);
    if (ec)
        detail::restore_os_error(ec);
    return !ec;
}

// Rename `from` to `to` (a file, or a directory to a name that does not exist)
// and return only once the move is on the device. An existing file at `to` is
// replaced atomically. `moved`, when given, reports whether the rename itself
// happened, because the POSIX directory flush can fail after it.
inline bool durable_rename(const std::filesystem::path& from, const std::filesystem::path& to,
                           std::error_code& ec, bool* moved = nullptr) {
    ec.clear();
    if (moved)
        *moved = false;
#ifdef _WIN32
    if (!::MoveFileExW(from.c_str(), to.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        ec = {static_cast<int>(::GetLastError()), std::system_category()};
        return false;
    }
    if (moved)
        *moved = true;
    return true;
#else
    errno = 0;
    if (std::rename(from.c_str(), to.c_str()) != 0) {
        ec = detail::errno_error();
        return false;
    }
    if (moved)
        *moved = true;
    const auto to_dir = parent_directory(to);
    const auto from_dir = parent_directory(from);
    if (!sync_directory(to_dir, ec) || (from_dir != to_dir && !sync_directory(from_dir, ec))) {
        detail::restore_os_error(ec);
        return false;
    }
    return true;
#endif
}

// Remove a file and, on POSIX, flush its directory entry. Windows has no
// write-through delete: a caller must not depend on the removal surviving a
// power loss there. A missing file is success.
inline bool remove_file_durable(const std::filesystem::path& path, std::error_code& ec) {
    ec.clear();
    if (!std::filesystem::remove(path, ec))
        return !ec; // nothing to remove, or the error
    return sync_directory(parent_directory(path), ec);
}

// Serialize same-process writers so they can reuse a sibling staging file
// left by a previous interrupted publication.
inline std::mutex& atomic_file_mutex() {
    static std::mutex mutex;
    return mutex;
}

// Stage staging_path(target), check every write, flush to the device and
// close, then durable_rename over the target. A failure before the rename
// leaves the previous target untouched and removes the staged file. Every
// failure returns false with errno / GetLastError preserved and `status`
// naming the failed step.
template <typename Writer>
bool replace_file_checked(const std::filesystem::path& target, Writer write,
                          std::optional<std::uintmax_t> expected_size = {},
                          ReplaceStatus* status = nullptr) {
    ReplaceStatus local;
    ReplaceStatus& st = status ? *status : local;
    st = {};
    std::lock_guard<std::mutex> lock(atomic_file_mutex());
    const auto staged = staging_path(target);
    auto fail = [&](ReplaceStage stage, const std::error_code& error) {
        st.stage = stage;
        st.error = error;
        std::error_code ignored;
        std::filesystem::remove(staged, ignored);
        detail::restore_os_error(error);
        return false;
    };
    errno = 0;
#ifdef _WIN32
    FILE* file = _wfopen(staged.c_str(), L"wb");
#else
    FILE* file = std::fopen(staged.c_str(), "wb");
#endif
    if (!file) {
        st.stage = ReplaceStage::open;
        st.error = detail::errno_error();
        detail::restore_os_error(st.error);
        return false;
    }
    ReplaceStage failed = ReplaceStage::none;
    std::error_code error;
    try {
        errno = 0;
        if (!write(file) || std::ferror(file))
            failed = ReplaceStage::write;
        else if (std::fflush(file) != 0 || !flush_file_to_device(file))
            failed = ReplaceStage::flush;
        if (failed != ReplaceStage::none)
            error = detail::errno_error();
    } catch (...) {
        std::fclose(file);
        std::error_code ignored;
        std::filesystem::remove(staged, ignored);
        throw;
    }
    errno = 0;
    if (std::fclose(file) != 0 && failed == ReplaceStage::none) {
        failed = ReplaceStage::close;
        error = detail::errno_error();
    }
    if (failed != ReplaceStage::none)
        return fail(failed, error);
    if (expected_size) {
        std::error_code size_ec;
        const auto size = std::filesystem::file_size(staged, size_ec);
        if (size_ec || size != *expected_size)
            return fail(ReplaceStage::size,
                        size_ec ? size_ec : std::make_error_code(std::errc::io_error));
    }
    bool moved = false;
    if (!durable_rename(staged, target, error, &moved)) {
        if (!moved)
            return fail(ReplaceStage::rename, error);
        // Published but not confirmed durable; the staged name no longer exists.
        st.stage = ReplaceStage::sync_dir;
        st.error = error;
        st.target_updated = true;
        detail::restore_os_error(error);
        return false;
    }
    st.target_updated = true;
    return true;
}

inline bool replace_file_bytes(const std::filesystem::path& target, std::string_view bytes,
                               ReplaceStatus* status = nullptr) {
    return replace_file_checked(
        target,
        [&](FILE* file) {
            return std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
        },
        {}, status);
}

} // namespace xllama
