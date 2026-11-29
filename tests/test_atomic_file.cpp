// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/atomic_file.h"

#include <doctest/doctest.h>

#include <cerrno>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path = fs::temp_directory_path() /
                    ("xllama-atomic-test-" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

void spit(const fs::path& path, const std::string& bytes) {
    std::ofstream(path, std::ios::binary) << bytes;
}

#ifndef _WIN32
// Records every directory the replace flushes; optionally fails with EIO.
std::vector<std::string> g_synced;
bool g_fail_sync = false;
int recording_sync(const char* dir) {
    g_synced.emplace_back(dir);
    if (g_fail_sync) {
        errno = EIO;
        return -1;
    }
    return 0;
}

struct SyncHook {
    xllama::detail::DirectorySync saved = xllama::detail::directory_sync_hook();
    explicit SyncHook(bool fail) {
        g_synced.clear();
        g_fail_sync = fail;
        xllama::detail::directory_sync_hook() = &recording_sync;
    }
    ~SyncHook() {
        xllama::detail::directory_sync_hook() = saved;
    }
};
#endif

} // namespace

TEST_CASE("atomic_file: staging file is a sibling of the target") {
    const fs::path target = fs::path("dir") / "chat.json";
    CHECK(xllama::staging_path(target) == fs::path("dir") / "chat.json.tmp");
    CHECK(xllama::staging_path(target).parent_path() == target.parent_path());
    CHECK(xllama::parent_directory(target) == fs::path("dir"));
    CHECK(xllama::parent_directory("chat.json") == fs::path("."));
}

TEST_CASE("atomic_file: replace publishes the new bytes and removes the staging file") {
    TempDir temp;
    const auto target = temp.path / "data.json";
    spit(target, "old");
    xllama::ReplaceStatus status;
    REQUIRE(xllama::replace_file_bytes(target, "new contents", &status));
    CHECK(slurp(target) == "new contents");
    CHECK_FALSE(fs::exists(xllama::staging_path(target)));
    CHECK(status.stage == xllama::ReplaceStage::none);
    CHECK(status.target_updated);
    CHECK_FALSE(status.error);
}

TEST_CASE("atomic_file: a failed writer leaves the previous target intact") {
    TempDir temp;
    const auto target = temp.path / "data.json";
    spit(target, "old");
    xllama::ReplaceStatus status;
    CHECK_FALSE(xllama::replace_file_checked(
        target,
        [](FILE* file) {
            std::fputs("{partial", file);
            return false;
        },
        {}, &status));
    CHECK(slurp(target) == "old");
    CHECK_FALSE(fs::exists(xllama::staging_path(target)));
    CHECK(status.stage == xllama::ReplaceStage::write);
    CHECK_FALSE(status.target_updated);
}

TEST_CASE("atomic_file: a size mismatch is reported before the rename") {
    TempDir temp;
    const auto target = temp.path / "image.png";
    spit(target, "old");
    xllama::ReplaceStatus status;
    CHECK_FALSE(xllama::replace_file_checked(
        target, [](FILE* file) { return std::fputs("abc", file) >= 0; }, 4, &status));
    CHECK(status.stage == xllama::ReplaceStage::size);
    CHECK(slurp(target) == "old");
    CHECK_FALSE(fs::exists(xllama::staging_path(target)));
}

TEST_CASE("atomic_file: a staging path that cannot be opened reports open and errno") {
    TempDir temp;
    const auto target = temp.path / "data.json";
    spit(target, "old");
    fs::create_directory(xllama::staging_path(target));
    xllama::ReplaceStatus status;
    errno = 0;
    CHECK_FALSE(xllama::replace_file_bytes(target, "new", &status));
    CHECK(status.stage == xllama::ReplaceStage::open);
    CHECK(status.error);
    CHECK(errno == status.error.value());
    CHECK(slurp(target) == "old");
}

TEST_CASE("atomic_file: a rename over a directory fails and keeps the directory") {
    TempDir temp;
    const auto target = temp.path / "occupied";
    fs::create_directory(target);
    spit(target / "inside", "kept");
    xllama::ReplaceStatus status;
    CHECK_FALSE(xllama::replace_file_bytes(target, "new", &status));
    CHECK(status.stage == xllama::ReplaceStage::rename);
    CHECK(status.error);
    CHECK_FALSE(status.target_updated);
    CHECK(slurp(target / "inside") == "kept");
    CHECK_FALSE(fs::exists(xllama::staging_path(target)));
}

TEST_CASE("atomic_file: durable_rename replaces a file and moves a directory") {
    TempDir temp;
    const auto from = temp.path / "a";
    const auto to = temp.path / "b";
    spit(from, "fresh");
    spit(to, "stale");
    std::error_code ec;
    bool moved = false;
    REQUIRE(xllama::durable_rename(from, to, ec, &moved));
    CHECK(moved);
    CHECK_FALSE(fs::exists(from));
    CHECK(slurp(to) == "fresh");

    fs::create_directory(temp.path / "stage");
    spit(temp.path / "stage" / "file", "x");
    REQUIRE(xllama::durable_rename(temp.path / "stage", temp.path / "pending", ec));
    CHECK(slurp(temp.path / "pending" / "file") == "x");
}

TEST_CASE("atomic_file: durable_rename of a missing source keeps the target") {
    TempDir temp;
    spit(temp.path / "b", "kept");
    std::error_code ec;
    bool moved = true;
    CHECK_FALSE(xllama::durable_rename(temp.path / "missing", temp.path / "b", ec, &moved));
    CHECK_FALSE(moved);
    CHECK(ec == std::errc::no_such_file_or_directory);
    CHECK(slurp(temp.path / "b") == "kept");
}

TEST_CASE("atomic_file: sync_file and remove_file_durable") {
    TempDir temp;
    const auto file = temp.path / "copy";
    spit(file, "bytes");
    std::error_code ec;
    CHECK(xllama::sync_file(file, ec));
    CHECK_FALSE(xllama::sync_file(temp.path / "missing", ec));
    CHECK(ec);
    CHECK(xllama::remove_file_durable(file, ec));
    CHECK_FALSE(fs::exists(file));
    CHECK(xllama::remove_file_durable(file, ec)); // already gone
}

#ifndef _WIN32
TEST_CASE("atomic_file: replace flushes the parent directory after the rename") {
    TempDir temp;
    const auto target = temp.path / "data.json";
    SyncHook hook(false);
    REQUIRE(xllama::replace_file_bytes(target, "new"));
    REQUIRE(g_synced.size() == 1);
    CHECK(fs::path(g_synced.front()) == temp.path);
}

TEST_CASE("atomic_file: a cross-directory rename flushes both directories") {
    TempDir temp;
    fs::create_directory(temp.path / "src");
    fs::create_directory(temp.path / "dst");
    spit(temp.path / "src" / "f", "x");
    SyncHook hook(false);
    std::error_code ec;
    REQUIRE(xllama::durable_rename(temp.path / "src" / "f", temp.path / "dst" / "f", ec));
    REQUIRE(g_synced.size() == 2);
    CHECK(fs::path(g_synced[0]) == temp.path / "dst");
    CHECK(fs::path(g_synced[1]) == temp.path / "src");
}

TEST_CASE("atomic_file: a failed directory flush is a failed replace with the state reported") {
    TempDir temp;
    const auto target = temp.path / "data.json";
    spit(target, "old");
    SyncHook hook(true);
    xllama::ReplaceStatus status;
    errno = 0;
    CHECK_FALSE(xllama::replace_file_bytes(target, "new", &status));
    CHECK(status.stage == xllama::ReplaceStage::sync_dir);
    CHECK(status.error == std::errc::io_error);
    CHECK(errno == EIO);
    // The rename already happened: the new bytes are visible, not confirmed durable.
    CHECK(status.target_updated);
    CHECK(slurp(target) == "new");
    CHECK_FALSE(fs::exists(xllama::staging_path(target)));
}
#endif
