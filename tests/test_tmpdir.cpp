// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "test_tmpdir.h"

#include <doctest/doctest.h>
#include <fstream>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

TEST_CASE("TestTmpDir: every instance owns a new directory, removed with it") {
    fs::path first;
    fs::path second;
    {
        const TestTmpDir a;
        const TestTmpDir b;
        first = a.path;
        second = b.path;
        CHECK(first != second);
        CHECK(fs::is_directory(first));
        CHECK(fs::is_directory(second));
        CHECK(fs::is_empty(first));
        CHECK(first.parent_path() == fs::temp_directory_path());
        fs::create_directory(first / "nested");
        std::ofstream(first / "nested" / "file") << "bytes";
    }
    CHECK_FALSE(fs::exists(first));
    CHECK_FALSE(fs::exists(second));
}

TEST_CASE("TestTmpDir: the name carries the test file, case line and name, tag and pid") {
    const unsigned line = __LINE__ - 1;
    const TestTmpDir plain;
    const TestTmpDir tagged("kv state/1");
    const std::string name = plain.path.filename().string();
    const std::string stem =
        "xllama-test_tmpdir-L" + std::to_string(line) + "-TestTmpDir__the_name_carries_the-";
    const std::string pid = std::to_string(getpid()) + "-";
    CHECK(name.rfind(stem + pid, 0) == 0);
    // A tag is reduced to characters that are safe in one path component.
    CHECK(tagged.path.filename().string().rfind(stem + "kv_state_1-" + pid, 0) == 0);
}

TEST_CASE("TestTmpDir: a failed REQUIRE still removes the directory") {
    fs::path path;
    try {
        const TestTmpDir dir;
        path = dir.path;
        throw 1; // what a failed REQUIRE does: unwind out of the case
    } catch (int) {
    }
    CHECK_FALSE(path.empty());
    CHECK_FALSE(fs::exists(path));
}

TEST_CASE("TestTmpCwd: the working directory is private for the scope") {
    const fs::path before = fs::current_path();
    fs::path inside;
    {
        const TestTmpCwd cwd;
        inside = fs::current_path();
        CHECK(fs::equivalent(inside, cwd.dir.path));
        CHECK(inside != before);
        std::ofstream("relative.txt") << "x";
        CHECK(fs::exists(cwd.dir.path / "relative.txt"));
    }
    CHECK(fs::current_path() == before);
    CHECK_FALSE(fs::exists(inside));
}
