// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The one way a host test gets a place to write (#814). Several worktrees run
// ctest on one machine, so a fixed name under the system temporary directory,
// or in the working directory, is shared between runs and they interfere.
#pragma once

#include <doctest/doctest.h>

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>

/// A new, empty directory under the system temporary directory, removed with
/// its contents on scope exit (a failed REQUIRE unwinds through it too).
///
/// The name is `xllama-<test file>-L<case line>-<case name>[-<tag>]-<pid>-<random>`:
/// the pid and the random part keep two processes and two instances apart, and
/// the rest traces a leftover directory to the case that made it.
struct TestTmpDir {
    std::filesystem::path path;

    explicit TestTmpDir(const std::string& tag = {}) {
        std::string stem = "xllama-";
        if (const auto* test = doctest::getContextOptions()->currentTest) {
            stem += std::filesystem::path(test->m_file.c_str()).stem().string() + "-L" +
                    std::to_string(test->m_line) + "-" + component(test->m_name).substr(0, 32);
        } else {
            stem += "no-case";
        }
        if (!tag.empty())
            stem += "-" + component(tag);
        stem += "-" + std::to_string(getpid()) + "-";
        std::random_device random;
        for (int attempt = 0; attempt < 8; ++attempt) {
            char suffix[17];
            std::snprintf(suffix, sizeof suffix, "%08x%08x", random(), random());
            path = std::filesystem::temp_directory_path() / (stem + suffix);
            // False when the name is taken: creation is the uniqueness check.
            if (std::filesystem::create_directory(path))
                return;
        }
        throw std::runtime_error("TestTmpDir: no free name for " + stem);
    }
    ~TestTmpDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TestTmpDir(const TestTmpDir&) = delete;
    TestTmpDir& operator=(const TestTmpDir&) = delete;

  private:
    static std::string component(std::string text) {
        for (char& c : text)
            if (!std::isalnum(static_cast<unsigned char>(c)))
                c = '_';
        return text;
    }
};

/// Makes a TestTmpDir the working directory for the scope. For product code
/// that writes a LocalState name (`resolve_local_path`), which is relative to
/// the working directory on Linux.
struct TestTmpCwd {
    TestTmpDir dir;
    std::filesystem::path previous = std::filesystem::current_path();

    TestTmpCwd() {
        std::filesystem::current_path(dir.path);
    }
    ~TestTmpCwd() {
        std::error_code ec;
        std::filesystem::current_path(previous, ec);
    }
};
