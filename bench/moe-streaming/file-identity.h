// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Size and SHA-256 of a file, read in chunks. The parity tools record them for
// the model file they loaded and the prompt files they read, so the campaign
// script can refuse a capture made from other files (#1287).
#pragma once

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe_parity {

struct FileIdentity {
    std::uintmax_t bytes = 0;
    std::string sha256;
};

inline FileIdentity file_identity(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open for hashing: " + path.string());
    sha256_t state;
    sha256_init(&state);
    std::vector<unsigned char> buffer(1 << 20);
    FileIdentity identity;
    while (file) {
        file.read(reinterpret_cast<char*>(buffer.data()),
                  static_cast<std::streamsize>(buffer.size()));
        const auto got = static_cast<std::size_t>(file.gcount());
        sha256_update(&state, buffer.data(), got);
        identity.bytes += got;
    }
    if (file.bad())
        throw std::runtime_error("read failed while hashing: " + path.string());
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&state, digest);
    static const char hex[] = "0123456789abcdef";
    for (const unsigned char byte : digest) {
        identity.sha256 += hex[byte >> 4];
        identity.sha256 += hex[byte & 0xf];
    }
    return identity;
}

} // namespace moe_parity
