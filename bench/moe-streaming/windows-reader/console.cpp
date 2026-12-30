// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#if !defined(XLLAMA_READER_PROBE) || defined(XLLAMA_STORE_SKU)
    #error "Developer Mode Reader test only"
#endif

#include "uwp/windows_held_reader.h"
#include "xllama/local_knob.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"

#include <filesystem>
#include <sstream>

namespace {
using namespace xllama::uwp;

struct Input {
    const char* profile;
    const char* path;
    ExpectedFile expected;
};
const Input inputs[] = {
#include "reader-pins.inc"
};

void require(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}

std::string probe(const Input& input) {
    const auto path = std::filesystem::u8path(xllama::resolve_local_path(input.path)).wstring();
    const auto deadline = Clock::now() + std::chrono::minutes(5);
    std::atomic_bool stop{false};
    auto admit = [&] {
        return open_windows_input_candidate(
            path, input.expected,
            [&](FILE* f, uint64_t size) { return digest_file(f, size, stop, deadline); }, deadline,
            1);
    };
    auto source = admit();
    const auto hash_ns = source.admission.hash_ns;
    const auto identity = source.admission.identity;
    require(!identity.empty(), "empty identity");
    auto reader = source.make_reader(4096);
    auto control = source.control;
    source.validate_binding(source.file, 1);
    unsigned char data[4096]{};
    unsigned char reference[4096]{};
    auto compare = [&](uint64_t offset) {
        require(_fseeki64(source.file, static_cast<int64_t>(offset), SEEK_SET) == 0 &&
                    fread(reference, 1, sizeof(reference), source.file) == sizeof(reference),
                "reference");
        require(reader->read(offset, data, sizeof(data)) == sizeof(data) &&
                    std::memcmp(data, reference, sizeof(data)) == 0,
                "offset mismatch");
    };
    compare(0);
    require(std::memcmp(data, "GGUF", 4) == 0, "GGUF magic");
    compare(input.expected.bytes / 2);
    control->request_stop(1);
    source.validate_terminal(source.file, 1);
    bool stopped = false;
    data[0] = 0xa5;
    try {
        reader->read(0, data, 1);
    } catch (const StoppedRead&) {
        stopped = true;
    }
    require(stopped && data[0] == 0xa5 && control->drain_to_terminal(), "stop/drain");
    require(!control->renew(1, deadline) && control->renew(2, deadline), "renew");
    source.validate_binding(source.file, 2);
    compare(input.expected.bytes - sizeof(data));
    require(control->drain_to_terminal(), "final drain");
    const auto stats = reader->ledger_after_drain();
    require(stats.submissions == 3 && stats.terminal_operations == 3 && stats.commits == 3 &&
                stats.committed_bytes == 3 * sizeof(data) && !stats.first_native_error,
            "ledger");
    reader.reset();
    source = {};
    control.reset();
    const auto reopened = admit();
    require(reopened.admission.identity == identity, "reopen identity");
    std::ostringstream result;
    result << "PASS profile=" << input.profile << " bytes=" << input.expected.bytes
           << " hash_ns=" << hash_ns << " rehash_ns=" << reopened.admission.hash_ns
           << " reads=" << stats.commits << " committed=" << stats.committed_bytes
           << " quota_mb=" << xllama::app_memory_limit_mb() << " ws_mb=" << xllama::working_set_mb()
           << "\n";
    return result.str();
}
} // namespace

void run_held_reader_probe(const std::string& profile) noexcept {
    try {
        std::string line = "FAIL invalid profile\n";
        for (const auto& input : inputs)
            if (profile == input.profile)
                line = probe(input);
        xllama::log_output("[moe-reader] " + line);
        if (!xllama::write_local_receipt("moe-reader.txt", line, "done\n"))
            xllama::log_output("[moe-reader] receipt failed\n");
    } catch (const std::exception& e) {
        xllama::log_output("[moe-reader] FAIL ");
        xllama::log_output(e.what());
        xllama::log_output("\n");
        xllama::write_local_receipt("moe-reader.txt", "FAIL reader\n", "done\n");
    } catch (...) {
        xllama::log_output("[moe-reader] FAIL unknown\n");
    }
}
