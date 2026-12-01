// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "test_tmpdir.h"
#include "xllama/local_knob.h"
#include <doctest/doctest.h>

#include "xllama/diskbw.h"

#include <string>

using namespace xllama;

namespace {

// Small scratch file so the tests exercise shape, not the device (GB/s is
// hardware-dependent and measured on target, not unit-tested).
struct ScratchFile {
    TestTmpDir tmp;
    std::string path = (tmp.path / "scratch.bin").string();
    ScratchFile(std::size_t bytes) {
        std::string err;
        ok = ensure_diskbw_file(path, bytes, &err);
    }
    bool ok = false;
};

} // namespace

TEST_CASE("diskbw: page-cache drop tracks posix_fadvise, not Darwin or Win32") {
    // Linux CI takes the fadvise path. The Darwin/Win32 no-op is compiled in
    // diskbw.cpp (drop_cache_hint_noop) and selected by the same feature check.
#if defined(__APPLE__) || defined(_WIN32)
    CHECK_FALSE(diskbw_page_cache_drop_available());
#else
    CHECK(diskbw_page_cache_drop_available());
#endif
}

TEST_CASE("diskbw: sequential read over a small file yields positive bandwidth") {
    ScratchFile f(4u << 20);
    REQUIRE(f.ok);
    DiskbwResult r = measure_diskbw(f.path, 4u << 20, 1u << 20, /*random=*/false,
                                    /*threads=*/1, /*iterations=*/2, /*try_unbuffered=*/false);
    CHECK(r.error_msg.empty());
    CHECK(r.threads == 1);
    CHECK(!r.random);
    CHECK(!r.unbuffered);
    CHECK(r.file_bytes == 4u << 20);
    CHECK(r.read_gbs_first > 0.0);
    CHECK(r.read_gbs_best >= r.read_gbs_first);
    // Sanity ceiling: catches a bogus zero-time division.
    CHECK(r.read_gbs_best < 100000.0);
}

TEST_CASE("diskbw: random pattern and multiple threads cover the whole file") {
    ScratchFile f(8u << 20);
    REQUIRE(f.ok);
    DiskbwResult r = measure_diskbw(f.path, 8u << 20, 1u << 20, /*random=*/true,
                                    /*threads=*/2, /*iterations=*/1, /*try_unbuffered=*/false);
    CHECK(r.error_msg.empty());
    CHECK(r.random);
    CHECK(r.file_bytes == 8u << 20);
    CHECK(r.read_gbs_best > 0.0);
}

TEST_CASE("diskbw: block size is rounded up to 1 MiB") {
    ScratchFile f(4u << 20);
    REQUIRE(f.ok);
    DiskbwResult r = measure_diskbw(f.path, 4u << 20, (1u << 20) + 3, false, 1, 1, false);
    CHECK(r.error_msg.empty());
    CHECK(r.block_bytes == 2u << 20);
}

TEST_CASE("diskbw: missing file reports an error, not a crash") {
    DiskbwResult r = measure_diskbw("no-such-file.bin", 4u << 20, 1u << 20, false, 1, 1, false);
    CHECK(!r.error_msg.empty());
    CHECK(r.read_gbs_best == 0.0);
}

TEST_CASE("diskbw: ensure_diskbw_file reuses an existing file of the right size") {
    ScratchFile f(2u << 20);
    REQUIRE(f.ok);
    std::string err;
    CHECK(ensure_diskbw_file(f.path, 2u << 20, &err)); // second call: reuse, no rewrite
    CHECK(err.empty());
}

TEST_CASE("diskbw: CSV row matches the header column count") {
    ScratchFile f(2u << 20);
    REQUIRE(f.ok);
    DiskbwResult r = measure_diskbw(f.path, 2u << 20, 1u << 20, false, 1, 1, false);
    std::string header = diskbw_csv_header();
    std::string row = format_diskbw_row(r, "unittest");
    auto commas = [](const std::string& s) {
        int n = 0;
        for (char c : s)
            if (c == ',')
                ++n;
        return n;
    };
    CHECK(commas(header) == commas(row));
    CHECK(row.find("unittest") != std::string::npos);
    CHECK(row.back() == '\n');
}

// #1044: the receipt's bytes, against a row recorded on Series S before the
// writers moved into the bridge (#1038), bench/results/diskbw.csv line 2.
TEST_CASE("diskbw: receipt bytes match the recorded console row") {
    DiskbwResult r;
    r.file_bytes = std::size_t(4096) << 20;
    r.block_bytes = std::size_t(8192) << 10;
    r.threads = 1;
    r.random = false;
    r.unbuffered = true;
    r.read_gbs_first = 2.0;
    r.read_gbs_best = 2.03;
    const std::string body =
        std::string(diskbw_csv_header()) + format_diskbw_row(r, "xbox-series-s", 1787079167);
    CHECK(body == "file_mb,block_kb,pattern,threads,unbuffered,read_gbs_first,read_gbs_best,host,"
                  "date\n4096,8192,seq,1,1,2.00,2.03,xbox-series-s,2026-08-18T18:52:47Z\n");
    // On the device the writer turns every line end into CRLF.
    CHECK(xllama::crlf_line_ends(body) ==
          "file_mb,block_kb,pattern,threads,unbuffered,read_gbs_first,read_gbs_best,host,"
          "date\r\n4096,8192,seq,1,1,2.00,2.03,xbox-series-s,2026-08-18T18:52:47Z\r\n");
}
