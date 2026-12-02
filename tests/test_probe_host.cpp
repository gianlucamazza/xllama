// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// #1022: the six headless probe rows carry the operator's hardware declaration,
// as the D3D12 probes do, not a literal SKU nobody detected.

#include <doctest/doctest.h>

#include "xllama/benchmark_identity.h"
#include "xllama/diskbw.h"
#include "xllama/gpubw.h"
#include "xllama/gpugemv.h"
#include "xllama/gpustep.h"
#include "xllama/membw.h"
#include "xllama/ramceil.h"

#include <sstream>
#include <string>
#include <vector>

using namespace xllama;

namespace {

std::vector<std::string> split_csv(std::string line) {
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
        line.pop_back();
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ','))
        out.push_back(cell);
    return out;
}

// The `host` cell of `row`, located by name in `header`.
std::string host_cell(const std::string& header, const std::string& row) {
    const auto names = split_csv(header);
    const auto cells = split_csv(row);
    REQUIRE(names.size() == cells.size());
    for (std::size_t i = 0; i < names.size(); ++i)
        if (names[i] == "host")
            return cells[i];
    FAIL("header has no host column");
    return {};
}

std::vector<std::string> lines_of(const std::string& body) {
    std::vector<std::string> out;
    std::stringstream ss(body);
    std::string line;
    while (std::getline(ss, line))
        out.push_back(line);
    return out;
}

const char* const kDeclarations[] = {"xbox-series-s", "xbox-series-x", "", "series-x"};

} // namespace

TEST_CASE("probe host: membw body puts the declaration on both rows, -t1 on the single thread") {
    MembwResult single, full;
    single.threads = 1;
    full.threads = 6;
    for (const char* hw : kDeclarations) {
        CAPTURE(hw);
        const std::string host = declared_benchmark_host(hw);
        const auto lines = lines_of(format_membw_body(single, full, host));
        REQUIRE(lines.size() == 3);
        CHECK(lines[0] + "\n" == membw_csv_header());
        CHECK(host_cell(lines[0], lines[1]) == host + "-t1");
        CHECK(host_cell(lines[0], lines[2]) == host);
    }
    CHECK(host_cell(membw_csv_header(),
                    lines_of(format_membw_body(single, full, declared_benchmark_host("")))[1]) ==
          "xbox-unknown-t1");
}

TEST_CASE("probe host: diskbw, gpubw, gpugemv, gpustep and ramceil rows carry the declared host") {
    for (const char* hw : kDeclarations) {
        CAPTURE(hw);
        const std::string host = declared_benchmark_host(hw);
        CHECK(host_cell(diskbw_csv_header(), format_diskbw_row(DiskbwResult{}, host.c_str())) ==
              host);
        CHECK(host_cell(gpubw_csv_header(), format_gpubw_row(GpubwResult{}, host.c_str())) == host);
        CHECK(host_cell(gpugemv_csv_header(), format_gpugemv_row(GpugemvResult{}, host.c_str())) ==
              host);
        GpustepRow step;
        step.kind = "caps";
        step.variant = "-";
        step.process = "headless";
        step.unit = "-";
        CHECK(host_cell(gpustep_csv_header(), format_gpustep_row(step, host.c_str())) == host);
        CHECK(host_cell(ramceil_csv_header(), format_ramceil_row(RamCeilStep{}, host.c_str())) ==
              host);
    }
    CHECK(declared_benchmark_host("xbox-series-x") == "xbox-series-x-declared");
    CHECK(declared_benchmark_host("") == "xbox-unknown");
}

// The host verdicts (--gpubw-verdict, --gpugemv-verdict, --gpustep-verdict)
// read rows of either form: the recorded literal and the declared host.
TEST_CASE("probe host: the verdict parsers read recorded and declared rows alike") {
    for (const char* host : {"xbox-series-s", "xbox-series-s-declared", "xbox-unknown"}) {
        CAPTURE(host);
        GpubwResult bw;
        bw.iterations = 3;
        GpubwResult bw_parsed;
        CHECK(parse_gpubw_row(format_gpubw_row(bw, host), &bw_parsed));
        GpugemvResult gemv;
        gemv.n = 4096;
        gemv.k = 4096;
        gemv.iterations = 3;
        gemv.run_index = 1;
        GpugemvResult gemv_parsed;
        CHECK(parse_gpugemv_row(format_gpugemv_row(gemv, host), &gemv_parsed));
        GpustepRow step;
        step.kind = "caps";
        step.variant = "-";
        step.process = "headless";
        step.unit = "-";
        GpustepRow step_parsed;
        CHECK(parse_gpustep_row(format_gpustep_row(step, host), &step_parsed));
    }
}
