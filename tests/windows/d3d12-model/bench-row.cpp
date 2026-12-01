// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// #833 guard: the four D3D12 columns of the bench CSV, end to end. Runs the
// real run_inference on the WARP fixture with GPU layers, writes the row with
// the real write_bench_csv, reads it back and requires the four cells to be
// positive and equal to the InferenceResult totals. The Linux arm runs the
// same request on the CPU (no D3D12 device) and requires the cells empty.
#include "xllama/inference.h"
#ifdef _WIN32
    #include "ggml_d3d12_internal.h"
    #include "warp_device.h"
#endif

#include "llama.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const char* const kColumns[] = {"d3d12_prefill_dispatches", "d3d12_prefill_submissions",
                                "d3d12_decode_dispatches", "d3d12_decode_submissions"};

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> cells;
    std::stringstream in(line);
    std::string cell;
    while (std::getline(in, cell, ','))
        cells.push_back(cell);
    if (!line.empty() && line.back() == ',')
        cells.emplace_back();
    return cells;
}

// The four cells, in kColumns order, from the one-row CSV write_bench_csv wrote.
std::vector<std::string> read_d3d12_cells(const fs::path& csv) {
    std::ifstream in(csv);
    std::string header, row, extra;
    if (!std::getline(in, header) || !std::getline(in, row))
        throw std::runtime_error("bench CSV has no data row: " + csv.string());
    if (std::getline(in, extra) && !extra.empty())
        throw std::runtime_error("bench CSV has more than one data row");
    const auto names = split_csv(header);
    const auto cells = split_csv(row);
    if (names.size() != cells.size())
        throw std::runtime_error("bench CSV row has " + std::to_string(cells.size()) +
                                 " cells for " + std::to_string(names.size()) + " columns");
    std::vector<std::string> out;
    for (const char* column : kColumns) {
        size_t i = 0;
        while (i < names.size() && names[i] != column)
            ++i;
        if (i == names.size())
            throw std::runtime_error(std::string("bench CSV has no column ") + column);
        out.push_back(cells[i]);
    }
    return out;
}

void expect_cell(const char* column, const std::string& cell,
                 const std::optional<std::uint64_t>& total) {
    std::cout << column << '=' << cell << '\n';
    if (!total) {
        if (!cell.empty())
            throw std::runtime_error(std::string(column) + " is '" + cell +
                                     "' on a run without D3D12; expected empty");
        return;
    }
    if (*total == 0)
        throw std::runtime_error(std::string(column) + ": the InferenceResult total is 0");
    if (cell != std::to_string(*total))
        throw std::runtime_error(std::string(column) + " is '" + cell +
                                 "', the InferenceResult total is " + std::to_string(*total));
}

void run(const fs::path& model, const fs::path& output) {
#ifdef _WIN32
    std::string error;
    const auto device = xllama_test::create_warp_device(&error);
    if (!device || !xllama::ggml_d3d12_set_device({device, nullptr}))
        throw std::runtime_error("WARP device: " + error);
    const bool d3d12 = true;
#else
    const bool d3d12 = false;
#endif
    xllama::InferenceParams params;
    params.model_path = model.string();
    params.prompt = "abcdefghijklmnop";
    params.n_predict = 4;
    params.n_ctx = 128;
    params.n_threads = 1;
    params.n_gpu_layers = 2;
    params.greedy = true;
    params.ignore_eog = true;

    // write_bench_csv writes bench-result.csv to resolve_local_path, which off
    // UWP is the working directory.
    fs::create_directories(output);
    fs::current_path(output);
    const fs::path csv = output / "bench-result.csv";
    fs::remove(csv);

    const xllama::InferenceResult res = xllama::run_inference(params);
    if (!res.success)
        throw std::runtime_error("run_inference failed: " + res.error_msg);
    if (res.n_eval <= 0)
        throw std::runtime_error("run_inference generated no token");
    std::cout << "gpu_layers=" << res.gpu_layers << '\n';
    if (d3d12 ? res.gpu_layers <= 0 : res.gpu_layers != 0)
        throw std::runtime_error("unexpected gpu_layers " + std::to_string(res.gpu_layers));
    if (d3d12 != res.d3d12_prefill.has_value() || d3d12 != res.d3d12_decode.has_value())
        throw std::runtime_error(d3d12 ? "a D3D12 phase total is missing from the result"
                                       : "a D3D12 phase total is set on a CPU run");

    xllama::write_bench_csv(params, res, d3d12 ? "warp-bench-row" : "cpu-bench-row");
    const auto cells = read_d3d12_cells(csv);
    const auto total = [](const std::optional<xllama::D3d12PhaseTotals>& t,
                          bool dispatches) -> std::optional<std::uint64_t> {
        if (!t)
            return std::nullopt;
        return dispatches ? t->dispatches : t->submissions;
    };
    expect_cell(kColumns[0], cells[0], total(res.d3d12_prefill, true));
    expect_cell(kColumns[1], cells[1], total(res.d3d12_prefill, false));
    expect_cell(kColumns[2], cells[2], total(res.d3d12_decode, true));
    expect_cell(kColumns[3], cells[3], total(res.d3d12_decode, false));
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: bench-row <fixture.gguf> <output-dir>\n";
        return 2;
    }
    try {
        llama_backend_init();
        run(fs::absolute(argv[1]), fs::absolute(argv[2]));
        llama_backend_free();
        std::cout << "bench-row: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "bench-row: FAIL: " << e.what() << '\n';
        return 1;
    }
}
