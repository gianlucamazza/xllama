// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// ADR 0017, experiment E1 on WARP: the GPU q8 activation quantizer
// (shaders/ggml_d3d12_quantize_q8.hlsl) writes the same bytes as the in-tree
// host twin (src/bridge/d3d12_q8_quant.cpp), which the Linux suite holds equal
// to ggml-cpu. WARP keeps fp32 subnormals, so every case must match exactly.
// Runs both blobs through the backend's own root signature, with several
// columns, an input column stride wider than the row, and guard bytes around
// the output. Debug layer on; any error message fails the run.

#include "d3d12_compute.h"
#include "ggml_d3d12_quantize_q8_0_dxil.h"
#include "ggml_d3d12_quantize_q8_k_dxil.h"
#include "warp_device.h"
#include "xllama/d3d12_q8_quant.h"

#include <d3d12sdklayers.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace d3d12c = xllama::d3d12c;

namespace {

[[noreturn]] void fail(const std::string& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.c_str());
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr))
        fail(d3d12c::hr_message(operation, hr));
}

void check_debug_messages(ID3D12InfoQueue* debug) {
    const auto count = debug->GetNumStoredMessagesAllowedByRetrievalFilter();
    for (UINT64 i = 0; i < count; ++i) {
        SIZE_T size = 0;
        check(debug->GetMessage(i, nullptr, &size), "GetMessage size");
        std::vector<unsigned char> bytes(size);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
        check(debug->GetMessage(i, msg, &size), "GetMessage");
        if (msg->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
            fail(msg->pDescription);
    }
}

float from_bits(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

constexpr std::uint8_t kGuard = 0xcd;
constexpr std::size_t kGuardBytes = 64; // before the first and after each column

struct Case {
    std::string name;
    int k = 0;
    int ncols = 0;
    std::vector<float> rows; // ncols rows of k floats
};

// One quantize dispatch on WARP; returns the quantized columns (guards checked).
std::vector<std::uint8_t> run_gpu(ID3D12Device* device, ID3D12InfoQueue* debug,
                                  ID3D12RootSignature* root, bool q8k, const Case& c) {
    const std::size_t row_bytes = q8k ? std::size_t(c.k / 256) * xllama::kD3d12Q8KBlockBytes
                                      : std::size_t(c.k / 32) * xllama::kD3d12Q80BlockBytes;
    const std::uint32_t x_stride = static_cast<std::uint32_t>(c.k + 37); // wider than a row
    const std::size_t q_stride = row_bytes + kGuardBytes;
    const std::size_t in_bytes = std::size_t(x_stride) * c.ncols * sizeof(float);
    const std::size_t out_bytes = kGuardBytes + q_stride * c.ncols;

    std::vector<float> x(std::size_t(x_stride) * c.ncols, from_bits(0x7fc0dead));
    for (int col = 0; col < c.ncols; ++col)
        std::memcpy(x.data() + std::size_t(col) * x_stride, c.rows.data() + std::size_t(col) * c.k,
                    std::size_t(c.k) * sizeof(float));

    std::string error;
    auto buffer = [&](UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                      D3D12_RESOURCE_STATES state, const char* name) {
        auto r = d3d12c::create_buffer(device, bytes, heap, flags, state, name, &error);
        if (!r)
            fail(error);
        return r;
    };
    const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    auto upload = buffer(in_bytes + out_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                         D3D12_RESOURCE_STATE_GENERIC_READ, "upload");
    auto input = buffer(in_bytes, D3D12_HEAP_TYPE_DEFAULT, uav, D3D12_RESOURCE_STATE_COMMON, "x");
    auto output =
        buffer(out_bytes, D3D12_HEAP_TYPE_DEFAULT, uav, D3D12_RESOURCE_STATE_COMMON, "q8");
    auto unused_srv = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                             D3D12_RESOURCE_STATE_COMMON, "t0 (not read)");
    auto readback = buffer(out_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST, "readback");
    void* p = nullptr;
    D3D12_RANGE empty{0, 0};
    check(upload->Map(0, &empty, &p), "Map upload");
    std::memcpy(p, x.data(), in_bytes);
    std::memset(static_cast<std::uint8_t*>(p) + in_bytes, kGuard, out_bytes);
    upload->Unmap(0, nullptr);

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root;
    pd.CS = q8k ? D3D12_SHADER_BYTECODE{kGgmlD3d12QuantizeQ8KDxil, kGgmlD3d12QuantizeQ8KDxilSize}
                : D3D12_SHADER_BYTECODE{kGgmlD3d12QuantizeQ80Dxil, kGgmlD3d12QuantizeQ80DxilSize};
    ComPtr<ID3D12PipelineState> pso;
    const HRESULT pso_hr = device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
    check_debug_messages(debug);
    check(pso_hr, "Create quantize PSO");

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    check(device->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&allocator)), "Allocator");
    check(device->CreateCommandList(0, qd.Type, allocator.Get(), pso.Get(), IID_PPV_ARGS(&list)),
          "CreateCommandList");
    d3d12c::QueueFence fence;
    if (!fence.init(device, &error))
        fail(error);

    // COMMON buffers promote to COPY_DEST on first copy and to UAV on first
    // UAV access, as the backend's buffers do; explicit barriers keep the
    // debug layer's state tracking exact.
    auto tr = [](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER t{};
        t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        t.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        return t;
    };
    D3D12_RESOURCE_BARRIER to_copy[] = {
        tr(input.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
        tr(output.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)};
    list->ResourceBarrier(2, to_copy);
    list->CopyBufferRegion(input.Get(), 0, upload.Get(), 0, in_bytes);
    list->CopyBufferRegion(output.Get(), 0, upload.Get(), in_bytes, out_bytes);
    D3D12_RESOURCE_BARRIER to_uav[] = {
        tr(input.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        tr(output.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
    list->ResourceBarrier(2, to_uav);

    const std::uint32_t nblocks = static_cast<std::uint32_t>(q8k ? c.k / 256 : c.k / 32);
    const std::uint32_t units = q8k ? nblocks : nblocks / 2;
    const std::uint32_t params[8] = {units, x_stride, static_cast<std::uint32_t>(q_stride),
                                     nblocks};
    list->SetComputeRootSignature(root);
    list->SetComputeRoot32BitConstants(0, 8, params, 0);
    list->SetComputeRootShaderResourceView(1, unused_srv->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(2, output->GetGPUVirtualAddress() + kGuardBytes);
    list->SetComputeRootUnorderedAccessView(3, input->GetGPUVirtualAddress());
    const UINT groups_x = q8k ? units : (units + 63u) / 64u;
    list->Dispatch(groups_x, static_cast<UINT>(c.ncols), 1);

    D3D12_RESOURCE_BARRIER to_src =
        tr(output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &to_src);
    list->CopyBufferRegion(readback.Get(), 0, output.Get(), 0, out_bytes);
    check(list->Close(), "Close");
    ID3D12CommandList* batch[] = {list.Get()};
    d3d12c::Submission submission;
    auto native = fence.native(queue.Get());
    if (!submission.submit([&] { queue->ExecuteCommandLists(1, batch); }) ||
        submission.wait(native, d3d12c::WaitPolicy::event) != d3d12c::FenceResult::complete)
        fail("submission did not complete: " + c.name);
    check(device->GetDeviceRemovedReason(), "Device removed");
    check_debug_messages(debug);

    D3D12_RANGE range{0, out_bytes};
    check(readback->Map(0, &range, &p), "Map readback");
    const auto* bytes = static_cast<const std::uint8_t*>(p);
    std::vector<std::uint8_t> got;
    got.reserve(row_bytes * c.ncols);
    for (std::size_t i = 0; i < kGuardBytes; ++i)
        if (bytes[i] != kGuard)
            fail(c.name + ": guard before the first column overwritten");
    for (int col = 0; col < c.ncols; ++col) {
        const std::uint8_t* q = bytes + kGuardBytes + q_stride * col;
        got.insert(got.end(), q, q + row_bytes);
        for (std::size_t i = row_bytes; i < q_stride; ++i)
            if (q[i] != kGuard)
                fail(c.name + ": guard after column " + std::to_string(col) + " overwritten");
    }
    readback->Unmap(0, &empty);
    return got;
}

std::vector<std::uint8_t> run_twin(bool q8k, const Case& c) {
    const std::size_t row_bytes = q8k ? std::size_t(c.k / 256) * xllama::kD3d12Q8KBlockBytes
                                      : std::size_t(c.k / 32) * xllama::kD3d12Q80BlockBytes;
    std::vector<std::uint8_t> out(row_bytes * c.ncols);
    for (int col = 0; col < c.ncols; ++col) {
        const float* x = c.rows.data() + std::size_t(col) * c.k;
        const bool ok =
            q8k ? xllama::d3d12_quantize_q8_K_emulate(x, c.k, out.data() + row_bytes * col)
                : xllama::d3d12_quantize_q8_0_emulate(x, c.k, out.data() + row_bytes * col);
        if (!ok)
            fail(c.name + ": the twin refused the shape");
    }
    return out;
}

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        fail("cannot read " + path);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<float> v(raw.size() / sizeof(float));
    std::memcpy(v.data(), raw.data(), v.size() * sizeof(float));
    return v;
}

std::vector<Case> cases(bool q8k, const std::string& fixtures) {
    std::vector<Case> out;
    std::mt19937 rng(q8k ? 17u : 7u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // Random rows over many scales, subnormal and huge ones included; the
    // decode widths of the catalogue models.
    for (const float s : {1.0f, 1e-3f, 37.5f, 1e-30f, 1e-38f, 1e-42f, 3e30f}) {
        for (const int k : {256, 2048, 11008}) {
            Case c{"random s=" + std::to_string(s) + " k=" + std::to_string(k), k, 3, {}};
            c.rows.resize(std::size_t(k) * c.ncols);
            for (float& v : c.rows)
                v = nd(rng) * s;
            out.push_back(std::move(c));
        }
    }
    // Rounding ties: a block maximum of 127 makes the multiplier exactly ±1.
    {
        Case c{"ties", 512, 2, {}};
        c.rows.resize(1024);
        for (std::size_t i = 0; i < c.rows.size(); ++i)
            c.rows[i] = (i % 32 == 0) ? 127.0f : float(int(i % 200) - 100) + 0.5f;
        out.push_back(std::move(c));
    }
    // Equal |x| of both signs across lanes and at block ends: first index wins.
    {
        Case c{"sign ties", 256, 4, {}};
        c.rows.assign(1024, 0.25f);
        const int pairs[][2] = {{7, 8}, {0, 255}, {31, 224}, {100, 132}};
        for (int col = 0; col < 4; ++col) {
            c.rows[std::size_t(col) * 256 + pairs[col][0]] = -9.75f;
            c.rows[std::size_t(col) * 256 + pairs[col][1]] = 9.75f;
        }
        out.push_back(std::move(c));
    }
    // NaN, infinities, signed zeros and an all-zero block.
    {
        Case c{"specials", 256, 4, {}};
        c.rows.resize(1024);
        for (float& v : c.rows)
            v = nd(rng);
        c.rows[5] = from_bits(0x7fc12345u);
        c.rows[40] = from_bits(0xff800001u);
        c.rows[256 + 9] = from_bits(0x7f800000u);
        c.rows[256 + 200] = from_bits(0xff800000u);
        for (std::size_t i = 512; i < 768; ++i)
            c.rows[i] = (i & 1) ? 0.0f : -0.0f;
        c.rows[768 + 3] = from_bits(1u); // a single subnormal
        out.push_back(std::move(c));
    }
    // Real activations (#1015 fixtures): RMSNorm rows of the in-tree models.
    if (!fixtures.empty()) {
        std::vector<float> f =
            read_f32(fixtures + (q8k ? "/q8_K_rmsnorm_embd.f32" : "/q8_0_rmsnorm_embd.f32"));
        const int k = q8k ? 4864 : 576; // all 19 x 256, or 18 x 32 = 576
        Case c{"fixture", k, 1, {}};
        c.rows.assign(f.begin(), f.begin() + k);
        out.push_back(std::move(c));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    const std::string fixtures = argc > 1 ? argv[1] : "";
    ComPtr<ID3D12Debug> controller;
    check(D3D12GetDebugInterface(IID_PPV_ARGS(&controller)), "D3D12 debug layer (Graphics Tools)");
    controller->EnableDebugLayer();
    std::string error;
    ComPtr<ID3D12Device> device = xllama_test::create_warp_device(&error);
    if (!device)
        fail(error);
    ComPtr<ID3D12InfoQueue> debug;
    check(device.As(&debug), "QueryInterface(ID3D12InfoQueue)");
    ComPtr<ID3D12RootSignature> root = d3d12c::create_backend_root_sig(device.Get(), false, &error);
    if (!root)
        fail(error);

    int total = 0;
    for (const bool q8k : {false, true}) {
        for (const Case& c : cases(q8k, fixtures)) {
            const auto gpu = run_gpu(device.Get(), debug.Get(), root.Get(), q8k, c);
            const auto twin = run_twin(q8k, c);
            if (gpu.size() != twin.size())
                fail(c.name + ": size mismatch");
            for (std::size_t i = 0; i < gpu.size(); ++i) {
                if (gpu[i] != twin[i]) {
                    std::fprintf(stderr, "%s %s: byte %zu GPU 0x%02x twin 0x%02x\n",
                                 q8k ? "q8_K" : "q8_0", c.name.c_str(), i, gpu[i], twin[i]);
                    fail("byte mismatch");
                }
            }
            ++total;
        }
    }
    std::printf("PASS: %d cases, GPU q8_0 and q8_K bytes equal the host twin, debug layer on\n",
                total);
    return 0;
}
