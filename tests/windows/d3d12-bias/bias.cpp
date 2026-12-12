// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "d3d12_compute.h"
#include "ggml_d3d12_add_bias_f32_dxil.h"
#include "ggml_d3d12_broadcast_mul_f32_dxil.h"
#include "ggml_d3d12_rms_norm_f32_dxil.h"
#include "ggml_d3d12_rms_norm_mul_f32_dxil.h"
#include "ggml_d3d12_swiglu_f32_dxil.h"
#include "xllama/d3d12_rms_norm_reference.h"

#include <d3d12sdklayers.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

[[noreturn]] void fail(const char* error) {
    std::fprintf(stderr, "%s\n", error);
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr))
        fail(xllama::d3d12c::hr_message(operation, hr).c_str());
}

ComPtr<ID3D12RootSignature> bias_root(ID3D12Device* device) {
    // Public ABI used by the GGML backend: b0 constants, t0 bias, u0 dst, u1 src.
    D3D12_ROOT_PARAMETER params[4]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.Num32BitValues = 8;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[3].Descriptor.ShaderRegister = 1;
    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = 4;
    desc.pParameters = params;
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr),
          "SerializeRootSignature");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                      IID_PPV_ARGS(&root)),
          "CreateRootSignature");
    return root;
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before,
                                  D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    return b;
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

enum class Operator { Add, NormMul, Norm, Mul, SwiGlu };

template <UINT width>
void run(ID3D12Device* device, ID3D12InfoQueue* debug, Operator op, bool large = false) {
    const bool norm = op == Operator::Norm || op == Operator::NormMul;
    const bool swiglu = op == Operator::SwiGlu;
    constexpr UINT columns = 2, pitch = width + 4, x_offset = 1, bias_offset = 2;
    constexpr UINT up_pitch = width + 7;
    constexpr float epsilon = 1e-5f;
    std::array<float, x_offset + columns * pitch> x;
    std::array<float, bias_offset + columns * up_pitch> bias;
    x.fill(-333.25f);
    bias.fill(777.5f);
    for (UINT i = 0; i < width; ++i) {
        bias[bias_offset + i] = (static_cast<int>(i) - 64) * 0.25f;
        for (UINT c = 0; c < columns; ++c)
            x[x_offset + c * pitch + i] = (static_cast<int>(i + c * width) - 129) * 0.125f;
    }
    // Freeze exact IEEE-754 edge cases as bits independently of the host's
    // denormal mode: -0 + -0, two halfway ties and the smallest subnormal twice.
    constexpr std::array<std::uint32_t, 4> edge_x{0x80000000, 0x3f800000, 0x3f800001, 1};
    constexpr std::array<std::uint32_t, 4> edge_b{0x80000000, 0x33800000, 0x33800000, 1};
    constexpr std::array<std::uint32_t, 4> edge_y{0x80000000, 0x3f800000, 0x3f800002, 2};
    if (large) {
        for (UINT c = 0; c < columns; ++c)
            for (UINT i = 0; i < width; ++i)
                x[x_offset + c * pitch + i] = 1e19f * (1.0f + static_cast<float>((i + c) % 7) / 32);
    }
    if (op == Operator::Norm)
        bias.fill(1.0f);
    if (swiglu) {
        for (UINT c = 0; c < columns; ++c) {
            for (UINT i = 0; i < width; ++i)
                bias[bias_offset + c * up_pitch + i] =
                    (static_cast<int>((i * 3 + c) % 17) - 8) * 0.25f;
            x[x_offset + c * pitch] = -100.0f;
            x[x_offset + c * pitch + 1] = 100.0f;
            x[x_offset + c * pitch + 2] = -0.0f;
        }
    }
    auto expected = x;
    if (swiglu) {
        for (UINT c = 0; c < columns; ++c) {
            for (UINT i = 0; i < width; ++i) {
                const auto x_index = x_offset + c * pitch + i;
                const float value = x[x_index];
                expected[x_index] =
                    (value / (1.0f + std::exp(-value))) * bias[bias_offset + c * up_pitch + i];
            }
        }
    } else if (norm) {
        for (UINT c = 0; c < columns; ++c)
            xllama::d3d12_rms_norm_mul_reference(
                x.data() + x_offset + c * pitch, bias.data() + bias_offset,
                expected.data() + x_offset + c * pitch, width, epsilon, false);
    } else if (op == Operator::Mul) {
        for (UINT c = 0; c < columns; ++c)
            for (UINT i = 0; i < width; ++i)
                expected[x_offset + c * pitch + i] *= bias[bias_offset + i];
    } else {
        for (UINT c = 0; c < columns; ++c) {
            for (UINT i = 0; i < width; ++i)
                expected[x_offset + c * pitch + i] += bias[bias_offset + i];
            std::memcpy(x.data() + x_offset + c * pitch, edge_x.data(), sizeof(edge_x));
            std::memcpy(expected.data() + x_offset + c * pitch, edge_y.data(), sizeof(edge_y));
        }
        std::memcpy(bias.data() + bias_offset, edge_b.data(), sizeof(edge_b));
    }

    std::string error;
    auto buffer = [&](UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                      D3D12_RESOURCE_STATES state, const char* name) {
        auto r = xllama::d3d12c::create_buffer(device, bytes, heap, flags, state, name, &error);
        if (!r)
            fail(error.c_str());
        return r;
    };
    auto upload = buffer(sizeof(x) + sizeof(bias), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                         D3D12_RESOURCE_STATE_GENERIC_READ, "upload");
    auto weights =
        buffer(sizeof(bias), D3D12_HEAP_TYPE_DEFAULT,
               swiglu ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE,
               D3D12_RESOURCE_STATE_COPY_DEST, "second operand");
    auto values =
        buffer(sizeof(x), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_DEST, "in-place activation");
    auto readback = buffer(sizeof(x), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST, "readback");
    void* p = nullptr;
    D3D12_RANGE empty{0, 0};
    check(upload->Map(0, &empty, &p), "Map upload");
    std::memcpy(p, x.data(), sizeof(x));
    std::memcpy(static_cast<unsigned char*>(p) + sizeof(x), bias.data(), sizeof(bias));
    upload->Unmap(0, nullptr);

    auto root =
        swiglu ? xllama::d3d12c::create_backend_root_sig(device, true, &error) : bias_root(device);
    if (!root)
        fail(error.c_str());
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root.Get();
    switch (op) {
    case Operator::Add:
        pd.CS = {kGgmlD3d12AddBiasF32Dxil, kGgmlD3d12AddBiasF32DxilSize};
        break;
    case Operator::NormMul:
        pd.CS = {kGgmlD3d12RmsNormMulF32Dxil, kGgmlD3d12RmsNormMulF32DxilSize};
        break;
    case Operator::Norm:
        pd.CS = {kGgmlD3d12RmsNormF32Dxil, kGgmlD3d12RmsNormF32DxilSize};
        break;
    case Operator::Mul:
        pd.CS = {kGgmlD3d12BroadcastMulF32Dxil, kGgmlD3d12BroadcastMulF32DxilSize};
        break;
    case Operator::SwiGlu:
        pd.CS = {kGgmlD3d12SwiGluF32Dxil, kGgmlD3d12SwiGluF32DxilSize};
        break;
    }
    ComPtr<ID3D12PipelineState> pipeline;
    const HRESULT pipeline_hr = device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipeline));
    check_debug_messages(debug);
    check(pipeline_hr, "Create F32 operator PSO");
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    check(device->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&allocator)),
          "CreateCommandAllocator");
    check(
        device->CreateCommandList(0, qd.Type, allocator.Get(), pipeline.Get(), IID_PPV_ARGS(&list)),
        "CreateCommandList");
    xllama::d3d12c::QueueFence fence;
    if (!fence.init(device, &error))
        fail(error.c_str());
    list->CopyBufferRegion(values.Get(), 0, upload.Get(), 0, sizeof(x));
    list->CopyBufferRegion(weights.Get(), 0, upload.Get(), sizeof(x), sizeof(bias));
    D3D12_RESOURCE_BARRIER ready[] = {
        transition(values.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        transition(weights.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                   swiglu ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                          : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)};
    list->ResourceBarrier(2, ready);
    list->SetComputeRootSignature(root.Get());
    UINT params[8] = {width, pitch, pitch};
    if (swiglu)
        params[3] = up_pitch;
    else if (norm)
        std::memcpy(&params[3], &epsilon, sizeof(epsilon));
    list->SetComputeRoot32BitConstants(0, 8, params, 0);
    const auto weight_address = weights->GetGPUVirtualAddress() + bias_offset * sizeof(float);
    if (swiglu)
        list->SetComputeRootUnorderedAccessView(4, weight_address);
    else
        list->SetComputeRootShaderResourceView(1, weight_address);
    const auto address = values->GetGPUVirtualAddress() + x_offset * sizeof(float);
    list->SetComputeRootUnorderedAccessView(2, address);
    list->SetComputeRootUnorderedAccessView(3, address);
    const UINT groups = swiglu ? (width + 63) / 64 : op == Operator::Add ? (width + 255) / 256 : 1;
    list->Dispatch(groups, columns, 1);
    auto copied = transition(values.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                             D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &copied);
    list->CopyBufferRegion(readback.Get(), 0, values.Get(), 0, sizeof(x));
    check(list->Close(), "Close command list");
    ID3D12CommandList* batch[] = {list.Get()};
    xllama::d3d12c::Submission submission;
    auto native = fence.native(queue.Get());
    if (!submission.submit([&] { queue->ExecuteCommandLists(1, batch); }) ||
        submission.wait(native, xllama::d3d12c::WaitPolicy::event) !=
            xllama::d3d12c::FenceResult::complete)
        fail("Failed to synchronize F32 operator dispatch");
    check(device->GetDeviceRemovedReason(), "Device removed");
    check_debug_messages(debug);
    D3D12_RANGE range{0, sizeof(x)};
    check(readback->Map(0, &range, &p), "Map readback");
    std::array<double, columns> squared_error{}, energy{};
    for (size_t i = 0; i < expected.size(); ++i) {
        std::uint32_t actual, reference;
        std::memcpy(&actual, static_cast<const unsigned char*>(p) + i * sizeof(actual),
                    sizeof(actual));
        std::memcpy(&reference, &expected[i], sizeof(reference));
        if ((norm || swiglu) && i >= x_offset && (i - x_offset) % pitch < width) {
            const auto row = (i - x_offset) / pitch;
            float value;
            std::memcpy(&value, &actual, sizeof(value));
            if (!std::isfinite(value))
                fail("Non-finite F32 operator output");
            const double wanted = expected[i];
            const double error_value = static_cast<double>(value) - wanted;
            if (swiglu &&
                (std::abs(error_value) > 1e-6 + std::abs(wanted) * 5e-6 ||
                 (wanted == 0.0 && value == 0.0f && std::signbit(wanted) != std::signbit(value))))
                fail("SwiGLU element differs from scalar reference");
            squared_error[row] += error_value * error_value;
            energy[row] += wanted * wanted;
        } else if (actual != reference) {
            std::fprintf(stderr, "word %zu: expected 0x%08x, read 0x%08x\n", i, reference, actual);
            fail("Bit parity failed");
        }
    }
    readback->Unmap(0, &empty);
    if (norm || swiglu) {
        for (UINT row = 0; row < columns; ++row) {
            const double nmse = squared_error[row] / energy[row];
            std::printf("%s width=%u row=%u nmse=%.9g\n",
                        swiglu                 ? "SWIGLU"
                        : op == Operator::Norm ? "RMS_NORM"
                                               : "RMS_NORM + MUL",
                        width, row, nmse);
            if (!(nmse <= 1e-7))
                fail("F32 operator NMSE exceeded the reference tolerance");
        }
    } else {
        std::printf("PASS: %u F32 values and %zu guard words match, debug layer on\n",
                    width * columns, expected.size() - width * columns);
    }
}

} // namespace

int main() {
    ComPtr<ID3D12Debug> controller;
    check(D3D12GetDebugInterface(IID_PPV_ARGS(&controller)), "D3D12 debug layer (Graphics Tools)");
    controller->EnableDebugLayer();
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter> adapter;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12InfoQueue> debug;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "EnumWarpAdapter");
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)),
          "D3D12CreateDevice");
    check(device.As(&debug), "QueryInterface(ID3D12InfoQueue)");
    D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_4};
    check(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)),
          "Query Shader Model");
    std::fprintf(stderr, "WARP Shader Model (queried through 6.4): 0x%x\n",
                 static_cast<unsigned>(sm.HighestShaderModel));
    if (sm.HighestShaderModel < D3D_SHADER_MODEL_6_4)
        fail("WARP does not support the shipped cs_6_4 shader");
    run<129>(device.Get(), debug.Get(), Operator::Add);
    run<129>(device.Get(), debug.Get(), Operator::NormMul);
    run<1536>(device.Get(), debug.Get(), Operator::NormMul);
    run<1536>(device.Get(), debug.Get(), Operator::Norm);
    run<1536>(device.Get(), debug.Get(), Operator::NormMul, true);
    run<1536>(device.Get(), debug.Get(), Operator::Norm, true);
    run<1536>(device.Get(), debug.Get(), Operator::Mul);
    run<129>(device.Get(), debug.Get(), Operator::SwiGlu);
    run<8960>(device.Get(), debug.Get(), Operator::SwiGlu);
}
