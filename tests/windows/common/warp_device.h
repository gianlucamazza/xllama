// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The WARP software adapter for the Windows harnesses. A harness hands the
// device to the backend with xllama::ggml_d3d12_set_device.
#pragma once

#include <d3d12.h>
#include <string>
#include <wrl/client.h>

namespace xllama_test {

// A device on the WARP adapter at feature level 11_0. On failure returns null
// and sets *err to "<call> hr=0x…".
Microsoft::WRL::ComPtr<ID3D12Device> create_warp_device(std::string* err);

} // namespace xllama_test
