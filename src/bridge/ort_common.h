// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Shared ORT GenAI setup helpers — eliminates duplication between
// run_inference_ort (inference.cpp) and create_ort (session.cpp).
//
// Two functions:
//   install_se_translator()  — converts SEH exceptions (D3D12/DML OOM, AV)
//                              to std::runtime_error, so the catch block
//                              can log them. Called once per inference session.
//   register_oga_logging()   — redirects ORT GenAI internal log messages
//                              (via OgaSetLogCallback) into xllama.log.
//
// This header is the one include of the ORT GenAI C API for the bridge: on
// Windows, windows.h must precede ort_genai_c.h in WINAPI_FAMILY_APP builds.
// Included only inside #ifdef XLLAMA_USE_ORT (UWP, and the Linux CPU build
// with XLLAMA_ENABLE_ORT).

#pragma once

// clang-format off
#ifdef _WIN32
    #include <Windows.h>
    #include <eh.h>
#endif
#include "ort_genai_c.h"
// clang-format on

#include <cstdio>
#include <exception>
#include <stdexcept>

#include "xllama/platform.h" // log_output

namespace xllama {

// Convert SEH (D3D12/DML OOM/AV) → std::runtime_error. Structured exceptions
// exist only on Windows; elsewhere ORT reports failures as OgaResult errors and
// a fault stays a signal, so there is nothing to translate.
inline void install_se_translator() {
#ifdef _WIN32
    _set_se_translator([](unsigned int code, EXCEPTION_POINTERS*) {
        char b[48];
        std::snprintf(b, sizeof(b), "SEH 0x%08X", code);
        throw std::runtime_error(b);
    });
#endif
}

// Redirect ORT GenAI internal log messages into xllama.log.
// Without this they go only to OutputDebugStringA (Device Portal debug output).
inline void register_oga_logging() {
    OgaSetLogCallback([](const char* msg, size_t) { log_output(msg); });
}

} // namespace xllama