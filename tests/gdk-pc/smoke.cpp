// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/dialogue.h"

#include <chrono>

#include <cstdio>
#include <string>
#include <string_view>

// clang-format off
#include <windows.h>
#include <grdk.h>
#include <XGameRuntimeInit.h>
// clang-format on

namespace {
int dialogue(const xllama::SessionParams& params) {
    using namespace std::chrono_literals;
    xllama::SessionHub hub;
    xllama::Dialogue worker(hub, params, 64);
    for (const char* question : {"Describe the gate in detail.", "Where is the key?"}) {
        const auto id = worker.start("You guard the gate.", question);
        const auto deadline = std::chrono::steady_clock::now() + 60s;
        bool interrupted = false;
        for (;;) {
            if (!id || std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "Dialogue busy or timed out\n");
                return 1;
            }
            auto update = worker.poll();
            if (!update) {
                std::this_thread::sleep_for(1ms);
                continue;
            }
            if (update->turn != id)
                return 1;
            if (update->state == xllama::DialogueState::Streaming) {
                if (id == 1)
                    interrupted = worker.cancel(id);
                continue;
            }
            if (id == 1 && interrupted && update->state == xllama::DialogueState::Cancelled)
                break;
            if (id == 2 && update->state == xllama::DialogueState::Completed) {
                std::printf("Dialogue recovery passed: %s\n", update->text.c_str());
                return 0;
            }
            std::fprintf(stderr, "Unexpected dialogue result: %s\n", update->text.c_str());
            return 1;
        }
    }
    return 1;
}

int generate(const char* path, bool test_dialogue) {
    xllama::SessionParams params;
    params.model_path = path;
    params.n_ctx = 512;
    params.n_threads = 2;
    if (test_dialogue)
        return dialogue(params);
    std::string error;
    auto session = xllama::Session::create(params, &error);
    if (!session) {
        std::fprintf(stderr, "Session creation failed: %s\n", error.c_str());
        return 1;
    }

    xllama::GenerateParams request;
    request.prompt = "abcd";
    request.n_predict = 4;
    request.temperature = 0;
    const auto result = session->generate(request);
    if (!result.success || result.n_eval < 1) {
        std::fprintf(stderr, "Decode failed: %s\n", result.error_msg.c_str());
        return 1;
    }
    std::printf("GGUF CPU smoke passed (%d tokens)\n", result.n_eval);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    int next = 1;
    const bool core = next < argc && std::string_view(argv[next]) == "--core-only";
    if (core)
        ++next;
    const bool test_dialogue = next < argc && std::string_view(argv[next]) == "--dialogue";
    if (test_dialogue)
        ++next;
    if (next + 1 != argc) {
        std::fprintf(stderr, "Usage: xllama-gdk-smoke [--core-only] [--dialogue] model.gguf\n");
        return 2;
    }
    if (core) {
        std::puts("Core only: skipping Gaming Runtime initialization");
        return generate(argv[next], test_dialogue);
    }
    const HRESULT hr = XGameRuntimeInitialize();
    if (FAILED(hr)) {
        std::fprintf(stderr, "XGameRuntimeInitialize failed: 0x%08lX\n",
                     static_cast<unsigned long>(hr));
        return 1;
    }
    const int status = generate(argv[next], test_dialogue);
    XGameRuntimeUninitialize();
    return status;
}
