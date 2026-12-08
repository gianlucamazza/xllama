# xllama core library

The xllama core is a C++ library for running large language models and diffusion models on Xbox Series S consoles, Linux, and Windows. Supported on Series S and Series X. The project measures on Series S. Repairs and Series X results contributed by Eidon Labs Inc (Joshua Henne and Aletheia). It provides a unified C++ interface for inference, training, and preference capture across backends.

No header carries a compatibility promise yet. [ADR 0018](../adr/0018-sdk-stability-tiers.md) (Proposed) defines the stability tiers.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    xllama core                       │
│                                                      │
│  SessionHub ── Session ── Backend (ORT / llama.cpp)  │
│       │              │                               │
│       │          RoutingPolicy                      │
│       │              │                               │
│       │          KvStore / PromptFit                │
│       │                                              │
│  ┌────┴────┬────────┴───────┬────────┬────────┐    │
│  │Inference│   Training     │Personal│Pref.   │    │
│  │  Params │     Job        │  ize   │ Capture│    │
│  └────┬────┴────────┬───────┴────────┴────────┘    │
│       │             │                               │
│  InferenceResult  DeviceTrainProgress               │
└─────────────────────────────────────────────────────┘
```

Public headers define contracts and inline helpers. Session, inference and
embedding implementations are compiled into `xllama` (a static archive), which
links the configured backends:

- **ORT GenAI** — ONNX Runtime + Generative AI extension (Windows/UWP, DirectML/CPU)
- **llama.cpp** — GGUF/CPU (Linux, and UWP CPU fallback)

## Quick Start

```cpp example
#include <cstdio>
#include <mutex>
#include <string>

#include "xllama/session.h"
#include "xllama/session_hub.h"

int main() {
    xllama::SessionHub hub;

    xllama::SessionParams sp;
    sp.model_path = "models/lfm25-350m";
    sp.n_ctx = 2048;
    sp.n_threads = 0;

    std::string err;
    std::lock_guard<std::mutex> lock(hub.mtx);
    auto* session = hub.ensure_locked("lfm25-350m", sp, &err);
    if (!session) return 1;

    xllama::GenerateParams gp;
    gp.prompt = "What is the capital of France?";
    gp.n_predict = 64;
    gp.reuse_kv = true;

    auto result = session->generate(gp);
    if (result.success) {
        std::printf("%s\n", result.output_text.c_str());
    }
}
```

## Build Configuration

Linux CMake consumers link the `xllama` target. Its usage requirements include C++17 and the public llama/ggml headers used by the backend integration types. The upstream chat library, backend implementation headers and generated shaders are private to the build.

### CMake Options

| Option                | Default | Description                                                                 |
| --------------------- | ------- | --------------------------------------------------------------------------- |
| `XLLAMA_BUILD_PROBES` | `ON`    | Build benchmarking probes (membw, diskbw, gpubw, gpugemv, gpustep, ramceil) |
| `XLLAMA_DEVICE_TRAIN` | `OFF`   | Enable on-device training engine                                            |

### Build Presets

```bash
cmake --preset linux-release
cmake --build build/linux-release -j$(nproc)

cmake --preset linux-test
cmake --build build/linux-test -j$(nproc)
ctest --test-dir build/linux-test --output-on-failure
```

### Probe Builds (Optional)

When `XLLAMA_BUILD_PROBES=OFF`, the CLI still builds but probe commands are unavailable.

```bash
cmake --preset linux-release -DXLLAMA_BUILD_PROBES=OFF
cmake --build build/linux-release -j$(nproc)
```

## Testing

```bash
cmake --preset linux-test
cmake --build build/linux-test -j$(nproc)
ctest --test-dir build/linux-test --output-on-failure
```

Key test files:

- `tests/test_routing_policy.cpp` — routing policy, token estimation, KV reuse gates
- `tests/test_sampling.cpp` — sampling config agreement between surfaces
- `tests/test_personalize.cpp` — personalization helpers
- `tests/test_speculative.cpp` — prompt-lookup speculative decoding

## Model Support

### Supported Backends

| Backend   | Format | Platforms                    |
| --------- | ------ | ---------------------------- |
| ORT GenAI | ONNX   | Windows/UWP (CPU + DirectML) |
| llama.cpp | GGUF   | Linux, Windows/UWP (CPU)     |

### Supported Models

| Tier     | Model                    | Format | Notes                |
| -------- | ------------------------ | ------ | -------------------- |
| Floor    | lfm25-350m               | GGUF   | Minimum viable model |
| Default  | smollm2-360m-cpu-int4    | GGUF   | Shipping default     |
| Quality  | qwen35-0.8b              | GGUF   | Best quality         |
| Coding   | coding-specific          | GGUF   | Code-specialized     |
| ORT-only | smollm2-360m-dml-fp16-v2 | ONNX   | GPU routing (DML)    |

## License

SPDX-License-Identifier: MIT

## Contributing

See [AGENTS.md](../../AGENTS.md) for coding conventions and build instructions.

The struct and function listings on these pages are written by hand.
`scripts/check-coherence.py` fails when a listed struct's public members or
virtual functions differ from its header under `include/xllama/`, or when a
listed function is declared in no header, so a header change updates the page
in the same pull request.
