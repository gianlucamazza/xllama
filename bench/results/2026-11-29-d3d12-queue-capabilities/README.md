# Series S D3D12 queue capabilities, App and Game (2026-11-29)

Three D3D12 backend selftest runs with `--capabilities` on a project Xbox Series S in Developer Mode. They
record which command queues the app's D3D12 device can create under each designation. Times are UTC.

## Runs

| Receipt              | Package                                                                                                                                                                            | Designation                       | Verifier replay                 |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ------------------------------- |
| `game-1.11.1.2753.*` | `xllama_1.11.1.2753_x64.msix`: main with #841 (head `e7b47221`), build-uwp run 46302974700, SHA-256 `fd20ee6ce154394f9c5dbd61086b2d5e51b6887b737e7fe92f013f6c56479477`             | Game (`app_memory_limit_mb=5120`) | GATE=PASS, 24 cases             |
| `app-1.11.1.2785.*`  | `xllama_1.11.1.2785_x64.msix`: v1.12 integration (PR #824, head `6c6e48ef`), build-uwp run 46314438276, SHA-256 `4ddb3b94191450553db3cea856f635192c10836f54b8e6a47e76ceb2ff04d7fa` | App (`app_memory_limit_mb=1024`)  | GATE=CORRECTNESS-PASS, 24 cases |
| `game-1.11.1.2785.*` | same package as above                                                                                                                                                              | Game (`app_memory_limit_mb=5120`) | GATE=PASS, 24 cases             |

Command: `bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities`, with no knob files. Replay:

```bash
python3 scripts/verify-d3d12-selftest.py <receipt>.csv --hardware xbox-series-s \
  --run-log <receipt>.log --capabilities <receipt>.capabilities.json
```

Since #841, the capability probe runs after the numerical cases. Each queue records its `create_hresult` and the
device's `GetDeviceRemovedReason` right after it (schema 2).

## Queues

| Designation | DIRECT               | COMPUTE              | COPY                                                                         |
| ----------- | -------------------- | -------------------- | ---------------------------------------------------------------------------- |
| App         | created, not removed | created, not removed | created, not removed                                                         |
| Game        | created, not removed | created, not removed | `create_hresult=0x8007000E` (E_OUTOFMEMORY), then `0x887A0006` (device hung) |

DIRECT and COMPUTE report a timestamp frequency of 99.75 MHz. On this console, a temporary COPY queue fails
only under the Game designation, and that failure removes the device. Before #841 the probe ran first and the
removal broke every selftest case ([#829](https://github.com/gianlucamazza/xllama/issues/829)). The probe now
runs after the cases, so the receipt records the failure without affecting them. The backend itself never
creates a COPY queue.

## Not in scope

These runs measure no throughput and no queue overlap. Series X is not measured.
