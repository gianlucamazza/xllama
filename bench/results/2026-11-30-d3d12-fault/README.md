# 2026-11-30 D3D12 fault probe on Series S

The first console run of `d3d12fault.flag`
([docs/gguf-gpu-decode.md](../../../docs/gguf-gpu-decode.md), "Console fault
probe"). It records what the GGML D3D12 backend does when a submission never
completes, and that the process serves a request afterwards. Refs
[#714](https://github.com/gianlucamazza/xllama/issues/714).

**Result: `GATE=PASS`**, verified by
`scripts/verify-d3d12-fault.py --hardware xbox-series-s --run-log d3d12-fault.log d3d12-fault.json`.
The receipt is schema 1; the verifier that reads it is the one of `7c4c1dff` (PR #908).
Later verifiers read schema 2, which adds the weight size and the memory
records of [#882](https://github.com/gianlucamazza/xllama/issues/882).

Package: `xllama_1.12.0.2983_x64.msix`, CI `build-uwp` run 46473604540 on
`f7b2694c` (PR #908), SHA-256
`a22f9c1385f96a505d0673ff2981b64ebc260ce0d2eb2fff44495c21c3bc36fd`, installed
in place. Xbox Series S, Game designation (`app_memory_limit_mb=5120`).
No backend knob was set: the run log has `prefill_columns=1`, `bias_add=0`,
`rope=0` and `dispatch_timing=0`.

| Step                                 | Recorded                                                                    |
| ------------------------------------ | --------------------------------------------------------------------------- |
| Control `MUL_MAT` against the CPU    | `rel_err` 9.4e-8 (limit: the selftest tolerance)                            |
| Same graph with the queue blocked    | failed after 5000 ms                                                        |
| Backend after the failure            | disabled; submission pending, accepted, unresolved; fence 2 of target 3     |
| Buffers pinned after the failure     | 2 (38144 bytes): the weight's and the output's                              |
| Buffers pinned after every GGML free | 2 (38144 bytes)                                                             |
| After the queue was released         | nothing pinned after 1 ms; fence 3 of 3; backend still disabled; no removal |
| Request with 99 GPU layers asked     | succeeded on the CPU (`lfm25-350m`, 0 layers on the backend, 1 token)       |
| Working set MB                       | 74 before, 68 after the fault, 68 after teardown, 68 after the release      |

The count of two pinned buffers was derived from reading the backend before
this run; the run confirms it on the device. `Signal` on a queue blocked by
`Wait` was accepted, as on WARP.

`selftest.csv` is the D3D12 selftest of the same package, run straight after:
`GATE=PASS`.

## Limits

- One run.
- The stalled graph pins 38 KiB. The run says nothing about memory when a
  model-sized weight buffer is pinned next to a CPU reload
  ([#882](https://github.com/gianlucamazza/xllama/issues/882)).
- The request after the fault goes through `run_inference`, not the session
  hub. The hub's reload rule is covered by host tests and, for
  `ggml_d3d12_disabled()`, by the WARP graph-ownership harness.
