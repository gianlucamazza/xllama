# 2026-12-01 fault probe, large weight: pinned bytes are in the working set

The runs preregistered in
[docs/gguf-gpu-decode.md](../../../docs/gguf-gpu-decode.md#large-weight-runs-preregistration-882)
for [#882](https://github.com/gianlucamazza/xllama/issues/882), run once each,
as written.

**Outcome: in the working set.** Both runs show W ≥ 0.9 P and R ≥ 0.9 P.

## Run

Xbox Series S, Game designation. Package `xllama_1.12.0.3201_x64.msix`
(`main` at `51df87ab`, CI `build-uwp` run 46588325984, SHA-256
`d3e719b836bb6c846f20544f4b27d3e1500cc037ff78adb66115a9b77d4d7560`), installed in place. No backend knob file. One launch per size; the
driver and the verifier are the ones of that commit.

## Result

| Run     | GATE | P, pinned after the fault | W, working set on upload | R, working set on release | DXGI local on upload |
| ------- | ---- | ------------------------: | -----------------------: | ------------------------: | -------------------: |
| 512 MiB | PASS |                 512.2 MiB |         +509 MB (0.99 P) |          +512 MB (1.00 P) |              +513 MB |
| 128 MiB | PASS |                 128.1 MiB |         +125 MB (0.98 P) |          +128 MB (1.00 P) |              +128 MB |

W = `after_weights` − `after_init`; R = `after_teardown` −
`after_retirement`. The working set stays at the pinned level from the fault
through GGML's teardown and drops only when the fence releases the buffers.

The backend state's own footprint, `after_init` − `before_init`, is
+43 MB of working set and +17 MB of DXGI local usage in both runs; it stays
resident for the whole process, also once the backend is disabled.

## Reading

Memory admission charges a load against the working set, which already holds
the pinned weights. A CPU reload made while a submission is still outstanding
is admitted only if the model fits next to them, and otherwise refused with
the usual admission message; it is never admitted blind. Per the
preregistration there is no code change; the ADR 0007 amendment cites this
receipt.

## Files

- `d3d12-fault-<size>mib.json`: the receipts (schema 2).
- `d3d12-fault-<size>mib.log`: the console log slice of each run.

Re-verify: `python3 scripts/verify-d3d12-fault.py --hardware xbox-series-s
--weight-mib 512 --run-log d3d12-fault-512mib.log d3d12-fault-512mib.json`
(and 128).
