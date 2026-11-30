# 2026-11-30 D3D12 queue probe, Series S under Game

The first console run of `d3d12queues.flag`
([docs/gguf-gpu-decode.md](../../../docs/gguf-gpu-decode.md), "Console queue
probe"), for [#941](https://github.com/gianlucamazza/xllama/issues/941). The
hypotheses, their predictions and the classifier were registered before this
run.

**Classification: `copy_available`.** Every queue of every sequence was
created, the COPY queue included, and the device was never removed. **The
probe does not reproduce the recorded failure**, which the preregistration
named as a possible outcome.

Package: `xllama_1.12.0.3097_x64.msix`, CI `build-uwp` run 46518875251 on
`b8610fb6` (PR #945), SHA-256
`34574aa994830f4cbb13ec8dfb70958bd053962e7604934dce1cc5bb9dcd8d03`, installed
in place. Xbox Series S, Game designation (`app_memory_limit_mb=5120`).

```bash
./scripts/bench-d3d12-queues.sh --hardware xbox-series-s --out <this directory>
python3 scripts/verify-d3d12-queues.py <this directory> --hardware xbox-series-s
```

| Sequence        | Steps                                       | Result                |
| --------------- | ------------------------------------------- | --------------------- |
| `copy-only`     | COPY                                        | created               |
| `copy-first`    | COPY, DIRECT, COMPUTE                       | all three created     |
| `default-order` | DIRECT, COMPUTE, release that COMPUTE, COPY | all created, COPY too |
| `compute-held`  | DIRECT, COMPUTE, COPY                       | all three created     |
| `third-direct`  | DIRECT, COMPUTE, DIRECT                     | all three created     |
| `third-compute` | DIRECT, COMPUTE, COMPUTE                    | all three created     |

`GetDeviceRemovedReason` is 0 after every step. The local budget is 3801 MiB
in every launch; usage is about 1 MiB before the first step and at most
2.2 MiB after the last.

## What it rules out and what it leaves

On a device that holds nothing else, this console under Game creates a COPY
queue, alone or third, before or after the others, and after a released
COMPUTE queue. So none of "no COPY engine in this partition", "a third queue
is refused" and "the failure follows the released COMPUTE queue" explains the
recorded failures by itself.

The failures recorded on 2026-11-29 and reproduced six times on 2026-11-30
used the same order as `default-order`, but on the GGML backend's device,
after the selftest had run its kernels there. Those receipts show 18 MiB of
local usage against the same 3801 MiB budget, so the budget was not the limit
either. What differs is the state of the device: the backend's pipelines,
heaps, timestamp query resources and command objects, and a DIRECT queue that
has executed work. Which of those matters is not measured.

## Limits

- One run of each sequence, under Game only. Under App the old capture
  created the COPY queue, so App is not expected to differ here; it was not
  run.
- Nothing is claimed for Series X.
- The classifier's `copy_available` means "this probe created the queue every
  time", not "the platform always grants a COPY queue".
