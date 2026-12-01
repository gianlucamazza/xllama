# 2026-12-01 queue probe, second experiment: the cause is not in the listed state

The campaign preregistered in
[docs/gguf-gpu-decode.md](../../../docs/gguf-gpu-decode.md#second-experiment-backend-like-state-before-the-copy-create)
for [#941](https://github.com/gianlucamazza/xllama/issues/941), run once, as
written.

**Classification: `not_in_listed_state`.** On a probe-owned device the COPY
queue was created after each kind of backend-like state alone and after all
of them together. The refusal seen on the backend's own device needs
something this list does not hold; the preregistered next step is bisecting
the backend's own init.

## Run

Xbox Series S, Game designation. Package `xllama_1.12.0.3201_x64.msix`
(`main` at `51df87ab`, CI run 46588325984, SHA-256 `d3e719b836bb6c846f20544f4b27d3e1500cc037ff78adb66115a9b77d4d7560`). Six launches,
one sequence each, driver `scripts/bench-d3d12-queues.sh --campaign state`.

| Sequence           | State before the COPY create                                 | COPY created |
| ------------------ | ------------------------------------------------------------ | ------------ |
| `state-executed`   | DIRECT queue that executed a list and was waited on          | yes          |
| `state-timestamps` | the backend's two timestamp query heaps and readback buffers | yes          |
| `state-pipeline`   | the backend's root signature and first pipeline              | yes          |
| `state-commands`   | an allocator and list reset and left open                    | yes          |
| `state-buffers`    | 9 MiB DEFAULT and 8 MiB mapped UPLOAD buffers                | yes          |
| `state-all`        | all of the above                                             | yes          |

## Files

- `d3d12-queues-state-<name>.json` and `.log`: one receipt and log slice
  per launch (schema 2).
- `d3d12-queues-classification.json`: the classifier's verdict.

Re-verify: `python3 scripts/verify-d3d12-queues.py --campaign state .`
