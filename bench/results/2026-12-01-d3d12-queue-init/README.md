# 2026-12-01 queue probe, third experiment: the backend's init never refuses COPY

The campaign preregistered in
[docs/gguf-gpu-decode.md](../../../docs/gguf-gpu-decode.md#third-experiment-the-backends-own-init-one-stage-per-launch)
for [#941](https://github.com/gianlucamazza/xllama/issues/941), run once, as
written.

**Classification: `never_refused`.** On the backend's own device, the COPY
queue was created after each of the eleven init stages, the whole selftest
included. Neither the backend's init nor the selftest is enough to make the
create fail on this build and firmware.

## Run

Xbox Series S, Game designation, no d3d12 knob file. Package
`xllama_1.12.0.3207_x64.msix` (PR #989 at `16d78a8f`, CI `build-uwp` run
46596934625, SHA-256 `bb9f5789dbf56d3744b2e1191c56678f358a763b9453c31c35aa10bdd0c0d1d0`), installed in place. Eleven launches, one stage
each, driver `scripts/bench-d3d12-queues.sh --campaign init` of that commit.

| Stage             | Init reached | Init HRESULT | COPY created | Device removed |
| ----------------- | ------------ | ------------ | ------------ | -------------- |
| `device`          | yes          | 0            | yes          | no             |
| `queue`           | yes          | 0            | yes          | no             |
| `list`            | yes          | 0            | yes          | no             |
| `root`            | yes          | 0            | yes          | no             |
| `pipelines_mmv`   | yes          | 0            | yes          | no             |
| `pipelines_other` | yes          | 0            | yes          | no             |
| `timestamps`      | yes          | 0            | yes          | no             |
| `staging`         | yes          | 0            | yes          | no             |
| `backend`         | yes          | 0            | yes          | no             |
| `first_dispatch`  | yes          | 0            | yes          | no             |
| `selftest`        | yes          | 0            | yes          | no             |

The `selftest` stage was reached with HRESULT 0; the selftest's per-case
gate is not recorded in this receipt.

## Next step

As preregistered for `never_refused`: the recorded refusals came from the
capability capture, which created and released a COMPUTE queue before the
COPY one, after the selftest. That order, on the backend's device, is the one
difference left.

## Files

- `d3d12-queues-init-<stage>.json` and `.log`: one receipt (schema 3) and
  log slice per launch.
- `d3d12-queues-classification.json`: the classifier's verdict.

Re-verify: `python3 scripts/verify-d3d12-queues.py --campaign init .`
