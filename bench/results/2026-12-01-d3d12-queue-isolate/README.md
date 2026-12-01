# 2026-12-01 queue probe, fifth experiment: a COMPUTE release after the selftest precedes the device hang

The campaign preregistered in
[docs/gguf-gpu-decode.md](../../../docs/gguf-gpu-decode.md#fifth-experiment-which-queue-steps-hang-the-device-repeated)
for [#941](https://github.com/gianlucamazza/xllama/issues/941), run once, as
written.

**Classification: `compute_release`.** Only the sequences that release a
COMPUTE queue removed the device, each time right after that release, with
`0x887A0006` (DXGI_ERROR_DEVICE_HUNG).

## Run

Xbox Series S, Game designation, no d3d12 knob file. Package
`xllama_1.12.0.3219_x64.msix` (PR #994 at `ee0669da`, CI `build-uwp` run
46606798233, SHA-256 `980aa86328050a5e054f60db081937f1967852807d3cece85169013ec3497c47`), installed in place. Six sequences on the
backend's own device after the whole selftest, three launches each,
round-robin, 18 launches; no launch request timed out.

| Sequence                         | Steps after the selftest               | Device removed | Step of each removal        |
| -------------------------------- | -------------------------------------- | -------------: | --------------------------- |
| `isolate-compute-release`        | COMPUTE, release, COPY                 |            1/3 | release COMPUTE             |
| `isolate-direct-compute-release` | DIRECT, COMPUTE, release COMPUTE, COPY |            3/3 | release COMPUTE (all three) |
| `isolate-compute-held`           | COMPUTE, COPY                          |            0/3 |                             |
| `isolate-direct-compute-held`    | DIRECT, COMPUTE, COPY                  |            0/3 |                             |
| `isolate-direct`                 | DIRECT, COPY                           |            0/3 |                             |
| `isolate-direct-release`         | DIRECT, release, COPY                  |            0/3 |                             |

After each removal the COPY create returned `0x887A0005` (device removed).
Where the device stayed, the COPY queue was created.

## Reading, and its limits

- Releasing a COMPUTE queue: 4 hangs in 6 launches. Keeping it: 0 in 6.
  DIRECT only, created or released: 0 in 6. Together with the fourth run
  ([receipts](../2026-12-01-d3d12-queue-capture/README.md), 2 hangs in 4
  launches, both right after a COMPUTE release), every device removal seen
  in the five campaigns follows a COMPUTE release on the backend's device.
- The claim is that the hang follows a COMPUTE release on the backend's
  device after the selftest. It is not named as a platform defect, and the
  mechanism is not known.
- One console, one firmware, the Game designation only. App is not measured.
- The shipping backend creates one DIRECT queue and never creates or releases
  a COMPUTE or COPY queue (the preregistration cites the code), so this is a
  platform fact for §15a, not a product defect. Queues that ONNX Runtime or
  DirectML create inside their own DLLs are outside this statement.

## Files

- `d3d12-queues-<sequence>-r<k>.json` and `.log`: one receipt (schema 3)
  and log slice per launch.
- `d3d12-queues-classification.json`: the classifier's verdict.

Re-verify: `python3 scripts/verify-d3d12-queues.py --campaign isolate
--repeat 3 --hardware xbox-series-s .`
