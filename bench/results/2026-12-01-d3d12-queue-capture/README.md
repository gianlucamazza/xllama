# 2026-12-01 queue probe, fourth experiment: a device hung, inconclusive

The campaign preregistered in
[docs/gguf-gpu-decode.md](../../../docs/gguf-gpu-decode.md#fourth-experiment-the-captures-own-order-on-the-backends-device)
for [#941](https://github.com/gianlucamazza/xllama/issues/941), run once, as
written, after one aborted attempt (below).

**Classification: `inconclusive`.** The rule reads the COPY create only when
every step before it ran on a device that was still there. In
`capture-selftest-direct` the device reported a removal right after the
COMPUTE queue was released, before the COPY create, so the set cannot be read
by the table. The other two sequences created the COPY queue.

## Run

Xbox Series S, Game designation, no d3d12 knob file. Package
`xllama_1.12.0.3213_x64.msix` (PR #993 at `cdacde11`, its head merged with
main, CI `build-uwp` run 46601125304, SHA-256
`2ecabb6300a89a19905cb413958cbffa2027ea5b6de5e1d7ba11c02930ebbaa4`), installed
in place. Three launches, one sequence each, driver
`scripts/bench-d3d12-queues.sh --campaign capture` of that commit.

| Sequence                  | Steps, by receipt index                                                  | COPY create            | Device                                                                             |
| ------------------------- | ------------------------------------------------------------------------ | ---------------------- | ---------------------------------------------------------------------------------- |
| `capture-backend`         | 0 init through `backend`, 1 COMPUTE, 2 release step 1, 3 COPY            | created                | not removed                                                                        |
| `capture-selftest`        | 0 init through `selftest`, 1 COMPUTE, 2 release step 1, 3 COPY           | created                | not removed                                                                        |
| `capture-selftest-direct` | 0 init through `selftest`, 1 DIRECT, 2 COMPUTE, 3 release step 2, 4 COPY | `0x887A0005` (removed) | removed after step 3, the COMPUTE release: `0x887A0006` (`DXGI_ERROR_DEVICE_HUNG`) |

Every init reached its stage with HRESULT 0, and every DIRECT and COMPUTE
create returned 0. The local segment's usage stayed between 17.7 and 19.4 MiB
of a 3801 MiB budget in every step, the hung launch included.

Verifier replay:

```text
$ python3 scripts/verify-d3d12-queues.py --campaign capture --hardware xbox-series-s bench/results/2026-12-01-d3d12-queue-capture
CLASSIFICATION=inconclusive (capture-selftest-direct: device removed after step 3 (release compute, 0x887a0006), before the COPY create)
```

## The aborted first attempt

A first attempt on the same package ran `capture-backend`, then stopped: the
Device Portal request that fetches the log before the second launch timed out
after 120 s. It is not part of the classification; the whole campaign was then
run once from the start. Its one receipt is kept in `attempt1-aborted/`, and it
is a valid record: in that launch `capture-backend` also reported
`0x887A0006` right after the COMPUTE release (step 2), and its COPY create
returned `0x887A0005`. That sequence has no extra DIRECT queue and runs no
selftest case.

## Observation and its limits

Across the four launches of this package, the device was removed twice, both
times right after a COMPUTE queue was released on the backend's device: once
in `capture-selftest-direct` (counted) and once in `capture-backend` (aborted
attempt). The same `capture-backend` sequence did not remove the device in the
counted run. The original Game capability receipt
([2026-11-29](../2026-11-29-d3d12-queue-capabilities/README.md)) also ended in
`0x887A0006`, after its COPY create returned `E_OUTOFMEMORY`. None of the
first three campaigns removed the device.

What this does not say: which step hangs the device, whether the extra DIRECT
queue matters (the aborted launch hung without one), and whether any of it
repeats. Each sequence ran once per attempt.

## Next step

A short isolating campaign on the backend's device after the selftest,
preregistered before it runs: the same direct sequence again, a DIRECT then
COPY, DIRECT and COMPUTE kept then COPY, and the DIRECT released before the
COPY ([fifth experiment](../../../docs/gguf-gpu-decode.md#fifth-experiment-what-removes-the-device-after-the-selftest)).

## Files

- `d3d12-queues-capture-<sequence>.json` and `.log`: one receipt (schema 3)
  and log slice per launch.
- `d3d12-queues-classification.json`: the classifier's verdict.
- `attempt1-aborted/`: the aborted attempt's one receipt and log slice.

Re-verify:
`python3 scripts/verify-d3d12-queues.py --campaign capture --hardware xbox-series-s .`
