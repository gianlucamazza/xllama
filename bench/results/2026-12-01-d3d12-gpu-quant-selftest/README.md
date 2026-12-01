# 2026-12-01 GPU q8 activation quantize: Series S selftest of #1033

This is the first hardware run of the opt-in GPU q8 quantize (ADR 0017, #753) wired into the d3d12 backend by #1033. It is checked as ADR 0017 requires: the selftest rows that compare the GPU-written q8 bytes with the host twin. It also checks that the default path is unchanged.

## Run 1

- **Device:** Xbox Series S, Game designation (`app_memory_limit_mb=5120`).
- **Package:** `GianlucaMazza.xllama_1.12.0.3361_x64__pj67f1fcj4n14`, CI `build-uwp` run 46699278939, built from #1033's head `50533382`. MSIX SHA-256 `df32ac1942efd826589c0ccb0074cc839787ed5a3b2d59e327500cf259e8cd54`. Installed in place.
- **When:** 2026-12-01, 17:13 to 17:16 UTC.
- **Order:** the knob-off run first, then `d3d12-gpu-quant.txt` = `1`. The knob file was removed afterwards and the app left running.

```bash
./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --out selftest-off.csv
# LocalState\d3d12-gpu-quant.txt = 1
./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --require-gpu-quant --out selftest-on.csv
```

| Run      | Verifier                                                          | Result                                                                                                                                                                                    |
| -------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Knob off | `GATE=PASS`, 24 cases                                             | The default path is unchanged                                                                                                                                                             |
| Knob on  | `GATE=FAIL (('q4_0', 8192, 2048, 1): packed_gbs 81.74 below 100)` | `quant_q8_0`, `quant_q8_K` and `quant_q8_K_staged` are **byte-identical to the host twin** (`rel_err` 0, `ok=1`, `d3d12_ran=1`). The log shows `gpu_quant=1` and 135 quantize dispatches. |

The failed gate is the decode throughput floor. With the knob on, every matmul's submission also held its quantize dispatch and the barrier after it, so the submission's GPU time no longer measures the GEMV alone.

## Finding: what one quantize dispatch costs

This is the GPU time per selftest case, knob on minus knob off, from the two CSVs. Each case is one submission. Decode cases have one column.

| Activation                    | Decode (1 column)                    | 7 columns         | 512 columns       |
| ----------------------------- | ------------------------------------ | ----------------- | ----------------- |
| q8_0 (Q4_0 weights)           | +35.9 µs (K 2048), +49.3 µs (K 8192) | +41.3 µs          | +114.3 µs         |
| q8_K (K-quant and IQ weights) | +7.1 to +12.1 µs                     | +11.7 to +12.5 µs | +64.6 to +74.2 µs |

The CPU quantize these dispatches replace costs, per call, from the committed phase lines (`quant_ms / submissions`):

- **Decode:** about 1.4 µs for LFM2.5-1.2B (q8_0, 0.10 ms over 72 submissions, [shared-submission](../2026-11-30-d3d12-shared-submission/README.md)) and about 15 µs for Coder-3B (q8_K, 3.25 ms over 218, [v1.8.0 receipts](../2026-11-23-v180-series-s-release/README.md)).
- **A 247 to 512-token prefill ubatch:** about 0.37 ms (LFM2.5-1.2B) and about 3.0 ms (Coder-3B), same receipts.

Reading:

- **Decode:** a GPU quantize dispatch costs more than the CPU quantize it replaces for q8_0 (about 25 to 35×), and about the same for q8_K. While the quantize does not let a batch drop its flush, moving decode to the GPU is a regression.
- **Prefill:** the GPU quantize costs a fraction of the CPU one (0.07 to 0.11 ms against 0.37 to 3.0 ms per call).
- **The q8_0 kernel:** it costs 3 to 4 times the q8_K one at one column. It runs one thread per pair of blocks, so a decode column of K = 2048 is 32 threads, each carrying two blocks' serial division, conversion and 64 loads. A layout with one lane per element would shorten that chain; not attempted here.

These are differences of single selftest runs, not a paired measurement. The end-to-end effect on time to first token is not measured.

## Change made after run 1, and preregistration of run 2

This change was made **after** seeing run 1, and is stated as such. With the knob on, #1033 quantizes on the GPU only for **prefill batches** (more than one column, `d3d12_gpu_quant_applies`). Decode keeps the CPU quantize. No verifier rule, floor or tolerance changes.

Prediction for run 2, written before it runs. Same device and designation, a package built from #1033's head with that change, the same two commands:

1. Knob off: `GATE=PASS`, 24 cases.
2. Knob on with `--require-gpu-quant`: `GATE=PASS`. That means every decode floor met, because decode cases no longer contain a quantize dispatch, and the three `quant_*` rows (3 columns, so on the GPU path) byte-identical to the twin.
3. Knob on: every decode row's (`ncols` = 1) `gpu_ms` within ±10 % of the same row in the knob-off run, because those submissions are the same as without the knob.

Run 2 fails if any of these does not hold. A failure is recorded here; it does not change the prediction.

## Run 2: all three predictions hold

- **Device:** Xbox Series S, Game designation.
- **Package:** `GianlucaMazza.xllama_1.12.0.3370_x64__pj67f1fcj4n14`, CI `build-uwp` run 46701945530, built from #1033's head `edb35c47` (GPU quantize for prefill batches only). MSIX SHA-256 `8300fa5552f6f7e758c58069290338209743a2ca1cb31cc367408a18fb166111`. Installed in place over 3361.
- **When:** 2026-12-01, 17:28 to 17:31 UTC. Same two commands as run 1.

| Prediction                                                                      | Result                                                                                                                              | Verdict |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ------- |
| 1. Knob off: `GATE=PASS`, 24 cases                                              | `GATE=PASS`, 24 cases                                                                                                               | holds   |
| 2. Knob on: `GATE=PASS`, decode floors met, three `quant_*` rows byte-identical | `GATE=PASS`, 27 cases, every floor met. `quant_q8_0`, `quant_q8_K` and `quant_q8_K_staged` have `rel_err` 0, `ok=1`, `d3d12_ran=1`. | holds   |
| 3. Every decode row's `gpu_ms` within ±10 % of the knob-off run                 | All 11 rows with `ncols` = 1 are between 0.938× (`q6_k` 2048×11008) and 1.043× (`q4_0` 8192×2048)                                   | holds   |

The log shows `gpu_quant=1` and 69 quantize dispatches, against 135 in run 1: the decode cases no longer quantize on the GPU.

## Files

- `selftest-off.csv`, `selftest-off.log`, `selftest-off.capabilities.json`: the knob-off run.
- `selftest-on.csv`, `selftest-on.log`: the knob-on run.
- `run2-*`: the same files for run 2.

Replay:

```bash
python3 scripts/verify-d3d12-selftest.py selftest-off.csv --hardware xbox-series-s --run-log selftest-off.log --capabilities selftest-off.capabilities.json
python3 scripts/verify-d3d12-selftest.py selftest-on.csv --hardware xbox-series-s --run-log selftest-on.log --require-gpu-quant
```
