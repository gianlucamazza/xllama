# E3 paired campaign of the rebuilt four-column Q4_0 kernel (#778), manifest

Experiment E3 of the [GPU acceleration report](../../gpu-acceleration-report.md): the unchanged [#313 campaign](../../../gguf-gpu-decode.md#preregistered-313-experiment--2026-11-07) for the four-column Q4_0 prefill kernel that #779 rebuilt (`d3d12-prefill-columns.txt` = `4`, opt-in and off). [`manifest.json`](manifest.json) freezes the models, prompts, arms, order, settings, prerequisites, analysis and the conditions that make a run invalid. It is merged before any campaign arm runs. Results are added below it, and the design is not edited afterwards.

**Status: NOT_RUN.** The kernel stays off by default.

## What is the same as the 2026-11-16 campaign

The cells, margins, pair count, order, bootstrap and per-cell rule of the [2026-11-16 campaign](../2026-11-16-c4-performance/README.md), which used the first four-column kernel and failed on LFM2.5-1.2B:

| Cell                  | Model file                              | Prompt                           | Gates                       |
| --------------------- | --------------------------------------- | -------------------------------- | --------------------------- |
| LFM2.5-1.2B, short    | `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf`    | `bench/prompts/short-32.txt`     | decode, TTFT, peak          |
| LFM2.5-1.2B, standard | same                                    | `bench/prompts/standard-512.txt` | prefill, decode, TTFT, peak |
| LFM2.5-1.2B, long     | same                                    | `bench/prompts/long-1k.txt`      | prefill, decode, TTFT, peak |
| Coder-3B, short       | `Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf` | `short-32`                       | decode, TTFT, peak          |
| Coder-3B, standard    | same                                    | `standard-512`                   | prefill, decode, TTFT, peak |
| Coder-3B, long        | same                                    | `long-1k`                        | prefill, decode, TTFT, peak |

- **Arms.** A: no `d3d12-prefill-columns.txt`. B: the file holds `4`. Same package, same console, nothing else differs.
- **Order.** 20 pairs per cell, AB for odd pairs and BA for even ones. Each arm is one `bench-xbox-ort.sh --runs 2` call: run 1 is a dropped warmup, run 2 the recorded row.
- **Settings.** `--hardware xbox-series-s --threads 6 --gpu-layers 99 --n-predict 128 --max-length 0 --ignore-eog`, `n_ctx` 2048 (the default; no `--ctx`), `n_ubatch` 512.
- **Margins** (B over A, judged on the 95 % interval bound): prefill at least 1.10 on the standard and long prompts, decode at least 0.97, TTFT at most 1.05 on every prompt, sampled peak working set at most +32 MiB. Median paired ratio (delta for peak), paired percentile bootstrap, 10,000 resamples, seed 20261107. A cell passes only if all its gates pass; the campaign passes only if all six cells pass.

Coder-3B stays in because the same knob also switches the Q4_K and Q6_K four-column kernels on: a default change would reach every K-quant model on the GPU. It is research only and withdrawn from the catalogue, so the slot uploads the frozen file when the console lacks it and removes it afterwards.

## What is new

- **Bench protocol 2.** Rows recorded since #872 carry `-proto2` in `host`, so the frozen host tag is `xbox-series-s-declared-t6-g99-noeog-proto2`. `scripts/paired-bench-summary.py --gates` accepts that tag or the protocol 1 one, never both in one cell. Device prompt token counts are lower than in 2026-11-16 and are reported, not frozen.
- **Arm checks.** Besides `prefill_columns=1` / `=4` and the four-column dispatch count, both arms must log `bias_add=0`, `rope=0`, `gpu_quant=0` and `dispatch_timing=0`, and neither may log `four-column prefill unavailable`, `submission unresolved`, `device removed` or `backend disabled`.
- **Retries.** `--retries 2` reruns only an arm whose harness call failed before writing a row (a Device Portal upload time-out). A measured arm is never rerun.
- **Prerequisites on the exact package.** The package is the CI `xllama-appx` of a `main` commit that contains #779, at or above revision 3641, installed in place or already installed. Since the [2026-12-01 control](../2026-12-01-adr0010-control-c4-q4_0/README.md) ran on 1.12.0.3230, the D3D12 sources have changed in 47 files (E1 among them). So the slot first reruns, on the campaign package:
  - gate A: `bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --require-prefill-columns` with the knob at `4`;
  - the identity control: that control's `verify.py`, prompts `t01`–`t16` on LFM2.5-1.2B, every per-position dump byte-identical to the [2026-11-30 single-column hashes](../2026-11-30-adr0010-control-lfm25-1.2b-rerun/dump-hashes.json).

  - the mandatory Coder-3B identity control ([final preregistration addendum](https://github.com/gianlucamazza/xllama/issues/778#issuecomment-7374927896)): run `u01`–`u16` from the [2026-11-16 control](../2026-11-16-adr0010-control-c4/README.md) once with C4 off and once at `4`. Check the expected kernel in each log and validate each full dump against its sidecar (`positions × vocab × 4` bytes) before hashing. Every per-position output must be byte-identical across the two runs. Keep the four Q4_K/Q6_K DXIL comparisons in the receipt as provenance only; matching DXIL cannot substitute for this check because the host binding and dispatch changed.

  If any prerequisite fails, stop before the first campaign arm, keep the knob off and report the result on #778. Allow about 4.1 h for the slot (1 h for prerequisites and 3.1 h for measurements).

- **Submission length.** The 2026-12-01 checkpoint asks the campaign to record the longest GPU submission against the 5 s `kSubmissionWaitLimit`. The backend logs only the per-phase sum, so each arm's measured `d3d12-phase phase=prefill` line is kept (`pair<N>-<arm>-app.log`) and its `exec_wait_ms` reported as an upper bound. It is not a gate.

## Invalid runs

A run is INVALID, not FAIL, when the package does not qualify or changes mid-run, a model file has the wrong size or hash, another D3D12 knob is present or the app is not Game, the idle gate fails before a cell, a cell has fewer than 20 complete pairs, a row's settings differ from the frozen ones (the summary exits 2), or the owner's LocalState files differ before and after the slot. The full list is `invalid_if` in the manifest.

## Decision

Only PASS on all six cells allows proposing `d3d12-prefill-columns.txt` = `4` as the default, in a separate pull request that also updates [gguf-gpu-decode.md](../../../gguf-gpu-decode.md) and [model-matrix.md](../../../model-matrix.md). FAIL, INCONCLUSIVE or INVALID keep the knob off, and the result is published either way.

## Commands

Run the following only after the wrapper has recorded a pass for all prerequisites on the exact campaign package.

```bash
source ~/.config/xllama/xbox-env
C=bench/results/<run date>-e3-c4-q4_0-paired/cells
for model in lfm25-1.2b-instruct qwen25-coder-3b; do
  for prompt in short-32 standard-512 long-1k; do
    scripts/bench-paired-knob.sh --model "$model" --prompt "bench/prompts/$prompt.txt" --pairs 20 \
      --knob d3d12-prefill-columns.txt --value 4 --out-dir "$C/$model/$prompt" --retries 2 --save-arm-logs \
      --expect-a 'prefill_columns=1' --forbid-a 'prefill_columns=4' --forbid-a ' [1-9][0-9]* c4 dispatches' \
      --expect-b 'prefill_columns=4' --expect-b ' [1-9][0-9]* c4 dispatches' --forbid-b 'prefill_columns=1' \
      --expect-a 'bias_add=0' --expect-a 'rope=0' --expect-a 'gpu_quant=0' --expect-a 'dispatch_timing=0' \
      --expect-b 'bias_add=0' --expect-b 'rope=0' --expect-b 'gpu_quant=0' --expect-b 'dispatch_timing=0' \
      --forbid-a 'four-column prefill unavailable|submission unresolved|device removed|backend disabled' \
      --forbid-b 'four-column prefill unavailable|submission unresolved|device removed|backend disabled' \
      --hardware xbox-series-s --threads 6 --gpu-layers 99 --n-predict 128 --max-length 0 --ignore-eog \
      --timeout 600
  done
done
for cell in "$C"/*/*/; do
  gates=prefill,decode,ttft,peak; [[ "$cell" == */short-32/ ]] && gates=decode,ttft,peak
  python3 scripts/paired-bench-summary.py "$cell" --gates "$gates" --json-out "$cell/verdict.json"
done
```

The slot that wraps these steps (package check, owner-file walk, prerequisites, idle gate, LocalState restore) is kept outside the repository; its log and receipt go into the results directory with the cells.

## Results

Not run.
