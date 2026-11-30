# 2026-11-30 shared D3D12 submission path: base against candidate on Series S

The check preregistered in
[docs/gguf-gpu-decode.md](../../../docs/gguf-gpu-decode.md) ("Preregistered
check of the shared submission path"), run once, as written. It asks whether
moving the GGML backend's submission code into `D3d12Transfer` and onto the
shared `d3d12c::Submission` changes what a decode costs
([#714](https://github.com/gianlucamazza/xllama/issues/714)).

**Result: PASS.**

## Arms and packages

A is the base, `main` at `9fa18e2b` (before `D3d12Transfer`). B is the
candidate, `985ed2d3` (the backend on `Submission`). Four MSVC CI packages
(`xllama-appx`, `build-uwp` manual runs), installed in place in this order on
one Xbox Series S under the Game designation (`app_memory_limit_mb=5120`):

| Arm | Package                       | Commit     | CI run      | SHA-256                                                            |
| --- | ----------------------------- | ---------- | ----------- | ------------------------------------------------------------------ |
| A1  | `xllama_1.12.0.2942_x64.msix` | `9fa18e2b` | 46447877972 | `cd7fc761a8e353132f20fc50e760317d5bfe1778a751aa9b8aeeb850c6013411` |
| B1  | `xllama_1.12.0.2943_x64.msix` | `985ed2d3` | 46447912108 | `88eaf900914293e8268f061c320616f247768f13deeeb548455d0a66593fa0b0` |
| B2  | `xllama_1.12.0.2944_x64.msix` | `985ed2d3` | 46447951789 | `839be393fffefca59756b48d586e55a783d5533a623a91528fa694bdf56dcec7` |
| A2  | `xllama_1.12.0.2945_x64.msix` | `9fa18e2b` | 46448006106 | `cc8c9da2736036766d006c43d5693ec5f62f12d6ec67904ad61b1b5cf8134ffc` |

On each package, in this order:

```bash
./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --out selftest-<arm>.csv
# bench_greedy.txt = 1
./scripts/bench-xbox-ort.sh lfm25-1.2b-instruct --gpu-layers 99 --ignore-eog \
  --hardware xbox-series-s --out bench-<arm>.csv
```

The model is the catalogue LFM2.5-1.2B Instruct QAD Q4_0. Run 1 of each bench
is warm-up; runs 2–4 are recorded (277 prompt tokens, 512 generated).

## Result

| Gate                               | Base (A1, A2) | Candidate (B1, B2) | Candidate / base | Rule        | Verdict |
| ---------------------------------- | ------------- | ------------------ | ---------------- | ----------- | ------- |
| Selftest                           | PASS, PASS    | PASS, PASS         |                  | `GATE=PASS` | pass    |
| Decode tok/s, mean of 6            | 74.80         | 75.23              | 1.006            | 0.98–1.02   | pass    |
| Prefill tok/s, mean of 6           | 254.37        | 255.62             | 1.005            | 0.98–1.02   | pass    |
| Time to first token ms, mean of 6  | 1089.7        | 1084.3             | 0.995            | 0.98–1.02   | pass    |
| Decode submissions / dispatches    | 36864 / 48128 | 36864 / 48128      | identical        | identical   | pass    |
| Prefill submissions / dispatches   | 72 / 94       | 72 / 94            | identical        | identical   | pass    |
| Overhead per decode submission, µs | 48.68, 47.82  | 48.81, 47.66       | 0.9996 (−0.04 %) | see below   | pass    |

Overhead per submission is `(record_ms + exec_wait_ms − gpu_ms) / submissions`
of the decode phase line of each recorded run (`decode-phases-<arm>.txt`),
averaged per package. The base mean is 48.25 µs and the candidate mean
48.23 µs. The rule fails a candidate that is above the base by more than 2 %
and by more than the difference between the two base packages, which is
0.86 µs here. The candidate is 0.02 µs below the base.

Peak working set is 861 MiB in every recorded run but one (862, B2 run 2).

## Limits

- Three recorded runs per package, six per arm. The intervals of the two arms
  overlap on every metric; this shows no difference at this resolution, not
  that none exists below it.
- No idle gate was applied before each bench and no power, ambient or thermal
  data was taken.
- The rows carry the `-proto2` host tag: they are not comparable with rows
  recorded before the bench tokenised its template with special tokens.
- These rows are not headline figures and are not selected by
  `bench/benchmark-summary.json`.

## Files

- `bench-<arm>.csv`: the bench rows as the driver wrote them.
- `selftest-<arm>.csv`: the selftest rows.
- `decode-phases-<arm>.txt`: the `d3d12-phase phase=decode` log lines of the
  three recorded runs.
