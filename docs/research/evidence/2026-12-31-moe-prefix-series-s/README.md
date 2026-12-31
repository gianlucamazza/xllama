# First 8B turn divergence on Xbox Series S, 2026-12-31

The first different greedy choice was **turn 2, step 90** (row 187,
one-based). Both runs had consumed the same prompt and generated IDs up
to this point. Only this row changed the winning ID when Linux replayed
the entire Xbox sequence. Both free runs finished with the digit `7`.
The choice occurred inside the reasoning segment.

| Platform      | Logit for `440` (space + The) | Logit for `1672` (space + So) | Winner |
| ------------- | ----------------------------: | ----------------------------: | -----: |
| Linux Debug   |                     46.269581 |                     46.226677 |    440 |
| Xbox Series S |                     46.679588 |                     46.803703 |   1672 |

The two tokens exchanged first and second place. The gap was 0.042904
on Linux and 0.124115 on Xbox. The first row already differs numerically
(maximum absolute difference 2.078763), before the between-turn Stop.
Full-logit parity across the two platforms remains open.

## Console controls

The [manual build](https://github.com/gianlucamazza/xllama/actions/runs/52943270340)
at `7d0e16ce035b146d46de36f1c88c66a34c14ac66` matches the merged tree of
[#1312](https://github.com/gianlucamazza/xllama/pull/1312). The
`GianlucaMazza.xllama` 1.17.0.4138 MSIX had SHA-256
`b1fb2627d1fb2f03278da0466503d444b0c530358141864c2398519fabe63b62`.
Use the [fixed 8B profiles](../../../../bench/moe-streaming/windows-reader/README.md#8b-prefix-comparison)
and the same LFM2.5-8B-A1B Q4_K_M file as the [previous two-turn run](../2026-12-31-moe-turns-series-s/README.md).

| Slots | Staged read and Stop      | Direct drain and renewal      |
| ----: | ------------------------- | ----------------------------- |
|     2 | [Trace](trace-8b-2.txt)   | [Control](control-8b-2.txt)   |
|   512 | [Trace](trace-8b-512.txt) | [Control](control-8b-512.txt) |

Each receipt is from a separate launch. All four outputs have 97 and 148
generated IDs, including end tokens. The full 245 × 128000 float32 arrays
have the same [digest](sha256.json) across launches. Neither cache size nor
the between-turn read and Stop changed the result in these runs.

## Linux controls and replay

A local harness used the same llama.cpp pin, CPU patch and provider sources
at `f62d0802`, GCC 16.2.1, portable AVX2, four workers, context 512, batch
and microbatch 64. Flash attention, lazy loading, extra buffers and GPU
offload were disabled. Each incremental prompt was one batch. Feed one
token per subsequent decode and take the first maximum of the final row.

- The Debug resident and both streamed runs reproduced the [Linux IDs](../2026-12-31-moe-turns-series-s/linux-8b.json)
  and identical logits (97 and 158 tokens). The 512-slot and resident
  runs with Release llama.cpp libraries also agreed with each other,
  generating 93 and 153 tokens. Their first different choice from Debug
  was turn 1, step 89.
- Replacing just the Release `libggml-cpu` with a build using
  `-ffp-contract=off` for C and C++ reproduced the Debug logits exactly
  for both resident and 512 slots. This held with `GGML_CPU_DISABLE_FUSION`
  set to either 0 or 1. Other Linux comparisons used 1. This isolates a
  compiler sensitivity on Linux. It does not identify which Windows
  operation caused the difference.
- For [replay](replay.csv), keep the latter CPU library and feed the Xbox
  IDs after recording each Linux row, including the first end token as
  the start of the second incremental prompt. The Linux resident, 2-slot
  and 512-slot replays matched byte for byte. The first 187 rows also
  matched the free Debug run. With this fixed history, 244 of 245 winners
  agree across platforms. After row 187 the two free runs have different
  histories, so the remaining comparisons apply only to replay.

## Check the evidence

Run `python3 compare.py` here to check the four receipts, prompt IDs,
shared prefix and replay winners. The CSV records each row's maximum
absolute error and root mean square error across the vocabulary. The
large float32 files stay outside Git. With the original raw arrays,
`python3 compare.py --raw linux-replay.f32 moe-reader.f32` (Python 3.11+
and NumPy) checks sizes, hashes, finite values and maxima and recomputes
the CSV. Both arrays are in generation order without headers.

This diagnostic does not change the [host parity gate](../2026-12-30-moe-four-worker-parity/README.md).
A narrower follow-up is to compare first-row activations and expert routes
on a shared input before changing compiler flags or tolerances.
