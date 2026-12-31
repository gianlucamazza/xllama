# LFM2.5-8B-A1B first prefill on Series S, 2026-12-31

A Linux CPU configuration reproduced **all 358 ordered expert selections**
and the complete first vocabulary row from Series S. Over the two fixed
turns the same configuration reproduced **245 of 245 greedy IDs** without
feeding the Xbox answers. Only the first nine complete rows matched
exactly. Full-logit parity remains open.

## Where the original runs separated

On the same 17-token input, the first six captured records matched. The
first difference was `model.layers.{}.conv.in_proj-0`, a Q4_K projection
before the first convolution or expert selection. Its input matched. Of
104448 outputs, 38406 differed by at most 9.537 × 10⁻⁷. The first changed
expert set appeared at layer 6, token index 7, counting both from zero.
Linux selected `4 13 27 2` and Xbox selected `4 13 27 17`.

The [activation comparison](activations.csv) preserves execution order
and duplicate names. The [route comparison](routes.csv) records the first
four indices of each descending ranking and the gap between fourth and
fifth scores. Layers 2 through 22 process 17 tokens each. Layer 23 only
processes the last token. An order change retains the same four experts.
A set change replaces at least one.

## Two Linux controls

The [matrix](matrix.csv) compares four Linux streamed runs at two slots
against one fixed Xbox trace. Both switches are local research controls.
The shipping build and all numerical thresholds are unchanged.

| Linux configuration                     | Same ordered top four | Reordered only | Set changed | First row max absolute error |
| --------------------------------------- | --------------------: | -------------: | ----------: | ---------------------------: |
| Baseline                                |                   286 |             36 |          36 |                     2.078763 |
| LLAMAFILE off                           |                   284 |             36 |          38 |                     2.084467 |
| Separate multiply and add in tiled AVX2 |                   309 |             27 |          22 |                     1.600963 |
| Both changes                            |                   358 |              0 |           0 |                            0 |

Selecting separate arithmetic in the tiled kernel alone matched the initial
projection and both first block outputs. The next recorded difference was
the router projection at layer 2. With LLAMAFILE also off, all recorded
block outputs and router logits matched. Seven individual biased scores
still differed by at most 1.491 × 10⁻⁸. The [ranked selections](matched-routes.csv)
and [final output](matched-activations.csv) were unchanged. This isolates
a pair of sufficient controls for this prefill. It does not establish a
unique cause for every later difference.

The [earlier greedy disagreement](../2026-12-31-moe-prefix-series-s/README.md)
at turn 2 step 90 disappeared with both controls. The [free generation
comparison](turns.csv) includes end tokens and uses one-based positions.
At turn 1 step 10 the maximum absolute error is 0.367619. The next
numerical check is the first differing activation at this decode step,
including the state carried forward from prefill.

## Build and verification

- [Manual MSVC build](https://github.com/gianlucamazza/xllama/actions/runs/52953249577)
  of [#1314](https://github.com/gianlucamazza/xllama/pull/1314) at
  `a95453bf5a396620b5c9946d3e8c5c96d4fcd580`, same tree as `65479086`.
  The `GianlucaMazza.xllama` 1.17.0.4143 package had SHA-256
  `8c508ad104699621d129444e6e7d285b82a97f36087f43d060d185f31fcf1a45`.
  The [two-slot](layers-8b-2.txt) and [512-slot](layers-8b-512.txt)
  launches produced identical capture files. Each had a completion
  marker, an exit log and a stopped process before cleanup. The ordinary
  unified package 1.17.0.4144 replaced the probe in place.
- Follow the [first-prefill procedure](../../../../bench/moe-streaming/windows-reader/README.md#8b-first-prefill)
  with the pinned Q4_K_M file. Each capture has 89 float32 records and 22
  int32 rankings. On both platforms the full 128000-element output matched
  the corresponding prior run without the scheduler callback. Compare
  the two-turn arrays separately, without the callback.
- Linux used the provider at `f62d0802`, llama.cpp `8642541b` with the
  optional CPU patch, GCC 16.2.1, portable AVX2, four workers and
  `GGML_CPU_DISABLE_FUSION=1`. Use a 512-token context and batch and microbatch sizes of 64.
  Disable flash attention, GPU offload, lazy loading and extra buffers. The resident and streamed arms
  used the same local harness. Each arm generated its own sequence.
- Hold Release llama.cpp libraries fixed. Use Release `libggml-cpu` built
  with `-ffp-contract=off` for C and C++. This baseline reproduced the
  prior Debug vocabulary row. Toggle `GGML_LLAMAFILE` at configure time.
  Independently, for the separate arithmetic control, replace only the
  `tiled-kernel.cpp` object in each CPU library. Compile the following
  local translation unit with the original include paths, flags and
  definitions. This selects the existing non-FMA branches of this one
  translation unit, leaving AVX2 and the other objects unchanged.

```cpp
#include "ggml-cpu/tiled/tiled-kernel.h"
#include "ggml.h"
#include <cstring>
#include <immintrin.h>
#undef __FMA__
#include "ggml-cpu/tiled/tiled-kernel.cpp"
```

The [GCC default control](gcc-activations.csv) is a separate comparison
between two Linux builds. With default contraction the first recorded
difference was the block 0 convolution. Recomputing its three-term sum
with separate float32 multiply/add or `fmaf` reproduced the two outputs
respectively. They differ in 5700 of 34816 values. See the [Linux-only
routes](gcc-routes.csv). This is a different first divergence from the
cross-platform projection above.

## Recheck the raw captures

The [digests](sha256.json) cover the complete raw files, kept outside Git.
Run [compare.py](compare.py) with Python 3.11+ and NumPy on the original
arrays. The first two inputs suffice for the baseline. Optional arguments
verify the other tables. The last two files contain every vocabulary row
from the two free turns in little-endian float32.

```bash
python3 compare.py linux.bin xbox.bin --gcc-default gcc-default.bin \
  --matrix no-llamafile.bin separate.bin both.bin --turns both.f32 xbox.f32
```
