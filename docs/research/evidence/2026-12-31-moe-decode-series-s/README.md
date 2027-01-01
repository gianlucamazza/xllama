# Series S 8B CPU decode and recovery

See the [late decode and recovery follow-up](late.md) for the combined
Linux arithmetic control and interruption during single-token decode.
The original comparisons below use the earlier controls.

## Where the vocabulary rows separate

On the [first turn of the fixed 8B conversation](../2026-12-31-moe-prefix-series-s/README.md),
the first nine vocabulary rows agree bit for bit with the [aligned Linux
control](../2026-12-31-moe-layers-series-s/README.md). At step 10 all
128000 values differ, with maximum absolute error 0.36761856. Both runs
still pick token 1049. All 44 ordered top-four selections on steps 9
and 10 agree across platforms.

The [trace comparison](differences.csv) distinguishes two effects.

- Captured rotary embedding outputs already differ at step 9. On that
  step all other recorded tensors agree. At step 10 the first differences
  are again rotary outputs. The captures omit some tensors, including
  non-contiguous views. They cannot establish equality of all cached state.
- At step 10, block 3, the router logits agree. The sigmoid probability of
  expert 12 differs. This expert ranks fourth after 26, 14 and 17 on both
  systems. Its normalized weight changes by about 7.45e-9. The unweighted
  expert outputs agree. The weighted product differs in 1819 elements
  and the residual output of block 3 differs in 188.

### One-input intervention

For the ggml CPU sigmoid, the argument to `expf` here is exactly
2.11486053466796875. On Linux, replace the exponential's float32 result
8.28843021392822265625 with the adjacent lower value 8.28842926025390625
for just this input. Delegate every other call to the original library.
The replacement fired once per ten-step run. It changes the probability
from 0.107660815 to 0.10766083. With this intervention all ten output
rows match Xbox bit for bit. Only [rotary outputs](intervention.csv)
still differ in the capture. The single change suffices for this trace.
This experiment does not identify which math implementation ran on Xbox.

### Wider exponential control

Separately, interpose the following function on Linux for every dynamically
resolved `expf` call. Compile it as a shared library with GCC
`-shared -fPIC -O2 -fno-builtin -lm` and load it with `LD_PRELOAD` only
for the test process.

```c
#include <math.h>
float expf(float x) { return (float) exp((double)x); }
```

All three ten-step traces match the single-input intervention byte for
byte. In the free two-turn resident run without capture, the exact output
prefix grows from 9 to 57 rows. The first mismatch moves to turn 1 step 58.
In [free generation](prefix.csv) the first greedy disagreement is at turn 2
step 83 (Linux 1746, Xbox 3584). Stop the comparison there because the
next inputs differ. The original aligned control preserved all greedy IDs.
This control changes the host arithmetic for diagnosis only. It leaves
the shipped math libraries and provider unchanged.

## Recovery during prefill

In [one process](recover-8b.txt) the manual probe requested Stop with two
slots and then injected a low quota with 512 slots. Both injections ran
on CPU poll 350 after expert reads. Both returned 2 from `llama_process`,
drained and retired the job. Stop also rejected a late read without
changing its destination. The measured intervals
from injection through release were 73 ms and 120 ms respectively. These
are single observations including teardown. The third open verified the
file again and generated 124901, 207 and 597 with two slots.

The quota override exercised the budget check without exhausting system
memory. Neither case involved an external UI event, OS pressure, suspend,
a delayed outstanding read or reuse of the interrupted context. Reader
bytes are logical. Memory samples do not bound peak usage.

## Reproduction

- Series S, manual UWP package 1.17.0.4148 from
  [run 52977402045](https://github.com/gianlucamazza/xllama/actions/runs/52977402045)
  at `058d8e154c185da4aca95308f6ec10bea801d257` (same tree as #1316),
  SHA-256 `9aa073620fa97b775943268f0274a49fae9c20c5074e8f6d05c3436f56166864`.
  Follow the [8B procedure](../../../../bench/moe-streaming/windows-reader/README.md#8b-decode-and-recovery).
  The [two-slot](decode-8b-2.txt) and [512-slot](decode-8b-512.txt)
  traces were byte identical. Both reproduced the corresponding first ten
  vocabulary rows from build 4138. All three profiles returned PASS with
  a done marker, exit log and stopped process. For recovery the poller
  missed the marker on exit. A second fetch found it and confirmed the
  same receipt before cleanup.
- Linux used the same aligned libraries, settings and fixture as the
  first-prefill controls above. Enable `LayerTrace::decode` and use the
  [same callback](../../../../bench/moe-streaming/windows-reader/layer-trace.h)
  for ten greedy steps. The resident and both streamed arms agree within
  each control. The baseline reproduces the previous ten uninstrumented
  Linux rows.
- The raw traces stay outside Git. With Python 3.11+ and NumPy, regenerate
  all tables from the [hashed files](SHA256SUMS). Indices start at one
  within each step. The tables include every captured difference, all
  rankings and all output rows. Integer rankings report mismatch counts
  and ordered top four IDs.

```bash
sha256sum -c SHA256SUMS
python3 compare.py linux.bin xbox.bin > differences.csv
python3 compare.py adjust.bin xbox.bin > intervention.csv
python3 prefix.py wide.f32 xbox.f32 > prefix.csv
```
