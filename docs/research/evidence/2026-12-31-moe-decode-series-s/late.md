# Series S 8B recovery and late decode

## Recovering after interruption

On Series S, [build 4162](https://github.com/gianlucamazza/xllama/actions/runs/52991298682)
ran the [manual profiles](../../../../bench/moe-streaming/windows-reader/README.md#8b-decode-and-recovery)
with the live checks from #1321 and capture from #1322. The package source
was `8cef635d`, tree identical to `ae7b0b3c`. MSIX SHA-256
`dd9f39ccb96f4b3597112c7d2462e2ec488f4ccda0bee978d368d50c8d52113e`.

| Receipt                                                  | Stop, two slots | Simulated low quota, 512 slots | Fresh two-slot retry |
| -------------------------------------------------------- | --------------: | -----------------------------: | -------------------- |
| [Prefill](recover-8b-4162.txt)                           |           72 ms |                         119 ms | 124901 207 597       |
| [First decode after prefill](recover-decode-8b-4162.txt) |           72 ms |                         123 ms | 124901 207 597       |

Times are single observations from injection to release, including teardown.
Each profile used three opens in one process. Both interrupted graphs
returned 2 at CPU poll 350 and drained before replacement. In the decode
profile, the first greedy ID was 124901. Expert requests increased from
1233 to 1353 before each interruption. The budget check used a real
admissible sample before lowering the limit for the simulated event.
This tests fixed bounds and graph cancellation. Interactive Stop, pending
disk cancellation and actual OS pressure remain unverified.

## Why the wider exponential diverged

The [two-slot](late-8b-2-4162.txt) and [512-slot](late-8b-512-4162.txt)
captures were byte identical. All 58 vocabulary rows matched the earlier
untraced graph runs on their respective platforms. The [wider exponential](README.md#wider-exponential-control)
alone reproduced 57 Xbox output rows. At step 58 it changed the fourth
expert at block 16 from 2 to 11. All other ordered selections in the two
captured graphs agreed. The maximum absolute output difference was
0.60713577. Both systems picked 10996.

The [comparison](late.csv) shows rotary differences before the first
different attention score. At step 58, block 10, all recorded query
normalization values match. In the rotated query (`node_530`), only one
coordinate still differs after conversion to binary16. Head and component
indices below start at zero.

| Head 23, component 5     |             Float32 | Rounded to binary16 |
| ------------------------ | ------------------: | ------------------: |
| Linux, wider exponential |    -0.3697509765625 |      -0.36962890625 |
| Xbox                     | -0.3697510063648224 |     -0.369873046875 |

Only head 23 has differences in `kq-10`. For the Neox rotation at position
73, component pair 5 and 37, recomputing the two separate products and
sum or difference in float32 over all 32 heads reproduces both sets of
coordinates. Hold cosine at 0.9631392359733582. Sine 0.26900339126586914
reproduces Linux and the adjacent lower value 0.26900336146354675
reproduces Xbox. This reconstruction does not identify the Xbox math library.

For a [single-coordinate intervention](query.csv), change just this float32
query element in the Linux scheduler callback before writing the record
and continuing execution. The replacement ran once on each of the resident,
two-slot and 512-slot arms. Every output row and ordered selection then
matched. Other rotary outputs still differed. No forced value is used in
the separate arithmetic control below.

## Free generation with wider math

Keep the [aligned Linux libraries](../2026-12-31-moe-layers-series-s/README.md)
and all previous fixture settings. Interpose these functions for the test
process only. Evaluate in double precision, then round the result to
float32. Compile with `gcc -shared -fPIC -O2 -fno-builtin control.c -lm -o control.so`.
Use `LD_PRELOAD` with that library on Linux. No console code changes,
forced IDs or reference data enter this run.

```c
#include <math.h>
float expf(float x) { return (float) exp((double)x); }
float sinf(float x) { return (float) sin((double)x); }
float cosf(float x) { return (float) cos((double)x); }
void sincosf(float x, float *s, float *c) {
    *s = (float) sin((double)x);
    *c = (float) cos((double)x);
}
```

With the callback, set `LayerTrace::decode_steps` to 58 and compare the
first 56 control rows and both captured graphs. Without the callback,
generate the [same two turns](../2026-12-31-moe-prefix-series-s/README.md)
freely, exporting every vocabulary row including the end tokens.
Use the earlier Xbox two-turn arrays from build 4138 for that comparison.
Build 4162 captured only the first 58 steps.

All three Linux arms (resident, two slots and 512 slots) matched the
complete 1536-record Xbox trace byte for byte. In the independent free
runs both prompt token arrays matched, all 97 and 148 greedy IDs agreed,
and all 245 rows of 128000 float32 values matched both Xbox cache profiles
bit for bit. The common raw output hash is recorded below. A host run
with a failed library preload was discarded and repeated with the verified
library path.

All four Series S profiles returned a done marker, exit log and stopped
process before cleanup. The ordinary [4164 package](https://github.com/gianlucamazza/xllama/actions/runs/52992256945)
replaced the probe in place.

The comparison covers one fixed 8B CPU conversation. Wider math is a
diagnostic host control. It does not establish parity for the shipping
Linux build, other prompts, 24B or the hybrid GPU path.

## Recheck

Raw arrays stay outside Git. [Late capture hashes](late.sha256) include
the aligned baseline and both independent interventions. Use Python 3.11+
and NumPy with [compare.py](compare.py).

```bash
sha256sum -c late.sha256
python3 compare.py wide58.bin xbox58.bin --steps 58 > late.csv
python3 compare.py query58.bin xbox58.bin --steps 58 > query.csv
cmp math58.bin xbox58.bin
cmp math-turns.f32 xbox-turns.f32
```
