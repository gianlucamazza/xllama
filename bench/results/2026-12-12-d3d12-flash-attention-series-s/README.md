# Series S Flash Attention phase diagnostic

Refs #421 and #754. Xbox Series S ran the unified CI MSVC package
`1.13.0.3914` with the catalogue `lfm25-1.2b-instruct` model. All pairs
used `bench/prompts/long-1k.txt`, 2,048 context, microbatch 512, six CPU
threads, 99 requested GPU layers and 128 generated tokens with EOG
ignored. Bias ADD, the segment, GPU activation quantization and split
SwiGLU were enabled in every arm.

The first matched pair compares CPU Flash Attention off and on with GPU
dispatch timing off. The second keeps CPU Flash Attention on and toggles
GPU dispatch timing. A third pair compares the automatic FA setting with
forced on, with dispatch timing off. Each arm discards the first run and
records the second. The single pairs provide diagnostic attribution on
this setup.

The package and model bindings are in `inputs.sha256`. The model hash is
the catalogue pin. The phase data covers work performed inside the custom
D3D12 backend. The fence residual is execution through fence completion
minus GPU submission time. Work outside the backend includes CPU attention,
other CPU operators and scheduler overhead.

The first FA-off attempt wrote a timing row and stopped at the log check.
The check expected the upstream field spelling. The application log
records the setting as `flash attention: off`. The archived pair restarts
both arms with that application log check. The initial attempt is kept
separately from the paired results.

## Observations

| Control             | Setting A                   | Setting B                  | Prefill tok/s A → B | Decode tok/s A → B | Process peak MiB A → B |
| ------------------- | --------------------------- | -------------------------- | ------------------: | -----------------: | ---------------------: |
| CPU Flash Attention | Off                         | On                         |     207.77 → 265.54 |      53.70 → 58.45 |              968 → 862 |
| Dispatch timing     | Off, CPU Flash Attention on | On, CPU Flash Attention on |     265.56 → 265.23 |      58.40 → 55.58 |              863 → 861 |
| CPU Flash Attention | Automatic                   | Forced on                  |     265.70 → 265.86 |      57.75 → 57.98 |              861 → 862 |

GPU submission and dispatch counts match across the two CPU FA arms.
For the measured instrumented run, the D3D12 backend accounts for
3,284.3 ms of 3,608.2 ms prefill and logs 3,259.1 ms of GPU submission
time. Decode accounts for 1,676.8 ms inside the backend with 918.3 ms
of GPU submission time and a 592.6 ms fence residual. Timestamps cover
all 428 prefill dispatches and all 22,272 decode dispatches. Timing the
dispatches changes decode throughput in this diagnostic, so the
uninstrumented pair is the comparison for the CPU Flash Attention switch.

The automatic FA arm was within 0.4% of forced on for prefill and decode
in this pair. The CPU FA off/on difference therefore offers little
information about the gain available over the automatic setting. The
instrumented run identifies substantial submission-to-fence time in
decode. Direct timing of CPU attention and KV operations is still needed
before qualifying a GPU implementation under #754. The diagnostic restored
the console app state and settings.
