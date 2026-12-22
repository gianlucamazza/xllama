# v1.16.0 Series S headline remeasure

The [release validation](../2026-12-22-v1160-series-s-release/README.md) records the package and console.
The benchmark driver ran the headline protocol with three recorded runs per row after warmup.
Decode throughput is the median across those three runs.

This package is compiled with clang-cl on Linux; the v1.15.0 package was compiled with MSVC by CI.
The app has no inference change between the two, so the compiler is the likely cause of the difference.
No run isolates it.

| Benchmark CSV                                 | v1.15.0 tok/s | v1.16.0 tok/s | Change |
| --------------------------------------------- | ------------: | ------------: | -----: |
| lfm25-230m-qad-q40-cpu-t6-eog.csv             |        129.61 |        134.99 | +4.15% |
| lfm25-350m-qad-q40-cpu-t6-eog.csv             |         99.36 |        103.92 | +4.59% |
| lfm25-1.2b-qad-q40-cpu-t6-eog.csv             |         40.37 |         41.70 | +3.29% |
| lfm25-1.2b-qad-q40-d3d12-g99-eog.csv          |         75.90 |         79.75 | +5.07% |
| qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog.csv |         26.35 |         27.47 | +4.25% |
| lfm2-2.6b-q4km-cpu-t6-eog.csv                 |         18.32 |         19.05 | +3.98% |
