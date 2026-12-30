# v1.16.1 Series S headline remeasure

The [release validation](../2026-12-28-v1161-series-s-release/README.md) records the package and console.
The benchmark driver ran the headline protocol with three recorded runs per row after warmup.
Decode throughput is the median across those three runs.

This package is compiled by CI with MSVC; the v1.16.0 package was compiled with clang-cl on Linux.
That is the likely cause of the lower figures: against v1.15.0, the last MSVC release, the rows are
within about 1 %. The [comparison of the two MSVC builds](../2026-12-28-batch-ext-series-s/README.md)
around the one code change of this release shows no loss.

| Benchmark CSV                                 | v1.16.0 tok/s | v1.16.1 tok/s | Change |
| --------------------------------------------- | ------------: | ------------: | -----: |
| lfm25-230m-qad-q40-cpu-t6-eog.csv             |        134.99 |        129.11 | -4.36% |
| lfm25-350m-qad-q40-cpu-t6-eog.csv             |        103.92 |         99.28 | -4.46% |
| lfm25-1.2b-qad-q40-cpu-t6-eog.csv             |         41.70 |         40.20 | -3.60% |
| lfm25-1.2b-qad-q40-d3d12-g99-eog.csv          |         79.75 |         75.62 | -5.18% |
| qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog.csv |         27.47 |         26.32 | -4.19% |
| lfm2-2.6b-q4km-cpu-t6-eog.csv                 |         19.05 |         18.28 | -4.04% |
