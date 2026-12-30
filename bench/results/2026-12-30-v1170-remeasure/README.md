# v1.17.0 Series S headline remeasure

The [release validation](../2026-12-30-v1170-series-s-release/README.md) records the package and console.
The benchmark driver ran the headline protocol with three recorded runs per row after warmup.
Decode throughput is the median across those three runs.

| Benchmark CSV                                 | v1.16.1 tok/s | v1.17.0 tok/s | Change |
| --------------------------------------------- | ------------: | ------------: | -----: |
| lfm25-230m-qad-q40-cpu-t6-eog.csv             |        129.11 |        129.20 | +0.07% |
| lfm25-350m-qad-q40-cpu-t6-eog.csv             |         99.28 |         99.12 | -0.16% |
| lfm25-1.2b-qad-q40-cpu-t6-eog.csv             |         40.20 |         40.29 | +0.22% |
| lfm25-1.2b-qad-q40-d3d12-g99-eog.csv          |         75.62 |         75.89 | +0.36% |
| qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog.csv |         26.32 |         26.35 | +0.11% |
| lfm2-2.6b-q4km-cpu-t6-eog.csv                 |         18.28 |         18.29 | +0.05% |
