# v1.14.0 Series S headline remeasure

The [release validation](../2026-12-12-v1140-series-s-release/README.md) records the package and console.
The benchmark driver ran the headline protocol with three recorded runs per row after warmup.
Decode throughput is the median across those three runs.

| Benchmark CSV                                 | Previous tok/s | v1.14.0 tok/s | Change |
| --------------------------------------------- | -------------: | ------------: | -----: |
| lfm25-230m-qad-q40-cpu-t6-eog.csv             |         128.92 |        129.47 | +0.43% |
| lfm25-350m-qad-q40-cpu-t6-eog.csv             |          98.92 |         99.04 | +0.12% |
| lfm25-1.2b-qad-q40-cpu-t6-eog.csv             |          40.28 |         40.31 | +0.07% |
| lfm25-1.2b-qad-q40-d3d12-g99-eog.csv          |          75.02 |         75.74 | +0.96% |
| qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog.csv |          25.85 |         25.77 | -0.31% |
| lfm2-2.6b-q4km-cpu-t6-eog.csv                 |          18.00 |         17.94 | -0.33% |
