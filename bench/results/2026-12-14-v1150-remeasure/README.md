# v1.15.0 Series S headline remeasure

The [release validation](../2026-12-14-v1150-series-s-release/README.md) records the package and console.
The benchmark driver ran the headline protocol with three recorded runs per row after warmup.
Decode throughput is the median across those three runs.

| Benchmark CSV                                 | Previous tok/s | v1.15.0 tok/s | Change |
| --------------------------------------------- | -------------: | ------------: | -----: |
| lfm25-230m-qad-q40-cpu-t6-eog.csv             |         129.47 |        129.61 | +0.11% |
| lfm25-350m-qad-q40-cpu-t6-eog.csv             |          99.04 |         99.36 | +0.32% |
| lfm25-1.2b-qad-q40-cpu-t6-eog.csv             |          40.31 |         40.37 | +0.15% |
| lfm25-1.2b-qad-q40-d3d12-g99-eog.csv          |          75.74 |         75.90 | +0.21% |
| qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog.csv |          25.77 |         26.35 | +2.25% |
| lfm2-2.6b-q4km-cpu-t6-eog.csv                 |          17.94 |         18.32 | +2.12% |
