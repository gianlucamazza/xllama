# v1.18.0 Series S headline remeasure

The [release validation](../2027-01-02-v1180-series-s-release/README.md) records the package and console.
The benchmark driver ran the headline protocol with three recorded runs per row after warmup.
Decode throughput is the median across those three runs.

| Benchmark CSV                                 | v1.17.0 tok/s | v1.18.0 tok/s | Change |
| --------------------------------------------- | ------------: | ------------: | -----: |
| lfm25-230m-qad-q40-cpu-t6-eog.csv             |        129.20 |        129.01 | -0.15% |
| lfm25-350m-qad-q40-cpu-t6-eog.csv             |         99.12 |         99.22 | +0.10% |
| lfm25-1.2b-qad-q40-cpu-t6-eog.csv             |         40.29 |         40.23 | -0.15% |
| lfm25-1.2b-qad-q40-d3d12-g99-eog.csv          |         75.89 |         76.03 | +0.18% |
| qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog.csv |         26.35 |         25.82 | -2.01% |
| lfm2-2.6b-q4km-cpu-t6-eog.csv                 |         18.29 |         17.96 | -1.80% |

The two Q4_K_M rows are about 2% slower than on v1.17.0, in all three runs of
each. Both are back at their v1.13.0 and v1.14.0 medians (25.85 and 25.77 tok/s
for the coder, 18.00 and 17.94 tok/s for LFM2 2.6B). The cause was not
investigated. The Q4_0 rows did not move.
