# Batch call change on the Series S: before and after

The fourth acceptance line of #1288. The packages, the measure and the bounds were
[declared on the issue](https://github.com/gianlucamazza/xllama/issues/1288#issuecomment-8161309990)
before the first install.

Four MSVC packages from CI, installed in place in this order on the project Series S (Developer Mode,
Game designation), each measured with `scripts/bench-headline-remeasure.sh`:

| Arm | Source                   | Package     | SHA-256                                                            |
| --- | ------------------------ | ----------- | ------------------------------------------------------------------ |
| A1  | `1c6101a8`, before #1291 | 1.16.0.4076 | `2d3cd3a1aeb3b30dd48c4ca0858d0bca121caba163a851c3b6ff5755a5ef7215` |
| B1  | `e361907d`, after it     | 1.16.0.4079 | `febf24fe71bf46d17c722ed6bedbbe25eb7b8e1e952f0aef3dcbe0659dff0f52` |
| A2  | `44d969a6`, before it    | 1.16.0.4081 | `2247d3f9302948b43c0594f19b7bb197a5ac62ad2bab922603b1bcf157bb8af2` |
| B2  | `0e062167`, the release  | 1.16.1.4083 | `19d799f21ecfb43a394c2fd1a2914db56cdfbb351b8ad2b2ec6d626b82639d90` |

The rows of B2 are the [release remeasure](../2026-12-28-v1161-remeasure/README.md).

## Result: pass

B is B1 and B2 pooled, A is A1 and A2 pooled, six runs a side. Ratios are B over A.

| Row                                       | Decode A | Decode B | Decode | Prefill |   TTFT | Peak WS, MB |
| ----------------------------------------- | -------: | -------: | -----: | ------: | -----: | ----------: |
| lfm2-2.6b-q4km-cpu-t6-eog                 |    17.88 |    18.29 | 1.0228 |  1.0021 | 0.9979 |        +0.0 |
| lfm25-1.2b-qad-q40-cpu-t6-eog             |    40.14 |    40.22 | 1.0020 |  1.0010 | 0.9990 |        +0.0 |
| lfm25-1.2b-qad-q40-d3d12-g99-eog          |    75.15 |    75.46 | 1.0041 |  1.0041 | 0.9958 |        -0.5 |
| lfm25-230m-qad-q40-cpu-t6-eog             |   128.41 |   129.28 | 1.0068 |  1.0047 | 0.9952 |        +0.0 |
| lfm25-350m-qad-q40-cpu-t6-eog             |    98.48 |    99.28 | 1.0081 |  1.0038 | 0.9957 |        -0.2 |
| qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog |    25.70 |    26.34 | 1.0253 |  1.0041 | 0.9958 |        +0.0 |

Every row is inside the declared bounds (decode and prefill at least 0.98, TTFT at most 1.02, peak
working set at most +32 MB). [comparison.json](comparison.json) has every figure.

- B is not slower on any row. On two rows it decodes about 2.4 % faster, far more than the
  difference between A1 and A2. This run does not say why.
- The declaration said two timed runs per row and arm. The driver records three after the warm-up,
  so each side has six, not four.
- On the release package, `validate-console.sh all` and `validate-api.sh all` exit 0, with the other
  [release gates](../2026-12-28-v1161-series-s-release/gates.tsv).
