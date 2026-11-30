# Four-column tail cases on the Series S, 2026-11-30

Step 1 of the [#779](https://github.com/gianlucamazza/xllama/pull/779) merge condition (gate A of
[#778](https://github.com/gianlucamazza/xllama/issues/778)): with `d3d12-prefill-columns.txt` = `4`, the
D3D12 backend selftest must pass the 36 four-column row/column tail cases against the CPU reference.

## Setup

- **Package:** `xllama_1.11.1.2822_x64.msix`, SHA-256
  `cba81710518355419fc19c1a8d180205356bd490c13e301d858eb7416e03aa5a`, build-uwp run 46331783484. It is built
  from c91e6932, a v1.12 integration branch (main with #779 at 81e77243, #844 and the UI fixes). The app is
  designated **Game** (`app_memory_limit_mb=5120`).
- **Knob:** `d3d12-prefill-columns.txt` = `4`, no other knob file. The run log shows `prefill_columns=4` and
  252 four-column dispatches.
- **Command:** `bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --require-prefill-columns`.

## Result

GATE=PASS on 60 distinct cases: the 24 base cases and the 36 tail cases, all `ok=1`. Replay:

```bash
python3 scripts/verify-d3d12-selftest.py selftest-c4.csv --hardware xbox-series-s \
  --run-log selftest-c4.log --capabilities selftest-c4.capabilities.json --require-prefill-columns
```

Steps 0 (default path unchanged, 0 four-column dispatches without the knob) and 2 (per-dispatch Q4_0 time at
most 0.65 times single-column) passed on package 1.11.1.2759:
[`2026-11-29-c4-q4_0-diagnostic`](../2026-11-29-c4-q4_0-diagnostic/README.md).

## Not in scope

No throughput claim. The amended ADR 0010 control and the paired #313 campaign are NOT_RUN; they decide any
change of default, and the knob stays off until they pass.
