# Series S D3D12 activation cache regression

Run on 2026-12-11 in Game mode with the unified CI package
`GianlucaMazza.xllama 1.13.0.3860` from merge `03e84aa5`
([build](https://github.com/gianlucamazza/xllama/actions/runs/48763014688)).
MSIX SHA-256: `516ecbfee7e9941d630810523dc8a87d0e396b9d7313fdae17032382db07ee3a`.

Run `scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --require-activation-cache --capabilities --out d3d12-selftest.csv` with bias ADD enabled and the segment flag disabled.
The verdict is `GATE=PASS` for all 26 cases, including all 12 cache layouts with GPU readbacks and replay after a host write. The run log records the per-layout dispatch and submission counts. Console state restoration succeeded.

This receipt covers the existing dispatch path for [PR #1207](https://github.com/gianlucamazza/xllama/pull/1207). Segment qualification is tracked in [#753](https://github.com/gianlucamazza/xllama/issues/753).
