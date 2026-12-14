# Series S D3D12 Q8_0 self-test

Game-mode run on 2026-12-11 with unified package `1.13.0.3861` at
`74e28b32` ([build](https://github.com/gianlucamazza/xllama/actions/runs/48763346908),
[PR #1208](https://github.com/gianlucamazza/xllama/pull/1208)).
MSIX SHA-256: `e89516c0406598d0af5184f8be7556270d491ef37d87299d5cccf0588bc2bd02`.

All five Q8_0 rows report successful D3D12 execution and numerical checks.
Both full-size single-column rows clear the declared throughput floor.
The verifier returns `GATE=FAIL` because it applies the same floor to the
small tail fixture. The thresholds are unchanged. Model-level ADR 0010
control remains pending.
