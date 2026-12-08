# 2026-12-08 raw D3D12 shader model, Series S Game

The console check of E9 ([report](../../../docs/research/gpu-acceleration-report.md#experiment-backlog), #1131, PR #1135). Receipts up to schema 3 record `shader_model_through_6_4`, the runtime's `HighestShaderModel` capped at 6.4, so whether the Series S runtime reports more was unrecorded. Schema 4 adds `shader_model_highest`, the value the query returned, not clamped.

Package: `xllama_1.12.0.3665_x64.msix`, the `xllama-appx` artifact of CI `build-uwp` run 47786882853 on `97d1799c` (PR #1135 head), SHA-256
`4277ddf5f4d30fed305146160616a1d6f280ca52974b8844d17c28e8c0ee46fb`, installed in place. Xbox Series S, Game designation (`app_memory_limit_mb=5120`), no knob files. Harness: `main` at `c2c78fba`; verifier: the PR's `scripts/verify-d3d12-selftest.py` (schema 4).

```bash
./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --out game-1.12.0.3665.csv
python3 scripts/verify-d3d12-selftest.py game-1.12.0.3665.csv --hardware xbox-series-s \
  --run-log game-1.12.0.3665.log --capabilities game-1.12.0.3665.capabilities.json
```

| Check                      | Result                |
| -------------------------- | --------------------- |
| Selftest                   | `GATE=PASS`, 24 cases |
| Receipt schema             | 4                     |
| `shader_model_highest`     | `6.4`                 |
| `shader_model_through_6_4` | `6.4`                 |

One run. Under Game the runtime reports 6.4 itself: the 6.4 cap hid nothing, and no shader model 6.5+ target is available to this device. App is not measured here; it needs the owner to switch the designation.

The console was restored afterwards: owner files identical by SHA-256, the LocalState listing identical, the main package 1.12.0.3668 installed in place, `/health` ok.
