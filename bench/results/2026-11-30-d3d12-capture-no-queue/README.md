# 2026-11-30 D3D12 capability capture without queue creation, Series S Game

The console check of [#933](https://github.com/gianlucamazza/xllama/issues/933).
Until this change the capability capture created a temporary COMPUTE and a
temporary COPY queue on the backend's device, and under the Game designation
the COPY create left the device hung
([2026-11-29 receipts](../2026-11-29-d3d12-queue-capabilities/README.md)). The
capture now creates nothing.

Package: `xllama_1.12.0.3059_x64.msix`, CI `build-uwp` run 46501874972 on
`cfc81f76` (PR #940), SHA-256
`8bd31dfedcab80996d08739bc3c43aa03010edcdc0f2f42b4b85318e75b1b940`, installed
in place. Xbox Series S, Game designation (`app_memory_limit_mb=5120`), no
knob files.

```bash
./scripts/bench-d3d12-selftest.sh --hardware xbox-series-s --capabilities --out game-1.12.0.3059.csv
python3 scripts/verify-d3d12-selftest.py game-1.12.0.3059.csv --hardware xbox-series-s \
  --run-log game-1.12.0.3059.log --capabilities game-1.12.0.3059.capabilities.json
```

| Check                        | Result                                                |
| ---------------------------- | ----------------------------------------------------- |
| Selftest                     | `GATE=PASS`, 24 cases                                 |
| Receipt schema               | 3                                                     |
| DIRECT queue (the backend's) | created, 99.75 MHz, `device_removed_reason_hresult` 0 |
| COMPUTE and COPY queues      | not in the receipt: the capture does not create them  |
| Device after the capture     | not removed; the run log has no removal line          |

One run. It shows that the capture no longer loses the device under Game. It
does not say why the platform refused the COPY queue; that is a separate
probe.
