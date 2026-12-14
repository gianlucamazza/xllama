# v1.15.0 Series S release validation

Xbox Series S in Developer Mode installed the [attested package 1.15.0.4014](https://github.com/gianlucamazza/xllama/actions/runs/49291710767)
from source `4983262af9f1605c536e7d8ba8b4c3beb05ce62b`. The [package hashes](SHA256SUMS),
[console identity](os-info.json), [gate outcomes](gates.tsv) and
[validation summary](release-validation.json) record the binding.
The D3D12 [selftest](d3d12-selftest.csv) returned the [Game throughput verdict](d3d12-selftest.log).
The D3D12 [fault receipt](d3d12-fault.json) and [verdict](d3d12-fault.log) cover timeout and recovery.
`catalog-suggestions` checks that `GET /api/catalog` carries the three `suggested_for` values and one `recommended` entry (#1254). Its first run failed in the harness, which read a `models` key; the documented key is `data`, and the rerun against the same installed package passed.
The in-place update preserved the LocalState listing. The test harness restored the saved app settings and running state, and the owner files were identical by sha256 before and after.
The console acceptance of the stalled-download retry (#1192) needs the network cut by hand and is not part of this run.
See the [headline remeasure](../2026-12-14-v1150-remeasure/README.md).
