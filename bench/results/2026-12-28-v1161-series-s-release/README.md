# v1.16.1 Series S release validation

Xbox Series S in Developer Mode installed the [attested package 1.16.1.4083](https://github.com/gianlucamazza/xllama/actions/runs/52369420288)
from source `0e062167327cb4809d5eeef4b0ab68be095593ab`. The [package hashes](SHA256SUMS),
[console identity](os-info.json), [gate outcomes](gates.tsv) and
[validation summary](release-validation.json) record the binding.
The D3D12 [selftest](d3d12-selftest.csv) returned the [Game throughput verdict](d3d12-selftest.log).
The D3D12 [fault receipt](d3d12-fault.json) and [verdict](d3d12-fault.log) cover timeout and recovery.
The gates are those of v1.16.0. The package is compiled by CI with MSVC, as the releases before v1.16.0 were.
The in-place update preserved the LocalState listing, and the owner files were identical by sha256
before and after. The app was stopped at the end, as it was before the run.
The console acceptance of the stalled-download retry (#1192) is not part of this run.
See the [headline remeasure](../2026-12-28-v1161-remeasure/README.md) and the
[before and after comparison of the batch call change](../2026-12-28-batch-ext-series-s/README.md).
