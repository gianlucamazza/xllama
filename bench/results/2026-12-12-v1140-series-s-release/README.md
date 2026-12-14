# v1.14.0 Series S release validation

Xbox Series S in Developer Mode installed the [attested package 1.14.0.3990](https://github.com/gianlucamazza/xllama/actions/runs/48955839603)
from source `f4787ac62ff8337b64295f45c48ead2d33ff54be`. The [package hashes](SHA256SUMS),
[console identity](os-info.json), [gate outcomes](gates.tsv) and
[validation summary](release-validation.json) record the binding.
The D3D12 [selftest](d3d12-selftest.csv) returned the [Game throughput verdict](d3d12-selftest.log).
The D3D12 [fault receipt](d3d12-fault.json) and [verdict](d3d12-fault.log) cover timeout and recovery.
The in-place update preserved the LocalState listing. The test harness restored the saved app settings and running state.
See the [headline remeasure](../2026-12-12-v1140-remeasure/README.md).
