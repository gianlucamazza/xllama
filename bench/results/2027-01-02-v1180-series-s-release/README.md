# v1.18.0 Series S release validation

Xbox Series S in Developer Mode installed the [attested package 1.18.0.4184](https://github.com/gianlucamazza/xllama/actions/runs/53268749565)
from source `f6277103aaf15c329bd7cd1e3c6650a978d390af`. The [package hashes](SHA256SUMS),
[console identity](os-info.json), [gate outcomes](gates.tsv) and
[validation summary](release-validation.json) record the binding.
The D3D12 [selftest](d3d12-selftest.csv) returned the [Game throughput verdict](d3d12-selftest.log).
The D3D12 [fault receipt](d3d12-fault.json) and [verdict](d3d12-fault.log) cover timeout and recovery.
The update preserved the LocalState listing. The user files matched their original SHA-256 digests after validation.
The app was running at the end of the campaign. See the [headline remeasure](../2027-01-02-v1180-remeasure/README.md).
