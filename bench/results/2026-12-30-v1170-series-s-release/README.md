# v1.17.0 Series S release validation

Xbox Series S in Developer Mode installed the [attested package 1.17.0.4093](https://github.com/gianlucamazza/xllama/actions/runs/52705289907)
from source `c7d33a192b8952d8c9e21cac8e6838d5aa090341`. The [package hashes](SHA256SUMS),
[console identity](os-info.json), [gate outcomes](gates.tsv) and
[validation summary](release-validation.json) record the binding.
The D3D12 verifier reported `GATE=PASS` for the Game designation using the [selftest CSV](d3d12-selftest.csv) and [run log](d3d12-selftest.log).
The D3D12 [fault receipt](d3d12-fault.json) and [verdict](d3d12-fault.log) cover timeout and recovery.
The update preserved the LocalState listing. The user files matched their original SHA-256 digests after validation.
The app was running at the end of the campaign. See the [headline remeasure](../2026-12-30-v1170-remeasure/README.md).

Replay the throughput check from this directory.

```bash
python3 ../../../scripts/verify-d3d12-selftest.py d3d12-selftest.csv --run-log d3d12-selftest.log --hardware xbox-series-s
```
