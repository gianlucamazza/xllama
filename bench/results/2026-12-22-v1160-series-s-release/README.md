# v1.16.0 Series S release validation

Xbox Series S in Developer Mode installed package 1.16.0.1, built from source `b9197194bb0189f05b8f14ffae90853a6b12f76b`.
The package was compiled on Linux with clang-cl, not by CI, so it has no build attestation
([Linux build](../../../docs/crossbuild-console.md)). The build script was `scripts/crossbuild-uwp.sh`
at `264e049d`, which adds the pinned ORT and GenAI DLLs and the check for local paths.
The [package hashes](SHA256SUMS), [console identity](os-info.json), [gate outcomes](gates.tsv) and
[validation summary](release-validation.json) record the binding.
The D3D12 [selftest](d3d12-selftest.csv) returned the [Game throughput verdict](d3d12-selftest.log).
The D3D12 [fault receipt](d3d12-fault.json) and [verdict](d3d12-fault.log) cover timeout and recovery.
`host-framing` covers the `Host` check (#1273): the console address answers 200, an unknown name 403,
and a missing, repeated or malformed header 400.
Package 1.16.0.0 passed the same gates earlier that day. It was not published, because its executable
contained source paths of the build machine; 1.16.0.1 is the same source without them.
Both in-place updates preserved the LocalState listing, and the owner files were identical by sha256
before and after.
The console acceptance of the stalled-download retry (#1192) needs the network cut by hand and is not part of this run.
See the [headline remeasure](../2026-12-22-v1160-remeasure/README.md).
