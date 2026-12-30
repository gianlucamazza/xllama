# Isolated Windows Reader verification

This review harness for [#481](https://github.com/gianlucamazza/xllama/issues/481)
uses [Vetax's MIT-licensed candidate](https://github.com/vetax-by/xllama/commit/4e7e71ba970cb810f0d9f3ba54c57a5515e184f5).
The [workflow](../../../.github/workflows/moe-reader-proof.yml) stages the original
adapter, header, staged core, desktop smoke test and license under
`build/reader-candidate`. The cache interface and ggml headers come from xllama.
No application project, package, customer model or console credentials are involved.

The workflow also compiles a separate WindowsStore static library using SDK 22621. The translation unit rejects the desktop API partition at preprocessing
time. This checks compilation only. It does not link, package or run xllama.

## Coverage

- `contributor-smoke` runs the contributor's original three-byte test.
- `reader-lifetime` uses a temporary disk file for held identity, an offset read,
  denial of write and delete access, independent control lifetime and final release.
- The same executable exercises the private WindowsIo adapter and staged core
  on a local byte pipe. The test substitutes a successful identity check because
  the pipe has no disk identity. An empty pipe makes the overlapped read wait
  for data. Stop follows submission. The test requires an aborted terminal
  result and an untouched destination. One variant deliberately defers polling
  beyond the grace period to check renewal while pinned. A one-byte write into
  a three-byte read tests rejection of a short transfer.

The pipe test controls when the program observes completion. It cannot
establish disk cancellation latency or console drain behaviour. It does not
resolve the [outstanding ownership questions](https://github.com/gianlucamazza/xllama/issues/481#issuecomment-8165723644).
Keep the signed UWP and Series S gates separate.

## Reproduce

On a Windows MSVC host with the repository submodule initialized, stage the
files with the two checkout steps in the workflow, then run from the root. The static library requires the UWP workload and CMake 3.27 or newer for SDK selection:

```powershell
cmake -S bench/moe-streaming/windows-reader -B build/reader-proof -A x64
cmake --build build/reader-proof --config Release
ctest --test-dir build/reader-proof -C Release --no-tests=error --verbose
cmake -S bench/moe-streaming/windows-reader -B build/reader-app -G "Visual Studio 17 2022" -A "x64,version=10.0.22621.0" "-DCMAKE_SYSTEM_NAME=WindowsStore" "-DCMAKE_SYSTEM_VERSION=10.0"
cmake --build build/reader-app --target reader-app --config Release
```
