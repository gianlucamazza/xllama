# Held-file Reader on Xbox Series S, 2026-12-30

The [Developer Mode probe](../../../../bench/moe-streaming/windows-reader/README.md#console)
ran in a separate process for each input. The [manual build](https://github.com/gianlucamazza/xllama/actions/runs/52759198058)
used revision `8b1f3f1b6d70a251ba1106b8127f88f91acf371b` from
[#1301](https://github.com/gianlucamazza/xllama/pull/1301), with the same tree
as squash commit `94d1ce01`. The external files came from
[Vetax's Reader](https://github.com/vetax-by/xllama/commit/4e7e71ba970cb810f0d9f3ba54c57a5515e184f5).

- Package `GianlucaMazza.xllama_1.17.0.4107_x64__pj67f1fcj4n14`
- MSIX SHA-256 `b2f379758b8e9c5308e13509ecdeba3a45e43af25c479f6da4af7fb92447cf91`
- [Build-time pins](../../../../bench/moe-streaming/windows-reader/pins.py) for the catalogue file and the two full checkpoints

## Receipts

The [350M control](350m.txt), [8B checkpoint](8b.txt) and [24B checkpoint](24b.txt) each produced a
fresh completion marker. The app log matched the receipt and recorded the
headless exit before the operator confirmed process termination. Device Portal
returned HTTP 400 on the 350M launch despite that completed run.

The [probe](../../../../bench/moe-streaming/windows-reader/console.cpp)
verified the full SHA-256 on admission and again on reopen with the same
file identity. It compared 4 KiB at the start, midpoint and last block with
the synchronous handle. Between the second and third reads it requested
Stop, checked an untouched destination, drained and renewed the binding.
The committed byte count excludes both hash passes and the reference reads.
Hash durations are in nanoseconds. The working set is a single sample.

These checks cover file access. Pending I/O cancellation was exercised
[on Windows with a pipe](../../../../bench/moe-streaming/windows-reader/README.md#coverage).
Integrated expert execution, measured session headroom and pending disk
cancellation on the console remain open under
[#481](https://github.com/gianlucamazza/xllama/issues/481).

## File verification time

![Series S SHA-256 time in seconds at first open and reopen. 350M took 0.25 and 0.18, 8B took 5.38 and 4.88, and 24B took 14.67 and 13.96.](sha256.svg)

Each pair comes from one process. Both passes read the entire file. The
second pass follows the offset checks and release of the original handles.
The test did not control the filesystem cache or measure time to first token.
Run `python3 chart.py --check` in this directory to compare the chart with
the receipt fields `hash_ns` and `rehash_ns`. Omit `--check` to regenerate it.

## Return to the standard package

The console started on revision 4093. Both updates were in place. After the
test, the operator removed the staged checkpoints and probe receipts and
installed the [standard unified build](https://github.com/gianlucamazza/xllama/actions/runs/52760612566)
from `94d1ce01`. The app preloaded the original model and returned
`status=ok` and `version=1.17.0.4109` on the health endpoint.
The before and after inventories matched by name and SHA-256 for all 44
sampled chat and configuration files.
