# 2026-11-30 GPU probes after the shared D3D12 submission path

The three GPU probes, rerun on the Series S after their wait moved to
`d3d12c::Submission` (#887) and their queue, list and fence to
`d3d12c::CommandContext` (#888). Refs
[#714](https://github.com/gianlucamazza/xllama/issues/714).

Package: `xllama_1.12.0.2973_x64.msix`, CI `build-uwp` run 46466990723 on
`main` at `13498804`, SHA-256
`f82f3cb6d48cd10c82c78aa3ceceb6d80210665937d73bccb23cca829cdde78b`. Game
designation.

| Probe     | Command                    | Result                                                                               |
| --------- | -------------------------- | ------------------------------------------------------------------------------------ |
| `gpubw`   | `scripts/bench-gpubw.sh`   | 118.61 GB/s read, checksum ok, kill gate PASS                                        |
| `gpugemv` | `scripts/bench-gpugemv.sh` | median 139.52 GB/s (`rows`), 137.75 GB/s (`dot4`), all runs correct, verdict K3      |
| `gpustep` | `scripts/bench-gpustep.sh` | D1a 54.1 µs, D1b 23.05 ms synchronised, D1d in-process PASS, ladder `D2-matmul-only` |

Every verdict is the one the probe had before the change. These are single
campaigns, not a paired comparison with the earlier code: they show the probes
still run and pass on the console, not that their timing is unchanged.

The first `gpubw` fetch in this session returned a row dated that morning: the
driver accepted an earlier run's completion marker. The marker was removed and
the probe rerun; `gpubw.csv` is the rerun (dated 17:32 UTC). The driver is
fixed in #909.
