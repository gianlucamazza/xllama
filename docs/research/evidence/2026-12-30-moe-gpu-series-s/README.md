# Resident expert decode on Xbox Series S, 2026-12-30

Two fresh Developer Mode launches returned [the same receipt](gpu-experts.txt).
Each ran six active graphs and six all-skipped graphs. The D3D12 backend
reported 12 graph calls and 30 dispatches per launch. Each active graph
used one end-of-graph submission. Each all-skipped graph wrote only zeros
and produced no submission. The largest per-slot relative L2 error against
single-thread native CPU `MUL_MAT_ID` was 2.47406e-07.

The [operator protocol](../../../../bench/moe-streaming/windows-reader/README.md#resident-gpu-operator-check)
defines the routes, quantizations, shapes and acceptance rule. The input
and weights are synthetic. These checks cover resident selected matrices
and CPU-packed activations. They do not test the router, full model,
streamed leases, steady-state memory or throughput.

## Buffer and submission checks

The [first](backend-1.txt) and [second](backend-2.txt) backend log excerpts
retain only this launch’s six weight allocations and graph totals. The
largest weight allocation was 11.5 MiB. The cases run sequentially. The
probe also holds a CPU reference copy, one floating-point expert for
quantization, host activations and outputs, and backend scratch. These
allocations do not establish peak app usage or checkpoint fit.

The backend drains outstanding producers before reading IDs, stages
selected views and waits on the submission fence before releasing the
case buffers. The receipt checks one end flush per active graph. The log
times exclude model loading, routing and SSD reads and are unsuitable for
a speed comparison.

## Reproduction

- Device Portal reported `Xbox Series S`, OS `26100.9691.amd64fre.xb_flt_2610ge.261201-2200`.
- [Manual build](https://github.com/gianlucamazza/xllama/actions/runs/52794782369) at
  `278aa83559e17fa5a633b11414fad62e07382f41` from [#1308](https://github.com/gianlucamazza/xllama/pull/1308),
  llama.cpp `8642541b255bfb5dc39cd351a178be09013a55d6` with the optional CPU patch.
- `GianlucaMazza.xllama_1.17.0.4128_x64__pj67f1fcj4n14`,
  MSIX SHA-256 `045ef268541f8ae10bda0a4045ae4d9171c36504782c0d9a1c7eeaa10c852c42`.
- Launch with `gpu-experts` in `moe-reader.flag`. Collect the receipt after
  the completion marker, verify process exit, clear the receipt and repeat.
  The normal unified build `1.17.0.4129` was restored in place.
